import ctypes as ct
from contextlib import contextmanager
from ctypes import wintypes as wt
import math
import time
import os

from PIL import ImageGrab


REFERENCE_SIZE = (2560, 1440)
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

kernel32 = ct.WinDLL("kernel32", use_last_error=True)
kernel32.SetThreadExecutionState.argtypes = [wt.DWORD]
kernel32.SetThreadExecutionState.restype = wt.DWORD


@contextmanager
def keep_system_awake():
    # The watch worker owns its main thread for the entire session, including
    # overnight waits. Request system uptime only; Windows manages the display.
    if not kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        raise OSError("Windows 未能为驻留任务保持系统唤醒")
    try:
        yield
    finally:
        if not kernel32.SetThreadExecutionState(ES_CONTINUOUS):
            raise OSError("Windows 未能释放驻留任务的系统唤醒请求")


user32 = ct.WinDLL("user32", use_last_error=True)
try:
    user32.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
except AttributeError:
    user32.SetProcessDPIAware()
user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
user32.FindWindowW.restype = wt.HWND
user32.GetForegroundWindow.restype = wt.HWND


class Mouse(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("data", wt.DWORD),
        ("flags", wt.DWORD),
        ("time", wt.DWORD),
        ("extra", ct.c_size_t),
    ]


class Key(ct.Structure):
    _fields_ = [
        ("vk", wt.WORD),
        ("scan", wt.WORD),
        ("flags", wt.DWORD),
        ("time", wt.DWORD),
        ("extra", ct.c_size_t),
    ]


class Payload(ct.Union):
    _fields_ = [("mouse", Mouse), ("key", Key)]


class Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("event", Payload)]


def send(event):
    data = (
        Input(0, Payload(mouse=event))
        if isinstance(event, Mouse)
        else Input(1, Payload(key=event))
    )
    if user32.SendInput(1, ct.byref(data), ct.sizeof(data)) != 1:
        raise Stopped(
            f"Windows 未接受输入（错误码 {ct.get_last_error()}），请检查游戏与工具的运行权限是否一致"
        )


for method, args in {
    "GetClientRect": [wt.HWND, ct.POINTER(wt.RECT)],
    "ClientToScreen": [wt.HWND, ct.POINTER(wt.POINT)],
    "SetForegroundWindow": [wt.HWND],
    "IsIconic": [wt.HWND],
    "ShowWindow": [wt.HWND, ct.c_int],
}.items():
    getattr(user32, method).argtypes = args


class Stopped(RuntimeError):
    pass


class GameNotRunning(Stopped):
    """No game client window is available to attach to."""


class PointerMissed(Stopped):
    """The pointer did not reach the target before a button press."""


class StopRequested(Stopped):
    pass


class FocusLost(Stopped):
    pass


def check_layout(width, height, *, live=False):
    if height <= 0 or abs(width / height - 16 / 9) > 0.015:
        raise Stopped(f"当前图像为 {width}×{height}，需要完整的 16:9 游戏客户区")
    if live and width < 960:
        raise Stopped(f"当前客户区为 {width}×{height}，最低宽度为 960 像素")


def normalize_frame(image):
    check_layout(*image.size)
    return image.convert("RGB").resize(REFERENCE_SIZE)


def map_pixel(x, y, source_size, target_size):
    """Map pixel centres, including the last pixel of a smaller client."""
    w, h = source_size
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("坐标超出客户区")
    tw, th = target_size
    return min(tw - 1, int((x + 0.5) * tw / w)), min(th - 1, int((y + 0.5) * th / h))


class Game:
    def __init__(self):
        self.hwnd = user32.FindWindowW("UnityWndClass", "AzurPromilia")
        if not self.hwnd:
            raise GameNotRunning("未找到 AzurPromilia 游戏窗口")
        self.stopping = False

    def prepare_task(self, reader, *, launched):
        from .game_login import enter_game
        enter_game(self, reader, already_running=not launched)

    def focus(self):
        if user32.IsIconic(self.hwnd):
            user32.ShowWindow(self.hwnd, 9)
        if user32.GetForegroundWindow() != self.hwnd:
            user32.SetForegroundWindow(self.hwnd)
        for attempt in range(80):
            if user32.GetForegroundWindow() == self.hwnd:
                return
            if attempt == 15:
                user32.ShowWindow(self.hwnd, 6)
                time.sleep(0.15)
                user32.ShowWindow(self.hwnd, 9)
                user32.SetForegroundWindow(self.hwnd)
            time.sleep(0.1)
        raise FocusLost("游戏没有取得焦点，请切回游戏窗口")

    def check_stop(self):
        stop_file = os.environ.get("MERCHANT_STOP_FILE")
        if (
            self.stopping
            or user32.GetAsyncKeyState(0x77) & 0x8001
            or (stop_file and os.path.isfile(stop_file))
        ):
            self.stopping = True
            raise StopRequested("F8 已停止运行")

    def foreground(self, *, reconnect=False):
        # Only the passive watch wait may adopt a replacement client window.
        # An in-flight click must remain bound to the original window.
        if reconnect:
            self.hwnd = user32.FindWindowW("UnityWndClass", "AzurPromilia")
        return bool(
            self.hwnd
            and user32.GetForegroundWindow() == self.hwnd
            and not user32.IsIconic(self.hwnd)
        )

    def check(self):
        self.check_stop()
        if not self.foreground():
            raise FocusLost("游戏窗口已失去焦点")

    def rect(self):
        self.check()
        r, origin = wt.RECT(), wt.POINT()
        if not user32.GetClientRect(
            self.hwnd, ct.byref(r)
        ) or not user32.ClientToScreen(self.hwnd, ct.byref(origin)):
            raise Stopped("无法读取游戏窗口尺寸")
        check_layout(r.right, r.bottom, live=True)
        return origin.x, origin.y, r.right, r.bottom

    def frame(self):
        x, y, w, h = self.rect()
        frame = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
        self.check()
        return normalize_frame(frame)

    def region(self, box):
        x, y, w, h = self.rect()
        left, top, right, bottom = box
        rw, rh = REFERENCE_SIZE
        if not (0 <= left < right <= rw and 0 <= top < bottom <= rh):
            raise ValueError("截图区域超出客户区")
        sx, sy = w / rw, h / rh
        # Preserve the full frame's fractional sample positions. Read the
        # surrounding pixels required by the bicubic filter at the crop edges.
        x0 = max(0, math.floor(left * sx - 2 * max(1, sx)))
        y0 = max(0, math.floor(top * sy - 2 * max(1, sy)))
        x1 = min(w, math.ceil(right * sx + 2 * max(1, sx)))
        y1 = min(h, math.ceil(bottom * sy + 2 * max(1, sy)))
        image = ImageGrab.grab(bbox=(x + x0, y + y0, x + x1, y + y1), all_screens=True)
        self.check()
        return image.convert("RGB").resize(
            (right - left, bottom - top),
            box=(left * sx - x0, top * sy - y0, right * sx - x0, bottom * sy - y0),
        )

    def move(self, x, y):
        left, top, w, h = self.rect()
        cx, cy = map_pixel(x, y, REFERENCE_SIZE, (w, h))
        px, py = left + cx, top + cy
        vx, vy, vw, vh = (user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        if not (vx <= px < vx + vw and vy <= py < vy + vh):
            raise Stopped("点击位置位于可见桌面之外")
        send(
            Mouse(
                ((px - vx) * 2 + 1) * 65536 // (vw * 2),
                ((py - vy) * 2 + 1) * 65536 // (vh * 2),
                0,
                0xC001,
            )
        )
        self.sleep(0.06)
        point = wt.POINT()
        if (
            not user32.GetCursorPos(ct.byref(point))
            or not (left <= point.x < left + w and top <= point.y < top + h)
            or max(abs(point.x - px), abs(point.y - py)) > 3
        ):
            self.check()
            raise PointerMissed("鼠标没有到达目标位置，已中止操作")

    def click(self, x, y):
        self.move(x, y)
        self.tap_left()

    def tap_left(self):
        """Tap the primary button without moving the camera in mouse-look mode."""
        left, top, width, height = self.rect()
        point = wt.POINT()
        if not user32.GetCursorPos(ct.byref(point)) or not (
            left <= point.x < left + width and top <= point.y < top + height
        ):
            raise PointerMissed("鼠标已离开游戏客户区，已中止点击")
        self.check()
        send(Mouse(0, 0, 0, 2))
        try:
            self.sleep(0.08)
        finally:
            send(Mouse(0, 0, 0, 4))

    def scroll(self, x, y, ticks):
        self.move(x, y)
        self.wheel(ticks)

    def drag(self, start, end, *, hold=0):
        """Drag between two client coordinates, releasing even after a focus loss."""
        self.move(*start)
        self.check()
        send(Mouse(0, 0, 0, 2))
        try:
            if hold:
                self.sleep(hold)
            for i in range(1, 9):
                self.move(*(round(a + (b - a) * i / 8) for a, b in zip(start, end)))
        finally:
            send(Mouse(0, 0, 0, 4))

    def wheel(self, ticks):
        self.check()
        send(Mouse(0, 0, ticks * 120, 0x800))

    def edit_quantity(self, value=None):
        """Select the current text or write positive decimal digits to the bound game."""
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("制作份数必须为正整数")
        hwnd = self.hwnd

        def message(kind, key, flags=1, *, release=False):
            if not release:
                self.check_stop()
                if self.hwnd != hwnd or not self.foreground():
                    raise FocusLost("输入制作份数时游戏已失去焦点")
            result = ct.c_size_t()
            if not user32.SendMessageTimeoutW(
                wt.HWND(hwnd), kind, wt.WPARAM(key), wt.LPARAM(flags),
                0x0003, 500, ct.byref(result),
            ):
                raise Stopped("游戏没有接收数量框输入，请核实当前工坊")

        if value is not None:
            for char in str(value):
                message(0x0102, ord(char))  # WM_CHAR, addressed to this window only
            return

        ctrl, a = 0x11, ord("A")
        ctrl_flags = 1 | (user32.MapVirtualKeyW(ctrl, 0) << 16)
        a_flags = 1 | (user32.MapVirtualKeyW(a, 0) << 16)
        try:
            message(0x0100, ctrl, ctrl_flags)
            try:
                message(0x0100, a, a_flags)
                message(0x0102, 1, a_flags)  # Ctrl+A's translated character
            finally:
                message(0x0101, a, a_flags | 0xC0000000, release=True)
        finally:
            message(0x0101, ctrl, ctrl_flags | 0xC0000000, release=True)

    def turn(self, dx, dy=0):
        """Rotate the camera with ordinary relative mouse movement."""
        self.check()
        send(Mouse(round(dx), round(dy), 0, 1))

    def hold(self, key, seconds, interrupt=None):
        self.check()
        keys = (key,) if isinstance(key, str) else key
        special = {
            "ESC": 27,
            "SPACE": 32,
            "ENTER": 13,
            "SHIFT": 16,
            "CTRL": 17,
            "TAB": 9,
        }
        scans = []
        self.held_walk = tuple(k for k in keys if k in ("W", "A", "S", "D"))
        try:
            for k in keys:
                vk = (
                    ord(k)
                    if len(k) == 1 and k.isascii() and k.isalnum()
                    else special[k]
                )
                scan = user32.MapVirtualKeyW(vk, 0)
                send(Key(0, scan, 8))
                scans.append(scan)
            if interrupt is None:
                self.sleep(seconds)
            else:
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    self.sleep(min(0.065, max(0, end - time.monotonic())))
                    if interrupt():
                        return True
            return False
        finally:
            self.held_walk = ()
            for scan in reversed(scans):
                send(Key(0, scan, 10))

    def sleep(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(0.04, max(0, end - time.monotonic())))

"""Nonactivating window geometry for a collected game. No desktop input is used."""

from ctypes import WinDLL, byref, c_int32
from ctypes import wintypes as wt
import winreg

import win32api
import win32con as con
import win32gui as gui

from .background import window_pid
from .window import Stopped, user32


# Only change frame bits we own. Preserve unrelated game and shell flags.
FRAME = con.WS_CAPTION | con.WS_SYSMENU | con.WS_MINIMIZEBOX
STYLE_BITS = (con.WS_POPUP | FRAME) & 0xFFFFFFFF
EX_FRAME = con.WS_EX_WINDOWEDGE | con.WS_EX_CLIENTEDGE
PLACE = (
    con.SWP_NOACTIVATE
    | con.SWP_NOZORDER
    | con.SWP_NOOWNERZORDER
    | con.SWP_NOSENDCHANGING
)
FRAME_PLACE = PLACE | con.SWP_FRAMECHANGED
MANUAL_WINDOW = "请在游戏「设置 → 图像」中切换为窗口模式后重试。"


def preferences():
    """Read the Unity settings for independent before/after verification."""
    fields = {}
    with winreg.OpenKey(
        winreg.HKEY_CURRENT_USER, r"Software\manjuu\AzurPromilia"
    ) as key:
        for index in range(winreg.QueryInfoKey(key)[1]):
            name, value, kind = winreg.EnumValue(key, index)
            if not name.startswith("Screenmanager ") or kind != winreg.REG_DWORD:
                continue
            name = name.removeprefix("Screenmanager ").rsplit("_h", 1)[0]
            if name in {
                "Resolution Width",
                "Resolution Height",
                "Resolution Window Width",
                "Resolution Window Height",
                "Resolution Use Native",
                "Fullscreen mode",
                "RefreshRate Numerator",
                "RefreshRate Denominator",
            }:
                fields[name] = value
    return fields


def bound(hwnd, pid):
    return bool(
        pid
        and user32.FindWindowW("UnityWndClass", "AzurPromilia") == hwnd
        and window_pid(hwnd) == pid
    )


def client_size(hwnd):
    return tuple(gui.GetClientRect(hwnd)[2:])


def dimensions(rect):
    left, top, right, bottom = rect
    return right - left, bottom - top


def set_frame_bits(hwnd, index, mask, wanted):
    current = gui.GetWindowLong(hwnd, index) & 0xFFFFFFFF
    adjusted = (current & ~mask) | (wanted & mask)
    if adjusted != current:
        gui.SetWindowLong(hwnd, index, c_int32(adjusted).value)


def place(hwnd, rect, *, frame=False):
    gui.SetWindowPos(
        hwnd, 0, *rect[:2], *dimensions(rect), FRAME_PLACE if frame else PLACE
    )


def window_geometry(hwnd, style, exstyle):
    monitor = win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd, 2))["Work"]
    work_w, work_h = dimensions(monitor)
    # Use the game's DPI for the nonclient frame, including mixed-DPI monitors.
    native = WinDLL("user32", use_last_error=True)
    dpi = native.GetDpiForWindow(wt.HWND(hwnd))
    for width, height in ((1920, 1080), (1600, 900), (1280, 720), (960, 540)):
        r = wt.RECT(0, 0, width, height)
        if not native.AdjustWindowRectExForDpi(
            byref(r), wt.DWORD(style), False, wt.DWORD(exstyle), dpi
        ):
            raise Stopped("Windows 未能计算指定游戏的窗口边框。")
        outer_w, outer_h = r.right - r.left, r.bottom - r.top
        if outer_w <= work_w and outer_h <= work_h:
            left = monitor[0] + (work_w - outer_w) // 2
            top = monitor[1] + (work_h - outer_h) // 2
            return (width, height), (left, top, left + outer_w, top + outer_h)
    raise Stopped("当前显示器工作区无法容纳受支持的游戏窗口。")


class NativeWindow:
    def __init__(self, hwnd, pid, announce):
        self.hwnd = hwnd
        self.pid = pid
        self.announce = announce
        self.rect = gui.GetWindowRect(hwnd)
        self.normal = gui.GetWindowPlacement(hwnd)[4]
        self.client = client_size(hwnd)
        self.style = gui.GetWindowLong(hwnd, con.GWL_STYLE) & 0xFFFFFFFF
        self.exstyle = gui.GetWindowLong(hwnd, con.GWL_EXSTYLE) & 0xFFFFFFFF
        self.target_size = None

    def verify(self):
        if not bound(self.hwnd, self.pid):
            raise Stopped("后台任务绑定的游戏已关闭或更换。")
        if gui.IsIconic(self.hwnd):
            raise Stopped("游戏已最小化，无法核实后台窗口。")
        current = gui.GetWindowLong(self.hwnd, con.GWL_STYLE) & STYLE_BITS
        if current != FRAME or client_size(self.hwnd) != self.target_size:
            raise Stopped("游戏没有保持后台窗口的尺寸或样式。" + MANUAL_WINDOW)

    def restore(self):
        if not bound(self.hwnd, self.pid):
            return
        self.announce("正在撤销游戏窗口的临时边框和尺寸。")
        set_frame_bits(self.hwnd, con.GWL_STYLE, STYLE_BITS, self.style)
        set_frame_bits(self.hwnd, con.GWL_EXSTYLE, EX_FRAME, self.exstyle)
        if gui.IsIconic(self.hwnd):
            # Restore its normal rectangle while respecting the user's minimize.
            flags, _, minimum, maximum, _ = gui.GetWindowPlacement(self.hwnd)
            gui.SetWindowPlacement(
                self.hwnd,
                (flags, con.SW_SHOWMINNOACTIVE, minimum, maximum, self.normal),
            )
            if (
                not gui.IsIconic(self.hwnd)
                or gui.GetWindowPlacement(self.hwnd)[4] != self.normal
            ):
                raise Stopped("Windows 未能核实最小化游戏的原窗口位置。")
            self.announce("游戏保持最小化，原窗口边框和还原位置已核实。")
            return
        place(self.hwnd, self.rect, frame=True)
        if (
            gui.GetWindowRect(self.hwnd) != self.rect
            or client_size(self.hwnd) != self.client
            or gui.GetWindowLong(self.hwnd, con.GWL_STYLE) & STYLE_BITS
            != self.style & STYLE_BITS
            or gui.GetWindowLong(self.hwnd, con.GWL_EXSTYLE) & EX_FRAME
            != self.exstyle & EX_FRAME
        ):
            raise Stopped("Windows 未能核实原游戏窗口的边框、位置或尺寸。")
        self.announce("游戏原窗口的边框、位置和尺寸已核实。")

    def apply(self, cleanup, closed):
        if self.style & con.WS_CAPTION == con.WS_CAPTION:
            return None
        if not self.style & con.WS_POPUP or self.style & con.WS_MAXIMIZE:
            raise Stopped("无法安全调整当前全屏窗口。" + MANUAL_WINDOW)
        desired = (self.style & ~STYLE_BITS) | FRAME
        self.target_size, rect = window_geometry(self.hwnd, desired, self.exstyle)
        cleanup.callback(self.restore)
        self.announce("正在后台核对游戏窗口能否保持可移动尺寸。")
        set_frame_bits(self.hwnd, con.GWL_STYLE, STYLE_BITS, desired)
        place(self.hwnd, rect, frame=True)
        # Unity can initially accept the call then restore fullscreen within a
        # frame. Exercise actual movement and require a sustained readback.
        for expected in (rect, tuple(n + 3 for n in rect), rect):
            if expected != gui.GetWindowRect(self.hwnd):
                place(self.hwnd, expected)
            for _ in range(5):
                if closed.wait(0.1):
                    raise Stopped("后台任务已停止。")
                self.verify()
                if gui.GetWindowRect(self.hwnd) != expected:
                    raise Stopped("游戏自动还原了临时后台窗口的位置。" + MANUAL_WINDOW)
        self.announce(
            f"已核实游戏后台窗口可移动，客户区为 {self.target_size[0]}×{self.target_size[1]}。"
        )
        return self.verify


def temporary_window(hwnd, pid, closed, cleanup, announce):
    if closed.is_set():
        raise Stopped("后台任务已停止。")
    if not bound(hwnd, pid) or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd):
        raise Stopped("请先还原并连接原游戏窗口。")
    return NativeWindow(hwnd, pid, announce).apply(cleanup, closed)

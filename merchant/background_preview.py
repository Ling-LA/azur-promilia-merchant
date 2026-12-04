"""Read-only projection of a bound game window, independent of task workers."""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import multiprocessing
import os
import struct
import threading
import time

from PIL import Image, ImageChops

from .window import user32


gdi = ct.WinDLL("gdi32", use_last_error=True)
gdi.CreateCompatibleDC.argtypes = [wt.HDC]
gdi.CreateCompatibleDC.restype = wt.HDC
gdi.CreateDIBSection.argtypes = [
    wt.HDC,
    ct.c_void_p,
    wt.UINT,
    ct.POINTER(ct.c_void_p),
    wt.HANDLE,
    wt.DWORD,
]
gdi.CreateDIBSection.restype = wt.HBITMAP
gdi.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi.SelectObject.restype = wt.HGDIOBJ
gdi.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi.DeleteDC.argtypes = [wt.HDC]
user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
user32.PrintWindow.restype = wt.BOOL
user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
user32.GetAncestor.restype = wt.HWND


class _ThumbnailProperties(ct.Structure):
    _fields_ = [
        ("flags", wt.DWORD),
        ("destination", wt.RECT),
        ("source", wt.RECT),
        ("opacity", ct.c_ubyte),
        ("visible", wt.BOOL),
        ("client_only", wt.BOOL),
    ]


dwm = ct.WinDLL("dwmapi")
dwm.DwmRegisterThumbnail.argtypes = [wt.HWND, wt.HWND, ct.POINTER(wt.HANDLE)]
dwm.DwmUpdateThumbnailProperties.argtypes = [
    wt.HANDLE,
    ct.POINTER(_ThumbnailProperties),
]
dwm.DwmUnregisterThumbnail.argtypes = [wt.HANDLE]


@dataclass(frozen=True)
class PreviewSample:
    state: str
    detail: str
    image: Image.Image | None = None
    game_tucked: bool | None = False


def _find_game():
    return user32.FindWindowW("UnityWndClass", "AzurPromilia") or 0


def _owner(hwnd):
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(wt.HWND(hwnd), ct.byref(pid))
    return pid.value


def _window_state(hwnd, pid):
    if _find_game() != hwnd or not pid or _owner(hwnd) != pid:
        return PreviewSample("closed", "绑定的游戏窗口已关闭。")
    if user32.IsIconic(wt.HWND(hwnd)):
        return PreviewSample(
            "minimized", "游戏窗口已最小化。还原游戏窗口后可继续预览。"
        )
    return None


def _game_tucked(hwnd):
    handle = wt.HWND(hwnd)
    ct.set_last_error(0)
    style = user32.GetWindowLongW(handle, -20)  # GWL_EXSTYLE
    if not style and ct.get_last_error():
        return None
    required = 0x80000 | 0x20  # WS_EX_LAYERED | WS_EX_TRANSPARENT
    if style & required != required:
        return False
    alpha, flags = wt.BYTE(), wt.DWORD()
    if not user32.GetLayeredWindowAttributes(handle, None, ct.byref(alpha), ct.byref(flags)):
        return None
    return bool(flags.value & 2) and alpha.value == 0  # LWA_ALPHA


class DwmProjection:
    """Project the game's compositor surface into our own top-level client area."""

    def __init__(self, *, hwnd=None, pid=None):
        if (hwnd is None) != (pid is None):
            raise ValueError("请同时提供游戏窗口和进程。")
        self._binding = (hwnd, pid) if hwnd is not None else None
        self._thumbnail = None
        self._layout = None
        self._destination = None
        self._closed = False

    @property
    def binding(self):
        return self._binding

    def hide(self):
        if self._thumbnail:
            dwm.DwmUnregisterThumbnail(self._thumbnail)
        self._thumbnail = self._layout = self._destination = None

    def close(self):
        self.hide()
        self._closed = True

    def show(self, destination_hwnd, rect):
        if self._closed:
            return PreviewSample("closed", "预览已关闭。")
        if self._binding is None:
            hwnd = _find_game()
            pid = _owner(hwnd) if hwnd else 0
            if not pid:
                return PreviewSample("closed", "等待游戏窗口。")
            self._binding = hwnd, pid
        hwnd, pid = self._binding
        if state := _window_state(hwnd, pid):
            self.hide()
            return state
        if (
            not destination_hwnd
            or _owner(destination_hwnd) != os.getpid()
            or user32.GetAncestor(destination_hwnd, 2) != destination_hwnd
        ):
            self.hide()
            return PreviewSample("unavailable", "未找到面板的投影窗口。")
        left, top, right, bottom = rect
        width, height = _client_size(hwnd)
        if min(width, height, right - left, bottom - top) <= 0:
            self.hide()
            return PreviewSample("unavailable", "正在等待窗口布局。")
        if self._destination != destination_hwnd:
            self.hide()
            handle = wt.HANDLE()
            if (
                dwm.DwmRegisterThumbnail(destination_hwnd, hwnd, ct.byref(handle))
                or not handle
            ):
                return PreviewSample("unavailable", "Windows 未能连接游戏窗口投影。")
            self._destination, self._thumbnail = destination_hwnd, handle
        scale = min((right - left) / width, (bottom - top) / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        x, y = (left + right - w) // 2, (top + bottom - h) // 2
        layout = x, y, x + w, y + h
        if layout != self._layout:
            # DWM_TNP_RECTDESTINATION | OPACITY | VISIBLE | SOURCECLIENTAREAONLY
            props = _ThumbnailProperties(
                0x1D, wt.RECT(*layout), wt.RECT(), 255, True, True
            )
            if dwm.DwmUpdateThumbnailProperties(self._thumbnail, ct.byref(props)):
                self.hide()
                return PreviewSample("unavailable", "Windows 未能更新游戏窗口投影。")
            self._layout = layout
        return PreviewSample("live", "Windows 实时投影", game_tucked=_game_tucked(hwnd))


def _print_client(hwnd, size):
    # A top-down 32-bit DIB has a known channel order and needs no display DC.
    w, h = size
    bits = ct.c_void_p()
    header = struct.pack("<IiiHHIIiiII", 40, w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    dc = gdi.CreateCompatibleDC(None)
    if not dc:
        raise ct.WinError(ct.get_last_error())
    bitmap = previous = None
    try:
        bitmap = gdi.CreateDIBSection(dc, header, 0, ct.byref(bits), None, 0)
        if not bitmap or not bits:
            raise ct.WinError(ct.get_last_error())
        previous = gdi.SelectObject(dc, bitmap)
        if not previous or not user32.PrintWindow(wt.HWND(hwnd), dc, 3):
            raise OSError("游戏窗口未提供画面。")
        gdi.GdiFlush()
        return Image.frombytes(
            "RGB", size, ct.string_at(bits, w * h * 4), "raw", "BGRX"
        )
    finally:
        if previous:
            gdi.SelectObject(dc, previous)
        if bitmap:
            gdi.DeleteObject(bitmap)
        gdi.DeleteDC(dc)


def _client_size(hwnd):
    rect = wt.RECT()
    if user32.GetClientRect(wt.HWND(hwnd), ct.byref(rect)):
        return rect.right, rect.bottom
    return 0, 0


def _capture(hwnd, pid):
    if state := _window_state(hwnd, pid):
        return state
    size = _client_size(hwnd)
    w, h = size
    if not (0 < w <= 16384 and 0 < h <= 16384 and w * h <= 33_177_600):
        return PreviewSample("unavailable", "暂时无法读取游戏客户区尺寸。")
    try:
        frame = _print_client(hwnd, size)
    except OSError:
        return _window_state(hwnd, pid) or PreviewSample(
            "unavailable", "游戏窗口暂未提供画面。"
        )
    if state := _window_state(hwnd, pid):
        return state
    if _client_size(hwnd) != size:
        return PreviewSample("unavailable", "游戏窗口尺寸正在变化。")
    frame.thumbnail((960, 540), Image.Resampling.BILINEAR)
    # Match the task capture's minimum proportion of visible pixels, including saturated colors.
    r, g, b = frame.resize((64, 36), Image.Resampling.NEAREST).split()
    histogram = ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()
    if sum(histogram[13:]) < 64 * 36 * 0.025:
        return PreviewSample("unavailable", "游戏窗口返回黑帧，正在等待可见画面。")
    return PreviewSample("live", "游戏窗口画面", frame, game_tucked=_game_tucked(hwnd))


def _capture_loop(sender, hwnd, pid):
    with sender:
        while True:
            sample = _capture(hwnd, pid)
            sender.send(sample)
            if sample.state == "closed":
                return
            time.sleep(0.35 if sample.image is not None else 0.75)


class BackgroundPreview:
    """poll and close are nonblocking; use a fresh instance when reopening the page."""

    def __init__(self, *, hwnd=None, pid=None):
        if (hwnd is None) != (pid is None):
            raise ValueError("请同时提供游戏窗口和进程。")
        self._stop = threading.Event()
        self._binding = (hwnd, pid) if hwnd is not None else None
        self._latest = PreviewSample("starting", "正在读取游戏窗口。")
        self._closed = PreviewSample("closed", "预览已关闭。")
        self._thread = threading.Thread(target=self._run, args=(hwnd, pid), daemon=True)
        self._thread.start()

    def poll(self):
        if self._stop.is_set():
            return self._closed
        return self._latest

    @property
    def binding(self):
        return self._binding

    def close(self):
        self._stop.set()

    def _publish(self, sample):
        previous = self._latest
        if sample.image is not None or (sample.state, sample.detail, sample.game_tucked) != (
            previous.state,
            previous.detail,
            previous.game_tucked,
        ):
            self._latest = sample

    def _run(self, hwnd, pid):
        while not self._stop.is_set():
            if hwnd is None:
                candidate = _find_game()
                owner = _owner(candidate) if candidate else 0
                if not owner:
                    self._publish(PreviewSample("closed", "等待游戏窗口。"))
                    self._stop.wait(0.75)
                    continue
                hwnd, pid = candidate, owner
                self._binding = (hwnd, pid)
            state = _window_state(hwnd, pid)
            if state is None:
                try:
                    self._watch(hwnd, pid)
                except (EOFError, OSError, ValueError, RuntimeError):
                    self._publish(
                        _window_state(hwnd, pid)
                        or PreviewSample(
                            "unavailable", "预览取帧进程已中断，正在重试。"
                        )
                    )
            else:
                self._publish(state)
                if state.state == "closed":
                    return
            self._stop.wait(0.75)

    def _watch(self, hwnd, pid):
        # PrintWindow can block inside the game. Only the child ever calls it.
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        with reader, writer:
            worker = ctx.Process(
                target=_capture_loop, args=(writer, hwnd, pid), daemon=True
            )
            worker.start()
            try:
                writer.close()
                deadline = time.monotonic() + 5
                while not self._stop.is_set():
                    ready = reader.poll(0.1)
                    if state := _window_state(hwnd, pid):
                        self._publish(state)
                        return
                    if ready:
                        sample = reader.recv()
                        self._publish(sample)
                        if sample.state in {"closed", "minimized"}:
                            return
                        deadline = time.monotonic() + 4
                    elif time.monotonic() >= deadline:
                        self._publish(
                            _window_state(hwnd, pid)
                            or PreviewSample(
                                "unavailable", "读取游戏画面超时，正在重试。"
                            )
                        )
                        return
            finally:
                if worker.is_alive():
                    worker.terminate()
                worker.join()
                worker.close()

"""Keep a transparent game's client target under the freely moving desktop cursor."""

import ctypes as ct
from ctypes import wintypes as wt
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time

from .window import Stopped, user32


FOLLOW_INTERVAL = 0.004
MOVE, LEFT_DOWN, LEFT_UP, WHEEL = 0x0200, 0x0201, 0x0202, 0x020A


def hidden_windowed(hwnd):
    handle = wt.HWND(hwnd)
    caption = 0x00C00000
    transparent_layer = 0x80020
    if (user32.GetWindowLongW(handle, -16) & caption != caption
            or user32.GetWindowLongW(handle, -20) & transparent_layer != transparent_layer):
        return False
    color, alpha, flags = wt.DWORD(), wt.BYTE(), wt.DWORD()
    return bool(user32.GetLayeredWindowAttributes(
        handle, ct.byref(color), ct.byref(alpha), ct.byref(flags)
    ) and flags.value & 2 and alpha.value == 0)


def cursor_position():
    point = wt.POINT()
    if not user32.GetCursorPos(ct.byref(point)):
        raise Stopped("无法读取桌面鼠标位置")
    return point.x, point.y


def screen_point(hwnd, point):
    target = wt.POINT(*point)
    if not user32.ClientToScreen(wt.HWND(hwnd), ct.byref(target)):
        raise Stopped("无法读取游戏客户区坐标")
    return target.x, target.y


def window_rect(hwnd):
    rect = wt.RECT()
    if not user32.GetWindowRect(wt.HWND(hwnd), ct.byref(rect)):
        raise Stopped("无法读取原游戏窗口位置")
    return rect.left, rect.top, rect.right, rect.bottom


def place(hwnd, left, top):
    # NOSIZE | NOZORDER | NOACTIVATE | NOOWNERZORDER
    if not user32.SetWindowPos(wt.HWND(hwnd), None, left, top, 0, 0, 0x215):
        raise Stopped("Windows 未能移动后台游戏窗口")


def follow_for(seconds, follow):
    deadline = time.monotonic() + seconds
    while True:
        follow()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(FOLLOW_INTERVAL, remaining))


def check_target(game, other_has_focus):
    game.check()
    user32.GetLastActivePopup.restype = wt.HWND
    if (not other_has_focus(game) or not hidden_windowed(game.hwnd)
            or user32.GetLastActivePopup(wt.HWND(game.hwnd)) != game.hwnd):
        raise Stopped("后台操作时窗口或透明状态发生变化，已停止")


@contextmanager
def aligned_input(game, point, other_has_focus, *, require_placement=True):
    hwnd = game.hwnd
    original = None

    def follow(target=None, *, verify=require_placement):
        nonlocal original, point
        if target is not None:
            point = target
        deadline = time.monotonic() + 0.5
        while True:
            check_target(game, other_has_focus)
            x, y = screen_point(hwnd, point)
            cursor = cursor_position()
            if (x, y) != cursor:
                rect = window_rect(hwnd)
                if original is None:
                    original = rect
                place(hwnd, rect[0] + cursor[0] - x, rect[1] + cursor[1] - y)
            # Compare against the point actually requested. The game can take
            # a frame to apply a move. A later cursor sample is a new target,
            # even when the window matched this one exactly.
            actual = screen_point(hwnd, point)
            if actual == cursor or not verify:
                return actual
            if time.monotonic() >= deadline:
                raise Stopped("Windows 未将游戏客户区移至请求位置，无法核实按压目标")
            time.sleep(FOLLOW_INTERVAL)

    def restore():
        nonlocal original
        if original is not None and game.foreground() and window_rect(hwnd) != original:
            if not hidden_windowed(hwnd):
                raise Stopped("游戏已退出透明后台，本次窗口位置交由后台守护恢复")
            place(hwnd, *original[:2])
            if window_rect(hwnd) != original:
                raise Stopped("Windows 未能还原本次后台操作前的窗口位置")
        original = None

    try:
        follow()
        yield follow
        # Unity may sample the target on a subsequent frame after release.
        follow_for(0.14, lambda: follow(verify=False))
    finally:
        restore()


def send_pointer(hwnd, message, key, point):
    if message not in {MOVE, LEFT_DOWN, LEFT_UP, WHEEL}:
        raise ValueError("不支持的后台鼠标消息")
    x, y = point
    result = ct.c_size_t()
    if not user32.SendMessageTimeoutW(
        wt.HWND(hwnd), message, wt.WPARAM(key),
        wt.LPARAM((x & 0xffff) | ((y & 0xffff) << 16)),
        0x0003, 500, ct.byref(result)
    ):
        raise Stopped(f"游戏未确认定向鼠标消息 0x{message:04X}，任务已停止，请核实游戏界面")


@contextmanager
def directed_input(game, point, other_has_focus, *, wheel_only=False):
    # A single sender serializes each gesture even if delivery times out.
    # Keep the caller free to follow the cursor while the game's WndProc runs.
    with aligned_input(game, point, other_has_focus, require_placement=not wheel_only) as follow, ThreadPoolExecutor(max_workers=1) as sender:
        pressed = False
        last = point

        def dispatch(message, target, ticks=0):
            if wheel_only and message != WHEEL:
                raise ValueError("滚轮操作不允许投递按压消息")
            def deliver():
                nonlocal pressed, last
                if message == LEFT_UP:
                    # F8, a popup or a lost focus must not strand a press.
                    # A recycled handle must never be sent that release.
                    if not game.foreground():
                        return
                else:
                    check_target(game, other_has_focus)
                key = int(message == LEFT_DOWN or (pressed and message == MOVE))
                output = target
                if message == WHEEL:
                    key = (ticks * 120 & 0xffff) << 16
                    output = screen_point(game.hwnd, target)
                if message == LEFT_DOWN:
                    pressed = True
                last = target
                send_pointer(game.hwnd, message, key, output)

            if message != LEFT_UP:
                follow(target)
            if message == WHEEL:
                # The wheel handler must convert this screen point while the
                # window is at the same origin used to construct the message.
                deliver()
                return
            task = sender.submit(deliver)
            while not task.done():
                try:
                    task.result(timeout=FOLLOW_INTERVAL)
                except TimeoutError:
                    try:
                        follow()
                    except Stopped:
                        # Drain this one message before releasing or restoring.
                        task.result()
                        raise
            task.result()

        try:
            yield dispatch, follow
        finally:
            if pressed:
                dispatch(LEFT_UP, last)

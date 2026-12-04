"""Restore the game's display and audio when the task worker disconnects."""

import ctypes as ct
from ctypes import wintypes as wt
from contextlib import ExitStack
import os
import sys
import threading

from . import features
from .background import window_pid
from .window import Stopped, user32


def restore_game_behind(hwnd, pid):
    """Explicit preview action. Restore the bound client without activating it."""
    handle = wt.HWND(hwnd)
    if not pid or user32.FindWindowW("UnityWndClass", "AzurPromilia") != hwnd or window_pid(hwnd) != pid:
        raise Stopped("游戏窗口已更换，请重新连接。")
    if not user32.IsIconic(handle):
        return
    # Queue placement on the game's window thread; a stalled client must not block Tk.
    flags = 0x4000 | 0x0001 | 0x0002 | 0x0010 | 0x0200
    if not user32.SetWindowPos(handle, wt.HWND(1), 0, 0, 0, 0, flags):
        raise Stopped("Windows 未能将游戏放到其他窗口后方。")
    if not user32.ShowWindowAsync(handle, 4):  # SW_SHOWNOACTIVATE
        raise Stopped("Windows 未能在后台还原游戏。")
    if not user32.SetWindowPos(handle, wt.HWND(1), 0, 0, 0, 0, flags):
        raise Stopped("Windows 未能确认游戏窗口的后台位置。")


def lower_foreground_game(hwnd, pid, cleanup):
    # A background run may start from the CLI while the game is still on top.
    # Change only the game's Z order. Let Windows and the user choose the focus.
    if user32.GetForegroundWindow() != hwnd:
        return
    handle = wt.HWND(hwnd)
    flags = 0x0001 | 0x0002 | 0x0010 | 0x0200  # NOSIZE | NOMOVE | NOACTIVATE | NOOWNERZORDER
    was_topmost = user32.GetWindowLongW(handle, -20) & 8
    if not user32.SetWindowPos(handle, wt.HWND(1), 0, 0, 0, 0, flags):
        raise Stopped("Windows 未能将游戏窗口移到后方")
    if was_topmost:
        def restore_topmost():
            if window_pid(hwnd) == pid and not user32.SetWindowPos(handle, wt.HWND(-1), 0, 0, 0, 0, flags):
                raise Stopped("Windows 未能还原游戏置顶状态")

        cleanup.callback(restore_topmost)


def prepare_window(hwnd, pid, cleanup, *, lower=True):
    if (
        window_pid(hwnd) != pid
        or not user32.IsWindowVisible(wt.HWND(hwnd))
        or user32.IsIconic(hwnd)
    ):
        raise Stopped("请先还原游戏窗口再启动后台任务")
    handle = wt.HWND(hwnd)
    if lower:
        lower_foreground_game(hwnd, pid, cleanup)
    # Some Unity builds own their DC but still support Maa's layered presentation.
    # Only make that exception for the game, and verify the actual window state.
    ct.set_last_error(0)
    class_style = user32.GetClassLongW(handle, -26)  # GCL_STYLE
    if not class_style and ct.get_last_error():
        return "visible"
    if class_style & (0x20 | 0x40) and user32.FindWindowW("UnityWndClass", "AzurPromilia") != hwnd:
        return "visible"
    # Preserve an existing color key and alpha as well as the style bits.
    style_index = -20
    layered, transparent = 0x80000, 0x20
    style = user32.GetWindowLongW(handle, style_index)
    def attributes():
        color, alpha, flags = wt.DWORD(), wt.BYTE(), wt.DWORD()
        if not user32.GetLayeredWindowAttributes(handle, ct.byref(color), ct.byref(alpha), ct.byref(flags)):
            raise Stopped("无法读取游戏窗口的透明度设置")
        return color.value, alpha.value, flags.value

    original = attributes() if style & layered else None

    def set_style(value):
        ct.set_last_error(0)
        if (
            not user32.SetWindowLongW(handle, style_index, value)
            and ct.get_last_error()
        ):
            raise Stopped("无法设置游戏窗口样式")

    def restore():
        if window_pid(hwnd) != pid:
            return
        bits = layered | transparent
        try:
            if original is not None:
                # Input providers may remove the layered bit when releasing a contact.
                current = user32.GetWindowLongW(handle, style_index)
                if not current & layered:
                    set_style(current | layered)
                if not user32.SetLayeredWindowAttributes(handle, *original) or attributes() != original:
                    raise Stopped("Windows 未能恢复游戏窗口的透明度")
        finally:
            # Leave unrelated style changes alone even when alpha restoration fails.
            current = user32.GetWindowLongW(handle, style_index)
            set_style((current & ~bits) | (style & bits))
            if (user32.GetWindowLongW(handle, style_index) & bits) != (style & bits):
                raise Stopped("Windows 未能恢复游戏窗口样式")

    set_style(style | layered | transparent)
    cleanup.callback(restore)
    if (not user32.SetLayeredWindowAttributes(handle, 0, 0, 2)
            or attributes()[1:] != (0, 2)
            or user32.GetWindowLongW(handle, style_index) & (layered | transparent) != (layered | transparent)):
        raise Stopped("游戏窗口无法启用后台透明显示")
    return "hidden"


class GameAudio:
    def __init__(self, pid):
        self.pid = pid
        self.original = {}

    def mute(self):
        from pycaw.pycaw import AudioSession, AudioUtilities, IAudioSessionControl2

        count = 0
        for device in AudioUtilities.GetAllDevices(data_flow=0, device_state=1):
            sessions = device.AudioSessionManager.GetSessionEnumerator()
            for i in range(sessions.GetCount()):
                session = AudioSession(
                    sessions.GetSession(i).QueryInterface(IAudioSessionControl2)
                )
                if session.ProcessId != self.pid:
                    continue
                volume = session.SimpleAudioVolume
                muted = bool(volume.GetMute())
                self.original.setdefault(session.InstanceIdentifier, (volume, muted))
                if not muted:
                    volume.SetMute(1, None)
                    if not volume.GetMute():
                        raise Stopped("Windows 未能核实游戏音频会话已静音")
                count += 1
        return count

    def restore(self):
        errors = []
        from comtypes import COMError

        for volume, muted in self.original.values():
            try:
                volume.SetMute(int(muted), None)
                if bool(volume.GetMute()) != muted:
                    errors.append("游戏音频会话未恢复原静音状态")
            except COMError as error:
                # Device removed/invalidated: the old audio session no longer exists.
                if error.hresult not in (-2004287484, -2004287450):
                    errors.append(str(error))
        if errors:
            raise Stopped("恢复游戏声音时出现错误：" + "，".join(errors))


def prepare_presentation(hwnd, pid, closed, cleanup, announce):
    """Hide and mute now; an idle owner does not need a movable client."""
    if not features.BACKGROUND_AVAILABLE:
        raise Stopped(features.BACKGROUND_DISABLED)
    if closed.is_set():
        raise Stopped("后台运行已关闭。")
    if not pid or window_pid(hwnd) != pid or user32.FindWindowW("UnityWndClass", "AzurPromilia") != hwnd:
        raise Stopped("请先连接原游戏窗口。")
    presentation = prepare_window(hwnd, pid, cleanup, lower=False)
    if presentation != "hidden":
        raise Stopped("Windows 未能确认游戏窗口已收起。")
    audio = GameAudio(pid)
    cleanup.callback(audio.restore)
    count = audio.mute()
    return presentation, audio, count


def prepare_task_geometry(hwnd, pid, closed, cleanup, announce):
    import win32gui
    from .background_graphics import temporary_window

    verify = temporary_window(hwnd, pid, closed, cleanup, announce)
    original_rect = win32gui.GetWindowRect(hwnd)
    cleanup.callback(restore_input_position, hwnd, pid, original_rect)
    return verify


def guard(hwnd, pid):
    if not features.BACKGROUND_AVAILABLE:
        raise Stopped(features.BACKGROUND_DISABLED)
    from .presentation_lease import borrow_presentation, standalone_presentation

    closed = threading.Event()

    def watch_pipe():
        try:
            while os.read(sys.stdin.fileno(), 4096):
                pass
        except OSError:
            pass
        finally:
            closed.set()

    threading.Thread(target=watch_pipe, daemon=True).start()

    def check_open():
        if closed.is_set():
            raise Stopped("任务已经结束。")

    with ExitStack() as cleanup:
        def announce(message):
            try:
                print(f"display {message}", flush=True)
            except (BrokenPipeError, OSError):
                # Losing the worker's stdout must never interrupt restoration.
                pass

        # Keep this lease in the independent guardian. If the worker dies during
        # a click, the guardian restores its temporary geometry before the panel
        # can release transparency and expose the original window.
        owner = cleanup.enter_context(borrow_presentation(hwnd, pid, check_stop=check_open))
        if owner is None:
            if os.environ.get("MERCHANT_PANEL_PRESENTATION") == "1":
                raise Stopped("面板后台已关闭，请重新开启后台再启动任务。")
            cleanup.enter_context(standalone_presentation(hwnd, pid))
            presentation, audio, count = prepare_presentation(hwnd, pid, closed, cleanup, announce)
        else:
            presentation, count = owner.presentation, owner.audio_count
            audio = None
        verify_geometry = prepare_task_geometry(hwnd, pid, closed, cleanup, announce)
        check_open()
        if owner is not None and owner.poll() is not None:
            raise Stopped("面板后台已关闭。")
        print(f"ready {presentation} {count}", flush=True)
        while not closed.wait(0.25):
            try:
                if window_pid(hwnd) != pid:
                    raise Stopped("游戏窗口已关闭或更换。")
                if owner is not None and owner.poll() is not None:
                    raise Stopped("面板后台已关闭。")
                if verify_geometry is not None:
                    verify_geometry()
                current = owner.audio_count if owner is not None else audio.mute()
            except Exception as error:
                # The worker first releases any submitted button/key. Its EOF
                # then lets this guardian restore geometry and relinquish use.
                print(f"stop {error}", flush=True)
                closed.wait()
                return
            if current != count:
                print(f"audio {current}", flush=True)
                count = current


def restore_input_position(hwnd, pid, original):
    """A worker dying between positioning and releasing its click cannot undo the move."""
    import win32con as con
    import win32gui as gui

    if (window_pid(hwnd) != pid or user32.FindWindowW("UnityWndClass", "AzurPromilia") != hwnd
            or gui.IsIconic(hwnd)):
        return
    left, top, right, bottom = gui.GetWindowRect(hwnd)
    x, y, end_x, end_y = original
    if ((left, top) != (x, y) and (right-left, bottom-top) == (end_x-x, end_y-y)):
        gui.SetWindowPos(hwnd, 0, x, y, 0, 0,
                         con.SWP_NOACTIVATE | con.SWP_NOSIZE | con.SWP_NOZORDER | con.SWP_NOOWNERZORDER)
        if gui.GetWindowRect(hwnd) != original:
            raise Stopped("Windows 未能在解除透明前恢复游戏窗口位置。")


if __name__ == "__main__":
    try:
        guard(int(sys.argv[1]), int(sys.argv[2]))
    except Exception as error:
        print(str(error), flush=True)
        sys.exit(1)

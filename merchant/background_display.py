"""Restore the game's display and audio when the task worker disconnects."""

import ctypes as ct
from ctypes import wintypes as wt
from contextlib import ExitStack
import sys
import threading

from .background import window_pid
from .window import Stopped, user32


def hide_window(hwnd, pid, cleanup):
    if (
        window_pid(hwnd) != pid
        or not user32.IsWindowVisible(wt.HWND(hwnd))
        or user32.IsIconic(hwnd)
    ):
        raise Stopped("请先还原游戏窗口再启动后台任务")
    # A transparent click-through window stays in place for Graphics Capture.
    # Preserve an existing color key and alpha as well as the style bits.
    handle = wt.HWND(hwnd)
    style_index = -20
    layered, transparent = 0x80000, 0x20
    style = user32.GetWindowLongW(handle, style_index)
    color, alpha, flags = wt.DWORD(), wt.BYTE(), wt.DWORD()
    if style & layered and not user32.GetLayeredWindowAttributes(
        handle, ct.byref(color), ct.byref(alpha), ct.byref(flags)
    ):
        raise Stopped("无法读取游戏原有的透明度设置")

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
        if style & layered:
            if not user32.SetLayeredWindowAttributes(handle, color, alpha, flags):
                raise Stopped("Windows 未能恢复游戏窗口的透明度")
        set_style(style)

    set_style(style | layered | transparent)
    cleanup.callback(restore)
    if not user32.SetLayeredWindowAttributes(handle, 0, 1, 2):
        raise Stopped("游戏窗口无法启用后台透明显示")


class GameAudio:
    def __init__(self, pid):
        self.pid = pid
        self.original = {}

    def mute(self):
        from pycaw.pycaw import AudioSession, AudioUtilities, IAudioSessionControl2

        for device in AudioUtilities.GetAllDevices(data_flow=0, device_state=1):
            sessions = device.AudioSessionManager.GetSessionEnumerator()
            for i in range(sessions.GetCount()):
                session = AudioSession(
                    sessions.GetSession(i).QueryInterface(IAudioSessionControl2)
                )
                if (
                    session.ProcessId != self.pid
                    or session.InstanceIdentifier in self.original
                ):
                    continue
                volume = session.SimpleAudioVolume
                original = bool(volume.GetMute())
                self.original[session.InstanceIdentifier] = (volume, original)
                if not original:
                    volume.SetMute(1, None)

    def restore(self):
        errors = []
        from comtypes import COMError

        for volume, muted in self.original.values():
            try:
                volume.SetMute(int(muted), None)
            except COMError as error:
                # Device removed/invalidated: the old audio session no longer exists.
                if error.hresult not in (-2004287484, -2004287450):
                    errors.append(str(error))
        if errors:
            raise Stopped("恢复游戏声音时出现错误：" + "，".join(errors))


def guard(hwnd, pid):
    closed = threading.Event()

    def watch_pipe():
        try:
            sys.stdin.buffer.read()
        finally:
            closed.set()

    threading.Thread(target=watch_pipe, daemon=True).start()
    with ExitStack() as cleanup:
        hide_window(hwnd, pid, cleanup)
        audio = GameAudio(pid)
        cleanup.callback(audio.restore)
        audio.mute()
        print("ready", flush=True)
        while not closed.wait(1):
            if window_pid(hwnd) != pid:
                break
            audio.mute()


if __name__ == "__main__":
    try:
        guard(int(sys.argv[1]), int(sys.argv[2]))
    except Exception as error:
        print(str(error), flush=True)
        sys.exit(1)

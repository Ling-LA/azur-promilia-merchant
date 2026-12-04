"""Panel-owned background presentation. The dashboard never changes the game window itself."""

from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
from uuid import uuid4

import pythoncom
import pywintypes
import win32api
import win32con
import win32event
import win32gui
import win32security
from win32com.shell import shell, shellcon

from . import features
from .background import window_pid
from .background_display import prepare_presentation
from .background_preview import _game_tucked
from .vision import ROOT
from .window import Stopped, user32
from .presentation_lease import borrow_presentation, owned_presentation

__all__ = ["PanelBackground", "borrow_presentation"]

_MAGIC = b"MerchantBG1"
_STOP = 16
_SEQUENCE = 20
_PAYLOAD = 24
_SIZE = 4096


@dataclass(frozen=True)
class Status:
    phase: str
    message: str


class Channel:
    """One local, non-executable status page shared with a single fixed-purpose helper."""

    def __init__(self, token, *, create=False):
        if not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("后台会话编号无效")
        self.map = mmap.mmap(-1, _SIZE, tagname="Local\\AzurPromiliaPanel_" + token)
        if create:
            self.map[: len(_MAGIC)] = _MAGIC
        if self.map[: len(_MAGIC)] != _MAGIC:
            self.map.close()
            raise Stopped("原面板请求已结束")

    @property
    def stopped(self):
        return bool(self.map[_STOP])

    def cancel(self):
        self.map[_STOP] = 1

    def publish(self, phase, message):
        payload = json.dumps([phase, message[:550]], ensure_ascii=False).encode("utf8")
        sequence = struct.unpack_from("<I", self.map, _SEQUENCE)[0]
        struct.pack_into("<I", self.map, _SEQUENCE, sequence + 1)
        self.map[_PAYLOAD : _PAYLOAD + len(payload) + 1] = payload + b"\0"
        struct.pack_into("<I", self.map, _SEQUENCE, sequence + 2)

    def read(self):
        seq = struct.unpack_from("<I", self.map, _SEQUENCE)[0]
        if not seq or seq % 2:
            return None
        data = self.map[_PAYLOAD:].split(b"\0", 1)[0]
        if seq != struct.unpack_from("<I", self.map, _SEQUENCE)[0]:
            return None
        return Status(*json.loads(data))

    def close(self):
        self.map.close()


def _game():
    hwnd = user32.FindWindowW("UnityWndClass", "AzurPromilia")
    pid = window_pid(hwnd) if hwnd else 0
    return (hwnd, pid) if pid else None


def _needs_elevation(pid):
    if ct.windll.shell32.IsUserAnAdmin():
        return False
    try:
        process = win32api.OpenProcess(0x1000, False, pid)
        try:
            token = win32security.OpenProcessToken(process, win32con.TOKEN_QUERY)
            try:
                return bool(
                    win32security.GetTokenInformation(
                        token, win32security.TokenElevation
                    )
                )
            finally:
                token.Close()
        finally:
            process.Close()
    except (OSError, pywintypes.error):
        return True


class Request:
    def __init__(self, panel, binding):
        self.token = uuid4().hex
        self.channel = Channel(self.token, create=True)
        self.done = threading.Event()
        self.error = None
        threading.Thread(
            target=self._launch, args=(panel, binding), daemon=True
        ).start()

    def _launch(self, panel, binding):
        try:
            args = [
                "-m",
                "merchant.panel_background",
                self.token,
                *map(str, panel),
                *map(str, binding),
            ]
            executable = str(Path(sys.executable).with_name("pythonw.exe"))
            if not _needs_elevation(binding[1]):
                subprocess.run([executable, *args], cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
                return
            pythoncom.CoInitialize()
            try:
                launched = shell.ShellExecuteEx(
                    fMask=shellcon.SEE_MASK_NOCLOSEPROCESS,
                    lpVerb="runas",
                    hwnd=panel[0],
                    lpFile=executable,
                    lpParameters=subprocess.list2cmdline(args),
                    lpDirectory=str(ROOT),
                    nShow=win32con.SW_HIDE,
                )
                handle = launched["hProcess"]
                try:
                    win32event.WaitForSingleObject(handle, win32event.INFINITE)
                finally:
                    handle.Close()
            finally:
                pythoncom.CoUninitialize()
        except Exception as error:
            if getattr(error, "winerror", None) == 1223:
                self.error = "系统授权已取消，可重新开启后台。"
            else:
                self.error = f"后台控制程序未启动：{error}"
        finally:
            self.done.set()


class PanelBackground:
    """Nonblocking client. Only an explicit button press requests an owner."""

    def __init__(self):
        self.wanted = False
        self.request = None
        self.panel = None
        self.binding = None
        self.status = Status("off", "")

    def enable(self, panel_hwnd):
        if not features.BACKGROUND_AVAILABLE:
            self.disable()
            if self.request is None:
                self.status = Status("error", features.BACKGROUND_DISABLED)
            return
        if not self.request:
            self.panel = panel_hwnd, window_pid(panel_hwnd)
            self.wanted = True
            self.status = Status("waiting", "正在查找游戏窗口…")

    def disable(self):
        self.wanted = False
        if self.request:
            self.request.channel.cancel()
            self.status = Status("stopping", "正在结束后台并恢复游戏窗口和声音…")
        else:
            self.status = Status("off", "")

    def poll(self, *, task_active=False, external=False):
        if self.request:
            r = self.request
            observed = r.channel.read()
            if r.done.is_set():
                observed = r.channel.read() or observed
                if r.error:
                    self.status = Status("error", r.error)
                elif observed and observed.phase in {"off", "error"}:
                    self.status = observed
                else:
                    self.status = Status(
                        "error", "后台控制程序已退出，请核对游戏窗口后重试。"
                    )
                self.wanted = False
                r.channel.close()
                self.request = self.binding = None
            elif observed and (self.wanted or observed.phase in {"stopping", "error"}):
                self.status = observed
            return self.status
        if not self.wanted:
            return self.status
        if external:
            self.wanted = False
            self.status = Status("error", "其他工作进程正在操作游戏，请先结束该任务，再开启后台。")
            return self.status
        if task_active:
            self.status = Status("waiting", "正在等待工作进程释放输入，随后收起游戏。")
            return self.status
        binding = _game()
        if not binding or user32.IsIconic(binding[0]):
            self.status = Status(
                "waiting", "等待游戏窗口还原…" if binding else "等待游戏启动…"
            )
            return self.status
        self.binding = binding
        try:
            self.request = Request(self.panel, binding)
        except OSError as error:
            self.wanted = False
            self.status = Status("error", f"后台会话未能启动：{error}")
        else:
            self.status = Status("starting", "正在连接后台控制程序，请按系统提示授权。")
        return self.status


def _panel_exists(panel_hwnd, panel_pid):
    return (
        window_pid(panel_hwnd) == panel_pid
        and win32gui.IsWindow(panel_hwnd)
        and win32gui.GetClassName(panel_hwnd) == "TkTopLevel"
        and win32gui.GetWindowText(panel_hwnd) == "家园行商 · 蓝色星原"
    )


def serve(channel, panel_hwnd, panel_pid, hwnd, pid):
    stopped = threading.Event()
    if channel.stopped or not _panel_exists(panel_hwnd, panel_pid):
        return
    parent = win32api.OpenProcess(win32con.SYNCHRONIZE, False, panel_pid)

    def monitor():
        try:
            while not stopped.wait(0.12):
                if (
                    channel.stopped
                    or win32event.WaitForSingleObject(parent, 0)
                    == win32event.WAIT_OBJECT_0
                    or not _panel_exists(panel_hwnd, panel_pid)
                    or _game() != (hwnd, pid)
                ):
                    return
        finally:
            stopped.set()

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        from .ui_activity import find_active_job

        if find_active_job(ROOT / "data/jobs") is not None:
            raise Stopped("其他工作进程正在操作游戏，请先结束该任务，再开启后台。")
        with owned_presentation(hwnd, pid, stopped) as lease, ExitStack() as undo:
            if stopped.is_set() or channel.stopped:
                return
            if _game() != (hwnd, pid) or user32.IsIconic(hwnd):
                raise Stopped("游戏窗口已更换或最小化，请重新开启后台。")
            foreground = user32.GetForegroundWindow()
            if not foreground or window_pid(foreground) == pid:
                raise Stopped("请切换到行商面板或其他应用，再开启后台。")
            presentation, audio, count = prepare_presentation(
                hwnd, pid, stopped, undo, lambda msg: channel.publish("starting", msg)
            )
            if presentation != "hidden" or _game_tucked(hwnd) is not True:
                raise Stopped("未能核实游戏窗口已收起。")
            try:
                if stopped.is_set() or channel.stopped:
                    return
                lease.ready(count)
                channel.publish(
                    "ready",
                    "游戏已收起，检测到声音后会自动静音。"
                    if not count
                    else "游戏已收起并静音。",
                )
                while not stopped.wait(0.5):
                    if _game_tucked(hwnd) is not True:
                        raise Stopped("游戏窗口的收起状态已改变，正在结束后台。")
                    latest = audio.mute()
                    if latest != count:
                        count = latest
                        lease.set_audio(count)
            finally:
                channel.publish(
                    "stopping", "正在等待任务释放输入，随后恢复游戏窗口和声音…"
                )
                lease.drain()
    finally:
        stopped.set()
        watcher.join()
        parent.Close()


def main(argv):
    if not features.BACKGROUND_AVAILABLE:
        print(features.BACKGROUND_DISABLED, file=sys.stderr, flush=True)
        return 1
    if len(argv) != 5:
        return 2
    channel = Channel(argv[0])
    try:
        serve(channel, *map(int, argv[1:]))
    except Exception as error:
        channel.publish("error", str(error))
        return 1
    else:
        channel.publish("off", "")
        return 0
    finally:
        channel.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

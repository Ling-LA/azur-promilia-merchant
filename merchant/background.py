"""Run tasks against one Windows game window without desktop-wide input."""

import ctypes as ct
from ctypes import wintypes as wt
from contextlib import ExitStack, contextmanager
import os
import subprocess
import sys
import time

from PIL import Image

from .task_events import step
from .vision import ROOT
from .window import (
    Game,
    REFERENCE_SIZE,
    StopRequested,
    Stopped,
    map_pixel,
    normalize_frame,
    user32,
)


def window_pid(hwnd):
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(wt.HWND(hwnd), ct.byref(pid))
    return pid.value


class BackgroundGame(Game):
    def __init__(self):
        super().__init__()
        self.pid = window_pid(self.hwnd)
        self.controller = None
        self.guardian = None
        self.settings_stamp = None
        self.check_at = 0
        self.pointer = (0, 0)
        self.dragging = False

    def foreground(self, *, reconnect=False):
        return (
            self.pid != 0
            and window_pid(self.hwnd) == self.pid
            and user32.FindWindowW("UnityWndClass", "AzurPromilia") == self.hwnd
        )

    def check_stop(self):
        super().check_stop()
        if self.guardian is not None and self.guardian.poll() is not None:
            raise Stopped("后台窗口或声音控制已结束，任务停止")
        if self.guardian is not None and time.monotonic() >= self.check_at:
            from .strategy import saved_settings

            self.check_at = time.monotonic() + 0.4
            path = ROOT / "policy.json"
            stamp = path.stat().st_mtime_ns if path.exists() else 0
            if stamp != self.settings_stamp:
                self.settings_stamp = stamp
                if saved_settings(path).get("background_run") is False:
                    raise StopRequested("后台运行已关闭，正在恢复游戏窗口和声音")

    def check(self):
        self.check_stop()
        if not self.foreground():
            raise Stopped("后台任务绑定的游戏窗口已关闭，请重新开始任务")

    def focus(self):
        self.check()

    def verify_world_controls(self, nav):
        if nav.scene(self.frame()) != "world":
            return
        step("核对后台输入", "正在验证地图按键和返回操作")
        self.hold("M", 0.12)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if nav.scene(self.frame()) in {"map", "catalog", "map_overlap"}:
                break
            self.sleep(0.2)
        else:
            raise Stopped(
                "当前客户端未响应后台地图按键，已停止。可关闭后台运行后使用前台模式"
            )
        for _ in range(3):
            self.hold("ESC", 0.12)
            self.sleep(0.8)
            scene = nav.scene(self.frame())
            if scene == "world":
                return
            if scene not in {"map", "catalog", "map_overlap"}:
                break
        raise Stopped("后台输入未能返回大世界，已停止")

    def open_control(self):
        try:
            from maa.controller import Win32Controller
            from maa.define import (
                MaaWin32InputMethodEnum as Input,
                MaaWin32ScreencapMethodEnum as Capture,
            )
            from maa.tasker import Tasker
            import pycaw.pycaw  # noqa: F401
        except (ImportError, OSError) as error:
            raise Stopped(
                "后台组件未就绪，请在工具目录运行 python -m pip install -r requirements.txt"
            ) from error
        if user32.IsIconic(self.hwnd):
            raise Stopped("请先还原游戏窗口再启动后台任务")
        Tasker.set_log_dir(str(ROOT / "data" / "background"))
        # Only use the window's compositor surface. Input below is explicitly
        # addressed to the HWND and never falls back to a system input backend.
        for method in (Capture.FramePool, Capture.PrintWindow):
            self.controller = Win32Controller(
                self.hwnd, method, Input.PostMessage, Input.PostMessage
            )
            self.controller.set_screenshot_use_raw_size(True)
            if self.controller.post_connection().wait().succeeded:
                try:
                    self.frame()
                except StopRequested:
                    raise
                except Stopped:
                    continue
                return
        raise Stopped("游戏没有提供可识别的后台画面，请使用窗口模式再试")

    def frame(self):
        self.check()
        job = self.controller.post_screencap()
        deadline = time.monotonic() + 5
        while not job.done:
            self.sleep(0.025)
            if time.monotonic() > deadline:
                raise Stopped("游戏窗口未在 5 秒内提供后台画面")
        data = job.get() if job.succeeded else None
        if (
            data is None
            or not data.size
            or (data[::12, ::12].max(axis=2) > 12).mean() < 0.025
        ):
            raise Stopped("游戏窗口没有提供可识别的后台画面")
        width, height = self.rect()[2:]
        if data.shape[:2] != (height, width):
            raise Stopped("后台画面与游戏客户区尺寸不一致")
        return normalize_frame(Image.fromarray(data[:, :, ::-1]))

    def region(self, box):
        return self.frame().crop(box)

    def message(self, msg, key=0, detail=0, *, releasing=False):
        if not releasing:
            self.check()
        if not self.foreground():
            raise Stopped("游戏窗口已关闭")
        if not user32.PostMessageW(
            wt.HWND(self.hwnd), msg, wt.WPARAM(key), wt.LPARAM(detail)
        ):
            raise Stopped("游戏未接受后台窗口消息，请检查游戏和工具权限")

    def move(self, x, y):
        self.pointer = map_pixel(x, y, REFERENCE_SIZE, self.rect()[2:])
        self.message(0x0200, int(self.dragging), self.position())
        self.sleep(0.06)

    def position(self):
        x, y = self.pointer
        return (x & 0xFFFF) | ((y & 0xFFFF) << 16)

    @contextmanager
    def button_down(self):
        self.message(0x0201, 1, self.position())
        self.dragging = True
        try:
            yield
        finally:
            self.dragging = False
            self.message(0x0202, 0, self.position(), releasing=True)

    def click(self, x, y):
        self.move(x, y)
        with self.button_down():
            self.sleep(0.08)

    def drag(self, start, end, *, hold=0):
        self.move(*start)
        with self.button_down():
            self.sleep(hold)
            for i in range(1, 9):
                self.move(*(round(a + (b - a) * i / 8) for a, b in zip(start, end)))

    def wheel(self, ticks):
        left, top, _, _ = self.rect()
        x, y = self.pointer
        self.message(
            0x020A,
            (ticks * 120 & 0xFFFF) << 16,
            ((left + x) & 0xFFFF) | (((top + y) & 0xFFFF) << 16),
        )

    def turn(self, dx, dy=0):
        w, h = self.rect()[2:]
        x, y = self.pointer
        self.pointer = (
            min(w - 1, max(0, x + round(dx))),
            min(h - 1, max(0, y + round(dy))),
        )
        self.message(0x0200, 0, self.position())

    def hold(self, key, seconds, interrupt=None):
        keys = (key,) if isinstance(key, str) else key
        special = {
            "ESC": 27,
            "SPACE": 32,
            "ENTER": 13,
            "SHIFT": 16,
            "CTRL": 17,
            "TAB": 9,
        }
        with ExitStack() as releases:
            for name in keys:
                vk = ord(name) if len(name) == 1 else special[name]
                detail = 1 | (user32.MapVirtualKeyW(vk, 0) << 16)
                self.message(0x0100, vk, detail)
                releases.callback(
                    self.message, 0x0101, vk, detail | 0xC0000000, releasing=True
                )
            if interrupt is None:
                self.sleep(seconds)
            else:
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    self.sleep(min(0.065, max(0, end - time.monotonic())))
                    if interrupt():
                        return True
        return False

    @contextmanager
    def session(self):
        # The helper owns presentation changes. EOF restores them even when
        # the task worker is forcibly terminated by the OS.
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "merchant.background_display",
                str(self.hwnd),
                str(self.pid),
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as guardian:
            try:
                ready = guardian.stdout.readline().strip()
                if ready != "ready":
                    raise Stopped(ready or "后台窗口与声音设置失败")
                self.guardian = guardian
                # Switching the window to a layered surface replaces its DWM
                # backing surface. Bind the capture pool after that change.
                self.open_control()
                step("后台运行", "游戏画面已隐藏，声音已静音，输入定向到游戏窗口")
                yield self
            finally:
                self.guardian = None
                guardian.stdin.close()
                result = guardian.wait()
                if result:
                    detail = guardian.stdout.read().strip()
                    if detail:
                        raise Stopped(detail)

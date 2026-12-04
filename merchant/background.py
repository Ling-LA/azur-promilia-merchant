"""Run tasks against one Windows game window without desktop-wide input."""

import ctypes as ct
from ctypes import wintypes as wt
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
import os
from queue import Empty, Queue
import subprocess
import sys
import threading
import time

from PIL import Image

from . import background_alignment as alignment
from . import features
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


def audio_status(count):
    if not count:
        return "尚未检测到游戏音频会话，正在监听"
    return f"已核实 {count} 个游戏音频会话静音"


class _BackgroundFocusChanged(Stopped):
    pass


def other_window_has_focus(game):
    if not game.pid:
        return False
    # During a normal switch Windows can briefly return NULL or a window
    # that has just been destroyed. Only retry that indeterminate state.
    for attempt in range(11):
        foreground = user32.GetForegroundWindow()
        if foreground == game.hwnd:
            return False
        foreground_pid = window_pid(foreground) if foreground else 0
        if foreground_pid:
            return foreground_pid != game.pid
        if attempt < 10:
            time.sleep(0.01)
    return False


def wait_for_background(game):
    if other_window_has_focus(game):
        return
    step("等待后台输入自检", "请切换到要使用的其他窗口，游戏保持打开")
    deadline = time.monotonic() + 6
    while not other_window_has_focus(game):
        game.check_stop()
        if time.monotonic() >= deadline:
            raise Stopped("后台输入自检未通过：未确认其他窗口持有前台，已停止")
        time.sleep(0.1)


@contextmanager
def background_probe(game):
    wait_for_background(game)
    game.checking_background_input = True
    try:
        yield
        if not other_window_has_focus(game):
            raise _BackgroundFocusChanged
        game.check()
    except _BackgroundFocusChanged:
        # Release held input on the way out before waiting for any focus change.
        game.checking_background_input = False
        wait_for_background(game)
        raise Stopped("后台输入自检期间前台发生切换，已作废本次界面回执") from None
    finally:
        game.checking_background_input = False


class BackgroundGame(Game):
    uses_background_touch = True

    def __init__(self):
        if not features.BACKGROUND_AVAILABLE:
            raise Stopped(features.BACKGROUND_DISABLED)
        super().__init__()
        self.pid = window_pid(self.hwnd)
        self.controller = None
        self.guardian = None
        self.display_stop = None
        self.settings_stamp = None
        self.check_at = 0
        self.pointer = (0, 0)
        self.dragging = False
        self.holding_keys = False
        self.checking_background_input = False
        self.uses_aligned_pointer = False

    def foreground(self, *, reconnect=False):
        return (
            self.pid != 0
            and window_pid(self.hwnd) == self.pid
            and user32.FindWindowW("UnityWndClass", "AzurPromilia") == self.hwnd
        )

    def check_stop(self):
        super().check_stop()
        if self.display_stop:
            raise StopRequested(self.display_stop)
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
        if user32.IsIconic(self.hwnd):
            raise StopRequested("游戏窗口已最小化，后台任务已停止")
        if self.checking_background_input and not other_window_has_focus(self):
            raise _BackgroundFocusChanged

    def focus(self):
        self.check()

    def verify_world_controls(self, nav, *, gathering=False):
        with background_probe(self):
            from .navigation import HUB_ORDER_SHORTCUT, MAP_SCENES

            def observe():
                frame = self.frame()
                scene = nav.scene(frame)
                if scene in {"home_reward", "home_level", "daily_gift", "item_reward"} or nav.item_receipt(frame):
                    raise Stopped("后台输入自检遇到领取或奖励界面，已停止")
                return frame, scene

            frame, start_scene = observe()
            if start_scene == "unknown":
                raise Stopped("后台输入自检未能识别当前游戏界面，已停止")

            def wait_change(previous, expected, key, target=None):
                start = time.monotonic()
                seen = {}
                while True:
                    frame, scene = observe()
                    if scene in expected and (
                        scene != "hub" or nav.hub_order_shortcut(frame)
                    ):
                        return scene
                    seen[scene] = seen.get(scene, 0) + 1
                    timeout = 12 if "unknown" in seen else 5
                    if scene not in expected | {previous, "unknown"} or time.monotonic() - start >= timeout:
                        if target is not None:
                            reason = f"后台输入自检未通过：{key}后未能{target}，已停止。可关闭后台运行后使用前台模式"
                        elif key == "M" and seen.keys() == {"world"}:
                            reason = "当前客户端未响应后台地图按键，已停止。可关闭后台运行后使用前台模式"
                        else:
                            reason = f"后台 {key} 后未能确认{'地图' if key == 'M' else '离开原地图层'}，已停止"
                        summary = '、'.join(f"{name}×{count}" for name, count in seen.items())
                        detail = f"{reason}（原界面 {previous}，观察到 {summary}）"
                        if isinstance(frame, Image.Image):
                            path = ROOT / "data/background/last_input_probe.jpg"
                            try:
                                path.parent.mkdir(parents=True, exist_ok=True)
                                frame.convert("RGB").save(path, quality=85)
                                detail += f"，末帧已保存至 {path.name}"
                            except OSError as error:
                                detail += f"，末帧保存失败：{error}"
                        raise Stopped(detail)
                    self.sleep(0.2)

            if start_scene in {"hub", "orders", "market"}:
                if start_scene == "hub" and not nav.hub_order_shortcut(frame):
                    raise Stopped("后台输入自检未能确认家园中枢的看板入口，任务已停止")
                step("核对后台输入", "正在核对家园中枢看板入口和返回操作")
                if start_scene != "hub":
                    nav.close_home_panel(start_scene)
                    wait_change(start_scene, {"hub"}, "点击关闭按钮", "返回家园中枢")
                nav.click(*HUB_ORDER_SHORTCUT)
                wait_change("hub", {"orders"}, "点击看板入口", "打开订单看板")
                if start_scene == "orders":
                    return
                nav.close_home_panel("orders")
                wait_change("orders", {"hub"}, "点击看板关闭按钮", "返回家园中枢")
                return

            if start_scene not in MAP_SCENES | {"world", "menu"}:
                raise Stopped(f"后台输入自检在 {start_scene} 没有可核实的无消耗导航操作，已停止")
            if self.uses_aligned_pointer is True:
                if gathering:
                    # Gathering reads its starting stock from the catalogue.
                    # Verify that real transition once and leave the task there.
                    step("核对后台输入", "通过采集图鉴入口核对后台操作，随后读取库存")
                    if start_scene == "catalog":
                        nav.go("map", allow_overlap=True)
                    nav.go("catalog")
                    return
                step("核对后台输入", "正在通过可见控件验证大世界、地图和返回操作")
                if start_scene != "world":
                    nav.go("world")
                nav.go("map")
                nav.go("world")
                return
            step("核对后台输入", "正在验证地图按键和返回操作")
            scene = start_scene
            if scene == "world":
                self.hold("M", 0.12)
                scene = wait_change("world", MAP_SCENES, "M")
            visited = set()
            while scene != "world":
                if scene in visited:
                    raise Stopped(f"后台返回操作再次进入 {scene}，未回到大世界，已停止")
                visited.add(scene)
                self.hold("ESC", 0.12)
                expected = {"world"} if scene == "menu" else (MAP_SCENES - {scene}) | {"world"}
                scene = wait_change(scene, expected, "ESC")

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
        self.uses_aligned_pointer = alignment.hidden_windowed(self.hwnd)
        if self.guardian is not None and not self.uses_aligned_pointer:
            raise Stopped("游戏窗口尚未确认收起并可移动，请检查后台页的状态。")
        # The transparent mode sends only native mouse messages. Maa's message
        # backend also sends activation and focus messages to the target thread.
        mouse = Input.Null if self.uses_aligned_pointer else Input.AnchoredTouch
        # The panel projects through DWM. For task OCR, PrintWindow reads only
        # this client without starting a Windows Graphics Capture border.
        self.controller = Win32Controller(self.hwnd, Capture.PrintWindow, mouse, Input.Null)
        self.controller.set_screenshot_use_raw_size(True)
        if not self.controller.post_connection().wait().succeeded:
            raise Stopped("无法读取游戏窗口画面，请在游戏设置选择窗口模式后重试。")
        self.frame()

    def frame(self):
        deadline = time.monotonic() + 12
        while True:
            self.check()
            job = self.controller.post_screencap()
            until = min(deadline, time.monotonic() + 5)
            while not job.done:
                if time.monotonic() >= until:
                    raise Stopped("游戏窗口没有及时提供后台画面")
                self.sleep(0.025)
            data = job.get() if job.succeeded else None
            self.check()
            if (
                data is not None
                and data.size
                and (data[::12, ::12].max(axis=2) > 12).mean() >= 0.025
            ):
                width, height = self.rect()[2:]
                if data.shape[:2] == (height, width):
                    frame = normalize_frame(Image.fromarray(data[:, :, ::-1]))
                    self.check()
                    return frame
                reason = "后台画面与游戏客户区尺寸不一致"
            else:
                reason = "游戏窗口没有提供可识别的后台画面"
            # A map transition can temporarily produce black frames or old
            # surface dimensions. Never extend an input to wait for capture.
            if self.dragging or self.holding_keys or time.monotonic() >= deadline:
                raise Stopped(reason)
            self.sleep(0.18)

    def region(self, box):
        return self.frame().crop(box)

    def message(self, msg, key=0, detail=0, *, releasing=False):
        if releasing:
            if not self.foreground():
                raise Stopped("游戏窗口已关闭")
        else:
            self.check()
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
        self.check()
        self.pointer = map_pixel(x, y, REFERENCE_SIZE, self.rect()[2:])
        if self.uses_aligned_pointer:
            with alignment.directed_input(self, self.pointer, other_window_has_focus) as (send, follow):
                send(alignment.MOVE, self.pointer)
                alignment.follow_for(0.02, follow)
                send(alignment.LEFT_DOWN, self.pointer)
                alignment.follow_for(0.08, follow)
            return
        self.wait_touch(self.controller.post_click(*self.pointer))

    def wait_touch(self, job, *, release=False):
        deadline = time.monotonic() + 5
        while not job.done and time.monotonic() < deadline:
            if not release:
                self.check()
            time.sleep(0.02)
        if not job.done or not job.succeeded:
            raise Stopped("游戏定向触摸未能完成，请检查后台窗口与工具权限")
        if not release:
            self.check()

    def tap_left(self):
        with self.button_down():
            self.sleep(0.08)

    def hold_left_at(self, x, y, seconds):
        """Hold the primary button at a reference point in the collected window."""
        self.check()
        if not self.uses_aligned_pointer:
            raise Stopped("当前窗口未启用后台定向长按")
        self.pointer = map_pixel(x, y, REFERENCE_SIZE, self.rect()[2:])
        with alignment.directed_input(self, self.pointer, other_window_has_focus) as (send, follow):
            send(alignment.MOVE, self.pointer)
            send(alignment.LEFT_DOWN, self.pointer)
            alignment.follow_for(seconds, follow)

    def drag(self, start, end, *, hold=0):
        self.check()
        size = self.rect()[2:]
        first = map_pixel(*start, REFERENCE_SIZE, size)
        last = map_pixel(*end, REFERENCE_SIZE, size)
        self.pointer = first
        self.dragging = True
        try:
            if self.uses_aligned_pointer:
                with alignment.directed_input(self, first, other_window_has_focus) as (send, follow):
                    send(alignment.MOVE, first)
                    send(alignment.LEFT_DOWN, first)
                    alignment.follow_for(max(0.06, hold), follow)
                    for i in range(1, 9):
                        point = tuple(round(a + (b - a) * i / 8) for a, b in zip(first, last))
                        send(alignment.MOVE, point)
                        alignment.follow_for(0.06, follow)
            elif hold:
                try:
                    self.wait_touch(self.controller.post_touch_down(*first))
                    self.sleep(hold)
                    for i in range(1, 9):
                        point = tuple(round(a + (b - a) * i / 8) for a, b in zip(first, last))
                        self.wait_touch(self.controller.post_touch_move(*point))
                        self.sleep(0.06)
                finally:
                    self.wait_touch(self.controller.post_touch_up(), release=True)
            else:
                self.wait_touch(self.controller.post_swipe(*first, *last, 480))
            self.pointer = last
        finally:
            self.dragging = False

    def scroll(self, x, y, ticks):
        if not self.uses_aligned_pointer:
            return super().scroll(x, y, ticks)
        self.pointer = map_pixel(x, y, REFERENCE_SIZE, self.rect()[2:])
        with alignment.directed_input(self, self.pointer, other_window_has_focus, wheel_only=True) as (send, _):
            send(alignment.WHEEL, self.pointer, ticks)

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
            self.holding_keys = True
            releases.callback(setattr, self, "holding_keys", False)
            self.held_walk = tuple(k for k in keys if k in ("W", "A", "S", "D"))
            releases.callback(setattr, self, "held_walk", ())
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
            startup = Queue()
            started = threading.Event()
            errors = []

            def read_status():
                received = False
                try:
                    for line in guardian.stdout:
                        line = line.strip()
                        prefix, _, detail = line.partition(" ")
                        if prefix == "display":
                            step("游戏显示", detail)
                        elif received and prefix == "stop":
                            self.display_stop = detail or "面板后台已关闭。"
                        elif not received and line:
                            received = True
                            startup.put(line)
                            started.wait()
                        elif prefix == "audio" and detail.isdecimal():
                            print(audio_status(int(detail)), flush=True)
                        elif line:
                            errors.append(line)
                finally:
                    if not received:
                        startup.put("")

            monitor = threading.Thread(target=copy_context().run, args=(read_status,), daemon=True)
            monitor.start()
            self.guardian = guardian
            self.display_stop = None
            prepared = False
            try:
                # F8 and the switch also apply while acquiring the display lease.
                while True:
                    try:
                        ready = startup.get(timeout=0.15)
                        break
                    except Empty:
                        self.check_stop()
                fields = ready.split()
                if (
                    len(fields) != 3
                    or fields[0] != "ready"
                    or fields[1] not in {"visible", "hidden"}
                    or not fields[2].isdecimal()
                ):
                    raise Stopped(ready or "后台窗口与声音设置失败")
                prepared = True
                # Switching the window to a layered surface replaces its DWM
                # backing surface. Bind the capture pool after that change.
                self.open_control()
                presentation = (
                    "游戏保留原窗口，可由其他窗口遮盖"
                    if fields[1] == "visible" else "游戏画面已隐藏"
                )
                step("后台运行", f"{presentation}，{audio_status(int(fields[2]))}，输入定向到游戏窗口")
                started.set()
                yield self
            finally:
                started.set()
                self.guardian = None
                try:
                    if self.controller is not None and not self.uses_aligned_pointer:
                        self.wait_touch(self.controller.post_inactive(), release=True)
                finally:
                    self.controller = None
                    guardian.stdin.close()
                    result = guardian.wait()
                monitor.join()
                self.display_stop = None
                if result and errors:
                    raise Stopped("，".join(errors))
                if result and prepared:
                    raise Stopped("后台守护进程异常退出，未能核实游戏窗口和声音的恢复")

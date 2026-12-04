"""Recognize the title screen and free login overlays before resuming a task."""

import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .daily_gift import GIFT_CLOSE
from .facility import Facility
from .game_launch import configured_entry, game_open, launch, official_entry
from .map_close import keep_resource_tracking_button, top_right_close_button
from .navigation import Navigation, SceneUnavailable
from .task_events import step
from .vision import ASSETS
from .window import FocusLost, GameNotRunning, StopRequested, user32


ENTER = {
    "开始旅程",
    "进入游戏",
    "点击进入游戏",
    "点击屏幕进入游戏",
    "点击任意处进入游戏",
    "点击任意位置进入游戏",
    "开始游戏",
}
CLAIM = {
    "领取",
    "立即领取",
    "领取奖励",
    "一键领取",
    "点击领取",
    "点击任意处领取",
    "点击空白处领取",
}
CLOSE = {"关闭", "点击空白处关闭", "点击任意处关闭", "点击空白处继续", "点击任意处继续"}
GIFT_TITLES = (
    "月卡",
    "每日补给",
    "每日赠礼",
    "登录奖励",
    "签到奖励",
    "每日奖励",
    "每日登录",
    "来自星海的礼赠",
)
NOTICE_TITLES = {
    "活动公告",
    "游戏公告",
    "更新公告",
    "活动通知",
    "公告",
    "限时活动",
    "活动详情",
}


@lru_cache(maxsize=1)
def _title_templates():
    with np.load(ASSETS / "login_title.npz") as source:
        return dict(source)


def journey_button(frame):
    gray = np.asarray(frame.resize((960, 540), Image.Resampling.BICUBIC).convert("L"))
    for key, x, y in (("age", 27, 460), ("start", 447, 435)):
        ref = _title_templates()[key]
        h, w = ref.shape
        region = gray[y - 6 : y + h + 6, x - 8 : x + w + 8]
        result = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, offset = cv2.minMaxLoc(result)
        if score < 0.75 or region.max() - int(region.min()) < 50:
            return None
    return round((x - 8 + offset[0] + w / 2) * 2560 / 960), round(
        (y - 6 + offset[1] + h / 2) * 1440 / 540
    )


@lru_cache(maxsize=1)
def _defeat_title():
    with Image.open(ASSETS / "challenge-failed-title.png") as image:
        return np.asarray(image.convert("L"))


def revive_button(nav, frame):
    """Find the single labelled revive control on the challenge-failed screen."""
    small = frame.resize((960, 540), Image.Resampling.BICUBIC).convert("L")
    title = np.asarray(small.crop((318, 126, 643, 181)))
    score = cv2.matchTemplate(title, _defeat_title(), cv2.TM_CCOEFF_NORMED).max()
    if score < 0.87:
        return None
    labels = list(nav.labels(frame, (990, 1015, 1535, 1115)))
    if len(labels) == 1:
        label, (x, y) = labels[0]
        if label == "复苏" and 1195 <= x <= 1335 and 1025 <= y <= 1105:
            return x, y
    return None


class LauncherRequired(SceneUnavailable):
    """The client explicitly asked to start through its official launcher."""

    def __init__(self, point):
        super().__init__("客户端提示「请使用启动器启动游戏」")
        self.point = point


@lru_cache(maxsize=1)
def _launcher_prompt_templates():
    with np.load(ASSETS / "login-launcher-prompt.npz") as source:
        return dict(source)


def launcher_required_button(nav, frame):
    """Return 确定 only on the named startup dialog with 退出 on its left."""
    if not isinstance(frame, Image.Image) or abs(frame.width / frame.height - 16 / 9) > 0.04:
        return None
    gray = frame.convert("L")
    if frame.size != (2560, 1440):
        gray = gray.resize((2560, 1440), Image.Resampling.BICUBIC)
    if gray.getpixel((1400, 886)) - gray.getpixel((1670, 892)) < 90:
        return None
    small = np.asarray(gray.resize((1280, 720), Image.Resampling.BICUBIC))
    for name, x, y in (("title", 369, 289), ("exit", 708, 438), ("confirm", 885, 437)):
        glyph = _launcher_prompt_templates()[name]
        h, w = glyph.shape
        area = small[y - 4:y + h + 4, x - 5:x + w + 5]
        _, score, _, offset = cv2.minMaxLoc(cv2.matchTemplate(area, glyph, cv2.TM_CCOEFF_NORMED))
        if score < 0.87:
            return None
    # Windows OCR segments the same line differently at small client sizes.
    for box in ((1107, 687, 1454, 775), (680, 540, 1884, 947)):
        if any(label == "请使用启动器启动游戏" and 1190 <= cx <= 1370 and 695 <= cy <= 760
               for label, (cx, cy) in nav.labels(gray, box)):
            return 2 * (x - 5 + offset[0]) + w, 2 * (y - 4 + offset[1]) + h
    return None


def check_launch_stop():
    path = os.environ.get("MERCHANT_STOP_FILE")
    if user32.GetAsyncKeyState(0x77) & 0x8001 or (path and os.path.isfile(path)):
        raise StopRequested("已停止等待游戏启动")


def attach_game(factory, cfg):
    try:
        return factory(), False
    except GameNotRunning:
        entry = configured_entry(cfg)
        if entry is None:
            raise SceneUnavailable(
                "未找到游戏客户端或官方启动器，请在面板左下角选择启动入口"
            ) from None

    check_launch_stop()
    step("启动游戏", f"正在打开 {entry.name}")
    result = launch(entry, lambda msg: step("启动游戏", msg), check_stop=check_launch_stop)
    check_launch_stop()
    try:
        return factory(), True
    except GameNotRunning:
        raise SceneUnavailable(result) from None


def recover_with_launcher(game, reader, required, cfg, report, *, release=None):
    from .background import window_pid

    check_launch_stop()
    hwnd, pid = game.hwnd, window_pid(game.hwnd)

    def same_client():
        return pid and user32.FindWindowW("UnityWndClass", "AzurPromilia") == hwnd and window_pid(hwnd) == pid

    if not same_client() or not game.foreground():
        raise SceneUnavailable("客户端或焦点已切换，未确认启动器提示")
    point = launcher_required_button(Navigation(game, reader), game.frame())
    if not point or max(abs(a - b) for a, b in zip(point, required.point)) > 12:
        raise SceneUnavailable("启动器提示已变化，未点击客户端按钮")
    if not same_client() or not game.foreground():
        raise SceneUnavailable("客户端或焦点已切换，未确认启动器提示")
    game.click(*point)
    report("已确认「请使用启动器启动游戏」，正在等待原客户端退出")
    if release:
        release()
    deadline = time.monotonic() + 15
    while user32.IsWindow(hwnd) and window_pid(hwnd) == pid:
        check_launch_stop()
        if time.monotonic() >= deadline:
            raise SceneUnavailable("按确定后原客户端仍在运行，已停止启动器接手")
        time.sleep(0.2)
    check_launch_stop()
    report("原客户端已退出，正在通过官方启动器启动游戏")
    result = launch(official_entry(cfg), report, check_stop=check_launch_stop)
    check_launch_stop()
    if not game_open():
        raise SceneUnavailable(result)
    return result


def launch_from_panel(entry, cfg, report):
    """The Start button observes the title screen without advancing login."""
    from .ocr import OCR
    from .vision import Reader
    from .window import Game

    result = launch(entry, report, check_stop=check_launch_stop)
    if not game_open() or entry.name.lower() != "azurpromilia.exe":
        return result
    ocr = OCR()
    try:
        reader = Reader(ocr)
        for attempt in range(2):
            game = Game()
            nav = Navigation(game, reader)
            previous = None
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                check_launch_stop()
                if not game.foreground():
                    previous = None
                    time.sleep(0.25)
                    continue
                try:
                    frame = game.frame()
                except FocusLost:
                    previous = None
                    continue
                point = launcher_required_button(nav, frame)
                if point and previous and max(abs(a - b) for a, b in zip(point, previous)) <= 12:
                    if attempt:
                        raise SceneUnavailable("官方启动后仍提示使用启动器，已停止重复启动")
                    recover_with_launcher(game, reader, LauncherRequired(point), cfg, report)
                    break
                if not point and (journey_button(frame) or nav.scene(frame) != "unknown"):
                    return "已确认游戏客户端画面"
                previous = point
                time.sleep(0.45)
            else:
                return "已检测到游戏窗口，尚未核实登录画面，请查看客户端"
    finally:
        ocr.close()


def login_action(labels, scene, close_point=None):
    """Require a known context and a visible action. Coordinates are client-relative."""
    labels = [(text.replace(" ", ""), pos) for text, pos in labels]
    headings = [text for text, (_, y) in labels if 55 <= y <= 830]
    if any(
        any(
            key in text
            for key in ("验证码", "账号密码", "扫码登录", "实名认证", "用户协议与隐私")
        )
        for text, _ in labels
    ):
        return "等待手动登录", None
    if scene == "unknown":
        for text, pos in labels:
            if text in ENTER and pos[1] >= 720:
                return "进入游戏", pos
    gift = scene == "daily_gift" or any(
        any(title in text for title in GIFT_TITLES) for text in headings
    )
    notice = any(text in NOTICE_TITLES for text in headings)
    if not (gift or notice):
        return None
    purchase = any(
        any(key in text for key in ("购买", "续费", "支付", "充值", "解锁高级"))
        for text, _ in labels
    )
    actions = [
        (text, pos) for text, pos in labels if 300 <= pos[0] <= 2380 and pos[1] >= 630
    ]
    if gift and not purchase:
        for text, pos in actions:
            if text in CLAIM:
                return "领取登录奖励", pos
    for text, pos in actions:
        if text in CLOSE:
            return "关闭登录弹窗", pos
    if scene == "daily_gift":
        return "关闭星海礼赠", GIFT_CLOSE
    if close_point:
        return "关闭登录弹窗", close_point
    return "等待识别弹窗按钮", None


def enter_game(game, reader, *, timeout=150, already_running=False):
    facility = Facility(game, reader, None)
    nav = Navigation(game, reader, facility)
    facility.nav = nav
    deadline = time.monotonic() + timeout
    if not already_running:
        step("等待进入游戏", "正在识别登录画面和活动弹窗")
    focus_attempts = 0
    while time.monotonic() < deadline:
        try:
            return _wait_for_entry(game, nav, deadline, already_running)
        except FocusLost:
            step("等待游戏窗口", "客户端正在切换窗口，回到游戏后继续")
            retry_at = time.monotonic() + 2
            while not game.foreground(reconnect=True) and time.monotonic() < deadline:
                game.check_stop()
                if (
                    not already_running
                    and game.hwnd
                    and focus_attempts < 2
                    and time.monotonic() >= retry_at
                ):
                    focus_attempts += 1
                    try:
                        game.focus()
                    except FocusLost:
                        retry_at = time.monotonic() + 5
                time.sleep(0.2)
    raise SceneUnavailable("客户端尚未恢复前台，请查看游戏窗口")


def _wait_for_entry(game, nav, deadline, already_running):
    observed = last_click = None
    frame = None
    scene = "unknown"
    ready_since = clicked_at = 0
    attempts = 0
    announced = ""
    while time.monotonic() < deadline:
        frame = game.frame()
        scene = nav.scene(frame)
        journey = journey_button(frame)
        if (
            already_running
            and not journey
            and scene
            not in {
                "unknown",
                "world",
                "daily_gift",
                "item_reward",
            }
        ):
            return
        if scene == "unknown" and (launcher_button := launcher_required_button(nav, frame)):
            action = ("需要官方启动器", launcher_button)
        elif scene == "unknown" and (revive := revive_button(nav, frame)):
            action = ("战败复苏", revive)
        elif journey:
            action = ("进入游戏", journey)
        elif scene == "unknown" and (keep_tracking := keep_resource_tracking_button(frame)):
            action = ("保留采集物追踪", keep_tracking)
        elif scene == "item_reward" or (scene == "unknown" and nav.item_receipt(frame)):
            action = ("确认领取结果", (1280, 1200))
        else:
            labels = list(nav.labels(frame, (0, 0, 2560, 1440)))
            action = login_action(labels, scene, top_right_close_button(frame))
        if already_running and action is None and scene != "unknown":
            return
        already_running = False
        now = time.monotonic()
        if action is None and scene not in {"unknown", "daily_gift"}:
            if observed != scene:
                ready_since = now
            elif now - ready_since >= 2:
                step("进入游戏", "已确认游戏界面就绪，继续原任务", state="成功")
                return
            observed = scene
        elif action is None:
            observed = None
        else:
            meaning, point = action
            if meaning == "等待手动登录":
                raise SceneUnavailable(
                    "游戏要求登录、验证或同意协议，请完成后再开始任务"
                )
            # Observe the same button twice. A static popup gets at most two clicks.
            stable = (
                observed is not None
                and isinstance(observed, tuple)
                and observed[0] == meaning
            )
            if (
                point
                and stable
                and observed[1]
                and max(abs(a - b) for a, b in zip(point, observed[1])) <= 18
            ):
                if meaning == "需要官方启动器":
                    raise LauncherRequired(point)
                if meaning == "战败复苏" and last_click == meaning:
                    if now - clicked_at >= 8:
                        raise SceneUnavailable("点击复苏后游戏仍停在战败页，请核对游戏画面")
                elif last_click != meaning or now - clicked_at >= 3:
                    attempts = attempts + 1 if last_click == meaning else 1
                    if attempts > 2:
                        raise SceneUnavailable(
                            f"两次操作后仍停在「{meaning}」，请核对游戏画面"
                        )
                    step(meaning, "已连续确认按钮，正在点击")
                    game.click(*point)
                    clicked_at, last_click = now, meaning
            elif meaning != announced:
                step("识别登录画面", meaning)
                announced = meaning
            observed = action
        game.sleep(0.45)
    detail = f"等待进入游戏超时，最后识别场景为 {scene}，请查看登录、更新或活动弹窗"
    stop_file = os.environ.get("MERCHANT_STOP_FILE")
    if frame is not None and stop_file:
        snapshot = Path(stop_file).with_name("entry-timeout.png")
        try:
            frame.save(snapshot)
            detail += f"，已保存画面到 {snapshot}"
        except OSError:
            pass
    raise SceneUnavailable(detail)

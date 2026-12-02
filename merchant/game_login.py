"""Recognize the title screen and free login overlays before resuming a task."""

import os
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .daily_gift import GIFT_CLOSE
from .game_launch import game_entry, launch
from .map_close import top_right_close_button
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


def attach_game(factory, cfg):
    try:
        return factory(), False
    except GameNotRunning:
        entry = game_entry(cfg.get("game_entry"))
        if entry is None:
            raise SceneUnavailable(
                "尚未找到游戏，请先在面板左下角选择启动入口"
            ) from None

    def check_stop():
        path = os.environ.get("MERCHANT_STOP_FILE")
        if user32.GetAsyncKeyState(0x77) & 0x8001 or (path and os.path.isfile(path)):
            raise StopRequested("已停止等待游戏启动")

    check_stop()
    step("启动游戏", f"正在打开 {entry.name}")
    result = launch(entry, lambda msg: step("启动游戏", msg), check_stop=check_stop)
    check_stop()
    try:
        return factory(), True
    except GameNotRunning:
        raise SceneUnavailable(result) from None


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
    nav = Navigation(game, reader)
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
        if journey:
            action = ("进入游戏", journey)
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
                if last_click != meaning or now - clicked_at >= 3:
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
    raise SceneUnavailable("等待进入游戏超时，请查看登录、更新或活动弹窗")

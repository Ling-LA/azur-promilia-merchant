import ctypes as ct
from ctypes import wintypes as wt
import json
import re
import time
import uuid

import numpy as np
from PIL import Image

from .vision import ROOT, difference, miniature
from .window import REFERENCE_SIZE, Stopped, map_pixel, user32


PROFILES = ROOT / "profiles"
KEYS = {
    "W": 87,
    "A": 65,
    "S": 83,
    "D": 68,
    "F": 70,
    "E": 69,
    "M": 77,
    "B": 66,
    "ESC": 27,
    "SPACE": 32,
    "ENTER": 13,
    "TAB": 9,
}


def recipes():
    result = {}
    for f in sorted((PROFILES / "routes").glob("*.json")):
        route = json.loads(f.read_text(encoding="utf-8-sig"))
        if (
            route["item"] in result
            or type(route["yield"]) is not int
            or route["yield"] < 1
        ):
            raise ValueError(f"路线名称重复或产量错误：{f.name}")
        if not route.get("steps") or any(
            type(v) is not int or v < 1 for v in route.get("inputs", {}).values()
        ):
            raise ValueError(f"路线步骤或配方数量错误：{f.name}")
        route["_dir"] = f.parent
        result[route["item"]] = route
    return result


def cursor(game):
    x, y, w, h = game.rect()
    p = wt.POINT()
    if not user32.GetCursorPos(ct.byref(p)):
        raise Stopped("无法读取当前鼠标位置")
    return map_pixel(p.x - x, p.y - y, (w, h), REFERENCE_SIZE)


def label_box(x, y):
    x, y = max(100, min(2460, x)), max(32, min(1408, y))
    return x - 100, y - 32, x + 100, y + 32


def teach(game, reader, item, yield_qty, inputs, slot, need, kind):
    if not re.fullmatch(r"[\w\-·（）() ]{1,48}", item) or yield_qty < 1:
        raise ValueError("材料名称或产量无效")
    if item in recipes():
        raise ValueError("该材料已有路线，请使用新名称或先移走旧配置")
    game.focus()
    start = game.frame()
    board = reader.read(start)
    if board["scene"] != "orders":
        raise Stopped("请从订单看板开始录制")
    icon = None
    if slot is not None:
        order = next(o for o in board["orders"] if o["slot"] == slot - 1)
        cx = order["needs"][need - 1]["center"]
        icon = start.crop((cx - 33, 588, cx + 33, 653))
    version = uuid.uuid4().hex[:12]
    folder = PROFILES / "routes"
    folder.mkdir(parents=True, exist_ok=True)
    bundle = folder / version
    bundle.mkdir()
    steps = []

    def capture_guard(step, frame, xy):
        box = label_box(*xy)
        patch = frame.crop(box)
        if np.asarray(patch.convert("L")).std() < 10:
            raise Stopped("锚点纹理太少，请对准可辨认的按钮文字或图标重新录制")
        filename = f"{len(steps):03}.png"
        patch.save(bundle / filename)
        step.update(box=box, image=version + "/" + filename)
        steps.append(step)

    print(
        "F6 记录并点击指针位置，F7 记录画面检查点，F9 在回到看板后保存，F8 停止。"
        " 移动及交互键会记录，按键前把指针放在能标识当前位置的固定图标上。",
        flush=True,
    )
    print("至少在产出或领取成功时按一次 F7，最后回到订单看板。", flush=True)
    watched = {**KEYS, "click": 0x75, "check": 0x76, "finish": 0x78}
    previous = set()
    held = {}
    last = time.monotonic()
    while True:
        game.check()
        active = {k for k, v in watched.items() if user32.GetAsyncKeyState(v) & 0x8000}
        for k in active - previous:
            gap = min(120, round(time.monotonic() - last, 2))
            if k == "finish":
                if (
                    held
                    or not any(s["action"] == "check" for s in steps)
                    or reader.scene(game.frame()) != "orders"
                ):
                    print("保存需要产出检查点，并且已经返回订单看板。", flush=True)
                    continue
                route = {
                    "item": item,
                    "kind": kind,
                    "yield": yield_qty,
                    "inputs": inputs,
                    "steps": steps,
                }
                if icon:
                    dest = PROFILES / "items"
                    dest.mkdir(exist_ok=True)
                    icon.save(dest / (item + ".png"))
                target = folder / (version + ".json")
                tmp = target.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(route, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                tmp.replace(target)
                return target
            xy = cursor(game)
            if held:
                raise Stopped("录制支持依次按键，请分开记录移动和交互")
            if k in KEYS:
                held[k] = (time.monotonic(), game.frame(), xy, gap)
            else:
                step = {"action": k, "wait": gap, "xy": xy}
                capture_guard(step, game.frame(), xy)
                if k == "click":
                    game.click(*xy)
            last = time.monotonic()
        for k in previous - active:
            if k in held:
                t, frame, xy, gap = held.pop(k)
                seconds = min(60, max(0.06, round(time.monotonic() - t, 2)))
                capture_guard(
                    {"action": "key", "key": k, "seconds": seconds, "wait": gap},
                    frame,
                    xy,
                )
                last = time.monotonic()
        previous = active
        game.sleep(0.025)


def replay(game, route, *, before_action=None):
    for i, step in enumerate(route["steps"], 1):
        game.sleep(step.get("wait", 0.3))
        path = (route["_dir"] / step["image"]).resolve()
        if not path.is_relative_to(route["_dir"].resolve()):
            raise ValueError("路线图片路径超出配置目录")
        with Image.open(path) as im:
            ref = miniature(im)
        end = time.monotonic() + 8
        while difference(miniature(game.frame().crop(step["box"])), ref) > 13:
            if time.monotonic() >= end:
                raise Stopped(f"{route['item']} 第 {i} 步未看到录制的画面")
            game.sleep(0.25)
        if before_action and step["action"] in {"click", "key"}:
            before_action(before_transaction=True)
        if step["action"] == "click":
            game.click(*step["xy"])
        elif step["action"] == "key":
            game.hold(step["key"], step["seconds"])
        elif step["action"] != "check":
            raise ValueError("未知路线操作")

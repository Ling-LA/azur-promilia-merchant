"""Recognise game menus and navigate between home facilities and the world HUD."""

import os
from pathlib import Path
import time

import cv2
import numpy as np

from .vision import ASSETS
from .daily_gift import GIFT_CLOSE, daily_gift_open, daily_gift_page
from .friend_profile import friend_panel_state, friend_profile_open
from .map_close import (
    buildings_back_button, catalog_entry_button, map_close_button, map_close_over_pin, top_right_close_button,
    world_menu_button, world_minimap_button,
)
from .map_place import empty_terrain_point, map_place_panel
from .map_overlap import overlap_rows
from .waypoint import waypoint_details
from .map_target import resource_details
from .window import Stopped


class SceneUnavailable(Stopped):
    """The expected interface or control could not be confirmed."""


class OrderEntryUnavailable(SceneUnavailable):
    """Both clicks on the confirmed hub shortcut left the same control visible."""


def map_layers_ready(frame):
    # The title and close icon appear before the map pins. The pale mountain
    # on the world-map button and the zoom control fade in with the markers.
    return all(
        np.percentile(np.asarray(frame.crop(box).convert("L")), 94) >= 217
        for box in ((2350, 1255, 2470, 1320), (940, 1325, 1050, 1380))
    )


def recipe_depth(frame):
    # Nested material sources have a vertical breadcrumb of recipe portraits.
    # Restrict detection to the measured rail and its regularly spaced rings.
    left, top = 2310, 193
    gray = np.asarray(frame.crop((left, top, 2475, 1408)).convert("L"))
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=84,
        param1=90,
        param2=30,
        minRadius=45,
        maxRadius=62,
    )
    if circles is None:
        return 0
    slots = set()
    for x, y, _ in circles[0]:
        index = round((top + y - 265) / 165)
        if (
            index >= 0
            and abs(left + x - 2393) <= 9
            and abs(top + y - (265 + index * 165)) <= 10
        ):
            slots.add(index)
    depth = 0
    while depth in slots:
        depth += 1
    return depth


# Independent, HUD-fixed landmarks per screen, in reference client pixels.
LANDMARKS = {
    "labor_management": [(117, 38, 268, 90), (2135, 325, 2310, 364)],
    "ranch_management": [(117, 38, 268, 90), (2230, 271, 2427, 311)],
    "world": [(2250, 40, 2300, 90), (2160, 40, 2210, 88)],
    "daily_gift": [(190, 119, 640, 287), (2463, 32, 2521, 88)],
    "market_settlement": [
        (641, 328, 780, 365),  # 出货结算
        (584, 388, 715, 417),  # 昨日总收入
        (1250, 1156, 1323, 1195),  # 确认
    ],
    "market_news": [
        (982, 399, 1152, 435),  # 今日集市行情
        (987, 649, 1102, 686),  # 今日新闻
        (987, 811, 1102, 848),  # 明日预告
    ],
    "menu": [(222, 1270, 282, 1323), (2292, 1277, 2328, 1315)],
    "hub": [(121, 41, 265, 84), (1979, 1327, 2124, 1363)],
    "buildings": [(119, 42, 265, 86), (2171, 452, 2310, 493)],
    "farm_tab": [(119, 42, 265, 86), (2101, 463, 2245, 514)],
    "farm": [(131, 246, 295, 293), (2038, 1338, 2176, 1384)],
    "map": [(122, 42, 265, 86), (2308, 1359, 2472, 1401)],
    "catalog": [(1613, 300, 1703, 326), (424, 594, 464, 636)],
    "tracking_transfer": [(994, 693, 1566, 742), (1640, 859, 1710, 903)],
    "home_reward": [(1193, 444, 1364, 495), (2442, 314, 2513, 387)],
    "home_level": [(1160, 453, 1390, 509), (1190, 729, 1378, 780)],
    "dining": [(99, 202, 277, 272), (2133, 1230, 2219, 1326)],
    "kitchen": [(136, 223, 268, 280), (1085, 207, 1175, 306)],
    "pet": [(2050, 1336, 2174, 1389), (122, 42, 262, 86)],
}

MARKET_CLOSE_BUTTONS = {
    "market_settlement": ("settlement_close", (2070, 188, 2157, 276), (2113, 231)),
    "market_news": ("news_close", (2377, 204, 2459, 288), (2418, 246)),
}
MAP_EDITOR_TEXT = {
    "editor_title": (1953, 61, 2088, 124),  # 标记点
    "editor_name_prompt": (1956, 1208, 2180, 1258),  # 点击输入标记名称
    "editor_create_track": (2006, 1304, 2167, 1365),  # 创建并追踪
    "editor_create": (2330, 1304, 2427, 1365),  # 创建
    "editor_map_heading": (122, 42, 265, 86),  # 冒险地图
}
BUILDING_RECIPE_LABELS = {
    "building_zao": ((1727, 246, 1750, 274), 0.73),  # 造 in 制造, not 作 in 制作
    "building_type": ((1691, 245, 1764, 276), 0.80),
    "building_title": ((140, 231, 259, 274), 0.82),  # 工作室
    "building_close": ((2464, 32, 2518, 87), 0.85),
}
HOME_RECEIPTS = {"home_reward", "home_level"}
HUB_ORDER_SHORTCUT = (2054, 1286)
COLLECTION_RECEIPTS = HOME_RECEIPTS | {"item_reward"}
DISMISSIBLE_OVERLAYS = COLLECTION_RECEIPTS | {"daily_gift", "friend_profile"}
MAP_SCENES = frozenset({
    "map", "catalog", "map_overlap", "map_pin_editor", "map_place_details",
    "resource_details", "waypoint_details",
})
CLOSE_RECEIPT = {
    "home_reward": (2474, 350),
    "home_level": (1990, 1012),
    "item_reward": (1280, 1200),
    "daily_gift": GIFT_CLOSE,
}

# The game renders these small HUD icons with different edges at native 720p.
LANDMARK_SOURCES = {scene: scene for scene in LANDMARKS if scene != "daily_gift"}
LANDMARK_SOURCES.update(menu_720="menu", hub_720="hub")
LANDMARK_SOURCES.update(
    labor_management_540="labor_management", ranch_management_540="ranch_management"
)


def edges(rgb):
    return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 60, 140)


class Navigation:
    def __init__(self, game, reader, facility=None):
        self.g, self.r, self.facility = game, reader, facility
        self.frame_observer = None
        self.board_entries = 0
        with np.load(ASSETS / "navigation.npz") as refs:
            self.refs = dict(refs)
        with np.load(ASSETS / "dispatch_navigation.npz") as refs:
            self.refs.update(refs)
        with np.load(ASSETS / "map_pin_editor.npz") as refs:
            self.refs.update(refs)
        with np.load(ASSETS / "building_recipe.npz") as refs:
            self.refs.update(refs)
        with np.load(ASSETS / "hub_order_entry.npz") as refs:
            self.refs.update(refs)

    def scene(self, frame):
        from .farm_seeds import warehouse_open

        # Both the world hotkeys and a target can be visible behind this pane.
        # The combat observer and collection code must receive a fresh world frame.
        friend_state = friend_panel_state(frame)
        if friend_state is not None:
            return friend_state
        if self.frame_observer is not None:
            self.frame_observer(frame)
        # A late harvest overlay can cover an otherwise identifiable screen.
        receipt = self.home_receipt(frame)
        if receipt is not None:
            return receipt
        if daily_gift_open(frame):
            return "item_reward" if self.item_receipt(frame) else "daily_gift"
        if self.map_pin_editor(frame):
            return "map_pin_editor"
        if warehouse_open(frame):
            return "seed_store"
        scene = self.r.scene(frame)
        if scene in {"map", "unknown"} and map_place_panel(self, frame):
            if waypoint_details(self, frame, map_confirmed=True):
                return "waypoint_details"
            if resource_details(self, frame, map_confirmed=True):
                return "resource_details"
            return "map_place_details"
        if scene != "unknown":
            return "map_overlap" if scene == "map" and overlap_rows(frame) else scene
        if self.building_recipe(frame):
            return "building_recipe"
        for source, name in LANDMARK_SOURCES.items():
            if name not in HOME_RECEIPTS and self.matches_scene(frame, source, name):
                return "map_overlap" if name == "map" and overlap_rows(frame) else name
        # Small client captures soften both map landmarks. The footer text and
        # the aligned popup rows identify this layer even when the title OCR fails.
        if (
            self.landmark(frame, "map1", (2300, 1351, 2480, 1409), threshold=0.44)
            and self.landmark(frame, "map0", (114, 34, 273, 94), threshold=0.44)
            and overlap_rows(frame)
            and any(
                s == "世界地图" for s, _ in self.labels(frame, (2280, 1340, 2500, 1420))
            )
        ):
            return "map_overlap"
        if waypoint_details(self, frame):
            return "waypoint_details"
        if resource_details(self, frame):
            return "resource_details"
        # At native 1024px the two ordinary map landmarks can both fall below
        # their standalone threshold; the visible X is an independent control.
        if map_close_button(frame):
            return "map"
        return self.facility.scene(frame) if self.facility else "unknown"

    def matches_scene(self, frame, source, name):
        for i, (x, y, r, b) in enumerate(LANDMARKS[name]):
            area = edges(np.asarray(frame.crop((x - 8, y - 8, r + 8, b + 8))))
            ref = self.refs[f"{source}{i}"]
            if cv2.matchTemplate(area, ref, cv2.TM_CCORR_NORMED).max() < 0.53:
                return False
        return True

    def home_receipt(self, frame):
        for name in ("home_reward", "home_level"):
            if self.matches_scene(frame, name, name):
                return name
        return None

    def item_receipt(self, frame):
        return self.landmark(
            frame, "reward_title", (1190, 418, 1370, 517)
        ) and self.landmark(frame, "reward_hint", (1125, 1035, 1435, 1121))

    def landmark(self, frame, key, box, threshold=0.72):
        area = edges(np.asarray(frame.crop(box)))
        return bool(
            cv2.matchTemplate(area, self.refs[key], cv2.TM_CCORR_NORMED).max()
            > threshold
        )

    def building_recipe(self, frame):
        # This tab constructs home buildings. Goods use the same book, the
        # same workshop title and a similar-looking 制作 label on the right.
        for key, ((x, y, right, bottom), threshold) in BUILDING_RECIPE_LABELS.items():
            area = np.asarray(
                frame.crop((x - 3, y - 3, right + 3, bottom + 3)).convert("L")
            )
            score = cv2.matchTemplate(area, self.refs[key], cv2.TM_CCOEFF_NORMED).max()
            if score < threshold:
                return False
        tab = np.asarray(
            frame.crop((802, 213, 866, 309)).convert("RGB"), dtype=np.int16
        )
        red, green, blue = tab.transpose(2, 0, 1)
        return np.mean((red - blue > 65) & (red - green > 22)) >= 0.13

    def map_pin_editor(self, frame):
        def printed(key):
            x, y, r, b = MAP_EDITOR_TEXT[key]
            area = np.asarray(frame.crop((x - 7, y - 7, r + 7, b + 7)).convert("L"))
            return (
                cv2.matchTemplate(area, self.refs[key], cv2.TM_CCOEFF_NORMED).max()
                >= 0.78
            )

        if not printed("editor_title"):
            return False
        if not (
            printed("editor_map_heading")
            or self.landmark(frame, "map0", (114, 34, 273, 94), threshold=0.58)
        ):
            return False
        # Typed text replaces the input prompt. The two create captions remain
        # independent evidence even after a name or icon has been changed.
        return (
            sum(
                printed(key)
                for key in (
                    "editor_name_prompt",
                    "editor_create_track",
                    "editor_create",
                )
            )
            >= 2
        )

    def wait(self, expected, timeout=6):
        until = time.monotonic() + timeout
        while True:
            frame = self.g.frame()
            scene = self.scene(frame)
            if scene in expected:
                return frame, scene
            if scene == "unknown" and self.item_receipt(frame):
                scene = "item_reward"
            if scene in DISMISSIBLE_OVERLAYS:
                frame, scene = self.close_home_receipts(scene, expected, frame=frame)
                if scene in expected:
                    return frame, scene
                raise SceneUnavailable(
                    f"关闭弹层后位于 {scene}，未到达 {sorted(expected)}"
                )
            if time.monotonic() >= until:
                raise SceneUnavailable(
                    f"未进入预期界面 {sorted(expected)}，当前 {scene}"
                )
            self.g.sleep(0.18)

    def press(self, key):
        self.g.hold(key, 0.10)
        self.g.sleep(0.45)

    def close_home_panel(self, scene):
        if getattr(self.g, "uses_background_touch", False) is not True:
            self.press("ESC")
            return
        previous = None
        detect = buildings_back_button if scene == "buildings" else top_right_close_button
        for _ in range(2):
            frame = self.g.frame()
            if (scene not in {"hub", "orders", "market", "menu", "buildings"} or self.scene(frame) != scene
                    or self.item_receipt(frame)):
                raise SceneUnavailable("当前场景已变化，未触摸右上关闭按钮")
            point = detect(frame)
            if point is None or (previous is not None and point != previous):
                raise SceneUnavailable("未能连续确认右上关闭按钮的位置")
            previous = point
        self.click(*previous)

    def hub_order_shortcut(self, frame):
        # Check both the home title and the shortcut caption at either supported
        # rendering scale, plus the icon where the click will actually land.
        return any(
            self.matches_scene(frame, source, "hub") for source in ("hub", "hub_720")
        ) and any(
            self.landmark(frame, icon, (2009, 1238, 2101, 1328), threshold=0.53)
            for icon in ("hub_orders_icon", "hub_orders_icon_small")
        )

    def enter_orders_from_hub(self, frame, point=HUB_ORDER_SHORTCUT):
        # The caller has just observed the hub. A late receipt may leave its
        # title and the shortcut visible behind the overlay.
        current = "hub"
        stable = clicks = 0
        deadline = time.monotonic() + 6
        for _ in range(48):
            if current not in DISMISSIBLE_OVERLAYS and self.item_receipt(frame):
                current = "item_reward"
            if current in DISMISSIBLE_OVERLAYS:
                frame, current = self.close_home_receipts(
                    current, {"hub", "orders"}, frame=frame
                )
                stable = 0
                deadline = time.monotonic() + 6
            if current == "orders":
                return frame
            if current not in {"hub", "unknown"}:
                raise SceneUnavailable(f"打开订单看板后位于 {current}，重新识别去向")
            if current == "hub" and self.hub_order_shortcut(frame):
                stable += 1
                if clicks == 0 or stable == 5:
                    if clicks == 2:
                        raise OrderEntryUnavailable(
                            "两次点击后订单看板入口仍在家园中枢"
                        )
                    self.click(*point)
                    clicks += 1
                    stable = 0
                    deadline = time.monotonic() + 6
            else:
                stable = 0
            if time.monotonic() >= deadline:
                break
            self.g.sleep(0.18)
            frame = self.g.frame()
            current = self.scene(frame)
        raise SceneUnavailable("家园订单看板入口或切换后的界面未能稳定确认")

    def leave_hub(self, frame):
        if self.item_receipt(frame):
            _, current = self.close_home_receipts("item_reward", frame=frame)
            if current != "hub":
                return
        for _ in range(2):
            self.close_home_panel("hub")
            still_hub = 0
            for _ in range(10):
                after = self.g.frame()
                current = self.scene(after)
                if current in {"hub", "unknown"} and self.item_receipt(after):
                    _, current = self.close_home_receipts("item_reward", frame=after)
                    still_hub = 0
                if current not in {"hub", "unknown"}:
                    return
                # Hub title and the order-board shortcut must both remain visible
                # across consecutive captures before another Esc can be sent.
                still_hub = still_hub + 1 if current == "hub" else 0
                if still_hub == 5:
                    break
                self.g.sleep(0.18)
            else:
                raise SceneUnavailable("退出家园中枢后界面仍在过渡，未能确认去向")
        raise SceneUnavailable("连续两次退出后仍确认位于家园中枢")

    def settled_map(self, frame):
        """Wait in place for map icons to render, or return a newly opened map panel."""
        if map_layers_ready(frame):
            return frame
        for _ in range(12):
            self.g.sleep(0.16)
            frame = self.g.frame()
            scene = self.scene(frame)
            if scene == "map" and map_layers_ready(frame):
                return frame
            if scene not in {"map", "unknown"}:
                return frame
        raise SceneUnavailable("地图已打开，玩家与追踪图层仍在过渡")

    def enter_catalog(self, frame):
        clicks = stable = 0
        previous = None
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            scene = self.scene(frame)
            if scene not in {"map", "map_overlap", "unknown"}:
                return frame, scene
            point = catalog_entry_button(frame) if scene != "unknown" else None
            stable = stable + 1 if point and point == previous else int(bool(point))
            previous = point
            # A click on an open stack can just dismiss its list. Recheck the
            # actual button on the uncovered map before sending one more click.
            if clicks < 2 and stable >= (2 if clicks == 0 else 7):
                self.click(*point)
                clicks += 1
                stable = 0
            self.g.sleep(0.16)
            frame = self.g.frame()
        raise SceneUnavailable(f"地图未能进入采集图鉴，已核实并点击采集物入口 {clicks} 次")

    def leave_pin_editor(self):
        self.press("ESC")
        still_editor = 0
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            frame = self.g.frame()
            scene = self.scene(frame)
            if scene not in {"unknown", "map_pin_editor"}:
                return frame, scene
            still_editor = still_editor + 1 if scene == "map_pin_editor" else 0
            if still_editor >= 5:
                # This panel has create/delete controls but no close X. Toggle
                # the map once only after confirming Esc left the editor open.
                self.press("M")
                return self.wait((MAP_SCENES - {"map_pin_editor"}) | {"world"})
            self.g.sleep(0.18)
        raise SceneUnavailable("退出地图标记编辑器后未能确认界面")

    def dismiss_pin_selection(self, scene):
        if scene == "map_pin_editor":
            _, reached = self.leave_pin_editor()
            if reached not in {"map", "map_overlap"}:
                self.go("map", allow_overlap=True)
        elif scene == "map_place_details":
            self.close_map_details(scene)

    def close_map_details(self, scene):
        if getattr(self.g, "uses_background_touch", False) is True:
            first = self.g.frame()
            if self.scene(first) != scene:
                return self.wait({"map", "map_overlap", "world"})
            self.g.sleep(0.15)
            second = self.g.frame()
            if self.scene(second) != scene:
                return self.wait({"map", "map_overlap", "world"})
            point = empty_terrain_point(first, second)
            if point is None:
                raise SceneUnavailable("地图详情旁未确认无标记地形，已暂停返回")
            self.click(*point)
        else:
            self.press("ESC")
        return self.wait({"map", "map_overlap", "world"})

    def leave_map_layer(self, layer):
        title, close_button = {
            "map": ("冒险地图", map_close_button),
            "catalog": ("采集图鉴", top_right_close_button),
            "map_overlap": ("地图重叠标记", top_right_close_button),
        }[layer]
        if getattr(self.g, "uses_background_touch", False) is not True:
            self.press("ESC")

        def observations(limit):
            # Map chrome and the world HUD can both disappear during loading.
            # Only a recognisable layer uses a close-button observation.
            deadline = time.monotonic() + 12
            while limit and time.monotonic() < deadline:
                frame = self.g.frame()
                scene = self.scene(frame)
                yield frame, scene
                if scene != "unknown":
                    limit -= 1
                self.g.sleep(0.16)

        previous = None
        consecutive = 0
        last_frame = None
        last_scene = "unknown"

        def failure(message):
            stop_file = os.environ.get("MERCHANT_STOP_FILE")
            if last_frame is not None and stop_file:
                path = Path(stop_file).parent / f"exit-{layer}.png"
                try:
                    last_frame.save(path)
                    message += f"（最后识别 {last_scene}，原帧 {path.name}）"
                except OSError:
                    pass
            return SceneUnavailable(message)

        for frame, scene in observations(38 if layer == "catalog" else 10):
            last_frame, last_scene = frame, scene
            if scene not in {layer, "unknown"}:
                return frame, scene
            point = close_button(frame) if scene == layer else None
            if point is None and layer == scene == "map" and (
                catalog_entry_button(frame) or map_layers_ready(frame)
            ):
                # The generic map detector rejects stacked rows or a covered
                # title. This path already has an independently identified map.
                point = top_right_close_button(frame)
            if point is None and scene == layer and layer in {"map", "map_overlap"}:
                point = map_close_over_pin(frame)
            if point is None:
                consecutive = 0
            elif (
                previous
                and abs(point[0] - previous[0]) <= 2
                and abs(point[1] - previous[1]) <= 2
            ):
                consecutive += 1
            else:
                consecutive = 1
            previous = point
            if consecutive == 3:
                self.click(*point)
                break
        else:
            raise failure(f"退出{title}后未能连续确认原界面及其关闭按钮")
        for frame, scene in observations(38 if layer == "catalog" else 14):
            last_frame, last_scene = frame, scene
            if scene not in {layer, "unknown"}:
                return frame, scene
        raise failure(f"已点一次{title}关闭按钮，尚未看到关闭后的界面")

    def leave_recipe(self, frame, depth):
        """Close one recipe layer. A parent can itself be a production page."""
        before = self.facility.product(frame)[0] if self.facility else ""
        self.press("ESC")
        previous = None
        for _ in range(12):
            after = self.g.frame()
            scene = self.scene(after)
            if scene == "production":
                new_depth = recipe_depth(after)
                name = self.facility.product(after)[0] if self.facility else ""
                changed_item = bool(before and name and before != name)
                state = (new_depth, name)
                if new_depth < depth and changed_item:
                    return after, scene
                if previous == state and (new_depth < depth or changed_item):
                    return after, scene
                previous = state
            elif scene != "unknown":
                return after, scene
            else:
                previous = None
            self.g.sleep(0.18)
        raise SceneUnavailable("退出一层工坊后未能确认配方路径或产品发生变化")

    def click(self, x, y):
        self.g.click(x, y)
        self.g.sleep(0.5)

    @staticmethod
    def receipt_contents(frame, scene):
        if scene == "home_level":
            crop = frame.crop((1230, 258, 1330, 330)).convert("L")
        else:
            crop = frame.crop((652, 568, 1925, 1010))
        pixels = np.asarray(crop.resize((48, 24)), dtype=np.float32)
        # Fade-in and fade-out change the brightness of the same number.
        return (pixels - pixels.mean()) * (56 / max(12, float(pixels.std())))

    def close_home_receipts(self, current, arrival=(), *, frame=None):
        # A new upgrade can follow the previous one without changing scene.
        # Identify its level number or reward grid before sending another click.
        deadline = time.monotonic() + 45
        last_kind, previous, candidate = None, None, None
        last_click = attempts = 0
        unknown_since = None
        while time.monotonic() < deadline:
            if frame is None:
                frame = self.g.frame()
                current = self.scene(frame)
                if current not in DISMISSIBLE_OVERLAYS and self.item_receipt(frame):
                    current = "item_reward"
            now = time.monotonic()
            if current == "unknown":
                if unknown_since is None:
                    unknown_since = now
                elif now - unknown_since >= (12 if last_kind == "daily_gift" else 6):
                    raise SceneUnavailable("关闭弹层后未能识别下一界面")
                candidate = None
            elif current not in DISMISSIBLE_OVERLAYS:
                return frame, current
            else:
                unknown_since = None
                if current == "friend_profile":
                    if not friend_profile_open(frame):
                        raise SceneUnavailable("未核实好友名单及已展开的资料页")
                    # Animated portraits and changing online status do not open a new layer.
                    contents = np.zeros(1)
                elif current == "daily_gift":
                    if not daily_gift_open(frame):
                        raise SceneUnavailable("未核实星海礼赠标题和右上角关闭控件")
                    page = daily_gift_page(frame)
                    contents = (
                        np.array([page * 16.0])
                        if page is not None
                        else previous
                        if current == last_kind
                        else np.zeros(1)
                    )
                else:
                    contents = self.receipt_contents(frame, current)
                new = current != last_kind
                if not new and abs(contents - previous).mean() > 8:
                    new = candidate is not None and abs(contents - candidate).mean() < 3
                    candidate = contents
                else:
                    candidate = None
                if new:
                    attempts = 0
                if new or (attempts == 1 and now - last_click >= 0.85):
                    if current == "friend_profile":
                        self.g.hold("ESC", 0.10)
                    else:
                        self.g.click(*CLOSE_RECEIPT[current])
                    last_kind, previous, candidate = current, contents, None
                    attempts += 1
                    last_click = now
                    frame = None
                    continue
                if attempts >= 2 and now - last_click >= 2.5:
                    raise SceneUnavailable(f"同一张 {current} 弹层两次关闭后仍未消失")
            frame = None
            self.g.sleep(0.09)
        raise SceneUnavailable("家园收取回执连续显示，未返回家园界面")

    def labels(self, frame, box):
        """Group Chinese OCR fragments by their actual baseline."""
        x, y, _, _ = box
        rows = []
        for word, left, top, width, height in sorted(
            self.r.ocr.words(frame.crop(box)), key=lambda e: e[2] + e[4] / 2
        ):
            middle = top + height / 2
            if not rows or middle - rows[-1][0] > max(10, height * 0.55):
                rows.append((middle, []))
            rows[-1][1].append((left, word.replace(" ", ""), width))
        for mid, row in rows:
            group = []
            for left, word, width in sorted(row):
                if group and left - group[-1][2] > 45:
                    yield (
                        "".join(t[0] for t in group),
                        (x + (group[0][1] + group[-1][2]) // 2, round(y + mid)),
                    )
                    group = []
                group.append((word, left, left + width))
            if group:
                yield (
                    "".join(t[0] for t in group),
                    (x + (group[0][1] + group[-1][2]) // 2, round(y + mid)),
                )

    def go(self, dest, *, allow_overlap=False):
        """Choose a single verified edge and observe the resulting scene each time."""
        background_touch = getattr(self.g, "uses_background_touch", False) is True
        visited = set()
        home = {
            "orders": HUB_ORDER_SHORTCUT,
            "market": (413, 1130),
            "buildings": (287, 966),
            "farm": (1718, 1287),
            "ranch": (2220, 1285),
            "dining": (1884, 1283),
            "labor_management": (2394, 1285),
        }
        arrival = {dest}
        if dest == "market":
            arrival.update(MARKET_CLOSE_BUTTONS)
        elif dest == "buildings":
            arrival.add("farm_tab")
        for _ in range(15):
            frame = self.g.frame()
            current = self.scene(frame)
            if current == "unknown":
                # Menu close and region transitions briefly show unrecognisable frames.
                for _ in range(4):
                    self.g.sleep(0.22)
                    frame = self.g.frame()
                    current = self.scene(frame)
                    if current != "unknown":
                        break
            if (
                current == "unknown"
                and self.facility
                and self.facility.dismiss_reward(frame)
            ):
                self.g.sleep(0.35)
                continue
            if current == "map" and dest == "map" and not map_layers_ready(frame):
                frame = self.settled_map(frame)
                current = self.scene(frame)
            if current == dest or (
                allow_overlap and dest == "map" and current == "map_overlap"
            ):
                return frame
            if current in DISMISSIBLE_OVERLAYS:
                self.close_home_receipts(current, arrival, frame=frame)
                visited.clear()
                continue
            depth = recipe_depth(frame) if current == "production" else 0
            visit = (current, depth) if depth > 1 else current
            if visit in visited:
                raise SceneUnavailable(f"导航未能从 {current} 前往 {dest}")
            visited.add(visit)
            if current == "world":
                key = "M" if dest in {"map", "catalog"} else "ESC"
                if background_touch:
                    detect, name = (world_minimap_button, "小地图") if key == "M" else (world_menu_button, "菜单")
                    point = detect(frame)
                    after = self.g.frame()
                    fresh = detect(after) if self.scene(after) == "world" else None
                    if not point or not fresh or max(abs(a - b) for a, b in zip(point, fresh)) > 6:
                        raise SceneUnavailable(f"世界界面的{name}入口未能在连续两帧中确认")
                    self.click(*fresh)
                else:
                    self.press(key)
                self.wait(MAP_SCENES if key == "M" else {"menu"})
            elif current == "menu" and dest not in {"map", "world", "catalog"}:
                entry = next(
                    (
                        xy
                        for label, xy in self.labels(frame, (40, 1318, 2500, 1375))
                        if "家园中枢" in label
                    ),
                    None,
                )
                if not entry:
                    raise SceneUnavailable("Esc 菜单中未识别到家园中枢入口")
                self.click(*entry)
                self.wait({"hub"})
            elif current == "hub" and dest == "seed_store":
                self.click(*home["farm"])
                self.wait({"farm"} | HOME_RECEIPTS)
            elif current == "farm" and dest == "seed_store":
                self.click(2100, 1284)
                self.wait({"seed_store"})
            elif current == "seed_store":
                self.press("ESC")
                self.wait({"farm"})
            elif current == "hub" and dest == "ranch_management":
                self.click(*home["ranch"])
                self.wait({"ranch"} | HOME_RECEIPTS)
            elif current == "ranch" and dest == "ranch_management":
                button = next(
                    (
                        xy
                        for label, xy in self.labels(frame, (1940, 1300, 2260, 1405))
                        if label == "牧场管理"
                    ),
                    None,
                )
                if not button:
                    raise SceneUnavailable("牧场未能核对「牧场管理」入口")
                self.click(*button)
                self.wait({"ranch_management"})
            elif current == "hub" and dest == "orders":
                board = self.enter_orders_from_hub(frame, home[dest])
                self.board_entries += 1
                return board
            elif current == "hub" and dest in home:
                self.click(*home[dest])
                self.wait(arrival | HOME_RECEIPTS)
            elif current in {"orders", "market"} and dest in {"orders", "market"}:
                self.click(122, 1268)
                self.wait(arrival)
            elif current in MARKET_CLOSE_BUTTONS:
                key, bounds, point = MARKET_CLOSE_BUTTONS[current]
                if not self.landmark(frame, key, bounds):
                    raise SceneUnavailable("集市日报未识别到右上角关闭按钮")
                self.click(*point)
                self.wait({"market"} | (MARKET_CLOSE_BUTTONS.keys() - visited))
            elif current == "farm_tab" and dest == "buildings":
                self.click(2244, 269)
                self.wait({"buildings"})
            elif dest == "catalog" and (current == "map" or (background_touch and current == "map_overlap")):
                after, reached = self.enter_catalog(frame)
                if reached == "catalog":
                    return after
                # A previous click on a pin may only now have opened its panel.
                visited.discard(current)
            elif current in {"map", "catalog"}:
                after, reached = self.leave_map_layer(current)
                if reached == dest and reached != "map":
                    return after
                if reached == "world" and dest == "map":
                    # M can restore the catalogue directly after a waypoint.
                    # Reopen from the HUD once. Repeated catalogue visits stop.
                    visited.discard("world")
                if current == "map" and reached in {
                    "catalog",
                    "map_overlap",
                    "waypoint_details",
                    "resource_details",
                    "map_place_details",
                    "map_pin_editor",
                }:
                    # A pending pin selection can finish opening during Esc.
                    # Return through that panel's edge before closing the map.
                    visited.discard("map")
            elif current == "map_overlap":
                if background_touch:
                    after, reached = self.leave_map_layer(current)
                    if reached == dest and dest != "map":
                        return after
                    if reached == "world":
                        visited.discard("world")
                else:
                    self.press("ESC")
                    self.wait((MAP_SCENES - {"map_overlap"}) | {"world"})
            elif current == "map_pin_editor":
                after, reached = self.leave_pin_editor()
                if reached == dest and reached != "map":
                    return after
                if reached == "world":
                    visited.discard("world")
            elif current in {
                "waypoint_details",
                "resource_details",
                "map_place_details",
            }:
                self.close_map_details(current)
            elif current == "tracking_transfer":
                self.click(1280, 882)
                self.wait({"map", "map_overlap", "catalog"})
            elif current == "production" and depth > 1:
                self.leave_recipe(frame, depth)
            elif current == "hub":
                self.leave_hub(frame)
            elif current in {
                "details",
                "production",
                "building_recipe",
                "gather",
                "pet",
                "ranch",
                "labor_management",
                "ranch_management",
                "dining",
                "kitchen",
                "farm",
                "buildings",
                "farm_tab",
                "orders",
                "market",
                "menu",
            }:
                if current == "details":
                    self.click(2105, 470)
                elif current in {"orders", "market", "menu", "buildings"}:
                    self.close_home_panel(current)
                else:
                    self.press("ESC")
                self.wait(
                    (
                        set(LANDMARKS)
                        | set(home)
                        | {
                            "production",
                            "building_recipe",
                            "details",
                            "gather",
                            "waypoint_details",
                            "resource_details",
                            "map_place_details",
                            "map_overlap",
                            "map_pin_editor",
                        }
                    )
                    - {current}
                )
            else:
                raise SceneUnavailable(f"无法识别当前位置，前往 {dest} 已停止")
        raise SceneUnavailable("导航层数超限")

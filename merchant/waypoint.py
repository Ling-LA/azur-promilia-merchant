"""In-game map travel for recovering a stalled field route."""

import math
import re
import time

import cv2
import numpy as np

from .map_overlap import overlap_rows
from .vision import ASSETS
from .window import Stopped


class NoAlternativeWaypoint(Stopped):
    """Recognized map views contain no other usable fast-travel point."""


class UnverifiedWaypoint(Stopped):
    """A recognized map has candidates, but none authorize a transfer yet."""


def waypoint_key(name):
    name = re.sub(r"[（(]?(?:未激活|未解锁)[）)]?$", "", name)
    return re.sub(r"[\s·．。•.,，]", "", name)


def blue_core(rgb):
    # Activated flames have saturated blue pixels even where the map is dark.
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return np.uint8((h >= 90) & (h <= 119) & (s >= 111) & (v >= 147)) * 255


def adventure_map(nav, frame):
    header = (114, 34, 273, 94)
    return nav.landmark(frame, "map0", header) or (
        nav.landmark(frame, "map0", header, threshold=0.53)
        and any(
            text == "冒险地图" for text, _ in nav.labels(frame, (117, 32, 275, 100))
        )
    )


def waypoint_details(nav, frame, *, map_confirmed=False):
    """Identify a map node panel. Only an active travel button yields a target."""
    if not map_confirmed and not adventure_map(nav, frame):
        from .map_place import map_place_panel

        if not map_place_panel(nav, frame):
            return None
    titles = [s for s, _ in nav.labels(frame, (1995, 42, 2516, 134))]
    title = next(
        (
            s
            for s in titles
            if re.search(
                r"[\u4e00-\u9fff][·．。•.,，]?(?:星脉节点|简易节点)(?:[（(]?(?:未解锁|未激活)[）)]?)?$",
                s,
            )
        ),
        "",
    )
    if not title:
        return None
    name = re.sub(r"[．。•.,，]", "·", title)
    if any(word in "".join(titles) for word in ("未解锁", "未激活")):
        return name, None
    buttons = list(nav.labels(frame, (1970, 1292, 2500, 1378)))
    if any(s in ("前往", "追踪") for s, _ in buttons):
        return None
    action = next((xy for s, xy in buttons if s == "传送"), None)
    if action is None:
        # The wide button crop can lose isolated white glyphs. Read the
        # caption itself, with its native dark background inverted for OCR.
        text = nav.r.ocr.fields(frame, {"button": ((2170, 1290, 2300, 1372), True)})
        if text["button"] != "传送":
            return None
        action = (2232, 1335)
    button = np.asarray(frame.crop((2000, 1320, 2070, 1347)))
    return name, action if np.median(button) < 95 else None


class Waypoints:
    def __init__(self):
        with np.load(ASSETS / "waypoints.npz") as data:
            self.refs = {k: blue_core(data[k]) for k in ("leaf", "flame")}

    def find(self, frame):
        left, top, right, bottom = 40, 100, 2400, 1300
        core = blue_core(np.array(frame.crop((left, top, right, bottom))))
        # The translucent grey version has the same outline as an activated point.
        # Matching only the opaque blue core also ignores the map texture.
        hits = []
        for ref in self.refs.values():
            for scale in (1.0, 0.88, 1.12):
                tpl = cv2.resize(
                    ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
                )
                h, w = tpl.shape
                scores = cv2.matchTemplate(core, tpl, cv2.TM_CCORR_NORMED)
                for _ in range(20):
                    _, score, _, (px, py) = cv2.minMaxLoc(scores)
                    if score < 0.72:
                        break
                    cx, cy = px + w // 2, py + h // 2
                    hits.append((score, cx + left, cy + top))
                    cv2.rectangle(scores, (px - 32, py - 32), (px + 32, py + 32), 0, -1)
        result = []
        for score, x, y in sorted(hits, reverse=True):
            if all(math.hypot(x - ox, y - oy) > 40 for _, ox, oy in result):
                result.append((round(score, 3), x, y))
        return result


def unchecked_waypoints(frame, choices, rejected_sites):
    from .map_target import MapTerrain

    if not choices or not rejected_sites:
        return None, choices
    terrain = MapTerrain(frame)
    projected = [
        position
        for origin, point in rejected_sites
        if (position := origin.locate(point, terrain)) is not None
    ]
    return terrain, [
        p
        for p in choices
        if all(math.hypot(p[1] - x, p[2] - y) > 12 for x, y, _ in projected)
    ]


class MapEscape:
    def __init__(self, nav, log=print):
        self.nav = nav
        self.g = nav.g
        self.log = log
        self.finder = Waypoints()

    def panel(self, frame):
        details = waypoint_details(self.nav, frame)
        return details if details and details[1] else None

    def wait_arrival(self, timeout=45):
        # The map can close onto the old HUD for a few frames before the loading screen.
        self.g.sleep(1.6)
        deadline = time.monotonic() + timeout
        steady_since = None
        closed_gift = False
        while time.monotonic() < deadline:
            now = time.monotonic()
            scene = self.nav.scene(self.g.frame())
            if scene == "daily_gift" and not closed_gift:
                self.nav.click(2491, 59)
                closed_gift = True
            if scene == "world":
                if steady_since is None:
                    steady_since = now
                elif now - steady_since >= 1.2:
                    return
            else:
                steady_since = None
            self.g.sleep(0.25)
        raise Stopped("传送后未能确认大世界画面已稳定")

    def selection_frame(self, frame, *, leaving="map"):
        from .navigation import SceneUnavailable

        previous = None
        repeats = 0
        for attempt in range(9):
            scene = self.nav.scene(frame)
            if scene in {
                "waypoint_details",
                "resource_details",
                "map_pin_editor",
                "map_place_details",
            } or (scene == "map_overlap" and leaving != scene):
                return frame, scene
            if scene not in {"map", "map_overlap", "unknown"}:
                raise SceneUnavailable(f"点选星脉后显示 {scene}，未确认节点详情")
            # Map chrome is visible while the camera recentres and before
            # the selected panel opens. Wait for a consistent free map (or
            # the same unchanged popup) before abandoning this candidate.
            repeats = repeats + 1 if scene == previous else 1
            if scene != "unknown" and repeats >= 8:
                return frame, scene
            if attempt < 8:
                self.g.sleep(0.15)
                frame = self.g.frame()
            previous = scene
        raise SceneUnavailable("点选星脉后地图或节点详情仍在过渡，暂缓本次选点")

    def free_map(self, frame):
        from .navigation import SceneUnavailable

        for attempt in range(6):
            scene = self.nav.scene(frame)
            if scene == "map":
                frame = self.nav.settled_map(frame)
                scene = self.nav.scene(frame)
                if scene == "map":
                    return frame
            if scene in {
                "waypoint_details",
                "resource_details",
                "map_place_details",
                "map_overlap",
                "map_pin_editor",
            }:
                # A late panel can appear after an apparently unchanged map.
                # Let navigation close that known panel before reading pins.
                return self.nav.go("map")
            if scene != "unknown":
                break
            if attempt < 5:
                self.g.sleep(0.15)
                frame = self.g.frame()
        raise SceneUnavailable(f"星脉选点前未能确认冒险地图，当前 {scene}")

    def inspect(self, frame, excluded, *, scene=None):
        """Resolve the selected pin and leave any rejected selection on the free map."""
        from .navigation import SceneUnavailable

        if scene is None:
            scene = self.nav.scene(frame)
        selected_name = None
        other_nodes = False
        if scene == "map_overlap":
            for attempt in range(2):
                rows = overlap_rows(frame, self.nav)
                candidates = [
                    row
                    for row in rows
                    if row.kind == "waypoint"
                    and row.label
                    and waypoint_key(row.label) not in excluded
                ]
                if candidates:
                    break
                if rows and all(row.label and row.kind != "unknown" for row in rows):
                    break
                if attempt == 0:
                    self.g.sleep(0.20)
                    frame, settled = self.selection_frame(self.g.frame(), leaving=None)
                    if settled != "map_overlap":
                        raise SceneUnavailable("重读节点列表时地图叠点菜单已发生变化")
            if not candidates:
                self.nav.go("map")
                return None, bool(rows) and all(
                    row.label and row.kind != "unknown" for row in rows
                )
            choice = candidates[0]
            selected_name = waypoint_key(choice.label)
            other_nodes = len(candidates) > 1 or any(
                row.kind == "unknown" for row in rows
            )
            self.nav.click(*choice.xy)
            frame, scene = self.selection_frame(self.g.frame(), leaving="map_overlap")

        if scene in {"map_pin_editor", "map_place_details"}:
            self.nav.press("ESC")
            self.nav.wait({"map", "map_overlap"})
            return None, False
        if scene == "waypoint_details":
            details = waypoint_details(self.nav, frame)
            if not details:
                self.nav.go("map")
                return None, False
            name, button = details
            key = waypoint_key(name)
            if selected_name and selected_name != key:
                self.nav.go("map")
                return None, False
            if not button:
                excluded.add(key)
            elif key not in excluded:
                self.log(f"地图确认已解锁的传送点「{name}」，正在传送")
                self.nav.click(*button)
                self.wait_arrival()
                self.log(f"已回到大世界，传送地点「{name}」")
                return name, True
            self.nav.go("map")
            return None, not other_nodes
        if scene in {"map", "map_overlap", "resource_details"}:
            if scene != "map":
                self.nav.go("map")
            return None, scene == "resource_details" and selected_name is None
        raise SceneUnavailable(
            f"点选地图标记后未能确认节点详情或冒险地图，当前 {scene}"
        )

    def relocate(self, sprite=None, excluded=None):
        from .map_target import MapTerrain

        excluded = {waypoint_key(name) for name in excluded or ()}
        initial = self.nav.go("map", allow_overlap=True)
        skipped = set()
        rejected_sites = []
        exhausted = True
        if self.nav.scene(initial) == "map_overlap":
            name, exhausted = self.inspect(initial, excluded)
            if name:
                return name
        for zoom in range(4):
            self.g.sleep(0.65)
            frame = self.free_map(self.g.frame())
            blank_sites = []
            for _ in range(8):
                # The map recentres after viewing a node. Both the material
                # pins and already-checked waypoints move to new pixel positions.
                terrain, choices = unchecked_waypoints(
                    frame, self.finder.find(frame), rejected_sites + blank_sites
                )
                targets = (
                    sprite.matches(frame, (360, 100, 2370, 1280), (30, 34, 38), 8)
                    if sprite and choices
                    else []
                )
                choices = sorted(
                    choices,
                    key=lambda p: min(
                        (math.hypot(p[1] - tx, p[2] - ty) for _, tx, ty in targets),
                        default=math.hypot(p[1] - 1280, p[2] - 720),
                    ),
                )
                point = next(
                    (
                        (x, y)
                        for _, x, y in choices
                        if (zoom, x // 12, y // 12) not in skipped
                    ),
                    None,
                )
                if point is None:
                    break
                x, y = point
                skipped.add((zoom, x // 12, y // 12))
                self.nav.click(x, y)
                selected, selected_scene = self.selection_frame(self.g.frame())
                name, classified = self.inspect(
                    selected, excluded, scene=selected_scene
                )
                if name:
                    return name
                exhausted &= classified
                if selected_scene in {"map_pin_editor", "map_place_details"} or (
                    classified and selected_scene == "waypoint_details"
                ):
                    if terrain is None:
                        terrain = MapTerrain(frame)
                    if terrain.descriptors is not None:
                        sites = (
                            blank_sites
                            if selected_scene in {"map_pin_editor", "map_place_details"}
                            else rejected_sites
                        )
                        sites.append((terrain, point))
                    if classified:
                        skipped.clear()
                frame = self.free_map(self.g.frame())
                # The map recentres after selecting a node; its new centre is the
                # same rejected candidate even if its previous screen position differed.
                if classified and selected_scene == "waypoint_details":
                    for _, cx, cy in self.finder.find(frame):
                        if math.hypot(cx - 1280, cy - 720) < 48:
                            skipped.add((zoom, cx // 12, cy // 12))
            else:
                # The search cap can leave additional icons unexamined.
                _, remaining = unchecked_waypoints(
                    frame, self.finder.find(frame), rejected_sites + blank_sites
                )
                if any(
                    (zoom, x // 12, y // 12) not in skipped for _, x, y in remaining
                ):
                    exhausted = False
            if zoom < 3:
                self.g.scroll(1280, 720, -2)
        if exhausted:
            raise NoAlternativeWaypoint(
                "四档地图均已查看，当前路线没有其他可用的星脉传送点"
            )
        raise UnverifiedWaypoint("地图中未能核实其他星脉点的地点与传送状态")

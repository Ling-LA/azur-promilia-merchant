"""World collection using the tracked item's portrait and the HUD range in metres."""

from dataclasses import dataclass
from enum import Enum, auto
import math
import os
from pathlib import Path
import re
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

from . import mounted_dash, task_events
from .gather_catalogue import catalogue_names, catalogue_tabs
from .combat import CombatEncounter, CombatHUD
from .combat_skills import on_foot_skills_visible
from .daily_gift import daily_gift_open
from .field_distance import one_metre_label
from .friend_profile import friend_panel_state
from .pickup_key import KEY_BOX as PICKUP_KEY_BOX
from .pickup_key import KEY_COLUMN, ROW_STEP, selected_key_offset, soft_pickup_key
from .pickup_drops import DropObserver
from .interaction_caption import (
    PREFIX as CAPTION_PREFIX,
    caption_signature,
    same_caption,
)
from .interaction_siblings import (
    RejectedSibling,
    layout as sibling_layout,
    local_sibling_after_handoff,
    next_sibling,
)
from .window import Stopped
from .vision import ASSETS, ROOT
from .navigation import edges
from .obstacle_vision import obstacle_ahead, stairs_on_heading
from .waypoint import MapEscape, NoAlternativeWaypoint, UnverifiedWaypoint
from .world_motion import LandingStability, world_motion


class FieldTargetUnavailable(Stopped):
    """A readable catalogue or an exhausted route has no usable target this round."""

    retry_at = None


class NavigationStall(FieldTargetUnavailable):
    """Movement exhausted its route while the tracked target was still distant."""


class BackgroundApproachUnavailable(FieldTargetUnavailable):
    """The active world control did not establish a usable approach to this pin."""

    def __init__(self, message, *, attempted=False):
        super().__init__(message)
        self.attempted = attempted


class MountedApproachUnavailable(BackgroundApproachUnavailable):
    """Keep the tracked pin when the available mounted control cannot approach it."""


class WorldMarkerLost(NavigationStall):
    """The bounded camera sweep ended without finding the tracked portrait."""


class FlightOriginBlocked(NavigationStall):
    """A verified flying mount could not rise or back out of the current position."""


class RouteSearchExhausted(NavigationStall):
    """This search window used its routes without finding a verified replacement."""


class PickupPromptChanged(FieldTargetUnavailable):
    """The next pickup has not been sent and its expected F row is no longer confirmed."""


class SiblingChanged(PickupPromptChanged):
    """An unactivated copy can no longer be distinguished from the preceding row."""


class FootPromptMissing(PickupPromptChanged):
    """The avatar reached the marker but could not acquire a resource interaction."""


class PickupFeedback(Enum):
    SAME = auto()
    CLEARED = auto()
    UNKNOWN = auto()


class WrongPickup(Exception):
    """The unchanged target and inventory ruled out the selected interaction."""


class BatchCheckpoint(Exception):
    """Settle the open batch at its requested deadline before any more movement."""


class NodeReadTimeout(FieldTargetUnavailable):
    """An unreadable distance timed out without establishing a terrain obstruction."""


class NearInteraction:
    """Bound movement past other interaction rows at a confirmed work marker."""

    def __init__(self):
        self.best = None
        self.observations = 0
        self.forward_at = 0.0
        self.sidestepped = False

    def observe(self, metres, forward_seconds):
        if metres is None:
            return "wait"
        if self.best is None or metres < self.best:
            self.best = metres
            self.observations = 0
            self.forward_at = forward_seconds
        self.observations += 1
        contact = metres <= 2
        if (
            self.observations < (4 if contact else 10)
            and forward_seconds - self.forward_at < 0.65
        ):
            return "wait" if contact else "approach"
        if self.sidestepped:
            return "blocked"
        self.sidestepped = True
        self.observations = 0
        self.forward_at = forward_seconds
        return "sidestep"


class NodeProgress:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.best = self.previous = None
        self.since = None
        self.last_read = None
        self.forward_at = 0.0

    def observe(self, distance, forward_seconds, *, rebased=False):
        now = time.monotonic()
        if self.checkpoint is not None and now >= self.checkpoint:
            raise BatchCheckpoint()
        if self.since is None:
            self.since = now
        if distance is not None:
            self.last_read = now
            closer = self.previous is not None and distance < self.previous - 1
            self.previous = distance
            if rebased or self.best is None or distance <= self.best - (2 if distance < 40 else 4):
                self.best, self.since, self.forward_at = distance, now, forward_seconds
                return
            if closer:
                return
        elapsed = now - self.since
        if elapsed >= 60 and distance is None:
            if self.last_read is not None and now - self.last_read < 8:
                return
            raise NodeReadTimeout("当前追踪点的接近情况长时间未能核实")
        if elapsed >= 60 or (
            distance is not None
            and elapsed >= 16
            and forward_seconds - self.forward_at >= 4
        ):
            raise NavigationStall(
                f"当前采集点连续 {elapsed:.0f} 秒没有进一步接近（最近确认 {self.previous} 米）"
            )


class GatheringRoute:
    retry_seconds = 120

    def __init__(self, day, target):
        from .map_target import PointHistory

        self.day, self.target = day, target
        self.pins = PointHistory()
        self.waypoints = set()
        self.last_waypoint = None
        self.retry_at = None
        self.blocked = False
        self.origin_blocked = False
        self.failures = 0
        self.transfers = 0
        self.retried_prompt = False
        self.leaving_interaction = False
        self.sibling = None
        self.verified_visual_rows = set()

    def failed(self, reason="地形受阻"):
        self.sibling = None
        self.pins.mark_failed(reason)
        self.blocked = True
        self.failures += 1

    def reset_attempts(self):
        self.failures = 0
        self.transfers = 0
        self.retried_prompt = False
        self.retry_at = None
        self.waypoints.clear()
        if self.last_waypoint:
            self.waypoints.add(self.last_waypoint)

    def handoff(self):
        self.sibling = None
        self.pins.mark_handoff()
        self.blocked = False
        self.origin_blocked = False
        self.leaving_interaction = False
        self.reset_attempts()

    def relocated(self, name):
        self.sibling = None
        self.origin_blocked = False
        self.last_waypoint = name
        self.waypoints.add(name)
        self.transfers += 1
        self.failures = 0
        self.pins.relocated(name)

    def resume(self, item, log, *, avoid_hotspot):
        if self.retry_at is None:
            return
        remaining = math.ceil(self.retry_at - time.monotonic())
        if remaining > 0:
            error = FieldTargetUnavailable(
                f"{item} 的采集路线还需 {remaining} 秒后再复查"
            )
            error.retry_at = self.retry_at
            raise error
        if self.blocked and self.last_waypoint:
            # Old terrain restrictions can expire while a newer enemy site is
            # still excluded. retry_unlocated_terrain preserves all hostile sites.
            self.pins.retry_unlocated_terrain()
        if self.origin_blocked and not avoid_hotspot:
            self.origin_blocked = False
            log(f"{item} 上轮未找到其他星脉，重新核对角色是否仍卡在原地。", flush=True)
        self.reset_attempts()
        log(
            f"{item} 路线冷却结束，重新核对世界标记与附近采集点。"
            f"上次到达的星脉是「{self.last_waypoint or '未记录'}」，保留已证实受阻的采集点。",
            flush=True,
        )


@dataclass(frozen=True)
class Marker:
    x: int
    y: int
    metres: int | None


@dataclass(frozen=True)
class PickupIntent:
    offset: int
    slots: tuple[int, int]
    row: tuple[str, str]
    marker: Marker


def same_close_marker(first, second):
    if not isinstance(first, Marker) or not isinstance(second, Marker):
        return False
    bound = near_range_bound(first, second)
    return bound is not None and bound <= 6


class ApproachDistance:
    """Keep distance evidence for one tracked node, measured against movement sent."""

    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.value = self.candidate = None
        self.at = self.candidate_at = 0.0
        self.hits = 0
        self.rebased = False

    def minimum_metres(self, travel):
        if self.value is None:
            return 0
        return max(0, self.value - 7 - 25 * (travel - self.at))

    def read(self, value, travel):
        self.rebased = False
        if value is None:
            if self.candidate is not None and self.value is not None and (
                self.candidate > self.value or self.value - self.candidate > 32
            ):
                self.candidate = None
                self.hits = 0
            return None
        # Actual flight covered about 8–10 m per second in the long-distance
        # replay. Allow for faster mounts, HUD lag and win32 input timing.
        elapsed_input = travel - self.at
        limit = 7 + 25 * elapsed_input
        # Walking into a wall accumulates input time without travelling. A
        # large increase still needs three neighbouring reads even after a
        # long OCR gap. Allow ordinary closing progress over the whole gap.
        outward_limit = 7 + 25 * min(1, elapsed_input)
        jump = self.value is not None and (
            self.value - value > limit or value - self.value > outward_limit
        )
        if jump and value < self.value:
            # A dropped leading digit must never authorize landing.
            self.candidate = None
            return None
        crossed = [
            limit
            for limit in self.thresholds
            if value <= limit and (self.value is None or self.value > limit)
        ]
        # A wall can absorb several seconds of forward input while the leading
        # digit blends into the mount. Confirm a large plausible drop on the
        # next readable frame before using it as progress or clearance.
        large_drop = self.value is not None and self.value - value > 32
        if jump or large_drop or self.value is None or crossed:
            agrees = (
                self.candidate is not None
                and all(self.candidate <= limit for limit in crossed)
                and abs(value - self.candidate) <= 7 + 25 * (travel - self.candidate_at)
            )
            self.hits = self.hits + 1 if agrees else 1
            self.candidate, self.candidate_at = value, travel
            if self.hits < (3 if jump else 2):
                return None
            self.rebased = jump
        self.value, self.at = value, travel
        self.candidate = None
        return value


def near_range_bound(first, second):
    """Two co-located 5/4 readings prove at most five, not at most four."""
    if (
        first is not None
        and second is not None
        and first.metres is not None
        and second.metres is not None
        and max(first.metres, second.metres) <= 8
        and abs(first.metres - second.metres) <= 2
        and math.hypot(first.x - second.x, first.y - second.y) <= 45
    ):
        return max(first.metres, second.metres)
    return None


def metre_units(gray, boxes):
    for left, top, w, h in reversed(boxes):
        if 9 <= w <= 17 and 6 <= h <= 14 and 57 < left < 109:
            yield left, top, h
    # A softened lowercase m splits at its two arches before the taller
    # digits disappear. Recover its joined outline and three separate stems.
    for level in (170, 152, 140, 128):
        ink = np.uint8(gray > level)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        for left, top, w, h, _ in stats[1:]:
            if not (58 <= left <= 108 and 11 <= w <= 15 and 8 <= h <= 11):
                continue
            lower = ink[top + h // 2 : top + h - 1, left : left + w]
            stems = lower.mean(axis=0) >= 0.65
            starts = np.flatnonzero(stems & ~np.r_[False, stems[:-1]])
            if (
                len(starts) == 3
                and starts[0] <= 1
                and 4 <= starts[1] <= 7
                and w - 4 <= starts[2] <= w - 1
            ):
                yield left, top, h


def range_glyphs(frame, x, y):
    gray = np.asarray(frame.crop((x - 60, y + 31, x + 61, y + 78))).min(2)
    binary = np.uint8(gray > 182)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    boxes = sorted(
        (left, top, w, h) for left, top, w, h, area in stats[1:] if area >= 15
    )
    for left, top, h in metre_units(gray, boxes):
        end = left
        numbers = []
        for px, py, pw, ph in reversed(boxes):
            if px >= end:
                continue
            if (
                0 <= end - px - pw <= 5
                and 15 <= ph <= 24
                and 4 <= pw <= 20
                and abs(py + ph - top - h) <= 4
            ):
                digit = binary[py : py + ph, px : px + pw]
                numbers.insert(
                    0,
                    cv2.resize(
                        digit.astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA
                    ),
                )
                end = px
        if numbers:
            return numbers
    return []


class Sprite:
    def __init__(self, frame):
        # The catalogue portrait sits on a two-tone background. Segment it before
        # matching so the same item works on both a paper map and a dark HUD badge.
        rgb = np.asarray(frame.crop((1688, 288, 2046, 486))).copy()
        mask = np.zeros(rgb.shape[:2], np.uint8)
        # GrabCut initialises its colour clusters randomly. Keep the same
        # catalogue portrait independent of earlier OpenCV work on this thread.
        cv2.setRNGSeed(0)
        cv2.grabCut(rgb, mask, (60, 11, 230, 176), None, None, 4, cv2.GC_INIT_WITH_RECT)
        mask = np.uint8((mask & 1) * 255)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            raise Stopped("未能从图鉴分离材料图标")
        x, y, w, h, area = stats[1:][np.argmax(stats[1:, 4])]
        if area < 350 or w < 22 or h < 22:
            raise Stopped("材料图标面积不足")
        self.rgb, self.mask = rgb[y : y + h, x : x + w], mask[y : y + h, x : x + w]

    def matches(self, frame, box, sizes, limit=4):
        x, y, r, b = box
        area = cv2.resize(
            np.asarray(frame.crop(box)),
            ((r - x) // 2, (b - y) // 2),
            interpolation=cv2.INTER_AREA,
        )
        found = []
        for size in sizes:
            factor = size / (2 * max(self.mask.shape))
            dims = tuple(max(1, round(s * factor)) for s in self.mask.shape[::-1])
            template = cv2.resize(self.rgb, dims, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(self.mask, dims, interpolation=cv2.INTER_AREA) > 166
            if mask.sum() < 16:
                continue
            scores = cv2.matchTemplate(
                area, template, cv2.TM_SQDIFF, mask=np.uint8(mask)
            )
            for _ in range(limit):
                score, _, (cx, cy), _ = cv2.minMaxLoc(scores)
                error = math.sqrt(max(0, score) / (mask.sum() * 3))
                if error > 53:
                    break
                found.append((error, x + 2 * cx + dims[0], y + 2 * cy + dims[1]))
                cv2.rectangle(scores, (cx - 10, cy - 10), (cx + 10, cy + 10), 1e10, -1)
        result = []
        for e, cx, cy in sorted(found):
            if all(math.hypot(cx - ox, cy - oy) > 20 for _, ox, oy in result):
                result.append((e, cx, cy))
        return result[:limit]


def metres(text):
    match = re.fullmatch(r"(\d{1,4})[mM米]", text.strip())
    return int(match[1]) if match else None


def ground_resource(item):
    return item.endswith(("矿", "原木")) or item in {
        "硬木",
        "软木",
        "尘石",
        "坚岩",
        "高岭土",
        "岩盐",
        "燃矿",
        "粘土",
        "黏土",
    }


def hardwood_source(frame, name=None, dy=0):
    from .wood_source import wood_source_caption

    if name in ("派派树", "秋橡树", "欣叶树"):
        return name
    return wood_source_caption(frame, dy)


SOURCE_OUTPUTS = {
    "派派树": {"硬木", "普通派派"},
    "秋橡树": {"硬木"},
    "欣叶树": {"硬木", "软木"},
}
TREE_PRODUCTS = frozenset().union(*SOURCE_OUTPUTS.values())


SHRUB_BLOCKED_ITEMS = {"硬木", "软木", "月麻"}


def unrelated_shrub(item, row):
    return item in SHRUB_BLOCKED_ITEMS and row == ("pickup", "灌木")


def horizontal_turn(offset, previous, distance, has_key):
    # Off-screen badges stay near +/−830 while the camera is turning through
    # empty space. Speed up only after two matching edge observations. Once
    # the badge starts moving across the screen, restore the fine adjustment.
    pinned = (
        previous is not None
        and distance is not None
        and distance >= 15
        and not has_key
        and abs(offset) >= 720
        and offset * previous > 0
        and abs(previous) >= 720
        and abs(offset - previous) < 45
    )
    limit = 260 if pinned else 95
    return round(np.clip(offset * 0.38, -limit, limit)) if abs(offset) > 36 else 0


def moves_along_hud_edge(previous, current):
    # The game constrains distant off-screen bearings to an ellipse. Its Y
    # says where the direction indicator sits, not how far to pitch the camera.
    if (
        previous is None
        or current is None
        or previous.metres is None
        or current.metres is None
        or min(previous.metres, current.metres) < 15
        or abs(previous.metres - current.metres) > 1
    ):
        return False
    dx, dy = current.x - 1280, current.y - 720
    old_x, old_y = previous.x - 1280, previous.y - 720
    if (
        abs(dx) < 160
        or dx * old_x <= 0
        or not 8 <= math.hypot(dx - old_x, dy - old_y) <= 180
    ):
        return False
    return all(
        0.96 <= (x / 832) ** 2 + (y / 466) ** 2 <= 1.04
        for x, y in ((old_x, old_y), (dx, dy))
    )


def health_bars(frame):
    """Green durability fill above a node, excluding player and party HUD bars."""
    left, top, right, bottom = 410, 115, 2160, 1090
    hsv = cv2.cvtColor(
        np.asarray(frame.crop((left, top, right, bottom))), cv2.COLOR_RGB2HSV
    )
    mask = cv2.inRange(hsv, (75, 132, 145), (89, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 7), np.uint8))
    return [
        (int(x + left), int(y + top), int(w))
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]
        if 3 <= h <= 12 and 7 <= w <= 185 and w > h * 2.3 and area > w * h * 0.78
    ]


class HarvestHealth:
    def __init__(self, before):
        self.before = before
        self.anchor = None
        self.high = 0
        self.low = None
        self.last_seen = None
        self.watched = False
        self.monitor_bar = True
        self.finished = False
        self.shrinking = False
        self.drops = None
        self.drop_units = 0

    def observe_drops(self, frame):
        if self.drops is not None:
            self.drop_units += self.drops.observe(frame)

    def depleted(self, bars, now):
        if self.anchor:
            x, y = self.anchor
            candidates = [
                b for b in bars if abs(b[0] - x) <= 55 and abs(b[1] - y) <= 45
            ]
        else:
            x, y = 1280, 520
            candidates = [
                b
                for b in bars
                if not any(
                    abs(b[0] - bx) < 12 and abs(b[1] - by) < 10 and abs(b[2] - bw) < 4
                    for bx, by, bw in self.before
                )
            ]
        if candidates:
            left, top, width = min(
                candidates, key=lambda b: math.hypot(b[0] - x, b[1] - y)
            )
            self.anchor = (left, top)
            if width > self.high:
                self.high = width
                if not self.shrinking:
                    self.low = width
            else:
                self.low = width if self.low is None else min(self.low, width)
                self.shrinking |= self.high - width >= 5
            self.last_seen = now
            return False
        return (
            self.last_seen is not None
            and self.shrinking
            and now - self.last_seen >= 1.5
        )


class Field:
    def __init__(self, nav, ledger, log=print, *, avoid_obstacles=True, auto_battle=True):
        self.nav, self.g, self.r, self.db, self.log = nav, nav.g, nav.r, ledger, log
        self.avoid_obstacles = avoid_obstacles
        # Watch recreates its Runner and Field after a pause. The game window
        # keeps the old tracked pin across those attempts, so keep its warning
        # with that same game session until a replacement has been verified.
        self.unsafe_items = getattr(self.g, "unsafe_field_items", None)
        if not isinstance(self.unsafe_items, set):
            self.unsafe_items = set()
            if self.g is not None:
                self.g.unsafe_field_items = self.unsafe_items
        self.gathering_routes = getattr(self.g, "gathering_routes", None)
        if not isinstance(self.gathering_routes, dict):
            self.gathering_routes = {}
            if self.g is not None:
                self.g.gathering_routes = self.gathering_routes
        self.node_progress = None
        self._last_key_column = self._last_key_offset = None
        self.rejected_picks = getattr(self.g, "rejected_field_picks", None)
        if not isinstance(self.rejected_picks, dict):
            self.rejected_picks = {}
            if self.g is not None:
                self.g.rejected_field_picks = self.rejected_picks
        self.sync_rejected_pick_day()
        self.combat = CombatHUD(self.g, log, self.r.ocr, auto_battle=auto_battle, is_flying=self.flying)
        with np.load(ASSETS / "digits.npz") as data:
            self.digits = dict(data)
        with np.load(ASSETS / "flight.npz") as data:
            self.flight_keys = dict(data)
        self.flight_soft_keys = {
            key: cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 1.35)
            for key, ref in self.flight_keys.items()
        }

    def detail(self, frame):
        state = self.r.ocr.fields(
            frame,
            {
                "name": ((1700, 495, 2035, 547), False),
                "owned": ((1605, 322, 1715, 366), True),
                "toggle": ((1784, 1104, 1946, 1154), True),
            },
        )
        if not state["owned"].isdigit():
            crop = frame.crop((1598, 294, 1718, 371)).resize((360, 231))
            state["owned"] = "".join(
                row[0] for row in self.r.ocr.words(crop) if row[2] > 80
            )
        mask = np.uint8(np.array(frame.crop((1607, 324, 1750, 363))).min(2) > 177)
        boxes = sorted(
            tuple(b)
            for b in cv2.connectedComponentsWithStats(mask)[2][1:]
            if b[4] >= 15
        )
        digits = []
        for x, y, w, h, area in boxes:
            if not (15 <= h <= 30 and 3 <= w <= 22):
                continue
            glyph = cv2.resize(
                mask[y : y + h, x : x + w].astype(np.float32),
                (16, 24),
                interpolation=cv2.INTER_AREA,
            )
            err, key = min(
                (float(np.abs(ref - glyph).mean()), k) for k, ref in self.digits.items()
            )
            if err > 0.23:
                digits = []
                break
            digits.append(key[0])
        if digits:
            state["owned"] = "".join(digits)
        # The little blue information icon beside long names sometimes enters OCR.
        # Isolate the dark name ink from the pale panel before enlarging the line.
        rgb = np.asarray(frame.crop((1630, 498, 2095, 545)))
        ink = np.uint8(rgb.max(2) < 106)
        nonzero = cv2.findNonZero(ink)
        if nonzero is not None:
            from PIL import Image

            x, y, w, h = cv2.boundingRect(nonzero)
            if 18 <= w <= 360 and h > 12:
                binary = cv2.copyMakeBorder(
                    255 - 255 * ink[y : y + h, x : x + w],
                    10,
                    10,
                    13,
                    13,
                    cv2.BORDER_CONSTANT,
                    value=255,
                )
                text = "".join(
                    z[0]
                    for z in self.r.ocr.words(
                        Image.fromarray(cv2.resize(binary, None, fx=3, fy=3))
                    )
                )
                if re.fullmatch(r"[\u4e00-\u9fff]{2,12}", text):
                    state["clean_name"] = text
        if state["toggle"] not in {"追踪", "取消追踪"}:
            for key, label in [
                ("disable_tracking", "取消追踪"),
                ("enable_tracking", "追踪"),
            ]:
                if self.nav.landmark(frame, key, (1795, 1101, 1943, 1159)):
                    state["toggle"] = label
                    break
        for key, name in [
            ("catalog", "红果"),
            ("catalog_tracked", "月麻"),
            ("wood-start", "软木"),
        ]:
            if self.nav.landmark(
                frame, key + "_name", (1826, 496, 1907, 549)
            ) and self.nav.landmark(frame, key + "_portrait", (1812, 329, 1926, 449)):
                state["name"] = name
                break
        return state

    def select(self, item):
        names = catalogue_names(item)

        def matches_detail(state):
            return state["name"] in names or state.get("clean_name") in names

        f = self.nav.go("catalog")
        self.g.sleep(0.4)
        f, _ = self.nav.wait({"catalog"})
        state = self.detail(f)
        if matches_detail(state):
            return f, state

        def visible(frame):
            return [
                row
                for x in (651, 1100)
                for row in self.nav.labels(frame, (x, 345, x + 235, 1137))
            ]

        seen_target = False

        def select_visible(rows):
            nonlocal seen_target
            for _ in range(3):
                entry = next((xy for label, xy in rows if label in names), None)
                if not entry:
                    break
                seen_target = True
                self.nav.click(*entry)
                self.g.sleep(0.45)
                frame, _ = self.nav.wait({"catalog"})
                state = self.detail(frame)
                if matches_detail(state):
                    return frame, state
                self.log(
                    f"图鉴点击 {item} 后读到 {state['name']}，重新定位", flush=True
                )
                rows = visible(frame)
            return None

        selected = select_visible(visible(f))
        if selected:
            return selected
        # Start with the expected category, then search the other tabs for
        # custom entries or a catalogue reorganized by a game update.
        complete_tabs = set()
        for tab_y in catalogue_tabs(names):
            self.nav.click(500, tab_y)
            f, _ = self.nav.wait({"catalog"})
            state = self.detail(f)
            if matches_detail(state):
                return f, state
            selected = select_visible(visible(f))
            if selected:
                return selected
            self.g.scroll(1040, 715, 120)
            self.g.sleep(0.85)
            previous = None
            first_page = None
            readable = True
            for _ in range(24):
                f, _ = self.nav.wait({"catalog"})
                rows = visible(f)
                selected = select_visible(rows)
                if selected:
                    return selected
                page_rows = [
                    (s, xy[1] // 8)
                    for s, xy in rows
                    if re.fullmatch(r"[\u4e00-\u9fff]{2,14}", s)
                ]
                readable = readable and bool(page_rows)
                if first_page is None:
                    first_page = frozenset(s for s, _ in page_rows)
                if page_rows == previous:
                    if readable:
                        complete_tabs.add(first_page)
                    break
                previous = page_rows
                self.g.scroll(1030, 772, -4)
                self.g.sleep(0.45)
        if len(complete_tabs) == 5 and not seen_target:
            raise FieldTargetUnavailable(f"已读完五个不同分类的采集图鉴，未找到 {item}")
        raise Stopped(f"采集图鉴未能完整核实 {item}")

    def tracking(self, item, *, target_stock=None):
        task_events.step("核对图鉴追踪", item)
        frame, state = self.select(item)
        if state["toggle"] == "追踪" or (
            target_stock is not None
            and state["owned"].isdigit()
            and int(state["owned"]) >= target_stock
        ):
            # Let the catalogue finish syncing after travel before toggling it.
            self.g.sleep(0.6)
            frame, state = self.select(item)
        if not state["owned"].isdigit():
            raise Stopped("图鉴库存未读清")
        before = int(state["owned"])
        if target_stock is not None and before >= target_stock:
            return None, before
        sprite = Sprite(frame)
        if state["toggle"] == "取消追踪":
            self.nav.go("world")
            return sprite, before
        for attempt in range(2):
            if self.confirm_tracking(item, sprite, state):
                self.nav.go("world")
                return sprite, before
            # The catalogue can briefly show an inactive button after a transfer.
            # Read the target again before deciding whether another click is needed.
            self.g.sleep(1.2)
            _, state = self.select(item)
            if target_stock is not None:
                if not state["owned"].isdigit():
                    raise Stopped("图鉴库存未读清")
                before = int(state["owned"])
                if before >= target_stock:
                    return None, before
            if state["toggle"] == "取消追踪":
                self.nav.go("world")
                return sprite, before
            if state["toggle"] != "追踪":
                break
            if attempt:
                raise FieldTargetUnavailable(
                    f"地图没有确认正在追踪 {item}，两次启动后同一材料仍显示「追踪」"
                )
        raise Stopped(f"地图没有确认正在追踪 {item}")

    def confirm_tracking(self, item, sprite, state):
        if state["toggle"] == "追踪":
            route = self.gathering_routes.get(item)
            if route:
                route.pins.tracking_restarted()
            self.nav.click(1870, 1126)
            self.g.sleep(0.6)
            shown, scene = self.nav.wait(
                {"map", "map_overlap", "catalog", "world", "tracking_transfer"}, 15
            )
            if scene == "tracking_transfer":
                self.nav.click(1675, 882)
                self.g.sleep(1)
                shown, scene = self.nav.wait(
                    {"map", "map_overlap", "catalog", "world"}, 30
                )
            if scene == "world":
                for _ in range(4):
                    if self.marker(shown, sprite):
                        return True
                    self.g.sleep(0.25)
                    shown = self.g.frame()
                    if friend_panel_state(shown):
                        shown, _ = self.nav.wait({"world"})
        elif state["toggle"] != "取消追踪":
            raise Stopped(f"未读清 {item} 的追踪按钮")
        frame = self.nav.go("map")
        for _ in range(5):
            banner = self.r.ocr.fields(
                frame, {"target": ((1010, 185, 1392, 242), False)}
            )["target"]
            if re.search(re.escape(item) + r"追?踪中", banner):
                return True
            if state["toggle"] == "取消追踪" and sprite.matches(
                frame, (400, 70, 2380, 1240), (30, 34, 38), 1
            ):
                return True
            self.g.sleep(0.3)
            frame = self.g.frame()
            if friend_panel_state(frame):
                frame = self.nav.go("map")
        _, confirmed = self.select(item)
        return confirmed["toggle"] == "取消追踪"

    def marker(self, frame, sprite, last=None, *, local_only=False):
        # Do not match the identical sprite in the minimap, character bar or hotkeys.
        boxes = []
        if last:
            boxes.append(
                (
                    max(0, last.x - 425),
                    max(120, last.y - 285),
                    min(2560, last.x + 425),
                    min(1270, last.y + 285),
                )
            )
        if not local_only:
            boxes.append((0, 110, 2560, 1280))
        for box in boxes:
            hits = sprite.matches(frame, box, (48, 55, 62))
            hits = [
                (x, y)
                for _, x, y in hits
                if not (x < 430 and y < 365) and self.badge(frame, x, y)
            ]
            for x, y in hits:
                parts = range_glyphs(frame, x, y)
                digits = []
                for glyph in parts:
                    err, key = min(
                        (float(np.abs(ref - glyph).mean()), key)
                        for key, ref in self.digits.items()
                    )
                    if err > 0.23:
                        break
                    digits.append(key[0])
                if parts and len(digits) == len(parts):
                    return Marker(x, y, int("".join(digits)))
                crop = frame.crop((x - 54, y + 32, x + 54, y + 76)).resize((432, 176))
                distance = metres("".join(word[0] for word in self.r.ocr.words(crop)))
                if distance is not None and len(str(distance)) >= len(parts):
                    return Marker(x, y, distance)
                if one_metre_label(frame, x, y):
                    return Marker(x, y, 1)
            if hits:
                x, y = hits[0]
                return Marker(x, y, None)
        return None

    def stationary_marker(self, sprite, samples=5, *, require_distance=True):
        """Read the named world's badge without adjusting the camera or moving."""
        previous = None
        for attempt in range(samples):
            if attempt:
                self.g.sleep(0.22)
            frame, _ = self.nav.wait({"world"})
            current = self.marker(frame, sprite, previous)
            if (
                current
                and previous
                and math.hypot(previous.x - current.x, previous.y - current.y) <= 45
            ):
                measured = (
                    previous.metres is not None
                    and current.metres is not None
                    and abs(previous.metres - current.metres) <= 2
                )
                if measured or not require_distance:
                    return Marker(
                        current.x,
                        current.y,
                        min(previous.metres, current.metres) if measured else None,
                    )
            previous = current
        return None

    def stationary_distance(self, sprite, samples=5):
        marker = self.stationary_marker(sprite, samples)
        return marker.metres if marker else None

    def terrain_marker(self, sprite, *, advance=False):
        """Read distance for an independently identified map pin. Never infer pin identity from a turn."""
        marker = self.stationary_marker(sprite, require_distance=False)
        for _ in range(5):
            if marker is None or marker.metres is not None:
                return marker
            x, y = marker.x - 1280, marker.y - 720
            if abs(x) <= 90 and abs(y) <= 150:
                break
            self.combat.poll()
            dx = horizontal_turn(x, None, None, False) if abs(x) > 90 else 0
            dy = round(np.clip(y * 0.30, -60, 60)) if abs(y) > 150 else 0
            self.g.turn(dx, dy)
            self.g.sleep(0.24)
            marker = self.stationary_marker(sprite, require_distance=False)
        if marker and marker.metres is None and abs(marker.x - 1280) <= 90:
            # The portrait can settle before the distance digits finish appearing.
            self.g.sleep(0.18)
            marker = self.stationary_marker(sprite, require_distance=False)
        if advance:
            for _ in range(2):
                if (
                    marker is None
                    or marker.metres is not None
                    or abs(marker.x - 1280) > 90
                ):
                    break
                self.combat.poll()
                interrupted = self.g.hold("W", 0.35, self.combat.poll)
                self.g.sleep(0.18)
                marker = self.stationary_marker(sprite, require_distance=False)
                if interrupted is True:
                    break
        return marker

    def check_waypoint_target(self, item, sprite):
        distance = self.stationary_distance(sprite)
        if distance is not None and distance > 150:
            from .map_target import choose_nearer

            if choose_nearer(self, item, sprite, distance):
                self.clear_rejected_picks(item)

    @staticmethod
    def badge(frame, x, y):
        sample = np.asarray(frame.crop((x - 40, y - 40, x + 41, y + 41)))
        ys, xs = np.ogrid[-40:41, -40:41]
        ring = (xs * xs + ys * ys >= 27**2) & (xs * xs + ys * ys <= 32**2)
        return np.mean(sample[ring].max(axis=1) < 115) > 0.52

    def resource_row(self, frame, dy=0):
        from .wood_source import resource_interaction_icon, wood_source_caption

        origin = self.prompt_key_offset(frame)
        if origin is None:
            return None
        dy += origin
        icon = resource_interaction_icon(frame, dy)
        if not icon:
            return None
        name = wood_source_caption(frame, dy)
        if not name:
            name = self.r.ocr.fields(
                frame, {"item": ((1600, 735 + dy, 1910, 783 + dy), False)}
            )["item"]
        if not re.fullmatch(r"[\u3400-\u9fff·]{1,16}", name or ""):
            name = caption_signature(frame, dy)
        return (icon, name) if name else None

    def same_resource_row(self, frame, expected, *, observed=None, dy=0):
        if observed is None:
            observed = self.resource_row(frame, dy)
        if (
            not observed
            or not expected
            or len(expected) != 2
            or expected[0] != observed[0]
            or not isinstance(expected[1], str)
        ):
            return False
        reference = expected[1]
        if not reference.startswith(CAPTION_PREFIX):
            return reference == observed[1]
        current = observed[1]
        if not current.startswith(CAPTION_PREFIX):
            offset = self.prompt_key_offset(frame)
            if offset is None:
                return False
            current = caption_signature(frame, offset + dy)
        return same_caption(reference, current)

    def row_rejected(self, item, frame, dy=0, *, observed=None):
        rejected = self.rejected_picks.get(item)
        if not rejected:
            return False
        row = observed if observed is not None else self.resource_row(frame, dy)
        return bool(
            row
            and (
                row in rejected
                or any(
                    isinstance(expected, tuple)
                    and expected[1].startswith(CAPTION_PREFIX)
                    and self.same_resource_row(frame, expected, observed=row, dy=dy)
                    for expected in rejected
                )
                or any(
                    isinstance(entry, RejectedSibling)
                    and self.same_resource_row(frame, entry.row, observed=row, dy=dy)
                    and sibling_layout(self, frame, entry.row, dy) == entry.slots
                    for entry in rejected
                )
            )
        )

    def reject_pick(self, item, frame):
        row = self.resource_row(frame)
        if row is not None:
            rejected = self.rejected_picks.setdefault(item, set())
            slots = sibling_layout(self, frame, row)
            if slots and any(slots):
                rejected.add(RejectedSibling(row, slots))
                return True
            if slots is None and any(
                self.same_resource_row(frame, row, dy=dy) for dy in (-72, 72)
            ):
                return False
            rejected.add(row)
            if not row[1].startswith(CAPTION_PREFIX):
                shape = caption_signature(frame, self.prompt_key_offset(frame))
                if shape:
                    rejected.add((row[0], shape))
        return row is not None

    def clear_rejected_picks(self, item):
        self.rejected_picks.pop(item, None)
        route = self.gathering_routes.get(item)
        if route:
            route.sibling = None

    def sync_rejected_pick_day(self):
        day = getattr(self.db, "day", None)
        if (
            self.g is not None
            and isinstance(day, str)
            and getattr(self.g, "rejected_pick_day", None) != day
        ):
            self.rejected_picks.clear()
            self.g.rejected_pick_day = day

    def candidate_pick(self, frame, item, near, dy=0):
        if (
            not near
            or not isinstance(frame, Image.Image)
            or not self.selected_prompt_key(frame)
        ):
            return None
        row = self.resource_row(frame, dy)
        if (
            not row
            or unrelated_shrub(item, row)
            or self.row_rejected(item, frame, dy, observed=row)
        ):
            return None
        return row

    def prompt(self, frame, item, near=False):
        dy = self.prompt_key_offset(frame)
        if dy is None or self.row_rejected(item, frame):
            return False
        box = (1601, 735 + dy, 1910, 783 + dy)
        name = self.r.ocr.fields(frame, {"item": (box, False)})["item"]
        names = catalogue_names(item)
        if name in names:
            return True
        if (
            near
            and item in TREE_PRODUCTS
            and item in SOURCE_OUTPUTS.get(hardwood_source(frame, name, dy), ())
        ):
            return True
        if (
            near
            and ground_resource(item)
            and (
                name in {"挖掘", "采矿"}
                or name in {item + "矿脉", item + "矿床", item + "矿点"}
            )
        ):
            return True
        if (
            near
            and item in {"软木", "原木"}
            and self.nav.landmark(frame, "axe_icon", (1520, 725 + dy, 1599, 795 + dy))
            and (
                re.fullmatch(r"[\u3400-\u9fff·]{1,16}", name or "")
                or self.near_interaction_label(frame)
            )
        ):
            return True
        # Secondary OCR is restricted to the actual selected caption. Other
        # rows can show the same material or a different nearby interaction.
        return any(
            label.strip("·[]【】") in names for label, _ in self.nav.labels(frame, box)
        )

    def select_prompt(self, frame, item, near=False, *, expected=None):
        base = self.prompt_key_offset(frame)
        if base is None:
            return False
        # Offsets and wheel direction are relative to the real F row.
        indices = (1, -1, 2, -2, 3, -3, 4, -4)
        rows = self.r.ocr.fields(
            frame,
            {
                i: (
                    (1600, 735 + base + i * ROW_STEP, 1910, 783 + base + i * ROW_STEP),
                    False,
                )
                for i in indices
                if abs(base + i * ROW_STEP) <= 4 * ROW_STEP
            },
        )
        rejected = self.rejected_picks.get(item)
        if rejected:
            selected = self.resource_row(frame)
            ranked = selected and any(
                isinstance(entry, RejectedSibling) and entry.row == selected
                for entry in rejected
            )
            rows = {
                i: name
                for i, name in rows.items()
                if not self.row_rejected(item, frame, i * 72)
                and not (ranked and self.same_resource_row(frame, selected, dy=i * 72))
            }
        names = catalogue_names(item)
        index = next((i for i, name in rows.items() if name in names), None)
        if index is None and near and item in TREE_PRODUCTS:
            index = next(
                (
                    i
                    for i, name in rows.items()
                    if item
                    in SOURCE_OUTPUTS.get(
                        hardwood_source(frame, name, base + i * 72), ()
                    )
                ),
                None,
            )
        if index is None and near and item in {"软木", "原木"}:
            index = next(
                (
                    i
                    for i, name in rows.items()
                    if re.fullmatch(r"[\u3400-\u9fff·]{1,16}", name or "")
                    and self.nav.landmark(
                        frame,
                        "axe_icon",
                        (1520, 725 + base + i * 72, 1599, 795 + base + i * 72),
                    )
                ),
                None,
            )
        if index is None and near and not self.candidate_pick(frame, item, near):
            index = next(
                (i for i in rows if self.candidate_pick(frame, item, near, i * 72)),
                None,
            )
        if expected is not None:
            index = next(
                (
                    i
                    for i in rows
                    if self.candidate_pick(frame, item, near, i * ROW_STEP) == expected
                ),
                None,
            )
        if index is None:
            return False
        self.scroll_prompt(base, -1 if index > 0 else 1)
        self.g.sleep(0.25)
        return True

    def scroll_prompt(self, offset, ticks):
        if getattr(self.g, "uses_aligned_pointer", False) is True:
            if offset is None:
                return False
            self.g.scroll(1642, 759 + offset, ticks)
        else:
            self.g.wheel(ticks)
        return True

    KEY_BOX = PICKUP_KEY_BOX

    def prompt_key_offset(self, frame):
        if not isinstance(frame, Image.Image):
            return None
        column = frame.crop(KEY_COLUMN)
        pixels = column.tobytes()
        if pixels != self._last_key_column:
            self._last_key_column = pixels
            self._last_key_offset = selected_key_offset(column, self.nav.refs)
        return self._last_key_offset

    def selected_prompt_key(self, frame):
        return self.prompt_key_offset(frame) is not None

    def has_prompt_key(self, crop):
        area = edges(np.asarray(crop))
        return any(
            cv2.matchTemplate(area, self.nav.refs[key], cv2.TM_CCORR_NORMED).max()
            > 0.72
            for key in ("pickup_key", "ground_key")
        ) or soft_pickup_key(crop, self.nav.refs)

    def near_interaction_label(self, frame):
        # A small client softens the F glyph. Require its outline, the pale
        # selected row and a readable caption before steering around that row.
        dy = self.prompt_key_offset(frame)
        if dy is None:
            return None
        box = (1600, 735 + dy, 1830, 783 + dy)
        if np.median(np.asarray(frame.crop(box).convert("L"))) < 190:
            return None
        return next(
            (
                label
                for label, _ in self.nav.labels(frame, box)
                if re.fullmatch(r"[\u3400-\u9fff·]{2,16}", label)
            ),
            None,
        )

    def new_prompt(self):
        self.combat.poll()
        return selected_key_offset(self.g.region(KEY_COLUMN), self.nav.refs) is not None

    def flying(self, frame):
        def glyph(key, x, y, native_min, soft_min):
            ref = self.flight_keys[key]
            height, width = ref.shape
            # These HUD controls stay at the same reference position even in
            # the 1024px recording. Allow a few pixels of rasterisation drift.
            margin = 4
            box = (x - margin, y - margin, x + width + margin, y + height + margin)
            tile = edges(np.asarray(frame.crop(box)))
            if cv2.countNonZero(tile) < cv2.countNonZero(ref) * 0.25:
                return False
            if cv2.matchTemplate(tile, ref, cv2.TM_CCORR_NORMED).max() > native_min:
                return True
            soft = cv2.GaussianBlur(tile.astype(np.float32), (0, 0), 1.35)
            return (
                cv2.matchTemplate(
                    soft, self.flight_soft_keys[key], cv2.TM_CCOEFF_NORMED
                ).max()
                > soft_min
            )

        if not (
            glyph("wings", 2295, 1302, 0.61, 0.70)
            or glyph("gauge", 1448, 1040, 0.61, 0.65)
        ):
            return False
        if glyph("space", 2395, 806, 0.65, 0.76) and glyph(
            "ctrl", 2420, 856, 0.65, 0.76
        ):
            return True
        labels = self.r.ocr.fields(
            frame,
            {
                "up": ((2255, 796, 2382, 841), True),
                "down": ((2285, 846, 2408, 888), True),
            },
        )
        return "高度" in labels["up"] and "高度" in labels["down"]

    def takeoff(self, *, in_place=False):
        frame, _ = self.nav.wait({"world"})
        if self.flying(frame):
            return True
        for move in (None,) if in_place else (None, "A", "D", "S"):
            if move:
                self.g.hold(move, 1.7 if move == "D" else 1.0, self.combat.poll)
            for _ in range(3):
                self.g.hold("SPACE", 0.09)
                self.g.sleep(0.18)
            for _ in range(5):
                self.g.sleep(0.35)
                frame = self.g.frame()
                if friend_panel_state(frame):
                    frame, _ = self.nav.wait({"world"})
                self.combat.frame(frame)
                if self.flying(frame):
                    return True
        if in_place:
            raise NavigationStall("高处近点下方未能原地起飞，改查其他采集点")
        self.log("未看到飞行奇波的升降提示，改为步行接近当前世界标记。", flush=True)
        return False

    def land(self):
        footing = LandingStability()
        dismounted = False
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            frame, _ = self.nav.wait({"world"})
            if self.nav.frame_observer != self.combat.frame:
                self.combat.frame(frame)
            now = time.monotonic()
            if self.flying(frame):
                if dismounted:
                    footing.phase = None
                elif footing.settled("descent", frame, now):
                    self.nav.press("T")
                    dismounted = True
                    deadline = time.monotonic() + 8
                else:
                    self.g.hold("CTRL", 0.7, self.combat.poll)
                    continue
            elif not on_foot_skills_visible(frame):
                footing.phase = None
            elif footing.settled("on_foot", frame, now):
                return
            self.g.sleep(0.22)
        raise Stopped("未能确认角色在地面站稳，已停止地面交互")

    def detour(self, attempt, flight, interrupt=None, *, first_side="A", y=0):
        side = first_side if attempt % 2 else ("D" if first_side == "A" else "A")
        keys = ("W", side)
        if flight and attempt >= 2:
            vertical = "CTRL" if y > 65 else "SPACE"
            if attempt == 4:
                vertical = "SPACE" if vertical == "CTRL" else "CTRL"
            keys += (vertical,)
        seconds = (0.40, 0.50, 0.60, 0.75)[attempt - 1]
        self.log(
            f"前进后距离持续不变，第 {attempt} 次短距绕行（{'+'.join(keys)}）。",
            flush=True,
        )
        self.g.hold(keys, seconds, interrupt)

    def clear_flight_origin(
        self, item, sprite, frame, marker, side, interrupt, *,
        low_rim=False, retreat_first=False, vine_cliff=False,
    ):
        """Return the last verified marker after clearing a roof or ledge."""
        observations = []

        def move(keys, seconds):
            nonlocal frame, marker
            if self.node_progress and self.node_progress.checkpoint is not None:
                if time.monotonic() >= self.node_progress.checkpoint:
                    raise BatchCheckpoint()
            if interrupt() is True or self.g.hold(keys, seconds, interrupt) is True:
                return "unknown"
            before, original = frame, marker
            states = []
            observations.clear()
            for delay in (0.22, 0.17):
                self.g.sleep(delay)
                frame, _ = self.nav.wait({"world"})
                self.combat.frame(frame)
                if not self.flying(frame) or interrupt() is True:
                    return "unknown"
                marker = self.marker(frame, sprite, original)
                if not marker:
                    return "unknown"
                if low_rim and abs(marker.x - original.x) > 300:
                    return "unknown"
                if vine_cliff and (
                    original.metres is None or marker.metres is None
                    or abs(marker.x - original.x) > (65 if keys == "SPACE" else 130)
                    or abs(marker.y - original.y) > 260
                    or abs(marker.metres - original.metres) > 8
                ):
                    return "unknown"
                if original.metres is not None and marker.metres is not None:
                    if abs(original.metres - marker.metres) > (8 if low_rim else 15):
                        return "unknown"
                shift = math.hypot(marker.x - original.x, marker.y - original.y)
                motion = world_motion(before, frame).state
                if motion == "still" and shift <= 7:
                    states.append("still")
                elif motion == "changed" and (
                    shift >= 5
                    or (
                        original.metres is not None
                        and marker.metres is not None
                        and abs(original.metres - marker.metres) >= 2
                    )
                ):
                    states.append("moved")
                elif vine_cliff:
                    states.append("unknown")
                else:
                    return "unknown"
                if vine_cliff:
                    observations.append((frame, marker))
            if vine_cliff:
                first, last = (sample for _, sample in observations)
                if math.hypot(first.x - last.x, first.y - last.y) > 35 or abs(first.metres - last.metres) > 2:
                    return "unknown"
                # On a fixed camera, ascending moves the same ground marker
                # down. Leaves and the flying companion can defeat terrain flow.
                if keys == "SPACE":
                    down = min(first.y, last.y) - original.y
                    if down >= 18 or (down >= 5 and states == ["moved", "moved"]):
                        return "moved"
                    return "still" if states == ["still", "still"] else "unknown"
                if keys == "W" and max(first.metres, last.metres) <= original.metres - 2:
                    return "moved"
            return states[0] if states[0] == states[1] else "unknown"

        if vine_cliff:
            def wall_visible():
                # A wall in either settled view vetoes forward movement.
                return any(obstacle_ahead(view, view, target=(pin.x, pin.y), flight=True).blocked
                           for view, pin in observations)

            backed_out = False
            for attempt in range(1, 6):
                rise = move("SPACE", 0.75)
                if rise == "unknown":
                    return False
                if rise == "moved":
                    if wall_visible():
                        self.log(f"{item} 第 {attempt} 段升高后岩面仍可见，保持航向。", flush=True)
                        continue
                    if abs(marker.x - 1280) > 160:
                        return False
                    start = marker.metres
                    forward = move("W", 0.45)
                    if forward == "unknown":
                        return False
                    closer = max(pin.metres for _, pin in observations) <= start - 2
                    if forward == "moved" and closer and not wall_visible():
                        self.log(f"{item} 水平越过岩面，原标距离 {start} → {marker.metres} 米。", flush=True)
                        return marker
                    if forward == "moved":
                        continue
                if backed_out or move(("S", side), 0.48) != "moved":
                    return False
                backed_out = True
                self.log(f"{item} 短侧退已脱离原位，重新垂直升高。", flush=True)
            return False

        def advance_over_rim():
            # Rising puts the ground marker lower on screen. Keep the achieved
            # height while crossing the lip, before the camera follows it down.
            if abs(marker.x - 1280) > 160:
                return "unknown"
            before_range = marker.metres
            state = move("W", 0.40)
            if (state == "moved" and before_range is not None and marker.metres is not None
                    and marker.metres > before_range + 1):
                return "unknown"
            return state

        action = "短侧退后再升高" if retreat_first else "原地升高"
        self.log(f"{item} 骑乘航路持续受阻，先{action}并核对地形和标记。", flush=True)
        if retreat_first and move(("S", side), 0.42) != "moved":
            return False
        rise = move("SPACE", 0.85)
        if rise == "unknown":
            return False
        if rise == "moved":
            if not low_rim and (abs(marker.x - 1280) > 110 or abs(marker.y - 720) > 170):
                return marker
            forward = advance_over_rim() if low_rim else move("W", 0.58)
            if forward != "still":
                return marker if forward == "moved" else False
        # The observed ascent or subsequent forward probe is physically blocked.
        # Back out of the seam once. Only try climbing again if the exit moved.
        exit_move = move(("S", side), 0.48)
        if exit_move == "still" and rise == "still":
            raise FlightOriginBlocked(
                f"{item} 飞行原位上升及短侧退后，标记与两侧地形均未移动"
            )
        if exit_move != "moved":
            return False
        self.log(f"{item} 短侧退后已核实离开原位，垂直爬升后重新对准目标。", flush=True)
        if move("SPACE", 0.95) != "moved":
            return False
        if low_rim and advance_over_rim() != "moved":
            return False
        return marker

    def cross_near_ledge(self, item, sprite, frame, original, interrupt):
        """Rise past a nearby raised edge before moving towards the tracked badge."""
        if not self.flying(frame):
            self.takeoff(in_place=True)
        self.log(
            f"{item} 标记在上方 {720 - original.y} 像素，原地上升后再靠近。", flush=True
        )
        rises = advances = 0
        previous = original
        best_y = original.y
        for _ in range(12):
            frame, _ = self.nav.wait({"world"})
            marker = self.marker(frame, sprite, previous)
            if marker is None or marker.metres is None:
                # Mounting can briefly cover the digits. An unchanged, high
                # portrait at the just-confirmed near position permits one
                # short ascent; landing and interaction still require range.
                if (
                    marker is not None
                    and not rises
                    and self.flying(frame)
                    and marker.y <= 505
                    and math.hypot(marker.x - original.x, marker.y - original.y) <= 45
                ):
                    self.g.hold("SPACE", 0.55, interrupt)
                    rises += 1
                self.g.sleep(0.2)
                continue
            close = (
                marker.metres <= 6
                and previous.metres is not None
                and previous.metres <= 6
            )
            previous = marker
            if close and (
                self.prompt(frame, item, near=True)
                or self.candidate_pick(frame, item, True)
            ):
                if self.flying(frame):
                    self.land()
                return
            if not self.flying(frame) or marker.metres > 12:
                raise NavigationStall(f"{item} 越过高处边缘时未能保持飞行与近距定位")
            best_y = max(best_y, marker.y)
            if not rises or marker.y < 560:
                if rises >= 3 or (rises >= 2 and best_y - original.y < 50):
                    break
                self.g.hold("SPACE", 0.55, interrupt)
                rises += 1
            else:
                offset = marker.x - 1280
                if abs(offset) > 105:
                    self.g.turn(horizontal_turn(offset, None, marker.metres, False), 0)
                elif advances < 2:
                    self.g.hold("W", 0.25, interrupt)
                    advances += 1
                elif close and marker.y >= 615 and best_y - original.y >= 75:
                    self.land()
                    return
                else:
                    break
            self.g.sleep(0.24)
        raise NavigationStall(f"{item} 限定的升高与短距靠近未越过边缘，改查其他采集点")

    def save_mounted_adjustment(self, action, before, after, *, mode="mounted"):
        stop_file = os.environ.get("MERCHANT_STOP_FILE")
        if not stop_file:
            return
        directory = Path(stop_file).parent
        try:
            for moment, image in (("before", before), ("after", after)):
                image.save(directory / f"{mode}-{action}-{moment}.png")
        except OSError as exc:
            self.log(f"当前工单未能保存定向移动画面：{exc}", flush=True)

    def mounted_adjustment(self, item, sprite, before, frame, start, attempts, *, pick):
        """Try a bounded world control at the existing verified pin, then measure it."""
        if (not isinstance(frame, Image.Image) or self.nav.scene(before) != "world"
                or self.nav.scene(frame) != "world" or not self.flying(before) or not self.flying(frame)):
            return None
        old_offset, offset = self.prompt_key_offset(before), self.prompt_key_offset(frame)
        if old_offset is not None or offset is not None:
            if (pick and offset is not None and offset == old_offset
                    and self.prompt(before, item) and self.prompt(frame, item)):
                return dict(prompt=True, named=True, metres=start.metres,
                            candidate=self.candidate_pick(frame, item, False), candidate_marker=start)
            return None
        if obstacle_ahead(before, frame, target=(start.x, start.y), flight=True).blocked:
            return None
        dx = start.x - 1280
        side = ("A",) if dx < -120 else ("D",) if dx > 120 else ()
        keys = side if abs(dx) > 480 else ("W", *side)
        if "walk" not in attempts or (attempts["walk"] > 0 and attempts["walk"] < 4):
            action = "walk"
            title = f"短按 {'+'.join(keys)}"
        elif start.metres <= 7 and start.y >= 860 and "lower" not in attempts:
            action, title = "lower", "短按骑乘降低高度 Ctrl"
        elif (pick and "badge" not in attempts and 480 <= start.x <= 2110 and 310 <= start.y <= 1160
              and not (1080 <= start.x <= 1480 and start.y >= 560)
              and self.badge(before, start.x, start.y) and self.badge(frame, start.x, start.y)):
            action, title = "badge", "点按当前资源的世界追踪图标"
        else:
            return None
        count = attempts.get(action, 0)
        attempts[action] = -1
        task_events.step("原地核对定向移动", f"{item} {start.metres} 米，{title}，保留当前追踪")
        if action == "badge":
            self.g.click(start.x, start.y)
        else:
            self.g.hold("CTRL" if action == "lower" else keys,
                        0.35 if start.metres <= 7 else 0.65, self.combat.poll)
        end = time.monotonic() + 1.7
        last = start
        previous = frame
        fresh = frame
        last_offset = None
        while time.monotonic() < end:
            self.g.sleep(0.14)
            fresh = self.g.frame()
            if self.nav.scene(fresh) != "world":
                self.save_mounted_adjustment(action, frame, fresh)
                raise MountedApproachUnavailable(f"{item} {title}后世界界面已改变，暂停操作并保留追踪")
            self.combat.frame(fresh)
            offset = self.prompt_key_offset(fresh)
            mark = self.marker(fresh, sprite, last, local_only=True)
            if (pick and offset is not None and offset == last_offset and self.prompt(previous, item)
                    and self.prompt(fresh, item)):
                return dict(prompt=True, named=True, metres=mark.metres if mark else None,
                            candidate=self.candidate_pick(fresh, item, False), candidate_marker=mark)
            if mounted_dash.stable_target(last, mark) and mounted_dash.moving_target(start, mark):
                closer = start.metres - mark.metres >= (1 if start.metres <= 7 else 2)
                centred = (abs(dx) - abs(mark.x - 1280) >= 65 and mark.metres <= start.metres + 1)
                if (closer or centred) and world_motion(frame, fresh).state == "changed":
                    attempts[action] = count + 1
                    self.log(f"{item} {title}后实测地形移动，同一标记 "
                             f"({start.x},{start.y},{start.metres}米)→({mark.x},{mark.y},{mark.metres}米)。", flush=True)
                    return fresh
            previous, last_offset, last = fresh, offset, mark
        self.save_mounted_adjustment(action, frame, fresh)
        self.log(f"{item} {title}后未核实靠近或对准，保留原追踪。", flush=True)
        return fresh

    def finish_mounted_dash(self, item, sprite, start, attempts=None):
        """Watch the final dash and its landing without sending another movement."""
        previous = previous_offset = None
        last_mark = start
        trace = []
        next_sample = 0.0
        deadline = time.monotonic() + 4.5
        while time.monotonic() < deadline:
            frame = self.g.frame()
            offset = self.prompt_key_offset(frame)
            if offset is not None and previous_offset == offset:
                self.combat.frame(frame)
                if self.nav.scene(previous) == self.nav.scene(frame) == "world":
                    exact = self.prompt(previous, item) and self.prompt(frame, item)
                    mark = self.marker(frame, sprite, last_mark, local_only=not exact)
                    near = False
                    if not exact and mark is not None and mark.metres is not None and mark.metres <= 6:
                        before = self.marker(previous, sprite, mark, local_only=True)
                        near = (same_close_marker(before, mark) and self.prompt(previous, item, near=True)
                                and self.prompt(frame, item, near=True))
                    if exact or near:
                        return dict(prompt=True, named=bool(exact), metres=mark.metres if mark else None,
                                    candidate=self.candidate_pick(frame, item, near), candidate_marker=mark)
            if time.monotonic() >= next_sample:
                self.combat.frame(frame)
                mark = self.marker(frame, sprite, last_mark, local_only=True)
                trace.append(mark)
                if mark is not None:
                    last_mark = mark
                next_sample = time.monotonic() + 0.15
            previous, previous_offset = frame, offset
            self.g.sleep(0.065)
        near = mounted_dash.close_dash_receipt(start, trace)
        if near is not None:
            confirmed_metres = near.metres
            if attempts is not None:
                # The last dash has been spent. Only measured short controls at
                # this same portrait can bring the interaction row into range.
                for _ in range(6):
                    fresh, _scene = self.nav.wait({"world"})
                    current = self.marker(fresh, sprite, near, local_only=True)
                    if not mounted_dash.stable_target(near, current) or current.metres > 7:
                        break
                    result = self.mounted_adjustment(item, sprite, frame, fresh, current, attempts, pick=True)
                    if isinstance(result, dict):
                        return result
                    if result is None:
                        break
                    frame = result
                    near = self.marker(frame, sprite, current, local_only=True)
                    if near is None or near.metres is None:
                        break
            raise MountedApproachUnavailable(f"{item} 最后一次冲刺已连续核实 {start.metres}→{confirmed_metres} 米，"
                                             "停留后仍无可确认的采集选项，保留当前追踪")
        raise MountedApproachUnavailable(f"{item} 最后一次冲刺后未持续核实近距落点和采集选项，保留当前追踪")

    def approach_mounted_background(self, item, sprite, frame, stop_at, pick, allow_dash):
        """Send one confirmed dash, then reacquire the tracked resource before moving again."""
        previous = self.marker(frame, sprite)
        sent_from = None
        sent_frame = None
        landing = None
        full_steps = 0
        count = 0
        budget = None
        deadline = time.monotonic() + 14
        settled_at = 0.0
        missing = 0
        near_since = None
        waiting = None
        detail = "骑乘控件或目标距离尚未读清"
        observed_from = previous
        closer_reads = 0
        adjustments = {}
        while time.monotonic() < deadline:
            self.combat.frame(frame)
            self.g.sleep(0.18)
            fresh, _ = self.nav.wait({"world"})
            self.combat.frame(fresh)
            current = self.marker(fresh, sprite, previous)
            stable = mounted_dash.stable_target(previous, current)
            connected = mounted_dash.moving_target(previous, current)
            already_approaching = False
            if not connected or sent_from is not None or current.metres > previous.metres + 1:
                observed_from, closer_reads = current, 0
            elif current.metres < previous.metres:
                closer_reads += 1
                if (closer_reads >= 2 and observed_from is not None and observed_from.metres is not None
                        and observed_from.metres - current.metres >= 3):
                    task_events.step("正在接近当前追踪", f"{item} 连续实读 {observed_from.metres}→{current.metres} 米")
                    observed_from, closer_reads = current, 0
                    deadline = time.monotonic() + 14
                already_approaching = True
            if self.node_progress is not None:
                try:
                    self.node_progress.observe(current.metres if connected else None, 0.0)
                except NavigationStall as exc:
                    raise MountedApproachUnavailable(f"{item} {exc}，保留当前追踪") from exc
            if pick:
                first_offset = self.prompt_key_offset(frame)
                if first_offset is not None and self.prompt_key_offset(fresh) == first_offset:
                    near = stable and same_close_marker(previous, current)
                    exact = self.prompt(frame, item) and self.prompt(fresh, item)
                    if exact or (near and self.prompt(frame, item, near=True)
                                 and self.prompt(fresh, item, near=True)):
                        return dict(prompt=True, named=bool(exact),
                                    metres=current.metres if current else None,
                                    candidate=self.candidate_pick(fresh, item, bool(near)),
                                    candidate_marker=current)
            if not self.flying(frame) or not self.flying(fresh):
                raise MountedApproachUnavailable(f"{item} 骑乘控件已改变，保留当前追踪")
            if time.monotonic() >= settled_at:
                missing = 0 if connected else missing + 1
                if missing >= 5:
                    raise MountedApproachUnavailable(f"{item} 骑乘时未能持续核实同一资源标记，保留当前追踪")
            if stable and not already_approaching and time.monotonic() >= settled_at:
                if sent_from is not None:
                    reduction = sent_from.metres - current.metres
                    shift_limit = 480 if sent_from.metres <= 18 and current.metres <= 6 else 400
                    if not 3 <= reduction <= 32 or math.hypot(
                        current.x - sent_from.x, current.y - sent_from.y
                    ) > shift_limit:
                        # Some accepted presses begin moving after the first two stable reads.
                        if time.monotonic() < settled_at + 1.8:
                            frame, previous = fresh, current
                            continue
                        motion = (world_motion(sent_frame, fresh).state
                                  if isinstance(sent_frame, Image.Image) and isinstance(fresh, Image.Image)
                                  else "unknown")
                        unchanged = mounted_dash.stable_target(sent_from, current)
                        barrier = obstacle_ahead(frame, fresh, target=(current.x, current.y), flight=True)
                        if unchanged and motion == "still" and barrier.blocked:
                            raise NavigationStall(f"{item} 定向冲刺后距离仍为 {current.metres} 米，"
                                                  f"两侧地形静止且前方持续可见{barrier.reason}")
                        response = {"still": "地形静止", "changed": "地形画面已移动",
                                    "unknown": "地形位移未核实"}[motion]
                        raise MountedApproachUnavailable(f"{item} 已发一次冲刺，{response}，"
                            f"未核实接近同一标记（{sent_from.metres}→{current.metres} 米），保留当前追踪")
                    self.log(f"{item} 骑乘冲刺后 {sent_from.metres}→{current.metres} 米。", flush=True)
                    if mounted_dash.full_forward_step(sent_from, current):
                        full_steps = full_steps + 1 if mounted_dash.stable_target(landing, sent_from) else 1
                    else:
                        full_steps = 0
                    landing = current
                    sent_from = None
                    sent_frame = None
                    waiting = None
                if not pick and current.metres <= stop_at:
                    return {"prompt": False, "metres": current.metres}
                if pick and current.metres <= 6:
                    if near_since is None:
                        near_since = time.monotonic()
                    if time.monotonic() - near_since < 1.2:
                        frame, previous = fresh, current
                        continue
                else:
                    near_since = None
                if not allow_dash:
                    raise MountedApproachUnavailable(f"{item} 未启用飞行接近且没有可确认的采集选项，保留当前追踪")
                if budget is None:
                    budget = mounted_dash.world_dash_budget(current.metres)
                remaining = budget - count
                if remaining <= 0:
                    if pick and current.metres <= 7:
                        result = self.mounted_adjustment(item, sprite, frame, fresh, current, adjustments, pick=True)
                        if isinstance(result, dict):
                            return result
                        if result is not None:
                            frame, previous = result, self.marker(result, sprite, current)
                            continue
                    raise MountedApproachUnavailable(f"{item} 已完成 {count} 次限定冲刺，"
                                                     f"距目标 {current.metres} 米，保留当前追踪")
                final_step = (
                    mounted_dash.near_forward_target(previous) and mounted_dash.near_forward_target(current)
                ) or (
                    full_steps >= 2
                    and mounted_dash.final_target(previous, landing)
                    and mounted_dash.final_target(current, landing)
                )
                if not final_step and not (mounted_dash.forward_target(previous, remaining)
                                           and mounted_dash.forward_target(current, remaining)):
                    result = self.mounted_adjustment(item, sprite, frame, fresh, current, adjustments, pick=pick)
                    if isinstance(result, dict):
                        return result
                    if result is not None:
                        frame, previous = result, self.marker(result, sprite, current)
                        continue
                    status = "等待目标进入已验证的骑乘冲刺方向和距离"
                    detail = f"{status}，目标 {current.metres} 米、画面位置 ({current.x},{current.y})，已发 {count} 步"
                    if waiting != status:
                        task_events.step("保持当前追踪", f"{item} {detail}", state="等待中")
                    waiting = status
                    frame, previous = fresh, current
                    continue
                target = current.x, current.y
                obstacle = obstacle_ahead(frame, fresh, target=target, flight=True)
                if obstacle.blocked:
                    if not (obstacle.reason == "前方大面积立面" and full_steps >= 1
                            and mounted_dash.stable_target(current, landing)
                            and stairs_on_heading(frame, fresh, target)):
                        raise MountedApproachUnavailable(f"{item} 当前冲刺方向可见{obstacle.reason}，"
                                                         f"未向该障碍发起冲刺，保留当前追踪")
                if mounted_dash.dash_ready(frame) and mounted_dash.dash_ready(fresh):
                    task_events.step("骑乘接近采集点", f"{item} {current.metres} 米，投递第 {count + 1}/{budget} 次定向冲刺")
                    self.g.click(2442, 1320)
                    sent_from = current
                    sent_frame = fresh
                    count += 1
                    settled_at = time.monotonic() + 0.9
                    deadline = time.monotonic() + 14
                    if pick and final_step:
                        return self.finish_mounted_dash(item, sprite, current, adjustments)
                else:
                    status = "等待骑乘冲刺控件就绪"
                    detail = f"{status}，距目标 {current.metres} 米，已发 {count} 步"
                    if waiting != status:
                        task_events.step("保持当前追踪", f"{item} {detail}", state="等待中")
                    waiting = status
            frame, previous = fresh, current
        raise MountedApproachUnavailable(f"{item} {detail}，保留当前追踪",
                                         attempted=bool(adjustments) or count > 0)

    def approach_foot_background(self, item, sprite, frame, stop_at, pick):
        """Read back a single directed step before sending any further movement."""
        last = self.marker(frame, sprite)
        start = origin = None
        maximum = 1
        sent = 0
        action = ""
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.g.sleep(0.17)
            fresh = self.g.frame()
            if self.nav.scene(fresh) != "world":
                raise BackgroundApproachUnavailable(f"{item} 步行途中界面已改变，保留当前追踪")
            self.combat.frame(fresh)
            current = self.marker(fresh, sprite, last, local_only=last is not None)
            steady = mounted_dash.stable_target(last, current)
            if self.node_progress is not None:
                try:
                    self.node_progress.observe(current.metres if steady else None, 0.0)
                except NavigationStall as exc:
                    raise BackgroundApproachUnavailable(f"{item} 步行未取得移动回执，保留当前追踪") from exc
            offset = self.prompt_key_offset(fresh)
            if pick and offset is not None and offset == self.prompt_key_offset(frame):
                near = same_close_marker(last, current)
                named = self.prompt(frame, item) and self.prompt(fresh, item)
                if named or (near and self.prompt(frame, item, near=True) and self.prompt(fresh, item, near=True)):
                    return dict(prompt=True, named=bool(named), metres=current.metres if current else None,
                                candidate=self.candidate_pick(fresh, item, near), candidate_marker=current)
            if self.flying(frame) or self.flying(fresh):
                raise BackgroundApproachUnavailable(f"{item} 步行姿态已改变，保留当前追踪")
            if steady and not pick and current.metres <= stop_at:
                return dict(prompt=False, metres=current.metres)
            if steady and start is not None and mounted_dash.moving_target(start, current):
                nearer = current.metres <= start.metres - (1 if start.metres <= 7 else 2)
                centred = (action != "W" and current.metres <= start.metres
                           and abs(start.x - 1280) - abs(current.x - 1280) >= 65)
                if (nearer or centred) and world_motion(origin, fresh).state == "changed":
                    self.log(f"{item} 步行 {action} 实测 ({start.x},{start.y},{start.metres}米)"
                             f"→({current.x},{current.y},{current.metres}米)。", flush=True)
                    start = origin = None
                    deadline = time.monotonic() + 2
            if (steady and start is None and sent < maximum and offset is None
                    and self.prompt_key_offset(frame) is None):
                dx = current.x - 1280
                # Edge badges also represent targets behind the player. A side step
                # can be checked here without blindly marching straight ahead.
                action = ("A" if dx < 0 else "D") if abs(dx) > 220 else "W"
                if action == "W" and obstacle_ahead(frame, fresh, target=(current.x, current.y), flight=False).blocked:
                    raise BackgroundApproachUnavailable(f"{item} 前方步行路线尚未核实，保留当前追踪")
                if not sent:
                    maximum = min(24, max(2, current.metres // 2 + 2))
                task_events.step("核实步行接近", f"{item} ({current.x},{current.y}) {current.metres} 米，定向短按 {action}")
                start, origin = current, fresh
                sent += 1
                self.g.hold(action, 0.35 if current.metres <= 7 else 0.65, self.combat.poll)
                deadline = time.monotonic() + 2.1
            frame = fresh
            if current is not None:
                last = current
        if start is not None:
            self.save_mounted_adjustment(action, origin, frame, mode="foot")
            after = f"{last.metres} 米" if last is not None and last.metres is not None else "距离未读清"
            raise BackgroundApproachUnavailable(
                f"{item} 步行短按 {action} 后未核实靠近或对准（{start.metres} 米→{after}），保留当前追踪",
                attempted=True)
        raise BackgroundApproachUnavailable(f"{item} 步行未能继续核实同一目标或采集选项，保留当前追踪")

    def approach(self, item, sprite, stop_at=3, flight=True, pick=False):
        """Centre the world badge, then move a short distance and observe again."""
        task_events.step("接近采集点", item)
        ground = ground_resource(item)
        allow_ledge_flight = flight and pick
        keep_height = False
        landed_for_pick = False
        ranges = ApproachDistance({stop_at, 4, 6, 8})
        travel = 0.0
        foot_marker = None
        foot_reads = 0
        foot_adjusted = False
        first = None
        aligned = getattr(self.g, "uses_aligned_pointer", False) is True
        if aligned:
            first, _ = self.nav.wait({"world"})
            if self.flying(first):
                return self.approach_mounted_background(item, sprite, first, stop_at, pick, flight)
        if pick:
            if first is None:
                first, _ = self.nav.wait({"world"})
            first_marker = self.marker(first, sprite)
            first_distance = None
            if first_marker:
                ranges.read(first_marker.metres, travel)
                if first_marker.metres is not None and first_marker.metres <= 8:
                    self.g.sleep(0.15)
                    first, _ = self.nav.wait({"world"})
                    second = self.marker(first, sprite, first_marker)
                    first_distance = ranges.read(
                        second.metres if second else None, travel
                    )
                    if first_distance is None:
                        first_distance = near_range_bound(first_marker, second)
            first_near = (
                first_distance is not None
                and first_distance <= 6
                and same_close_marker(first_marker, second)
            )
            if first_near and first_distance <= 1 and second.y >= 720:
                foot_marker = second
            matched = first_near and self.prompt(first, item, near=True)
            scrolled = (
                first_near
                and not matched
                and self.select_prompt(first, item, near=True)
            )
            candidate = (
                self.candidate_pick(first, item, first_near)
                if first_near and not matched and not scrolled
                else None
            )
            if matched or candidate:
                if ground and self.flying(first):
                    self.land()
                    flight = False
                else:
                    reached = {
                        "prompt": True,
                        "metres": first_distance,
                        "named": bool(matched and self.prompt(first, item)),
                        "candidate": candidate
                        or self.candidate_pick(first, item, True),
                        "candidate_marker": second,
                    }
                    return reached
            if flight and first_distance is not None and first_distance <= 8:
                keep_height = (
                    not scrolled
                    and second.y <= 505
                    and first_marker.y <= 505
                    and abs(second.x - 1280) <= 450
                    and self.flying(first)
                )
                if not keep_height:
                    if ground and self.flying(first):
                        self.land()
                    flight = False
        if aligned:
            self.combat.frame(first)
            return self.approach_foot_background(item, sprite, first, stop_at, pick)
        if flight and not keep_height:
            flight = self.takeoff()
            if flight and getattr(self.g, "uses_aligned_pointer", False) is True:
                mounted, _ = self.nav.wait({"world"})
                if self.flying(mounted):
                    return self.approach_mounted_background(item, sprite, mounted, stop_at, pick, True)
        marker = None
        last_dir = 1
        missing = stalls = detours = 0
        last_visible_frame = first_missing_frame = None
        best = None
        moved = False
        forward_seconds = progress_at = 0.0
        previous_stride = None
        forward_view = None
        bypass_range = None
        bypass_attempts = 0
        last_rim_range = None
        last_cliff_range = None
        rim_attempts = 0
        last_clearance_metres = None
        still_strides = clearance_attempts = 0
        still_seconds = 0.0
        flight_recovery_metres = None
        stable_badge = 0
        first_side = "A"
        last_pitch = None
        last_turn_x = None
        pitch_stalls = 0
        lower_probe_range = None
        lower_turns = lower_descents = 0
        waiting = 0
        near_frames = 0
        near_interaction = NearInteraction()
        near_probe = None
        tried_near_probe = False
        ledge_reads = 0
        ledge_distance = None
        crossed_ledge = False
        confirmed_distance = None
        obstacle = None
        nearest = 9999
        step = last_progress = 0
        milestone = None
        progress = deque(maxlen=3)
        while step - last_progress < 220:
            step += 1
            # A view is good for exactly the next observation. Turning, losing
            # the marker or handling an interaction discards the straight stride.
            before_forward, forward_view = forward_view, None
            frame, _ = self.nav.wait({"world"})
            current = self.marker(frame, sprite, marker)
            if current is not None:
                last_visible_frame = frame
            previous_range = ranges.value
            distance = ranges.read(current.metres if current else None, travel)
            if ranges.rebased:
                self.log(
                    f"{item} 距离从 {previous_range} 米变为连续三次复核的 {distance} 米，重新计量接近进度。",
                    flush=True,
                )
                before_forward = bypass_range = None
                bypass_attempts = 0
                best = obstacle = milestone = None
                last_clearance_metres = None
                last_turn_x = None
                stalls = detours = stable_badge = 0
                progress.clear()
            if distance is not None:
                if bypass_range is not None and distance <= bypass_range - 6:
                    bypass_range = None
                    bypass_attempts = 0
                confirmed_distance = distance
                near_frames = 3 if distance <= 6 else 0
                if distance > 8 and near_interaction.best is not None:
                    near_interaction = NearInteraction()
                if milestone is None or distance <= milestone - 20:
                    milestone, last_progress = distance, step
            else:
                near_frames = max(0, near_frames - 1)
            at_prompt = bool(
                near_frames
                and current
                and current.metres is not None
                and current.metres <= 6
            )
            if pick and at_prompt and self.prompt(frame, item, near=True):
                if ground and flight and self.flying(frame):
                    self.land()
                    flight = False
                    continue
                return {
                    "prompt": True,
                    "metres": confirmed_distance if near_frames else distance,
                    "named": self.prompt(frame, item),
                    "candidate": self.candidate_pick(frame, item, True),
                    "candidate_marker": current,
                }
            if pick and near_frames and self.select_prompt(frame, item, near=True):
                waiting += 1
                if waiting > 12:
                    raise NavigationStall(f"多次切换后交互列表仍未选中 {item}")
                continue
            candidate = self.candidate_pick(frame, item, at_prompt) if pick else None
            if candidate:
                if flight and self.flying(frame):
                    self.land()
                    flight = False
                    continue
                reached = {
                    "prompt": True,
                    "metres": confirmed_distance,
                    "named": False,
                    "candidate": candidate,
                    "candidate_marker": current,
                }
                return reached
            if self.node_progress is not None:
                self.node_progress.observe(distance, forward_seconds, rebased=ranges.rebased)
            if pick and current and current.y >= 720 and distance in (0, 1):
                foot_marker = current
            elif (
                foot_marker
                and current
                and (
                    (distance is not None and distance > 6)
                    or math.hypot(current.x - foot_marker.x, current.y - foot_marker.y)
                    > 60
                )
            ):
                foot_marker = None
                foot_reads = 0
            # At a cluster the tracked plant may be at our feet while another
            # row is selected. Let the bounded near adjustment expose it.
            other_foot_row = (
                foot_marker and not ground and at_prompt
                and self.selected_prompt_key(frame) and not self.flying(frame)
            )
            if foot_marker and not other_foot_row:
                # A badge at the player's feet need not be centred. Turning
                # towards it moves the F row in and out of view.
                if not landed_for_pick and self.flying(frame):
                    self.land()
                    landed_for_pick = True
                    flight = False
                if foot_reads == 0:
                    self.log(f"{item} 标记已在脚下，原地复读 F 选项。", flush=True)
                foot_reads += 1
                if foot_reads >= 6:
                    if not foot_adjusted and self.adjust_missing_foot_prompt(
                        frame, current
                    ):
                        foot_adjusted = True
                        foot_reads = 0
                        travel += 0.18
                        self.log(
                            f"{item} 脚下没有资源选项，已短移一次，复核同一标记。",
                            flush=True,
                        )
                    else:
                        base = getattr(self.db, "base", None)
                        if isinstance(base, Path) and isinstance(frame, Image.Image):
                            try:
                                frame.save(base / "last_field_foot.jpg", quality=84)
                            except OSError as error:
                                self.log(f"无法保存脚下交互画面：{error}", flush=True)
                        raise FootPromptMissing(f"{item} 脚下标记的 F 选项仍未核实")
                marker = current or marker
                self.g.sleep(0.18)
                continue
            has_key = pick and self.selected_prompt_key(frame)
            near_label = None
            if (
                pick
                and ground
                and near_frames
                and (not has_key or near_interaction.best is None)
            ):
                near_label = self.near_interaction_label(frame)
                has_key = has_key or near_label is not None
            interrupt = self.new_prompt if pick and not has_key else self.combat.poll
            sighting = None
            rim_range = distance if distance is not None else confirmed_distance
            prior_pin = previous_stride[1] if previous_stride else None
            stalled_cliff = (
                current and prior_pin and current.metres is not None and prior_pin.metres is not None
                and distance is not None and distance >= prior_pin.metres
                and math.hypot(current.x - prior_pin.x, current.y - prior_pin.y) <= 65
            )
            if (
                before_forward is not None and not has_key and current and rim_range is not None
                and (2 <= rim_range <= 20 or stalled_cliff) and abs(current.x - 1280) <= 180
                and abs(current.y - 720) <= 320 and self.flying(frame)
                and (distance is not None or (
                    marker and math.hypot(current.x - marker.x, current.y - marker.y) <= 65
                ))
            ):
                # Inspect the actual straight-stride pair before a camera turn,
                # descent or distance-only detour can discard it. Intermittent
                # digits do not erase a co-located badge or the visible rock.
                sighting = obstacle_ahead(
                    before_forward, frame, target=(current.x, current.y), flight=True,
                )
                if (stalled_cliff and sighting.blocked and sighting.side is None
                        and sighting.reason == "藤蔓遮挡的连续岩面"
                        and (pick or not self.selected_prompt_key(frame))):
                    if self.new_prompt() is True:
                        continue
                    if last_cliff_range is not None and distance > last_cliff_range - 6:
                        raise NavigationStall(f"{item} 越过后再次被同一岩面阻挡")
                    last_cliff_range = distance
                    task_events.step("识别前方障碍", f"{item} {distance} 米，藤蔓遮挡的连续岩面，沿原标分段爬升")
                    side = "D" if current.x >= 1280 else "A"
                    crossed = self.clear_flight_origin(
                        item, sprite, frame, current, side, self.new_prompt, vine_cliff=True,
                    )
                    if not crossed and self.new_prompt() is not True:
                        raise NavigationStall(f"{item} 分段爬升后仍未核实越过藤蔓岩面")
                    if crossed and self.node_progress:
                        self.node_progress.since = time.monotonic()
                        self.node_progress.forward_at = forward_seconds
                    marker = crossed or current
                    previous_stride = last_pitch = last_turn_x = None
                    flight = True
                    moved = False
                    continue
                if sighting.blocked and sighting.reason == "前方低矮岩壁" and rim_range <= 20:
                    if interrupt() is True:
                        continue
                    if rim_attempts >= 2:
                        raise NavigationStall(f"{item} 升高短飞后，原标前仍有连续的低矮岩壁")
                    retreat_first = last_rim_range is not None and rim_range > last_rim_range - 4
                    rim_attempts += 1
                    last_rim_range = rim_range
                    side = "D" if current.x > 1280 else "A"
                    task_events.step(
                        "识别前方障碍",
                        f"{item} 约 {rim_range} 米，前方低矮岩壁，升高后水平越过原标前的岩沿",
                    )
                    crossed = self.clear_flight_origin(
                        item, sprite, frame, current, side, interrupt,
                        low_rim=True, retreat_first=retreat_first,
                    )
                    if not crossed:
                        self.log(f"{item} 岩沿尚未核实通过，重新观察同一标记与交互。", flush=True)
                    flight = True
                    moved = False
                    previous_stride = last_pitch = last_turn_x = None
                    marker = crossed or current
                    if crossed and self.node_progress:
                        self.node_progress.since = time.monotonic()
                        self.node_progress.forward_at = forward_seconds
                    continue
            if near_probe is not None:
                original, retries = near_probe
                near_probe = None
                if (
                    not has_key and retries and current and current.metres is None
                    and math.hypot(current.x - original.x, current.y - original.y) <= 45
                ):
                    near_probe = (original, retries - 1)
                    self.g.sleep(0.15)
                    continue
                if not has_key and same_close_marker(original, current):
                    # A nearby automatic handoff can leave the mount hovering
                    # above the plant while this leg is in walking mode.
                    if self.flying(frame):
                        self.land()
                        landed_for_pick = True
                        self.log(f"{item} 近标前进无进展，已确认骑乘并落地复核原点。", flush=True)
                    else:
                        side = "D" if current.x > 1280 else "A"
                        self.log(f"{item} 近标停步后仍无 F，单独侧移 {side} 后复核原点。", flush=True)
                        started = time.monotonic()
                        interrupted = self.g.hold(side, 0.65, interrupt) is True
                        travel += min(0.65, time.monotonic() - started) if interrupted else 0.65
                        clearance_attempts += 1
                        self.g.sleep(0.20)
                    flight = moved = False
                    previous_stride = last_pitch = last_turn_x = None
                    continue
            ledge_range = distance
            if ledge_range is None and ledge_reads:
                ledge_range = near_range_bound(marker, current)
            if (
                allow_ledge_flight
                and current is not None
                and ledge_range is not None
                and ledge_range <= 8
                and current.y <= 505
                and abs(current.x - 1280) <= 450
            ):
                if ledge_distance is None or ledge_range < ledge_distance:
                    ledge_reads = 0
                    ledge_distance = ledge_range
                ledge_reads += 1
                if not ground and self.flying(frame):
                    # Looking down puts a pickup ahead of the mount near the
                    # top of the screen, even when it is on the ground.
                    # Let the normal stride observer check motion and range.
                    offset = current.x - 1280
                    if ledge_reads < 3 and abs(offset) > 135:
                        self.g.turn(
                            horizontal_turn(offset, None, ledge_range, False), 0
                        )
                    elif ledge_reads >= 3:
                        allow_ledge_flight = False
                        flight = True
                        if abs(offset) <= 160:
                            self.log(
                                f"{item} 高标在 {ledge_range} 米处，先沿原标短距前飞并复核距离。",
                                flush=True,
                            )
                            started = time.monotonic()
                            interrupted = self.g.hold("W", 0.25, interrupt) is True
                            held = (
                                min(0.25, time.monotonic() - started)
                                if interrupted
                                else 0.25
                            )
                            forward_seconds += held
                            travel += held
                            previous_stride = (frame, current, held)
                            last_clearance_metres = ledge_range
                            moved = not interrupted
                elif ledge_reads >= 3:
                    if crossed_ledge:
                        raise NavigationStall(
                            f"{item} 越过边缘落地后仍在高标下方，改查其他点"
                        )
                    self.cross_near_ledge(item, sprite, frame, current, interrupt)
                    crossed_ledge = True
                    flight = moved = False
                    previous_stride = last_pitch = last_turn_x = None
                    ledge_reads = 0
                    ledge_distance = None
                elif not self.flying(frame) and abs(current.x - 1280) <= 135:
                    started = time.monotonic()
                    interrupted = self.g.hold("W", 0.16, interrupt) is True
                    held = (
                        min(0.16, time.monotonic() - started) if interrupted else 0.16
                    )
                    forward_seconds += held
                    travel += held
                self.g.sleep(0.18)
                marker = current
                continue
            if distance is not None:
                ledge_reads = 0
                ledge_distance = None
            # A nearby shrub can own F while the tracked flower is still a
            # few metres ahead. Use the same bounded ground approach as for
            # a tree, while keeping airborne pickups on their own flight path.
            approach_past_row = pick and has_key and near_frames and (
                ground or (current is not None and not self.flying(frame))
            )
            if approach_past_row:
                # The short grounded adjustments below already measure progress.
                previous_stride = None
                still_strides = 0
                still_seconds = 0.0
            range_progress = distance is not None and (
                last_clearance_metres is None or distance < last_clearance_metres
            )
            if range_progress:
                last_clearance_metres = distance
                clearance_attempts = still_strides = 0
                still_seconds = 0.0
            if previous_stride is not None:
                previous_frame, previous_marker, held = previous_stride
                previous_stride = None
                fixed = (
                    current
                    and math.hypot(
                        current.x - previous_marker.x, current.y - previous_marker.y
                    )
                    <= 5
                )
                if (
                    not range_progress
                    and fixed
                    and world_motion(previous_frame, frame).state == "still"
                ):
                    still_strides += 1
                    still_seconds += held
                else:
                    still_strides = 0
                    still_seconds = 0
                if (
                    self.node_progress is not None
                    and flight
                    and not has_key
                    and confirmed_distance is not None
                    and confirmed_distance > 6
                    and still_strides >= 2
                    and still_seconds >= 1.1
                    and (
                        flight_recovery_metres is None
                        or confirmed_distance <= flight_recovery_metres - 6
                    )
                    and self.flying(frame)
                ):
                    flight_recovery_metres = confirmed_distance
                    side = "D" if current.x >= 1280 else "A"
                    moved_free = self.clear_flight_origin(
                        item, sprite, frame, current, side, interrupt
                    )
                    if moved_free:
                        # Allow one observed change of position to be tested by
                        # ordinary forward flight, without extending the batch deadline.
                        self.node_progress.since = time.monotonic()
                        self.node_progress.forward_at = forward_seconds
                    moved = False
                    still_strides = stalls = stable_badge = 0
                    still_seconds = 0
                    progress_at = forward_seconds
                    last_pitch = last_turn_x = None
                    continue
                if still_strides >= 3 and still_seconds >= 1.15:
                    if clearance_attempts >= 2:
                        raise NavigationStall(
                            "两次尝试改变高度或侧移后，地形和采集标记仍原地不动"
                        )
                    clearance_attempts += 1
                    side = "D" if current.x >= 1280 else "A"
                    if flight and self.flying(frame):
                        # Moving straight into a ledge can also block diagonal
                        # forward flight. Gain clearance before advancing again.
                        keys = (
                            ("SPACE",) if clearance_attempts == 1 else (side, "SPACE")
                        )
                    else:
                        keys = (side,) if clearance_attempts == 1 else ("SPACE", side)
                    self.log(
                        f"{item} 前进后地形与点位连续静止，尝试 {'+'.join(keys)} 越过障碍。",
                        flush=True,
                    )
                    self.g.hold(keys, 0.65, interrupt)
                    self.g.sleep(0.18)
                    moved = False
                    still_strides = 0
                    still_seconds = 0
                    last_pitch = last_turn_x = None
                    continue
            if current is None:
                last_turn_x = None
                stable_badge = 0
                missing += 1
                if missing == 1:
                    first_missing_frame = frame
                if missing > 9:
                    base = getattr(self.db, "base", None)
                    if (
                        isinstance(base, Path)
                        and isinstance(last_visible_frame, Image.Image)
                        and isinstance(first_missing_frame, Image.Image)
                    ):
                        try:
                            last_visible_frame.convert("RGB").save(
                                base / "last_field_visible.jpg", quality=85
                            )
                            first_missing_frame.convert("RGB").save(
                                base / "last_field_missing.jpg", quality=85
                            )
                        except OSError as err:
                            self.log(f"无法保存丢标前后的画面：{err}", flush=True)
                    if (
                        pick
                        and confirmed_distance is not None
                        and confirmed_distance <= 6
                    ):
                        raise PickupPromptChanged(f"{item} 的近处标记和拾取提示已消失")
                    raise WorldMarkerLost(f"未能重新找到 {item} 的大世界标记")
                if missing in {3, 5, 7} and not (
                    confirmed_distance is not None and confirmed_distance <= 6
                ):
                    # Sweep around the last sighting and return to that heading.
                    # Turning repeatedly in one direction loses centred nodes.
                    self.g.turn(last_dir * {3: 55, 5: -110, 7: 55}[missing])
                self.g.sleep(0.25)
                continue
            edge_bearing = not missing and moves_along_hud_edge(marker, current)
            offset_x, offset_y = current.x - 1280, current.y - 720
            edge_radius = (offset_x / 832) ** 2 + (offset_y / 466) ** 2
            if lower_probe_range is not None:
                if edge_radius < 0.85 or (
                    distance is not None and distance <= lower_probe_range - 4
                ):
                    lower_probe_range = None
                    lower_turns = lower_descents = 0
                elif offset_y > 0 and abs(offset_x) > 100 and 0.96 <= edge_radius <= 1.06:
                    # The probe moved the portrait along the HUD ellipse: it
                    # gives a bearing, not a height. Keep turning horizontally.
                    edge_bearing = True
            if (
                flight and not missing and marker is not None and not has_key
                and distance is not None and distance >= 15 and marker.metres is not None
                and abs(marker.metres - distance) <= 2 and abs(offset_x) <= 100
                and abs(marker.x - 1280) <= 125 and offset_y >= 445 and marker.y >= 1165
                and 0.96 <= edge_radius <= 1.06 and self.flying(frame)
            ):
                if lower_probe_range is None:
                    lower_probe_range = distance
                if lower_turns < 2:
                    if lower_turns == 0:
                        self.log(f"{item} 方位连续停在屏幕下沿，先水平转向复核。", flush=True)
                        last_dir = 1 if offset_x >= 0 else -1
                    self.g.turn(last_dir * 180, 0)
                    lower_turns += 1
                elif lower_descents < 2:
                    started = time.monotonic()
                    interrupted = self.g.hold("CTRL", 0.65, interrupt) is True
                    travel += min(0.65, time.monotonic() - started) if interrupted else 0.65
                    lower_descents += 1
                else:
                    raise NavigationStall(f"{item} 下沿方位转向、降低高度后仍未接近（{distance} 米）")
                self.g.sleep(0.22)
                marker = current
                last_pitch = last_turn_x = None
                continue
            missing = 0
            if (
                moved
                and marker
                and math.hypot(current.x - marker.x, current.y - marker.y) <= 4
            ):
                stable_badge += 1
            else:
                stable_badge = 0
            marker = current
            # A nearby handoff disables long-range flight, but the avatar can
            # still be mounted above the next plant. A low badge with no F
            # needs an actual dismount before a horizontal stride can help.
            below_mount = (
                pick and not landed_for_pick and not has_key
                and distance is not None and distance <= 6 and current.y >= 1000
                and self.flying(frame)
            )
            if below_mount or (
                pick and flight and distance is not None and (
                    (ground and distance <= 8)
                    or (item in {"红果", "清月果", "苦阳果", "桃荔子"} and distance <= 4)
                )
            ):
                self.land()
                landed_for_pick = True
                flight = False
                moved = False
                self.log(f"已落地，寻找 {item} 的 F 交互提示", flush=True)
                continue
            if pick and distance is not None and distance <= 6 and distance < nearest:
                nearest = distance
                frame.save(ROOT / "data" / "last_field_near.png")
            if approach_past_row:
                if near_interaction.best is None and distance is not None:
                    if near_label is None and not ground:
                        near_label = self.near_interaction_label(frame)
                    self.log(
                        f"{item} 标记已到 {distance} 米，当前 F 选项「{near_label or '未核实'}」，"
                        "沿同一标记短距接近后复核。",
                        flush=True,
                    )
                action = near_interaction.observe(distance, forward_seconds)
                if action == "blocked":
                    raise NavigationStall(
                        f"{item} 最近 {near_interaction.best} 米，短距调整后仍无对应作业选项"
                    )
                if action == "sidestep":
                    side = "D" if current.x >= 1280 else "A"
                    self.g.hold(side, 0.30, self.combat.poll)
                    self.g.sleep(0.16)
                    moved = False
                    last_turn_x = None
                    continue
                if action == "wait":
                    offset = current.x - 1280
                    if distance is not None and abs(offset) > 45:
                        turn = horizontal_turn(offset, last_turn_x, distance, has_key)
                        self.g.turn(turn, 0)
                        last_turn_x = offset
                        self.g.sleep(0.34)
                    else:
                        self.g.sleep(0.16)
                    continue
            elif pick and has_key and near_frames:
                waiting += 1
                if waiting > 7:
                    raise PickupPromptChanged(
                        f"已到 {item} 附近，交互提示与目标不符，已保持原位"
                    )
                self.g.sleep(0.18)
                continue
            waiting = 0
            x = marker.x - 1280
            y = marker.y - 720 if flight and not edge_bearing else 0
            self.log(
                f"{item} {distance if distance is not None else '?'} 米，水平 {x:+d}，垂直 {marker.y - 720:+d}",
                flush=True,
            )
            if not pick and distance is not None and distance <= stop_at:
                return {"prompt": False, "metres": distance}
            if moved and distance is not None:
                moved = False
                progress.append(distance)
                trend = sorted(progress)[len(progress) // 2]
                if best is None or trend <= best - 2:
                    best = trend
                    stalls = 0
                    progress_at = forward_seconds
                else:
                    stalls += 1
                if obstacle is not None and trend < obstacle - 5:
                    self.log(
                        f"已越过上次受阻距离 {obstacle} 米，当前 {distance} 米",
                        flush=True,
                    )
                    detours = 0
                    obstacle = None
                elapsed = forward_seconds - progress_at
                stalled = (stalls >= 3 and elapsed >= 1.0) or (
                    stalls >= 1 and elapsed >= 3 and stable_badge >= 5
                )
                if (
                    stalled
                    and distance >= best
                    and (
                        not has_key or (distance > 6 and stalls >= 4 and elapsed >= 2.5)
                    )
                    and abs(x) <= 90
                    and abs(y) <= 150
                ):
                    if (
                        pick and not has_key and not tried_near_probe and not clearance_attempts
                        and stable_badge >= 2 and 2 <= distance <= 6 and current.y >= 720
                    ):
                        # Several forward strides left the same low badge in
                        # place. Stop once so the interaction list can settle
                        # before choosing a physical adjustment on the next frame.
                        tried_near_probe = True
                        near_probe = (current, 2)
                        moved = False
                        previous_stride = None
                        self.g.sleep(0.45)
                        continue
                    if obstacle is None:
                        obstacle = best
                        first_side = "D" if x > 0 else "A"
                    detours += 1
                    if detours > 4:
                        if pick and distance <= 6:
                            if not has_key:
                                raise NavigationStall(
                                    f"已绕行至 {item} 附近，仍没有交互键"
                                )
                            raise PickupPromptChanged(
                                f"已到 {item} 附近，仍未确认拾取提示"
                            )
                        raise NavigationStall("连续换向绕行仍未接近目标")
                    started = time.monotonic()
                    self.detour(detours, flight, interrupt, first_side=first_side, y=y)
                    travel += time.monotonic() - started
                    last_turn_x = None
                    # Only the next forward leg can establish a new stall. A
                    # detour can briefly widen the range even after clearing a wall.
                    best = None
                    progress.clear()
                    stalls = stable_badge = 0
                    continue
            # The game pins off-screen badges to the side. Their X remains nearly
            # constant until the target enters the camera frustum; keep turning.
            near = distance is not None and distance < 10
            if abs(x) > (45 if near else 90) or abs(y) > (75 if near else 150):
                if (
                    flight
                    and abs(x) < 130
                    and last_pitch is not None
                    and abs(last_pitch - y) < 12
                ):
                    pitch_stalls += 1
                else:
                    pitch_stalls = 0
                if pitch_stalls >= 2:
                    vertical_seconds = 0.45 if near else 1.1
                    self.g.hold(
                        "CTRL" if y > 0 else "SPACE", vertical_seconds, interrupt
                    )
                    travel += vertical_seconds
                    self.g.sleep(0.25)
                    pitch_stalls = 0
                    last_pitch = None
                    last_turn_x = None
                    moved = False
                    continue
                last_pitch = y
                turn_range = distance
                if current.metres is None and ranges.at == travel:
                    # Only the camera moved since this range was confirmed.
                    # Side-pinned badges often hide their digits mid-turn.
                    turn_range = ranges.value
                dx = horizontal_turn(x, last_turn_x, turn_range, has_key)
                dy = round(np.clip(y * 0.30, -60, 60)) if abs(y) > 65 else 0
                if dx:
                    last_dir = 1 if dx > 0 else -1
                last_turn_x = x if dx else None
                self.g.turn(dx, dy)
                self.g.sleep(0.34)
                continue
            remounted = step % 5 == 0 and flight and not self.flying(frame)
            if remounted:
                flight = self.takeoff()
            last_pitch = None
            last_turn_x = None
            if distance is None:
                # A missing digit on a distant badge need not slow a long flight.
                # This lower bound only selects a stride, never a pickup or landing.
                seconds = 0.95 if ranges.minimum_metres(travel) > 25 else 0.22
            else:
                seconds = max(
                    0.14, min(0.95, (distance - (0 if pick else stop_at)) * 0.065)
                )
            seconds = min(seconds, 0.19) if has_key else seconds
            watch_path = (
                self.avoid_obstacles
                and not remounted
                and distance is not None
                and (distance > max(8, stop_at + 1) or (
                    pick and 6 < distance <= 8 and not has_key and self.flying(frame)
                ))
                and (bypass_attempts < 2 or (flight and bypass_attempts == 2))
                and isinstance(frame, Image.Image)
            )
            if watch_path:
                # A short ground stride bounds the distance travelled before
                # checking the newly exposed path, even while range improves.
                if not flight:
                    seconds = min(seconds, 0.48)
                if before_forward is not None:
                    sighting = sighting or obstacle_ahead(
                        before_forward, frame,
                        target=(marker.x, marker.y), flight=bool(flight),
                    )
                    blocked_after_climb = (
                        bypass_attempts == 1 and sighting.side is None
                        and bypass_range is not None and distance >= bypass_range - 1
                    )
                    if (flight and sighting.reason != "藤蔓遮挡的连续岩面"
                            and (bypass_attempts == 2 or blocked_after_climb)
                            and sighting.blocked and not has_key and self.flying(frame)):
                        side = {"left": "A", "right": "D"}.get(sighting.side, first_side)
                        if interrupt() is True:
                            continue
                        bypass_attempts = 3  # only one escape until the range improves
                        if not self.clear_flight_origin(item, sprite, frame, current, side, interrupt):
                            raise NavigationStall(f"{item} 连续绕行后岩壁仍遮住航向，改查其他点")
                        self.log(f"{item} 已脱离岩壁，重新接近同一追踪标记。", flush=True)
                        previous_stride = last_pitch = last_turn_x = None
                        continue
                    key = {"left": "A", "right": "D"}.get(sighting.side)
                    if (
                        sighting.blocked and key is None and flight
                        and bypass_attempts == 0 and self.flying(frame)
                        and sighting.reason != "藤蔓遮挡的连续岩面"
                        and (sighting.reason != "翼侧岩壁遮挡航路"
                             or (previous_range is not None and distance >= previous_range))
                    ):
                        # A wall can close both sides of a low flight. Try the
                        # existing vertical escape once before the stall loop.
                        key = "SPACE"
                    if (
                        sighting.blocked
                        and key
                        and bypass_attempts < 2
                        and not (has_key and self.prompt(frame, item))
                    ):
                        if interrupt() is True:
                            continue
                        action = {"A": "向左侧移", "D": "向右侧移", "SPACE": "短暂升高"}[key]
                        task_events.step(
                            "识别前方障碍",
                            f"{item} 距离 {distance} 米，{sighting.reason}，{action}后复核原标记",
                        )
                        if bypass_range is None:
                            bypass_range = distance
                        bypass_attempts += 1
                        started = time.monotonic()
                        interrupted = self.g.hold(key, 0.50, interrupt) is True
                        travel += (
                            min(0.50, time.monotonic() - started) if interrupted else 0.50
                        )
                        moved = False
                        stable_badge = 0
                        last_turn_x = last_pitch = None
                        self.g.sleep(0.16)
                        continue
            started = time.monotonic()
            interrupted = self.g.hold("W", seconds, interrupt) is True
            held = min(seconds, time.monotonic() - started) if interrupted else seconds
            travel += held
            if isinstance(frame, Image.Image) and held > 0:
                previous_stride = (frame, marker, held)
            if watch_path and not interrupted:
                forward_view = frame
            moved = not interrupted
            forward_seconds += held
            self.g.sleep(0.22)
        if pick and confirmed_distance is not None and confirmed_distance <= 6:
            raise PickupPromptChanged(f"已到 {item} 附近，仍未确认拾取提示")
        raise NavigationStall("步数用尽，未到达目标")

    def gather_points(self, item, points, stop_at=3, flight=True):
        if not 1 <= points <= 100:
            raise ValueError("采集点数应为 1 到 100")
        first = None
        confirmed = collected = inconclusive = 0
        while confirmed < points:
            result = self.run(
                item,
                True,
                stop_at,
                flight,
                points=points - confirmed,
                verify_points=True,
            )
            first = result["before"] if first is None else first
            gained = result["points"]
            if not 0 <= gained <= points - confirmed or result["collected"] <= 0:
                raise Stopped(f"{item} 本批的采集回执不完整")
            confirmed += gained
            collected += result["collected"]
            if confirmed == points:
                self.gathering_routes.pop(item, None)
                return dict(
                    item=item,
                    before=first,
                    after=result["after"],
                    collected=collected,
                    points=confirmed,
                )
            if gained:
                inconclusive = 0
            if not gained or result.get("unconfirmed_last_pick"):
                route = self.gathering_routes.get(item)
                if route and route.sibling:
                    self.log(
                        f"{item} 已核实 {confirmed}/{points} 点，原位复核另一条同名选项。",
                        flush=True,
                    )
                    continue
                inconclusive += 1
                if inconclusive >= 4:
                    raise FieldTargetUnavailable(
                        f"{item} 连续四次作业未核实换标，已取得 {collected}，"
                        f"库存 {first} → {result['after']}，已确认 {confirmed}/{points} 点"
                    )
                if route and (route.blocked or route.origin_blocked):
                    self.log(
                        f"{item} 已结算到库存 {result['after']}，按已记录的受阻原因恢复路线。",
                        flush=True,
                    )
                    continue
                if result.get("world_target_visible"):
                    self.log(
                        f"{item} 已核实 {confirmed}/{points} 点，继续跟随世界标记。",
                        flush=True,
                    )
                    continue
                if route is None:
                    route = GatheringRoute(self.db.day, None)
                    self.gathering_routes[item] = route
                route.failed("采后未确认换点")
                route.leaving_interaction = route.retried_prompt = True
                self.log(
                    f"{item} 已核实 {confirmed}/{points} 点，库存 {first} → {result['after']}，"
                    f"已取得 {collected}。本次未确认自动换点，改查同材料的其他点。",
                    flush=True,
                )

    def run(
        self,
        item,
        pick=False,
        stop_at=3,
        flight=True,
        *,
        points=1,
        checkpoint_at=None,
        before_pick=None,
        target_stock=None,
        units_per_point=1,
        verify_points=False,
    ):
        self.sync_rejected_pick_day()
        if not 1 <= points <= 100 or (not pick and points != 1):
            raise ValueError("采集点数应为 1 到 100")
        stock_plan = {}
        if target_stock is not None:
            if (
                not pick
                or type(target_stock) is not int
                or target_stock < 1
                or units_per_point <= 0
            ):
                raise ValueError("按库存采集需要正整数目标和正的单点产量")
            stock_plan = dict(
                target_stock=target_stock, units_per_point=units_per_point
            )
        previous = self.nav.frame_observer
        self.nav.frame_observer = self.combat.frame
        encounters = 0
        interruptions_without_progress = 0
        relocate = False
        pending = None
        first_stock = None
        completed = 0
        collected = 0
        rejected = 0
        batch_day = self.db.day if before_pick else None
        try:
            while True:
                try:
                    if pending is not None:
                        receipt, before, confirmed = pending
                        self.check_batch_expiry(batch_day, before_pick)
                        result = self.interrupted_pick(
                            item,
                            receipt,
                            before,
                            day=batch_day,
                            before_pick=before_pick,
                            confirmed_points=confirmed,
                        )
                        pending = None
                        if result:
                            interruptions_without_progress = 0
                            first_stock = before if first_stock is None else first_stock
                            collected += result["collected"]
                            completed += confirmed
                            if (
                                points == 1
                                or completed >= points
                                or (
                                    target_stock is not None
                                    and result["after"] >= target_stock
                                )
                                or (
                                    checkpoint_at is not None
                                    and time.monotonic() >= checkpoint_at
                                )
                            ):
                                if (
                                    target_stock is not None
                                    and result["after"] >= target_stock
                                ):
                                    self.gathering_routes.pop(item, None)
                                return dict(
                                    result,
                                    before=first_stock,
                                    collected=collected,
                                    points=completed,
                                )
                    if interruptions_without_progress >= 12:
                        raise RouteSearchExhausted(
                            f"同一路线连续十二次遇敌且无采集进展，暂缓采集 {item}"
                        )
                    if encounters >= 3:
                        raise RouteSearchExhausted(
                            f"同一路线三次遇敌，已脱战并暂缓采集 {item}"
                        )
                    after_waypoint = relocate
                    if relocate:
                        self.log("原采集路线再次遇敌，脱战后更换星脉点。", flush=True)
                        route = self.gathering_routes.get(item)
                        excluded = route.waypoints.copy() if route else set()
                        escape = MapEscape(self.nav, self.log)
                        name = (
                            escape.relocate(excluded=excluded)
                            if excluded
                            else escape.relocate()
                        )
                        if not name or name in excluded:
                            raise Stopped("脱战后未能确认星脉传送地点")
                        self.clear_rejected_picks(item)
                        if route:
                            route.relocated(name)
                        relocate = False
                        self.check_batch_expiry(batch_day, before_pick)
                    result = self.collect(
                        item,
                        pick,
                        stop_at,
                        flight,
                        points=points - completed,
                        checkpoint_at=checkpoint_at,
                        before_pick=before_pick,
                        after_waypoint=after_waypoint,
                        **(
                            {"avoid_hotspot": True} if item in self.unsafe_items else {}
                        ),
                        **stock_plan,
                        **({"verify_points": True} if verify_points else {}),
                    )
                    if first_stock is not None:
                        result.update(
                            before=first_stock,
                            collected=collected + result["collected"],
                            points=completed + result["points"],
                        )
                    return result
                except SiblingChanged:
                    route = self.gathering_routes[item]
                    route.failed("同名选项未能复核")
                    route.leaving_interaction = route.retried_prompt = True
                    self.log(
                        f"{item} 同名选项再次改变，未发送拾取，改查其他点。", flush=True
                    )
                    continue
                except WrongPickup:
                    rejected += 1
                    if rejected % 3 == 0:
                        route = self.gathering_routes.get(item)
                        if route:
                            route.failed()
                        if rejected >= 9:
                            error = FieldTargetUnavailable(
                                f"{item} 更换采集点后仍无目标产出，暂缓此路线"
                            )
                            if route:
                                route.retry_at = time.monotonic() + route.retry_seconds
                                error.retry_at = route.retry_at
                            raise error
                        self.log(
                            f"{item} 本处已尝试三个交互，改查同材料的其他点。",
                            flush=True,
                        )
                        continue
                    self.log(
                        f"{item} 原标仍在，排除刚尝试的选项，继续核对当前目标。",
                        flush=True,
                    )
                    continue
                except (
                    NoAlternativeWaypoint,
                    UnverifiedWaypoint,
                    RouteSearchExhausted,
                ) as error:
                    route = self.gathering_routes.get(item)
                    unavailable = (
                        error
                        if isinstance(error, RouteSearchExhausted)
                        else FieldTargetUnavailable(
                            f"{item} 的采集路线暂不可用。{error}"
                        )
                    )
                    if route:
                        route.retry_at = time.monotonic() + route.retry_seconds
                        unavailable.retry_at = route.retry_at
                        self.log(
                            f"{item} 的本轮地图搜索结束，{route.retry_seconds} 秒后可重新定位。"
                            f"本轮已传送 {route.transfers} 次，最近地点「{route.last_waypoint or '未记录'}」。",
                            flush=True,
                        )
                    if unavailable is error:
                        raise
                    raise unavailable from error
                except CombatEncounter as encounter:
                    if encounter.receipt is not None:
                        pending = encounter.receipt, encounter.before, encounter.points
                    outcome = self.combat.resolve(encounter)
                    interruptions_without_progress += 1
                    if outcome == "boundary" or (
                        outcome == "warning" and encounter.avoid_target
                    ):
                        self.unsafe_items.add(item)
                        route = self.gathering_routes.get(item)
                        if route:
                            if route.blocked:
                                route.pins.mark_hazard()
                            else:
                                route.failed("遇敌")
                    if outcome in ("boundary", "warning"):
                        encounters += 1
                        relocate = encounters == 2
                    self.log(
                        f"已脱战，准备改采别处的 {item}。"
                        if item in self.unsafe_items
                        else f"已脱战，重新核对原采集目标 {item}。",
                        flush=True,
                    )
        finally:
            self.nav.frame_observer = previous

    def check_batch_expiry(self, day, before_pick):
        if before_pick and self.db.day != day:
            before_pick()

    def approach_node(self, item, sprite, stop_at, flight, pick, checkpoint=None):
        if not pick:
            return self.approach(item, sprite, stop_at, flight, pick)
        previous = self.node_progress
        self.node_progress = NodeProgress(checkpoint)
        try:
            return self.approach(item, sprite, stop_at, flight, pick)
        finally:
            self.node_progress = previous

    def interrupted_pick(
        self, item, receipt, before, *, day=None, before_pick=None, confirmed_points=0
    ):
        # F may already have granted one or more items. Re-read the same
        # catalogue entry before retrying, including partially harvested nodes.
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.7)
            _, state = self.select(item)
            self.check_batch_expiry(day, before_pick)
            if not state["owned"].isdigit() or int(state["owned"]) < before:
                raise Stopped(f"脱战后无法核对 {item} 的库存，流水 {receipt}")
            after = int(state["owned"])
            if after - before >= max(1, confirmed_points):
                self.db.finish(
                    receipt, "verified", f"战斗中断后库存 {before} → {after}"
                )
                return {
                    "item": item,
                    "before": before,
                    "after": after,
                    "collected": after - before,
                }
        if confirmed_points:
            raise Stopped(
                f"脱战后 {item} 的库存增量尚不足以核实已采的 {confirmed_points} 点，保留流水 {receipt}"
            )
        self.db.finish(receipt, "cancelled", f"脱战后三次核对 {item} 库存仍为 {before}")
        return None

    def collect(
        self,
        item,
        pick,
        stop_at,
        flight,
        *,
        points=1,
        checkpoint_at=None,
        before_pick=None,
        target_stock=None,
        units_per_point=1,
        after_waypoint=False,
        avoid_hotspot=False,
        verify_points=False,
    ):
        avoid_hotspot = avoid_hotspot or item in self.unsafe_items
        batch_day = self.db.day if before_pick else None
        route = None
        if pick:
            route = self.gathering_routes.get(item)
            if route is None or (route.day, route.target) != (
                self.db.day,
                target_stock,
            ):
                route = GatheringRoute(self.db.day, target_stock)
                self.gathering_routes[item] = route
            route.resume(item, self.log, avoid_hotspot=avoid_hotspot)
        used_names = route.waypoints if route else set()
        reload_tracking = True
        first_pick = None
        while True:
            if reload_tracking and target_stock is None:
                sprite, before = self.tracking(item)
            elif reload_tracking:
                sprite, before = self.tracking(item, target_stock=target_stock)
                if before >= target_stock:
                    if before_pick:
                        before_pick()
                    self.gathering_routes.pop(item, None)
                    return dict(
                        item=item, before=before, after=before, points=0, collected=0
                    )
            reload_tracking = False
            if route and route.sibling and not (route.blocked or avoid_hotspot):
                sibling = route.sibling
                route.sibling = None
                restored = sibling.restore(self, sprite)
                if restored:
                    reached, first_pick = self.sibling_pick(restored)
                    break
                route.failed("同名选项未能复核")
                route.leaving_interaction = route.retried_prompt = True
            if (
                route
                and (route.blocked or route.origin_blocked)
                and not avoid_hotspot
                and not route.retried_prompt
                and not route.leaving_interaction
            ):
                frame, _ = self.nav.wait({"world"})
                if self.prompt(frame, item) is True:
                    route.blocked = False
                    route.origin_blocked = False
                    route.retried_prompt = True
            if avoid_hotspot or (route and (route.blocked or route.origin_blocked)):
                from .map_target import choose_alternative

                self.check_batch_expiry(batch_day, before_pick)
                leaving = bool(route and route.leaving_interaction)
                reason = (
                    "遇敌"
                    if avoid_hotspot
                    else "采后未确认换点"
                    if leaving
                    else "地形受阻"
                )
                options = {"leaving_interaction": True} if leaving else {}
                if reason == "地形受阻" and flight and getattr(self.g, "uses_aligned_pointer", False) is True:
                    options["check_mounted_heading"] = True
                if (
                    route and (route.origin_blocked or route.failures >= 3)
                ) or not choose_alternative(
                    self,
                    item,
                    sprite,
                    history=route.pins if route else None,
                    reason=reason,
                    **options,
                ):
                    if avoid_hotspot and after_waypoint:
                        raise RouteSearchExhausted(
                            f"传送后仍未核实有别于遇敌点的 {item}，已暂缓此路线"
                        )
                    if (route.transfers if route else len(used_names)) >= 2:
                        raise RouteSearchExhausted(
                            f"{item} 已查过附近其他点和两个不同的星脉，暂缓该路线"
                        )
                    name = MapEscape(self.nav, self.log).relocate(
                        sprite=sprite, excluded=used_names.copy()
                    )
                    if not name or name in used_names:
                        raise Stopped(f"{reason}换点时未能核实新的星脉传送地点")
                    self.clear_rejected_picks(item)
                    if route:
                        route.relocated(name)
                    else:
                        used_names.add(name)
                    self.check_batch_expiry(batch_day, before_pick)
                    reload_tracking = after_waypoint = True
                    continue
                self.unsafe_items.discard(item)
                if route:
                    route.blocked = False
                    route.retried_prompt = False
                    route.leaving_interaction = False
                self.clear_rejected_picks(item)
                avoid_hotspot = after_waypoint = False
            elif after_waypoint:
                self.check_batch_expiry(batch_day, before_pick)
                self.check_waypoint_target(item, sprite)
                after_waypoint = False
            try:
                for attempt in range(2):
                    try:
                        reached = self.approach_node(
                            item, sprite, stop_at, flight, pick
                        )
                        if target_stock is not None or verify_points:
                            first_pick = self.pick_prompt(item, reached, sprite)
                        break
                    except FootPromptMissing:
                        raise
                    except PickupPromptChanged:
                        if (target_stock is None and not verify_points) or attempt:
                            raise
                        # No F or receipt has been issued at this node. Confirm
                        # the same marker and re-approach it once in the world.
                        self.check_batch_expiry(batch_day, before_pick)
                        self.adjust_at_node(sprite)
                        self.log(
                            f"{item} 近处提示变化，原地重新接近同一目标。", flush=True
                        )
                break
            except (NavigationStall, PickupPromptChanged) as exc:
                if isinstance(exc, FootPromptMissing):
                    raise
                if isinstance(exc, PickupPromptChanged) and target_stock is None:
                    raise
                if route and isinstance(exc, NavigationStall):
                    if isinstance(exc, FlightOriginBlocked):
                        route.origin_blocked = True
                        self.log(
                            f"{item} 角色出发位置被困（{exc}），改查可到达的星脉出发。",
                            flush=True,
                        )
                    else:
                        route.failed()
                        self.log(
                            f"{item} 当前点已证实受阻（{exc}），优先查同材料附近的其他点。",
                            flush=True,
                        )
                    continue
                if (route.transfers if route else len(used_names)) >= 2:
                    raise RouteSearchExhausted(
                        f"{item} 已尝试两个不同的星脉传送点，仍未到达"
                    ) from exc
                self.log(
                    f"{item} 路线受阻（{exc}），正在寻找其他星脉传送点", flush=True
                )
                name = MapEscape(self.nav, self.log).relocate(
                    sprite=sprite, excluded=used_names.copy()
                )
                if not name or name in used_names:
                    raise Stopped("无法确认已传送至新的星脉地点")
                self.clear_rejected_picks(item)
                if route:
                    route.relocated(name)
                else:
                    used_names.add(name)
                self.check_batch_expiry(batch_day, before_pick)
                reload_tracking = after_waypoint = True
        if not pick:
            return {"item": item, "before": before, **reached}
        if target_stock is not None:
            points = min(points, math.ceil((target_stock - before) / units_per_point))
            self.log(
                f"{item} 图鉴库存 {before}，目标 {target_stock}，本批最多采 {points} 点。",
                flush=True,
            )
        receipt = None
        completed = 0
        unconfirmed = 0
        drops = DropObserver(item, self.r.ocr)
        visible_units = 0
        world_target_visible = False
        trial_row = None
        used_visual_rows = set()
        guard_retried = False
        reapproached = False
        evidence = ""
        sibling = None
        examined_siblings = False
        try:
            while completed < points:
                try:
                    if first_pick is not None:
                        frame, work = first_pick
                        first_pick = None
                    else:
                        frame, work = self.pick_prompt(item, reached, sprite)
                except PickupPromptChanged:
                    if receipt is not None:
                        self.log(
                            f"{item} 下一点提示已改变，先核对本批已采的 {completed} 点。",
                            flush=True,
                        )
                        break
                    self.check_batch_expiry(batch_day, before_pick)
                    if not self.adjust_at_node(sprite):
                        raise
                    frame, work = self.pick_prompt(item, reached, sprite)
                health = (
                    HarvestHealth(health_bars(frame))
                    if work or isinstance(frame, Image.Image)
                    else None
                )
                if (
                    receipt is not None
                    and checkpoint_at is not None
                    and time.monotonic() >= checkpoint_at
                ):
                    break
                candidate = reached.get("pick_row") or reached.get("candidate")
                visual_row = candidate and candidate[1].startswith(CAPTION_PREFIX)
                known_row = None
                if visual_row:
                    known_row = next(
                        (
                            row
                            for row in route.verified_visual_rows
                            if row[0] == candidate[0]
                            and same_caption(row[1], candidate[1])
                        ),
                        None,
                    )
                visual_trial = visual_row and known_row is None
                if visual_trial and receipt is not None:
                    # Settle earlier yields before testing an unread caption, so
                    # their stock cannot be attributed to this new interaction.
                    break
                if before_pick:
                    before_pick()
                guard, evidence_at_pick = self.pick_guard(
                    item, sprite, reached, frame, candidate, batch_day, before_pick
                )
                if not {"marker", "row"}.issubset(evidence_at_pick):
                    if not guard_retried and evidence_at_pick.get("recheck_near"):
                        guard_retried = True
                        first_pick = self.recover_near_guard(
                            item,
                            sprite,
                            reached,
                            frame,
                            candidate,
                            batch_day,
                            before_pick,
                            new_rank=evidence_at_pick.get("new_rank"),
                        )
                        if first_pick:
                            continue
                    if receipt is not None:
                        if (
                            evidence_at_pick.get("recheck_near")
                            and not reapproached
                            and not reached.get("sibling")
                            and (checkpoint_at is None or time.monotonic() < checkpoint_at)
                        ):
                            # No F was sent here. The previous short step can
                            # put a different row under F. Re-read the world as
                            # for a new approach, keeping this batch open.
                            reapproached = True
                            self.check_batch_expiry(batch_day, before_pick)
                            self.log(f"{item} 近处选中行已变，留在大世界重新寻找目标行。", flush=True)
                            try:
                                reached = self.approach_node(
                                    item, sprite, stop_at, flight, pick, checkpoint_at
                                )
                                first_pick = self.pick_prompt(item, reached, sprite)
                            except (FieldTargetUnavailable, BatchCheckpoint) as exc:
                                self.log(f"{item} 原地重新接近后仍未核实目标（{exc}）。", flush=True)
                            else:
                                continue
                        self.log(
                            f"{item} 下一点的追踪标记或已选资源行在按 F 前改变，先核对已采的 {completed} 点。",
                            flush=True,
                        )
                        break
                    error = (
                        SiblingChanged
                        if reached.get("sibling")
                        else PickupPromptChanged
                    )
                    raise error(
                        f"{item} 的近点标记或已选资源行在按 F 前改变，留在原处复核"
                    )
                if receipt is None:
                    if visual_trial:
                        points = 1
                        trial_row = tuple(candidate)
                    payload = dict(item=item, before=before, work=work, points=points)
                    if target_stock is not None:
                        payload["target_stock"] = target_stock
                    payload["first_pick"] = evidence_at_pick
                    receipt = self.db.begin(
                        "field_gather",
                        payload,
                    )
                    try:
                        self.check_batch_expiry(batch_day, before_pick)
                    except Stopped:
                        # Opening the ledger may have straddled reset. No F
                        # has been sent on this receipt, so it can be cancelled.
                        self.db.finish(receipt, "cancelled", "已换日，未发送拾取输入")
                        raise
                    # The ledger commit can block. Read the live HUD again
                    # after it returns, while it is still certain no F was sent.
                    try:
                        guard, final = self.pick_guard(
                            item,
                            sprite,
                            reached,
                            frame,
                            evidence_at_pick["row"],
                            batch_day,
                            before_pick,
                        )
                        if not {"marker", "row"}.issubset(final):
                            if not guard_retried and final.get("recheck_near"):
                                self.db.finish(
                                    receipt, "cancelled", "首个拾取输入尚未发送"
                                )
                                receipt = None
                                guard_retried = True
                                first_pick = self.recover_near_guard(
                                    item,
                                    sprite,
                                    reached,
                                    frame,
                                    candidate,
                                    batch_day,
                                    before_pick,
                                    new_rank=final.get("new_rank"),
                                )
                                if first_pick:
                                    continue
                            error = (
                                SiblingChanged
                                if reached.get("sibling")
                                else PickupPromptChanged
                            )
                            raise error(
                                f"{item} 流水建立后追踪标记或已选资源行改变，未发送拾取"
                            )
                    except (Stopped, CombatEncounter):
                        if receipt is not None:
                            self.db.finish(receipt, "cancelled", "首个拾取输入尚未发送")
                        receipt = None
                        raise
                slots = evidence_at_pick.get("same_rows")
                if slots and any(slots):
                    self.log(
                        f"{item} 已选中相邻同名选项第 {slots[0] + 1}/{sum(slots) + 1} 行，准备采集。",
                        flush=True,
                    )
                if known_row:
                    used_visual_rows.add(known_row)
                if health is not None and isinstance(guard, Image.Image):
                    drops.baseline(guard)
                    health.drops = drops
                    icon, label = evidence_at_pick["row"]
                    # An exact ordinary plant pickup completes immediately.
                    # Scenery and character HUD bars can share a node's colour.
                    health.monitor_bar = (
                        work or icon != "pickup" or label not in catalogue_names(item)
                        or ground_resource(item) or item in TREE_PRODUCTS
                    )
                self.harvest(item, work, health, receipt, guard)
                last_pick_frame = frame
                guard_retried = False
                reapproached = False
                post_pick = dict(reference=guard, health=health, receipt=receipt)
                if isinstance(reached.get("pick_marker"), Marker):
                    post_pick["origin"] = reached["pick_marker"]
                following = self.next_field_marker(item, sprite, frame, **post_pick)
                if verify_points and not (health and health.drop_units) and following in (
                    PickupFeedback.UNKNOWN,
                    PickupFeedback.SAME,
                ):
                    self.log(f"{item} 已作业，原地复核自动追踪是否切换。", flush=True)
                    self.g.sleep(0.35)
                    following = self.next_field_marker(
                        item, sprite, frame, **post_pick, diagnose=True
                    )
                if health is not None and health.finished:
                    evidence = f"，资源血条 {health.high} → {health.low} 像素后消失"
                drop_units = health.drop_units if health is not None else 0
                visible_units += drop_units
                if drop_units:
                    self.log(f"左侧新增掉落「{item} ×{drop_units}」，已确认本次采集。", flush=True)
                origin = reached.get("pick_marker")
                if (
                    following is PickupFeedback.CLEARED
                    and isinstance(origin, Marker)
                    and completed + 1 < points
                    and not visual_trial
                    and (checkpoint_at is None or time.monotonic() < checkpoint_at)
                ):
                    # The client can remove one pin before drawing its successor.
                    # Stay in the world during that interval, before opening the catalogue.
                    late = self.stationary_marker(
                        sprite, samples=8, require_distance=False
                    )
                    if late is not None:
                        shift = math.hypot(late.x - origin.x, late.y - origin.y)
                        same_range = (
                            late.metres is None
                            or origin.metres is None
                            or abs(late.metres - origin.metres) <= 2
                        )
                        same_position = shift <= 45 or (
                            shift <= 90 and late.metres is not None and origin.metres is not None
                            and max(late.metres, origin.metres) <= 6
                        )
                        following = (
                            PickupFeedback.UNKNOWN
                            if same_position and same_range
                            else late
                        )
                if known_row and not drop_units and following in (
                    PickupFeedback.SAME,
                    PickupFeedback.UNKNOWN,
                ):
                    route.verified_visual_rows.discard(known_row)
                    visual_trial = True
                confirmed_pick = (
                    drop_units > 0 or isinstance(following, Marker)
                    or following is PickupFeedback.CLEARED
                )
                if confirmed_pick:
                    completed += 1
                    self.db.record_gather_point(receipt, completed)
                    self.clear_rejected_picks(item)
                if drop_units and (
                    completed >= points
                    or (target_stock is not None and before + visible_units >= target_stock)
                ):
                    break
                if not isinstance(following, Marker):
                    world_target_visible = False
                    if following is PickupFeedback.CLEARED:
                        self.log(
                            f"{item} 原追踪标记持续消失。", flush=True
                        )
                    else:
                        sibling, examined_siblings = next_sibling(
                            self, sprite, reached, guard,
                            work_finished=bool(health and health.finished),
                        )
                        if (
                            sibling and not visual_trial
                            and (
                                verify_points
                                or completed + unconfirmed + int(not confirmed_pick) < points
                            )
                            and (checkpoint_at is None or time.monotonic() < checkpoint_at)
                        ):
                            self.check_batch_expiry(batch_day, before_pick)
                            restored = sibling.restore(self, sprite)
                            sibling = None
                            if restored:
                                if not confirmed_pick:
                                    unconfirmed += 1
                                reached, first_pick = self.sibling_pick(restored)
                                examined_siblings = False
                                self.log(f"{item} 已确认相邻同名选项，留在原地继续采集。", flush=True)
                                continue
                        if not drop_units and following is PickupFeedback.UNKNOWN and not sibling:
                            world_target_visible = self.can_follow_world_marker(
                                sprite, reached.get("pick_marker")
                            )
                        if world_target_visible:
                            examined_siblings = False
                            if not confirmed_pick:
                                unconfirmed += 1
                                self.log(
                                    f"{item} 仍能定位世界标记，本次作业未确认换点，不计入完成点数。",
                                    flush=True,
                                )
                        elif not drop_units:
                            self.log(
                                f"{item} {'原追踪点仍在' if following is PickupFeedback.SAME else '追踪变化未能核实'}，先核对目标材料的库存。",
                                flush=True,
                            )
                    if drop_units and not sibling:
                        # The loot identifies this F even if the camera hid the
                        # pin or two nearby sources share it. The normal approach
                        # can acquire the next row before a catalogue visit.
                        examined_siblings = False
                        self.log(f"{item} 已收到目标掉落，继续在大世界寻找附近的采集点。", flush=True)
                    elif not world_target_visible and following is not PickupFeedback.CLEARED:
                        break
                else:
                    world_target_visible = False
                    if route:
                        route.handoff()
                    distance = (
                        f"{following.metres} 米"
                        if following.metres is not None
                        else "距离暂未读清"
                    )
                    self.log(
                        f"{item} 第 {completed}/{points} 点已采，世界自动追踪下一点（{distance}）。",
                        flush=True,
                    )
                if isinstance(following, Marker) or following is PickupFeedback.CLEARED:
                    if not visual_trial and unconfirmed < 3:
                        available = (
                            points - completed - (0 if verify_points else unconfirmed)
                        )
                        local_proved = None
                        for local_proved, local_units in self.harvest_local_siblings(
                            item,
                            sprite,
                            reached,
                            guard,
                            following,
                            available,
                            receipt,
                            batch_day,
                            before_pick,
                            checkpoint_at,
                            drops,
                        ):
                            visible_units += local_units
                            if not local_proved:
                                unconfirmed += 1
                                break
                            completed += 1
                            self.db.record_gather_point(receipt, completed)
                            self.log(
                                f"{item} 原地同名选项已采，已核实 {completed}/{points} 点。",
                                flush=True,
                            )
                            if (
                                target_stock is not None
                                and before + visible_units >= target_stock
                            ):
                                break
                        if local_proved is False or (
                            target_stock is not None
                            and before + visible_units >= target_stock
                        ):
                            break
                    if following is PickupFeedback.CLEARED and not drop_units:
                        break
                if visual_trial:
                    self.log(
                        f"近点资源选项已试采一次，复核 {item} 的实际库存。", flush=True
                    )
                    break
                if (
                    completed >= points
                    or unconfirmed >= 3
                    or (not verify_points and completed + unconfirmed >= points)
                    or (checkpoint_at is not None and time.monotonic() >= checkpoint_at)
                ):
                    break
                try:
                    for attempt in range(2):
                        try:
                            reached = self.approach_node(
                                item, sprite, stop_at, flight, pick, checkpoint_at
                            )
                            first_pick = self.pick_prompt(item, reached, sprite)
                            break
                        except FootPromptMissing:
                            raise
                        except PickupPromptChanged:
                            if attempt:
                                raise
                            self.check_batch_expiry(batch_day, before_pick)
                            self.log(
                                f"{item} 下一点交互提示变化，沿当前世界标记重新接近。",
                                flush=True,
                            )
                except BatchCheckpoint:
                    self.log("已到批次核对时间，先结算已采库存。", flush=True)
                    break
                except NodeReadTimeout:
                    self.log("下一点距离长时间未读清，先核对本批已采库存。", flush=True)
                    break
                except BackgroundApproachUnavailable as exc:
                    self.log(f"{exc}。先核对本批已采库存。", flush=True)
                    break
                except WorldMarkerLost:
                    self.log(
                        f"{item} 下一点标记丢失，先核对已确认的 {completed} 点及库存，"
                        "再从同材料的追踪继续。",
                        flush=True,
                    )
                    break
                except (NavigationStall, PickupPromptChanged) as exc:
                    if route and isinstance(exc, NavigationStall):
                        if isinstance(exc, FlightOriginBlocked):
                            route.origin_blocked = True
                        else:
                            route.failed()
                    self.log(
                        f"接近下一点受阻（{exc}），先核对本批已采库存。", flush=True
                    )
                    break
            allow_without_stock = bool(
                sibling and (not sibling.promoted or (health and health.finished))
            )
            try:
                result = self.finish_batch(
                    item,
                    before,
                    receipt,
                    completed,
                    evidence,
                    day=batch_day,
                    before_pick=before_pick,
                    unchanged_frame=last_pick_frame if following is PickupFeedback.SAME and not confirmed_pick else None,
                )
            except WrongPickup:
                if allow_without_stock:
                    route.sibling = sibling
                elif examined_siblings:
                    route.failed("同名选项未能复核")
                    route.leaving_interaction = route.retried_prompt = True
                raise
            except Stopped:
                route.verified_visual_rows.difference_update(used_visual_rows)
                raise
            if trial_row and completed == 1 and result["collected"] > 0:
                # A trial owns its entire receipt. The one confirmed marker
                # and this item's inventory gain belong to the same F input.
                route.verified_visual_rows.add(trial_row)
            satisfied = target_stock is not None and result["after"] >= target_stock
            if not satisfied and sibling and (not completed or allow_without_stock):
                self.reject_pick(item, last_pick_frame)
                route.sibling = sibling
                self.log(
                    f"{item} 原标旁另一条同名资源行已复核，本次库存已独立结算。",
                    flush=True,
                )
            elif not satisfied and examined_siblings and not confirmed_pick:
                route.failed("同名选项未能复核")
                route.leaving_interaction = route.retried_prompt = True
            if (
                not sibling
                and trial_row
                and not confirmed_pick
                and following
                in (
                    PickupFeedback.SAME,
                    PickupFeedback.UNKNOWN,
                )
            ):
                self.reject_pick(item, last_pick_frame)
            if (completed or verify_points) and not confirmed_pick:
                result["unconfirmed_last_pick"] = True
            if unconfirmed:
                result["unconfirmed_yield"] = True
            if world_target_visible:
                result["world_target_visible"] = True
            if satisfied:
                self.gathering_routes.pop(item, None)
            elif (
                route
                and not route.blocked
                and not route.origin_blocked
                and confirmed_pick
                and not route.sibling
            ):
                route.handoff()
                if target_stock is None and not verify_points:
                    self.gathering_routes.pop(item, None)
            return result
        except CombatEncounter as encounter:
            if receipt is not None:
                encounter.receipt, encounter.before, encounter.points = (
                    receipt,
                    before,
                    completed,
                )
            raise

    def harvest_local_siblings(
        self,
        item,
        sprite,
        reached,
        guard,
        following,
        available,
        receipt,
        day,
        before_pick,
        checkpoint_at,
        drops,
    ):
        """Yield each local receipt before another F or the next world approach."""
        if available <= 0 or (
            checkpoint_at is not None and time.monotonic() >= checkpoint_at
        ):
            return
        self.check_batch_expiry(day, before_pick)
        local = local_sibling_after_handoff(
            self, item, sprite, reached, guard, following
        )
        for _ in range(available):
            if local is None:
                return
            self.check_batch_expiry(day, before_pick)
            frame, _scene = self.nav.wait({"world"})
            self.combat.frame(frame)
            if not local.ready(self, sprite, frame):
                return
            if before_pick:
                before_pick()
            if checkpoint_at is not None and time.monotonic() >= checkpoint_at:
                return
            work = local.row[0] in ("axe", "pickaxe")
            health = HarvestHealth(health_bars(frame))
            drops.baseline(frame)
            health.drops = drops
            label = "同名资源" if local.row[1].startswith(CAPTION_PREFIX) else local.row[1]
            tracking = "原标已消失" if following is PickupFeedback.CLEARED else "追踪标记已切换"
            self.log(
                f"{item} {tracking}，先采脚边已核实的「{label}」。", flush=True
            )
            self.harvest(item, work, health, receipt, frame)
            self.check_batch_expiry(day, before_pick)
            verified = (
                local.after_pick(self, sprite, health.observe_drops)
                if not work or health.finished
                else None
            )
            if not health.drop_units and verified is None:
                # The notification may arrive a few frames after the F row
                # fades. Use the same baseline throughout this one action.
                for _ in range(3):
                    self.g.sleep(0.18)
                    after, _scene = self.nav.wait({"world"})
                    self.combat.frame(after)
                    health.observe_drops(after)
                    if health.drop_units:
                        break
            if health.drop_units:
                self.log(
                    f"脚边采集后左侧新增掉落「{item} ×{health.drop_units}」。",
                    flush=True,
                )
            if verified is None and not health.drop_units:
                self.log(f"{item} 未核实脚边同名行消失，先结算本批库存。", flush=True)
                yield False, 0
                return
            # A receipt and a vanished row both describe this single F. Only
            # the actual row reduction can identify another local candidate.
            local = verified[1] if verified else None
            yield True, health.drop_units

    @staticmethod
    def sibling_pick(restored):
        option, frame, marker = restored
        reached = dict(
            prompt=True, named=False, candidate=option.row,
            candidate_marker=marker, pick_marker=marker, pick_row=option.row,
            sibling=option,
        )
        return reached, (frame, option.row[0] in ("axe", "pickaxe"))

    def can_follow_world_marker(self, sprite, origin):
        """A visible destination permits navigation, without proving a completed point."""
        if not isinstance(origin, Marker) or origin.metres is None:
            return False
        previous = None
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.18)
            frame, _ = self.nav.wait({"world"})
            current = self.marker(frame, sprite)
            if not isinstance(current, Marker) or current.metres is None:
                previous = None
                continue
            if current.metres < origin.metres + 2 and (
                math.hypot(current.x - origin.x, current.y - origin.y) <= 110
                or self.prompt_key_offset(frame) is not None
            ):
                previous = None
                continue
            if (
                previous
                and abs(current.metres - previous.metres) <= 1
                and math.hypot(current.x - previous.x, current.y - previous.y) <= 35
            ):
                return True
            previous = current
        return False

    def next_field_marker(
        self,
        item,
        sprite,
        before,
        *,
        reference=None,
        health=None,
        receipt=None,
        origin=None,
        diagnose=False,
    ):
        """Read the same tracked portrait after F without moving the avatar or camera."""
        from .world_motion import REGIONS, marker_displacement, world_gray

        def stationary_patch(patch, area, margin, tolerance):
            if patch.std() < 14:
                return False
            scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < 0.88 or max(abs(px - margin), abs(py - margin)) > tolerance:
                return False
            scores[py - 2 : py + 3, px - 2 : px + 3] = -1
            return score - scores.max() >= 0.05

        def player_still_on_map(start, end):
            # Compare terrain in three parts of the minimap, away from the
            # player arrow and fixed controls. A work animation can move the
            # world camera while the player's map position stays put.
            for x, y in ((102, 139), (134, 102), (220, 161)):
                patch = np.asarray(start.crop((x, y, x + 48, y + 45)).convert("L"))
                area = np.asarray(end.crop((x - 5, y - 5, x + 53, y + 50)).convert("L"))
                if not stationary_patch(patch, area, 5, 1):
                    return False
            return True

        def terrain_still_on_both_sides(start, end):
            # Height does not appear on the minimap. A mounted pickup also
            # needs independent scene features on each side of the character.
            a, b = world_gray(start), world_gray(end)
            for side in (0, 1):
                if not any(
                    stationary_patch(
                        a[y : y + 25, x : x + 26],
                        b[y - 8 : y + 33, x - 8 : x + 34],
                        8,
                        2,
                    )
                    for left, top, right, bottom in REGIONS[side::2]
                    for x in (left, right - 26)
                    for y in (top, bottom - 25)
                ):
                    return False
            return True

        old = origin if isinstance(origin, Marker) else self.marker(before, sprite)
        guard = (
            self.marker(reference, sprite, old)
            if isinstance(old, Marker) and isinstance(reference, Image.Image)
            else None
        )
        has_origin = isinstance(old, Marker)
        if isinstance(guard, Marker) and (
            math.hypot(old.x - guard.x, old.y - guard.y) > 45
            or (
                old.metres is not None
                and guard.metres is not None
                and abs(old.metres - guard.metres) > 2
            )
        ):
            has_origin = False
        if not has_origin and (health is None or health.finished):
            return PickupFeedback.UNKNOWN
        baseline_range = (
            isinstance(guard, Marker)
            and old.metres is not None
            and guard.metres is not None
            and abs(old.metres - guard.metres) <= 2
            and math.hypot(old.x - guard.x, old.y - guard.y) <= 45
        )
        previous = None
        previous_frame = None
        previous_absent = None
        absent = same = 0
        short_range_frames = 0
        named_pickup = None
        index = 0
        samples = 9 if health is not None and not health.watched else 7
        while index < samples:
            if index:
                self.g.sleep(0.25)
            index += 1
            frame, _ = self.nav.wait({"world"})
            if health is not None:
                health.observe_drops(frame)
            if health is not None and health.monitor_bar and not health.finished:
                health.finished = health.depleted(health_bars(frame), time.monotonic())
                if (
                    not health.finished
                    and health.anchor
                    and (not health.watched or health.shrinking)
                ):
                    self.wait_for_work(item, health, receipt)
                    previous = previous_frame = previous_absent = None
                    absent = same = index = 0
                    samples = 7
                    continue
            if not has_origin:
                continue
            current = self.marker(frame, sprite)
            if not isinstance(current, Marker):
                short_range_frames = 0
                previous_absent = previous_frame if absent else None
                absent += 1
                same = 0
                previous = None
                previous_frame = frame
                continue
            absent = 0
            shift = math.hypot(current.x - old.x, current.y - old.y)
            comparable = current.metres is not None and old.metres is not None
            difference = abs(current.metres - old.metres) if comparable else None
            same = (
                same + 1
                if shift <= 40 and difference is not None and difference <= 2
                else 0
            )
            settled = (
                previous is not None
                and math.hypot(current.x - previous.x, current.y - previous.y) <= 35
            )
            if settled and previous.metres is not None and current.metres is not None:
                settled = abs(current.metres - previous.metres) <= 2
            # Chopping can rotate the camera and step the avatar away from
            # the trunk. A small range increase alone cannot identify a node.
            short_range = (
                baseline_range
                and old.metres == guard.metres
                and old.metres <= 2
                and current.metres is not None
                and 3 <= current.metres - old.metres <= 5
                and shift > 75
                and self.prompt_key_offset(frame) is None
                and self.prompt_key_offset(reference) is not None
                and player_still_on_map(reference, frame)
            )
            if short_range and not (
                health is not None and health.finished and health.shrinking
            ):
                if named_pickup is None:
                    expected = ("pickup", item)
                    named_pickup = (
                        self.resource_row(before) == expected
                        and self.resource_row(reference) == expected
                    )
                short_range = (
                    named_pickup
                    and shift > 180
                    and terrain_still_on_both_sides(reference, frame)
                )
            if short_range:
                short_range_frames = (
                    short_range_frames + 1
                    if settled and previous.metres == current.metres
                    else 1
                )
            else:
                short_range_frames = 0
            if settled:
                if same >= 2 and health is not None and health.drop_units:
                    return PickupFeedback.SAME
                # A large, repeated range change survives a turning camera.
                if (
                    baseline_range
                    and difference is not None
                    and difference >= 6
                    and previous.metres is not None
                    and abs(previous.metres - old.metres) >= 6
                ):
                    return current
                if (
                    shift > 75
                    and math.hypot(previous.x - old.x, previous.y - old.y) > 75
                ):
                    motion = world_motion(before, frame)
                    if motion.state == "still":
                        return current
                    residual = marker_displacement(before, frame, old, current)
                    if residual is not None and residual > 75:
                        return current
                    if residual is None and short_range_frames >= 3:
                        return current
            previous = current
            previous_frame = frame
        if diagnose:
            self.log(
                f"{item} 采后复读：原标 {old}、按 F 前 {guard}、末帧 {previous}，"
                f"原标连续相同 {same} 帧、未见标记 {absent} 帧。",
                flush=True,
            )
            base = getattr(self.db, "base", None)
            if (
                isinstance(base, Path)
                and isinstance(before, Image.Image)
                and isinstance(frame, Image.Image)
            ):
                try:
                    before.convert("RGB").save(
                        base / "last_field_post_pick_before.jpg", quality=84
                    )
                    frame.convert("RGB").save(
                        base / "last_field_post_pick_after.jpg", quality=84
                    )
                except OSError as error:
                    self.log(f"未能保存采后复读画面：{error}", flush=True)
        if not has_origin:
            return PickupFeedback.UNKNOWN
        if same >= 3:
            return PickupFeedback.SAME
        if absent >= 4:
            # A fade or camera swing can also hide the portrait. Only a stable
            # world view supports the last-node receipt without a replacement.
            if world_motion(previous_absent, frame).state != "still":
                residual = marker_displacement(previous_absent, frame, old, old)
                if residual is None or residual > 30:
                    return PickupFeedback.UNKNOWN
            if world_motion(before, frame).state == "still":
                return PickupFeedback.CLEARED
            residual = marker_displacement(before, frame, old, old)
            if residual is not None and residual <= 30:
                return PickupFeedback.CLEARED
        return PickupFeedback.UNKNOWN

    def interaction_count(self, frame, item):
        base = self.prompt_key_offset(frame)
        if base is None:
            return 0
        rows = self.r.ocr.fields(
            frame,
            {
                i: ((1600, 735 + i * 72, 1910, 783 + i * 72), False)
                for i in range(-4, 5)
            },
        )
        return sum(
            name in catalogue_names(item)
            or (item in TREE_PRODUCTS and item in SOURCE_OUTPUTS.get(hardwood_source(frame, name, i * 72), ()))
            for i, name in rows.items()
        )

    def adjust_missing_foot_prompt(self, frame, marker):
        from .wood_source import resource_interaction_icon

        if (
            not isinstance(frame, Image.Image)
            or not marker
            or marker.metres not in (0, 1)
            or self.selected_prompt_key(frame)
            or any(resource_interaction_icon(frame, i * ROW_STEP) for i in range(-4, 5))
        ):
            return False
        offset = marker.x - 1280
        # Stepping back from a centred trunk can expose its interaction radius.
        key = ("D" if offset > 0 else "A") if abs(offset) > 45 else "S"
        self.g.hold(key, 0.18, self.new_prompt)
        return True

    def adjust_at_node(self, sprite):
        # Stay with the same world marker. Nudge at most once and only with
        # two stationary readings showing it both close and in front of us.
        previous = None
        for _ in range(3):
            frame, _ = self.nav.wait({"world"})
            marker = self.marker(frame, sprite, previous)
            if marker and marker.metres is not None and marker.metres <= 12:
                if (
                    previous
                    and previous.metres is not None
                    and previous.metres <= 12
                    and abs(previous.metres - marker.metres) <= 2
                    and math.hypot(marker.x - previous.x, marker.y - previous.y) <= 45
                ):
                    if max(marker.metres, previous.metres) <= 1 and marker.y >= 720:
                        return True
                    if abs(marker.x - 1280) <= 110 and abs(marker.y - 720) <= 165:
                        self.g.hold("W", 0.16, self.combat.poll)
                        self.g.sleep(0.2)
                        return True
            previous = marker
            self.g.sleep(0.16)
        return False

    def settled_approach(
        self, item, reached, expected, previous_frame, previous, frame, marker
    ):
        origin = reached.get("candidate_marker")
        if (
            not expected
            or reached.get("sibling")
            or reached.get("ambiguous_siblings")
            or not isinstance(origin, Marker)
            or origin.metres not in (1, 2)
            or not isinstance(previous, Marker)
            or not isinstance(marker, Marker)
            or previous.metres != marker.metres
            or marker.metres not in (0, 1)
            or marker.metres >= origin.metres
            or expected[1] not in catalogue_names(item)
            and item not in SOURCE_OUTPUTS.get(expected[1], ())
            or not isinstance(previous_frame, Image.Image)
            or not isinstance(frame, Image.Image)
        ):
            return False
        # With a closing ground marker, the last stride moves the portrait
        # down the screen. Require two *settled* reads of one selected row.
        if (
            origin.y < 720
            or math.hypot(previous.x - marker.x, previous.y - marker.y) > 12
            or not all(
                35 <= m.y - origin.y <= 135 and abs(m.x - origin.x) <= 65
                for m in (previous, marker)
            )
        ):
            return False
        row = tuple(expected)
        if any(
            self.candidate_pick(f, item, True) != row for f in (previous_frame, frame)
        ):
            return False
        offset = self.prompt_key_offset(frame)
        slots = sibling_layout(self, frame, row)
        return (
            offset is not None
            and offset == self.prompt_key_offset(previous_frame)
            and slots is not None
            and slots == sibling_layout(self, previous_frame, row)
            and slots == reached.get("same_rows", slots)
            and world_motion(previous_frame, frame).state == "still"
        )

    def pick_guard(self, item, sprite, reached, frame, expected, day, before_pick):
        """After a missed observation, require two new matches at the original node."""
        matches = 0
        observations = []
        previous_guard = previous_marker = None
        origin = reached.get("pick_marker")
        new_rank = None
        recheck_near = bool(
            expected
            and same_close_marker(origin, reached.get("candidate_marker"))
            and not any(
                reached.get(k) for k in ("sibling", "same_rows", "ambiguous_siblings")
            )
        )
        for attempt in range(5):
            new_rank = None
            if attempt:
                self.g.sleep(0.16)
            self.check_batch_expiry(day, before_pick)
            guard = self.g.frame()
            covered = friend_panel_state(guard)
            if covered:
                guard, _ = self.nav.wait({"world"})
                self.check_batch_expiry(day, before_pick)
                matches = 0
            self.combat.frame(guard)
            observed = {}
            evidence = self.first_pick_evidence(
                item,
                sprite,
                reached.get("pick_marker"),
                frame,
                guard,
                expected=expected,
                origin=reached.get("candidate_marker"),
                observed=observed,
            )
            current_marker = observed.get("marker")
            if (
                not covered
                and "row" in evidence
                and "marker" not in evidence
                and self.settled_approach(
                    item,
                    reached,
                    expected,
                    previous_guard,
                    previous_marker,
                    guard,
                    current_marker,
                )
            ):
                origin = current_marker
                reached.update(candidate_marker=origin, pick_marker=origin)
                evidence["marker"] = [origin.x, origin.y, origin.metres]
            previous_guard, previous_marker = (
                (None, None) if covered else (guard, current_marker)
            )
            sibling = reached.get("sibling")
            shrub = unrelated_shrub(item, observed.get("row"))
            if shrub:
                evidence.pop("row", None)
            slots = sibling.slots if sibling else reached.get("same_rows")
            if slots is not None:
                evidence = evidence.copy()
                current_slots = (
                    None if sibling else sibling_layout(self, guard, expected)
                )
                if (sibling and sibling.still_selected(self, guard)) or (
                    not sibling and current_slots == slots
                ):
                    evidence["same_rows"] = list(slots)
                else:
                    row = observed.get("row")
                    if (
                        not sibling
                        and not reached.get("ambiguous_siblings")
                        and current_slots is not None
                        and "marker" in evidence
                        and row
                        and self.same_resource_row(guard, expected, observed=row)
                        and (row[1] in catalogue_names(item) or item in SOURCE_OUTPUTS.get(row[1], ()))
                    ):
                        new_rank = PickupIntent(
                            self.prompt_key_offset(guard), current_slots, row, origin
                        )
                    evidence.pop("row", None)
            if {"marker", "row"}.issubset(evidence):
                matches += 1
                if (attempt == 0 and not covered) or matches == 2:
                    if attempt:
                        self.log(
                            f"{item} 原地复读已连续确认原标记和选中行。", flush=True
                        )
                    return guard, evidence
            else:
                matches = 0
                marker = observed.get("marker")
                row = observed.get("row")
                if (
                    attempt == 4
                    and not covered
                    and not sibling
                    and not reached.get("ambiguous_siblings")
                    and "row" in evidence
                    and "marker" not in evidence
                    and expected
                    and row
                    and tuple(expected) == row
                    and (row[1] in catalogue_names(item) or item in SOURCE_OUTPUTS.get(row[1], ()))
                    and same_close_marker(origin, reached.get("candidate_marker"))
                    and isinstance(marker, Marker)
                    and marker.metres in (0, 1, 2, 3)
                    and marker.metres <= origin.metres
                    and abs(marker.x - origin.x) <= 110
                    and 0 <= marker.y - origin.y <= 260
                    and (marker.metres < origin.metres or marker.y - origin.y > 45)
                ):
                    # After landing the camera can settle downward as the avatar
                    # brakes. Discard the old intention; this near, named HUD row
                    # can seed a new one only after two independent reads.
                    current_slots = sibling_layout(self, guard, row)
                    if current_slots is not None and (
                        slots is None or slots == current_slots
                    ):
                        new_rank = PickupIntent(
                            self.prompt_key_offset(guard), current_slots, row, marker
                        )
                if recheck_near:
                    recheck_near = bool(
                        isinstance(guard, Image.Image)
                        and isinstance(marker, Marker)
                        and math.hypot(marker.x - origin.x, marker.y - origin.y) <= 45
                        and (marker.metres is None or same_close_marker(marker, origin))
                        and (
                            "row" in evidence
                            or shrub
                            or (row is None and not self.selected_prompt_key(guard))
                        )
                    )
                label = (
                    "/".join(row)
                    if row and not row[1].startswith(CAPTION_PREFIX)
                    else ("资源字形" if row else "未读出")
                )
                position = (
                    f"({marker.x},{marker.y}) {marker.metres if marker.metres is not None else '?'}米"
                    if marker
                    else "未读出"
                )
                missing = "、".join(
                    name
                    for key, name in (("marker", "原标记"), ("row", "选中行"))
                    if key not in evidence
                )
                observations.append(f"{missing}未确认，画面为{position}、{label}")
                if attempt == 0:
                    self.log(
                        f"{item} 按 F 前{observations[-1]}，原地复读。", flush=True
                    )
        self.log(f"{item} 五帧内未连续核实原交互（{observations[-1]}）。", flush=True)
        if new_rank is not None:
            return guard, {"recheck_near": True, "new_rank": new_rank}
        return guard, {"recheck_near": True} if recheck_near else {}

    def recover_near_guard(
        self,
        item,
        sprite,
        reached,
        source,
        expected,
        day,
        before_pick,
        *,
        new_rank=None,
    ):
        """Reread the same visible world node before its F has been sent."""
        from .world_motion import marker_displacement

        origin = new_rank.marker if new_rank is not None else reached["pick_marker"]
        old_offset = self.prompt_key_offset(source)
        if old_offset is None:
            return None
        self.log(f"{item} 原标仍在，留在世界复核距离和 F 行。", flush=True)
        previous = moved_from = None
        matched = 0
        for attempt in range(8):
            self.check_batch_expiry(day, before_pick)
            self.g.sleep(0.20)
            frame = self.g.frame()
            if friend_panel_state(frame):
                return None
            self.combat.frame(frame)
            marker = self.marker(frame, sprite, origin)
            if not marker:
                return None
            if (
                moved_from is not None
                and marker.metres is not None
                and marker.metres > origin.metres
            ):
                return None
            if not same_close_marker(origin, marker):
                if (
                    marker.metres is None
                    and math.hypot(marker.x - origin.x, marker.y - origin.y) <= 45
                ):
                    previous, matched = None, 0
                    continue
                if (
                    moved_from is None
                    or marker.metres is None
                    or not 0 < origin.metres - marker.metres <= 2
                ):
                    return None
                shift = marker_displacement(moved_from, frame, origin, marker)
                if shift is None or shift > 32:
                    return None
            row = self.candidate_pick(frame, item, near=True)
            if new_rank is not None:
                # No F was sent for this intention. Require the newly selected
                # rank twice before rebuilding it; a tried sibling never enters here.
                offset, slots, intended = new_rank.offset, new_rank.slots, new_rank.row
                if (
                    not row
                    or row != intended
                    or self.prompt_key_offset(frame) != offset
                    or sibling_layout(self, frame, row) != slots
                    or reached.get("sibling")
                ):
                    return None
                if previous and same_close_marker(previous[1], marker):
                    reached.update(
                        candidate_marker=marker,
                        pick_marker=marker,
                        candidate=row,
                        pick_row=row,
                        same_rows=slots,
                    )
                    self.log(
                        f"{item} 已重新核实当前同名列表的第 {slots[0] + 1}/{sum(slots) + 1} 行。",
                        flush=True,
                    )
                    return frame, row[0] in ("axe", "pickaxe")
                previous = row, marker
                continue
            shrub = item in SHRUB_BLOCKED_ITEMS and unrelated_shrub(item, row or self.resource_row(frame))
            if shrub:
                row = None
            if row:
                if self.prompt_key_offset(frame) != old_offset:
                    return None
                evidence = self.first_pick_evidence(
                    item,
                    sprite,
                    marker,
                    source,
                    frame,
                    expected=expected,
                    origin=marker,
                )
                if not {"marker", "row"}.issubset(evidence):
                    # A tracked tree can stand behind a closer shrub. Only
                    # replace the old non-tree row after moving toward its
                    # badge and independently reading the requested wood source.
                    if not (
                        moved_from is not None
                        and item in ("硬木", "软木")
                        and expected[0] == "pickup"
                        and row[0] == "axe"
                        and item in SOURCE_OUTPUTS.get(row[1], ())
                    ):
                        return None
                if item in ("硬木", "软木") and row[0] == "pickup" and row[1] != item:
                    return None
                matched = (
                    matched + 1
                    if previous
                    and previous[0] == row
                    and same_close_marker(previous[1], marker)
                    else 1
                )
                previous = row, marker
                if matched == 2:
                    slots = sibling_layout(self, frame, row)
                    if slots != (0, 0):
                        return None
                    reached.update(
                        candidate_marker=marker,
                        pick_marker=marker,
                        candidate=row,
                        pick_row=row,
                    )
                    return frame, row[0] in ("axe", "pickaxe")
            else:
                previous, matched = None, 0
                if not shrub and self.selected_prompt_key(frame):
                    return None
                if (
                    attempt >= 2
                    and moved_from is None
                    and marker.metres in (4, 5, 6)
                    and abs(marker.x - 1280) <= 400
                    and 520 <= marker.y <= 1080
                    and not self.flying(frame)
                ):
                    offset = marker.x - 1280
                    keys = (
                        ("W", "A" if offset < 0 else "D") if abs(offset) > 150 else "W"
                    )
                    self.log(
                        f"{item} 原标 {marker.metres} 米，向标记短移一次，重新核对交互。",
                        flush=True,
                    )
                    self.g.hold(
                        keys, 0.20, self.combat.poll if shrub else self.new_prompt
                    )
                    moved_from, origin = frame, marker
        return None

    def first_pick_evidence(
        self,
        item,
        sprite,
        marker,
        frame,
        guard,
        *,
        expected=None,
        origin=None,
        observed=None,
    ):
        """Keep observations that agree across the selected prompt and pre-F guard."""
        if not isinstance(marker, Marker) or not isinstance(guard, Image.Image):
            return {}
        evidence = {}
        current = self.marker(guard, sprite, marker)
        if observed is not None:
            observed["marker"] = current
        if same_close_marker(marker, current) and same_close_marker(origin, current):
            evidence["marker"] = [current.x, current.y, current.metres]
        if getattr(self.g, "uses_aligned_pointer", False) is True:
            offset = self.prompt_key_offset(frame)
            if frame is guard or offset is None or self.prompt_key_offset(guard) != offset:
                return evidence
        row = self.candidate_pick(frame, item, near=True)
        if row:
            if expected and not self.same_resource_row(frame, expected, observed=row):
                return evidence
            row = expected or row
            guarded_row = self.candidate_pick(guard, item, near=True)
            if observed is not None:
                observed["row"] = guarded_row or (
                    self.resource_row(guard) if item in SHRUB_BLOCKED_ITEMS else None
                )
            if not guarded_row or row[0] != guarded_row[0]:
                return evidence
            reference = row
            if row[1].startswith(CAPTION_PREFIX) != guarded_row[1].startswith(
                CAPTION_PREFIX
            ):
                # A name and a printed signature can identify the same row, but
                # only across independent images with F still at the same rank.
                if frame is guard or not isinstance(frame, Image.Image):
                    return evidence
                offset = self.prompt_key_offset(frame)
                if offset is None or offset != self.prompt_key_offset(guard):
                    return evidence
                if not row[1].startswith(CAPTION_PREFIX):
                    shape = caption_signature(frame, offset)
                    if not shape:
                        return evidence
                    reference = (row[0], shape)
            if self.same_resource_row(guard, reference, observed=guarded_row):
                evidence["row"] = list(row)
        return evidence

    def pick_prompt(self, item, reached, sprite):
        if not reached["prompt"]:
            raise PickupPromptChanged(f"已接近 {item}，未发现对应的 F 拾取选项")
        # An exact item name remains mandatory if approach used it. A generic
        # work prompt is valid only with fresh range evidence for this sprite.
        generic = not reached.get("named", True) and ground_resource(item)
        candidate = reached.get("candidate")
        if (
            candidate
            and reached.get("named")
            and not candidate[1].startswith(CAPTION_PREFIX)
            and candidate[1] != item
        ):
            # The wider OCR can see the requested label on another row.
            # Scroll it into the F position before accepting it as an exact match.
            candidate = None
        previous = previous_frame = None
        adjustments = 0
        for attempt in range(6):
            if attempt:
                self.g.sleep(0.18)
            frame, _ = self.nav.wait({"world"})
            marker = self.marker(frame, sprite, previous)
            near = (
                same_close_marker(previous, marker)
                and same_close_marker(reached.get("candidate_marker"), previous)
                and same_close_marker(reached.get("candidate_marker"), marker)
            )
            if not near and self.settled_approach(
                item, reached, candidate, previous_frame, previous, frame, marker
            ):
                reached["candidate_marker"] = marker
                near = True
                self.log(
                    f"{item} 已到 {marker.metres} 米，镜头和选中资源行连续稳定，继续原地采集。",
                    flush=True,
                )
            previous, previous_frame = marker, frame
            if not near:
                continue
            if candidate:
                row = self.candidate_pick(frame, item, near=True)
                if row and self.same_resource_row(frame, candidate, observed=row):
                    break
                if (
                    not row
                    and item in SHRUB_BLOCKED_ITEMS
                    and (candidate[1] in catalogue_names(item) or item in SOURCE_OUTPUTS.get(candidate[1], ()))
                    and attempt < 5
                    and adjustments < 2
                    and unrelated_shrub(item, self.resource_row(frame))
                    and self.select_prompt(frame, item, near=True, expected=candidate)
                ):
                    adjustments += 1
                continue
            if self.prompt(frame, item, generic):
                row = self.candidate_pick(frame, item, near=True)
                if row and (generic or row[1] in catalogue_names(item)):
                    break
            if (
                attempt < 5
                and adjustments < 2
                and self.select_prompt(frame, item, near=near)
            ):
                adjustments += 1
        else:
            if isinstance(frame, Image.Image):
                offset = self.prompt_key_offset(frame)
                key = "不可见" if offset is None else f"行偏移 {offset:+d}"
                self.log(
                    f"{item} 交互复核末帧：F {key}，"
                    f"原标记 {reached.get('candidate_marker')}，当前标记 {marker}。",
                    flush=True,
                )
            raise PickupPromptChanged(f"{item} 交互提示已改变，未发送拾取，已保持原位")
        base = self.prompt_key_offset(frame)
        if base is None:
            raise PickupPromptChanged(f"{item} 的已选 F 行未能核对")
        tree = (
            hardwood_source(frame, self.near_interaction_label(frame), base)
            if item == "硬木"
            else None
        )
        work = row[0] in ("axe", "pickaxe")
        if tree:
            self.log(
                f"硬木来源「{tree}」，已选中 F，准备{'伐木' if work else '采集'}。",
                flush=True,
            )
        reached["pick_marker"] = marker
        reached["pick_row"] = row
        slots = sibling_layout(self, frame, row)
        if slots and any(slots):
            reached["same_rows"] = slots
        elif slots is None and any(
            self.same_resource_row(frame, row, dy=dy) for dy in (-72, 72)
        ):
            reached["ambiguous_siblings"] = True
        return frame, work

    def harvest(self, item, work, health, receipt, selected_frame=None):
        if getattr(self.g, "uses_aligned_pointer", False) is True:
            # pick_guard (or LocalSibling.ready) has verified the selected
            # resource and its physical row across independent world frames.
            offset = self.prompt_key_offset(selected_frame)
            if offset is None:
                raise PickupPromptChanged(f"{item} 的选中交互行未能核实，未发送采集输入")
            self.g.click(1642, 759 + offset)
        else:
            self.g.hold("F", 0.10)
        if work:
            self.wait_for_work(item, health, receipt)
        else:
            self.g.sleep(0.65)

    def wait_for_work(self, item, health, receipt):
        self.log(f"{item} 正在核对资源作业进度。", flush=True)
        start = time.monotonic()
        health.watched = True
        while True:
            self.g.sleep(0.20)
            observed = self.g.frame()
            if daily_gift_open(observed) or friend_panel_state(observed):
                paused = time.monotonic()
                observed, _ = self.nav.wait({"world"})
                resumed = time.monotonic()
                start += resumed - paused
                if health.last_seen is not None:
                    # The covered HUD did not show the resource bar disappearing.
                    health.last_seen = resumed
            self.combat.frame(observed)
            health.observe_drops(observed)
            now = time.monotonic()
            if health.depleted(health_bars(observed), now):
                health.finished = True
                self.log(f"{item} 血条缩短并消失，已确认作业结束", flush=True)
                return
            if not health.shrinking and now - start >= 6:
                self.log(
                    f"{item} 六秒内未见资源血条缩短，继续用追踪标记和目标库存核对。",
                    flush=True,
                )
                return
            if now - start >= 90:
                raise Stopped(
                    f"{item} 的作业结束状态未核实，已留在原位，流水 {receipt}"
                )

    def finish_batch(
        self,
        item,
        before,
        receipt,
        completed,
        work_evidence,
        *,
        day=None,
        before_pick=None,
        unchanged_frame=None,
    ):
        self.check_batch_expiry(day, before_pick)
        readings = []
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.35)
            _, state = self.select(item)
            self.check_batch_expiry(day, before_pick)
            owned = state["owned"]
            after = int(owned) if owned.isdigit() else None
            readings.append(after)
            if after is not None and after - before >= max(1, completed):
                break
        else:
            if (
                unchanged_frame is not None
                and not completed
                and readings == [before] * 3
            ):
                self.db.finish(
                    receipt,
                    "cancelled",
                    f"{item} 原标稳定未变，三次库存仍为 {before}，本次未取得目标材料",
                )
                self.exclude_unchanged_pick(item, unchanged_frame)
                raise WrongPickup()
            raise Stopped(f"{item} 拾取后库存尚未核对，流水 {receipt}")
        if unchanged_frame is not None and completed:
            # Earlier proved nodes can yield several units. Their stock cannot
            # also identify this last interaction at an unchanged target.
            self.exclude_unchanged_pick(item, unchanged_frame)
        points_note = (
            f"已核实 {completed} 个追踪点"
            if completed
            else "只核实材料增量，未确认追踪点完成"
        )
        evidence = f"{before} → {after}，{points_note}{work_evidence}"
        self.db.finish(receipt, "verified", evidence)
        route = self.gathering_routes.get(item)
        if route:
            route.pins.verified_gather()
        self.log(
            f"批末图鉴核实 {item} 库存 {before} → {after}，净增 {after - before}。",
            flush=True,
        )
        return {
            "item": item,
            "before": before,
            "after": after,
            "collected": after - before,
            "points": completed,
        }

    def exclude_unchanged_pick(self, item, frame):
        if self.reject_pick(item, frame) is False:
            # An unreadable selected row cannot be recognised on the next
            # visit. Move to another verified site before allowing another F.
            route = self.gathering_routes.get(item)
            if route:
                route.failed()
                route.retried_prompt = True
            self.log(f"{item} 本次交互行未能保存，重新选点后再采。", flush=True)

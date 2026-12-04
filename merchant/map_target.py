"""Select a specific collection point through the adventure map."""

import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import hypot
from weakref import WeakKeyDictionary

import cv2
import numpy as np

from .nearby import MapResource, _resource_pin, map_player, nearby_resources, player_arrow
from .map_active_pin import active_pin_candidates
from .mounted_dash import MAX_DASHES_PER_POINT
from .map_overlap import overlap_rows
from .waypoint import adventure_map

TRIAL_MAX_METRES = 80
NEAR_TARGET_METRES = 150
# At the default map scale a recorded dash displaced the player by 81 px.
# The same two terrain nodes were 830, 773, 716 and 658 px apart at these stops.
MOUNTED_DASH_PIXELS = {1279: 81, 1257: 75, 1235: 70, 1213: 64}


def zoom_knob(frame):
    band = np.asarray(frame.crop((1040, 1334, 1520, 1353)).convert("L"))
    track = band[8:12]
    if np.median(track) >= 90:
        return None
    bright = (track.min(axis=0) > 158) & (band[0] > 150) & (band[-1] > 150)
    columns = np.flatnonzero(bright)
    runs = [
        v
        for v in np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
        if len(v) >= 3
    ]
    narrow = [run for run in runs if len(run) <= 7]
    if len(narrow) != 1:
        return None
    x = int(np.median(narrow[0]))
    if len(runs) > 1:
        # A map pin can cover part of the track. Verify the diamond's bright
        # horizontal arms and the four dark notches above and below them.
        if x < 9 or x + 9 >= band.shape[1]:
            return None
        sides = band[:, [x - 9, x + 9]]
        if sides[9].min() < 155 or sides[[3, 15]].max() > 125:
            return None
    return 1040 + x


class MapTerrain:
    """Static map landmarks used to move a pin between panned or zoomed views."""

    def __init__(self, frame):
        self._transforms = WeakKeyDictionary()
        self.zoom = zoom_knob(frame)
        # Sample fixed terrain colours away from the clicked pin, banner and
        # detail panel. Large homogeneous land/water regions can disambiguate
        # distant pins even where two local views share no registerable landmarks.
        self.colours = cv2.medianBlur(
            cv2.resize(
                np.asarray(frame.convert("RGB")),
                (320, 180),
                interpolation=cv2.INTER_AREA,
            ),
            5,
        )
        gray = np.asarray(frame.convert("L").resize((1280, 720)))
        mask = np.zeros_like(gray)
        # Ignore fixed controls, the resource details pane, and the toolbar.
        mask[150:620, 70:915] = 255
        features, self.descriptors = cv2.SIFT_create(nfeatures=650).detectAndCompute(
            gray, mask
        )
        self.xy = np.asarray([p.pt for p in features], dtype=np.float32) * 2

    def distinct_ground(self, point, other, candidate):
        def colours(terrain, xy):
            x, y = (int(round(v / 8)) for v in xy)
            # A large interior of known terrain around each pin must all
            # agree; a clipped map edge, selected detail or banner is ambiguous.
            if not (28 <= x <= 208 and 53 <= y <= 134):
                return None
            patch = terrain.colours[y - 15 : y + 16, x - 15 : x + 16]
            yy, xx = np.ogrid[-15:16, -15:16]
            ring = (xx * xx + yy * yy >= 6**2) & (xx * xx + yy * yy <= 15**2)
            pixels = patch[ring].astype(np.float32)
            return np.percentile(pixels, (5, 95), axis=0)

        if (
            len(self.xy) < 12
            or len(other.xy) < 12
            or self.zoom is None
            or other.zoom is None
            or abs(self.zoom - other.zoom) > 2
        ):
            return False
        a, b = colours(self, point), colours(other, candidate)
        if a is None or b is None:
            return False
        gap = np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))
        return np.linalg.norm(gap) >= 50 and (gap > 18).sum() >= 2

    def locate(self, xy, view):
        if view not in self._transforms:
            self._transforms[view] = self._align(view)
        affine = self._transforms[view]
        if affine is None:
            return None
        x, y = affine @ (xy[0], xy[1], 1)
        # Map geography scales, while the visible pin and its stem keep a
        # constant screen size. Exclude the full possible stem offset.
        return x, y, 42 + 65 * abs(1 - affine[0, 0])

    def _align(self, view):
        if self.descriptors is None or view.descriptors is None or len(view.xy) < 2:
            return None
        pairs = cv2.BFMatcher().knnMatch(self.descriptors, view.descriptors, k=2)
        matches = [a for a, b in pairs if a.distance < 0.70 * b.distance]
        if len(matches) < 12:
            return None
        old = self.xy[[m.queryIdx for m in matches]]
        new = view.xy[[m.trainIdx for m in matches]]
        affine, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=5
        )
        if affine is None:
            return None
        valid = inliers.ravel().astype(bool)
        if valid.sum() < 12 or valid.mean() < 0.5:
            return None
        span = np.ptp(old[valid], axis=0)
        scale = affine[0, 0]
        if (
            min(span) < 100
            or not 0.33 <= scale <= 3
            or abs(affine[1, 0]) > 0.025 * scale
        ):
            return None
        return affine


@dataclass
class UnlocatedPoint:
    others: list
    transfer: int
    hostile: bool
    missing_at: int | None = None
    recheck: bool = False
    exhausted: bool = False
    last_trial: float = field(default_factory=lambda: time.monotonic())
    verified_batches: int = 0


@dataclass
class PendingSelection:
    anchor: tuple
    player: tuple
    old_marker: object
    strict: bool
    leaving_interaction: bool
    trial: bool = False
    # Set only on ordinary terrain routes with a geographically excluded failure.
    overview: tuple | None = None


class PointHistory:
    """Only the current resource/route owns these failed geographical pins."""

    def __init__(self):
        self.current = None
        self.failed = []
        self.needs_identity = False
        self.station = None
        self.inspected = False
        self.active_seen = False
        self.other_pins = []
        self.unlocated = []
        self.transfers = 0
        self.failed_transfer = 0
        self.hostile = False
        self.rechecking = False
        self.interrupted = None
        self.active_failed = None
        self.last_failure_site = None
        self.pending = None
        self.scan_offset = 0
        self.unreadable_terrain = []
        self.unreadable_groups = []

    def relocated(self, name):
        # A verified arrival identifies the local map view. Neighbouring
        # waypoints can share terrain, so arrival alone never clears a failure.
        self.station = name
        self.pending = None
        self.unreadable_terrain.clear()
        self.unreadable_groups.clear()
        self.scan_offset = 0
        self.inspected = False
        self.active_seen = False
        self.transfers += 1
        for entry in self.unlocated:
            entry.recheck = False

    def retry_unlocated_terrain(self):
        self.inspected = False
        for entry in self.unlocated:
            if not entry.hostile and (
                entry.exhausted
                or (
                    self.transfers > entry.transfer
                    and (not entry.others or entry.missing_at == self.transfers)
                )
            ):
                entry.recheck = True

    def tracking_restarted(self):
        self.unreadable_groups.clear()
        self.pending = None
        self.scan_offset = 0
        self.active_failed = None
        self.current = None
        if self.needs_identity:
            # Subsequent "not tracked" controls now describe a different pin.
            self.displaced()
            self.interrupted = self.unlocated[-1]

    def mark_hazard(self):
        self.pending = None
        self.hostile = True
        if not self.needs_identity and self.interrupted is not None:
            # A tracking reset can already have displaced the current
            # unlocated failure before combat arrives.
            self.interrupted.hostile = True
            self.interrupted.recheck = False
        self.reset_hostile_trials()

    def verified_gather(self):
        self.unreadable_groups.clear()
        for entry in self.unlocated:
            if entry.hostile or (
                self.current is not None and self.matches_any(entry.others, *self.current)
            ):
                entry.verified_batches += 1

    def reset_hostile_trials(self):
        now = time.monotonic()
        for entry in self.unlocated:
            if entry.hostile:
                entry.last_trial, entry.verified_batches = now, 0

    def hostile_trial_reason(self, *, require_elapsed=False):
        entries = [entry for entry in self.unlocated if entry.hostile]
        if entries:
            if not require_elapsed and all(
                entry.verified_batches >= 2 for entry in entries
            ):
                return "换点后已核实两批库存净增"
            now = time.monotonic()
            if all(now - entry.last_trial >= 600 for entry in entries):
                return "未落图敌点已冷却十分钟"
        return None

    def displaced(self):
        self.unlocated.append(
            UnlocatedPoint(self.other_pins, self.failed_transfer, self.hostile)
        )
        self.other_pins = []
        self.needs_identity = False

    def located_failure(self, terrain, point):
        self.active_failed = (terrain, point)
        self.last_failure_site = self.active_failed
        self.failed.append(self.active_failed)
        self.other_pins = []
        self.needs_identity = False

    def proved_other(self, view, point):
        if not self.other_pins or not self.matches_any(self.other_pins, view, point):
            self.other_pins.append((view, point))

    @staticmethod
    def matches_any(anchors, view, point):
        for terrain, xy in anchors:
            pos = terrain.locate(xy, view)
            if pos is not None and hypot(pos[0] - point[0], pos[1] - point[1]) <= 8:
                return True
            if pos is None:
                backwards = view.locate(point, terrain)
                if (
                    backwards is not None
                    and hypot(backwards[0] - xy[0], backwards[1] - xy[1]) <= 8
                ):
                    return True
        return False

    def mark_failed(self, reason="地形受阻"):
        self.pending = None
        # A previous unlocated terrain failure restricted us to the pins that
        # happened to be inspected on that visit. Once a different, identified
        # pin yielded inventory, that old shortlist cannot describe a new wall.
        self.unlocated = [
            entry for entry in self.unlocated if entry.hostile or not entry.verified_batches
        ]
        if reason == "遇敌":
            self.reset_hostile_trials()
        if self.current is None and self.active_failed is not None:
            return
        self.interrupted = None
        if self.current is None:
            self.last_failure_site = None
            if not self.needs_identity:
                self.inspected = False
                self.active_seen = False
                self.other_pins = []
                self.needs_identity = True
                self.failed_transfer = self.transfers
                self.hostile = False
            self.hostile |= reason == "遇敌"
        else:
            self.failed.append(self.current)
            self.active_failed = self.current
            self.last_failure_site = self.current
            self.current = None

    def mark_handoff(self):
        self.pending = None
        self.unreadable_terrain.clear()
        self.unreadable_groups.clear()
        self.scan_offset = 0
        self.current = None
        self.interrupted = None
        self.active_failed = None
        self.last_failure_site = None
        if self.needs_identity:
            self.displaced()
        self.needs_identity = False
        self.hostile = False

    def exclusions(self, view):
        locations = []
        for terrain, point in self.failed:
            xy = terrain.locate(point, view)
            if xy is None:
                return None
            locations.append(xy)
        return locations

    def terrain_deferred(self, anchor):
        now = time.monotonic()
        self.unreadable_terrain = [
            (site, until) for site, until in self.unreadable_terrain if until > now
        ]
        return bool(
            anchor
            and self.matches_any([site for site, _ in self.unreadable_terrain], *anchor)
        )

    def unreadable_at_player(self, view, player, point):
        # A pan moves the player and pins together. A different physical
        # viewpoint, zoom or gathered node is a reason to inspect again.
        if view.zoom is None:
            return False
        return any(
            terrain.zoom == view.zoom
            and self.matches_any([(terrain, previous_player)], view, player)
            and self.matches_any(((terrain, xy) for xy in points), view, point)
            for terrain, previous_player, points in self.unreadable_groups
        )

    def remember_unreadable(self, view, player, point):
        if view.zoom is None:
            return
        for terrain, previous_player, points in self.unreadable_groups:
            if terrain.zoom == view.zoom and self.matches_any(
                [(terrain, previous_player)], view, player
            ):
                projected = view.locate(point, terrain)
                if projected is not None:
                    points.append(projected[:2])
                    return
        self.unreadable_groups.append((view, player, [point]))
        # Keep every unreadable pin at the current position, bounded across
        # earlier independent viewpoints if the player moved without gathering.
        del self.unreadable_groups[:-6]

    def defer_terrain(self, pending):
        if not self.terrain_deferred(pending.anchor):
            self.unreadable_terrain.append((pending.anchor, time.monotonic() + 300))
        if self.pending is pending:
            self.pending = None
        self.scan_offset += 1

    def permits(self, terrain, point, anchor_locations, *, active_confirmed=False):
        for anchor, located in zip(self.failed, anchor_locations):
            original, pos = anchor
            if located is None:
                if active_confirmed and anchor is self.active_failed:
                    # The active point still has "取消追踪". Only a different
                    # specific pin can show "追踪"; the caller checks that
                    # detail and the changed world HUD before approaching.
                    continue
                if not self.transfers or not original.distinct_ground(
                    pos, terrain, point
                ):
                    return False
            elif hypot(point[0] - located[0], point[1] - located[1]) <= located[2]:
                return False
        return True

    def known_alternatives(self, terrain, points):
        visible = {(p.x, p.y) for p in points}
        available = visible.copy()
        if not available:
            return available
        for entry in self.unlocated.copy():
            if entry.exhausted and entry.recheck and not entry.hostile:
                # Last pass opened every locally authorised option and found
                # none usable. After a terrain cooldown, require a new named
                # tracking control and independently separated world marker.
                self.unlocated.remove(entry)
                self.rechecking = True
                continue
            proven = {
                point for point in visible if self.matches_any(entry.others, terrain, point)
            }
            if proven:
                entry.recheck = False
                entry.missing_at = None
            elif (
                entry.recheck and not entry.hostile and self.transfers > entry.transfer
            ):
                # The previous scan, cooldown and this new map all agree the
                # old alternatives are unavailable here. Actual movement still
                # requires a new named control and independently changed HUD.
                self.unlocated.remove(entry)
                self.rechecking = True
                continue
            elif self.transfers > entry.transfer:
                entry.missing_at = self.transfers
            available &= proven
        return available


def selected_pin(frame, x, y):
    tile = np.asarray(
        frame.crop((x - 86, y - 86, x + 87, y + 87)).convert("RGB"), dtype=np.int16
    )
    r, g, b = tile.transpose(2, 0, 1)
    ivory = (r > 179) & (g > 158) & (r - b > 18) & (r - b < 112)
    ys, xs = np.ogrid[-86:87, -86:87]
    d = np.hypot(xs, ys)
    for radius in (48, 50, 52, 71, 74, 77):
        ring = abs(d - radius) < 2
        if ivory[ring].mean() < 0.32:
            continue
        if all(
            ivory[ring & quadrant].mean() > 0.15
            for quadrant in (
                (xs > 0) & (ys > 0),
                (xs < 0) & (ys > 0),
                (xs > 0) & (ys < 0),
                (xs < 0) & (ys < 0),
            )
        ):
            return True
    return False


def tracked_banner(nav, frame, item):
    labels = nav.r.ocr.fields(frame, {"item": ((1010, 185, 1392, 242), False)})
    value = labels.get("item") if isinstance(labels, dict) else None
    if (
        isinstance(value, str)
        and re.fullmatch(re.escape(item) + r"追踪中[^\w\u3400-\u9fff]*", "".join(value.split()))
    ):
        return True
    # UI ornaments sit on both ends of this banner. Read just the centred
    # title, including a split item name and tracking status in reading order.
    words = nav.labels(frame, (1128, 181, 1323, 241))
    if not isinstance(words, Iterable):
        return False
    title = "".join(
        re.sub(r"[^\u3400-\u9fff·]", "", word)
        for word, _ in sorted(words, key=lambda entry: entry[1][0])
    )
    return title == item + "追踪中"


def large_pointer(frame, x, y):
    # A real clamped badge has an ivory disc and a projecting stem. Matching
    # just the flower also finds the details portrait and icons in fixed UI.
    tile = np.asarray(
        frame.crop((x - 67, y - 67, x + 68, y + 68)).convert("RGB"), dtype=np.int16
    )
    r, g, b = tile.transpose(2, 0, 1)
    paper = (r > 175) & (g > 157) & (b > 115) & (r - b > 5) & (r - b < 107)
    yy, xx = np.ogrid[-67:68, -67:68]
    ring = abs(np.hypot(xx, yy - 1) - 43) < 3
    return (
        paper[ring].mean() >= 0.75
        and paper[115:125, 62:73].mean() >= 0.65
        and max(paper[115:125, 42:52].mean(), paper[115:125, 82:92].mean()) < 0.5
    )


def map_centre_sample(frame):
    return np.asarray(
        frame.crop((1050, 505, 1510, 925)).convert("RGB").resize((46, 42)),
        dtype=np.int16,
    )


def recentered_pin(nav, frame, item, sprite, source, point):
    if large_pointer(frame, point.x, point.y):
        return None
    hits = sprite.matches(frame, (1190, 630, 1370, 810), (30, 34, 38), 4)
    pins = [
        (x, y)
        for _, x, y in hits
        if hypot(x - 1280, y - 720) <= 28 and _resource_pin(frame, x, y)
    ]
    if len(pins) != 1 or not tracked_banner(nav, frame, item):
        return None
    sample = map_centre_sample(frame)
    # Mere icon animation at the old map position cannot identify a destination.
    if (np.abs(sample - source).max(axis=2) > 18).mean() < 0.4:
        return None
    return pins[0], sample


def centred_anchor(detail, sprite):
    hits = sprite.matches(detail, (1180, 620, 1380, 820), (30, 34, 38, 58, 66, 72), 8)
    for x, y in [(x, y) for _, x, y in hits] + [(1280, 720)]:
        if hypot(x - 1280, y - 720) <= 40 and selected_pin(detail, x, y):
            terrain = MapTerrain(detail)
            if len(terrain.xy) >= 12:
                return terrain, (x, y)
    return None


@dataclass
class MapChoice:
    stacked: bool = False
    anchor: tuple | None = None
    pointer_source: np.ndarray | None = None
    destination: tuple | None = None
    row_index: int = 0
    row_count: int = 0
    menu_signature: tuple = ()
    menu_changed: bool = False
    dismissed_panel: bool = False
    require_centre: bool = False


def map_resource_points(field, sprite, frame):
    points = nearby_resources(frame, sprite)
    # Map controls and the player arrow can appear before the resource layer.
    # Give it time to populate without clicking or reopening the map.
    for delay in (0.28, 0.52):
        if points or map_player(frame) is None:
            break
        field.g.sleep(delay)
        frame = field.nav.go("map")
        points = nearby_resources(frame, sprite)
    return frame, points


def remember_tracked(field, item, sprite, history):
    """The enlarged tracking badge can be pinned to a screen edge. Read its map destination."""
    nav = field.nav
    history.inspected = True
    banner_confirmed = False
    actions = []
    frame = None
    visited = []
    surveyed = []
    for index in range(7 if history.hostile else 4):
        highlighted = []
        if frame is None:
            frame = nav.go("map")
        if not banner_confirmed and tracked_banner(nav, frame, item):
            banner_confirmed = history.active_seen = True
            for previous in surveyed:
                history.proved_other(*previous)
            surveyed.clear()
        if index == 0:
            # Ordinary icons were 30–38px in the map capture, the active portrait 66px.
            hits = sprite.matches(frame, (20, 26, 2540, 1420), (58, 66, 72), 4)
            hits = [hit for hit in hits if large_pointer(frame, hit[1], hit[2])]
            point = MapResource(hits[0][1], hits[0][2], 0) if len(hits) == 1 else None
        else:
            frame, points = map_resource_points(field, sprite, frame)
            if index == 1 and banner_confirmed:
                highlighted = active_pin_candidates(frame, sprite)
                points = highlighted + points
            player = map_player(frame)
            if player is None:
                break
            point = next(
                (
                    p
                    for p in points
                    if all(
                        hypot(p.x - player[0] - x, p.y - player[1] - y) > 18
                        for x, y in visited
                    )
                ),
                None,
            )
            if point is not None:
                visited.append((point.x - player[0], point.y - player[1]))
        if point is None:
            if index == 0:
                continue
            break
        group = MapChoice(require_centre=point in highlighted)
        if not index and banner_confirmed:
            group.pointer_source = map_centre_sample(frame)
        for action, choice in pin_details(
            field, item, sprite, point, frame, choice=group
        ):
            row = f"#{choice.row_index + 1}" if choice.stacked else ""
            actions.append(f"({point.x},{point.y}){row}={action or '未读清'}")
            if choice.destination and action in {"追踪", "取消追踪"}:
                target, xy = choice.destination
                if not choice.stacked or (
                    choice.anchor and history.matches_any([choice.anchor], target, xy)
                ):
                    history.located_failure(target, xy)
                    field.log(
                        f"{item} 屏边原标定位至地图中心 {xy}，详情复核「{item} / {action}」，已记录该处。",
                        flush=True,
                    )
                    nav.go("world")
                    return True
            if action not in {"追踪", "取消追踪"}:
                continue
            if choice.stacked or group.require_centre:
                anchor = choice.anchor
            elif index:
                terrain = MapTerrain(frame)
                anchor = (
                    (terrain, (point.x, point.y)) if len(terrain.xy) >= 12 else None
                )
            elif action == "取消追踪":
                detail, _ = nav.wait({"resource_details"})
                anchor = (
                    centred_anchor(detail, sprite)
                    if resource_details(nav, detail) == (item, action)
                    else None
                )
            else:
                anchor = None
            if action == "取消追踪":
                history.active_seen = True
                if anchor:
                    history.located_failure(*anchor)
                    nav.go("world")
                    return True
            elif anchor:
                if banner_confirmed:
                    history.proved_other(*anchor)
                else:
                    surveyed.append(anchor)
        if not group.dismissed_panel and getattr(field.g, "uses_background_touch", False) is not True:
            nav.go("world")
        frame = None
    nav.go("world")
    field.log(
        f"{item} 未定位旧点中心，地图追踪栏{'已核实' if banner_confirmed else '未读清'}，"
        f"点位详情 {'、'.join(actions) or '无同名候选'}，已记下 {len(history.other_pins)} 个可区别的点。",
        flush=True,
    )
    return False


def resource_details(nav, frame, *, map_confirmed=False):
    paper = np.asarray(frame.crop((2350, 950, 2430, 1010)))
    button = np.asarray(frame.crop((2000, 1320, 2070, 1347)))
    if np.median(paper) < 195 or np.median(button) >= 95:
        return None
    if not map_confirmed and not adventure_map(nav, frame):
        from .map_place import map_place_panel

        if not map_place_panel(nav, frame):
            return None
    labels = nav.r.ocr.fields(
        frame,
        {
            "item": ((2010, 50, 2460, 140), False),
            "action": ((2105, 1290, 2360, 1372), True),
        },
    )
    name, action = labels["item"], labels["action"]
    if not re.fullmatch(r"[\u4e00-\u9fff·]{2,16}", name):
        words = list(nav.labels(frame, (2010, 50, 2460, 140)))
        name = words[0][0].strip("，,《[「'") if len(words) == 1 else ""
    if action not in {"追踪", "取消追踪"}:
        words = list(nav.labels(frame, (2105, 1290, 2360, 1372)))
        action = words[0][0] if len(words) == 1 else ""
    if not re.fullmatch(r"[\u4e00-\u9fff·]{2,16}", name) or name.endswith(
        ("星脉节点", "简易节点")
    ):
        return None
    if action not in {"追踪", "取消追踪"}:
        return None
    return name, action


def matching_row(nav, frame, item, sprite, *, log=None, choice=None):
    menu = overlap_rows(frame, nav, item=item)
    rows = [r.xy for r in menu if r.kind == "resource" and r.label == item]
    index = choice.row_index if choice is not None else 0
    if choice is not None:
        signature = tuple((r.kind, r.label) for r in menu)
        choice.menu_changed = bool(
            index and choice.menu_signature and signature != choice.menu_signature
        )
        if choice.menu_changed:
            return None
        choice.menu_signature = signature
        choice.row_count = len(rows)
        choice.stacked = len(rows) > 1
    if index >= len(rows):
        return None
    if len(rows) > 1 and log:
        log(
            f"地图叠点菜单有 {len(rows)} 个同名「{item}」，核实第 {index + 1}/{len(rows)} 行 {rows[index]} 的详情。",
            flush=True,
        )
    return rows[index]


def pin_action(field, item, sprite, point, *, choice=None):
    nav, game = field.nav, field.g
    nav.click(point.x, point.y)
    game.sleep(0.45)
    row_chosen = False
    unreadable = 0
    centred = None
    last_detail = None
    pointer = choice is not None and choice.pointer_source is not None
    remaining = 8 if pointer else 6
    while remaining:
        remaining -= 1
        frame, scene = nav.wait(
            {
                "map",
                "map_overlap",
                "resource_details",
                "waypoint_details",
                "map_pin_editor",
                "map_place_details",
            }
        )
        if scene in {"map_pin_editor", "map_place_details"}:
            nav.dismiss_pin_selection(scene)
            if choice is not None:
                choice.dismissed_panel = True
            return None
        if scene == "resource_details":
            if choice is not None and choice.row_index and not row_chosen:
                # The re-opened map pin did not reproduce the original list.
                choice.menu_changed = True
                return None
            details = resource_details(nav, frame)
            centred_detail = choice is not None and (
                choice.require_centre or choice.stacked
            )
            if details is None and centred_detail:
                last_detail = None
                game.sleep(0.16)
                continue
            if details and details[0] == item:
                if centred_detail:
                    anchor = centred_anchor(frame, sprite)
                    if (
                        anchor is None
                        or last_detail is None
                        or last_detail[0] != details
                        or not PointHistory.matches_any([last_detail[1]], *anchor)
                    ):
                        last_detail = (details, anchor) if anchor else None
                        game.sleep(0.16)
                        continue
                    choice.anchor = anchor
                elif details[1] == "追踪" and resource_details(nav, game.frame()) != details:
                    # The footer may still show the preceding row during a pan.
                    game.sleep(0.16)
                    continue
                return details[1]
            if details and details[0] != item:
                # Other places can have the same tracking footer as a resource.
                # The selected title must match the actual target, even in a stack.
                nav.press("ESC")
                nav.wait({"map", "map_overlap"})
                if choice is not None:
                    choice.dismissed_panel = True
            return None
        if scene == "waypoint_details":
            break
        if scene == "map" and pointer and choice.destination is None:
            result = recentered_pin(
                nav, frame, item, sprite, choice.pointer_source, point
            )
            if result is not None and centred is not None:
                xy, sample = result
                prev, old = centred
                if (
                    hypot(xy[0] - prev[0], xy[1] - prev[1]) <= 4
                    and np.abs(sample - old).mean() < 7
                ):
                    terrain = MapTerrain(frame)
                    if len(terrain.xy) >= 12:
                        choice.destination = terrain, xy
                        nav.click(*xy)
                        game.sleep(0.3)
                        continue
            centred = result
        if scene == "map_overlap" and not row_chosen:
            row = matching_row(nav, frame, item, sprite, log=field.log, choice=choice)
            if row:
                nav.click(*row)
                row_chosen = True
                # Opening the menu and panning to a row's selected pin are
                # separate transitions. Allow two stable detail observations
                # even when the menu first appeared at the end of its wait.
                remaining = 6
            else:
                unreadable += 1
                if unreadable >= 2:
                    break
        game.sleep(0.22)
    if row_chosen and choice is not None and choice.stacked:
        field.log(
            f"{item} 叠点第 {choice.row_index + 1} 行已点选，尚未核实名称、追踪状态和选中位置，最后画面 {scene}。",
            flush=True,
        )
    if scene == "map_overlap":
        nav.press("ESC")
        nav.wait({"map", "world"})
    return None


def relocate_menu_pin(origin, point, frame, sprite):
    """Open the original group on its actual terrain, even after the map pans."""
    location = origin.locate(point, MapTerrain(frame))
    if location is None:
        return None
    x, y = (round(v) for v in location[:2])
    if not (45 <= x <= frame.width - 45 and 50 <= y <= frame.height - 50):
        return None
    hits = sprite.matches(frame, (x - 38, y - 38, x + 38, y + 38), (30, 34, 38), 5)
    pins = {
        (px, py)
        for _, px, py in hits
        if hypot(px - x, py - y) <= 8 and _resource_pin(frame, px, py)
    }
    if len(pins) == 1:
        px, py = pins.pop()
        return MapResource(px, py, 0)
    return None


def pin_details(field, item, sprite, point, frame, *, choice=None):
    """Yield each verified same-name detail, leaving it open for the caller."""
    first = choice if choice is not None else MapChoice()
    yield pin_action(field, item, sprite, point, choice=first), first
    if not first.stacked or first.dismissed_panel:
        return
    origin = first.destination
    if origin is None:
        if first.pointer_source is not None:
            field.log(f"{item} 屏边指针未落图，无法定位原叠点菜单。", flush=True)
            return
        origin = MapTerrain(frame), (point.x, point.y)
    for index in range(1, first.row_count):
        reopened = field.nav.go("map")
        current = relocate_menu_pin(*origin, reopened, sprite)
        # The terrain and controls can reappear before this group's icons.
        # Register each fresh view against the original overview; never reuse
        # screen coordinates from the last menu or its centred detail.
        for delay in (0.28, 0.52):
            if current is not None:
                break
            field.g.sleep(delay)
            reopened = field.nav.go("map")
            current = relocate_menu_pin(*origin, reopened, sprite)
        if current is None:
            field.log(
                f"{item} 详情回中后未重新定位到原叠点 {origin[1]}，余下同名行无法核实。",
                flush=True,
            )
            return
        row = MapChoice(
            row_index=index,
            menu_signature=first.menu_signature,
            destination=first.destination,
            require_centre=first.require_centre,
        )
        action = pin_action(field, item, sprite, current, choice=row)
        if row.dismissed_panel:
            first.dismissed_panel = True
            yield action, row
            return
        if row.menu_changed:
            field.log(f"{item} 重开的菜单与原叠点不一致，停止检查该组。", flush=True)
            return
        yield action, row


def leave_panned_map(field, item, frame):
    if map_player(frame, edge_pointer=True) is None:
        return False
    field.nav.go("world")
    field.log(f"{item} 地图仅显示屏边玩家指向，重新打开地图定位角色。", flush=True)
    return True


def choose_nearer(field, item, sprite, old_metres):
    nav, game = field.nav, field.g
    frame = nav.go("map")
    points = nearby_resources(frame, sprite)
    if not points and leave_panned_map(field, item, frame):
        frame = nav.go("map")
        points = nearby_resources(frame, sprite)
    if not points:
        nav.go("world")
        field.log(f"地图未定位到玩家附近的 {item}，沿用当前追踪。", flush=True)
        return False
    point = points[0]
    missed = []
    action = None
    for attempt in range(3):
        choice = MapChoice()
        already_tracked = False
        for observed, row in pin_details(
            field, item, sprite, point, frame, choice=choice
        ):
            if observed == "追踪":
                action = observed
                break
            if observed == "取消追踪":
                already_tracked = True
            if row.dismissed_panel:
                break
        if action or not choice.dismissed_panel:
            if not action and already_tracked:
                action = "取消追踪"
            break
        if attempt == 2:
            break
        player = map_player(frame)
        if player is None:
            break
        missed.append((point.x - player[0], point.y - player[1]))
        frame = nav.go("map")
        player = map_player(frame)
        if player is None:
            break
        # Closing a panel can recenter the map. Compare positions relative
        # to the player so the old screen coordinates cannot select a stale pin.
        point = next(
            (
                p
                for p in nearby_resources(frame, sprite)
                if all(
                    hypot(p.x - player[0] - x, p.y - player[1] - y) > 18
                    for x, y in missed
                )
            ),
            None,
        )
        if point is None:
            break
    if action == "追踪":
        nav.click(2232, 1335)
        game.sleep(0.5)
    nav.go("world")
    if action == "取消追踪":
        field.log(f"地图确认当前点已在追踪 {item}，保留原点。", flush=True)
        return False
    if action != "追踪":
        field.log(f"未核对到 {item} 的具体点位，沿用当前追踪。", flush=True)
        return False
    new_metres = field.stationary_distance(sprite)
    if new_metres is not None and new_metres < old_metres - 2:
        field.log(
            f"传送后重选附近的 {item}，原地核实距离 {old_metres} → {new_metres} 米。",
            flush=True,
        )
        return True
    field.log(
        f"未确认 {item} 距离缩短（原 {old_metres} 米，当前 {new_metres} 米），继续当前追踪。",
        flush=True,
    )
    return False


def separated_target(
    old, new, strict, leaving_interaction, *, max_metres=NEAR_TARGET_METRES
):
    if old is None or new is None or new.metres is None or new.metres > max_metres:
        return False
    bearing = hypot(old.x - new.x, old.y - new.y)
    shorter = old.metres - new.metres if old.metres is not None else 0
    if leaving_interaction and old.metres is not None and old.metres <= 6:
        if new.metres - old.metres >= 15:
            return True
    if strict:
        return bearing >= 180 or shorter >= 25 or (bearing >= 80 and shorter >= 12)
    return bearing >= 100 or shorter >= 15


def confirmed_farther_marker(field, sprite, old, current, *, earlier=None):
    """Check a farther HUD distance after verifying the exact active terrain pin."""
    if (
        old is None or old.metres is None or current is None or current.metres is None
        or not old.metres + 15 <= current.metres <= NEAR_TARGET_METRES
    ):
        return False
    if earlier and earlier.metres is not None and abs(earlier.metres - current.metres) <= 3:
        return True
    confirmation = field.stationary_marker(sprite)
    return bool(confirmation and confirmation.metres is not None
                and abs(confirmation.metres - current.metres) <= 3)


def terrain_fallback_allowed(history, anchor):
    return bool(
        history
        and (history.failed or history.unlocated)
        and not history.needs_identity
        and not history.rechecking
        and not history.hostile
        and not any(p.hostile for p in history.unlocated)
        and permitted_detail(history, anchor, active_confirmed=False)
    )


def terrain_probe_allowed(history, anchor):
    # An older geographical failure cannot stand in for the blocked origin
    # of this attempt, even if it supplied a read-only list of alternatives.
    return bool(history.last_failure_site and terrain_fallback_allowed(history, anchor))


def distant_detail(field, item, sprite, history, pending):
    nav = field.nav
    frame = nav.go("map")
    player = map_player(frame)
    if player is None and leave_panned_map(field, item, frame):
        frame = nav.go("map")
        player = map_player(frame)
    terrain = MapTerrain(frame)
    if player is None or not history.matches_any([pending.player], terrain, player):
        return None, None
    origin, pos = pending.overview
    xy = origin.locate(pos, terrain)
    pins = [
        p
        for p in nearby_resources(frame, sprite)
        if xy is not None and hypot(p.x - xy[0], p.y - xy[1]) <= 8
    ]
    group = MapChoice()
    if not pins and tracked_banner(nav, frame, item):
        # The gold pulse can obscure a currently tracked pin's portrait.
        # Its own detail centre still has to match the recorded geography.
        exact = pending.anchor[0].locate(pending.anchor[1], terrain)
        if exact is not None:
            pins = [
                p
                for p in active_pin_candidates(frame, sprite)
                if hypot(p.x - exact[0], p.y - exact[1]) <= 8
            ]
            group.require_centre = True
    if len(pins) != 1:
        return None, None
    point = pins[0]
    for action, choice in pin_details(field, item, sprite, point, frame, choice=group):
        site = (
            choice.anchor
            if choice.stacked or group.require_centre
            else (terrain, (point.x, point.y))
        )
        if (
            action in {"取消追踪", "追踪"}
            and site
            and history.matches_any([pending.anchor], *site)
            and terrain_fallback_allowed(history, site)
        ):
            return action, site
    return None, None


def tracked_terrain_site(field, item, sprite, history, pending):
    """Only an already tracked row can release movement. Never toggle it off."""
    nav = field.nav
    for attempt in range(2):
        matched, site = distant_detail(field, item, sprite, history, pending)
        if matched == "取消追踪":
            history.pending = pending
            nav.go("world")
            return site
        if matched != "追踪" or attempt:
            break
        history.pending = pending
        nav.click(2232, 1335)
        field.g.sleep(0.5)
        nav.go("world")
    nav.go("world")
    field.log(
        f"{item} 未能复核地图点 {pending.anchor[1]} 已选中，详情为「{matched or '未核实'}」。",
        flush=True,
    )
    return None


def finish_distant_terrain(field, item, sprite, history, distant, unmeasured=()):
    """Resolve missing ranges at rest, prefer the nearest measured site, then probe."""
    active = site = None
    camera_used = False

    def select(pending):
        nonlocal active, site
        if pending is not active:
            site = tracked_terrain_site(field, item, sprite, history, pending)
            active = pending if site else None
        return site

    def accept(marker):
        history.current = site
        history.pending = None
        history.scan_offset = 0
        field.log(
            f"{item} 已复核同材料地图点 {site[1]} 正在追踪，世界标记 {marker.metres} 米，继续接近。",
            flush=True,
        )
        return True

    def read_terrain(*, advance=False):
        nonlocal camera_used
        if not camera_used:
            # Keep a later cooldown from comparing a post-turn bearing with
            # any baseline from this scan, even when the current probe fails.
            for selection in unmeasured:
                selection.old_marker = None
            for _, selection in distant:
                selection.old_marker = None
            camera_used = True
        if advance:
            return field.terrain_marker(sprite, advance=True)
        return field.terrain_marker(sprite)

    portraits = []
    visited = []
    for pending in unmeasured:
        if history.matches_any(visited, *pending.anchor):
            continue
        visited.append(pending.anchor)
        if not select(pending):
            history.defer_terrain(pending)
            continue
        marker = read_terrain()
        if marker is None:
            history.defer_terrain(pending)
            field.log(
                f"{item} 地图点 {pending.anchor[1]} 已追踪，世界肖像持续不稳，五分钟内优先查其他点。",
                flush=True,
            )
        elif marker.metres is None:
            portraits.append(pending)
        elif marker.metres <= NEAR_TARGET_METRES:
            return accept(marker)
        else:
            distant.append((marker.metres, pending))

    visited.clear()
    for distance, pending in sorted(distant, key=lambda pair: pair[0]):
        if history.matches_any(visited, *pending.anchor) or not select(pending):
            continue
        visited.append(pending.anchor)
        marker = field.stationary_marker(sprite)
        if marker and marker.metres is not None and abs(marker.metres - distance) <= 4:
            return accept(marker)
        if marker is None and terrain_probe_allowed(history, pending.anchor):
            marker = read_terrain()
            if marker and marker.metres is None:
                portraits.append(pending)
            elif marker and abs(marker.metres - distance) <= 4:
                return accept(marker)
        field.log(
            f"{item} 地图点 {pending.anchor[1]} 的世界距离未能复核到 {distance} 米。",
            flush=True,
        )

    # Only the verified location is used from this point on. A camera turn
    # invalidates screen-bearing comparisons; a stride also changes position.
    probes = 0
    for pending in portraits:
        if probes >= 2:
            break
        if history.terrain_deferred(pending.anchor) or not select(pending):
            continue
        probes += 1
        marker = read_terrain(advance=True)
        if marker and marker.metres is not None:
            return accept(marker)
        history.defer_terrain(pending)
        field.log(
            f"{item} 地图异点 {pending.anchor[1]} 经有限探距仍无稳定数字，五分钟内优先查其他点。",
            flush=True,
        )
        # A stride can move the player. Reopen the next exact site and
        # recheck player/terrain registration before authorising another probe.
        active = site = None
    return False


def confirm_pending_selection(
    field,
    item,
    sprite,
    history,
    terrain,
    player,
    anchor,
    active_confirmed,
    *,
    distant=None,
    unmeasured=None,
):
    pending = history.pending
    if (
        not pending
        or not anchor
        or not history.matches_any([pending.anchor], *anchor)
        or not history.matches_any([pending.player], terrain, player)
        or not permitted_detail(
            history, anchor, active_confirmed, allow_old_hostile=pending.trial
        )
    ):
        return None
    # The previous click selected this exact pin. Read the opened row a second
    # time before returning to the world, without pressing the tracking control.
    detail, _ = field.nav.wait({"resource_details"})
    if resource_details(field.nav, detail) != (item, "取消追踪"):
        return None
    field.nav.go("world")
    new = field.stationary_marker(sprite)
    if (
        (
            new is None
            or new.metres is None
            or (pending.old_marker is None and new.metres <= NEAR_TARGET_METRES)
        )
        and unmeasured is not None
        and pending.overview
        and not pending.trial
        and terrain_probe_allowed(history, anchor)
    ):
        unmeasured.append(pending)
        return False
    changed = separated_target(
        pending.old_marker,
        new,
        pending.strict,
        pending.leaving_interaction,
        max_metres=TRIAL_MAX_METRES if pending.trial else NEAR_TARGET_METRES,
    )
    if (
        not changed and distant is not None and pending.overview and not pending.trial
        and terrain_fallback_allowed(history, anchor)
    ):
        changed = confirmed_farther_marker(field, sprite, pending.old_marker, new)
    if not changed:
        if (
            distant is not None
            and not pending.trial
            and pending.overview
            and new
            and new.metres is not None
            and new.metres > NEAR_TARGET_METRES
            and terrain_fallback_allowed(history, anchor)
        ):
            distant.append((new.metres, pending))
            field.log(
                f"{item} 上次选择的地形异点仍在追踪，实测 {new.metres} 米，先查近点。",
                flush=True,
            )
            return False
        field.log(f"{item} 上次点选的地图点仍在追踪，世界标记尚未核实。", flush=True)
        return False
    history.current = anchor
    history.pending = None
    history.scan_offset = 0
    history.rechecking = False
    field.log(
        f"{item} 已复核上次点选的同一地图点，世界标记 {new.metres} 米。", flush=True
    )
    return True


def mounted_pin_order(frame, points):
    """Promote nearby pins on the current flight heading without discarding other candidates."""
    if len(points) < 2:
        return points
    zoom = zoom_knob(frame)
    step = next((px for knob, px in MOUNTED_DASH_PIXELS.items()
                 if zoom is not None and abs(zoom - knob) <= 2), None)
    if step is None:
        return points
    arrow = player_arrow(frame)
    if arrow is None:
        return points
    (x, y), (ux, uy) = arrow

    def corridor(point):
        # The map pin's geographic tip sits below the item portrait centre.
        dx, dy = point.x - x, point.y + 28 - y
        along = dx * ux + dy * uy
        lateral = abs(dx * uy - dy * ux)
        if 0 < along <= MAX_DASHES_PER_POINT * step:
            # One or two pin radii of lateral uncertainty. Preserve the incoming
            # distance order for comparable pins and for every unpromoted pin.
            if lateral <= 20:
                return 0
            if lateral <= 40:
                return 1
        return 2

    return sorted(points, key=corridor)


def choose_alternative(
    field, item, sprite, *, history=None, reason="遇敌", leaving_interaction=False,
    check_mounted_heading=False,
):
    """Select a verified nearby replacement before resuming movement."""
    old = field.stationary_marker(sprite, require_distance=False)
    if old is None:
        if not (
            reason == "地形受阻"
            and history is not None
            and history.last_failure_site
            and not history.needs_identity
            and not history.hostile
            and not history.rechecking
            and not any(p.hostile for p in history.unlocated)
        ):
            field.log(f"{item} 换点前未见稳定的原追踪标记。", flush=True)
            return False
        field.log(
            f"{item} 原世界标记未读清，按已记录的受阻点地形查其他地图点，重新核对实际追踪状态。",
            flush=True,
        )
    mounted = check_mounted_heading and field.flying(field.g.frame())
    if history is not None and history.needs_identity and not history.inspected:
        remember_tracked(field, item, sprite, history)
    unlocated_active = history is not None and history.needs_identity
    require_separation = unlocated_active or bool(history and history.rechecking)
    if unlocated_active and not history.active_seen:
        field.log(
            f"{item} 原点未落图，缺少同名追踪栏或「取消追踪」详情，保留旧点。",
            flush=True,
        )
        return False
    seen = []
    requested_details = []
    distant = [] if reason == "地形受阻" and history is not None else None
    unmeasured = [] if distant is not None else None
    saw_named = False
    reopened_for_player = False
    nav = field.nav
    stopped = "已查过六个候选"
    for _ in range(6):
        frame = nav.go("map")
        player = map_player(frame)
        if player is None:
            if not reopened_for_player and leave_panned_map(field, item, frame):
                reopened_for_player = True
                seen.clear()
                continue
            stopped = "地图玩家箭头未能唯一定位"
            break
        settled, points = map_resource_points(field, sprite, frame)
        if settled is not frame:
            frame = settled
            player = map_player(frame)
            if player is None:
                stopped = "资源图层刷新后玩家箭头未能唯一定位"
                break
        if mounted:
            points = mounted_pin_order(frame, points)
        count = len(points)
        inspection_only = set()
        centre_probes = set()
        trial_reason = None
        limited_by_identity = False
        if history is not None:
            terrain = MapTerrain(frame)
            if terrain.descriptors is None or len(terrain.xy) < 12:
                stopped = "地图地标不足以区分候选"
                break
            positions = [
                original.locate(pos, terrain) for original, pos in history.failed
            ]
            active_confirmed = any(
                anchor is history.active_failed and pos is None
                for anchor, pos in zip(history.failed, positions)
            ) and tracked_banner(nav, frame, item)
            require_separation |= active_confirmed
            visible = points
            points = [
                p
                for p in points
                if history.permits(
                    terrain, (p.x, p.y), positions, active_confirmed=active_confirmed
                )
            ]
            available = history.known_alternatives(terrain, points)
            geographically_safe = points
            points = [p for p in geographically_safe if (p.x, p.y) in available]
            limited_by_identity = len(points) < len(geographically_safe)
            require_separation |= history.rechecking
            if limited_by_identity:
                trial_reason = history.hostile_trial_reason(
                    require_elapsed=reason == "遇敌"
                )
            if not points and limited_by_identity:
                start = history.scan_offset % len(geographically_safe)
                candidates = geographically_safe[start:] + geographically_safe[:start]
                if all(not entry.hostile for entry in history.unlocated):
                    # Read two controls before declaring a terrain whitelist exhausted.
                    points = candidates[:2]
                    inspection_only.update(points)
                elif (
                    trial_reason
                    or (history.pending and history.pending.trial)
                    or all(entry.others for entry in history.unlocated)
                ):
                    # The overview may show only a group icon. Inspect the selected
                    # pin's own centre against the known non-hostile alternatives.
                    points = candidates[:6]
                    centre_probes.update(points)
                    require_separation = True
            elif points and history.scan_offset:
                # The six-detail cap applies to a pass, not to the entire
                # route. Vary inspection order only; all identity checks remain.
                start = history.scan_offset % len(points)
                points = points[start:] + points[:start]
            if trial_reason:
                # Try known-safe points first. An active or unreadable one need
                # not hide every other named row once the old warning has aged.
                others = [p for p in geographically_safe if p not in points]
                if others:
                    start = history.scan_offset % len(others)
                    extra = (others[start:] + others[:start])[:6]
                    points.extend(extra)
                    centre_probes.update(extra)
            # A click on the old location may open a list that also contains
            # other named pins. Inspect such a group after direct alternatives.
            # Its bare map coordinate must never authorize a tracking change.
            for candidate in visible:
                if candidate not in points and any(
                    pos and hypot(candidate.x - pos[0], candidate.y - pos[1]) <= pos[2]
                    for pos in positions
                ):
                    inspection_only.add(candidate)
                    points.append(candidate)
            if history.pending:
                original, xy = history.pending.anchor
                pos = original.locate(xy, terrain)
                if pos is not None:
                    prior = next(
                        (p for p in visible if hypot(p.x - pos[0], p.y - pos[1]) <= 8),
                        None,
                    )
                    if prior is not None:
                        if prior in points:
                            points.remove(prior)
                        else:
                            inspection_only.add(prior)
                        points.insert(0, prior)
            if history.unreadable_groups:
                points = [
                    p for p in points
                    if not history.unreadable_at_player(terrain, player, (p.x, p.y))
                ]
            if not points and count:
                stopped = (
                    f"{count} 个同名图标均在失败区或尚无异点凭据，旧地图已对齐 "
                    f"{sum(k is not None for k in positions)}/{len(positions)}，"
                    f"未落图历史 {len(history.unlocated)}，所在星脉「{history.station or '未记录'}」"
                )
                break
        point = next(
            (
                p
                for p in points
                if all(
                    hypot(p.x - player[0] - x, p.y - player[1] - y) > 18
                    for x, y in seen
                )
            ),
            None,
        )
        if point is None:
            if history and saw_named and limited_by_identity:
                for entry in history.unlocated:
                    if not entry.hostile:
                        entry.exhausted = True
            stopped = f"可见 {count} 个同名点，本轮实际核对 {len(seen)} 个候选，余下受原点身份或失败位置限制"
            break
        seen.append((point.x - player[0], point.y - player[1]))
        group = MapChoice(require_centre=point in centre_probes)
        trial = False
        group_named = False
        rows_checked = 0
        for action, choice in pin_details(
            field, item, sprite, point, frame, choice=group
        ):
            anchor = choice.anchor
            rows_checked += 1
            group_named |= action in {"取消追踪", "追踪"}
            saw_named |= group_named
            if history is not None and not choice.stacked and not group.require_centre:
                anchor = terrain, (point.x, point.y)
            if distant is not None and history.terrain_deferred(anchor):
                continue
            if action != "追踪":
                if action == "取消追踪" and history is not None:
                    if unlocated_active and anchor:
                        # We found the still-tracked failure while examining
                        # another named detail. Its centre is now identifiable.
                        history.located_failure(*anchor)
                        unlocated_active = False
                    confirmed = confirm_pending_selection(
                        field,
                        item,
                        sprite,
                        history,
                        terrain,
                        player,
                        anchor,
                        active_confirmed,
                        distant=distant,
                        unmeasured=unmeasured,
                    )
                    if confirmed is True:
                        return True
                    if confirmed is False:
                        if distant is not None and not (
                            history.pending and history.pending.trial
                        ):
                            continue
                        break
                field.log(
                    f"{item} 地图候选 ({point.x},{point.y}) 的详情为「{action or '未核实'}」。",
                    flush=True,
                )
                continue
            if point in inspection_only and not choice.stacked:
                field.log(
                    f"{item} ({point.x},{point.y}) 是同名图标，位置仍与旧点冲突，未点击追踪。",
                    flush=True,
                )
                continue
            if (choice.stacked or group.require_centre) and history is not None:
                if not permitted_detail(history, anchor, active_confirmed):
                    if (
                        trial_reason
                        and group.require_centre
                        and permitted_detail(
                            history, anchor, active_confirmed, allow_old_hostile=True
                        )
                    ):
                        trial = True
                        require_separation = True
                    else:
                        field.log(
                            f"{item} 地图候选 ({point.x},{point.y}) 的具名详情中心未能排除原点。",
                            flush=True,
                        )
                        continue
            if anchor and PointHistory.matches_any(requested_details, *anchor):
                field.log(f"{item} 此行与本轮已请求的点位相同，保留现有追踪。", flush=True)
                continue
            if unlocated_active:
                if anchor:
                    history.proved_other(*anchor)
                history.displaced()
                unlocated_active = False
            if history is not None:
                history.active_failed = None
                active_confirmed = False
                if trial:
                    history.reset_hostile_trials()
                    history.scan_offset += len(seen)
                    field.log(
                        f"{item} {trial_reason}，原地试选一个已双帧核实的近点，世界标记明显改变且不超过{TRIAL_MAX_METRES}米才接近。",
                        flush=True,
                    )
            nav.click(2232, 1335)
            if anchor:
                requested_details.append(anchor)
            field.log(f"{item} 已点击地图点 ({point.x},{point.y}) 详情中的「追踪」，正在核对。", flush=True)
            if history is not None and anchor:
                history.pending = PendingSelection(
                    anchor,
                    (terrain, player),
                    old,
                    require_separation,
                    leaving_interaction,
                    trial=trial,
                    overview=(terrain, (point.x, point.y))
                    if distant is not None
                    and not trial
                    and terrain_fallback_allowed(history, anchor)
                    else None,
                )
            field.g.sleep(0.5)
            nav.go("world")
            new = field.stationary_marker(sprite)
            if new is None or new.metres is None:
                field.log(
                    f"{item} 候选详情已确认，换点后世界距离未连续读清。", flush=True
                )
                if unmeasured is not None and not trial:
                    if (
                        history.pending
                        and history.pending.overview
                        and terrain_probe_allowed(history, anchor)
                    ):
                        unmeasured.append(history.pending)
                    continue
                return False
            if separated_target(
                old,
                new,
                require_separation,
                leaving_interaction,
                max_metres=TRIAL_MAX_METRES if trial else NEAR_TARGET_METRES,
            ):
                if history is not None:
                    history.current = anchor
                    history.pending = None
                    history.scan_offset = 0
                    history.rechecking = False
                field.log(
                    f"已更换 {item} {reason}点，世界标记核实于 {new.metres} 米。",
                    flush=True,
                )
                return True
            pending = history.pending if history is not None else None
            if (
                pending and pending.overview and not trial
                and old is not None and new.metres <= NEAR_TARGET_METRES
            ):
                # An unchanged HUD can be a missed click. Reopen the exact pin.
                # tracked_terrain_site retries once only if it still says 追踪.
                site = tracked_terrain_site(field, item, sprite, history, pending)
                checked = field.stationary_marker(sprite) if site else None
                changed = separated_target(
                    old, checked, require_separation, leaving_interaction
                ) or confirmed_farther_marker(field, sprite, old, checked, earlier=new)
                if changed:
                    history.current, history.pending = site, None
                    history.scan_offset = 0
                    history.rechecking = False
                    field.log(
                        f"{item} 已复核所选点详情「取消追踪」，原地距离 {old.metres} → {checked.metres} 米。",
                        flush=True,
                    )
                    return True
            if trial:
                field.log(
                    f"{item} 本次试选的世界标记为 {new.metres} 米，未满足近点距离和分离条件，保留敌点记录。",
                    flush=True,
                )
                return False
            if (
                old is None
                and unmeasured is not None
                and history.pending
                and history.pending.overview
                and terrain_probe_allowed(history, anchor)
                and new.metres <= NEAR_TARGET_METRES
            ):
                unmeasured.append(history.pending)
                continue
            if (
                distant is not None
                and history.pending
                and history.pending.overview
                and new.metres > NEAR_TARGET_METRES
            ):
                distant.append((new.metres, history.pending))
                field.log(
                    f"{item} 地图已核实另一处同材料点，原地 {new.metres} 米，继续优先查近点。",
                    flush=True,
                )
                continue
            stopped = f"近点位置未证实改变（原 {getattr(old, 'metres', None)} 米，新 {new.metres} 米）"
        if history is not None and not group_named and (
            not group.stacked or rows_checked == group.row_count
        ):
            history.remember_unreadable(terrain, player, (point.x, point.y))
        # The next pass requests the map and can close a detail panel itself.
        # Do not close the entire map and reopen it between read-only inspections.
        if not group.dismissed_panel and getattr(field.g, "uses_background_touch", False) is not True:
            nav.go("world")
    if history is not None and len(seen) >= 6:
        history.scan_offset += len(seen)
    if (distant or unmeasured) and finish_distant_terrain(
        field, item, sprite, history, distant, unmeasured
    ):
        return True
    nav.go("world")
    field.log(f"{item} 暂未确认可用的其他{reason}点：{stopped}。", flush=True)
    return False


def permitted_detail(history, anchor, active_confirmed, *, allow_old_hostile=False):
    if anchor is None:
        return False
    terrain, site = anchor
    positions = [prev.locate(pos, terrain) for prev, pos in history.failed]
    return history.permits(
        terrain, site, positions, active_confirmed=active_confirmed
    ) and all(
        (allow_old_hostile and entry.hostile)
        or history.matches_any(entry.others, terrain, site)
        for entry in history.unlocated
    )

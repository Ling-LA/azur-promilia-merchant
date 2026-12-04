"""Read home assignments and the aptitudes printed on each available pet card."""

from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import base64
import re
import zlib

import cv2
import numpy as np
from PIL import Image, ImageOps

from .navigation import SceneUnavailable
from .vision import ASSETS, ROOT


LABOR = "labor_management"
RANCH = "ranch_management"


@lru_cache(maxsize=1)
def _hub_vacancy_labels():
    with Image.open(ASSETS / "hub-dispatch-labels.png") as labels:
        return dict(zip((LABOR, RANCH), np.vsplit(np.asarray(labels.convert("L")), 2)))


def hub_vacancies(frame, ocr):
    """Read each named vacancy from its own row in the hub's left notice list."""
    left, top = 38, 116
    area = np.asarray(frame.crop((left, top, 330, 730)).convert("L"))
    counts = {}
    for site, label in _hub_vacancy_labels().items():
        scores = cv2.matchTemplate(area, label, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < 0.81:
            continue
        height, width = label.shape
        scores[max(0, y - height):y + height] = 0
        if scores.max() >= 0.81:
            continue
        x, y = left + x, top + y
        # The label template includes its colon. Read only its own number,
        # keeping the label in the OCR crop for Chinese-script context.
        row = frame.crop((x - 8, y - 8, x + width + 56, y + height + 7))
        readings = set()
        for scale in (1, 2):
            tile = row.resize((row.width * scale, row.height * scale), Image.Resampling.BICUBIC)
            words = ocr.words(ImageOps.expand(tile, border=12, fill=(247, 242, 230)))
            text = "".join(word[0] for word in sorted(words, key=lambda word: word[1])).replace(" ", "")
            match = re.fullmatch(r"[\u3400-\u9fff]{1,4}[：:](0|[1-9][0-9]{0,2})", text)
            if match:
                readings.add(int(match[1]))
        if len(readings) == 1:
            counts[site] = readings.pop()
    return counts


CAPACITY_BOX = {
    LABOR: (2215, 364, 2304, 397),
    RANCH: (2335, 312, 2428, 348),
}
COLUMNS = (140, 333, 526, 719)
ROW_HEIGHT = 195
FIRST_BASE = 353


@dataclass(frozen=True)
class Candidate:
    column: int
    base: int
    scores: tuple[int, ...]

    @property
    def point(self):
        return COLUMNS[self.column], self.base - 80


def candidate_is_hovered(frame, candidate):
    x, _ = candidate.point
    for edge in (x - 80, x + 80):
        strip = np.asarray(
            frame.crop((edge - 5, candidate.base - 44, edge + 6, candidate.base - 22))
        )
        if np.mean(np.all(strip[:, :, :3] > (185, 205, 208), axis=2)) < 0.52:
            return False
    return True


def tooltip_portrait_matches(frame, point, box, *, panel_frame=None):
    # The card and tooltip repeat the same sprite at slightly different scales.
    # Keep the comparison on its body, clear of the pedestal, crown and cursor.
    x, y = point
    detail = np.asarray((frame if panel_frame is None else panel_frame).crop(box))
    for top in (y - 31, y - 16):
        body = np.asarray(frame.crop((x - 25, top, x + 25, top + 39)))
        if body.std(axis=(0, 1)).max() < 12:
            continue
        for scale in (1.05, 1, 1.1, 0.9, 1.2):
            scaled = cv2.resize(body, None, fx=scale, fy=scale)
            if cv2.matchTemplate(detail, scaled, cv2.TM_CCOEFF_NORMED).max() >= 0.72:
                return True
    return False


def house_glyphs(frame):
    tile = np.asarray(frame.crop((269, 1344, 395, 1383)), dtype=int)
    mask = np.uint8(tile.max(2) < 115)
    boxes = sorted(
        (x, y, w, h)
        for _, x, y, w, h, area in component_boxes(mask)
        if 21 <= h <= 29 and 6 <= w <= 23 and area > 70
    )
    return [
        cv2.resize(
            mask[y : y + h, x : x + w].astype(np.float32),
            (18, 25),
            interpolation=cv2.INTER_AREA,
        )
        for x, y, w, h in boxes
    ]


@lru_cache(maxsize=1)
def house_digits():
    with np.load(ASSETS / "dispatch_digits.npz") as f:
        return dict(f)


def house_number(frame):
    text = ""
    for glyph in house_glyphs(frame):
        scores = sorted(
            (float(np.abs(glyph - ref).mean()), digit)
            for digit, ref in house_digits().items()
        )
        if scores[0][0] > 0.17 or scores[1][0] - scores[0][0] < 0.045:
            raise SceneUnavailable("奇波小屋编号不是可核对的数字")
        text += scores[0][1]
    if not text or not 1 <= int(text) <= 999:
        raise SceneUnavailable("未能读取奇波小屋编号")
    return int(text)


def text_line(ocr, image, scale=4):
    tile = image.resize(
        (image.width * scale, image.height * scale), Image.Resampling.LANCZOS
    )
    words = sorted(ocr.words(tile), key=lambda w: w[1])
    return "".join(w[0] for w in words)


def capacity_shape(tile):
    # Occupancy is white and the limit is muted grey over a dark green pill.
    # Each printed glyph is separate even when Chinese OCR joins "31" into 引.
    rgb = np.asarray(tile.convert("RGB"))
    mask = np.uint8(rgb.min(2) > 149)
    glyphs = sorted(
        (x, y, w, h)
        for _, x, y, w, h, _ in component_boxes(mask)
        if 5 < x and 11 < h <= 21 and 3 <= w <= 19
    )
    parts = [""]
    split = None
    for x, y, w, h in glyphs:
        glyph = mask[y : y + h, x : x + w]
        rows, cols = np.where(glyph)
        if w / h <= 0.62 and np.corrcoef(rows, cols)[0, 1] < -0.86:
            if split is not None or not parts[0]:
                return None, None
            split = x
            parts.append("")
            continue
        scaled = cv2.resize(glyph.astype(np.float32), (18, 25))
        scores = sorted(
            (float(np.abs(scaled - ref).mean()), digit)
            for digit, ref in house_digits().items()
        )
        if scores[0][0] > 0.29 or scores[1][0] - scores[0][0] < 0.05:
            parts[-1] += "?"
        else:
            parts[-1] += scores[0][1]
    if len(parts) == 2 and all(p.isdecimal() for p in parts):
        return tuple(map(int, parts)), split
    return None, split


@lru_cache(maxsize=1)
def counter_samples():
    with np.load(ASSETS / "dispatch_capacity.npz") as data:
        return [(key.split(":")[0], int(key.split(":")[1]), data[key]) for key in data]


def printed_counter(tile):
    gray = np.asarray(tile.convert("RGB")).min(2)
    right = gray[:, gray.shape[1] // 2 - 11 :]
    limits = {}
    for part, number, ref in counter_samples():
        if part != "limit":
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(
            cv2.matchTemplate(right, ref, cv2.TM_CCOEFF_NORMED)
        )
        if number not in limits or score > limits[number][0]:
            limits[number] = score, x + gray.shape[1] // 2 - 9, y
    ranked = sorted(limits, key=lambda n: limits[n][0], reverse=True)
    total = ranked[0]
    score, split, y = limits[total]
    if score < 0.91 or score - limits[ranked[1]][0] < 0.07 or split < 35:
        return None
    left = gray[y : y + 20, split - 35 : split - 2]
    scores = {}
    for part, number, ref in counter_samples():
        if part == "used":
            value = cv2.matchTemplate(left, ref, cv2.TM_CCOEFF_NORMED).item()
            scores[number] = max(scores.get(number, 0), value)
    ranked = sorted(scores, key=scores.get, reverse=True)
    used = ranked[0]
    if scores[used] >= 0.93 and scores[used] - scores[ranked[1]] >= 0.07:
        return (used, total) if used <= total else None

    # When the facility is full, both halves print the same digits. Compare
    # each printed character with its counterpart; the slash/limit template
    # alone says nothing about how many pets are currently assigned.
    def normalize(area):
        ink = np.maximum(
            area.astype(np.float32) - np.float32(np.percentile(area, 15)), 0
        )
        if ink.max() < 24:
            return None
        ink /= ink.max()
        mask = np.uint8(ink > 0.26)
        x, top, w, h = cv2.boundingRect(mask)
        if w < 9 or h < 9:
            return None
        return cv2.resize(ink[top : top + h, x : x + w], (50, 26))

    prefix = normalize(left)
    limit = normalize(gray[y : y + 20, split + 7 : split + 33])
    if prefix is not None and limit is not None:
        if all(
            cv2.matchTemplate(
                prefix[:, a:b], limit[:, a:b], cv2.TM_CCOEFF_NORMED
            ).item()
            >= 0.83
            for a, b in ((0, 50), (0, 24), (26, 50))
        ):
            return total, total
    return None


def capacity(ocr, frame, scene):
    tile = frame.crop(CAPACITY_BOX[scene])
    trans = str.maketrans("／０１２３４５６７８９", "/0123456789")
    line = text_line(ocr, tile).translate(trans)
    match = re.fullmatch(r"(\d{1,3})/(\d{1,3})", line)
    whole = tuple(map(int, match.groups())) if match else None
    shape, split = capacity_shape(tile)
    if shape is not None and shape == whole:
        used, total = shape
    elif (printed := printed_counter(tile)) is not None and shape in (None, printed):
        used, total = printed
    elif split is not None:
        left = text_line(ocr, tile.crop((5, 0, split, tile.height))).translate(trans)
        right = text_line(
            ocr, tile.crop((split - 2, 0, tile.width, tile.height))
        ).translate(trans)
        separated = None
        if re.fullmatch(r"\d{1,3}", left) and re.fullmatch(r"/\d{1,3}", right):
            separated = (int(left), int(right[1:]))
        readings = [r for r in (shape, whole, separated) if r is not None]
        if shape is not None:
            # The slash and separate digit components fix the number of places.
            # A recognizer may omit a narrow leading 1, reading 19/27 as 9/27.
            widths = tuple(len(str(v)) for v in shape)
            readings = [r for r in readings if tuple(len(str(v)) for v in r) == widths]
        if (
            not readings
            or len(set(readings)) != 1
            or (shape is None and len(readings) < 2)
        ):
            raise SceneUnavailable(
                f"派遣人数字形与 OCR 未能核实（字形 {shape}，整行 {line!r}，分栏 {left!r}、{right!r}）"
            )
        used, total = readings[0]
    else:
        raise SceneUnavailable("派遣容量的分隔符未能核实")
    if 0 <= used <= total and total > 0:
        return used, total
    raise SceneUnavailable("派遣人数或容量未能读清")


def assigned_mark(frame, x, base):
    # The current management mode puts a cream circle with a black minus
    # to the upper-left of every already-assigned portrait.
    rgb = np.asarray(frame.crop((x - 96, base - 163, x - 53, base - 119)), dtype=int)
    cream = (rgb[:, :, 0] > 226) & (rgb[:, :, 1] > 214) & (rgb[:, :, 2] > 164)
    dark = rgb.min(2) < 78
    for _, sx, sy, w, h, _ in component_boxes(dark):
        if 13 <= w <= 30 and 3 <= h <= 10:
            cx, cy = sx + w // 2, sy + h // 2
            if (
                cy >= 9
                and cy + 9 < cream.shape[0]
                and cream[cy - 7, cx]
                and cream[cy + 7, cx]
            ):
                return True
    return False


def component_boxes(mask):
    stats = cv2.connectedComponentsWithStats(np.uint8(mask))[2]
    return [(i, *map(int, s)) for i, s in enumerate(stats) if i]


def status_badge(frame, x, base):
    # Occupied parties and the other assignment mode have a pale pill below
    # the portrait. Never displace these pets to fill an empty slot.
    rgb = np.asarray(frame.crop((x - 73, base - 27, x + 73, base + 23)), dtype=int)
    middle = rgb[10:45, 10:135]
    r, g, b = middle.transpose(2, 0, 1)
    light = (r > 205) & (g > 200) & (b > 170) & (np.abs(r - g) < 33)
    return bool(light.mean() > 0.46 and (middle.max(2) < 161).mean() > 0.055)


def has_score(frame, x, y):
    tile = np.asarray(frame.crop((x - 63, y - 9, x + 64, y + 9)), dtype=int)
    dark = (tile.max(2) < 155) & ((tile.max(2) - tile.min(2)) < 69)
    return np.mean(dark) > 0.61


def ability_value(ocr, frame, x, y):
    tile = frame.crop((x - 19, y - 14, x + 27, y + 16))
    text = text_line(ocr, tile)
    if not re.fullmatch(r"\d{1,3}", text):
        rgb = np.asarray(tile, dtype=int)
        mask = Image.fromarray(np.uint8(~(rgb.min(2) > 160)) * 255)
        text = text_line(ocr, mask)
    if re.fullmatch(r"\d{1,3}", text):
        return int(text)
    return None


def labor_candidates(ocr, frame, bases, *, assigned=False):
    result = []
    for base in bases:
        for idx, x in enumerate(COLUMNS):
            if (
                assigned_mark(frame, x, base) != assigned
                or status_badge(frame, x, base)
                or not has_score(frame, x, base)
                or not has_portrait(frame, x, base)
            ):
                continue
            ys = [base - 37, base] if has_score(frame, x, base - 37) else [base]
            values = tuple(
                v for y in ys if (v := ability_value(ocr, frame, x, y)) is not None
            )
            result.append(Candidate(idx, base, values))
    return result


def has_portrait(frame, x, base):
    tile = np.asarray(frame.crop((x - 56, base - 129, x + 56, base - 48)).convert("L"))
    return (cv2.Canny(tile, 60, 140) > 0).mean() > 0.069


def portrait(frame, column, base):
    x = COLUMNS[column]
    return np.asarray(
        frame.crop((x - 54, base - 124, x + 55, base - 45)).resize((29, 22)),
        dtype=np.float32,
    )


def same_portrait(original, current):
    return (
        float(cv2.matchTemplate(current, original, cv2.TM_CCOEFF_NORMED)[0, 0]) >= 0.74
    )


def aligned_base(frame, image, column, expected):
    # Wheel motion is subpixel. Across multiple gestures the rounded row
    # offset can drift, but a narrow adjustment cannot reach a neighbouring row.
    scores = (
        (
            float(
                cv2.matchTemplate(
                    portrait(frame, column, base), image, cv2.TM_CCOEFF_NORMED
                )[0, 0]
            ),
            base,
        )
        for base in range(expected - 8, expected + 9)
    )
    best, base = max(scores)
    return base if best >= 0.74 else None


def ranch_candidates(frame, bases):
    return [
        Candidate(i, b, ())
        for b in bases
        for i, x in enumerate(COLUMNS)
        if has_portrait(frame, x, b)
        and not assigned_mark(frame, x, b)
        and not status_badge(frame, x, b)
    ]


def roster_edges(frame):
    return cv2.Canny(np.asarray(frame.crop((68, 200, 788, 1240)).convert("L")), 60, 140)


class RosterMoved(SceneUnavailable):
    """The visible roster could not be related to the last confirmed row."""


def scroll_distance(old, new):
    # Both frames contain the same columns. Search only the movement allowed by
    # this wheel gesture, so the repeated pedestals in an empty house cannot
    # match the next identical row by accident.
    template = new[70:600]
    scores = cv2.matchTemplate(old[70:774], template, cv2.TM_CCORR_NORMED).ravel()
    offset = int(np.argmax(scores))
    if scores[offset] >= 0.38 and offset < len(scores) - 2:
        return offset
    # A client's wheel settings can move more than the original 174px search
    # range. Require independent columns to agree before extending it.
    offsets = []
    for left in (0, 193, 386, 579):
        art = new[85:525, left : left + 125]
        if np.count_nonzero(art) < 400:
            continue
        values = cv2.matchTemplate(
            old[85:1000, left : left + 125], art, cv2.TM_CCORR_NORMED
        ).ravel()
        pos = int(np.argmax(values))
        others = values.copy()
        others[max(0, pos - 6) : pos + 7] = 0
        if values[pos] >= 0.38 and values[pos] - others.max() > 0.06:
            offsets.append(pos)
    for pos in offsets:
        consistent = [i for i in offsets if abs(i - pos) <= 3]
        if len(consistent) >= 2 and len(consistent) > len(offsets) // 2:
            return round(float(np.median(consistent)))
    raise RosterMoved("未能核实小屋名单滚动后的行位置")


def visible_bases(scroll):
    row = 0 if scroll == 0 else max(0, (scroll + 150 - FIRST_BASE) // ROW_HEIGHT)
    while True:
        base = FIRST_BASE + ROW_HEIGHT * row - scroll
        if base > 1256:
            return
        if base - 166 >= 148:
            yield row, base
        row += 1


def first_roster(frame):
    return {
        (column, base): portrait(frame, column, base)
        for _, base in visible_bases(0)
        for column, x in enumerate(COLUMNS)
        if has_portrait(frame, x, base)
    }


def roster_agrees(original, frames):
    if not original:
        return all(not first_roster(f) for f in frames)
    # A few independent silhouettes are enough once house 1 has been read
    # twice after the uninterrupted house sequence. Status badges, tooltips
    # and the background are deliberately outside the comparison.
    needed = min(4, len(original))
    matched = 0
    for (column, base), art in original.items():
        if any(aligned_base(f, art, column, base) is not None for f in frames):
            matched += 1
            if matched == needed:
                return True
    return False


@dataclass(frozen=True)
class LaborFit:
    roles: tuple
    effects: tuple
    name: str = ""


def read_labor_fit(nav, frame, candidate=None):
    if candidate is not None and not candidate_is_hovered(frame, candidate):
        raise SceneUnavailable("劳作候选尚未显示悬停标记")
    rows = sorted(
        nav.labels(frame, (945, 135, 1650, 1265)),
        key=lambda row: (row[1][1], row[1][0]),
    )
    roles = []
    effects = {}
    name = ""
    level = None
    for label, (lx, y) in rows:
        if re.search(r"lv[.．]?\s*\d+", label, re.I):
            level = (lx, y)
            name = "".join(
                "".join(re.findall(r"[\u4e00-\u9fff]+", s))
                for s, (x, sy) in rows
                if 1125 < x < 1515 and abs(sy - y) < 13
            )
            break
    if candidate is not None:
        if level is None:
            raise SceneUnavailable("未能定位候选劳作详情的姓名栏")
        lx, ly = level
        if not tooltip_portrait_matches(
            frame, candidate.point, (lx - 606, ly - 62, lx - 390, ly + 116)
        ):
            raise SceneUnavailable("劳作详情头像与正在悬停的候选未能对应")
    for text, _ in rows:
        text = text.translate(str.maketrans("％．：＋－", "%.:+-"))
        role = re.search(r"工种[^\u4e00-\u9fff]{0,2}([\u4e00-\u9fff]{1,7})", text)
        if role:
            roles.append(role[1])
            continue
        metric = re.search(
            r"([\u4e00-\u9fff]{2,20}?)(提升|提高|增加|减少|缩短|加快|[+-])(\d+(?:\.\d+)?)(%|秒)",
            text,
        )
        if metric:
            effect, _, value, unit = metric.groups()
            effects[(effect, unit)] = float(value)
        elif "时间" in text:
            saving = re.search(
                r"([\u4e00-\u9fff]{2,18}时间)[一-](\d+(?:\.\d+)?)(秒)", text
            )
            if saving:
                effects[(saving[1], saving[3])] = float(saving[2])
    if not roles or not effects:
        raise SceneUnavailable("悬停候选后未能核实工种与实际效率")
    return LaborFit(tuple(roles), tuple(effects.items()), name)


def labor_ranking(fits, staff):
    # Compare values only within the same named game effect and unit. Equal
    # percentages on different jobs, or seconds saved, have different baselines.
    maxima = {}
    for fit in fits:
        for name, n in fit.effects:
            maxima[name] = max(maxima.get(name, 0), n)

    def rank(fit):
        direct = []
        other = []
        for key, n in fit.effects:
            if not maxima[key]:
                continue
            label, unit = key
            target = (
                direct
                if any(
                    k in label
                    for k in (
                        "采集",
                        "产出",
                        "作物",
                        "制作",
                        "生产",
                        "加工",
                        "收获",
                        "烹饪",
                        "锻造",
                        "熔炼",
                        "制造",
                        "种植",
                        "播种",
                        "生长",
                        "培育",
                        "建筑",
                    )
                )
                else other
            )
            target.append(n / maxima[key])
        return (
            sum(direct),
            max(direct, default=0),
            -min(staff[role] for role in fit.roles),
            sum(other),
            len(set(fit.roles)),
        )

    return [rank(fit) for fit in fits]


@dataclass
class Entry:
    house: int
    row: int
    candidate: Candidate
    image: np.ndarray
    fit: object
    priority: tuple = ()


class Dispatch:
    def __init__(self, runner):
        self.runner = runner
        self.game, self.nav, self.ocr = runner.g, runner.nav, runner.r.ocr
        self.unrated = 0
        self.last_house = None

    def house(self, scene):
        return house_number(self.nav.wait({scene})[0])

    def change_house(self, scene, current, direction):
        for _ in range(2):
            self.nav.click(831 if direction > 0 else 33, 720)
            for _ in range(4):
                self.game.sleep(0.2)
                try:
                    new = self.house(scene)
                except SceneUnavailable:
                    continue
                if new != current:
                    return new
        raise SceneUnavailable(f"翻页后仍为奇波小屋{current}号，未核实已巡完名单")

    def go_house(self, scene, target):
        current = self.house(scene)
        if self.last_house and not 1 <= target <= self.last_house:
            raise SceneUnavailable("目标小屋不在已核实的名单中")
        while current != target:
            direction = 1 if target > current else -1
            expected = current + direction
            if self.last_house:
                forward = (target - current) % self.last_house
                backward = (current - target) % self.last_house
                direction = 1 if forward <= backward else -1
                expected = (current - 1 + direction) % self.last_house + 1
            after = self.change_house(scene, current, direction)
            if after != expected:
                raise SceneUnavailable(
                    f"小屋定位变化异常 {current} → {after}，目标 {target}"
                )
            current = after

    def top(self, scene):
        self.game.scroll(420, 722, 40)
        self.game.sleep(0.45)
        return self.nav.wait({scene})[0]

    def advance(self, scene, frame, ticks=3):
        old = roster_edges(frame)
        self.game.scroll(420, 722, -ticks)
        self.game.sleep(0.48)
        for attempt in range(3):
            after = self.nav.wait({scene})[0]
            try:
                return after, scroll_distance(old, roster_edges(after))
            except RosterMoved:
                if attempt == 2:
                    raise
                self.game.sleep(0.23)

    def labor_profiles(self, candidates):
        result = {}
        for c in candidates:
            self.runner.check_day()
            self.game.move(*c.point)
            self.game.sleep(0.70)
            for attempt in range(3):
                frame = self.nav.wait({LABOR})[0]
                try:
                    result[c] = read_labor_fit(self.nav, frame, c)
                    break
                except SceneUnavailable:
                    if attempt < 2:
                        self.game.sleep(0.25)
            if c not in result and self.unrated == 0:
                frame.save(ROOT / "data" / "last_dispatch_labor.png")
        return result

    def first_pair(self, scene):
        top = self.top(scene)
        self.game.move(960, 1230)
        self.game.sleep(0.30)
        observed = self.nav.wait({scene})[0]
        try:
            if house_number(top) == 1 and house_number(observed) == 1:
                return top, observed
        except SceneUnavailable:
            pass
        return None

    def stable_first(self, scene):
        previous = None
        for _ in range(5):
            pair = self.first_pair(scene)
            if pair is None:
                continue
            top, observed = pair
            signature = first_roster(observed)
            if not roster_agrees(signature, (top,)):
                continue
            if previous is not None and roster_agrees(previous, (observed,)):
                return observed, signature
            previous = signature
        raise SceneUnavailable("重复回到顶部后，尚未确认1号小屋的起始名单")

    def returned_to_first(self, scene, original):
        previous_change = None
        valid_numbers = False
        for _ in range(3):
            pair = self.first_pair(scene)
            if pair is None:
                continue
            top, next_frame = pair
            valid_numbers = True
            if roster_agrees(original, (top, next_frame)):
                return True
            latest = first_roster(top)
            if roster_agrees(latest, (next_frame,)):
                if previous_change is not None and roster_agrees(
                    previous_change, (top, next_frame)
                ):
                    return False
                previous_change = latest
        if valid_numbers:
            # Several aligned observations could not establish a change. The
            # plan still verifies each individual before the actual assignment.
            return True
        raise SceneUnavailable("回到首间小屋后未能连续两帧读到1号")

    def scan(self, scene):
        for attempt in range(2):
            self.unrated = 0
            try:
                plan = self.scan_once(scene)
            except RosterMoved:
                if attempt:
                    raise
                self.runner.log(
                    "名单滚动未对齐，回到首屋以小步滚动重新扫描。", flush=True
                )
                self.small_steps = True
                continue
            if plan is not None:
                return plan
            if not attempt:
                self.runner.log(
                    "重新对齐后确认首屋候选已变动，重新读取当前名单。", flush=True
                )
        raise SceneUnavailable("两轮巡屋期间首屋候选持续变化")

    def scan_once(self, scene):
        self.go_house(scene, 1)
        entries = []
        staff = Counter()
        current = 1
        first_view = None
        reasons = Counter()
        if scene == RANCH:
            from .ranch_priority import RanchSurvey, ranch_priorities

            survey = RanchSurvey()
        while True:
            self.runner.check_day()
            self.runner.log(f"正在核对{current}号奇波小屋的派遣候选。", flush=True)
            if current == 1:
                frame, first_view = self.stable_first(scene)
            else:
                frame = self.top(scene)
            scroll = 0
            seen = set()
            while True:
                rows = {
                    base: row for row, base in visible_bases(scroll) if row not in seen
                }
                if scene == LABOR:
                    candidates = labor_candidates(self.ocr, frame, rows)
                    assigned = labor_candidates(self.ocr, frame, rows, assigned=True)
                    fits = self.labor_profiles(candidates + assigned)
                    for c in assigned:
                        if c in fits:
                            staff.update(set(fits[c].roles))
                else:

                    def record_unrated(candidate, reason, observed):
                        row, col = rows[candidate.base] + 1, candidate.column + 1
                        note = (
                            f"牧场未评分：小屋{current}号第{row}行第{col}列，{reason}"
                        )
                        if reason not in reasons:
                            file = ROOT / "data" / f"last_ranch_{reason}.png"
                            observed.save(file)
                            note += f"。样本 {file.name}"
                        reasons[reason] += 1
                        self.runner.log(note, flush=True)

                    candidates = ranch_candidates(frame, rows)
                    fits = ranch_priorities(
                        self.runner, frame, candidates, record_unrated, survey
                    )
                self.unrated += sum(c not in fits for c in candidates)
                entries.extend(
                    Entry(
                        current,
                        rows[c.base],
                        c,
                        portrait(frame, c.column, c.base),
                        fits[c],
                    )
                    for c in candidates
                    if c in fits
                )
                seen.update(rows.values())
                frame, shift = (
                    self.advance(scene, frame, 1)
                    if getattr(self, "small_steps", False)
                    else self.advance(scene, frame)
                )
                if shift <= 3:
                    break
                scroll += shift
            self.game.move(960, 1230)
            new = self.change_house(scene, current, 1)
            if new == 1:
                if not self.returned_to_first(scene, first_view):
                    return None
                self.last_house = current
                break
            if new != current + 1:
                raise SceneUnavailable(f"小屋页码 {current} → {new} 不连续")
            current = new
        if scene == LABOR:
            for entry, score in zip(
                entries, labor_ranking([e.fit for e in entries], staff)
            ):
                entry.priority = (*score, *sorted(entry.candidate.scores, reverse=True))
        else:
            for entry in entries:
                entry.priority = entry.fit
            self.unrated_reasons = dict(reasons)
            survey.progress(self.runner, finished=True)
        return sorted(entries, key=lambda e: e.priority, reverse=True)

    def show_row(self, scene, house, row):
        self.go_house(scene, house)
        for ticks in (3, 1):
            frame = self.top(scene)
            scroll = 0
            for _ in range(120):
                wanted = dict(visible_bases(scroll)).get(row)
                if wanted is not None:
                    return frame, wanted
                try:
                    frame, shift = self.advance(scene, frame, ticks)
                except RosterMoved:
                    if ticks == 1:
                        raise
                    self.runner.log(
                        f"小屋{house}号名单滚动未对齐，从顶部以单格滚动复核第{row + 1}行。",
                        flush=True,
                    )
                    break
                if shift <= 3:
                    return frame, None
                scroll += shift
        raise RosterMoved("小屋名单未能在限定步数内定位")

    def locate(self, scene, entry):
        frame, wanted = self.show_row(scene, entry.house, entry.row)
        if wanted is None:
            return frame, None
        choices = (
            labor_candidates(self.ocr, frame, [wanted])
            if scene == LABOR
            else ranch_candidates(frame, [wanted])
        )
        for c in choices:
            if (
                c.column == entry.candidate.column
                and c.scores == entry.candidate.scores
                and same_portrait(entry.image, portrait(frame, c.column, wanted))
            ):
                return frame, c
        return frame, None

    def recover(self, row_id, payload):
        return bool(self.recovery_outcome(row_id, payload))

    def recovery_outcome(self, row_id, payload):
        scene = payload.get("scene")
        column = payload.get("column")
        if (
            scene not in CAPACITY_BOX
            or type(column) is not int
            or not 0 <= column < len(COLUMNS)
            or not payload.get("portrait")
        ):
            return False
        original = (
            np.frombuffer(
                zlib.decompress(base64.b64decode(payload["portrait"])), dtype=np.uint8
            )
            .reshape(22, 29, 3)
            .astype(np.float32)
        )
        self.nav.go(scene)
        try:
            result = self._recover_candidate(row_id, payload, original, scene, column)
        except RosterMoved:
            result = False
        if result:
            return result
        # Full capacity settles the operational goal even if the old portrait
        # moved. Record this separately from a verified individual assignment.
        total = payload["capacity"]
        for _ in range(3):
            frame = self.nav.wait({scene})[0]
            if capacity(self.ocr, frame, scene) != (total, total):
                return False
            self.game.sleep(0.2)
        self.runner.db.finish(
            row_id,
            "superseded",
            f"三帧确认已满员 {total}/{total}，原候选归属未核实，结束这笔派遣复核",
        )
        self.runner.log(
            f"流水 {row_id} 已复核：场所已满员 {total}/{total}，继续后续任务。",
            flush=True,
        )
        return "superseded"

    def _recover_candidate(self, row_id, payload, original, scene, column):
        frame, base = self.show_row(scene, payload["house"], payload["row"])
        if base is None:
            return False
        evidence = []
        for attempt in range(6):
            if attempt:
                self.game.sleep(0.6)
                frame = self.nav.wait({scene})[0]
            if house_number(frame) != payload["house"]:
                return False
            exact = aligned_base(frame, original, column, base)
            if exact is None:
                return False
            try:
                current = (
                    capacity(self.ocr, frame, scene),
                    assigned_mark(frame, COLUMNS[column], exact),
                )
            except SceneUnavailable:
                evidence.clear()
                continue
            if evidence and evidence[-1] != current:
                evidence.clear()
            evidence.append(current)
            if len(evidence) == 3:
                break
        if len(evidence) != 3:
            return False
        before, total = payload["before"], payload["capacity"]
        if evidence[0] == ((before + 1, total), True):
            self.runner.db.finish(
                row_id,
                "verified",
                f"已核对原候选派遣标记和人数 {before} → {before + 1}/{total}",
            )
            return "verified"
        elif evidence[0] == ((before, total), False):
            self.runner.db.finish(
                row_id, "cancelled", f"三次核对原候选仍空闲，人数仍为 {before}/{total}"
            )
            return "cancelled"
        return False

    def read_capacity(self, frame, scene):
        for attempt in range(4):
            try:
                return frame, capacity(self.ocr, frame, scene)
            except SceneUnavailable as error:
                if attempt == 3:
                    frame.save(ROOT / "data" / "last_dispatch_capacity.png")
                    raise SceneUnavailable(
                        f"{scene} 连续四帧未读清派遣人数。{error}"
                    ) from error
                self.game.sleep(0.17)
                frame, _ = self.nav.wait({scene})

    def fill(self, scene):
        if scene not in CAPACITY_BOX:
            raise ValueError("未知的奇波派遣场所")
        self.unrated = 0
        self.unrated_reasons = {}
        frame = self.nav.go(scene)
        frame, (used, total) = self.read_capacity(frame, scene)
        facility = "牧场" if scene == RANCH else "劳作"
        if used == total:
            self.runner.log(f"{facility}已满员 {used}/{total}。", flush=True)
        else:
            self.runner.log(
                f"{facility}目前 {used}/{total}，有 {total - used} 个空位，正在巡查各小屋，"
                "候选排序完成后开始派遣。",
                flush=True,
            )
        assigned = 0
        if used < total:
            plan = self.scan(scene)
            for entry in plan:
                frame, c = self.locate(scene, entry)
                frame, (used, total) = self.read_capacity(frame, scene)
                if used >= total:
                    break
                if c is None:
                    continue
                frame = self.nav.wait({scene})[0]
                x = COLUMNS[c.column]
                if (
                    house_number(frame) != entry.house
                    or capacity(self.ocr, frame, scene) != (used, total)
                    or assigned_mark(frame, x, c.base)
                    or status_badge(frame, x, c.base)
                    or not same_portrait(entry.image, portrait(frame, c.column, c.base))
                ):
                    continue
                self.runner.check_day(before_transaction=True)
                meta = dict(
                    scene=scene,
                    house=entry.house,
                    row=entry.row,
                    column=c.column,
                    before=used,
                    capacity=total,
                    portrait=base64.b64encode(
                        zlib.compress(entry.image.astype(np.uint8).tobytes())
                    ).decode("ascii"),
                )
                if isinstance(entry.fit, LaborFit):
                    meta.update(
                        name=entry.fit.name,
                        roles=entry.fit.roles,
                        effects=[
                            (name, value, unit)
                            for (name, unit), value in entry.fit.effects
                        ],
                    )
                index = self.runner.db.begin("dispatch", meta)
                self.nav.click(*c.point)
                for _ in range(6):
                    frame = self.nav.wait({scene})[0]
                    try:
                        state = capacity(self.ocr, frame, scene)
                    except SceneUnavailable:
                        state = None
                    if state == (used + 1, total) and assigned_mark(
                        frame, COLUMNS[c.column], c.base
                    ):
                        used += 1
                        assigned += 1
                        self.runner.db.finish(
                            index,
                            "verified",
                            f"小屋{entry.house}号：派遣 {used - 1} → {used}/{total}",
                        )
                        self.runner.log(
                            f"派遣已确认，小屋{entry.house}号，当前 {used}/{total}。",
                            flush=True,
                        )
                        break
                    self.game.sleep(0.28)
                else:
                    from .window import Stopped

                    outcome = self.recovery_outcome(index, meta)
                    if not outcome:
                        raise Stopped(
                            f"派遣已点击，人数或候选状态仍待核对（流水 {index}）"
                        )
                    if outcome == "cancelled":
                        self.runner.log(
                            f"小屋{entry.house}号候选派遣未生效，继续核对下一位。",
                            flush=True,
                        )
                    elif outcome == "superseded":
                        used = total
                    else:
                        assigned += 1
                        used += 1
                if used >= total:
                    break
        report = dict(
            occupied=used, capacity=total, assigned=assigned, complete=used == total
        )
        if self.unrated:
            report["unrated"] = self.unrated
            if self.unrated_reasons:
                report["unrated_reasons"] = self.unrated_reasons
        return report

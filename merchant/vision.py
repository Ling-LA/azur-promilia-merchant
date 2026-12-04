from dataclasses import asdict, dataclass
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from .sale_categories import sale_category


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
TITLE = (119, 40, 270, 84)
BOARD_HEAD = (1528, 126, 1677, 166)
SALE_HEAD = (892, 254, 1076, 310)
MAX_MODE = (1421, 273, 1463, 311)
WEEK = (2250, 1344, 2453, 1378)
REFRESH = (2447, 1344, 2477, 1378)
QUOTA = (1685, 126, 1761, 165)
INCOME = (2085, 240, 2378, 316)
BALANCE = (2249, 37, 2384, 83)
MARKET_GRADES = ("普通", "优质", "卓越")


def week_box(frame):
    left, top, right, bottom = 1840, 1343, 2455, 1379
    # Native 720p retains both dots at this level, but loses one at the
    # brighter numeral-template threshold. Anchor both dots on their baseline.
    mask = (
        np.asarray(frame.crop((left, top, right, bottom)).convert("RGB")).min(2) > 205
    )
    bands = runs(mask.any(0))
    for i in range(len(bands) - 2, -1, -1):
        a, b = bands[i]
        if 2 <= b - a <= 6:
            ys = runs(mask[:, a:b].any(1))
            if (
                len(ys) == 2
                and all(2 <= hi - lo <= 6 for lo, hi in ys)
                and 9 <= ys[0][0] <= 15
                and 20 <= ys[1][0] <= 26
                and ys[1][0] - ys[0][1] >= 4
            ):
                return left + bands[i + 1][0] - 3, 1344, 2453, 1378
    return None


def runs(mask, gap=0):
    points = np.flatnonzero(mask)
    if not len(points):
        return []
    parts = np.split(points, np.where(np.diff(points) > gap + 1)[0] + 1)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts]


def miniature(image, size=(64, 32)):
    return np.asarray(
        image.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32
    )


def difference(a, b):
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def income_ink(patch):
    rgb = patch.astype(np.float32, copy=False)
    return np.maximum(0, rgb[:, :, 0] - rgb[:, :, 2] - 50)


def white_title(image, cutoff=228):
    return np.asarray(image.crop(TITLE).convert("L")) > cutoff


def card_rows(frame):
    result = []
    for col, right in enumerate((1300, 1741)):
        strip = np.asarray(frame.crop((right - 125, 346, right, 1160)), dtype=np.int16)
        bg = np.abs(strip - [129, 120, 107]).max(2) < 14
        for lo, hi in runs(bg.sum(1) >= 13, 5):
            if not 13 <= hi - lo <= 34:
                continue
            y = hi + 346 - 28
            if y < 344 or y + 128 > 1162:
                continue
            samples = bg[max(0, hi - 6) : hi].sum(0)
            xs = np.flatnonzero(samples >= 2)
            if not len(xs):
                continue
            badge_left = right - 125 + int(xs[0])
            x = (875, 1316)[col]
            result.append((x, y, right, badge_left))
    return sorted(result, key=lambda r: (round(r[1] / 10), r[0]))


def sale_boxes(row):
    x, y, right, badge = row
    return {
        "name": ((x + 14, y + 13, x + 245, y + 61), False),
        "qty": ((badge + 45, y + 5, right - 2, y + 26), True),
        "price": ((x + 60, y + 98, x + 191, y + 149), False),
    }


def order_boxes(slot):
    dx = (0, 404, 807, 1210)[slot]

    def b(x1, y1, x2, y2):
        return (x1 + dx, y1, x2 + dx, y2)

    return {
        "name": (b(899, 451, 1202, 509), False),
        "reward": (b(1007, 694, 1143, 744), False),
        "state": (b(972, 763, 1155, 810), False),
    }


def board_glyphs(image, group, *, separate=False, ratio_cutoff=145):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, _, blue = rgb.transpose(2, 0, 1)
    if group == "reward":
        mask = (red < 153) & (red >= blue) & (red - blue < 58)
    else:
        mask = (red < ratio_cutoff) & (red - blue > 34)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = [
        i
        for i in range(1, count)
        if 15 <= stats[i, cv2.CC_STAT_HEIGHT] <= 28
        and 3 <= stats[i, cv2.CC_STAT_WIDTH] <= (42 if separate else 23)
        and stats[i, cv2.CC_STAT_AREA] >= 25
        # The left edge of the reward crop can cut through the coin emblem.
        and (group != "reward" or stats[i, cv2.CC_STAT_LEFT] > 0)
    ]
    if group == "reward" and keep:
        # The printed "X" and amount form one centred run. A piece of the
        # embossed coin may also match the grey ink after native UI scaling.
        columns = np.isin(labels, keep).any(0)
        centre = image.width / 2
        left, right = next(
            (
                (a, b)
                for a, b in runs(columns, 7)
                if a < centre < b and abs((a + b) / 2 - centre) <= 7
            ),
            (0, 0),
        )
        keep = [i for i in keep if left <= stats[i, cv2.CC_STAT_LEFT] < right]
    if separate and keep:
        # The cards are tilted. Adjacent characters can overlap in horizontal
        # projection even though their ink forms separate components.
        parts = []
        for i in sorted(keep, key=lambda k: stats[k, cv2.CC_STAT_LEFT]):
            x, _, width, height, _ = stats[i]
            glyph = labels[:, x : x + width] == i
            if width <= 23:
                parts.append(glyph)
                continue
            # Resampling can join neighbouring numerals with a thin bridge.
            # Both resulting pieces still have to match the numeric templates.
            ink_height = glyph.sum(0)
            boundaries = range(max(4, width - 23), min(24, width - 3))
            cut = min(boundaries, key=lambda k: (ink_height[k], abs(k - width / 2)))
            if ink_height[cut] <= height * 0.2:
                parts.extend((glyph[:, :cut], glyph[:, cut:]))
        if parts:
            spaced = [np.pad(part, ((0, 0), (2, 2))) for part in parts]
            return np.uint8(np.concatenate(spaced, axis=1)), len(parts)
        return np.zeros_like(labels, dtype=np.uint8), 0
    return np.uint8(np.isin(labels, keep)), len(keep)


def order_layout(frame, slot):
    dx = (0, 404, 807, 1210)[slot]
    # Quantities are centred directly under their icons, even on a greyed-out card.
    digits, _ = board_glyphs(frame.crop((885 + dx, 648, 1230 + dx, 696)), "ratio")
    spans = runs(digits.any(0), 10)
    printed = [885 + (a + b) / 2 for a, b in spans if 23 <= b - a <= 119]
    for centers in ([1058], [987, 1127]):
        if len(printed) == len(centers) and all(
            abs(a - b) <= 7 for a, b in zip(printed, centers)
        ):
            return [c + dx for c in centers]
    # Count the material rings by locating their icons, independent of material type.
    # A coloured circular arc or grey rim intersects the centre line on both sides.
    area = np.asarray(frame.crop((884 + dx, 603, 1230 + dx, 639)), dtype=int)
    line = area[13:24].mean(0)
    rim = (line.max(1) - line.min(1) < 62) & (line.mean(1) > 110) & (line.mean(1) < 199)
    rim |= (line[:, 0] > 200) & (line[:, 1] > 145) & (line[:, 2] < 135)

    def present(cx):
        edges = [rim[max(0, cx + i - 11) : cx + i + 12].any() for i in (-54, 54)]
        return all(edges)

    # Prefer symmetric double rings only when both are visible.
    centers = [987, 1127] if all(present(c - 884) for c in (987, 1127)) else [1058]
    return [c + dx for c in centers]


def signature(frame, cx):
    return miniature(frame.crop((cx - 33, 588, cx + 33, 653)), (26, 26))


def text_shape(frame, box):
    gray = np.asarray(frame.crop(box).convert("L"))
    mask = gray < 149
    rows = runs(mask.sum(1) > 2, 2)
    if not rows:
        return None
    t, b = max(rows, key=lambda r: mask[r[0] : r[1]].sum())
    xs = np.flatnonzero(mask[t:b].any(0))
    if len(xs) < 4 or b - t < 8:
        return None
    line = Image.fromarray(mask[t:b, xs[0] : xs[-1] + 1].astype("uint8") * 255)
    w = round(line.width * 26 / line.height)
    if w > 302:
        return None
    canvas = Image.new("L", (304, 30))
    canvas.paste(line.resize((w, 26), Image.Resampling.BILINEAR), (1, 2))
    return np.asarray(canvas) > 117


def order_title_ink(tile):
    gray = np.asarray(tile.convert("L"), dtype=np.float32)
    ink = np.uint8(np.clip((192 - gray) * 1.8, 0, 255))
    return cv2.GaussianBlur(ink, (3, 3), 0.9)


@dataclass
class Need:
    item: str
    have: int
    want: int
    center: int


@dataclass
class Order:
    slot: int
    name: str
    reward: int | None
    state: str
    needs: list
    tier: str
    reward_up: bool = False


def single_item_title(title):
    match = re.fullmatch(
        r"([\u3400-\u9fff·]{1,16})(?:大量供应|大批收购|大量委托)", title or ""
    )
    return match[1] if match else None


@dataclass
class Product:
    name: str
    qty: int | None
    price: int | None
    rise: int | None
    x: int
    y: int


def numeric(raw, pair=False):
    s = raw.strip().replace("／", "/").replace(",", "").replace("，", "")
    s = re.sub(r"^[xX×]", "", s)
    fmt = r"([0-9]{1,9})/([0-9]{1,9})" if pair else r"[0-9]{1,9}"
    m = re.fullmatch(fmt, s)
    if not m:
        return None
    return tuple(map(int, m.groups())) if pair else int(s)


def ink(image, group):
    rgb = np.asarray(image.convert("RGB"), dtype=int)
    if group in {"qty", "week", "quota", "refresh", "balance"}:
        return rgb.min(2) > (208 if group == "qty" else 231)
    if group in {"stock", "income"}:
        return (rgb[:, :, 0] - rgb[:, :, 1] > 48) & (rgb[:, :, 1] - rgb[:, :, 2] > 27)
    if group == "ingredient":
        return (rgb.mean(2) < 154) | (
            (rgb[:, :, 0] - rgb[:, :, 1] > 70) & (rgb[:, :, 0] - rgb[:, :, 2] > 70)
        )
    return rgb.max(2) < (157 if group == "reward" else 146)


def separate_stock_digits(mask):
    """Open the narrow joins that appear between digits on a downscaled stock badge."""

    def divide(part, height):
        width = part.shape[1]
        if width <= max(13, height * 0.94):
            return [part]
        counts = part.sum(0)
        cut = min(range(4, width - 3), key=lambda x: (counts[x], abs(x - width / 2)))
        if counts[cut] > max(3, height * 0.22):
            return [part]
        return divide(part[:, :cut], height) + divide(part[:, cut:], height)

    pieces = []
    for left, right in runs(mask.any(0)):
        part = mask[:, left:right]
        rows = np.flatnonzero(part.any(1))
        pieces.extend(divide(part, int(rows[-1] - rows[0] + 1)))
    return np.hstack([np.pad(p, ((0, 0), (0, 3))) for p in pieces]) if pieces else mask


def split_digits(image, group, known=None):
    mask = ink(image, group)
    shapes = []
    for start, end in runs(mask.any(0)):
        glyph = mask[:, start:end]
        spans = runs(glyph.any(1))
        if not spans or end - start < 2:
            continue
        top, bottom = max(spans, key=lambda s: int(glyph[s[0] : s[1]].sum()))
        if bottom - top < 6:
            continue
        cropped = glyph[top:bottom, :]
        canvas = Image.new("L", (28, 32))
        thumb = Image.fromarray(cropped.astype("uint8") * 255)
        thumb = thumb.resize(
            (max(1, min(26, round(thumb.width * 28 / thumb.height))), 28),
            Image.Resampling.BILINEAR,
        )
        canvas.paste(thumb, ((28 - thumb.width) // 2, (32 - thumb.height) // 2))
        shapes.append(np.asarray(canvas) > 127)
    if group == "reward" and known is not None and len(shapes) == len(known) + 1:
        shapes = shapes[1:]
    if known is not None:
        return list(zip(known, shapes)) if len(known) == len(shapes) else []
    return shapes


class Reader:
    def __init__(self, ocr, *, order_item_dir=None):
        self.ocr = ocr
        with Image.open(ASSETS / "market-grade-prefix.png") as atlas:
            self.market_grades = tuple(
                zip(MARKET_GRADES, np.vsplit(np.array(atlas), 3))
            )
        with np.load(ASSETS / "reference.npz") as bank:
            self.refs = dict(bank)
        if (ASSETS / "catalog.npz").exists():
            with np.load(ASSETS / "catalog.npz") as bank:
                self.refs.update(dict(bank))
        self.groups = {}
        for key, value in self.refs.items():
            prefix = key.rsplit(":", 1)[0]
            self.groups.setdefault(prefix, []).append((key, value))
        self.zero_income = next(
            (income_ink(ref) for key, ref in self.groups.get("field:income", ())
             if key.split(":")[-1].split("#")[0] == "0"),
            None,
        )
        self.digit_banks = {}
        with Image.open(ASSETS / "order_reward_up.png") as badge:
            self.reward_up_badge = np.array(badge.convert("RGB"))
        with Image.open(ASSETS / "order_refresh_arrow.png") as arrow:
            self.refresh_arrow = np.array(arrow.convert("L"))
        self.order_titles = {}
        title_bank = ASSETS / "order_titles.npz"
        if title_bank.is_file():
            with np.load(title_bank) as bank:
                for name, ref in bank.items():
                    cols = np.flatnonzero((ref > 100).sum(0) > 1)
                    edges = np.linspace(cols[0], cols[-1] + 1, len(name) + 1, dtype=int)
                    self.order_titles[name] = ref, tuple(zip(edges, edges[1:]))
        self.items = {k[5:]: v for k, v in self.refs.items() if k.startswith("item:")}
        self.order_item_dir = (
            Path(order_item_dir)
            if order_item_dir is not None
            else ROOT / "data/order_items"
        )
        self.single_order_items = {}
        for file in self.order_item_dir.glob("*.png"):
            with Image.open(file) as image:
                self.single_order_items[file.stem] = miniature(image, (26, 26))
        folder = ROOT / "profiles" / "items"
        for file in sorted(folder.glob("*.png")):
            with Image.open(file) as im:
                self.items[file.stem] = miniature(im, (26, 26))

    def scene(self, frame):
        # Downsampling softens thin title strokes. The softer mask must match
        # more of the same calibrated character shapes and the page heading.
        titles = ((white_title(frame), 0.61), (white_title(frame, 200), 0.72))
        for name, box in (("orders", BOARD_HEAD), ("market", SALE_HEAD)):
            ref = self.refs["title:" + name]
            if any(
                (ref & title).sum() / max(1, (ref | title).sum()) > threshold
                for title, threshold in titles
            ):
                if (
                    difference(miniature(frame.crop(box)), self.refs["head:" + name])
                    < 20
                ):
                    return name
                if name == "orders" and self.board_header_offset(frame) is not None:
                    return name
        return "unknown"

    def board_header_offset(self, frame):
        # The game centres the heading and quota together; a two-digit quota
        # moves the fixed heading left even though the board itself stays still.
        x, y, right, bottom = BOARD_HEAD
        sample = np.asarray(
            frame.crop((x - 32, y - 4, right + 32, bottom + 4)).convert("L")
        )
        ref = cv2.cvtColor(
            cv2.resize(
                self.refs["head:orders"].astype(np.uint8), (right - x, bottom - y)
            ),
            cv2.COLOR_RGB2GRAY,
        )
        _, score, _, (left, top) = cv2.minMaxLoc(
            cv2.matchTemplate(sample, ref, cv2.TM_CCOEFF_NORMED)
        )
        return (left - 32, top - 4) if score >= 0.80 else None

    def order_title(self, tile):
        sample = order_title_ink(tile)
        match = None
        for name, (ref, spans) in self.order_titles.items():
            scores = cv2.matchTemplate(sample, ref, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.94:
                continue
            aligned = sample[y : y + ref.shape[0], x : x + ref.shape[1]]
            # Shared suffixes such as "大批收购" are insufficient. Each printed
            # character must match the same registered title, including its prefix.
            if all(
                cv2.matchTemplate(
                    aligned[:, a:b], ref[:, a:b], cv2.TM_CCOEFF_NORMED
                ).item()
                >= 0.90
                for a, b in spans
            ):
                if match is not None:
                    return None
                match = name
        return match

    def independent_single_title(self, tile, known_item):
        gray = tile.convert("L")
        readings = []
        for body_only, scales in ((False, (0.75, 1.6)), (True, (1.0, 1.4))):
            source = gray
            if body_only:
                # The printed heading slopes above a second line of ornamental
                # glyphs. Align the baseline before isolating the heading.
                source = gray.rotate(-3, Image.Resampling.BICUBIC, fillcolor=240)
                source = source.crop((0, 4, source.width, 46))
            for scale in scales:
                size = round(source.width * scale), round(source.height * scale)
                words = self.ocr.words(source.resize(size, Image.Resampling.LANCZOS))
                raw = "".join(word[0] for word in words)
                item = single_item_title(raw)
                if item is None:
                    continue
                if (known_item and item != known_item) or (
                    readings and raw != readings[0]
                ):
                    return None
                readings.append(raw)
            if len(readings) >= 2:
                return readings[0]
        return None

    def label(self, frame, box, group, threshold=5):
        if group == "order_name":
            if self.order_titles:
                return self.order_title(frame.crop(box))
            group = "name"
        if group in {"detail_name", "product", "source"}:
            shape = text_shape(frame, box)
            if shape is None:
                return None
            matches = sorted(
                (
                    (shape ^ v).sum() / max(1, (shape | v).sum()),
                    k.split(":")[-1].split("#")[0],
                )
                for k, v in self.groups.get("shape:" + group, [])
            )
            return matches[0][1] if matches and matches[0][0] < 0.23 else None
        if group == "name":
            shape = text_shape(frame, box)
            if shape is None:
                return None
            matches = sorted(
                (
                    (shape ^ v).sum() / max(1, (shape | v).sum()),
                    k.split(":")[1].split("#")[0],
                )
                for k, v in self.groups.get("name_shape", [])
            )
            return matches[0][1] if matches and matches[0][0] < 0.26 else None
        patch = miniature(frame.crop(box))
        candidates = []
        for k, v in self.groups.get("field:" + group, []):
            delta = np.abs(patch - v).mean(2)
            score = delta.mean()
            if group in NUMBERS:
                score = max(score, np.partition(delta.ravel(), -12)[-12:].mean() / 9)
            candidates.append((score, k.split(":", 2)[2].split("#")[0]))
        if candidates:
            score, value = min(candidates)
            if score <= threshold:
                return value
        if group == "income" and self.zero_income is not None:
            # A single zero is often omitted by Windows OCR at 720p. Compare
            # the complete orange amount, including the space for earlier digits.
            seen = income_ink(patch)
            if (
                np.max(seen[:, :52] - self.zero_income[:, :52]) < 20
                and cv2.matchTemplate(seen, self.zero_income, cv2.TM_SQDIFF_NORMED).item() < 0.035
            ):
                return "0"
        masks = self.groups.get("mask:" + group, [])
        if masks:
            actual = ink(frame.crop(box), group)
            for key, old in masks:
                if old.shape != actual.shape:
                    continue
                both = old | actual
                diff = old ^ actual
                if diff.sum() / max(1, both.sum()) > 0.12:
                    continue
                spans = runs(both.any(0))
                if spans and all(
                    diff[:, a:b].sum() / max(1, both[:, a:b].sum()) < 0.24
                    for a, b in spans
                ):
                    return key.split(":")[-1].split("#")[0]
        return None

    def digits(self, frame, box, group, max_error=0.23):
        if group not in self.digit_banks:
            samples = self.groups.get("glyph:" + group, [])
            # Inventory supplies examples of all ten HUD digits. The weekly
            # counter contributes its own slash in addition to its numerals.
            if group in {"balance", "week"}:
                samples = samples + self.groups["glyph:qty"]
            if group == "board_ratio":
                samples = self.groups["glyph:ratio"] + self.groups["glyph:price"]
            by_digit = {}
            for name, mask in samples:
                by_digit.setdefault(name.split(":")[2][0], {})[mask.tobytes()] = mask
            self.digit_banks[group] = {
                digit: np.stack(list(masks.values()))
                for digit, masks in by_digit.items()
            }
        bank = self.digit_banks[group]
        if not bank or group == "reward":
            return None
        result = ""
        for glyph in split_digits(frame.crop(box), group):
            shifts = np.stack(
                [glyph]
                + [np.roll(glyph, delta, axis) for axis in (0, 1) for delta in (1, -1)]
            )[:, None]
            scores = {
                digit: (
                    (shifts ^ refs).sum(axis=(2, 3))
                    / np.maximum(1, (shifts | refs).sum(axis=(2, 3)))
                ).min()
                for digit, refs in bank.items()
            }
            rank = sorted((v, k) for k, v in scores.items())
            if rank[0][0] > max_error or (
                len(rank) > 1 and rank[1][0] - rank[0][0] < 0.09
            ):
                return None
            result += rank[0][1]
        return result or None

    def balance(self, frame):
        # The right-aligned HUD amount shares a translucent background with
        # scenery. Whole-line OCR sometimes returns just the first three digits.
        bright = np.asarray(frame.crop((2190, 41, 2384, 80)).convert("RGB")).min(2)
        readings = []
        for cutoff in (185, 195, 175, 160):
            _, labels, stats, _ = cv2.connectedComponentsWithStats(
                np.uint8(bright > cutoff)
            )
            glyphs = sorted(
                (int(x), int(w), i)
                for i, (x, y, w, h, _) in enumerate(stats)
                if i and 15 <= h <= 26 and 3 <= w <= 21 and 3 <= y < 16
            )
            if not 1 <= len(glyphs) <= 9:
                continue
            first_x = glyphs[0][0]
            preceding = bright[8:32, max(0, first_x - 22) : max(0, first_x - 2)]
            if np.count_nonzero(preceding > 155) >= 8:
                # A fragment immediately to the left may be a damaged leading digit.
                continue
            last_x, last_width, _ = glyphs[-1]
            if not 178 <= last_x + last_width <= 189 or any(
                not 0 <= x2 - x1 - w1 <= 10
                for (x1, w1, _), (x2, _, _) in zip(glyphs, glyphs[1:])
            ):
                continue
            mask = np.isin(labels, [i for _, _, i in glyphs])
            tile = Image.fromarray(np.uint8(mask) * 255)
            value = self.digits(tile, (0, 0, *tile.size), "balance", max_error=0.35)
            if value is not None and len(value) == len(glyphs):
                if value in readings:
                    return int(value)
                readings.append(value)
        return None

    def change(self, badge):
        value = miniature(badge)
        green = np.asarray(badge, dtype=int)
        positive = (
            (green[:, :, 1] - green[:, :, 0] > 22)
            & (green[:, :, 1] - green[:, :, 2] > 10)
            & (green[:, :, 0] < 150)
        ).mean() > 0.11
        negative = (
            (green[:, :, 0] - green[:, :, 1] > 45)
            & (green[:, :, 0] - green[:, :, 2] > 45)
        ).mean() > 0.17
        if not positive and not negative:
            return 0
        if positive and difference(value, self.refs["rise:35"]) < 15:
            return 35
        straight = badge.rotate(22, resample=Image.Resampling.BICUBIC, expand=True)
        w, h = straight.size
        tile = straight.crop(
            (int(w * 0.18), int(h * 0.30), int(w * 0.85), int(h * 0.69))
        ).resize((180, 75))
        txt = self.ocr.fields(tile, {"pct": ((0, 0, 180, 75), True)})["pct"]
        match = re.search(r"([0-9]{1,3})[%％]", txt)
        return int(match[1]) * (1 if positive else -1) if match else None

    def market_count(self, frame, box, group):
        # At smaller client sizes the white strokes soften against the badge.
        # Check the full numeral at several contrasts before using it as a sum
        # or a stack count. Line OCR can accept a truncated but plausible value.
        brightness = np.asarray(frame.crop(box).convert("RGB")).min(2)
        values = []
        for cutoff in (180, 190, 200, 210, 216, 220):
            mask = brightness > cutoff
            if group == "qty":
                mask = separate_stock_digits(mask)
            tile = Image.fromarray(np.uint8(mask) * 255)
            raw = self.digits(tile, (0, 0, *tile.size), group, max_error=0.35)
            if raw:
                value = numeric(raw, pair=group == "week")
                if value is not None:
                    values.append(value)
        if len(values) >= 2 and len(set(values)) == 1:
            return values[0]
        return None

    def product_name(self, frame, x, y, raw):
        patch = miniature(frame.crop((x + 234, y + 41, x + 347, y + 130)), (24, 24))
        scores = {}
        for key, ref in self.groups.get("icon", []):
            name = key.split(":")[1].split("#")[0]
            scores[name] = min(scores.get(name, 255), difference(patch, ref))
        rank = sorted((d, n) for n, d in scores.items())
        # Crops of different grades share almost identical artwork. Read the
        # two printed grade characters separately from the longer item name.
        prefix = np.asarray(frame.crop((x + 17, y + 15, x + 82, y + 55)).convert("L"))
        grades = sorted(
            (cv2.matchTemplate(prefix, ref, cv2.TM_CCOEFF_NORMED).max(), name)
            for name, ref in self.market_grades
        )
        grade = (
            grades[-1][1]
            if grades[-1][0] >= 0.77 and grades[-1][0] - grades[-2][0] >= 0.16
            else None
        )
        near = (
            [n for d, n in rank if d < rank[0][0] + 3.5]
            if rank and rank[0][0] < 7
            else []
        )
        if (
            grade
            or raw.startswith(MARKET_GRADES)
            or any(n.startswith(MARKET_GRADES) for n in near)
        ):
            if not grade or not raw.startswith(MARKET_GRADES):
                return ""
            family = raw[2:]
            if not re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·（）()]{1,28}", family):
                return ""
            if near and not any(
                n.startswith(MARKET_GRADES) and n[2:] == family for n in near
            ):
                return ""
            return grade + family
        if near:
            if len(near) == 1:
                # Saleable item art must agree with the printed name. An icon
                # alone cannot promote an unreadable stack into a sale category.
                if sale_category(near[0]) and raw != near[0]:
                    return ""
                return near[0]
            if raw not in near:
                return ""
        return (
            raw if re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·（）()]{1,30}", raw) else ""
        )

    def market_cart_fields(self, frame):
        rows = card_rows(frame)
        fields = {"income": ("income", INCOME, False)}
        fields.update(
            {i: ("name", *sale_boxes(row)["name"]) for i, row in enumerate(rows)}
        )
        values = self.fields(frame, fields)
        names = tuple(
            self.product_name(frame, row[0], row[1], values[i])
            for i, row in enumerate(rows)
        )
        return numeric(values["income"]), names

    def sale_receipt(self, frame):
        scene = self.scene(frame)
        if scene != "market":
            return {"scene": scene}
        weekly = week_box(frame)
        values = self.fields(frame, {"income": ("income", INCOME, False)})
        income = numeric(values["income"])
        return {
            "scene": scene,
            "week": self.market_count(frame, weekly, "week") if weekly else None,
            "balance": self.balance(frame),
            "income": income if income is not None else self.market_cart_amount(frame),
        }

    def market_cart_amount(self, frame):
        # The income is a tilted, right-aligned line of orange numerals. A
        # projection can merge adjacent digits even though their cores are
        # disjoint. Read the cores together, checking every visible digit.
        rgb = np.asarray(frame.crop(INCOME).convert("RGB"), dtype=np.int16)
        red, green, blue = rgb.transpose(2, 0, 1)
        mask = np.uint8((red - green > 62) & (green - blue > 40))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        parts = sorted(
            (int(x), int(y), int(w), int(h), i)
            for i, (x, y, w, h, _) in enumerate(stats)
            if i and h >= 20
        )
        if not 1 <= len(parts) <= 9:
            return None
        last_x, _, last_width, _, _ = parts[-1]
        if not 274 <= last_x + last_width <= 285:
            return None
        if any(
            x < 1
            or y < 1
            or y + h >= mask.shape[0]
            or not (13 <= w <= 43 and 39 <= h <= 55)
            for x, y, w, h, _ in parts
        ):
            return None
        # Missing, clipped or extraneous glyphs must not turn into a shorter
        # plausible total. The actual card uses a fixed digit advance (~38 px).
        if any(not 29 <= b[0] - a[0] <= 46 for a, b in zip(parts, parts[1:])):
            return None
        line = Image.new("L", (sum(p[2] + 5 for p in parts) + 35, 90), 255)
        left = 18
        for x, y, w, h, i in parts:
            core = Image.fromarray(np.uint8(labels[y : y + h, x : x + w] != i) * 255)
            line.paste(core, (left, y + 14))
            left += w + 5
        words = sorted(self.ocr.words(line), key=lambda word: word[1])
        # The OCR can invent punctuation entirely inside the blank padding.
        # Keep every token touching the columns occupied by the digit cores.
        right = left - 5
        raw = "".join(
            value for value, x, _, width, _ in words if x < right and x + width > 18
        )
        return int(raw) if re.fullmatch(r"[0-9]{%d}" % len(parts), raw) else None

    def fields(self, frame, data):
        result, missing = {}, {}
        for key, (group, box, light) in data.items():
            text = self.label(frame, box, group, 1.35 if group in NUMBERS else 4)
            if text is None and group in NUMBERS:
                text = self.digits(frame, box, group)
            if text is None:
                missing[key] = (box, light)
            else:
                result[key] = text
        result.update(self.ocr.fields(frame, missing))
        return result

    def item(self, value):
        distances = {name: difference(value, ref) for name, ref in self.items.items()}
        eligible = {name for name, distance in distances.items() if distance < 17}
        for name, ref in self.single_order_items.items():
            distance = difference(value, ref)
            if distance < 10:
                eligible.add(name)
            distances[name] = min(distances.get(name, float("inf")), distance)
        matches = sorted((dist, name) for name, dist in distances.items())
        if (
            matches
            and matches[0][1] in eligible
            and (len(matches) == 1 or matches[1][0] - matches[0][0] > 3)
        ):
            return matches[0][1]
        return ""

    @staticmethod
    def order_item_picture(frame, need):
        x, y = need["center"], need.get("y", 622)
        return frame.crop((x - 33, y - 34, x + 33, y + 31))

    def remember_order_item(self, name, picture):
        if single_item_title(name + "大量供应") != name:
            raise ValueError("单材料名称无效")
        ref = miniature(picture, (26, 26))
        self.order_item_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=self.order_item_dir, suffix=".tmp", delete=False
        ) as file:
            tmp = Path(file.name)
        try:
            picture.save(tmp, format="PNG")
            tmp.replace(self.order_item_dir / (name + ".png"))
        finally:
            tmp.unlink(missing_ok=True)
        self.single_order_items[name] = ref

    def card_offset(self, frame, i, dx):
        ref = self.refs.get("card_head:" + str(i), self.refs["submit_head"])

        def score(x, y):
            box = (998 + dx + x, 524 + y, 1101 + dx + x, 563 + y)
            return difference(miniature(frame.crop(box)), ref), x, y

        if score(0, 0)[0] < 1:
            return 0, 0
        d, x, y = min(score(x, y) for x in range(-16, 17, 4) for y in range(-8, 9, 4))
        d, x, y = min(score(x + a, y + b) for a in range(-2, 3) for b in range(-2, 3))
        return (x, y) if d < 30 else None

    def board_heads(self, frame):
        heads = []
        for col, dx in enumerate((0, 404, 807, 1210)):
            ref = self.refs.get("card_head:" + str(col), self.refs["submit_head"])
            template = cv2.resize(ref.astype(np.uint8), (103, 39))
            strip = np.asarray(frame.crop((976 + dx, 205, 1123 + dx, 1230)))
            scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
            while True:
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < 0.76:
                    break
                heads.append((col, x - 22, 205 + y - 524))
                scores[max(0, y - 45) : y + 46] = 0
        return heads

    def reward_up(self, frame, dx, dy):
        region = np.asarray(frame.crop((1104 + dx, 680 + dy, 1206 + dx, 750 + dy)))
        return bool(
            cv2.matchTemplate(region, self.reward_up_badge, cv2.TM_CCOEFF_NORMED).max()
            >= 0.86
        )

    def refreshable(self, frame, dx, dy):
        area = np.asarray(
            frame.crop((1156 + dx, 266 + dy, 1213 + dx, 325 + dy)).convert("L")
        )
        return bool(
            cv2.matchTemplate(area, self.refresh_arrow, cv2.TM_CCOEFF_NORMED).max()
            >= 0.83
        )

    def board_number(self, frame, box, group, fallback=""):
        """Keep the flat printed numerals, excluding the coin, UP stamp and rings."""
        source = frame.crop(box)
        glyphs, count = board_glyphs(source, group, separate=group == "ratio")
        if count < 2:
            return numeric(fallback, True) if group == "ratio" else None
        tile = Image.fromarray(255 - 255 * glyphs)
        if group == "ratio":
            for cutoff in (145, 157):
                if cutoff == 145:
                    sample, length = tile, count
                else:
                    mask, length = board_glyphs(
                        source, group, separate=True, ratio_cutoff=cutoff
                    )
                    sample = Image.fromarray(255 - 255 * mask)
                raw = self.digits(
                    sample, (0, 0, *sample.size), "board_ratio", max_error=0.27
                )
                if (
                    raw
                    and len(raw) == length
                    and (ratio := numeric(raw, True)) is not None
                ):
                    return ratio
            if (
                len(fallback) == count
                and (ratio := numeric(fallback, True)) is not None
            ):
                return ratio
        elif (value := numeric(fallback)) is not None and count == len(str(value)) + 1:
            return value
        fmt = r"[xX×][0-9]+" if group == "reward" else r"[0-9]+/[0-9]+"
        for image in (tile, source):
            for scale in (3, 2):
                words = self.ocr.words(
                    image.resize((image.width * scale, image.height * scale))
                )
                if group == "reward" and image is source:
                    # The original colour helps OCR separate X from 1. Keep
                    # only words centred on the ink between the coin and UP.
                    left, _, right, _ = Image.fromarray(glyphs).getbbox()
                    words = [
                        word
                        for word in words
                        if left * scale <= word[1] + word[3] / 2 < right * scale
                    ]
                pieces = sorted(words, key=lambda w: w[1])
                raw = "".join(w[0] for w in pieces).replace(" ", "").replace("／", "/")
                if len(raw) == count and re.fullmatch(fmt, raw):
                    return numeric(raw, group == "ratio")
        return None

    def board_quota(self, frame):
        offset = self.board_header_offset(frame)
        if offset is None:
            return None
        sx, sy = offset
        a, b, c, d = QUOTA
        area = frame.crop((a + sx - 4, b + sy, c + sx + 28, d + sy))
        brightness = np.asarray(area.convert("RGB")).min(2)
        readings = []
        # These cream-coloured HUD digits share the weekly counter's slash
        # and digit shapes; their blue channel peaks around 214.
        for cutoff in (145, 175):
            tile = Image.fromarray(np.uint8(brightness > cutoff) * 255)
            raw = self.digits(tile, (0, 0, *tile.size), "week", max_error=0.32)
            quota = numeric(raw or "", True)
            if not quota or not 0 <= quota[0] <= quota[1] or not quota[1]:
                return None
            readings.append(quota)
        return readings[0] if readings[0] == readings[1] else None

    def board_refresh(self, frame):
        # The HUD prints a single right-aligned white digit after the colon.
        # Surrounding scenery in the translucent panel can look like a second
        # numeral to OCR. Isolate the digit and match the existing 0–9 glyphs.
        left, top, right, bottom = REFRESH
        area = np.asarray(
            frame.crop((left - 10, top, right + 8, bottom)).convert("RGB")
        )
        brightness = area.min(2)
        readings = []
        # Downsampling softens the edge of these small white digits. Use two
        # levels that retain those edges, and require the same glyph at both.
        for cutoff in (165, 185):
            _, labels, stats, _ = cv2.connectedComponentsWithStats(
                np.uint8(brightness > cutoff)
            )
            candidates = [
                (i, x, y, w, h)
                for i, (x, y, w, h, size) in enumerate(stats)
                if i and 16 <= h <= 23 and 3 <= w <= 20 and size >= 30
            ]
            if len(candidates) != 1:
                return None
            i, x, y, w, h = candidates[0]
            if (
                abs(int(x + w) + left - 10 - 2466) > 4
                or abs(int(y + h) + top - 1370) > 3
            ):
                return None
            tile = Image.fromarray(np.uint8(labels == i) * 255)
            value = self.digits(tile, (0, 0, *tile.size), "qty", max_error=0.32)
            if value is None or not re.fullmatch(r"[0-9]", value):
                return None
            readings.append(int(value))
        return readings[0] if readings[0] == readings[1] else None

    def read(self, frame, board_scroll=0):
        scene = self.scene(frame)
        result = {"scene": scene}
        if scene == "unknown":
            return result
        fields = {}
        if scene == "market":
            weekly = week_box(frame)
            fields.update(income=("income", INCOME, False))
            rows = card_rows(frame)
            for i, row in enumerate(rows):
                for key, (box, light) in sale_boxes(row).items():
                    if key != "qty":
                        fields[i, key] = (key, box, light)
            txt = self.fields(frame, fields)
            products = []
            for i, (x, y, _, _) in enumerate(rows):
                badge = frame.crop((x + 336, y + 75, x + 421, y + 152))
                rise = self.change(badge)
                name = self.product_name(frame, x, y, txt[i, "name"])
                products.append(
                    asdict(
                        Product(
                            name,
                            self.market_count(
                                frame, sale_boxes(rows[i])["qty"][0], "qty"
                            ),
                            numeric(txt[i, "price"]),
                            rise,
                            x + 180,
                            y + 70,
                        )
                    )
                )
            week = self.market_count(frame, weekly, "week") if weekly else None
            result.update(
                products=products,
                week=week,
                income=numeric(txt["income"]),
                max_mode=difference(miniature(frame.crop(MAX_MODE)), self.refs["max"])
                < 12,
            )
        else:
            slots = {}
            heads = self.board_heads(frame)
            result["row_phase"] = heads[0][2] % 660 if heads else None
            for col, sx, sy in heads:
                if 285 + sy < 203 or 813 + sy > 1232:
                    continue
                row = max(0, round((sy + board_scroll) / 660))
                i = 4 * row + col
                aligned = (
                    frame.crop((sx, sy, frame.width + sx, frame.height + sy))
                    if sx or sy
                    else frame
                )
                centers = [cx + sx for cx in order_layout(aligned, col)]
                slots[i] = centers, sx, sy
                for key, (box, light) in order_boxes(col).items():
                    a, b, c, d = box
                    group = "order_name" if key == "name" else key
                    fields[i, key] = (group, (a + sx, b + sy, c + sx, d + sy), light)
                for j, cx in enumerate(centers):
                    fields[i, j] = (
                        "ratio",
                        (cx - 57, 653 + sy, cx + 57, 690 + sy),
                        False,
                    )
            txt = self.fields(frame, fields)
            orders = []
            for i, (centers, sx, sy) in slots.items():
                needs = []
                for j, cx in enumerate(centers):
                    ratio = self.board_number(
                        frame,
                        (cx - 61, 648 + sy, cx + 61, 696 + sy),
                        "ratio",
                        txt[i, j],
                    )
                    if ratio and ratio[1] > 0:
                        sig = miniature(
                            frame.crop((cx - 33, 588 + sy, cx + 33, 653 + sy)), (26, 26)
                        )
                        needs.append(
                            dict(asdict(Need(self.item(sig), *ratio, cx)), y=622 + sy)
                        )
                state = txt[i, "state"]
                if len(needs) != len(centers):
                    state = "材料数量未识别"
                offset = (0, 404, 807, 1210)[i % 4] + sx
                badge = np.asarray(
                    frame.crop((994 + offset, 415 + sy, 1107 + offset, 454 + sy)),
                    dtype=int,
                )
                red, green, blue = badge[:, :, 0], badge[:, :, 1], badge[:, :, 2]
                normal = ((blue - red > 38) & (blue - green > 12)).mean() > 0.22
                high = ((red - green > 28) & (green - blue > 36)).mean() > 0.22
                medium = ((blue - red > 18) & (red - green > 12)).mean() > 0.18
                tier = (
                    "普通" if normal else "高级" if high else "中级" if medium else ""
                )
                reward = self.board_number(
                    frame,
                    (991 + offset, 693 + sy, 1157 + offset, 750 + sy),
                    "reward",
                    txt[i, "reward"],
                )
                name = txt[i, "name"]
                single = len(centers) == len(needs) == 1
                if (
                    single
                    and name not in self.order_titles
                    and single_item_title(name) is None
                ):
                    _, box, _ = fields[i, "name"]
                    name = (
                        self.independent_single_title(frame.crop(box), needs[0]["item"])
                        or name
                    )
                if single and not needs[0]["item"]:
                    item = single_item_title(name)
                    if item and (
                        item not in self.items and item not in self.single_order_items
                        and any(
                            k.split(":")[1].split("#")[0] == item
                            for k, _ in self.groups.get("icon", [])
                        )
                    ):
                        needs[0]["item"] = item
                orders.append(
                    asdict(
                        Order(
                            i,
                            name,
                            reward,
                            state,
                            needs,
                            tier,
                            self.reward_up(frame, offset, sy),
                        )
                    )
                )
                orders[-1]["offset_x"] = sx
                orders[-1]["offset_y"] = sy
                orders[-1]["refreshable"] = self.refreshable(frame, offset, sy)
            result.update(
                orders=sorted(orders, key=lambda c: c["slot"]),
                quota=self.board_quota(frame),
                refresh=self.board_refresh(frame),
            )
        result["balance"] = self.balance(frame)
        return result


NUMBERS = {
    "price",
    "qty",
    "ratio",
    "reward",
    "week",
    "quota",
    "refresh",
    "income",
    "balance",
    "stock",
    "units",
    "ingredient",
}

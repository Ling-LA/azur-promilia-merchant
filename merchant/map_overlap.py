"""Read the stacked selection rows over an adventure map."""

from dataclasses import dataclass
from functools import cache
from math import ceil, floor, gcd
import re

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .vision import ASSETS

COMPLETE_NODE = re.compile(r"[\u3400-\u9fff]+[·．。•.,，]?(?:星脉节点|简易节点)")


def blue_core(rgb):
    # Activated nodes retain their saturated blue core on both the map and menu.
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return np.uint8((h >= 90) & (h <= 119) & (s >= 111) & (v >= 147)) * 255


@cache
def menu_node_core():
    with np.load(ASSETS / "waypoints.npz") as data:
        mask = blue_core(data["leaf"])
    x, y, width, height = cv2.boundingRect(mask)
    # The icon in the white menu strip is half the map marker's size.
    return cv2.resize(
        mask[y : y + height, x : x + width],
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv2.INTER_NEAREST,
    )


def has_menu_node_icon(frame, icon):
    left, top, _, _ = icon
    # Ignore the map behind the strip and the edge of the following label.
    core = blue_core(
        np.array(frame.crop((left + 20, top + 6, left + 67, top + 53)).convert("RGB"))
    )
    scores = cv2.matchTemplate(core, menu_node_core(), cv2.TM_CCORR_NORMED)
    return scores.max() >= 0.77


@dataclass(frozen=True)
class OverlapRow:
    xy: tuple[int, int]
    icon_box: tuple[int, int, int, int]
    label: str | None
    kind: str


def bar_edges(gray, sign):
    diff = np.zeros_like(gray, dtype=np.int16)
    diff[1:-1] = sign * (gray[2:].astype(np.int16) - gray[:-2])
    mask = np.uint8(diff >= 23)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 39), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [
        (x, y + h // 2, w) for x, y, w, h, _ in stats[1:] if 50 <= w <= 270 and h <= 5
    ]


def row_starts(frame):
    gray = np.asarray(frame.convert("L").resize((1024, 576), Image.Resampling.BILINEAR))
    tops = bar_edges(gray, 1)
    bottoms = bar_edges(gray, -1)
    rows = []
    for x, y, w in tops:
        for bx, by, bw in bottoms:
            if not (
                19 <= by - y <= 25
                and abs(bx - x) <= 18
                and min(x + w, bx + bw) - max(x, bx) >= 48
            ):
                continue
            left = min(x, bx)
            if left < 8 or x + 65 >= 1019:
                continue
            if np.median(gray[y + 3 : by - 2, left + 5 : left + 40]) < 175:
                continue
            interior = (gray[y + 4 : by - 3, left - 5 : left + 38] > 178).mean(
                axis=0
            ) >= 0.70
            runs = np.flatnonzero(
                np.convolve(interior.astype(int), np.ones(6, dtype=int), mode="valid")
                == 6
            )
            if not len(runs):
                continue
            left = left - 5 + int(runs[0])
            point = (int(left), int((y + by) // 2))
            if not any(
                abs(px - point[0]) < 12 and abs(py - point[1]) < 5 for px, py in rows
            ):
                rows.append(point)
            break
    # The menu's first tab extends a few pixels farther left than the rest.
    # Two uniform bars at the observed pitch distinguish it from local map
    # lettering. An ambiguous second list must not authorize a click.
    groups = []
    for row in sorted(rows, key=lambda p: p[1]):
        for group in groups:
            px, py = group[-1]
            if abs(row[0] - px) <= 13 and 26 <= row[1] - py <= 32:
                group.append(row)
                break
        else:
            groups.append([row])
    found = [g for g in groups if len(g) >= 2]
    return found[0] if len(found) == 1 else []


def sampling_grid(source, box):
    """Recover original glyph samples only when they reproduce the observed row."""
    if source.width <= 1600:
        sx, sy = source.width / 2560, source.height / 1440
        return source, (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy), sx
    if source.size != (2560, 1440):
        return None
    # normalize_frame uses PIL bicubic. Probe the common 16:9 input grids in a
    # small aligned tile; unrelated content/resolutions retain their native OCR.
    for width in (960, 1024, 1280, 1600, 1920):
        period = 2560 // gcd(2560, width)
        sx = width / 2560
        left, top = [(floor(v / period) - 2) * period for v in box[:2]]
        right, bottom = [(ceil(v / period) + 2) * period for v in box[2:]]
        tile = source.crop((left, top, right, bottom)).convert("L")
        pixels = np.asarray(tile, dtype=np.float32)
        size = (round(tile.width * sx), round(tile.height * sx))
        small = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC)
        for _ in range(3):
            projection = Image.fromarray(np.uint8(small.clip(0, 255))).resize(
                tile.size, Image.Resampling.BICUBIC
            )
            error = pixels - np.asarray(projection)
            small += cv2.resize(error, size, interpolation=cv2.INTER_CUBIC)
        restored = Image.fromarray(np.uint8(small.round().clip(0, 255)))
        projection = restored.resize(tile.size, Image.Resampling.BICUBIC)
        error = np.abs(pixels - np.asarray(projection))[10:-10, 10:-10]
        ink = pixels[10:-10, 10:-10] < 160
        if ink.sum() >= 60 and error[ink].mean() <= 1.0:
            x1, y1, x2, y2 = box
            bounds = (
                (x1 - left) * sx,
                (y1 - top) * sx,
                (x2 - left) * sx,
                (y2 - top) * sx,
            )
            return restored, bounds, sx
    return None


def compressed_waypoint(nav, grid):
    source, (x1, y1, x2, y2), sx = grid
    # Require the complete name (including the suffix) on two crops. Trim OCR
    # punctuation around the whole label, never substitute an uncertain glyph.
    samples = (
        (floor(x1), floor(y1), ceil(x2), floor(y2)),
        (floor(x1), ceil(y1), ceil(x2) - 1, ceil(y2) + 1),
    )
    names = []
    for bounds in samples:
        crop = source.crop(bounds).convert("L")
        scale = 2.4 / sx
        mask = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)),
            Image.Resampling.LANCZOS,
        ).filter(ImageFilter.UnsharpMask(2, 200, 2))
        text = "".join(w[0] for w in nav.r.ocr.words(mask)).strip(
            " 《》【】[]「」,，。"
        )
        if not COMPLETE_NODE.fullmatch(text):
            return None
        names.append(re.sub(r"[．。•.,，]", "·", text))
    return names[0] if names[0] == names[1] else None


def read_label(nav, frame, left, cy, source):
    # A wide crop extends into the unshaded map. Isolate the first complete
    # dark-text run on the row before OCR, including the full node suffix.
    start = left + 67
    end = min(2555, left + 430)
    area = np.asarray(
        frame.crop((start, cy - 20, end, cy + 26)).convert("L"), dtype=np.int16
    )
    bg = np.percentile(area, 88, axis=0)
    ink = (bg[None, :] - area[6:39] > 44) & (area[6:39] < 178)
    columns = np.flatnonzero(ink.sum(axis=0) >= 4)
    if not len(columns):
        return None
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 18) + 1)
    first = next((r for r in runs if r[-1] - r[0] >= 15), None)
    if first is None or first[0] > 31 or first[-1] >= area.shape[1] - 3:
        return None
    box = (
        max(start - 7, start + int(first[0]) - 12),
        cy - 18,
        start + int(first[-1]) + 13,
        cy + 25,
    )
    seen = list(nav.labels(frame, box))
    text = "".join(label for label, _ in seen)
    if not re.fullmatch(r"[\u3400-\u9fff·．。•.,，]{2,23}", text):
        text = nav.r.ocr.fields(frame, {"row": (box, False)})["row"]
    if text.endswith("节点") and box[2] - box[0] >= 135:
        grid = sampling_grid(source, box)
        if grid is not None:
            return compressed_waypoint(nav, grid)
    return text if re.fullmatch(r"[\u3400-\u9fff·．。•.,，]{2,23}", text) else None


def overlap_rows(frame, nav=None, *, item=None):
    """Return each row in 2560×1440 game coordinates, with optional exact OCR."""
    layout = row_starts(frame)
    if not layout:
        return ()
    full = (
        frame
        if frame.size == (2560, 1440)
        else frame.resize((2560, 1440), Image.Resampling.LANCZOS)
    )
    names = set()
    if nav is not None and isinstance(nav.r.groups, dict):
        names = {
            k.split(":", 1)[1].split("#", 1)[0] for k, _ in nav.r.groups.get("icon", ())
        }
    if item:
        names.add(item)
    rows = []
    for x, y in layout:
        left, cy = round(x * 2.5), round(y * 2.5)
        icon = (left - 9, cy - 30, left + 67, cy + 30)
        label = None
        kind = "unknown"
        if nav is not None:
            label = read_label(nav, full, left, cy, frame)
            if label and COMPLETE_NODE.fullmatch(label):
                label = re.sub(r"[．。•.,，]", "·", label)
                kind = "waypoint"
            elif label in names:
                kind = "resource"
            elif has_menu_node_icon(full, icon):
                # An icon can open a detail view but cannot supply a place name.
                kind, label = "waypoint_preview", None
        rows.append(OverlapRow((left + 136, cy), icon, label, kind))
    return tuple(rows)

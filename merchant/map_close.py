"""Locate visible map, world HUD and return buttons for verified navigation."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .daily_gift import GIFT_BOXES, GIFT_CLOSE, _detail, _references
from .map_overlap import row_starts
from .vision import ASSETS
from .window import normalize_frame


def world_minimap_button(frame):
    # The moving terrain and markers stay inside a fixed circular HUD rim.
    area = np.asarray(frame.crop((30, 10, 355, 310)).convert("L"))
    circles = cv2.HoughCircles(area, cv2.HOUGH_GRADIENT, 1, 60, param1=85, param2=37,
                               minRadius=111, maxRadius=134)
    if circles is not None:
        for x, y, _ in circles[0]:
            if abs(x - 164) <= 9 and abs(y - 153) <= 9:
                return round(float(x)) + 30, round(float(y)) + 10
    return None


@lru_cache(maxsize=2)
def _button_icon(filename):
    with Image.open(ASSETS / filename) as image:
        return np.array(image.convert("L"))


def world_menu_button(frame):
    """Locate the white spiral above the Esc keycap in the world HUD."""
    left, top = 35, 33
    crop = np.asarray(frame.crop((left, top, 101, 95)).convert("RGB"))
    mask = (crop.min(axis=2) > 208).astype(np.uint8) * 255
    ref = _button_icon("world-menu-icon.png")
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(mask, ref, cv2.TM_CCOEFF_NORMED))
    if score >= 0.78:
        return left + x + ref.shape[1] // 2, top + y + ref.shape[0] // 2
    return None


def buildings_back_button(frame):
    """Locate the curved return arrow on the building management page."""
    left, top = 2456, 29
    area = np.asarray(frame.crop((left, top, 2528, 92)).convert("L"))
    ref = _button_icon("buildings-back-arrow.png")
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED))
    if score >= 0.80:
        return left + x + ref.shape[1] // 2, top + y + ref.shape[0] // 2
    return None


@lru_cache(maxsize=1)
def _tracking_labels():
    with np.load(ASSETS / "map-keep-tracking.npz") as assets:
        return dict(assets)


def _tracking_label(frame, key, box, minimum):
    if not isinstance(frame, Image.Image) or frame.size != (2560, 1440):
        return None
    area = np.asarray(frame.crop(box).convert("L"))
    ref = _tracking_labels()[key]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED))
    if score >= minimum:
        return box[0] + x + ref.shape[1] // 2, box[1] + y + ref.shape[0] // 2
    return None


def tracking_banner_close(frame):
    return _tracking_label(frame, "banner_close", (1300, 177, 1570, 245), 0.86)


def keep_resource_tracking_button(frame):
    """Locate 取消 on the 取消采集物追踪 dialog, preserving the active target."""
    if (_tracking_label(frame, "title", (736, 560, 927, 607), 0.77)
            and _tracking_label(frame, "question", (900, 692, 1250, 736), 0.77)
            and _tracking_label(frame, "confirm", (1639, 854, 1721, 909), 0.84)):
        return _tracking_label(frame, "cancel", (1239, 854, 1321, 909), 0.84)
    return None


@lru_cache(maxsize=1)
def _catalog_entry():
    with Image.open(ASSETS / "map-catalog-entry.png") as image:
        return np.array(image.convert("L"))


def catalog_entry_button(frame):
    """Locate 采集物 on the free map, including when an overlap list is visible."""
    left, top = 2428, 916
    area = np.asarray(frame.crop((left, top, 2510, 991)).convert("L"))
    ref = _catalog_entry()
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED))
    if score >= 0.86:
        return left + x + ref.shape[1] // 2, top + y + ref.shape[0] // 2
    return None


@lru_cache(maxsize=1)
def _map_labels():
    with np.load(ASSETS / "navigation.npz") as assets:
        return (
            ((114, 34, 273, 94), assets["map0"], 0.44),  # 冒险地图
            ((2300, 1351, 2480, 1409), assets["map1"], 0.42),  # 世界地图
        )


def _map_titles_visible(frame, minimum=0.0):
    for box, label, cutoff in _map_labels():
        glyphs = cv2.Canny(np.asarray(frame.crop(box).convert("L")), 60, 140)
        if cv2.matchTemplate(glyphs, label, cv2.TM_CCORR_NORMED).max() < max(minimum, cutoff):
            return False
    return True


def map_close_button(frame):
    """Return the observed X centre in reference pixels, or None for a covered map."""
    if frame.size != (2560, 1440):
        if not frame.height or abs(frame.width / frame.height - 16 / 9) > 0.015:
            return None
        frame = normalize_frame(frame)
    if not _map_titles_visible(frame) or row_starts(frame):
        return None
    return top_right_close_button(frame)


def map_close_over_pin(frame):
    """Find the corner X when a resource portrait is visible behind two petals."""
    if frame.size != (2560, 1440) or not _map_titles_visible(frame, 0.62):
        return None
    x, y, right, bottom = GIFT_BOXES["gift_close"]
    margin = 6
    area = _detail(np.asarray(frame.crop(
        (x - margin, y - margin, right + margin, bottom + margin)
    ).convert("L")))
    ref = _references()["gift_close"]
    whole = cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED)
    if whole.max() < 0.60:
        return None
    # Compare each arm at the same translation. The two different diagonals
    # must both match, including a third visible fragment on the covered side.
    petals = []
    for top in (9, 40):
        for left in (9, 38):
            shape = ref[top : top + 25, left : left + 24]
            region = area[top : top + 25 + 2 * margin, left : left + 24 + 2 * margin]
            petals.append(cv2.matchTemplate(region, shape, cv2.TM_CCOEFF_NORMED))
    tl, tr, bl, br = petals
    matches = (
        (whole >= 0.60)
        & (np.maximum(tl, br) >= 0.86)
        & (np.maximum(tr, bl) >= 0.86)
        & ((np.asarray(petals) >= 0.55).sum(axis=0) >= 3)
    )
    if not matches.any():
        return None
    dy, dx = np.unravel_index(np.argmax(np.where(matches, whole, -1)), whole.shape)
    cx, cy = GIFT_CLOSE[0] + int(dx) - margin, GIFT_CLOSE[1] + int(dy) - margin
    centre = np.asarray(frame.crop((cx - 25, cy - 25, cx + 26, cy + 26)).convert("RGB"))
    if (centre.min(axis=2) > 208).mean() < 0.095:
        return None
    return cx, cy


def top_right_close_button(frame):
    """Locate the shared four-petal X on a normalized, independently identified page."""
    x, y, right, bottom = GIFT_BOXES["gift_close"]
    margin = 6
    region = frame.crop((x - margin, y - margin, right + margin, bottom + margin))
    area = _detail(np.asarray(region.convert("L")))
    shapes = _references()
    matches = [
        cv2.minMaxLoc(cv2.matchTemplate(area, shapes[key], cv2.TM_CCOEFF_NORMED))
        for key in ("gift_close", "gift_close_hover")
    ]
    _, score, _, (left, top) = max(matches, key=lambda hit: hit[1])
    if score < 0.74:
        return None
    cx, cy = GIFT_CLOSE[0] + left - margin, GIFT_CLOSE[1] + top - margin
    centre = np.asarray(frame.crop((cx - 25, cy - 25, cx + 26, cy + 26)).convert("RGB"))
    if (centre.min(axis=2) > 208).mean() < 0.095:
        return None
    return cx, cy

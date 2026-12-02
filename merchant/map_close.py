"""Locate the visible top-right close button on the free adventure map."""

from functools import lru_cache

import cv2
import numpy as np

from .daily_gift import GIFT_BOXES, GIFT_CLOSE, _detail, _references
from .map_overlap import row_starts
from .vision import ASSETS
from .window import normalize_frame


@lru_cache(maxsize=1)
def _map_labels():
    with np.load(ASSETS / "navigation.npz") as assets:
        return (
            ((114, 34, 273, 94), assets["map0"], 0.44),  # 冒险地图
            ((2300, 1351, 2480, 1409), assets["map1"], 0.42),  # 世界地图
        )


def map_close_button(frame):
    """Return the observed X centre in reference pixels, or None for a covered map."""
    if frame.size != (2560, 1440):
        if not frame.height or abs(frame.width / frame.height - 16 / 9) > 0.015:
            return None
        frame = normalize_frame(frame)
    for box, label, minimum in _map_labels():
        glyphs = cv2.Canny(np.asarray(frame.crop(box).convert("L")), 60, 140)
        if cv2.matchTemplate(glyphs, label, cv2.TM_CCORR_NORMED).max() < minimum:
            return None
    if row_starts(frame):
        return None
    return top_right_close_button(frame)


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

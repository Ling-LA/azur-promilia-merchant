from functools import lru_cache

import cv2
import numpy as np

from .vision import ASSETS


GIFT_CLOSE = (2491, 60)
GIFT_BOXES = {
    "gift_suffix": (452, 238, 633, 305),  # 的礼赠
    "gift_heading": (193, 129, 612, 230),  # 来自星海
    "gift_open": (291, 248, 397, 276),  # 永久开放
    "gift_close": (2456, 22, 2527, 96),
}


def _detail(gray):
    gray = gray.astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 3.5)


@lru_cache(maxsize=1)
def _references():
    with np.load(ASSETS / "daily_gift.npz") as data:
        return {key: _detail(data[key]) for key in data}


def daily_gift_open(frame):
    """Confirm the event lettering and its ordinary or expanded close button."""
    refs = _references()

    def matches(key, threshold, *variants):
        x, y, right, bottom = GIFT_BOXES[key]
        gray = np.asarray(
            frame.crop((x - 5, y - 5, right + 5, bottom + 5)).convert("L")
        )
        area = _detail(gray)
        return any(
            cv2.matchTemplate(area, refs[ref], cv2.TM_CCOEFF_NORMED).max() >= threshold
            for ref in (key, *variants)
        )

    return (
        matches("gift_suffix", 0.73)
        and (matches("gift_open", 0.70) or matches("gift_heading", 0.72))
        and matches("gift_close", 0.80, "gift_close_hover")
    )


def daily_gift_page(frame):
    # Claimed days form a contiguous dark prefix. Use the card headers rather
    # than the moving character or the unclaimed cards' animated gold outlines.
    levels = [
        np.median(np.asarray(frame.crop((x - 36, 1180, x + 36, 1215)).convert("L")))
        for x in (798, 954, 1109, 1265, 1421, 1577, 1733)
    ]
    claimed = sum(level < 155 for level in levels)
    if all(level < 155 for level in levels[:claimed]) and all(
        level > 194 for level in levels[claimed:]
    ):
        return claimed
    return None

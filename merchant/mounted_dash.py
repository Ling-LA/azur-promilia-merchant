"""Recognise the ready mounted dash and a tracked badge in its forward corridor."""

from functools import lru_cache
from math import ceil, hypot

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS

MAX_DASHES_PER_POINT = 4
# One full, unobstructed dash closed a recorded 32 m target to 13 m.
MEASURED_DASH_METRES = 19
MAX_WORLD_DASHES = 8


@lru_cache(maxsize=1)
def _ready_icon():
    with Image.open(ASSETS / "mounted-dash-ready.png") as icon:
        return np.asarray(icon.convert("L"))


def dash_ready(frame):
    if frame.size != (2560, 1440):
        return False
    rgb = np.asarray(frame.crop((2408, 1294, 2483, 1346)).convert("RGB"))
    silhouette = np.uint8((rgb.min(2) > 160) & (np.ptp(rgb, axis=2) < 85)) * 255
    return cv2.matchTemplate(silhouette, _ready_icon(), cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.82


def stable_target(first, second):
    return (
        first is not None and second is not None
        and first.metres is not None and second.metres is not None
        and abs(first.metres - second.metres) <= 2
        and hypot(first.x - second.x, first.y - second.y) <= 45
    )


def moving_target(first, second):
    """Retain a moving portrait between captures without authorizing a dash."""
    return (
        first is not None and second is not None
        and first.metres is not None and second.metres is not None
        and abs(first.metres - second.metres) <= 8
        and hypot(first.x - second.x, first.y - second.y) <= 200
    )


def world_dash_budget(start_metres):
    return min(MAX_WORLD_DASHES, max(1, ceil(start_metres / MEASURED_DASH_METRES)))


def near_forward_target(mark):
    return (MEASURED_DASH_METRES - 5 <= mark.metres <= MEASURED_DASH_METRES + 4
            and abs(mark.x - 1280) <= 135 and abs(mark.y - 720) <= 115)


def forward_target(mark, remaining=MAX_WORLD_DASHES):
    if remaining <= 0:
        return False
    if mark.metres < 16:
        return near_forward_target(mark)
    if mark.metres > 65:
        return abs(mark.x - 1280) <= 100 and 480 <= mark.y <= 920
    return 16 <= mark.metres <= 65 and abs(mark.x - 1280) <= 220 and 180 <= mark.y <= 1080


def full_forward_step(start, end):
    return (
        16 <= start.metres - end.metres <= 22
        and abs(end.x - start.x) <= 180
        and abs(end.y - start.y) <= 220
    )


def final_target(mark, landing):
    return (
        stable_target(mark, landing) and MEASURED_DASH_METRES - 5 <= mark.metres <= MEASURED_DASH_METRES + 4
        and abs(mark.x - 1280) <= 285 and abs(mark.y - 720) <= 110
    )


def close_dash_receipt(start, trace):
    """Confirm a near landing through intervening badge positions and HUD ranges."""
    if (len(trace) < 3 or not stable_target(trace[-2], trace[-1])
            or max(trace[-2].metres, trace[-1].metres) > 6):
        return None
    previous = start
    minimum = start.metres
    advances = 0
    unread_at = None
    for mark in trace:
        if mark is None or hypot(mark.x - previous.x, mark.y - previous.y) > 200:
            return None
        previous = mark
        if mark.metres is None:
            if unread_at is not None and hypot(mark.x - unread_at.x, mark.y - unread_at.y) > 8:
                return None
            if unread_at is None:
                unread_at = mark
            continue
        unread_at = None
        change = minimum - mark.metres
        if not -1 <= change <= 8:
            return None
        if change > 0:
            advances += 1
            minimum = mark.metres
    return trace[-1] if advances >= 2 and start.metres - minimum >= 8 else None

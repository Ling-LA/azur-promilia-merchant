from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


PROFILE_LANDMARKS = {
    "title": (139, 35, 213, 76),  # 好友
    "tab": (34, 410, 134, 518),  # selected friends tab
    "add": (394, 1334, 539, 1388),  # 添加好友
    "info": (917, 61, 1170, 113),  # INFORMATION
    "back": (1425, 40, 1490, 110),  # profile's left arrow
}


def _detail(gray):
    gray = np.asarray(gray, dtype=np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 3)


@lru_cache(maxsize=1)
def _references():
    with np.load(ASSETS / "friend_profile.npz") as bank:
        return {key: _detail(bank[key]) for key in PROFILE_LANDMARKS}


def friend_panel_state(frame):
    """Distinguish the confirmed profile, an obscured world view, and unrelated screens."""
    if not isinstance(frame, Image.Image) or frame.size != (2560, 1440):
        return None
    refs = _references()

    def printed(key):
        x, y, r, b = PROFILE_LANDMARKS[key]
        area = _detail(frame.crop((x - 4, y - 4, r + 4, b + 4)).convert("L"))
        return cv2.matchTemplate(area, refs[key], cv2.TM_CCOEFF_NORMED).max() >= 0.68

    title, info = printed("title"), printed("info")
    if not (title or info):
        return None
    tab, add, back = printed("tab"), printed("add"), printed("back")
    if title and info and tab and add and back:
        return "friend_profile"
    if (title and tab and add) or (info and back and (title or tab or add)):
        # The world shortcuts behind a still-open list are visible even while
        # its profile animates out. Wait for the pane to clear without input.
        return "unknown"
    return None


def friend_profile_open(frame):
    return friend_panel_state(frame) == "friend_profile"

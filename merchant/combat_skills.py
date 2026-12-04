"""Conservatively recognise cooldown numbers on the default PC skill bar."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


@lru_cache(maxsize=1)
def _samples():
    with np.load(ASSETS / "skill_cooldowns.npz") as data:
        return dict(data)


_CENTRES = {"Q": 41, "E": 106, "R": 171}


def _skill_bar(frame):
    if (
        not isinstance(frame, Image.Image)
        or abs(frame.width / frame.height - 16 / 9) > 0.04
    ):
        return None
    scale = frame.width / 1280
    region = tuple(round(n * scale) for n in (1055, 615, 1260, 710))
    crop = (
        frame.crop(region).convert("RGB").resize((205, 95), Image.Resampling.BILINEAR)
    )
    rgb = np.asarray(crop)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    strokes = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    refs = _samples()

    def recognised_key(key):
        x = _CENTRES[key]
        slot = strokes[73:88, x - 8 : x + 8]
        score = cv2.matchTemplate(slot, refs["key_" + key], cv2.TM_CCOEFF_NORMED).max()
        return score >= 0.67

    if not recognised_key("E") or not recognised_key("R"):
        return None
    if recognised_key("Q"):
        return rgb, ("Q", "E", "R")
    # On this PC layout the same slot can be labelled Shift (dodge), with
    # separate E and R skills. A mounted HUD shares neither pair of labels.
    shift = cv2.matchTemplate(
        strokes[72:89, 27:59], refs["key_Shift"], cv2.TM_CCOEFF_NORMED
    )
    if shift.max() >= 0.75:
        return rgb, ("E", "R")
    return None


def on_foot_skills_visible(frame):
    return _skill_bar(frame) is not None


def skill_buttons(frame):
    bar = _skill_bar(frame)
    if bar is None:
        return {}
    return {key: (2 * (1055 + _CENTRES[key]), 1318) for key in bar[1]}


def cooldown_skills(frame):
    """Return only keys with a verified timer. Unreadable timers are left to the client."""
    bar = _skill_bar(frame)
    if bar is None:
        return set()
    rgb, keys = bar

    # The cooldown digits are white even when the skill artwork is coloured.
    # Limit matching to the centre of each button, at the timer's font size.
    white = np.uint8((rgb.min(2) > 146) & (np.ptp(rgb, axis=2) < 44)) * 255
    timers = [t for label, t in _samples().items() if label.startswith("seconds_")]
    cooling = set()
    for key in keys:
        x = _CENTRES[key]
        centre = white[37:51, x - 8 : x + 9]
        if any(
            cv2.matchTemplate(centre, t, cv2.TM_CCOEFF_NORMED).max() >= 0.76
            for t in timers
        ):
            cooling.add(key)
    return cooling

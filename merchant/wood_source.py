from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


def _strokes(gray):
    # The game blends the card with the world. Retain the local dark glyphs.
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))


@lru_cache(maxsize=1)
def _references():
    with Image.open(ASSETS / "wood_source_captions.png") as atlas:
        names = ("派派树", "秋橡树", "欣叶树")
        rows = np.vsplit(np.asarray(atlas), len(names))
    return [
        (name, _strokes(gray if sigma == 0 else cv2.GaussianBlur(gray, (0, 0), sigma)))
        for name, gray in zip(names, rows)
        for sigma in (0, 0.8, 1.25)
    ]


def wood_source_caption(frame, dy=0):
    """Read only this interaction-row caption on a normalized 2560×1440 frame.

    dy is the vertical offset from the reference baseline (y=760), in pixels.
    The F selector can move between rows. A name does not establish which
    row is selected, the F key, range, work mode or material yield.
    """
    if frame.size != (2560, 1440):
        return None
    gray = np.asarray(frame.crop((1601, 738 + dy, 1728, 780 + dy)).convert("L"))
    if np.median(gray) < 135:
        return None
    ink = _strokes(gray)
    best_score = 0.79
    best = None
    for name, ref in _references():
        # Unselected rows are inset a further 11 pixels within the list.
        scores = cv2.matchTemplate(ink[:, :100], ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, pos = cv2.minMaxLoc(scores)
        if score > best_score:
            best_score, best = score, (name, ref, pos)
    if best is None:
        return None
    name, ref, (x, y) = best
    height, width = ref.shape
    found = ink[y : y + height, x : x + width]
    contrast = np.percentile(found, 90)
    trailing = ink[y : y + height, x + width : x + width + 22]
    if contrast < 30 or np.percentile(trailing, 95) > max(15, contrast * 0.40):
        return None
    # A shared final 树 cannot identify the name. Test each character and the
    # middle character's left radical independently at the same alignment.
    for start, end in ((0, 23), (23, 46), (23, 34), (46, 69)):
        score = cv2.matchTemplate(
            found[:, start:end], ref[:, start:end], cv2.TM_CCOEFF_NORMED
        )[0, 0]
        if score < 0.73:
            return None
    return name


def _soft_edges(edges):
    # Two edges from a softened small client can land one reference pixel apart.
    return cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 1.1)


@lru_cache(maxsize=1)
def _icon_references():
    with np.load(ASSETS / "navigation.npz") as refs:
        icons = {"pickup": refs["pickup_icon"], "axe": refs["axe_icon"]}
    with Image.open(ASSETS / "interaction_pickaxe.png") as image:
        icons["pickaxe"] = np.asarray(image)
    return {name: _soft_edges(icon) for name, icon in icons.items()}


def resource_interaction_icon(frame, dy=0):
    """Read the resource glyph in one HUD row: pickup, axe, pickaxe, or ''.

    As with wood_source_caption, dy is an offset from the reference baseline.
    Callers verify the F selector and caption separately before acting.
    """
    if frame.size != (2560, 1440):
        return ""
    gray = np.asarray(frame.crop((1531, 736 + dy, 1593, 783 + dy)).convert("L"))
    if np.percentile(gray, 85) < 150:
        return ""
    edges = _soft_edges(cv2.Canny(gray, 35, 78))
    matches = []
    for name, ref in _icon_references().items():
        scores = cv2.matchTemplate(edges, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, pos = cv2.minMaxLoc(scores)
        matches.append((score, name, pos))
    matches.sort(reverse=True)
    score, name, (x, y) = matches[0]
    # The normal option is 11px right of the highlighted option. Both align
    # with the same baseline and have a dark glyph on a light card background.
    if (
        score < 0.70
        or score - matches[1][0] < 0.16
        or min(abs(x - 11), abs(x - 22)) > 3
        or abs(y - 7) > 3
    ):
        return ""
    glyph = gray[y : y + 32, x : x + 34]
    dark, light = np.percentile(glyph, (10, 85))
    return name if light - dark >= 45 else ""

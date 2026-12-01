from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


@lru_cache(maxsize=1)
def _one_metre_text():
    # Only the white ink from the two HUD characters is stored in this mask.
    with Image.open(ASSETS / "field-one-metre.png") as image:
        ink = np.asarray(image.convert("L"), dtype=np.float32) / 255
    rim = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    ref = cv2.GaussianBlur(1.65 * ink - 0.65 * rim, (0, 0), 1.4)
    ref -= cv2.GaussianBlur(ref, (0, 0), 3)
    return ref[8:30, 12:24], ref[16:31, 23:42]


def one_metre_label(frame, x, y):
    """Recover the complete centred '1m' label when its small arches soften."""
    tile = frame.crop((x - 20, y + 32, x + 33, y + 69))
    gray = np.asarray(tile.convert("RGB")).min(2)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray > 182))
    # The numeral survives as a distinct bright stroke even when its unit is
    # unreadable by line OCR. A second adjacent digit rules out a 1m label.
    strokes = [
        (left, top, w, h)
        for left, top, w, h, area in stats[1:]
        if 3 <= w <= 17 and 14 <= h <= 23 and area >= 24
    ]
    if not any(
        12 <= left <= 17 and 8 <= top <= 14 and 4 <= w <= 9
        for left, top, w, h in strokes
    ):
        return False
    # A preceding character can join the avatar's pale hair at the ordinary
    # contrast but still has its own bright core on the number baseline.
    for level in (182, 214):
        if level != 182:
            _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray > level))
        if any(
            left < 12
            and left + w >= 8
            and 3 <= w <= 17
            and 14 <= h <= 23
            and 8 <= top <= 15
            and 25 <= top + h <= 32
            and area >= 24
            for left, top, w, h, area in stats[1:]
        ):
            return False
    image = gray.astype(np.float32)
    contrast = image - cv2.GaussianBlur(image, (0, 0), 3)
    numeral, unit = _one_metre_text()
    # Both printed characters must align at one translation relative to the
    # tracked portrait. Matching only the final digit can shorten 11m to 1m.
    one = cv2.matchTemplate(contrast[6:32, 9:27], numeral, cv2.TM_CCOEFF_NORMED)
    m = cv2.matchTemplate(contrast[14:33, 20:45], unit, cv2.TM_CCOEFF_NORMED)
    return bool(np.any((one >= 0.77) & (m >= 0.60) & (one + m >= 1.50)))

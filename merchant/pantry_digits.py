"""Read the satiety badge and full stock number on a dining inventory card."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS, separate_stock_digits


@lru_cache(maxsize=1)
def _effect_samples():
    # The pantry header has a centred "+value" over a gold pill. Samples
    # contain the suffix through the end of the number at each client scale.
    with np.load(ASSETS / "pantry_effects.npz") as bank:
        return {int(key): bank[key] for key in bank}


def pantry_digits(reader, frame, index):
    """Return independent fallback readings, leaving unfamiliar shapes unknown."""
    x = 190 * index
    header = np.asarray(frame.crop((539 + x, 1200, 582 + x, 1222)))[:, :, 2]
    effects = set()
    for value, samples in _effect_samples().items():
        for ref in samples:
            _, score, _, (left, top) = cv2.minMaxLoc(
                cv2.matchTemplate(header, ref, cv2.TM_CCOEFF_NORMED)
            )
            if score < 0.975:
                continue
            patch = header[top : top + ref.shape[0], left : left + ref.shape[1]]
            error = cv2.absdiff(patch, ref)
            # Keep the rightmost digit decisive even if the plus sign or
            # the end of the label matches and a different number follows.
            if error.mean() <= 3.5 and error[:, 20:37].mean() <= 4:
                effects.add(value)
                break

    badge = np.asarray(frame.crop((482 + x, 1334, 595 + x, 1363))).min(2)
    readings = []
    for cutoff in (115, 145, 155, 165):
        glyphs = separate_stock_digits(badge > cutoff)
        tile = Image.fromarray(np.uint8(glyphs) * 255)
        raw = reader.digits(tile, (0, 0, *tile.size), "qty", max_error=0.36)
        if raw and raw.isdecimal():
            readings.append(int(raw))
    count = readings[0] if len(readings) >= 3 and len(set(readings)) == 1 else None
    effect = effects.pop() if len(effects) == 1 else None
    return effect, count if count else None

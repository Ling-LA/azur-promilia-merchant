"""Identify the four workshop slots without touching occupied rows."""

import cv2
import numpy as np
from functools import lru_cache
from PIL import Image

from .vision import ASSETS


@lru_cache(maxsize=1)
def _claim_basket_masks():
    with Image.open(ASSETS / "workshop_claim_basket.png") as ref:
        mask = np.asarray(ref.convert("L"))
    # The basket pulses in place on a finished stack.
    return tuple(cv2.resize(mask, None, fx=scale, fy=scale) for scale in (0.9, 1, 1.1, 1.2, 1.3))


def claim_basket(frame, slot):
    """Find the white basket inside the gold corner of this completed row."""
    left, top = 539 + 4 * slot, 721 + 131 * slot
    tile = np.asarray(frame.crop((left, top, left + 90, top + 73)).convert("RGB"))
    white = np.uint8(cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) >= 214) * 255
    for ref in _claim_basket_masks():
        scores = cv2.matchTemplate(white, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < 0.71:
            continue
        height, width = ref.shape
        surrounding = tile[y:y + height, x:x + width].astype(int)
        gold = ((surrounding[:, :, 0] - surrounding[:, :, 2] > 70)
                & (surrounding[:, :, 1] - surrounding[:, :, 2] > 34))
        if gold.mean() >= 0.24:
            return left + x + width // 2, top + y + height // 2
    return None


def icon(frame, slot, margin=0):
    x, y = 314 + 4 * slot, 780 + 131 * slot
    return np.asarray(frame.crop((x - margin, y - margin, x + 40 + margin, y + 40 + margin)).convert("RGB"))


def matches_selected_art(frame, slot):
    # Compare the inside of the small queue icon against the larger artwork
    # beside the exact recipe title. The card and queue have different borders.
    small = icon(frame, slot)[2:-2, 2:-2]
    if small.std(axis=(0, 1)).max() < 20:
        return False
    card = np.asarray(frame.crop((1980, 320, 2215, 515)).convert("RGB"))
    for scale in (0.48, 0.52, 0.55, 0.57, 0.60, 0.65, 0.71):
        large = cv2.resize(card, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(large, small, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score >= 0.86 and cv2.absdiff(large[y:y + 36, x:x + 36], small).mean() < 15:
            return True
    return False


class WorkshopQueueIcons:
    def __init__(self, ledger):
        with np.load(ASSETS / "workshop_queue_icons.npz") as bank:
            self.refs = dict(bank)
        self.ledger = ledger
        if ledger is not None:
            for name, blob in ledger.workshop_icons():
                if len(blob) == 4800:
                    self.refs[name] = np.frombuffer(blob, dtype=np.uint8).reshape(40, 40, 3)

    def identify(self, frame, slot):
        tile = icon(frame, slot, 8)
        candidates = []
        for name, ref in self.refs.items():
            score = cv2.matchTemplate(tile, ref, cv2.TM_SQDIFF_NORMED)
            error, _, (x, y), _ = cv2.minMaxLoc(score)
            difference = cv2.absdiff(tile[y:y + 40, x:x + 40], ref).mean()
            if error < 0.026 and difference < 13:
                candidates.append(name)
        return candidates[0] if len(candidates) == 1 else None

    def learn(self, item, frame, slot):
        if item not in self.refs:
            sample = icon(frame, slot)
            if sample.std(axis=(0, 1)).max() >= 14:
                self.ledger.learn_workshop_icon(item, sample.tobytes())
                self.refs[item] = sample

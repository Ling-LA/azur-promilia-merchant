"""Read newly displayed material quantities in the world's left-hand loot feed."""

import re
import time
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from .gather_catalogue import catalogue_names
from .ocr import OCRUnavailable


_BOX = (101, 764, 385, 1040)
_CLEAR_SECONDS = 0.35


class _Row(NamedTuple):
    amount: int
    top: int
    shape: np.ndarray


def _strip(frame):
    if (
        not isinstance(frame, Image.Image)
        or not frame.height
        or abs(frame.width / frame.height - 16 / 9) > 0.015
    ):
        return None
    if frame.size == (2560, 1440):
        return frame.crop(_BOX).convert("RGB")
    x, y, right, bottom = _BOX
    box = (
        x * frame.width / 2560,
        y * frame.height / 1440,
        right * frame.width / 2560,
        bottom * frame.height / 1440,
    )
    return frame.convert("RGB").resize(
        (right - x, bottom - y), Image.Resampling.BICUBIC, box=box
    )


def _strokes(strip):
    # Bright colored and white labels both retain a local luminance edge
    # even as the transparent background changes during movement.
    light = np.asarray(strip).max(axis=2)
    return cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))


def _visible(strokes, samples):
    """Match each physical row at most once even if identical entries scroll up."""
    used = []
    total = 0
    for amount, _, shape in samples:
        scores = cv2.matchTemplate(
            strokes[:, : min(strokes.shape[1], shape.shape[1] + 18)],
            shape,
            cv2.TM_CCOEFF_NORMED,
        )
        for centre in used:
            top = centre - shape.shape[0] // 2
            scores[max(0, top - 14) : max(0, top + 15)] = -1
        _, score, _, (_, top) = cv2.minMaxLoc(scores)
        if score >= 0.75:
            used.append(top + shape.shape[0] // 2)
            total += amount
    return total


def _unread_rows(strokes, known):
    # A nearly identical caption can show a different final digit. OCR has
    # already determined the quantity on these physical lines.
    if not known:
        return strokes
    remaining = strokes.copy()
    for row in known:
        remaining[row.top : row.top + row.shape.shape[0]] = 0
    return remaining


class DropObserver:
    """Call baseline just before F, then observe world frames for new units."""

    def __init__(self, item, ocr):
        self.ocr = ocr
        names = "|".join(re.escape(name) for name in sorted(catalogue_names(item)))
        self.pattern = re.compile(r"(?:" + names + r")[×xX]([1-9][0-9]{0,4}|[lI])")
        self.armed = False
        self.baseline_ink = None
        self.baseline_units = 0
        self.peak = 0
        self.samples = []
        self.last_pixels = None
        self.lower = None

    def _read(self, strip, strokes):
        try:
            words = self.ocr.words(
                strip.resize(
                    (strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS
                )
            )
        except OCRUnavailable:
            return None
        if not isinstance(words, (tuple, list)):
            return None
        lines = []
        for word, x, y, w, h in sorted(words, key=lambda box: box[2] + box[4] / 2):
            if not (10 <= h <= 77):
                continue
            centre = y + h / 2
            if not lines or centre - lines[-1][0] > 22:
                lines.append((centre, []))
            lines[-1][1].append((x, y, w, h, word))
        samples = []
        for _, line in lines:
            line.sort()
            if not 0 <= line[0][0] <= 26:
                continue
            match = self.pattern.fullmatch("".join(w[4] for w in line).replace(" ", ""))
            if not match:
                continue
            # In this numeric suffix Windows OCR also renders a narrow 1 as l/I.
            amount = 1 if match[1] in ("l", "I") else int(match[1])
            top = max(0, min(w[1] for w in line) // 2 - 3)
            bottom = min(strip.height, max(w[1] + w[3] for w in line) // 2 + 4)
            right = min(strip.width, max(w[0] + w[2] for w in line) // 2 + 3)
            shape = strokes[top:bottom, :right].copy()
            if shape.size and shape.std() >= 6:
                samples.append(_Row(amount, top, shape))
        return samples

    def baseline(self, frame):
        self.armed = False
        strip = _strip(frame)
        if strip is None:
            return
        strokes = _strokes(strip)
        samples = self._read(strip, strokes)
        if samples is None:
            return
        self.armed = True
        self.baseline_ink = _unread_rows(strokes, samples)
        self.baseline_units = sum(row.amount for row in samples)
        self.last_pixels = strip.tobytes()
        self.lower = None
        # OCR can miss a fading line while the actual letters remain visible.
        self.peak = self.baseline_units + _visible(self.baseline_ink, self.samples)
        if samples or not self.peak:
            self.samples = samples

    def observe(self, frame):
        if not self.armed:
            return 0
        strip = _strip(frame)
        if strip is None:
            return 0
        pixels = strip.tobytes()
        if pixels == self.last_pixels:
            # A still world can show the same shortened list across multiple
            # game ticks. OCR and the old glyphs already agreed on the change.
            if (
                self.lower is not None
                and time.monotonic() - self.lower[2] >= _CLEAR_SECONDS
            ):
                self.peak, self.samples, _ = self.lower
                self.lower = self.baseline_ink = None
            return 0
        strokes = _strokes(strip)
        samples = self._read(strip, strokes)
        if samples is None:
            return 0
        self.last_pixels = pixels
        if samples and self.baseline_ink is not None:
            self.peak = max(
                self.peak, self.baseline_units + _visible(self.baseline_ink, samples)
            )
            self.baseline_ink = None
        total = sum(row.amount for row in samples)
        if total < self.peak:
            remaining = total + _visible(_unread_rows(strokes, samples), self.samples)
            if remaining >= self.peak:
                self.lower = None  # The missing OCR rows are still drawn.
            elif self.lower is None or self.lower[0] != remaining:
                retained = samples if total == remaining else self.samples
                self.lower = remaining, retained, time.monotonic()
            elif time.monotonic() - self.lower[2] >= _CLEAR_SECONDS:
                self.peak, self.samples, _ = self.lower
                self.lower = self.baseline_ink = None
            return 0
        self.lower = None
        new = total - self.peak
        self.peak = total
        self.samples = samples
        return new

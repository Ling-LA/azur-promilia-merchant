"""Compare the printed caption of a resource interaction without naming it."""

import base64
import binascii

import cv2
import numpy as np

from .window import normalize_frame
from .wood_source import _strokes, resource_interaction_icon


PREFIX = "glyph1/"
_MAX_GLYPHS = 11


def caption_signature(frame, dy=0):
    """Capture the text at a resource row's fixed position, independent of OCR."""
    if frame.size != (2560, 1440):
        if not frame.height or abs(frame.width / frame.height - 16 / 9) > 0.015:
            return None
        frame = normalize_frame(frame)
    # Bright terrain and atelier lists can resemble a row of dark lettering.
    # Only make an identity for text beside a recognised resource action.
    if not resource_interaction_icon(frame, dy):
        return None
    x, y = (1611 if dy == 0 else 1622), 746 + dy
    # Most highlighted and unhighlighted letters start one or two pixels after
    # this origin. Keep six pixels of padding when comparing softened clients.
    limit = round((_MAX_GLYPHS + 1) * 23.5)
    gray = np.asarray(frame.crop((x - 6, y - 6, x + limit + 6, y + 30)).convert("L"))
    paper = gray[[0, 1, 2, -3, -2, -1], 6:-6]
    if np.percentile(paper[:, :23], 15) < 145:
        return None
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.5)
    strokes = _strokes(blurred)
    # Grass and wings can show through the right of the card. The actual glyphs
    # retain a dark core even on the observed translucent 1024-pixel client.
    ink = np.where(gray[6:-6, 6:-6] <= 182, strokes[6:-6, 6:-6], 0)
    if not np.any((ink[:, :7] >= 9).sum(axis=0) >= 3):
        return None
    for count in range(_MAX_GLYPHS + 1):
        start, end = round(count * 23.5), round((count + 1) * 23.5)
        strength = np.percentile(ink[:, start:end], 90)
        if strength <= 7:
            break
        if strength < 11 or np.percentile(paper[:, start:end], 15) < 145:
            return None
    else:
        return None
    if not count:
        return None
    # Store a small quantized image. Retaining the margin lets the same caption
    # move between the selected line and a lower line without requiring an
    # exact binary mask or a particular background.
    width = round(count * 23.5)
    raw = gray[:, : width + 12].astype(np.float32)
    dark_core = np.clip((200 - raw) / 30, 0, 1)
    body = cv2.GaussianBlur(strokes[:, : width + 12] * dark_core, (0, 0), 0.85)
    body = cv2.resize(body, (12 * count + 6, 18), interpolation=cv2.INTER_AREA)
    peak = float(np.percentile(body, 98))
    if peak < 10:
        return None
    levels = np.rint(np.minimum(body / (1.25 * peak), 1.0) * 15).astype(np.uint8)
    packed = (levels[:, ::2] << 4) | levels[:, 1::2]
    return PREFIX + base64.b64encode(packed.tobytes()).decode("ascii")


def _unpack(value):
    if not isinstance(value, str) or not value.startswith(PREFIX):
        return None
    encoded = value[len(PREFIX) :]
    if not 216 <= len(encoded) <= 144 * _MAX_GLYPHS + 72 or (len(encoded) - 72) % 144:
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return None
    count = (len(encoded) - 72) // 144
    width = 12 * count + 6
    if len(raw) != 18 * width // 2:
        return None
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(18, width // 2)
    levels = np.empty((18, width), dtype=np.uint8)
    levels[:, ::2], levels[:, 1::2] = packed >> 4, packed & 15
    cells = levels[2:-2, 3:-3].reshape(14, count, 12)
    return levels if np.all(cells.std(axis=(0, 2)) >= 0.6) else None


def _matches(a, b):
    # Both signatures have the same number of complete printed cells. Compare
    # the full line and every individual glyph at one common alignment.
    ref = a[1:-1, 1:-1]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(b, ref, cv2.TM_CCOEFF_NORMED))
    if score < 0.81:
        return False
    aligned = b[y : y + ref.shape[0], x : x + ref.shape[1]]
    for left in range(2, ref.shape[1] - 2, 12):
        char = ref[:, left : left + 12]
        other = aligned[:, left : left + 12]
        if cv2.matchTemplate(other, char, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.73:
            return False
    return True


def same_caption(first, second):
    """Check printed equality at the selected row or an unselected row."""
    a, b = _unpack(first), _unpack(second)
    return (
        a is not None
        and b is not None
        and a.shape == b.shape
        and _matches(a, b)
        and _matches(b, a)
    )

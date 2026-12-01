import cv2
import numpy as np
from PIL import Image


KEY_BOX = (1428, 732, 1485, 789)
ROW_STEP = 72
KEY_COLUMN = (
    KEY_BOX[0],
    KEY_BOX[1] - 4 * ROW_STEP,
    KEY_BOX[2],
    KEY_BOX[3] + 4 * ROW_STEP,
)


def selected_key_offset(column, refs):
    """Locate a unique F key in the interaction column, in reference pixels."""
    if not isinstance(column, Image.Image) or column.size != (57, 57 + 8 * ROW_STEP):
        return None
    if not isinstance(refs, dict) or not all(
        key in refs for key in ("pickup_key", "ground_key")
    ):
        return None
    area = cv2.Canny(np.asarray(column.convert("L")), 60, 140)
    # In all saved captures the F stencil starts at (18,18), or (20,19)
    # for the smaller ground template. Only count matches centred on the key.
    scores = [
        cv2.matchTemplate(area[:, 14:46], refs[key], cv2.TM_CCORR_NORMED)
        for key in ("pickup_key", "ground_key")
    ]
    selected = None
    for i in range(9):
        top = i * ROW_STEP
        score = max(float(s[top + 15 : top + 24, 1:10].max()) for s in scores)
        if score <= 0.72 and (
            score < 0.28
            or not soft_pickup_key(column.crop((0, top, 57, top + 57)), refs)
        ):
            continue
        if selected is not None:
            return None
        selected = (i - 4) * ROW_STEP
    return selected


def _keycap_visible(gray):
    # The circular keycap has a lighter rim outside its shaded interior.
    # Sample separate arcs so a single scenery edge cannot supply the outline.
    angles = np.deg2rad(np.arange(0, 360, 10)).reshape(6, 6, 1)
    radii = np.array([11, 12, 16, 17])
    rows = np.rint(28.5 + np.sin(angles) * radii).astype(int)
    cols = np.rint(28.5 + np.cos(angles) * radii).astype(int)
    shades = gray[rows, cols].mean(axis=1)
    contrast = shades[:, 2:].mean(axis=1) - shades[:, :2].mean(axis=1)
    return np.count_nonzero(contrast >= 12) >= 3


def _f_shape(binary, reference):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (7 <= w <= 13 and 11 <= h <= 18):
            continue
        if abs(x + w / 2 - 29.5) > 3 or abs(y + h / 2 - 28.5) > 3:
            continue
        component = np.float32(labels[y : y + h, x : x + w] == label)
        shape = cv2.resize(component, (11, 15), interpolation=cv2.INTER_AREA)
        overlap = (shape * reference).sum()
        if overlap < 0.80 * np.sqrt(shape.sum() * reference.sum()):
            continue
        if (
            shape[1:4, 5:8].mean() >= 0.30
            and shape[6:9, 5:8].mean() >= 0.36
            and shape[10:14, 1:3].mean() >= 0.40
        ):
            # E has a lower bar. P/R close the space between the two arms.
            ink = cv2.resize(
                binary[y : y + h, x : x + w].astype(np.float32),
                (11, 15),
                interpolation=cv2.INTER_AREA,
            )
            if ink[4:6, 6:9].mean() <= 0.21 and ink[10:14, 6:9].mean() <= 0.14:
                return True
    return False


def soft_pickup_key(crop, refs):
    """Identify the selected row's white F and round keycap in its fixed HUD crop."""
    if not isinstance(crop, Image.Image):
        return False
    w, h = crop.size
    if abs(w - h) > 1 or not (18 <= min(w, h) and max(w, h) <= 57):
        return False
    template = refs.get("pickup_key")
    if template is None or template.shape != (20, 22):
        return False
    if crop.size != (57, 57):
        crop = crop.resize((57, 57), Image.Resampling.BICUBIC)
    gray = np.asarray(crop.convert("L"))
    low, high = np.percentile(gray[19:41, 17:42], (30, 99))
    if high - low < 40 or not _keycap_visible(gray):
        return False

    # The existing pickup template contains the full, closed F outline. Trim
    # the keycap outside that outline, then compare the filled character.
    contours, _ = cv2.findContours(
        template[3:18, 6:17], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    reference = np.zeros((15, 11), np.uint8)
    cv2.drawContours(reference, contours, -1, 1, cv2.FILLED)
    votes = 0
    for fraction in (0.48, 0.54, 0.60, 0.66):
        mask = np.uint8(gray > low + fraction * (high - low))
        if _f_shape(mask, reference):
            votes += 1
            if votes == 2:
                return True
    return False

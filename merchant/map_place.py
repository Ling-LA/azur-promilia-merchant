"""Recognise an open adventure-map information panel without choosing its action."""

import cv2
import numpy as np

from .window import normalize_frame


def empty_terrain_point(before, after):
    """Find an unmarked patch, away from the info sheet, HUD and map footer."""
    box = (600, 330, 1500, 1040)
    a, b = (np.asarray(frame.crop(box).convert("RGB")) for frame in (before, after))
    radius = 26
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    low = cv2.erode(np.minimum(a, b), kernel)
    high = cv2.dilate(np.maximum(a, b), kernel)
    contrast = (high - low).max(axis=2)
    contrast[(high.max(axis=2) < 28) | (low.min(axis=2) > 238)] = 255
    interior = contrast[radius:-radius, radius:-radius]
    score, _, (x, y), _ = cv2.minMaxLoc(interior)
    if score <= 64:
        return box[0] + radius + x, box[1] + radius + y
    return None


def _gray(frame, box):
    return np.asarray(frame.crop(box).convert("L"))


def _zoom_controls(frame):
    # Only the plus has a dark vertical stroke above and below the crossbar.
    for x, plus in ((1005, False), (1555, True)):
        if np.median(_gray(frame, (x - 7, 1341, x + 8, 1345))) > 115:
            return False
        vertical = np.median(_gray(frame, (x - 1, 1335, x + 2, 1339)))
        paper = np.median(_gray(frame, (x - 10, 1333, x - 5, 1338)))
        if paper < 165 or (vertical < 135) != plus:
            return False
    return True


def map_place_panel(nav, frame):
    """Detect the shared map details page. A match only supports leaving it."""
    if frame.size != (2560, 1440):
        if not frame.height or abs(frame.width / frame.height - 16 / 9) > 0.015:
            return False
        frame = normalize_frame(frame)
    # The information sheet, its location strip and its footer stay fixed while
    # the terrain moves. The free map's illustrated footer and the editor's
    # split create buttons fail these independent controls.
    if (_gray(frame, (2320, 920, 2400, 1220)) > 188).mean() < 0.85:
        return False
    button = _gray(frame, (1980, 1309, 2480, 1316)) < 115
    if button.mean() < 0.95 or button[:, 228:270].mean() < 0.88:
        return False
    if (_gray(frame, (2050, 1319, 2430, 1351)) > 155).mean() < 0.013:
        return False
    location = _gray(frame, (1980, 154, 2480, 159))
    if (location < 135).mean() < 0.90:
        return False
    location_name = _gray(frame, (2072, 155, 2400, 186))
    if (location_name > 170).mean() < 0.025:
        return False
    heading = _gray(frame, (2025, 60, 2478, 115))
    if not 0.018 <= (heading < 148).mean() <= 0.42:
        return False

    from .waypoint import adventure_map

    if adventure_map(nav, frame):
        return True
    # On the small live frame an overlapping terrain label softened the title.
    # Both independently located zoom signs must accompany that weaker match.
    return _zoom_controls(frame) and nav.landmark(
        frame, "map0", (114, 34, 273, 94), threshold=0.40
    )

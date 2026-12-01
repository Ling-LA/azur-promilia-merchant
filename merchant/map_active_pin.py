"""Find a pulsing resource pin to inspect while the named map track is still active."""

from math import hypot

import cv2
import numpy as np

from .nearby import MapResource, _resource_pin, map_player


def _portrait_score(rgb, sprite, x, y):
    # The golden pulse can saturate most of the portrait's red channel. Compare
    # the variation in each channel separately against catalogue art on paper.
    best = 0.0
    for size in (30, 34, 38):
        scale = size / max(sprite.mask.shape)
        dims = tuple(max(2, round(v * scale)) for v in sprite.mask.shape[::-1])
        width, height = dims
        model = cv2.resize(sprite.rgb, dims, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(sprite.mask, dims, interpolation=cv2.INTER_AREA)
        model[mask < 128] = (242, 229, 196)
        left, top = x - width // 2, y - height // 2
        tile = rgb[top - 5 : top + height + 6, left - 5 : left + width + 6]
        score = np.zeros((12, 12), np.float32)
        for channel in range(3):
            if model[:, :, channel].std() >= 3:
                score += cv2.matchTemplate(
                    tile[:, :, channel], model[:, :, channel], cv2.TM_CCOEFF_NORMED
                )
        best = max(best, float(score.max() / 3))
    return best


def active_pin_candidates(frame, sprite):
    """Return map coordinates for read-only detail checks by a caller with a named banner.

    The interior gold pulse also surrounds the player. Only an ordinary named
    resource detail can confirm which pin is tracked. Coordinates are in the
    same normalized 2560×1440 space as nearby_resources.
    """
    rgb = np.asarray(frame.convert("RGB"))
    small = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    red, green, blue = cv2.split(small)
    gold = np.uint8((red > 235) & (green > 175) & (blue < 140))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    matches = []
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        if not (
            30 <= width <= 62 and 30 <= height <= 62 and 0.82 <= width / height <= 1.22
        ):
            continue
        # Sample the ring instead of accepting a yellow paper centre or title.
        gy, gx = np.ogrid[:height, :width]
        radius = ((gx + 0.5 - width / 2) / (width / 2)) ** 2 + (
            (gy + 0.5 - height / 2) / (height / 2)
        ) ** 2
        ring = (radius >= 0.69**2) & (radius <= 1.0)
        if gold[top : top + height, left : left + width][ring].mean() < 0.38:
            continue
        x, y = 2 * left + width, 2 * top + height + 5
        if not (65 < x < frame.width - 65 and 65 < y < frame.height - 65):
            continue
        if _resource_pin(frame, x, y) and _portrait_score(rgb, sprite, x, y) >= 0.44:
            matches.append((x, y))
    if not matches:
        return []
    player = map_player(frame)
    if player is None:
        return []
    candidates = []
    for x, y in matches:
        distance = hypot(x - player[0], y - player[1])
        if distance > 48:
            candidates.append(MapResource(x, y, distance))
    return sorted(candidates, key=lambda point: (point.distance_px, point.y, point.x))

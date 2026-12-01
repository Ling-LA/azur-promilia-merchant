"""Read the game's white, two-dotted enemy bearings from a world frame."""

from itertools import combinations

import cv2
import numpy as np
from PIL import Image


def star_bearing(pixels, dots, centre, area):
    """Fit the star body in a coordinate system defined by the two dots."""
    first, second = dots
    span = np.linalg.norm(second - first)
    if not 18 <= span <= 45 or not 0.085 <= area / span**2 <= 0.20:
        return None
    middle = (first + second) / 2
    across = (second - first) / span
    along = np.array([-across[1], across[0]])
    relative = (pixels - middle) / span
    x, y = relative @ across, relative @ along
    if y.max() < -y.min():
        y, along = -y, -along
    # All four tips are required. The long, thin tip points to the enemy;
    # the other three extend roughly a quarter of the dot-to-dot distance.
    if not (
        0.14 <= -x.min() <= 0.38
        and 0.14 <= x.max() <= 0.38
        and 0.13 <= -y.min() <= 0.35
        and 0.34 <= y.max() <= 0.85
        and y.max() > 1.4 * -y.min()
        and abs(x.mean()) < 0.055
    ):
        return None
    tip = x[y >= y.max() * 0.72]
    sides = y[(x < x.min() * 0.74) | (x > x.max() * 0.74)]
    if np.max(np.abs(tip)) > 0.10 or np.max(np.abs(sides)) > 0.16:
        return None
    # The two lateral rays line up with their white dots. Decorative UI
    # stars can have similar tips with unrelated highlights on either side.
    middle_ray = x[(y >= -0.09) & (y <= 0.03)]
    if len(middle_ray) < 2 or np.ptp(middle_ray) < 0.80 * np.ptp(x):
        return None
    # The overlay points away from the centre of the viewport. This keeps
    # inward-pointing skill artwork and text outside the direction result.
    radial = middle - centre
    if along @ radial < 0.55 * np.linalg.norm(radial):
        return None
    error = abs(area / span**2 - 0.135) + abs(x.mean()) + abs(np.mean(tip))
    return error, (float(along[0]), float(along[1]))


def enemy_directions(frame):
    """Return visible enemy bearings as (dx, dy) screen-space unit vectors.

    Right is +x and down is +y. Bearings follow each star's long tip,
    perpendicular to its dot pair. The closest shape matches come first.
    """
    if abs(frame.width / frame.height - 16 / 9) > 0.04:
        return ()
    if frame.size == (2560, 1440):
        frame = frame.reduce(2)
    elif frame.size != (1280, 720):
        frame = frame.resize((1280, 720), Image.Resampling.BILINEAR)
    rgb = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"))
    white = cv2.inRange(rgb, (219, 219, 219), (255, 255, 255))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(white)
    widths, heights, areas = stats[:, 2], stats[:, 3], stats[:, 4]
    dots = centres[(areas >= 2) & (areas <= 15) & (widths <= 5) & (heights <= 5)]
    stars = np.flatnonzero(
        (areas >= 50)
        & (areas <= 265)
        & (widths >= 8)
        & (heights >= 8)
        & (widths <= 44)
        & (heights <= 44)
    )
    found = []
    for label in stars:
        # F2 itself contains a white star. The upper-right shortcut row is
        # fixed game UI, even when its background resembles the open world.
        if centres[label, 0] > 820 and centres[label, 1] < 72:
            continue
        delta = dots - centres[label]
        distance = np.sum(delta * delta, axis=1)
        neighbours = dots[(distance >= 8**2) & (distance <= 25**2)]
        if len(neighbours) < 2:
            continue
        x, y, w, h, area = stats[label]
        rows, cols = np.where(labels[y : y + h, x : x + w] == label)
        pixels = np.column_stack((cols + x, rows + y))
        matches = []
        for pair in combinations(neighbours, 2):
            match = star_bearing(pixels, pair, (640, 360), area)
            if match is not None:
                matches.append(match)
        if matches:
            found.append(min(matches))
    return tuple(direction for _, direction in sorted(found))

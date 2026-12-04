"""Locate the player and rank visible resource pins on the normalized game map."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass(frozen=True)
class MapResource:
    x: int
    y: int
    distance_px: float


def player_arrow(frame, *, edge_pointer=False):
    """Return the unique map arrow's position and its normalized forward direction."""
    rgb = np.asarray(frame.convert("RGB"))
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    gold = np.uint8((r > 212) & (g > 151) & (g - b > 63) & (r - b > 96) & (r - g > 8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(gold)
    found = []
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if not (22 <= w <= 42 and 22 <= h <= 42 and 245 <= area <= 445):
            continue
        px, py = round(cx), round(cy)
        if not (30 < px < frame.width - 30 and 30 < py < frame.height - 30):
            continue
        tile = rgb[py - 26 : py + 27, px - 26 : px + 27].astype(np.int16)
        tr, tg, tb = tile.transpose(2, 0, 1)
        # The arrow's tail has a small brown diamond cut into an ivory rim.
        # The rim, rather than the surrounding orange pulse, rotates with it.
        brown = np.uint8(
            (tr > 84)
            & (tr < 200)
            & (tr - tg > 19)
            & (tg - tb > 8)
            & (tg < 150)
            & (tb < 100)
        )
        _, _, holes, points = cv2.connectedComponentsWithStats(brown)
        ivory = (tb > 155) & (tg > 187) & (tr > 206) & (tr - tb < 80)
        yy, xx = np.ogrid[:53, :53]
        for (_, _, hw, hh, pixels), (hx, hy) in zip(holes[1:], points[1:]):
            if not (
                7 <= hw <= 17
                and 7 <= hh <= 17
                and 35 <= pixels <= 85
                and 8 <= hypot(hx - 26, hy - 26) <= 19
            ):
                continue
            d = (xx - hx) ** 2 + (yy - hy) ** 2
            if ivory[(d >= 28) & (d <= 75)].mean() < 0.53:
                continue
            # The filled triangle's centroid is roughly two pixels forward
            # of the player's position at the centre of the pulse.
            position = (round(cx + 0.14 * (hx - 26)), round(cy + 0.14 * (hy - 26)))
            dx, dy = cx - (px + hx - 26), cy - (py + hy - 26)
            length = hypot(dx, dy)
            found.append((position, (dx / length, dy / length)))
            break
    if len(found) != 1:
        return None
    position, direction = found[0]
    x, y = position
    # After following an off-screen pin the original player can be kilometres
    # outside the viewport. The game pins their gold arrow to a dark medallion
    # on the 100px screen rail. Its screen coordinates cannot rank resources.
    on_rail = (
        min(
            abs(x - 100),
            abs(x - (frame.width - 100)),
            abs(y - 100),
            abs(y - (frame.height - 100)),
        )
        <= 4
    )
    pointer = False
    if on_rail and min(x, y, frame.width - x, frame.height - y) >= 57:
        angles = np.arange(32) * (2 * np.pi / 32)
        dx, dy = np.cos(angles), np.sin(angles)
        inner = rgb[
            y + np.rint(46 * dy).astype(int), x + np.rint(46 * dx).astype(int)
        ].mean(1)
        outer = rgb[
            y + np.rint(56 * dy).astype(int), x + np.rint(56 * dx).astype(int)
        ].mean(1)
        pointer = np.median(inner) < 145 and (outer - inner > 10).mean() >= 0.60
    if edge_pointer:
        return (position, direction) if pointer else None
    return None if on_rail else (position, direction)


def map_player(frame, *, edge_pointer=False):
    """Return a unique player position, or its offscreen pointer when requested."""
    arrow = player_arrow(frame, edge_pointer=edge_pointer)
    return arrow[0] if arrow is not None else None


def _resource_pin(frame, x, y):
    tile = np.asarray(frame.crop((x - 31, y - 30, x + 32, y + 39)), dtype=np.int16)
    r, g, b = tile.transpose(2, 0, 1)
    paper = (r > 174) & (g > 158) & (b > 118) & (r - b >= 9) & (r - b < 96)
    yy, xx = np.ogrid[-30:39, -31:32]
    radius_squared = (yy - 1) ** 2 + xx**2
    ring = (radius_squared >= 17**2) & (radius_squared <= 22**2)
    # The same portrait also appears in selection menus. Map pins have
    # an ivory disc and a pointed stem below it, with terrain on each side.
    return (
        paper[ring].mean() >= 0.50
        and paper[54:59, 27:36].mean() >= 0.46
        and max(paper[55:60, 16:22].mean(), paper[55:60, 41:47].mean()) < 0.67
    )


def nearby_resources(frame, sprite):
    """Visible pins of this catalogue item, nearest to the player first."""
    player = map_player(frame)
    if player is None:
        return []
    hits = sprite.matches(frame, (20, 28, 2520, 1390), (30, 34, 38), 96)
    overlay_boxes = (
        (16, 10, 290, 100),
        (35, 170, 445, 275),
        (1010, 156, 1420, 258),
        (2050, 14, 2550, 112),
        (2380, 755, 2550, 1150),
        (45, 1060, 250, 1382),
        (933, 1295, 1610, 1395),
        (2185, 1210, 2550, 1430),
    )
    resources = []
    for _, x, y in hits:
        if any(
            left <= x <= right and top <= y <= bottom
            for left, top, right, bottom in overlay_boxes
        ):
            continue
        if _resource_pin(frame, x, y):
            resources.append(MapResource(x, y, hypot(x - player[0], y - player[1])))
    return sorted(resources, key=lambda p: (p.distance_px, p.y, p.x))

"""Positions of visible market cards, independent of item art and hover effects."""

import cv2
import numpy as np

from .vision import card_rows


def market_position(frame):
    cards = []
    for x, y, _, _ in card_rows(frame):
        title = np.asarray(frame.crop((x + 12, y + 10, x + 245, y + 60)).convert("L"))
        if title.std() < 9:
            return ()
        cards.append((x, y, cv2.resize(title, (116, 25), interpolation=cv2.INTER_AREA)))
    return tuple(cards)


def same_market_position(before, after):
    if not before or len(before) != len(after):
        return False
    for (x, y, title), (other_x, other_y, other_title) in zip(before, after):
        if x != other_x or abs(y - other_y) > 3:
            return False
        # The quantity badge determines the row baseline. Its edge can shift
        # a pixel with anti-aliasing even when the printed name stays still.
        name = title[2:-2, 2:-2]
        if cv2.matchTemplate(other_title, name, cv2.TM_CCOEFF_NORMED).max() < 0.85:
            return False
    return True


def market_first_row_aligned(position):
    return bool(position and position[0][0] == 875 and abs(position[0][1] - 348) <= 4)


def market_last_row_clipped(position):
    # A complete price ends 149 pixels below the card header.
    return bool(position and position[-1][1] + 149 >= 1160)

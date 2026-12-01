"""Identify items which are already in the collection station's output grid."""

from functools import lru_cache
import math

import cv2
import numpy as np

from .station_preview import cell, dividers, panel_visible
from .vision import ASSETS


def icon(frame, box):
    rgb = np.asarray(frame.crop(box).convert("RGB")).copy()
    if max(rgb.shape[:2]) > 120:
        scale = 120 / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    if rgb.std(axis=(0, 1)).max() < 5:
        return None
    mask = np.zeros((h, w), np.uint8)
    bg = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        rgb, mask, (3, 3, w - 6, h - 6), bg, bg.copy(), 2, cv2.GC_INIT_WITH_RECT
    )
    mask %= 2
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, width, height, area = stats[largest]
    if min(width, height) < 15 or not 0.10 <= area / (w * h) <= 0.85:
        return None
    crop = np.s_[y : y + height, x : x + width]
    alpha = (
        cv2.resize(
            np.float32(labels[crop] == largest), (64, 64), interpolation=cv2.INTER_AREA
        )
        > 0.8
    )
    pixels = cv2.resize(rgb[crop], (64, 64), interpolation=cv2.INTER_AREA)
    return pixels, alpha, width / height


def same_icon(a, b):
    if a is None or b is None:
        return False
    left, m, aspect = a
    right, n, other_aspect = b
    if abs(math.log(aspect / other_aspect)) > 0.13:
        return False
    shared = m & n
    if shared.sum() < 550 or shared.sum() / (m | n).sum() < 0.86:
        return False
    error = cv2.absdiff(left, right).mean(2)
    if error[shared].mean() > 19:
        return False
    # Closely related materials may share their top edge and central pattern.
    # Require colour agreement across the entire visible sprite as well.
    for rows in (slice(0, 32), slice(32, 64)):
        for cols in (slice(0, 32), slice(32, 64)):
            region = shared[rows, cols]
            if region.sum() >= 75 and error[rows, cols][region].mean() > 28:
                return False
    return True


@lru_cache(maxsize=1)
def known_outputs():
    path = ASSETS / "station_output.npz"
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {
            name: (data[name], data[name + ":mask"], float(data[name + ":aspect"]))
            for name in data
            if ":" not in name
        }


def empty_paper(frame, box):
    paper = np.asarray(frame.crop(box).convert("RGB").resize((16, 12)))
    return paper.min() > 170 and paper.std(axis=(0, 1)).max() < 8


def output_grid(frame):
    cards = []
    empty = incomplete = False
    # Three complete rows are visible. A full viewport can have further cards
    # below it. An empty suffix after the contiguous cards marks the end.
    for row in range(3):
        dy = row * 220
        for column in range(6):
            dx = column * 201
            footer = np.asarray(
                frame.crop((899 + dx, 491 + dy, 1035 + dx, 523 + dy)).convert("RGB")
            )
            if (footer.min(2) > 175).mean() > 0.90:
                if empty_paper(frame, (894 + dx, 345 + dy, 1054 + dx, 479 + dy)):
                    empty = True
                else:
                    incomplete = True
                continue
            if (footer.max(2) < 145).mean() <= 0.65:
                incomplete = True
                continue
            if empty:
                incomplete = True
            cards.append(icon(frame, (894 + dx, 332 + dy, 1054 + dx, 482 + dy)))
    # The next row is clipped by the viewport. Visible artwork there invalidates
    # the apparent end of the list, even when an earlier row looked empty.
    if empty and not incomplete:
        for column in range(6):
            dx = column * 201
            if not empty_paper(frame, (895 + dx, 1000, 1049 + dx, 1034)):
                incomplete = True
                break
    return cards, empty and not incomplete


def named_output(cards, complete, refs, item):
    found = False
    for observed in cards:
        names = {name for name, sample in refs if same_icon(observed, sample)}
        if len(names) != 1:
            return None
        found |= names == {item}
    return found if complete else None


def inspect_output(fac, frame, item, reference=None):
    """True for a named item in the actual grid, False for a proven absence."""
    if not item or fac.scene(frame) != "gather":
        return None
    refs = list(known_outputs().items())
    if reference is not None:
        if fac.scene(reference) != "details":
            return None
        # One and two wrapped lines of description shift the item's heading.
        # The whole title still lies above the first description on both pages.
        titles = fac.values(
            reference,
            {
                "wide": ((1090, 450, 1790, 551), False),
                "compact": ((1092, 457, 1430, 540), False),
            },
        )
        if item not in titles.values() or any(
            name != item and name in known_outputs() for name in titles.values()
        ):
            return None
        portrait = icon(reference, (638, 595, 890, 823))
        if any(name != item and same_icon(portrait, sample) for name, sample in refs):
            return None
        refs.append((item, portrait))
    cards, complete = output_grid(frame)
    if not complete:
        return None
    result = named_output(cards, complete, refs, item)
    if result is not None or not panel_visible(frame):
        return result
    # The same sprite may also be shown against the dark catalogue panel.
    # Its label can identify unfamiliar output cards without another UI visit.
    gray = frame.convert("L")
    for end in dividers(frame):
        for x in (466, 682):
            name, status = cell(fac.reader.ocr, gray, x, end)
            if name and status == "available":
                refs.append((name, icon(frame, (x - 51, end - 169, x + 51, end - 73))))
    return named_output(cards, complete, refs, item)

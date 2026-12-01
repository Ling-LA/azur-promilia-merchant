"""Read the scrollable output catalogue of the currently open gathering station."""

from dataclasses import dataclass
from functools import lru_cache
import re

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


@dataclass(frozen=True)
class PreviewResult:
    status: str
    names: tuple[str, ...]
    complete: bool


@lru_cache(maxsize=1)
def references():
    with np.load(ASSETS / "station_preview.npz") as data:
        return dict(data)


def dividers(frame):
    rgb = np.asarray(frame.crop((550, 713, 588, 1205)).convert("RGB"), dtype=int)
    bg = np.median(rgb[:, :10, 0], axis=1)
    extent = (rgb[:, 10:, 0] > bg[:, None] + 17).sum(axis=1)
    points = np.flatnonzero(extent >= 10)
    groups = np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
    diamonds = [713 + round(float(row.mean())) for row in groups if 3 <= len(row) <= 13]
    pairs = [(a, b) for a, b in zip(diamonds, diamonds[1:]) if 201 <= b - a <= 213]
    if not pairs:
        return []
    a, b = pairs[0]
    return [end for k in range(-1, 4) if 875 <= (end := a + (b - a) * k) <= 1220]


def similarity(area, ref):
    return float(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED).max())


def panel_visible(frame):
    area = np.asarray(frame.crop((463, 657, 682, 714)).convert("L"))
    return similarity(area, references()["header:preview"]) >= 0.82


def more_below(frame, last):
    if last + 8 >= 1198:
        return False
    for x in (466, 682):
        crop = frame.crop((x - 87, last + 8, x + 87, 1204))
        tile = np.asarray(crop.convert("L"))
        if np.mean(tile > 122) > 0.034 and np.count_nonzero(tile > 122) > 70:
            return True
        # The orchard's next row can show only the dark tops of blue and
        # pink fruit. A contiguous coloured sprite on the grey card is
        # evidence that some of the next row is still below the viewport.
        rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
        coloured = np.uint8(np.ptp(rgb, axis=2) > 30)
        components = cv2.connectedComponentsWithStats(coloured)[2][1:]
        if any(w >= 12 and h >= 7 and area >= 75 for _, _, w, h, area in components):
            return True
    return False


def whole_name(ocr, gray, x, end):
    # The second line may contain only “·水”. Strip UI spacing but retain the
    # complete name and element suffix when the game has wrapped it.
    tile = gray.crop((x - 101, end - 98, x + 101, end - 33))
    upper = np.asarray(gray.crop((x - 99, end - 94, x + 99, end - 66)))
    outer = np.hstack((upper[:, :48], upper[:, -48:]))
    wrapped = np.count_nonzero(outer > 125) > 12
    results = []
    for mode in (tile, tile.point(lambda p: 255 if p > 150 else 0)):
        words = ocr.words(
            mode.resize((mode.width * 3, mode.height * 3), Image.Resampling.LANCZOS)
        )
        lines = []
        for word, px, py, *_ in sorted(words, key=lambda w: (w[2], w[1])):
            word = re.sub(r"\s", "", word).replace("．", "·").replace("。", "·")
            if not re.fullmatch(r"[\u3400-\u9fff·]+", word):
                continue
            if lines and abs(lines[-1][0] - py) < 16:
                lines[-1][1].append((px, word))
            else:
                lines.append((py, [(px, word)]))
        read = "".join(w for _, row in lines for _, w in sorted(row))
        results.append(read if not wrapped or len(lines) >= 2 else "")
    if results[0] == results[1] and re.fullmatch(
        r"[\u3400-\u9fff][\u3400-\u9fff·]{1,17}", results[0]
    ):
        return results[0]
    # A wrapped first line extends beyond the central item sprite. In that
    # case a tight crop would return just the trailing word (e.g. 波蛋).
    if wrapped:
        return None
    narrow = ocr.fields(
        gray,
        {
            "line": ((x - 95, end - 80, x + 95, end - 35), True),
            "tight": ((x - 87, end - 71, x + 87, end - 37), True),
        },
    )
    name = narrow["line"]
    if (
        name == narrow["tight"]
        and re.fullmatch(r"[\u3400-\u9fff]{2,5}", name)
        and (name in results or not any(results))
    ):
        return name
    return None


def cell(ocr, gray, x, end):
    image = np.asarray(gray.crop((x - 102, end - 105, x + 102, end - 27)))
    scores = sorted(
        (
            (similarity(image, ref), name)
            for name, ref in references().items()
            if ":" not in name
        ),
        reverse=True,
    )
    name = None
    if scores[0][0] >= 0.84 and scores[0][0] - scores[1][0] >= 0.045:
        name = scores[0][1]
    elif scores[0][0] >= 0.7:
        # A scrolling row can move its two lines by a few different pixels.
        # Require both complete lines to match the same name; the shared
        # second line 波蛋 cannot distinguish the two egg rarities on its own.
        lines = sorted(
            (
                min(similarity(image[:45], ref[:25]), similarity(image[27:], ref[34:])),
                label,
            )
            for label, ref in references().items()
            if ":" not in label and len(ref) >= 54
        )
        if lines[-1][0] >= 0.84 and lines[-1][0] - lines[-2][0] >= 0.10:
            name = lines[-1][1]
    elif np.mean(cv2.Canny(image, 35, 90) > 0) < 0.012 and image.std() < 10:
        icon = np.asarray(gray.crop((x - 60, end - 179, x + 60, end - 91)))
        if icon.std() < 12 and np.mean(cv2.Canny(icon, 35, 90) > 0) < 0.018:
            return "", "empty"
    if name is None:
        name = whole_name(ocr, gray, x, end)
    footer = np.asarray(gray.crop((x - 104, end - 42, x + 104, end + 3)))
    evidence = {
        k: similarity(footer, v)
        for k, v in references().items()
        if k.startswith("footer:")
    }
    if evidence["footer:锁"] >= 0.83:
        state = "locked"
    elif any(score >= 0.80 for key, score in evidence.items() if key != "footer:锁"):
        state = "available"
    else:
        state = "unknown"
    return name, state


def edges(frame):
    gray = np.asarray(frame.crop((344, 719, 798, 1207)).convert("L"))
    return cv2.Canny(cv2.resize(gray, (227, 244), interpolation=cv2.INTER_AREA), 38, 92)


def shift_down(before, after):
    # A short strip at the top of the new viewport also existed in the older
    # viewport. Keep enough overlap to verify continuous row coverage.
    part = after[23:66, 3:-3]
    if np.count_nonzero(part) < 65:
        return None
    scores = cv2.matchTemplate(before[23:240], part, cv2.TM_CCORR_NORMED)
    _, score, _, (_, y) = cv2.minMaxLoc(scores)
    return 2 * y if score >= 0.52 else None


def at_rest(before, after):
    for top in (35, 125):
        part = after[top : top + 70, 4:-4]
        if (
            np.count_nonzero(part) > 40
            and similarity(before[top - 2 : top + 72], part) < 0.65
        ):
            return False
    return True


def describe_preview(fac, frame, item, *, expected_station=None):
    names = {}

    def result(status, complete=False):
        return PreviewResult(
            status, tuple(dict.fromkeys(n for n, _ in names.values() if n)), complete
        )

    def read_in_place(image, expected=None):
        for attempt in range(3):
            if not panel_visible(image):
                return None
            current = fac.station_name(image, "gather")
            if current:
                if expected and current != expected:
                    return None
                expected = current
                if dividers(image):
                    return image, current
            if attempt < 2:
                fac.game.sleep(0.15)
                image = fac.game.frame()
        return None

    first_page = read_in_place(frame, expected_station) if item else None
    if first_page is None:
        return result("unknown")
    frame, station = first_page

    def scroll(ticks):
        fac.game.scroll(466, 957, ticks)
        fac.game.sleep(0.35)
        page = read_in_place(fac.game.frame(), station)
        return page[0] if page else None

    top_stops = 0
    for _ in range(10):
        nxt = scroll(14)
        if nxt is None:
            return result("unknown")
        top_stops = top_stops + 1 if at_rest(edges(frame), edges(nxt)) else 0
        frame = nxt
        if top_stops >= 2:
            break
    else:
        return result("unknown")
    first = min(dividers(frame))
    if not 901 <= first <= 929:
        return result("unknown")
    shift = stops = 0
    for _ in range(48):
        gray = frame.convert("L")
        for end in dividers(frame):
            row = round((end + shift - first) / 207)
            if row < 0 or abs(end + shift - first - row * 207) > 12:
                return result("unknown")
            for column, x in enumerate((466, 682)):
                key = (row, column)
                name, status = cell(fac.reader.ocr, gray, x, end)
                previous = names.get(key)
                if previous and previous[0] and name and previous[0] != name:
                    return result("unknown")
                if previous is None or (
                    name and (not previous[0] or status != "unknown")
                ):
                    names[key] = (name, status)
                if name == item and status == "available":
                    return result("available")
        before = edges(frame)
        nxt = scroll(-2)
        if nxt is None:
            return result("unknown")
        after = edges(nxt)
        if at_rest(before, after):
            stops += 1
            if stops >= 2:
                rows = {r for r, _ in names}
                if (
                    not any(n for n, _ in names.values())
                    or more_below(nxt, max(dividers(nxt)))
                    or rows != set(range(max(rows) + 1))
                    or any(n is None for n, _ in names.values())
                ):
                    return result("unknown")
                found = {s for n, s in names.values() if n == item}
                if "unknown" in found:
                    return result("unknown")
                return result("locked" if found else "not_listed", True)
        else:
            stops = 0
            delta = shift_down(before, after)
            if delta is None or delta <= 0:
                return result("unknown")
            measured = shift + delta
            anchor = min(dividers(nxt))
            row = round((anchor + measured - first) / 207)
            shift = first + row * 207 - anchor
            if abs(shift - measured) > 12:
                return result("unknown")
        frame = nxt
    return result("unknown")

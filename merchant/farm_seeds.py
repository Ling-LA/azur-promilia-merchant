"""Inventory and empty-slot recognition for the farming hut's seed store."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import time

import cv2
import numpy as np

from . import task_events
from .navigation import SceneUnavailable
from .vision import ASSETS, ROOT


@lru_cache(maxsize=1)
def references():
    with np.load(ASSETS / "farm_seeds.npz") as templates:
        return dict(templates)


def score(frame, name, box):
    area = np.asarray(frame.crop(box).convert("L"))
    return cv2.matchTemplate(area, references()[name], cv2.TM_CCOEFF_NORMED).max()


def warehouse_open(frame):
    return (
        score(frame, "title", (1185, 356, 1376, 430)) > 0.68
        and score(frame, "priority", (1868, 1016, 2081, 1068)) > 0.65
    )


def priority_state(frame):
    if score(frame, "tick", (2071, 1010, 2140, 1078)) >= 0.74:
        return True
    # The unchecked control is a dark round button. A faded checked button
    # still has a bright check in the middle and must never be toggled blindly.
    center = np.asarray(frame.crop((2090, 1034, 2116, 1052)).convert("L"))
    if np.percentile(center, 94) < 144 and center.std() < 16:
        return False
    return None


def slots(frame):
    empty = []
    for i in range(12):
        x, y = slot_center(i)
        if score(frame, "empty", (x - 49, y + 42, x + 50, y + 92)) >= 0.69:
            empty.append(i)
            continue
        # Filled slots display the colored seed bag. A missing caption by
        # itself could just be a screen transition or an unreadable slot.
        icon = np.asarray(
            frame.crop((x - 45, y - 40, x + 45, y + 39)).convert("RGB"), dtype=int
        )
        if (icon.max(2) - icon.min(2) > 50).sum() < 95:
            raise SceneUnavailable(f"种子仓库第 {i + 1} 格状态未读清")
    return tuple(empty)


def slot_center(index):
    return round(757 + index % 6 * 208.25), 601 + index // 6 * 215


def matching_slots(frame, empty, portrait):
    # Sowing can remove an earlier stack and slide the new stack to its left.
    # The crop contains the crop-specific portrait painted on the seed bag.
    matches = set()
    for i in range(12):
        if i in empty:
            continue
        x, y = slot_center(i)
        area = np.asarray(frame.crop((x - 8, y - 12, x + 62, y + 54)).convert("RGB"))
        for scale in (0.82, 0.88, 0.91, 0.94):
            ref = cv2.resize(
                portrait, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            corr = cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED)
            _, best, _, (a, b) = cv2.minMaxLoc(corr)
            region = area[b : b + ref.shape[0], a : a + ref.shape[1]]
            if best > 0.83 and np.abs(region.astype(int) - ref).mean() < 17:
                matches.add(i)
                break
    return matches


@dataclass
class SeedCard:
    x: int
    stars: int
    icon: np.ndarray

    def same(self, other):
        return self.stars == other.stars and np.abs(self.icon - other.icon).mean() < 9


def inventory(frame):
    """Read complete card footers and independently spaced stars in each card."""
    left, right = 368, 2148
    footer = np.asarray(frame.crop((left, 1343, right, 1369)).convert("RGB"), dtype=int)
    r, g, b = footer.transpose(2, 0, 1)
    dark = ((r < 114) & (b >= r + 3) & (g >= r + 1)).mean(0) > 0.60
    mask = cv2.morphologyEx(
        dark.astype("uint8")[None, :], cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8)
    )[0]
    bounds = np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2)
    cards = []
    centers = [
        left + (int(a) + int(b)) / 2
        for a, b in bounds
        if 149 <= b - a <= 155 and 650 < left + a < 1850
    ]
    for a, b in bounds:
        if b - a < 140 or b - a > 158 or a == 0 or b == right - left:
            continue
        x = left + (int(a) + int(b)) // 2
        if centers:
            pitch = 208.8
            x = round(
                float(np.median([p + round((x - p) / pitch) * pitch for p in centers]))
            )
        symbols = np.asarray(frame.crop((x - 48, 1313, x + 49, 1343)).convert("L"))
        corr = cv2.matchTemplate(
            symbols, references()["star"], cv2.TM_CCOEFF_NORMED
        ).max(0)
        hits = []
        for j in np.argsort(-corr):
            if corr[j] < 0.72:
                break
            if all(abs(int(j) - p) > 8 for p in hits):
                hits.append(int(j))
        hits.sort()
        icon = np.asarray(
            frame.crop((x - 53, 1214, x + 54, 1309)).convert("RGB").resize((22, 20)),
            dtype=np.int16,
        )
        if not hits and any(
            np.abs(icon - ref).mean() < 9 for ref in references()["unstarred"]
        ):
            cards.append(SeedCard(x, 0, icon))
            continue
        if (
            not 1 <= len(hits) <= 5
            or any(not 10 <= b - a <= 17 for a, b in zip(hits, hits[1:]))
            or abs((hits[0] + hits[-1]) / 2 + 7 - 48) > 4
        ):
            raise SceneUnavailable(
                f"背包种子星级未能完整识别（横坐标 {x}，星标位置 {hits}），暂缓补种"
            )
        cards.append(SeedCard(x, len(hits), icon))
    if cards:
        # A held stack has a pale footer and can disappear from the normal card
        # detector. Never scroll a stack carried over from a stopped run.
        anchor = cards[len(cards) // 2].x
        for offset in range(-9, 10):
            x = round(anchor + offset * 208.8)
            if not 440 < x < 2075 or any(abs(c.x - x) < 5 for c in cards):
                continue
            if held_stack_visible(frame, x):
                raise SceneUnavailable("背包中有已拿起的种子，请先放下再继续")
    if not cards and (
        dark[140:-140].sum() > 22 or card_backs_visible(frame, 510, 1995)
    ):
        raise SceneUnavailable("背包内有未读清的种子卡片，暂缓补种")
    return cards


def card_backs_visible(frame, left, right):
    band = np.asarray(frame.crop((left, 1210, right, 1224)).convert("RGB"), dtype=int)
    pale = (band.min(2) > 195) & (np.ptp(band, axis=2) < 22)
    return (pale.mean(0) > 0.8).sum() > 60


def card_corner_tones(frame, x):
    # A held card is translucent. Scenery can remain bright behind one corner.
    return tuple(
        np.median(np.asarray(frame.crop((x + dx, 1214, x + dx + 20, 1220)).convert("L")))
        for dx in (-63, 43)
    )


def held_stack_visible(frame, x):
    # Held cards keep the light quantity digits and their dark rectangular
    # footer, but both the card and footer become translucent.
    footer = np.asarray(frame.crop((x - 64, 1348, x + 65, 1365)).convert("L"))
    return (
        any(140 < tone < 195 for tone in card_corner_tones(frame, x))
        and 100 < np.median(footer) < 167
        and np.percentile(footer, 99) - np.median(footer) > 35
    )


def same_page(a, b):
    return len(a) == len(b) and all(
        abs(old.x - new.x) <= 2 and old.same(new) for old, new in zip(a, b)
    )


def stack_selected(before, after, x):
    # The game dims the selected card background and lightens its quantity bar.
    # The stack follows the cursor until an empty silo is clicked.
    def footer_tone(frame):
        return np.median(
            np.asarray(frame.crop((x - 63, 1352, x - 43, 1358)).convert("L"))
        )

    return footer_tone(after) - footer_tone(before) > 25 and any(
        old - new > 27
        for old, new in zip(card_corner_tones(before, x), card_corner_tones(after, x))
    )


class FarmSeeds:
    def __init__(self, nav):
        self.nav = nav
        self.game = nav.g

    def frame(self):
        frame = self.game.frame()
        if not warehouse_open(frame):
            raise SceneUnavailable("种子仓库已关闭或画面未就绪")
        return frame

    def selected_slots(self, before, x):
        for attempt in range(7):
            if attempt:
                self.game.sleep(0.2)
            selected = self.frame()
            if stack_selected(before, selected, x):
                return slots(selected)
        path = ROOT / "data" / "last_seed_selection.png"
        try:
            selected.save(path)
        except OSError:
            pass
        raise SceneUnavailable("背包种子拖动后未显示选中状态，已暂停补种")

    def settled_page(self):
        previous = None
        repeats = 0
        for _ in range(22):
            frame = self.frame()
            try:
                current = inventory(frame)
            except SceneUnavailable:
                previous, repeats = None, 0
            else:
                repeats = (
                    repeats + 1
                    if previous is not None and same_page(previous, current)
                    else 0
                )
                if repeats >= 2:
                    return current
                previous = current
            self.game.sleep(0.2)
        # Surface the unreadable card if it is still present.
        inventory(self.frame())
        raise SceneUnavailable("种子背包仍在移动，暂缓补种")

    def turn_page(self, page, direction):
        if not page:
            return page
        # The carousel includes empty placeholders to the right of the last
        # stack. Once the next complete card position is blank the bag ends.
        next_x = page[-1].x + 209
        if direction == 1 and next_x < 2050:
            if not card_backs_visible(self.frame(), next_x - 70, next_x + 70):
                return page
        # Swipe in the gap between cards. A long press on a seed moves the stack.
        gap = min((c.x + 104 for c in page), key=lambda x: abs(x - 1280))
        self.game.drag((gap, 1285), (gap - direction * 430, 1285))
        self.game.sleep(0.5)
        after = self.settled_page()
        if not any(old.same(new) for old in page for new in after):
            raise SceneUnavailable("翻动种子背包后未找到重叠卡片，无法核对全部星级")
        return after

    def pages(self, page, direction):
        yield page
        for _ in range(32):
            after = self.turn_page(page, direction)
            if same_page(page, after):
                return
            page = after
            yield page
        raise SceneUnavailable("未能核对种子背包边界")

    def edge(self, page, direction):
        for page in self.pages(page, direction):
            pass
        return page

    def readable_page(self):
        page = self.settled_page()
        if page:
            return page
        # A saved scroll offset can open on the padded tail. Swipe only in the
        # verified blank middle until stock appears or the strip stops moving.
        still = 0
        for _ in range(32):
            before = self.frame()
            self.game.drag((1040, 1285), (1710, 1285))
            self.game.sleep(1.25)
            page = self.settled_page()
            if page:
                return page
            after = self.frame()
            box = (390, 1202, 2110, 1375)
            a, b = [
                np.asarray(f.crop(box).resize((430, 43)).convert("L"), dtype=int)
                for f in (before, after)
            ]
            still = still + 1 if np.abs(a - b).mean() < 1.5 else 0
            if still >= 2:
                if card_backs_visible(after, 370, 2145):
                    raise SceneUnavailable("背包边缘仍有未读清的种子，暂缓补种")
                return []
        raise SceneUnavailable("种子背包未能返回起始位置")

    def next_stack(self, page, direction, highest):
        # Continue in the same direction while the highest tier is available.
        # Before lowering that tier, traverse the *entire* bag from an edge.
        while True:
            for page in self.pages(page, direction):
                if page and max(c.stars for c in page) >= highest:
                    return max(page, key=lambda c: c.stars), direction
            direction *= -1
            best = -1
            for page in self.pages(page, direction):
                if page:
                    card = max(page, key=lambda c: c.stars)
                    if card.stars >= highest:
                        return card, direction
                    best = max(best, card.stars)
            if best < 0:
                return None, direction
            highest = best
            direction *= -1

    def fill(self):
        task_events.step("检查耕作小屋", "打开种子仓库，核对空位")
        self.nav.go("seed_store")
        frame = self.frame()
        empty = slots(frame)
        added = []
        reason = "种子仓库已满"
        if empty:
            preference = priority_state(frame)
            if preference is False:
                self.nav.click(2103, 1043)
                frame = self.frame()
            if priority_state(frame) is not True:
                raise SceneUnavailable("未确认已开启「优先播种高星种子」")
            task_events.step("比较背包种子", f"发现 {len(empty)} 个空位，核对各页星级")
            page = self.edge(self.readable_page(), -1)
            highest = -1
            for page in self.pages(page, 1):
                highest = max([highest] + [c.stars for c in page])
            direction = -1
            # Workers can sow while the store is open. Bound a busy pass to two
            # warehouse loads so the other scheduled activities can still run.
            while empty and len(added) < 24:
                choice, direction = self.next_stack(page, direction, highest)
                if choice is None:
                    reason = "背包种子已用完"
                    empty = slots(self.frame())
                    break
                best = highest = choice.stars
                frame = self.frame()
                empty = slots(frame)
                if not empty:
                    break
                if priority_state(frame) is not True or not any(
                    abs(c.x - choice.x) <= 2 and c.same(choice)
                    for c in inventory(frame)
                ):
                    raise SceneUnavailable("补种前仓库状态已变化，暂缓放入种子")
                portrait = np.asarray(
                    frame.crop((choice.x + 1, 1259, choice.x + 47, 1302)).convert("RGB")
                )
                previous_matches = matching_slots(frame, empty, portrait)
                task_events.step("选取种子", f"从背包拿起 {best} 星种子")
                # Hovering a carried stack over an occupied silo previews a
                # reorder. Read the real slots with the pointer off the grid.
                self.game.drag((choice.x, 1275), (1830, 991), hold=0.55)
                current_empty = self.selected_slots(frame, choice.x)
                if not current_empty:
                    empty = current_empty
                    break
                target = current_empty[0]
                task_events.step("补填种子", f"将 {best} 星种子放入第 {target + 1} 格")
                self.nav.click(*slot_center(target))
                self.game.move(1830, 991)
                deadline = time.monotonic() + 5
                result = None
                while time.monotonic() < deadline:
                    self.game.sleep(0.23)
                    result = self.frame()
                    after = slots(result)
                    matches = matching_slots(result, after, portrait)
                    if target not in after or (matches - previous_matches):
                        self.game.sleep(0.25)
                        confirmed = self.frame()
                        after = slots(confirmed)
                        if (
                            target not in after
                            or matching_slots(confirmed, after, portrait)
                            - previous_matches
                        ):
                            break
                else:
                    stop_file = os.environ.get("MERCHANT_STOP_FILE")
                    folder = Path(stop_file).parent if stop_file else ROOT / "data"
                    detail = f"第 {target + 1} 格未确认入仓，已暂停补种"
                    try:
                        frame.save(folder / "seed-deposit-before.png")
                        if result is not None:
                            result.save(folder / "seed-deposit-after.png")
                            detail += f"，入仓前后画面已保存到 {folder}"
                    except OSError:
                        pass
                    raise SceneUnavailable(detail)
                added.append(best)
                task_events.step(
                    "种子已入仓", f"第 {target + 1} 格，{best} 星", state="成功"
                )
                empty = after
                if not empty:
                    break
                page = self.readable_page()
            if empty and len(added) == 24:
                reason = "播种期间持续腾出空位，下轮继续补种"
        task_events.step(
            "补种完成", f"{reason}，本轮补入 {len(added)} 组", state="成功"
        )
        self.nav.go("farm")
        return {"状态": reason, "补入星级": added, "剩余空位": len(empty)}

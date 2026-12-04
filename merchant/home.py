"""Home hub collection, cooking and feeding through the visible controls."""

import json
import math
import re
import time
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from . import task_events
from .facility import Unavailable
from .food_recipes import SHOP_ONLY_FOOD_RECIPES, configured_recipes, recipe_card_name, recipe_name
from .navigation import HOME_RECEIPTS, SceneUnavailable, edges
from .pantry_digits import pantry_digits, read_pantry_effect
from .strategy import dispatch_sites
from .vision import miniature, difference
from .window import PointerMissed, Stopped


class TableUnavailable(Unavailable):
    def __init__(self, reason, value, capacity):
        super().__init__(reason)
        self.value = value
        self.capacity = capacity


class Home:
    def __init__(self, runner):
        self.r = runner
        self.g, self.nav, self.fac = runner.g, runner.nav, runner.facility
        self.reader = runner.r
        self.ocr = self.reader.ocr
        self.food_claims = 0
        # A watch pass creates a fresh Home around the same game window.
        self.single_food_click = getattr(self.g, "dining_single_serving", False) is True

    def baskets(self, sources, *, pending=None):
        results = {}
        for key in sources:
            task_events.step("检查家园产出", {"building": "建筑篮子", "ranch": "牧场篮子"}[key])
            frame = self.nav.go("hub")
            x, y = {"building": (508, 976), "ranch": (2218, 1166)}[key]
            box = (x - 65, y - 68, x + 65, y + 68)

            def visible(f):
                return self.nav.landmark(f, key + "_basket", box)

            if not visible(frame):
                if pending is not None:
                    self.g.sleep(0.8)
                    frame, _ = self.nav.wait({"hub"})
                    if visible(frame):
                        raise SceneUnavailable("家园篮子状态仍在更新")
                    self.r.db.finish(pending, "verified", "恢复时两次核对原篮子已消失")
                results[key] = "无可收取产出"
                continue
            n = (
                pending
                if pending is not None
                else self.r.db.begin("hub_collect", {"source": key})
            )
            try:
                self.g.click(x, y)
            except PointerMissed:
                if pending is None:
                    self.r.db.finish(n, "cancelled", "鼠标未到篮子，尚未发送点击")
                raise
            deadline = time.monotonic() + 10
            missing_since = None
            while time.monotonic() < deadline:
                f = self.g.frame()
                scene = self.nav.scene(f)
                if scene == "home_reward":
                    break
                if scene == "home_level":
                    f, scene = self.nav.close_home_receipts(scene, {"hub"}, frame=f)
                    if scene != "hub":
                        f = self.nav.go("hub")
                        scene = "hub"
                    deadline = max(deadline, time.monotonic() + 2)
                if scene == "hub" and not visible(f):
                    if missing_since is None:
                        missing_since = time.monotonic()
                    elif time.monotonic() - missing_since >= 0.3:
                        break
                else:
                    missing_since = None
                if scene == "unknown" and self.fac.dismiss_reward(f):
                    break
                self.g.sleep(0.10)
            else:
                raise Stopped(f"篮子已点击，收取结果待核对，流水 {n}")
            self.r.db.finish(n, "verified", "已看到收获清单或篮子消失")
            if scene in HOME_RECEIPTS:
                _, scene = self.nav.close_home_receipts(scene, {"hub"}, frame=f)
            if scene != "hub":
                self.nav.go("hub")
            results[key] = "已收取"
        return results

    def collect_daily(self, cfg):
        sources = [
            name for name in ("building", "ranch") if cfg.get("daily_" + name, True)
        ]
        results = self.baskets(sources)
        if "building" in sources:
            names = {"buildings": "建筑列表", "farm": "耕作小屋"}
            task_events.step("检查家园设施", "建筑列表与耕作小屋")
            for scene, received in self.fac.collect_home_outputs().items():
                results[names[scene]] = "已收取" if received else "无可收取产出"
        if cfg.get("daily_seeds", False):
            results["耕作小屋补种"] = self.fill_seeds()
        labor, ranch = dispatch_sites(cfg, legacy_default=False)
        if labor or ranch:
            results["奇波派遣"] = self.dispatch(labor=labor, ranch=ranch)
        return results

    def fill_seeds(self):
        from .farm_seeds import FarmSeeds

        return FarmSeeds(self.nav).fill()

    def dispatch(self, *, labor=True, ranch=True):
        from .dispatch import Dispatch, LABOR, RANCH, hub_vacancies

        dispatch = Dispatch(self.r)
        result = {}
        confirmed = None
        for enabled, site, name, label in (
            (labor, LABOR, "劳作管理", "未派驻"),
            (ranch, RANCH, "牧场管理", "未放养"),
        ):
            if not enabled:
                continue
            if confirmed is None:
                first = hub_vacancies(self.nav.go("hub"), self.ocr)
                confirmed = {}
                if first:
                    self.g.sleep(0.2)
                    frame = self.g.frame()
                    if self.nav.scene(frame) == "hub" and not self.nav.item_receipt(frame):
                        second = hub_vacancies(frame, self.ocr)
                        confirmed = {k: v for k, v in first.items() if second.get(k) == v}
            count = confirmed.get(site)
            if not count:
                reason = f"{label}为 0" if count == 0 else f"中枢未显示可核实的{label}数量"
                result[name] = {"assigned": 0, "skipped": reason}
                self.r.log(f"{name}：{reason}，跳过补位。", flush=True)
                continue
            task_events.step("检查奇波派遣", f"{name} · {label} {count}")
            result[name] = dispatch.fill(site)
            confirmed = None
        return result

    def hub_amount(self, frame):
        # The stomach and the entire ratio are centred together. Its first
        # digit shifts horizontally when the number of digits changes.
        box = (1750, 1190, 1998, 1229)
        rgb = np.asarray(frame.crop(box))
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        # At zero satiety the icon pulses between dark red and a smaller
        # salmon shape. Its outline still precedes the full printed ratio.
        for mask, min_width, min_height in (
            ((red > 150) & (green > 110), 21, 21),
            ((red > 120) & (red - green > 24) & (red - blue > 32), 20, 19),
        ):
            stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
            ends = [
                x + w for x, y, w, h, _ in stats
                if 30 < x < 115 and min_width <= w <= 31 and min_height <= h <= 29
            ]
            if ends:
                break
        if len(ends) != 1:
            raise SceneUnavailable("家园中枢未识别饱腹图标")
        rgb = rgb[4:-3, ends[0] + 2 : -2]
        readings = []
        for cutoff in (125, 145, 119, 155):
            mask = (rgb[:, :, 0] > cutoff) & (rgb[:, :, 1] > 90)
            tile = Image.fromarray(np.uint8(mask) * 255)
            raw = self.reader.digits(tile, (0, 0, *tile.size), "week", max_error=0.36)
            if raw and (match := re.fullmatch(r"(\d{1,6})/(\d{1,6})", raw)):
                value, limit = map(int, match.groups())
                if 0 <= value <= limit and limit:
                    readings.append((value, limit))
        if len(readings) >= 2 and len(set(readings)) == 1:
            return readings[0]
        # At small client sizes the strokes can merge. Require both OCR
        # polarities to agree on the entire ratio when templates are unclear.
        area = (box[0] + ends[0] + 1, box[1], box[2], box[3])
        words = self.ocr.fields(frame, {k: (area, k) for k in (True, False)})
        matches = [
            re.fullmatch(r"(\d{1,6})[/／](\d{1,6})[。，.·]*", v) for v in words.values()
        ]
        if all(matches):
            readings.extend(tuple(map(int, match.groups())) for match in matches)
            if (
                len(set(readings)) == 1
                and 0 <= readings[0][0] <= readings[0][1]
                and readings[0][1]
            ):
                return readings[0]
        raise SceneUnavailable("家园中枢饱腹值未读清")

    def hub_food_level(self):
        frame = self.nav.go("hub")
        previous = None
        for attempt in range(4):
            if attempt:
                self.g.sleep(0.2)
                frame, _ = self.nav.wait({"hub"})
            try:
                current = self.hub_amount(frame)
            except SceneUnavailable:
                current = None
            if current is not None and current == previous:
                return current
            previous = current
        task_events.step("复核餐桌饱腹值", "中枢读数未稳定，打开奇波餐桌核对")
        return self.settled_table_amount(self.nav.go("dining"))

    def table_amount(self, frame):
        rgb = np.asarray(frame.crop((1100, 342, 1460, 378)), dtype=int)
        r, g, b = rgb.transpose(2, 0, 1)

        def parse(digits):
            match = re.fullmatch(r"(\d{1,6})[/／](\d{1,6})", digits)
            if match:
                value, capacity = map(int, match.groups())
                if 0 <= value <= capacity and capacity > 0:
                    return value, capacity
            return None

        # The table uses the same HUD numeral shapes as the weekly meter.
        # Require the entire ratio, including its slash, at different contrasts.
        readings = []
        for shift in (-8, 8, 0):
            mask = ((r > 210 + shift) & (r - g > 61 + shift) & (abs(g - b) < 72)) | (
                (b > 130 + shift) & (g > 181 + shift) & (r > 201 + shift) & (r - b < 75)
            )
            ink = Image.fromarray(np.uint8(mask) * 255)
            raw = self.reader.digits(
                ink.convert("RGB"), (0, 0, *ink.size), "week", max_error=0.32
            )
            reading = parse(raw or "")
            if reading is not None:
                readings.append(reading)
        if len(set(readings)) > 1:
            raise SceneUnavailable("餐桌饱腹数字在不同对比度下读数不一致")
        if len(readings) >= 2:
            return readings[0]
        image = Image.fromarray(np.uint8(255 - 255 * mask)).resize((1080, 108))
        digits = "".join(w[0] for w in self.ocr.words(image)).replace(" ", "")
        reading = parse(digits)
        if reading is None or (readings and reading != readings[0]):
            raise SceneUnavailable(f"未读清奇波餐桌饱腹值（{digits}）")
        return reading

    def settled_table_amount(self, frame, before=None):
        last = None
        repeats = 0
        for attempt in range(5):
            if attempt:
                self.g.sleep(0.25)
                frame, _ = self.nav.wait({"dining"})
            try:
                current = self.table_amount(frame)
            except SceneUnavailable:
                current = None
            if current is None or (before and current[1] != before[1]):
                last, repeats = None, 0
                continue
            repeats = repeats + 1 if current == last else 1
            last = current
            required = 3 if before and current[0] < before[0] else 2
            if repeats >= required:
                return current
        raise SceneUnavailable("奇波餐桌连续读数未稳定，本轮暂缓补餐")

    def pantry(self, frame):
        labels = {}
        occupied = []
        for i in range(8):
            x = 190 * i
            face = np.asarray(frame.crop((479 + x, 1235, 598 + x, 1303)))
            badge = np.asarray(frame.crop((496 + x, 1202, 580 + x, 1221)), dtype=int)
            red, green, blue = badge.transpose(2, 0, 1)
            orange = (red > 205) & (red - green > 18) & (green - blue > 27)
            occupied.append((face.min(2) > 185).sum() > 320 or orange.sum() > 190)
            labels[i] = ((482 + x, 1199, 593 + x, 1225), True)
        last = max((i + 1 for i, present in enumerate(occupied) if present), default=0)
        if not all(occupied[:last]):
            raise SceneUnavailable("餐桌背包卡片位置未对齐")
        words = (
            self.ocr.fields(frame, {i: labels[i] for i in range(last)}) if last else {}
        )
        stacks = []
        for i in range(last):
            x = 190 * i
            match = re.search(r"饱腹值[+＋](\d{1,4})[·.。，]*$", words[i])
            effect = int(match[1]) if match else None
            count = self.reader.market_count(
                frame, (482 + x, 1334, 595 + x, 1363), "qty"
            )
            if not effect or not count:
                other_effect, other_count = pantry_digits(self.reader, frame, i)
                if (effect and other_effect and effect != other_effect) or (
                    count and other_count and count != other_count
                ):
                    raise SceneUnavailable(f"餐桌背包第{i + 1}堆的数字识别有分歧")
                effect, count = effect or other_effect, count or other_count
            if not effect:
                effect = read_pantry_effect(self.ocr, frame, i)
            if not effect or not count:
                raise SceneUnavailable(f"餐桌背包第{i + 1}堆的饱腹值或数量未读清")
            stacks.append((effect, count))
        return stacks, last < len(occupied)

    def read_pantry(self, frame):
        # Cards slide into the previous slot when a whole stack is consumed.
        for attempt in range(3):
            try:
                return self.pantry(frame)
            except SceneUnavailable:
                if attempt == 2:
                    raise
                self.g.sleep(0.25)
                frame, _ = self.nav.wait({"dining"})

    @staticmethod
    def food_plan(stacks, deficit):
        # Choose the smallest reachable excess, then the fewest servings for
        # that total. Split stacks into powers of two to handle large stocks.
        if sum(effect * count for effect, count in stacks) <= deficit:
            return [count for _, count in stacks]
        ceiling = deficit + max(effect for effect, _ in stacks)
        unreachable = np.iinfo(np.int32).max // 2
        portions = np.full(ceiling + 1, unreachable, dtype=np.int32)
        portions[0] = 0
        groups = []
        for index, (effect, count) in enumerate(stacks):
            step = 1
            while count:
                take = min(count, step)
                value = take * effect
                if value <= ceiling:
                    candidate = portions[:-value] + take
                    better = candidate < portions[value:]
                    groups.append((index, take, value, better))
                    np.minimum(portions[value:], candidate, out=portions[value:])
                count -= take
                step *= 2
        total = deficit + int(np.flatnonzero(portions[deficit:] < unreachable)[0])
        plan = [0] * len(stacks)
        for i, take, value, better in reversed(groups):
            if total >= value and better[total - value]:
                plan[i] += take
                total -= value
        return plan

    @staticmethod
    def whole_food_choice(stacks, deficit):
        # Only the visible (at most eight) cards can authorize an inventory click.
        best_score = best_choice = None
        for count in range(1, len(stacks) + 1):
            for indices in combinations(range(len(stacks)), count):
                nutrition = sum(stacks[i][0] * stacks[i][1] for i in indices)
                excess = nutrition - deficit
                last = max(indices, key=lambda i: stacks[i][0])
                if excess >= stacks[last][0]:
                    continue  # At least one entire serving would be wasted.
                servings = sum(stacks[i][1] for i in indices)
                score = (excess < 0, abs(excess), servings)
                if best_score is None or score < best_score:
                    best_score = score
                    # Save a high-value serving for the last click if only its
                    # indivisible portion justifies crossing the threshold.
                    choices = [i for i in indices if i != last] if excess > 0 else indices
                    best_choice = max(choices, key=lambda i: stacks[i][0] * stacks[i][1]) if choices else last
        return best_choice

    def fill(self, target, *, expected_capacity=None):
        task_events.step("补充餐桌", f"目标饱腹值 {target}")
        frame = self.nav.go("dining")
        value, capacity = self.settled_table_amount(frame)
        if expected_capacity is not None and capacity != expected_capacity:
            raise SceneUnavailable("餐桌容量与本次补餐记录不一致，请重新检查中枢")
        target = min(target, capacity)
        while value < target:
            frame, _ = self.nav.wait({"dining"})
            stacks, complete = self.read_pantry(frame)
            if not stacks:
                break
            deficit = target - value
            total = sum(effect * count for effect, count in stacks)
            if complete and total <= deficit:
                index = None
                point = (2177, 1280)
                clicks = 1
            else:
                if self.single_food_click:
                    plan = self.food_plan(stacks, deficit)
                    index = max(range(len(stacks)), key=lambda i: stacks[i][0] * plan[i])
                    clicks = min(plan[index], 16)
                else:
                    index = self.whole_food_choice(stacks, deficit)
                    if index is None:
                        raise TableUnavailable(
                            "现有食物整堆超出目标，尚无单份添加的实机回执", value, capacity
                        )
                    clicks = 1
                point = (536 + 190 * index, 1270)
            # Re-read quantities immediately before sending an inventory input.
            check, _ = self.nav.wait({"dining"})
            if self.read_pantry(check) != (stacks, complete):
                raise SceneUnavailable("餐桌背包数量发生变化")
            for _ in range(clicks):
                self.r.check_day()
                self.nav.click(*point)
            self.g.sleep(0.45)
            frame, _ = self.nav.wait({"dining"})
            after, cap = self.settled_table_amount(frame, (value, capacity))
            frame, _ = self.nav.wait({"dining"})
            remaining, _ = self.read_pantry(frame)
            if stacks == remaining:
                raise TableUnavailable("餐桌背包未扣除食物，暂缓再次添加", after, cap)
            if index is not None and stacks[index][1] > 1:
                one = list(stacks)
                effect, count = one[index]
                one[index] = (effect, count - 1)
                if remaining == one and after == value + effect:
                    self.single_food_click = True
                    self.g.dining_single_serving = True
            self.r.log(f"餐桌饱腹值 {value} → {after} / {cap}", flush=True)
            value = after
        return value, capacity

    def kitchen(self):
        f = self.g.frame()
        if self.nav.scene(f) != "kitchen":
            self.nav.go("buildings")
            self.g.scroll(1100, 760, 36)
            previous = None
            for _ in range(24):
                self.g.sleep(0.45)
                f, _ = self.nav.wait({"buildings"})
                box = (205, 185, 2040, 1200)
                area = edges(np.asarray(f.crop(box)))
                scores = cv2.matchTemplate(
                    area, self.nav.refs["pot_tile"], cv2.TM_CCORR_NORMED
                )
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score > 0.75:
                    self.nav.click(box[0] + x + 26, box[1] + y + 26)
                    break
                small = miniature(f.crop(box))
                if previous is not None and difference(small, previous) < 1.3:
                    raise Unavailable("生产建筑中未找到烹饪锅")
                previous = small
                self.g.scroll(1100, 760, -3)
        self.nav.wait({"kitchen"})
        self.nav.click(938, 250)
        frame, _ = self.nav.wait({"kitchen"})
        tab = np.asarray(frame.crop((906, 214, 971, 305)), dtype=int)
        r, g, b = tab.transpose(2, 0, 1)
        if (
            (r - g > 32) & (g - b > 38) & (r > 170)
        ).sum() < 100 or not self.nav.landmark(
            frame, "all_recipes", (893, 201, 984, 281)
        ):
            raise SceneUnavailable("烹饪锅的「全部」页签未选中")
        return frame

    def recipe_cards(self, frame):
        for column in range(5):
            x = 690 + column * 171
            lines = self.nav.labels(frame, (x, 331, x + 168, 1225))
            caption, first_y, point = "", 0, None
            for label, (cx, cy) in sorted(lines, key=lambda line: line[1][1]):
                if cy - 52 < 331 or not re.search(r"[\u3400-\u9fff]", label):
                    continue
                # Wrapped captions on one card are ~29 px apart. Card rows
                # are ~208 px apart. Click the icon above the first line.
                if point is not None and 0 < cy - first_y <= 38:
                    caption += label
                    continue
                if point is not None:
                    yield recipe_card_name(caption), point
                caption, first_y, point = label, cy, (cx, cy - 52)
            if point is not None:
                yield recipe_card_name(caption), point

    def recipe(self, name):
        frame = self.kitchen()
        name = recipe_name(name)
        self.g.scroll(1220, 803, 35)
        self.g.sleep(0.45)
        previous = None
        for _ in range(24):
            frame, _ = self.nav.wait({"kitchen"})
            selected, stock, _ = self.fac.product(frame)
            if recipe_name(selected) == name and stock is not None:
                return frame, selected, stock
            for label, xy in self.recipe_cards(frame):
                if recipe_name(label) == name:
                    self.nav.click(*xy)
                    frame, _ = self.nav.wait({"kitchen"})
                    selected, stock, _ = self.fac.product(frame)
                    if recipe_name(selected) == name and stock is not None:
                        return frame, selected, stock
            small = miniature(frame.crop((686, 348, 1578, 1227)))
            if previous is not None and difference(small, previous) < 1.1:
                break
            previous = small
            self.g.scroll(1220, 803, -3)
            self.g.sleep(0.5)
        hint = "；图鉴标注此菜在料理铺制作" if name in SHOP_ONLY_FOOD_RECIPES else ""
        raise Unavailable(f"烹饪锅「全部」页未能核对 {name} 的详情和库存{hint}")

    def units(self, frame):
        mask = np.uint8(
            np.asarray(frame.crop((1907, 1060, 2008, 1112)).convert("L")) < 135
        )
        glyphs = sorted(
            tuple(s) for s in cv2.connectedComponentsWithStats(mask)[2][1:] if s[4] > 12
        )
        value = ""
        for x, y, w, h, _ in glyphs:
            if not 13 <= h <= 27 or not 3 <= w <= 23:
                return None
            glyph = cv2.resize(
                mask[y : y + h, x : x + w].astype(np.float32),
                (16, 24),
                interpolation=cv2.INTER_AREA,
            )
            error, key = min(
                (float(abs(glyph - ref).mean()), k)
                for k, ref in self.fac.digits.items()
            )
            if error > 0.23:
                return None
            value += key[0]
        return int(value) if value else None

    def ready_food_slot(self, frame, slot):
        dy, dx = 131 * slot, 4 * slot
        if not self.fac.match(frame, "ready", dy, 24):
            return None
        labels = self.ocr.fields(
            frame,
            {
                "ratio": ((394 + dx, 750 + dy, 520 + dx, 802 + dy), True),
                "status": ((390 + dx, 792 + dy, 553 + dx, 844 + dy), True),
            },
        )
        ratio = re.fullmatch(r"(\d{1,3})[/／](\d{1,3})", labels["ratio"])
        if (
            not ratio
            or int(ratio[1]) != int(ratio[2])
            or int(ratio[1]) < 1
            or "制作完成" not in labels["status"]
        ):
            return None
        icon = miniature(frame.crop((308 + dx, 773 + dy, 364 + dx, 827 + dy)), (8, 8))
        return int(ratio[1]), icon.astype(np.uint8)

    @staticmethod
    def selected_food_in_first_slot(frame):
        icon = cv2.GaussianBlur(
            np.asarray(frame.crop((320, 779, 349, 814)).convert("L")), (5, 5), 1.3
        )
        dish = cv2.GaussianBlur(
            np.asarray(frame.crop((2008, 340, 2170, 487)).convert("L")), (7, 7), 2.2
        )
        return min(icon.std(), dish.std()) > 10 and any(
            cv2.matchTemplate(
                dish, cv2.resize(icon, None, fx=s, fy=s), cv2.TM_CCOEFF_NORMED
            ).max()
            >= 0.88
            for s in (1.7, 1.8, 1.85)
        )

    def claim_food(self, frame, selected, before, slot, *, expected_amount=None):
        if expected_amount is None:
            expected_amount = self.r.db.unclaimed_food_batch(self.r.run_day, selected, before)
        current = frame
        original = None
        previous_ready = None
        for attempt in range(12):
            self.r.check_day()
            if attempt:
                self.g.sleep(0.35)
                current, _ = self.nav.wait({"kitchen"})
            row = self.ready_food_slot(current, slot)
            name, stock, _ = self.fac.product(current)
            if name and name != selected:
                raise Unavailable(f"领取前配方由 {selected} 变为 {name}，未点击")
            if row is not None:
                if original is not None and (
                    row[0] != original[0] or difference(row[1], original[1]) > 9
                ):
                    raise Unavailable(f"烹饪锅第 {slot + 1} 格的份数或货品已变化，未点击")
                if original is None:
                    original = row
            ready = (row is not None and (expected_amount is None or row[0] == expected_amount)
                     and (name, stock) == (selected, before))
            if ready and previous_ready is not None and difference(row[1], previous_ready[1]) <= 9:
                break
            previous_ready = row if ready else None
        else:
            detail = f"烹饪锅第 {slot + 1} 格未连续核实 {selected} 的完成份数、图标和库存 {before}"
            if isinstance(current, Image.Image):
                path = self.r.db.base / "last_kitchen_ready.png"
                try:
                    current.save(path)
                    detail += f"，截图 {path.name}"
                except OSError:
                    pass
            raise Unavailable(detail)
        payload = dict(
            selected=selected,
            before=before,
            slot=slot,
            amount=row[0],
            icon=row[1].tobytes().hex(),
            ready_count=sum(
                self.fac.match(current, "ready", i * 131, 24) for i in range(4)
            ),
        )
        if expected_amount is not None:
            payload["stock_target"] = before + expected_amount
        self.r.tick()
        number = self.r.db.begin("food_claim", payload)
        result = self.recover_food_claim(number, payload, fresh=True)
        if result is None:
            raise Stopped(f"烹饪领取结果未能核对，流水 {number}")
        self.food_claims += 1
        return result

    def food_claim_state(self, frame, payload, amount, icon):
        slot, before = payload["slot"], payload["before"]
        name, stock, _ = self.fac.product(frame)
        if name != payload["selected"] or stock is None or stock < before:
            return None, None
        empty = self.fac.match(frame, "emptyqueue", (slot - 1) * 131, 22)
        ready = self.ready_food_slot(frame, slot)
        ready_count = sum(self.fac.match(frame, "ready", i * 131, 24) for i in range(4))
        fewer = ready_count < payload.get("ready_count", 0)
        replaced = ready and icon is not None and difference(icon, ready[1]) > 9
        claimed = (empty and (stock > before or icon is not None)) or (
            fewer and (stock > before or replaced)
        )
        if claimed and stock == payload.get("stock_target", stock):
            return "claimed", stock
        if not ready or stock != before or amount != ready[0]:
            return None, stock
        if icon is not None:
            same = difference(icon, ready[1]) <= 9
        else:
            same = (
                slot == 0
                and self.selected_food_in_first_slot(frame)
                and all(
                    self.fac.match(frame, "emptyqueue", (i - 1) * 131, 22)
                    for i in (1, 2, 3)
                )
            )
        return ("ready" if same else None), stock

    def recover_food_claim(self, number, payload, *, fresh=False):
        slot, before, selected = (
            payload.get(key) for key in ("slot", "before", "selected")
        )
        if (
            type(slot) is not int
            or not 0 <= slot < 4
            or type(before) is not int
            or not selected
        ):
            return None
        amount = payload.get("amount")
        icon = None
        if "icon" in payload:
            try:
                icon = np.frombuffer(
                    bytes.fromhex(payload["icon"]), dtype=np.uint8
                ).reshape(8, 8, 3)
            except (TypeError, ValueError):
                return None
        else:
            # Older claims recorded only the selected recipe, stock and slot.
            # Retry only if the immediately preceding action produced this
            # exact amount in the only occupied slot, at the same stock level.
            prior = self.r.db.db.execute(
                "SELECT kind,status,payload FROM actions WHERE id = ?", (number - 1,)
            ).fetchone()
            if prior and prior["kind"] == "cook" and prior["status"] == "verified":
                cooked = json.loads(prior["payload"])
                if cooked.get("item") == selected and cooked.get("before") == before:
                    amount = cooked.get("count")

        previous = None
        ready_since = 0.0
        for _ in range(18):
            f = self.g.frame()
            scene = self.nav.scene(f)
            state, stock = None, None
            if scene == "kitchen":
                state, stock = self.food_claim_state(f, payload, amount, icon)
            elif scene in HOME_RECEIPTS:
                self.nav.close_home_receipts(scene, {"kitchen"})
            elif (
                scene == "unknown"
                and self.nav.landmark(f, "reward_title", (1190, 418, 1370, 517))
                and self.nav.landmark(f, "reward_hint", (1125, 1035, 1435, 1121))
            ):
                self.fac.dismiss_reward(f)
            observed = (state, stock)
            if observed == previous and state == "claimed":
                detail = f"{selected} 第 {slot + 1} 格已领取，库存 {before} → {stock}"
                self.r.db.finish(number, "verified", detail)
                self.r.log(detail, flush=True)
                return f, stock
            if state != "ready" or previous != observed:
                ready_since = time.monotonic()
            elif time.monotonic() - ready_since >= 0.3:
                row = self.r.db.pending()
                if not row or row["id"] != number:
                    return None
                detail = row["detail"] or ""
                tries = (
                    int(detail[-1])
                    if detail in ("领取尝试 1", "领取尝试 2")
                    else (0 if fresh else 1)
                )
                if tries < (1 if fresh else 2):
                    with self.r.db.db:
                        updated = self.r.db.db.execute(
                            "UPDATE actions SET detail=? WHERE id=? AND status='pending' AND detail=?",
                            (f"领取尝试 {tries + 1}", number, detail),
                        ).rowcount
                    if updated != 1:
                        return None
                    # The finished queue card itself is clickable. Older
                    # clients attempted only the small basket in its corner.
                    if icon is not None and tries == 1:
                        self.nav.click(584 + slot * 4, 755 + slot * 131)
                    else:
                        self.nav.click(466 + slot * 4, 819 + slot * 131)
                    self.g.sleep(0.9)
                    previous = None
                    continue
            previous = observed
            self.g.sleep(0.3)
        return None

    def kitchen_quantity(self, name, stock):
        previous = None
        for _ in range(5):
            self.g.sleep(0.17)
            frame, _ = self.nav.wait({"kitchen"})
            quantity = self.units(frame)
            if self.fac.product(frame)[:2] != (name, stock):
                raise SceneUnavailable("烹饪期间食谱或仓库数量发生变化")
            if quantity is not None and quantity == previous:
                return frame, quantity
            previous = quantity
        raise SceneUnavailable("烹饪份数未得到连续两帧确认")

    def collect_ready_food(self, f, selected, before):
        claimed = False
        # A completed slot may contain a different recipe or quality of food.
        # Verify receipt against the actual queue. Only credit the selected stock.
        for _ in range(4):
            ready = self.fac.ready(f)
            if ready is None:
                break
            f, before = self.claim_food(f, selected, before, ready)
            claimed = True
        return f, before, claimed

    def check_cook_control(self, frame, selected):
        # A locked catalogue card can still be opened, named and have stock.
        # The active production button has a dark background and this caption.
        button = (1960, 1167, 2245, 1240)
        label = self.ocr.fields(frame, {"action": (button, False)})["action"]
        background = np.asarray(frame.crop((1960, 1187, 2220, 1213)).convert("L"))
        if label != "开始生产" or np.mean(background < 90) < 0.55:
            detail = label if label and label != "开始生产" else "开始生产按钮未启用或无法识别"
            name = recipe_name(selected)
            hint = "；图鉴标注此菜在料理铺制作" if name in SHOP_ONLY_FOOD_RECIPES else ""
            raise Unavailable(f"{name} 在当前烹饪锅不可制作：{detail}{hint}")

    def food_preview(self, f, selected, before):
        # Ingredient denominators reflect the current preview quantity.
        self.nav.click(1700, 1085)
        try:
            f, units = self.kitchen_quantity(selected, before)
        except SceneUnavailable:
            # Locked recipes can omit the quantity controls altogether.
            # If the action is available, keep the original scene error.
            self.check_cook_control(f, selected)
            raise
        if units != 1:
            raise SceneUnavailable("烹饪锅未切到一份，无法核算食材")
        raw = self.ocr.fields(f, {"value": ((1674, 764, 2210, 838), False)})["value"]
        effect = re.search(r"奇波饱腹值[+＋](\d+)", raw)
        if not effect or int(effect[1]) == 0:
            raise Unavailable(f"无法核对 {selected} 的奇波饱腹值")
        req = self.fac.materials(f)
        portions = min(have // each for _, (have, each) in req)
        if portions:
            self.check_cook_control(f, selected)
        return f, int(effect[1]), portions

    def cooking_candidates(self, names):
        """Visit the visible cards once, yielding only verified kitchen selections."""
        seen = set()
        self.g.scroll(1220, 803, 35)
        self.g.sleep(0.45)
        previous = None
        for _ in range(24):
            frame, _ = self.nav.wait({"kitchen"})
            page = miniature(frame.crop((686, 348, 1578, 1227)))
            if previous is not None and difference(page, previous) < 1.1:
                break
            previous = page
            selected, stock, _ = self.fac.product(frame)
            current = recipe_name(selected)
            if current and current not in seen and (not names or current in names) and stock is not None:
                seen.add(current)
                yield frame, selected, stock
            for label, click in self.recipe_cards(frame):
                title = recipe_name(label)
                if title in seen or (names and title not in names):
                    continue
                if not names and not re.search(r"[\u3400-\u9fff]", title):
                    continue
                self.nav.click(*click)
                preview, _ = self.nav.wait({"kitchen"})
                selected, stock, _ = self.fac.product(preview)
                if title == recipe_name(selected) and stock is not None:
                    seen.add(title)
                    yield preview, selected, stock
            if names and seen.issuperset(names):
                break
            self.g.scroll(1220, 803, -3)
            self.g.sleep(0.5)

    def cook_auto(self, names, limit=None, deficit=None, *, rank=True):
        names = list(dict.fromkeys(recipe_name(name) for name in names))
        task_events.step("挑选烹饪食谱", "核对食谱的每份饱腹值、现有食材与可制份数")
        f = self.kitchen()
        collected = 0
        if self.fac.ready(f) is not None:
            selected, starting, _ = self.fac.product(f)
            if not selected or starting is None:
                raise SceneUnavailable("领取锅中成品前未能核实当前食谱库存")
            f, after, claimed = self.collect_ready_food(f, selected, starting)
            if not names or recipe_name(selected) in names:
                collected = after - starting
            if claimed and (deficit is not None or limit is None or collected >= limit):
                return collected
        if self.fac.active(f):
            if collected:
                return collected
            raise Unavailable("烹饪锅已有进行中的队列，本轮保留现有生产任务")

        if limit is not None:
            limit -= collected
        winner = best = None
        for frame, selected, stock in self.cooking_candidates(names):
            name = recipe_name(selected)
            try:
                _, effect, available = self.food_preview(frame, selected, stock)
            except Unavailable as exc:
                task_events.step("核对食谱", f"{name}：{exc}", state="跳过")
                continue
            if available > 1:
                self.nav.click(2215, 1085)
                _, maximum = self.kitchen_quantity(selected, stock)
                available = min(available, maximum)
            if available < 1:
                task_events.step("核对食谱", f"{name} 食材不足", state="跳过")
                continue
            portions = min(available, limit) if limit is not None else available
            order = names.index(name) if names else 0
            if deficit is not None:
                portions = min(portions, math.ceil(deficit / effect))
                nutrition = portions * effect
                score = (max(0, deficit - nutrition), max(0, nutrition - deficit), portions, order)
            else:
                score = (-portions, -effect, order)
            if not rank:
                score = (order,)
            task_events.step("核对食谱", f"{name} 每份饱腹 +{effect}，现场可制 {available} 份")
            if best is None or score < best:
                best, winner = score, name
            if not rank and order == 0:
                break
        if winner is None:
            raise Unavailable("锅中未找到食材和饱腹值均可核实的可制作食谱")
        task_events.step("选定烹饪食谱", winner)
        # Reopen the winning card and repeat all ingredient, quantity and receipt checks.
        return collected + self.cook(winner, limit=limit, deficit=deficit)

    def cook_configured(self, cfg, limit=None, deficit=None):
        names = configured_recipes(cfg)
        auto = cfg.get("food_auto_select", False)
        if not names and not auto:
            raise Unavailable("请选择烹饪食谱")
        if len(names) == 1:
            if deficit is None:
                return self.cook(names[0], limit)
            if limit is None:
                return self.cook(names[0], deficit=deficit)
            return self.cook(names[0], limit, deficit=deficit)
        return self.cook_auto(names, limit=limit, deficit=deficit, rank=auto)

    def cook(self, name, limit=None, deficit=None):
        task_events.step("检查烹饪食谱", name)
        f, selected, starting = self.recipe(name)
        f, before, claimed = self.collect_ready_food(f, selected, starting)
        collected = before - starting
        if claimed and deficit is not None:
            return collected
        if collected and (limit is None or deficit is not None or collected >= limit):
            return collected
        if self.fac.active(f):
            if collected:
                return collected
            raise Unavailable("烹饪锅已有进行中的队列，本轮保留现有生产任务")
        f, effect, amount = self.food_preview(f, selected, before)
        units = 1
        if limit is not None:
            amount = min(amount, limit - collected)
        if deficit is not None:
            amount = min(amount, math.ceil(deficit / effect))
        if not amount:
            self.r.log(f"{selected} 的食材不足，本轮已领取 {collected} 份", flush=True)
            return collected
        if amount > 1:
            self.nav.click(2215, 1085)
            f, maximum = self.kitchen_quantity(selected, before)
            amount = min(amount, maximum)
            if maximum - amount > amount - 1:
                self.nav.click(1700, 1085)
                f, units = self.kitchen_quantity(selected, before)
            else:
                units = maximum
            for _ in range(3):
                if units == amount:
                    break
                x = 2160 if units < amount else 1755
                for _ in range(abs(amount - units)):
                    self.g.click(x, 1085)
                    self.g.sleep(0.11)
                f, units = self.kitchen_quantity(selected, before)
        if units != amount or amount <= 0:
            raise SceneUnavailable("烹饪份数或食谱发生变化")
        self.check_cook_control(f, selected)
        task_events.step("开始烹饪", f"{selected} × {amount}")
        self.fac.do(
            "cook",
            {"item": selected, "count": amount, "before": before},
            (2100, 1206),
            lambda fr: (
                self.nav.scene(fr) == "kitchen"
                and (self.fac.active(fr) or self.fac.ready(fr) is not None)
            ),
        )
        task_events.step("等待烹饪完成", f"{selected} × {amount}", state="等待中")
        deadline = time.monotonic() + max(180, amount * 30)
        while time.monotonic() < deadline:
            self.r.check_day()
            f, _ = self.nav.wait({"kitchen"})
            ready = self.fac.ready(f)
            if ready is not None:
                _, after = self.claim_food(f, selected, before, ready, expected_amount=amount)
                return after - starting
            self.g.sleep(0.7)
        raise Unavailable(f"{selected} 已入队 {amount} 份，本轮等待结束时仍在制作")

    def maintain(self, cfg, *, cook_if_needed=True):
        task_events.step("读取餐桌饱腹值", "识别家园中枢的饱腹值与容量")
        value, cap = self.hub_food_level()
        self.r.check_day()
        day = self.r.run_day
        configured_target = int(cfg.get("food_target_satiety", 4000))
        target = min(cap, configured_target)
        saved_goal = self.r.db.food_refill_goal(day)
        resume = saved_goal == (configured_target, cap)
        if saved_goal is not None and (not resume or value >= target):
            self.r.db.clear_food_refill(day)
        result = {
            "已制作": 0,
            "饱腹值": value,
            "容量": cap,
            "目标": target,
            "retry": False,
        }
        if value >= target or (value >= 1000 and not resume):
            result["烹饪状态"] = "无需补餐"
            return result
        if not resume:
            self.r.db.start_food_refill(day, configured_target, cap, value)
        elif value >= 1000:
            task_events.step("继续补餐", f"当前饱腹值 {value}，上次触发的目标为 {target}")
        try:
            while True:
                value, cap = self.fill(target, expected_capacity=cap)
                target = min(cap, target)
                result.update({"饱腹值": value, "容量": cap, "目标": target})
                if value >= target:
                    self.r.db.clear_food_refill(day)
                    result["烹饪状态"] = "已补足目标"
                    break
                if not cook_if_needed:
                    raise Unavailable("现有食物不足以补足目标")
                claims = self.food_claims
                made = self.cook_configured(cfg, deficit=target - value)
                result["已制作"] += made
                if not made and self.food_claims == claims:
                    raise Unavailable("食材不足，未能继续制作")
        except Unavailable as exc:
            result.update({"烹饪状态": str(exc), "retry": True})
            if isinstance(exc, TableUnavailable):
                result.update({"饱腹值": exc.value, "容量": exc.capacity})
        return result

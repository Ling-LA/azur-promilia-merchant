import re
import time
from collections import Counter

import numpy as np
import cv2
from PIL import Image, ImageOps

from . import task_events
from .navigation import COLLECTION_RECEIPTS
from .vision import ASSETS, ROOT, difference, ink, miniature, numeric
from .window import Stopped


FACILITY_BOXES = {
    "details": (2075, 437, 2135, 500),
    "source_arrow": (1885, 762, 1934, 812),
    "source_pin": (1110, 769, 1142, 808),
    "workshop": (1800, 1167, 2220, 1248),
    "stocklabel": (1684, 324, 1820, 370),
    "ready": (406, 800, 532, 838),
    "emptyqueue": (396, 906, 505, 949),
    "gather": (1785, 1097, 1930, 1157),
    "gather_head": (462, 663, 671, 713),
    "emptycell": (1290, 335, 1451, 485),
    "detail_stock_head": (515, 452, 610, 481),
    "ranch_head": (2040, 1341, 2180, 1388),
    "ranch_collect": (1798, 1171, 1940, 1224),
}
# Include the full seventh glyph before the angled product card begins.
PRODUCT = ((1684, 274, 1943, 324), False)
STOCK = ((1823, 325, 1910, 369), False)
UNITS = ((1917, 1084, 1991, 1132), False)
INGREDIENTS = [(1732, 482), (1800, 622), (1990, 656), (2150, 644)]
HOME_OUTPUTS = {
    "buildings": ((126, 1200), (68, 1045, 199, 1100)),
    "farm": ((1850, 1302), (1792, 1155, 1928, 1202)),
}


class Unavailable(RuntimeError):
    pass


class NoUsableSource(Unavailable):
    """The identified material has no usable source after checking its alternatives."""


class SupplyDisabled(Unavailable):
    """The automatic supply policy excludes an operation for this item."""


class SourceNotListed(Unavailable):
    def __init__(self, item, station, message):
        self.item = item
        self.station = station
        super().__init__(message)


class SourceEmpty(Unavailable):
    """A confirmed source has no stock to collect at the moment."""


class StationUnreadable(Unavailable):
    """No claim was sent and a named alternative may be tried safely."""


class SourceMenuExhausted(Unavailable):
    """The named material menu only showed entries the caller already checked."""


def source_key(label):
    text = re.sub(r"[\s\-—－·:：]", "", label)
    return re.sub(r"^.*?家园(?:一)?", "家园", text) if "家园" in text else text


def named_home(key):
    return key.startswith("家园") and len(key) > 2


def supply_entries(labels):
    keys = {source_key(label) for label in labels}
    return {key for key in keys if named_home(key) or "区域采集" in key}


class RecipeEntryMoved(Unavailable):
    """The cached entry could not open the recipe before starting production."""


class WorkshopQueued(Exception):
    """An order can yield the input loop because the workshop queue is occupied."""

    def __init__(self, item, seconds=None, *, started=False, reason=None):
        self.item = item
        self.seconds = seconds
        self.started = started
        super().__init__(reason or (f"{item} 已排产" if started else f"{item} 所在工坊队列进行中"))


class FieldSource(Unavailable):
    def __init__(self, item):
        self.item = item
        self.missing = 1
        self.target = None
        super().__init__(f"{item} 的来源为区域采集")


def ratio_glyphs(frame, x, y, *, punctuation=False, threshold=138):
    rgb = np.array(frame.crop((x - 85, y + 38, x + 85, y + 77)))
    mask = np.uint8(rgb.min(2) < threshold)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    result = []
    for px, py, w, h, area in sorted(tuple(row) for row in stats):
        if punctuation and 2 <= w <= 5 and 2 <= h <= 5 and 21 <= py <= 26:
            result.append(".")
        elif 14 <= h <= 26 and 3 <= w <= 24 and area > 22:
            result.append(
                cv2.resize(
                    mask[py : py + h, px : px + w].astype(np.float32),
                    (16, 24),
                    interpolation=cv2.INTER_AREA,
                )
            )
    return result


def compact_ratio(glyphs, ocr):
    text = ocr.translate(
        str.maketrans({"，": ".", ",": ".", "．": ".", "／": "/"})
    ).strip()
    if glyphs != text:
        return None
    match = re.fullmatch(
        r"([1-9][0-9]{0,3})(?:\.([0-9]{1,2}))?万/([1-9][0-9]{0,3})", text
    )
    if not match:
        return None
    whole, fraction, needed = match.groups()
    fraction = fraction or ""
    step = 10 ** (4 - len(fraction))
    # Use the previous display increment as a lower bound. The exact stock is
    # hidden at this magnitude and must not be used as a transaction receipt.
    lower_bound = max(10000, (int(whole + fraction) - 1) * step)
    return lower_bound, int(needed)


class Facility:
    def __init__(self, game, reader, ledger, before_action=None):
        self.game, self.reader, self.ledger = game, reader, ledger
        self.before_action = before_action
        self.order_recipes = {}
        self.order_card = None
        self.stay_for_order_queue = None
        self.workshop_titles = {}
        self.queue_icons = None
        self.recipe_unit_costs = {}
        self.field_items = set()
        self.station_items = set()
        self.last_product = None
        self.last_source_stock = None
        self.last_source_detail = None
        self.preferred_sources = {}
        self.nav = None
        self.checked_home = set()
        with np.load(ASSETS / "facility.npz") as data:
            self.refs = dict(data)
        with np.load(ASSETS / "production_digits.npz") as data:
            self.digits = dict(data)
        with np.load(ASSETS / "ratios.npz") as data:
            self.ratio_symbols = np.array(
                ["/" if k.startswith("slash") else k[0] for k in data.files]
            )
            self.ratio_masks = np.stack([data[k] for k in data.files])

    def match(self, frame, key, dy=0, tolerance=16):
        x, y, r, b = FACILITY_BOXES[key]
        y, b = y + dy, b + dy
        if key == "ready":
            rgb = np.asarray(frame.crop((x - 18, y - 9, r + 18, b + 9)), dtype=int)
            gold = (rgb[:, :, 0] - rgb[:, :, 2] > 95) & (
                rgb[:, :, 1] - rgb[:, :, 2] > 51
            )
            if gold.sum() < 135:
                return False
        ref = self.refs[key]
        offsets = [(0, 0)]
        if key in {
            "ready",
            "emptyqueue",
            "gather",
            "source_arrow",
            "workshop",
            "stocklabel",
            "gather_head",
        }:
            offsets.extend(
                (sx, sy)
                for sx in (-12, -8, -4, 0, 4, 8, 12)
                for sy in (-6, -3, 0, 3, 6)
            )
        return any(
            difference(miniature(frame.crop((x + sx, y + sy, r + sx, b + sy))), ref)
            < tolerance
            for sx, sy in offsets
        )

    def scene(self, frame):
        scene = self.reader.scene(frame)
        if scene != "unknown":
            return scene
        if self.match(frame, "details", tolerance=29):
            if self.match(frame, "detail_stock_head", tolerance=22):
                return "details"
            caption = self.values(frame, {"caption": ((510, 451, 631, 485), True)})[
                "caption"
            ]
            if "拥有数量" in caption:
                return "details"
        if self.match(frame, "stocklabel") and (
            self.match(frame, "workshop", tolerance=27)
            or (
                self.nav
                and self.nav.landmark(frame, "craft_max", (2165, 1070, 2254, 1145))
            )
        ):
            return "production"
        if self.match(frame, "gather_head", tolerance=26):
            return "gather"
        if self.match(frame, "ranch_head", tolerance=21):
            return "ranch"
        return "unknown"

    def click(self, x, y):
        self.game.click(x, y)
        self.game.sleep(0.65)

    def back(self):
        for _ in range(8):
            frame = self.game.frame()
            scene = self.scene(frame)
            if scene == "orders":
                return
            if scene == "details":
                self.click(2105, 470)
            elif scene in {"production", "gather", "ranch"}:
                self.click(2491, 60)
            else:
                raise Stopped("返回看板时遇到未识别界面")
        raise Stopped("返回看板超过预期层数")

    def values(self, frame, fields):
        return self.reader.ocr.fields(frame, fields)

    def dismiss_reward(self, frame):
        if (
            self.nav
            and self.nav.landmark(frame, "reward_title", (1190, 418, 1370, 517))
            and self.nav.landmark(frame, "reward_hint", (1125, 1035, 1435, 1121))
        ):
            self.click(1280, 1200)
            return True
        labels = self.values(
            frame,
            {
                "title": ((1215, 432, 1345, 504), True),
                "foot": ((1138, 1045, 1422, 1110), True),
                "lower": ((715, 1160, 1850, 1430), True),
            },
        )
        if (
            labels["title"] == "获得"
            and "空白" in labels["foot"]
            and "关闭" in labels["foot"]
        ) or (
            "点击" in labels["lower"]
            and any(s in labels["lower"] for s in ("空白", "继续", "关闭"))
        ):
            self.click(1280, 1200)
            return True
        return False

    def aligned(self, frame):
        x, y, r, b = FACILITY_BOXES["stocklabel"]
        ref = self.refs["stocklabel"]
        _, dx, dy = min(
            (
                difference(
                    ref, miniature(frame.crop((x + dx, y + dy, r + dx, b + dy)))
                ),
                dx,
                dy,
            )
            for dx in range(-6, 7)
            for dy in range(-3, 4)
        )
        return frame.crop((dx, dy, frame.width + dx, frame.height + dy))

    def batch_units(self, frame):
        tile = frame.crop((1905, 1086, 2008, 1133))
        gray = np.asarray(tile.convert("L"))
        mask = np.uint8(gray < 145)
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        parts = sorted(tuple(s) for s in stats if s[4] >= 12)
        if not parts or any(
            not (14 <= h <= 26 and 4 <= w <= 20) for _, _, w, h, _ in parts
        ):
            return None
        left = parts[0][0]
        right = parts[-1][0] + parts[-1][2]
        if abs((left + right) / 2 - tile.width / 2) > 5:
            return None
        captured = []
        for x, y, w, h, _ in parts:
            glyph = cv2.resize(
                mask[y : y + h, x : x + w].astype(np.float32),
                (16, 24),
                interpolation=cv2.INTER_AREA,
            )
            scores = sorted(
                (float(np.abs(ref - glyph).mean()), key)
                for key, ref in self.digits.items()
                if key.isdigit()
            )
            if (
                not scores
                or scores[0][0] > 0.15
                or (len(scores) > 1 and scores[1][0] - scores[0][0] < 0.05)
            ):
                captured = []
                break
            captured.append(scores[0][1])
        # Two independent game digit banks also cover quantities that have no
        # workshop sample yet. The darker and lighter masks retain different edges.
        box = (0, 0, *tile.size)
        inverse = Image.fromarray(np.uint8(gray < 160) * 255)
        readings = [
            "".join(captured),
            self.reader.digits(tile, box, "price", max_error=0.32),
            self.reader.digits(inverse, box, "qty", max_error=0.32),
        ]
        known = [v for v in readings if v]
        if len(known) < 2 or len(set(known)) != 1 or len(known[0]) != len(parts):
            return None
        value = numeric(known[0])
        return value if value and known[0][0] != "0" else None

    def product(self, frame):
        frame = self.aligned(frame)
        tile = frame.crop((1823, 325, 1942, 369))
        mask = np.uint8(ink(tile, "stock")) * 255
        box = (0, 0, *tile.size)
        stock = None
        x, y, w, h = cv2.boundingRect(mask)
        if 5 <= x <= 13 and x + w < tile.width and 15 <= h <= 24:
            qty = self.reader.digits(Image.fromarray(mask), box, "qty", max_error=0.32)
            price = self.reader.digits(
                Image.fromarray(255 - mask), box, "price", max_error=0.32
            )
            if qty and qty == price:
                stock = numeric(qty)
        fields = {"name": ("product", *PRODUCT)}
        if stock is None:
            fields["stock"] = ("stock", *STOCK)
        txt = self.reader.fields(frame, fields)
        if stock is None:
            stock = numeric(txt["stock"])
        if stock is None:
            raw = self.values(frame, {"s": ((1681, 321, 1935, 371), False)})["s"]
            match = re.search(r"[量里][：:]?([0-9]+)$", raw)
            if match:
                stock = numeric(match[1])
        from .sale_categories import SALE_CATALOGUE
        name = txt["name"]
        if name not in SALE_CATALOGUE:
            # A short label can disappear when the OCR sheet scales it down.
            # Preserve the glyph detail, compare two contrast treatments, and
            # reuse an exact title image across quantity or countdown updates.
            title = frame.crop((1678, 272, 2030, 330)).convert("L")
            key = title.tobytes()
            if key not in self.workshop_titles:
                labels = []
                for view in (ImageOps.autocontrast(title), title.point(lambda p: 255 if p > 135 else 0)):
                    enlarged = view.resize((2 * view.width, 2 * view.height), Image.Resampling.LANCZOS)
                    words = self.reader.ocr.words(ImageOps.expand(enlarged, border=(17, 14), fill=255))
                    labels.append("".join(w[0] for w in sorted(words, key=lambda w: w[1])).replace(" ", ""))
                if labels[0] == labels[1] and re.fullmatch(r"[\u3400-\u9fff·]{2,14}", labels[0]):
                    if len(self.workshop_titles) >= 64:
                        self.workshop_titles.clear()
                    self.workshop_titles[key] = labels[0]
            name = self.workshop_titles.get(key, name)
            if not name:
                name = self.values(frame, {"name": ((1678, 272, 2030, 330), False)})["name"]
        return name, stock, self.batch_units(frame)

    @staticmethod
    def quantity_has_focus(before, after, units):
        # A Unity input field draws a caret or a selection directly around its digits.
        box = (1899, 1082, 2013, 1137)
        reference = np.asarray(before.crop(box).convert("RGB"), dtype=np.int16)
        focused = np.asarray(after.crop(box).convert("RGB"), dtype=np.int16)
        changed = np.uint8(np.max(np.abs(focused - reference), axis=2) >= 30)
        parts = cv2.connectedComponentsWithStats(changed)[2][1:]
        digits = len(str(units))
        for x, y, w, h, area in parts:
            if not (14 <= h <= 40 and abs(y + h / 2 - 27) <= 7 and area >= 0.6 * w * h):
                continue
            offset = abs(x + w / 2 - 57)
            if (w <= 4 and offset <= digits * 9 + 10) or (
                7 * digits <= w <= 23 * digits + 8 and offset <= 9
            ):
                return True
        return False

    def select_batches(self, name, stock, target, current, *, at_max=False, stay=False):
        def read():
            self.game.sleep(0.15)
            frame = self.game.frame()
            if self.scene(frame) != "production":
                frame.save(ROOT / "data" / "last_batch.png")
                raise Stopped("调整制作数量时工坊已切换")
            return frame, self.product(frame)

        def read_pair():
            previous = None
            for _ in range(5):
                frame, observed = read()
                if observed == previous and observed[:2] == (name, stock) and observed[2] is not None:
                    return frame, observed[2]
                previous = observed
            return frame, None

        if type(target) is not int or target < 1:
            raise ValueError("制作份数必须为正整数")
        frame, current = read_pair()
        if current == target:
            return frame
        reason = "未读到同一配方的稳定份数"
        if current is not None:
            task_events.step("填写制作份数", f"{name} · {current} → {target}")
            before = frame
            self.game.click(1956, 1109)
            self.game.sleep(0.15)
            frame, observed = read()
            if observed[:2] != (name, stock):
                raise Stopped("选中数量框时工坊配方或库存已变化")
            self.game.edit_quantity()  # Ctrl+A, addressed only to the game window.
            reason = "未能确认数量框的光标或选区"
            for _ in range(5):
                frame, observed = read()
                if observed[:2] != (name, stock):
                    raise Stopped("编辑数量时工坊配方或库存已变化")
                if self.quantity_has_focus(before, frame, current):
                    self.game.edit_quantity(target)
                    self.game.sleep(0.2)
                    frame, observed = read()
                    if observed[:2] != (name, stock):
                        raise Stopped("输入数量后工坊配方或库存已变化")
                    # The recipe description ends above this blank area. Clicking here
                    # ends the edit without submitting the production button below.
                    self.click(1956, 1050)
                    frame, current = read_pair()
                    if current == target:
                        task_events.step("核对制作份数", f"{name} · 连续两次读取 {target} 份")
                        return frame
                    reason = f"输入后双帧回读为 {current}"
                    break
        frame.save(ROOT / "data" / "last_batch.png")
        if not stay:
            self.back()
        raise Unavailable(
            f"{name} 计划制作 {target} 份，{reason}，本次未开始制作"
        )

    def ratio_text(self, frame, xy, threshold):
        text = []
        for g in ratio_glyphs(frame, *xy, punctuation=True, threshold=threshold):
            if isinstance(g, str):
                text.append(g)
                continue
            errors = np.abs(self.ratio_masks - g).mean(axis=(1, 2))
            best = errors.argmin()
            symbol = self.ratio_symbols[best]
            other = errors[self.ratio_symbols != symbol].min()
            text.append(
                symbol
                if errors[best] <= 0.23 and other - errors[best] >= 0.035
                else "?"
            )
        return "".join(text)

    def material_ratio(self, frame, xy, label):
        # A soft or red stock digit must not discard an independently legible
        # cost after the slash. OCR can consistently read a softened 3 as 5.
        readings = [self.ratio_text(frame, xy, t) for t in (138, 144, 150, 158, 166)]
        x, y = xy
        if "万" in label or any("万" in text for text in readings):
            area = frame.crop((x - 75, y + 32, x + 75, y + 77))
            readings.extend(self.ratio_text(frame, xy, t) for t in (152, 164))
            stable = [
                text for text, count in Counter(readings).items()
                if count >= 2 and compact_ratio(text, text) is not None
            ]
            if len(stable) != 1:
                return None
            ratio = compact_ratio(stable[0], label)
            if ratio is not None:
                return ratio
            for scale in (1, 2, 3):
                tile = area if scale == 1 else area.resize((area.width * scale, area.height * scale))
                words = self.reader.ocr.words(tile)
                raw = "".join(w[0] for w in sorted(words, key=lambda w: w[1]))
                ratio = compact_ratio(stable[0], raw)
                if ratio is not None:
                    return ratio
            return None

        costs = [
            int(m[1]) for text in readings if (m := re.search(r"/([1-9][0-9]*)$", text))
        ]
        if len(costs) < 2 or len(set(costs)) != 1:
            return None
        cost = costs[0]
        pairs = Counter(
            p for text in readings if (p := numeric(text, True)) and p[1] == cost
        )
        ordered = pairs.most_common()
        if (
            ordered
            and ordered[0][1] >= 2
            and (len(ordered) == 1 or ordered[0][1] > ordered[1][1])
        ):
            return ordered[0][0]
        # Some stock numerals touch or blur together. Require independent
        # crops to agree on the numerator and the glyphs to prove the cost.
        p = numeric(label, True)
        if p is None:
            return None
        raw = self.values(frame, {"ratio": ((x - 80, y + 31, x + 89, y + 76), False)})
        q = numeric(raw["ratio"], True)
        if q and p[0] == q[0] and (not pairs or (p[0], cost) in pairs):
            return p[0], cost
        return None

    def materials(self, frame):
        frame = self.aligned(frame)
        fields = {}
        for i, (x, y) in enumerate(INGREDIENTS):
            icon = np.asarray(frame.crop((x - 29, y - 27, x + 29, y + 27)).convert("L"))
            if icon.std() > 13:
                fields[i] = ("ingredient", (x - 69, y + 32, x + 84, y + 86), False)
        txt = self.reader.fields(frame, fields)
        ratios = [
            (INGREDIENTS[i], self.material_ratio(frame, INGREDIENTS[i], s))
            for i, s in sorted(txt.items())
        ]
        if not ratios or any(r is None or r[1] <= 0 for _, r in ratios):
            if self.game:
                frame.save(ROOT / "data" / "last_recipe.png")
            raise Unavailable(f"制作材料数量未完整识别：{txt}")
        return ratios

    def confirmed_materials(self, item, stock, units, frame):
        previous = None
        last_reading = ""
        for attempt in range(4):
            if attempt:
                self.game.sleep(0.12)
                frame = self.game.frame()
            scene = self.scene(frame)
            if scene != "production":
                last_reading = f"当前界面 {scene}"
                previous = None
                continue
            product = self.product(frame)
            if product != (item, stock, units):
                last_reading = f"配方 {product[0]}，库存 {product[1]}，份数 {product[2]}"
                previous = None
                continue
            try:
                ratios = self.materials(frame)
            except Unavailable as error:
                last_reading = str(error)
                previous = None
                continue
            if ratios == previous:
                return frame, ratios
            previous = ratios
            last_reading = "，".join(f"{have}/{cost}" for _, (have, cost) in ratios)
        raise Unavailable(f"{item} 的 {units} 份配方及每项原料数量未能连续核对，最后读到{last_reading}")

    def unit_materials(self, item, stock, frame):
        frame, ratios = self.confirmed_materials(item, stock, 1, frame)
        key = (item, tuple(xy for xy, _ in ratios))
        costs = tuple(cost for _, (_, cost) in ratios)
        prior = self.recipe_unit_costs.get(key)
        if prior is not None and costs != prior:
            if any(have < 2 * cost for _, (have, cost) in ratios):
                # A second serving may be disabled with scarce ingredients.
                # Read the numeric labels independently of the segmented glyphs.
                aligned = self.aligned(frame)
                fields = {
                    i: ((x - 80, y + 31, x + 89, y + 76), False)
                    for i, ((x, y), _) in enumerate(ratios)
                    if prior[i] != costs[i]
                }
                seen = self.values(aligned, fields)
                if any(numeric(seen[i], True) != ratios[i][1] for i in fields):
                    raise Unavailable(
                        f"{item} 的单份耗料变化，当前可用的单份预览未能交叉核对"
                    )
                self.recipe_unit_costs[key] = costs
                return ratios
            doubled_frame = self.select_batches(item, stock, 2, 1, stay=True)
            _, doubled = self.confirmed_materials(item, stock, 2, doubled_frame)
            self.select_batches(item, stock, 1, 2, stay=True)
            if [(xy, have) for xy, (have, _) in doubled] != [
                (xy, have) for xy, (have, _) in ratios
            ] or any(cost % 2 for _, (_, cost) in doubled):
                raise Unavailable(f"{item} 的双份预览与单份原料未能核对")
            measured = tuple(cost // 2 for _, (_, cost) in doubled)
            if measured not in (prior, costs):
                raise Unavailable(f"{item} 的双份耗料与两次单份读数均不相符")
            costs = measured
            ratios = [
                (xy, (have, cost)) for (xy, (have, _)), cost in zip(ratios, costs)
            ]
        self.recipe_unit_costs[key] = costs
        return ratios

    def ready(self, frame):
        return next(
            (i for i in range(4) if self.match(frame, "ready", i * 131, 24)), None
        )

    def active(self, frame):
        # Empty slots show the same grey label, completed slots have a gold label.
        for i in range(4):
            if not self.match(
                frame, "emptyqueue", (i - 1) * 131, 22
            ) and not self.match(frame, "ready", i * 131, 24):
                return True
        return False

    def queue_seconds(self, frame):
        if not isinstance(frame, Image.Image):
            return None
        fields = {}
        for slot in range(4):
            dy = slot * 131
            if self.match(frame, "ready", dy, 24):
                continue
            if not self.match(frame, "emptyqueue", dy - 131, 22):
                for index, left in enumerate((429, 432)):
                    fields[slot, index] = ((left + slot * 4, 798 + dy, 572 + slot * 4, 839 + dy), True)
        if not fields:
            return None
        readings = self.values(frame, fields)
        durations = []
        for slot, index in fields:
            value = readings[slot, index]
            if index == 0 and value == readings[slot, 1]:
                match = re.fullmatch(r"(?:(\d{1,2})分)?(\d{1,2})秒", value)
                if match and int(match[2]) < 60:
                    durations.append(int(match[1] or 0) * 60 + int(match[2]))
        return min(durations, default=None)

    def order_slots(self, frame, item):
        from .workshop_queue import WorkshopQueueIcons, matches_selected_art

        slots = []
        for i in range(4):
            if self.match(frame, "emptyqueue", (i - 1) * 131, 22):
                slots.append(("empty", None))
                continue
            if self.queue_icons is None:
                self.queue_icons = WorkshopQueueIcons(self.ledger)
            state = "ready" if self.match(frame, "ready", i * 131, 24) else "occupied"
            name = self.queue_icons.identify(frame, i)
            if name != item and matches_selected_art(frame, i) and self.product(frame)[0] == item:
                # An unlearned queue icon can be identified from the artwork
                # on the card with the exact title. Conflicting identities are
                # still unsafe for a collection or a second production run.
                name = item if name is None else None
            slots.append((state, name))
        fields = {}
        for i, (state, name) in enumerate(slots):
            if state == "occupied" and name is None:
                dx, dy = 4 * i, (i - 1) * 131
                fields[i, 0] = ((370 + dx, 888 + dy, 566 + dx, 959 + dy), True)
                fields[i, 1] = ((386 + dx, 896 + dy, 540 + dx, 952 + dy), True)
        if fields:
            labels = self.values(frame, fields)
            for i, variant in fields:
                if variant == 0 and labels.get((i, 0)) == labels.get((i, 1)) == "空闲中":
                    slots[i] = ("empty", None)
        return tuple(slots)

    def new_queue_slot(self, frame, before, slot, item, batches):
        if self.scene(frame) != "production" or self.product(frame)[0] != item:
            return False
        after = self.order_slots(frame, item)
        for i, (status, name) in enumerate(before):
            if i == slot:
                continue
            # An old batch may finish while the button is being clicked. Its
            # icon stays in the same row until a separate collection action.
            if ((after[i][0] == "empty") != (status == "empty") or after[i][1] != name
                    or (status == "ready" and after[i][0] != "ready")):
                return False
        state, name = after[slot]
        if state == "empty" or (name is not None and name != item):
            return False
        # For an unlearned icon, require the new slot's printed batch total in
        # addition to the exact selected title and the single-slot transition.
        dx, dy = slot * 4, slot * 131
        fields = {
            0: ((393 + dx, 750 + dy, 550 + dx, 802 + dy), True),
            1: ((397 + dx, 754 + dy, 530 + dx, 804 + dy), True),
        }
        quantities = [numeric(text, True) for text in self.values(frame, fields).values()]
        totals = [q[1] for q in quantities if q and 0 <= q[0] <= q[1]]
        if any(total != batches for total in totals):
            return False
        if name == item or len(totals) == 2:
            return True
        from .workshop_queue import matches_selected_art
        return matches_selected_art(frame, slot)

    def queue_conflict(self, item, slots):
        for i, (state, name) in enumerate(slots, 1):
            if state != "empty" and name is None:
                return f"工坊第 {i} 格货品未能核对，暂缓排产 {item}"
            if state != "empty" and name == item:
                return f"工坊第 {i} 格已有 {item}，等待领取"
        return None

    def recover_queued_craft(self, number, payload, day):
        before = payload.get("prior_queue")
        slot = payload.get("queue_slot")
        if (not isinstance(before, list) or len(before) != 4 or type(slot) is not int
                or not 0 <= slot < 4 or before[slot] != ["empty", None]):
            return False
        item, batches = payload["item"], payload["batches"]
        confirmed = 0
        for _ in range(4):
            frame = self.game.frame()
            if self.ledger.day != day:
                return False
            confirmed = confirmed + 1 if self.new_queue_slot(frame, before, slot, item, batches) else 0
            if confirmed == 2 and self.ledger.day == day:
                self.ledger.finish(number, "verified", f"两次核实工坊第 {slot + 1} 格新增 {item} × {batches}")
                self.queue_icons.learn(item, frame, slot)
                return True
            self.game.sleep(0.25)
        return False

    def open_source(
        self,
        x,
        y,
        expected=None,
        *,
        stay=False,
        area_items=None,
        excluded=(),
        details=None,
        field_only=False,
    ):
        self.last_source_detail = None
        if details is None:
            self.click(x, y)
        deadline = time.monotonic() + 4
        txt = {"item": "", "source": ""}
        previous = None
        reads = 0
        while reads < 2 or time.monotonic() < deadline:
            reads += 1
            frame = details if details is not None else self.game.frame()
            details = None
            if self.scene(frame) == "details":
                ref = self.refs["source_arrow"].mean(2) < 145
                options = []
                for dy in range(-122, 185, 2):
                    box = (1885, 762 + dy, 1934, 812 + dy)
                    dots = miniature(frame.crop(box)).mean(2) < 145
                    score = (dots & ref).sum() / max(1, (dots | ref).sum())
                    if score > 0.45:
                        options.append((score, dy))
                offsets = []
                for _, dy in sorted(options, reverse=True):
                    if all(abs(dy - k) > 26 for k in offsets):
                        offsets.append(dy)
                fields = {
                    dy: ("source", (1135, 765 + dy, 1620, 814 + dy), False)
                    for dy in offsets
                }
                fields["item"] = ("detail_name", (1090, 482, 1790, 551), False)
                values = self.reader.fields(frame, fields)
                txt = {
                    "item": values.pop("item"),
                    "source": " / ".join(values.values()),
                }
                if self.nav and (
                    not txt["item"] or (expected and txt["item"] != expected)
                ):
                    titles = [
                        s for s, _ in self.nav.labels(frame, (1085, 482, 1785, 550))
                    ]
                    if expected in titles:
                        txt["item"] = expected
                    elif not txt["item"] and len(titles) == 1:
                        txt["item"] = titles[0]
                if not txt["item"] or (expected and txt["item"] != expected):
                    previous = None
                    self.game.sleep(0.18)
                    continue
                signature = (
                    txt["item"],
                    tuple(source_key(values[dy]) for dy in sorted(values)),
                )
                if stay and signature != previous:
                    previous = signature
                    self.game.sleep(0.12)
                    continue
                if (
                    area_items is not None
                    and txt["item"]
                    and any("区域采集" in source for source in values.values())
                ):
                    area_items.add(txt["item"])
                remaining = {
                    k: v for k, v in values.items() if source_key(v) not in excluded
                }
                homes = sorted(
                    k for k in remaining if not field_only and named_home(source_key(remaining[k]))
                )
                preferred = self.preferred_sources.get(txt["item"])
                # Some products list a manual workbench above the production
                # facility. Prefer the supported workshop or gathering station.
                enabled = min(
                    homes,
                    key=lambda k: (
                        source_key(values[k]) != preferred,
                        not any(
                            tag in values[k]
                            for tag in (
                                "工作室",
                                "熔炼铺",
                                "矿场",
                                "牧场",
                                "制革铺",
                                "投食点",
                            )
                        ),
                        k,
                    ),
                    default=None,
                )
                if enabled is not None:
                    break
                if txt["item"] and any(
                    "区域采集" in value for value in remaining.values()
                ):
                    dy = next(k for k in remaining if "区域采集" in remaining[k])
                    self.last_source_detail = (
                        txt["item"],
                        frame,
                        values[dy],
                        tuple(values.values()),
                    )
                    if stay:
                        self.click(1908, 786 + dy)
                    else:
                        self.back()
                    raise FieldSource(txt["item"])
                if field_only:
                    raise SupplyDisabled(
                        f"{txt['item']} 未核实可直接区域采集，自动制作已关闭，保留订单"
                    )
                if (
                    excluded
                    and values
                    and supply_entries(values.values()).intersection(excluded)
                ):
                    self.last_source_detail = (
                        txt["item"],
                        frame,
                        None,
                        tuple(values.values()),
                    )
                    raise SourceMenuExhausted(
                        f"{txt['item']} 没有其余可直达的生产或采集入口"
                    )
            self.game.sleep(0.18)
        else:
            if not stay:
                self.back()
            raise Unavailable(
                f"{txt['item']} 未发现可直达的家园设施（识别来源 {txt['source']}）"
            )
        self.last_source_detail = (
            txt["item"],
            frame,
            values[enabled],
            tuple(values.values()),
        )
        if not stay:
            self.last_source_stock = (
                txt["item"],
                self.reader.market_count(frame, (512, 477, 723, 514), "qty"),
            )
        self.click(1908, 786 + enabled)
        deadline = time.monotonic() + 4
        frame = self.game.frame()
        while self.scene(frame) not in {"production", "gather", "ranch"}:
            if time.monotonic() >= deadline:
                if self.nav and self.nav.scene(frame) in {
                    "world",
                    "farm",
                    "farm_tab",
                    "buildings",
                    "hub",
                    "details",
                }:
                    if not stay:
                        self.nav.go("orders")
                        if any("区域采集" in v for v in values.values()):
                            raise FieldSource(txt["item"])
                    raise Unavailable(f"{txt['item']} 的家园来源未进入可操作的设施")
                raise Stopped(f"打开 {txt['item']} 的来源后未识别到设施页面")
            self.game.sleep(0.15)
            frame = self.game.frame()
        self.game.sleep(0.55)
        return txt["item"]

    def do(self, kind, meta, xy, verify):
        if self.before_action:
            self.before_action()
        index = self.ledger.begin(kind, meta)
        collecting = kind in {"home_claim", "gather"}
        if collecting:
            self.game.click(*xy)
        else:
            self.click(*xy)
        deadline = time.monotonic() + 7
        allowed_post_receipt = False
        frame = None
        while time.monotonic() < deadline:
            frame = self.game.frame()
            receipt = self.nav.home_receipt(frame) if self.nav else None
            if (
                collecting
                and self.nav
                and receipt is None
                and self.nav.item_receipt(frame)
            ):
                receipt = "item_reward"
            if receipt in COLLECTION_RECEIPTS:
                listed = kind == "home_claim" and receipt == "home_reward"
                if listed:
                    self.ledger.finish(index, "verified", "已核对收获物品清单")
                frame, underlying = self.nav.close_home_receipts(receipt, frame=frame)
                if listed:
                    return
                if kind == "home_claim" and underlying == "hub":
                    frame = self.nav.go(meta["source"])
                if not allowed_post_receipt:
                    deadline = max(deadline, time.monotonic() + 3)
                    allowed_post_receipt = True
            if verify(frame):
                self.ledger.finish(index, "verified", str(meta))
                return frame if kind == "craft" else None
            # Receipt pages are dismissed only when their own instruction is visible.
            if collecting:
                # A still-visible source button is not a reward overlay.
                if self.nav and self.nav.scene(frame) == "unknown":
                    self.dismiss_reward(frame)
                self.game.sleep(0.10)
            else:
                self.dismiss_reward(frame)
                self.game.sleep(0.35)
        if kind == "craft" and "queue_slot" in meta:
            detail = f"第 {meta['queue_slot'] + 1} 格新增 {meta['item']} × {meta['batches']} 尚未核实"
            if isinstance(frame, Image.Image):
                try:
                    frame.save(ROOT / "data" / "last_workshop_enqueue.png")
                    detail += "，已保存 data/last_workshop_enqueue.png"
                except OSError:
                    pass
            raise Stopped(f"工坊已点击生产，{detail}（流水 {index}）")
        raise Stopped(f"{kind} 已发送，回执待核对（流水 {index}）")

    def trace(self, need):
        name = self.open_source(need["center"], need.get("y", 622), need.get("item"))
        path = []
        wanted = need["want"] - need["have"]
        try:
            for depth in range(8):
                frame = self.game.frame()
                scene = self.scene(frame)
                if scene in {"gather", "ranch"}:
                    visible = self.collectible(frame, scene)
                    path.append(
                        {
                            "item": name,
                            "source": "牧场" if scene == "ranch" else "采集场",
                            "collect_visible": visible,
                        }
                    )
                    if not visible:
                        frame.save(ROOT / "data" / "last_gather.png")
                    break
                if scene != "production":
                    raise Stopped(f"未知来源界面：{name}")
                selected, stock, units = self.product(frame)
                if selected != name or units != 1:
                    raise Unavailable("无法核对当前配方或配方数量")
                materials = self.materials(frame)
                path.append(
                    {
                        "item": name,
                        "owned": stock,
                        "needed": wanted,
                        "completed_queue_slot": self.ready(frame),
                        "ingredients": [r for _, r in materials],
                    }
                )
                if not materials or depth >= 7:
                    break
                xy, (have, each) = max(
                    materials, key=lambda entry: entry[1][1] * wanted - entry[1][0]
                )
                wanted = max(0, each * wanted - have)
                if not wanted:
                    break
                name = self.open_source(*xy)
            return path
        finally:
            self.back()

    def collectible(self, frame, scene):
        if scene == "ranch":
            return self.match(frame, "ranch_collect", tolerance=25)
        raw = self.values(frame, {"button": ((1740, 1082, 1968, 1162), True)})["button"]
        return self.match(frame, "gather", tolerance=24) or "收取" in raw

    def enter_need(self, need, ingredient=None):
        name = self.open_source(need["center"], need.get("y", 622), need.get("item"))
        if ingredient is None:
            return name
        frame = self.game.frame()
        if self.scene(frame) != "production" or self.product(frame)[0] != name:
            self.back()
            raise Unavailable("未进入所选订单配方")
        inputs = self.materials(frame)
        if not 1 <= ingredient <= len(inputs):
            self.back()
            raise Unavailable("配方没有这一项部件")
        xy, _ = inputs[ingredient - 1]
        return self.open_source(*xy)

    def component_stock(self, need, ingredient):
        name = self.enter_need(need, ingredient)
        try:
            f = self.game.frame()
            if self.scene(f) == "production":
                selected, stock, _ = self.product(f)
                if selected == name and stock is not None:
                    return name, stock
            raise Unavailable("该原料没有可核对库存的生产配方")
        finally:
            self.back()

    def next_order_source(self, item):
        from dataclasses import replace
        from .recipe_navigation import WorkshopRecipe

        if item in self.order_recipes:
            return self.order_recipes[item]
        if item in self.field_items and item not in self.station_items:
            return FieldSource(item)
        if self.last_product is None:
            return None
        frame = self.game.frame()
        if (
            self.scene(frame) != "production"
            or self.product(frame)[0] != self.last_product
        ):
            return None
        try:
            current = WorkshopRecipe.capture(self, frame, self.last_product)
        except Unavailable:
            return None
        self.order_recipes[self.last_product] = current
        candidate = replace(current, name=item)
        if item == self.last_product or candidate.visible_recipe(frame):
            return candidate
        return None

    def supply_to_target(
        self,
        need,
        wait_seconds,
        *,
        limit=None,
        ingredient=None,
        gather=None,
        check_day=None,
        log=print,
        source=None,
        absolute_target=None,
    ):
        from .recipe_navigation import WorkshopRecipe

        check = check_day or (lambda: None)
        area_items = set()
        if limit is not None and limit < 1:
            raise ValueError("补料数量必须大于零")

        def restored_input(parent, item, xy):
            frame = parent.restore()
            _, stock, units = self.product(frame)
            if units != 1:
                frame = self.select_batches(item, stock, 1, units, stay=True)
            ratio = dict(self.materials(frame)).get(xy)
            if ratio is None:
                raise Unavailable(f"{item} 的原料数量未能核对")
            return ratio[0]

        def harvest(source, have, target):
            if have >= target:
                return dict(item=source.item, before=have, after=have, target=target)
            if not gather:
                raise Unavailable(f"{source.item} 需要野外采集，自动采集未开启")
            source.missing = target - have
            source.target = target
            result = gather(source)
            if result["item"] != source.item or result["after"] < target:
                raise Unavailable(f"{source.item} 尚未补足 {target}")
            self.field_items.add(source.item)
            return dict(
                item=source.item,
                before=result["before"],
                after=result["after"],
                target=target,
            )

        def reopen_entry(item, xy, parent, parents, parent_ready):
            if parent is not None:
                if not parent_ready:
                    restored_input(parent, parents[-1], xy)
                return xy, None
            frame = self.game.frame()
            scene = self.scene(frame)
            if scene in {"gather", "ranch"}:
                self.click(2491, 60)
                frame, scene = self.nav.wait(
                    {"details", "orders", "production", "hub", "buildings", "world"}
                )
            if scene == "details":
                title = self.reader.fields(
                    frame, {"item": ("detail_name", (1090, 482, 1790, 551), False)}
                )["item"]
                if title == item or item in (
                    s for s, _ in self.nav.labels(frame, (1085, 482, 1785, 550))
                ):
                    return xy, frame
            frame = self.nav.go("orders")
            options = [
                n
                for card in self.reader.read(frame).get("orders", ())
                for n in card["needs"]
                if n["item"] == item and n["want"] == need["want"] and "center" in n
            ]
            if not options:
                raise Unavailable(f"回到看板后未能定位 {item} 的原材料入口")
            row = min(
                options,
                key=lambda n: abs(n["center"] - xy[0]) + abs(n.get("y", 622) - xy[1]),
            )
            return (row["center"], row.get("y", 622)), None

        def visit(
            xy, expected, have, target, parents, parent=None, failed_workshop=None
        ):
            initial = have
            attempted = set()
            known_entries = set()
            unknown_entries = set()
            missing = []
            temporary = []
            item = expected
            parent_ready = False
            if failed_workshop is not None:
                title, evidence = failed_workshop
                attempted.add(source_key("家园" + title))
                missing.append(f"{title}：{evidence}")

            def full_receipt(result):
                if have != initial:
                    result["before"] = initial
                return result

            def record_labels(labels):
                known_entries.update(supply_entries(labels))
                unknown_entries.update(
                    key
                    for key in map(source_key, labels)
                    if key not in known_entries and "奇波掉落" not in key
                )

            def exhausted():
                check()
                if self.ledger.pending():
                    raise Stopped(f"{item} 有未核实的操作，未切换来源")
                if temporary:
                    raise Unavailable("；".join(temporary + missing))
                if (
                    not missing
                    or not known_entries
                    or known_entries - attempted
                    or unknown_entries
                ):
                    raise Unavailable(f"{item} 当前来源已检查，其他入口尚未完整核实")
                raise NoUsableSource(
                    f"{item} 的可直达来源均已核对。" + "；".join(missing)
                )

            while True:
                check()
                extra = {}
                if attempted:
                    if self.ledger.pending():
                        raise Stopped(f"{item} 有未核实的操作，未切换来源")
                    xy, details = reopen_entry(item, xy, parent, parents, parent_ready)
                    extra = dict(excluded=attempted, details=details)
                parent_ready = False
                self.last_source_detail = None
                try:
                    item = self.open_source(
                        *xy, item, stay=True, area_items=area_items, **extra
                    )
                except SourceMenuExhausted:
                    info = self.last_source_detail
                    if info and info[0] == item:
                        record_labels(info[3])
                    exhausted()
                except FieldSource as source:
                    return full_receipt(harvest(source, have, target))
                if have >= target:
                    return dict(item=item, before=initial, after=have, target=target)
                if item in parents or len(parents) >= 8:
                    raise Unavailable(f"{item} 配方来源循环或层数过深")
                info = self.last_source_detail
                labels = info[3] if info and info[0] == item else ()
                record_labels(labels)
                chosen = source_key(info[2]) if labels else None
                if chosen and chosen in attempted:
                    raise Unavailable(f"{item} 返回了已检查的来源 {chosen}")
                if chosen:
                    attempted.add(chosen)
                frame = self.game.frame()
                scene = self.scene(frame)
                try:
                    if scene == "production":
                        result = produce(item, target, parents + (item,))
                        if chosen and result["after"] > result["before"]:
                            self.preferred_sources[item] = chosen
                        return full_receipt(result)
                    if scene not in {"ranch", "gather"}:
                        raise Unavailable(f"未能确认 {item} 的生产设施")
                    self.station_items.add(item)
                    self.take_station_output(
                        frame, item, scene, before=have, parents=parents
                    )
                    now = (
                        restored_input(parent, parents[-1], xy)
                        if parent is not None
                        else self.station_stock(item, item in area_items)
                    )
                    parent_ready = parent is not None
                    if now > have and chosen:
                        self.preferred_sources[item] = chosen
                    if now >= target:
                        return dict(item=item, before=initial, after=now, target=target)
                    if now < have:
                        raise Unavailable(
                            f"{item} 收取后库存从 {have} 降至 {now}，需重新确认"
                        )
                    have = now
                    temporary.append(f"{item} 设施收取后库存 {have}，目标 {target}")
                except SourceNotListed as error:
                    if error.item != item:
                        raise Unavailable("当前清单结论与所查材料不符") from error
                    if chosen:
                        station = re.sub(
                            r"[0-9]+/[0-9]+$", "", source_key(error.station)
                        ).removeprefix("家园")
                        title = chosen.removeprefix("家园")
                        if station != title and {station, title} != {
                            "奇波牧场",
                            "牧场",
                        }:
                            raise Unavailable(
                                f"{item} 的清单属于{error.station}，未核实所选来源{title}"
                            ) from error
                    missing.append(str(error))
                except NoUsableSource as error:
                    missing.append(str(error))
                except (SourceEmpty, StationUnreadable) as error:
                    temporary.append(str(error))
                remaining = known_entries - attempted
                # The catalogue can open the material directly from a station.
                # A verified generic area entry needs no return to the order.
                if item in area_items and remaining == {"区域采集"}:
                    check()
                    if self.ledger.pending():
                        raise Stopped(f"{item} 有未核实的操作，未切换来源")
                    return full_receipt(harvest(FieldSource(item), have, target))
                if remaining:
                    continue
                exhausted()

        def produce(item, target, parents):
            initial = None
            parent = None
            waiting_since = None
            next_report = 0.0
            unknown_since = None
            missed_ready = 0

            def wait_for_queue(frame, queue, *, unidentified=False):
                nonlocal waiting_since, next_report, unknown_since
                if self.stay_for_order_queue is None or not self.stay_for_order_queue():
                    raise queue
                if self.ledger.pending():
                    raise Stopped("工坊操作尚有未决流水，需先核对")
                now = time.monotonic()
                if waiting_since is None:
                    waiting_since = now
                if now - waiting_since >= 3600:
                    raise Unavailable(f"{item} 的工坊队列一小时仍未完成")
                if unidentified and queue.seconds is None:
                    if unknown_since is None:
                        unknown_since = now
                    elif now - unknown_since >= 15:
                        path = self.ledger.base / "last_workshop_queue.png"
                        frame.save(path)
                        raise Unavailable(f"{queue}；持续复核仍无可识别的货品、倒计时或领取状态，已保存 {path.name}")
                else:
                    unknown_since = None
                if now >= next_report:
                    from .recipe_navigation import TITLE
                    title = self.values(frame, {"station": TITLE})["station"] or "当前工坊"
                    timing = f"可见倒计时 {queue.seconds} 秒" if queue.seconds is not None else "正在复核槽位状态"
                    task_events.step("在工坊等待领取", f"{title} · {item} · {queue}；{timing}", state="等待中")
                    next_report = now + 12
                self.game.sleep(min(4, max(0.5, queue.seconds or 1)))

            while True:
                check()
                frame, stock, units = self.current_recipe(item)
                if initial is None:
                    initial = stock
                    log(f"在工坊补足 {item}，当前 {stock}，目标 {target}。", flush=True)
                if stock >= target:
                    _, confirmed_stock, _ = self.current_recipe(item, stable=True)
                    if confirmed_stock >= target:
                        self.last_product = item
                        return dict(
                            item=item,
                            before=initial,
                            after=confirmed_stock,
                            target=target,
                        )
                    continue
                if self.order_card is not None:
                    slots = self.order_slots(frame, item)
                    if any(state != "empty" and name is None for state, name in slots):
                        self.game.sleep(0.3)
                        other, fresh_stock, _ = self.current_recipe(item)
                        if fresh_stock != stock:
                            continue
                        frame, slots = other, self.order_slots(other, item)
                    slot = next((i for i, value in enumerate(slots) if value == ("ready", item)), None)
                    conflict = self.queue_conflict(item, slots)
                    if slot is None and conflict:
                        wait_for_queue(frame, WorkshopQueued(item, self.queue_seconds(frame), reason=conflict),
                                       unidentified=any(s != "empty" and n is None for s, n in slots))
                        continue
                else:
                    slot = self.ready(frame)
                if slot is not None:
                    if self.claim_workshop(item, stock, slot, diagnose=missed_ready >= 2) is False:
                        missed_ready += 1
                    else:
                        missed_ready = 0
                    waiting_since = None
                    continue
                missed_ready = 0
                if self.order_card is None and self.active(frame):
                    if waiting_since is None:
                        waiting_since = time.monotonic()
                        task_events.step("等待工坊队列", item, state="等待中")
                        log(f"{item} 工坊队列进行中，留在工坊等待领取。", flush=True)
                    if time.monotonic() - waiting_since >= 3600:
                        raise Unavailable(f"{item} 的工坊队列一小时仍未完成")
                    self.game.sleep(max(0.5, min(wait_seconds, 5)))
                    continue
                waiting_since = None
                if units != 1:
                    frame = self.select_batches(item, stock, 1, units, stay=True)
                ratios = self.unit_materials(item, stock, frame)
                remaining = target - stock
                shortage = next(
                    (
                        (xy, have, each)
                        for xy, (have, each) in ratios
                        if have < each * remaining
                    ),
                    None,
                )
                if shortage:
                    if parent is None:
                        parent = WorkshopRecipe.capture(self, frame, item)
                        self.order_recipes[item] = parent
                    xy, have, each = shortage
                    required = each * remaining
                    log(
                        f"{item} 尚需制作 {remaining} 份，原料库存 {have}，"
                        f"每份消耗 {each}，原料目标 {required}。",
                        flush=True,
                    )
                    visit(xy, None, have, required, parents, parent)
                    now = restored_input(parent, item, xy)
                    if now <= have:
                        raise Unavailable(f"{item} 的原料库存未增加，原有 {have}")
                    log(
                        f"{item} 原料 {have} → {now}，本次需求 {required}。", flush=True
                    )
                    continue
                batches = remaining
                if remaining > 1:
                    self.click(2215, 1109)
                    _, max_stock, maximum = self.current_recipe(item, stable=True)
                    if max_stock != stock or not maximum:
                        raise Unavailable(f"无法确认 {item} 的工坊单批上限")
                    batches = min(remaining, maximum)
                    frame = self.select_batches(item, stock, batches, maximum, stay=True)
                else:
                    frame = self.select_batches(item, stock, 1, 1, stay=True)
                check()
                meta = {"item": item, "batches": batches, "stock_before": stock}
                if self.order_card is not None or absolute_target is not None:
                    slots = self.order_slots(frame, item)
                    free = next((i for i, (state, _) in enumerate(slots) if state == "empty"), None)
                    conflict = self.queue_conflict(item, slots)
                    if free is None or conflict:
                        if self.order_card is None:
                            self.game.sleep(1)
                            continue
                        wait_for_queue(frame, WorkshopQueued(item, self.queue_seconds(frame),
                                                            reason=conflict or "工坊四格已满"),
                                       unidentified=any(s != "empty" and n is None for s, n in slots))
                        continue
                    if any(state != "empty" for state, _ in slots):
                        frame, bulk = self.confirmed_materials(item, stock, batches, frame)
                        expected_costs = [(xy, cost * batches) for xy, (_, cost) in ratios]
                        if ([(xy, cost) for xy, (_, cost) in bulk] != expected_costs
                                or any(have < cost for _, (have, cost) in bulk)):
                            raise WorkshopQueued(item, 1, reason=f"{item} 的本批可用原料已变化，重新检查缺口")
                        if self.order_slots(frame, item) != slots:
                            raise WorkshopQueued(item, 1, reason="工坊槽位发生变化，返回看板后复核")
                    if self.order_card is not None:
                        meta["order_card"] = self.order_card
                    meta["queue_slot"] = free
                    meta["prior_queue"] = slots
                    confirmed = 0

                    def accepted(f):
                        nonlocal confirmed
                        confirmed = confirmed + 1 if self.new_queue_slot(f, slots, free, item, batches) else 0
                        return confirmed >= 2
                else:
                    def accepted(f):
                        return self.scene(f) == "production" and (self.active(f) or self.ready(f) is not None)
                task_events.step("开始制作", f"{item} × {batches}")
                check()
                queued_frame = self.do(
                    "craft", meta, (2096, 1205), accepted,
                )
                if self.order_card is not None:
                    if self.queue_icons is not None and queued_frame is not None:
                        self.queue_icons.learn(item, queued_frame, free)
                    ready_now = queued_frame is not None and self.match(queued_frame, "ready", free * 131, 24)
                    delay = 0 if ready_now else self.queue_seconds(queued_frame)
                    queued = WorkshopQueued(item, delay, started=True,
                                            reason=f"工坊第 {free + 1} 格已排产 {item} × {batches}")
                    wait_for_queue(queued_frame if queued_frame is not None else frame, queued)
                    continue
                log(f"{item} 已排产 {batches} 份，留在工坊等待。", flush=True)

        check()
        item, have = need["item"], need["have"]
        target = min(need["want"], have + limit) if limit is not None else need["want"]
        if absolute_target is not None and ingredient is None:
            target = absolute_target(target)
        if source is not None:
            if ingredient is not None or limit is not None:
                raise ValueError("接续订单只接受成品绝对库存目标")
            if isinstance(source, FieldSource):
                if source.item != item:
                    raise Unavailable("订单材料与已核实的采集入口不符")
                return harvest(source, have, target)
            if source.name != item:
                raise Unavailable("订单材料与已核实的工坊配方不符")
            try:
                source.restore()
            except Unavailable as exc:
                self.order_recipes.pop(item, None)
                raise RecipeEntryMoved(str(exc)) from exc
            try:
                return produce(item, target, (item,))
            except NoUsableSource as error:
                title = getattr(source, "title", None)
                if not isinstance(title, str) or not title:
                    raise RecipeEntryMoved(
                        f"{item} 的原料缺少可用来源，需从具名物品详情核实其他入口"
                    ) from error
                xy = (need["center"], need.get("y", 622))
                return visit(xy, item, have, target, (), failed_workshop=(title, error))
        xy = (need["center"], need.get("y", 622))
        if ingredient is not None:
            if limit is None or limit < 1:
                raise ValueError("须指定中间原料目标数量")
            self.open_source(*xy, item, stay=True)
            frame, stock, units = self.current_recipe(item)
            if units != 1:
                frame = self.select_batches(item, stock, 1, units, stay=True)
            inputs = self.materials(frame)
            if not 1 <= ingredient <= len(inputs):
                raise Unavailable("配方没有这一项原料")
            xy, (have, _) = inputs[ingredient - 1]
            target = have + limit
            if absolute_target is not None:
                target = absolute_target(target)
            parent = WorkshopRecipe.capture(self, frame, item)
            return visit(xy, None, have, target, (item,), parent)
        if have >= target:
            return dict(item=item, before=have, after=have, target=target)
        return visit(xy, item, have, target, ())

    def station_stock(self, item, has_area_source):
        # Close just the station. Depending on its entry point the game
        # restores either the original named details or the commission itself.
        self.click(2491, 60)
        previous = None
        for _ in range(5):
            frame = self.game.frame()
            scene = self.scene(frame)
            stock = None
            if scene == "details":
                name = self.reader.fields(
                    frame, {"name": ("detail_name", (1090, 482, 1790, 551), False)}
                )["name"]
                if name == item:
                    stock = numeric(
                        self.values(frame, {"stock": ((512, 477, 723, 514), True)})[
                            "stock"
                        ]
                    )
            elif scene == "orders":
                values = {
                    n["have"]
                    for c in self.reader.read(frame).get("orders", [])
                    for n in c["needs"]
                    if n["item"] == item
                }
                if len(values) == 1:
                    stock = values.pop()
            if stock is not None and stock == previous:
                return stock
            previous = stock
            self.game.sleep(0.3)
        if has_area_source:
            from .field import Field

            _, detail = Field(self.nav, self.ledger).select(item)
            if detail["owned"].isdigit():
                return int(detail["owned"])
        raise Unavailable(f"设施收取后未读到 {item} 的确切库存")

    def current_recipe(self, item, *, stable=False):
        previous = None
        observed = "尚未进入工坊"
        last_production_frame = None
        for _ in range(6):
            frame = self.game.frame()
            scene = self.scene(frame)
            if scene == "production":
                last_production_frame = frame
                name, stock, units = self.product(frame)
                observed = f"配方「{name or '未识别'}」，库存 {stock}，份数 {units}"
                if name == item and stock is not None and units is not None:
                    if not stable or previous == (stock, units):
                        return frame, stock, units
                    previous = stock, units
                else:
                    previous = None
            else:
                observed = f"当前界面 {scene}"
                previous = None
            self.game.sleep(0.3)
        if isinstance(last_production_frame, Image.Image):
            filename = "last_workshop_recipe_" + re.sub(r"[^\w-]", "_", item)[:48] + ".png"
            try:
                last_production_frame.save(ROOT / "data" / filename)
                observed += f"，工坊截图已保存到 data/{filename}"
            except OSError as error:
                observed += f"，保存工坊截图失败（{error}）"
        raise Unavailable(f"未能核对当前工坊配方 {item}、库存和份数。最后读到{observed}")

    def completed_workshop_row(self, frame, item, slot):
        row, _ = self.read_workshop_claim_row(frame, item, slot)
        return row

    def read_workshop_claim_row(self, frame, item, slot):
        from .workshop_queue import claim_basket

        state, name = self.order_slots(frame, item)[slot]
        if (state, name) != ("ready", item):
            return None, f"完成格状态 {state}，货品 {name or '未识别'}"
        button = claim_basket(frame, slot)
        if button is None:
            return None, "未识别到完成格上的领取篮子"
        # The small printed fraction sits above a dotted line. Different
        # widths keep the dots from joining the final digit on short fractions.
        dx, dy = slot * 4, slot * 131
        boxes = ((393, 758, 562, 792), (397, 754, 562, 792),
                 (393, 748, 535, 792), (397, 757, 536, 791))
        fields = {i: ((x + dx, y + dy, r + dx, b + dy), True)
                  for i, (x, y, r, b) in enumerate(boxes)}
        amounts = []
        readings = tuple(self.values(frame, fields).values())
        for value in readings:
            fraction = re.fullmatch(r"([1-9][0-9]{0,3})/\1", value)
            if fraction:
                amounts.append(int(fraction[1]))
        if len(amounts) >= 2 and len(set(amounts)) == 1:
            return (amounts[0], button), None
        return None, f"完成份数未得到一致的双读，原始读数 {readings}"

    def workshop_claim_state(self, frame, item, slot, before, target):
        if self.scene(frame) != "production":
            return None
        name, stock, _ = self.product(frame)
        if name != item:
            return None
        if stock == target:
            state, remaining = self.order_slots(frame, item)[slot]
            if state == "empty" or (remaining is not None and remaining != item):
                return "verified"
        if stock == before:
            row = self.completed_workshop_row(frame, item, slot)
            if row and before + row[0] == target:
                return "still_ready"
        return None

    def recover_workshop_claim(self, number, payload, day):
        item, slot, before = (payload.get(k) for k in ("item", "slot", "stock_before"))
        if (day != self.ledger.day or not item or type(slot) is not int
                or not 0 <= slot < 4 or type(before) is not int or before < 0):
            return False
        units = payload.get("ready_units")
        if units is None:
            target = self.ledger.workshop_claim_target(number, day, item, slot)
        elif type(units) is int and units > 0:
            target = before + units
        else:
            return False
        if target is None or target <= before:
            return False
        previous = None
        for _ in range(4):
            state = self.workshop_claim_state(self.game.frame(), item, slot, before, target)
            if self.ledger.day != day:
                return False
            if state and state == previous:
                if state == "verified":
                    self.ledger.finish(number, "verified", f"两次核实 {item} 库存 {before} → {target}、原完成格已领取")
                    return True
                # Only the old text-coordinate receipt is eligible for one
                # fresh attempt via the visible basket during normal orders.
                if units is None:
                    self.ledger.finish(number, "cancelled", f"两次核实第 {slot + 1} 格仍有 {target - before} 份 {item} 可领取，库存仍为 {before}，旧点击未生效")
                    return True
                return False
            previous = state
            self.game.sleep(0.3)
        return False

    def claim_workshop(self, item, stock, slot, *, diagnose=False):
        previous = None
        for _ in range(2):
            current = self.game.frame()
            if self.scene(current) != "production":
                raise Stopped("领取前工坊页面已切换")
            name, current_stock, _ = self.product(current)
            if (name, current_stock) != (item, stock):
                problem = f"当前配方 {name or '未识别'}，库存 {current_stock}，预计库存 {stock}"
            else:
                row, problem = self.read_workshop_claim_row(current, item, slot)
                if row and previous and row[0] != previous[0]:
                    problem = f"完成份数从 {previous[0]} 变为 {row[0]}"
            if problem:
                if diagnose:
                    detail = f"{item} 第 {slot + 1} 格暂缓领取，{problem}"
                    path = self.ledger.base / "last_workshop_claim.png"
                    try:
                        current.save(path)
                        detail += f"，现场截图 {path.name}"
                    except OSError as error:
                        detail += f"，截图保存失败（{error}）"
                    raise Unavailable(detail)
                return False
            if previous is None:
                self.game.sleep(0.3)
            previous = row
        units, button = row
        target = stock + units
        seen = False

        def claimed(frame):
            nonlocal seen
            valid = self.workshop_claim_state(frame, item, slot, stock, target) == "verified"
            confirmed = valid and seen
            seen = valid
            return confirmed

        self.do("claim", dict(item=item, stock_before=stock, slot=slot, ready_units=units), button, claimed)
        return True

    def station_name(self, frame, scene):
        if self.scene(frame) != scene:
            return None
        if scene == "ranch":
            return "奇波牧场"
        if scene != "gather":
            return None
        labels = self.values(
            frame,
            {
                "title": ((123, 221, 610, 280), False),
                "section": ((132, 319, 467, 370), False),
            },
        )
        title = labels["title"].strip()
        if not re.fullmatch(r"[\u3400-\u9fff·]{2,12}", title):
            return None
        # The numbers below this heading count built efficiency upgrades.
        # A 0/1 quarry can belong to the named mine; neither digit is an ID.
        if not re.fullmatch(r"已建造.效设施", labels["section"]):
            return None
        detail = self.last_source_detail
        if detail and len(detail) == 4:
            chosen = source_key(detail[2])
            if named_home(chosen):
                return title if chosen == "家园" + title else None
        # Without the named source link, accept only whole headings already
        # verified on real station screens. Unreadable titles remain unknown.
        return title if title in {"投食点", "镜铁矿场", "林果园"} else None

    def station_has_output(self, frame, scene):
        if self.scene(frame) != scene:
            return None
        if scene == "ranch":
            return self.collectible(frame, scene)
        if scene != "gather":
            return None
        # The collect label stays on screen when the station is empty. Filled
        # slots have a dark quantity footer while empty slots are pale paper.
        footers = [
            np.asarray(frame.crop((899 + col * 201, 491, 1035 + col * 201, 523)))
            for col in range(6)
        ]
        if any((tile.max(axis=2) < 145).mean() > 0.65 for tile in footers):
            return True
        if all((tile.min(axis=2) > 175).mean() > 0.90 for tile in footers):
            return False
        return None

    def take_station_output(self, frame, item, scene, *, before=None, parents=()):
        def identified(image):
            # The preview heading can appear before the facility title has
            # settled. No collection or navigation occurs while re-reading.
            for attempt in range(3):
                title = self.station_name(image, scene)
                if title:
                    return image, title
                if attempt < 2:
                    self.game.sleep(0.15)
                    image = self.game.frame()
            if self.scene(image) != scene:
                raise Unavailable(f"核对{item}产出设施时页面已变化")
            detail = self.last_source_detail
            chosen = detail[2] if detail and detail[0] == item else None
            image.save(ROOT / "data/last_station_unreadable.png")
            labels = self.values(
                image,
                {
                    "title": ((123, 221, 610, 280), False),
                    "section": ((132, 319, 467, 370), False),
                },
            )
            raise StationUnreadable(
                f"{item} 的产出设施连续三次未读清（来源 {chosen!r}，标题 "
                f"{labels['title']!r}，增效栏 {labels['section']!r}），暂缓收取"
            )

        frame, station = identified(frame)
        if scene == "gather":
            self.check_station_material(frame, item, station)
            # Inspecting the preview can move the list. Re-read the same
            # facility before sending its single collect click.
            frame, current = identified(self.game.frame())
            if current != station:
                raise Unavailable(f"{item} 的设施在核对产物时已变化")
        available = self.station_has_output(frame, scene)
        if available is False:
            raise SourceEmpty(f"{item} 的{station}当前没有可领取的产物")
        if available is not True or not self.collectible(frame, scene):
            raise Unavailable(f"{item} 的{station}暂无可核实的产物")
        meta = {
            "item": item,
            "source": scene,
            "station": station,
            "parents": list(parents),
        }
        if before is not None:
            meta["before"] = before
        consecutive_empty = 0

        def drained(after):
            nonlocal consecutive_empty
            if (
                self.station_has_output(after, scene) is False
                and self.station_name(after, scene) == station
            ):
                consecutive_empty += 1
            else:
                consecutive_empty = 0
            return consecutive_empty >= 2

        point = (1860, 1300) if scene == "ranch" else (1850, 1126)
        self.do("gather", meta, point, drained)

    def check_station_material(self, frame, item, station):
        from .station_output import inspect_output
        from .station_preview import describe_preview

        detail = self.last_source_detail
        if not detail or detail[0] != item:
            raise Unavailable(f"{station} 缺少{item}的具名物品详情")
        _, reference, _, _ = detail
        actual = inspect_output(self, frame, item, reference)
        if actual is True:
            return
        if actual is None:
            raise StationUnreadable(
                f"{station} 待收物品中仍有未能辨认的格位，暂缓收取{item}"
            )
        preview = describe_preview(self, frame, item, expected_station=station)
        if preview.status == "available":
            raise SourceEmpty(f"{station} 可以产出{item}，当前待收物中尚无该材料")
        if not preview.complete or preview.status not in {"locked", "not_listed"}:
            raise StationUnreadable(f"{station} 待收栏没有{item}，清单尚未完整核实")
        reason = "当前锁定" if preview.status == "locked" else "完整产出清单未列出"
        message = f"{station}{reason}{item}，实际待收栏也没有该材料"
        raise SourceNotListed(item, station, message)

    def home_output_available(self, frame, scene):
        _, box = HOME_OUTPUTS[scene]
        if "一键收取" in self.values(frame, {"claim": (box, False)})["claim"]:
            return True
        # The farm caption is orange over the terrain. Isolate its ink when
        # the background prevents the normal label OCR from reading it.
        tile = frame.crop(box).convert("RGB")
        red, green, blue = np.asarray(tile, dtype=np.int16).transpose(2, 0, 1)
        ink = (red > 180) & (red - green > 14) & (green - blue > 35)
        if not ink.any():
            return False
        mask = Image.fromarray(np.uint8(~ink) * 255).resize(
            (tile.width * 3, tile.height * 3)
        )
        words = sorted(self.reader.ocr.words(mask), key=lambda w: w[1])
        return "".join(w[0] for w in words) == "一键收取"

    def collect_home_outputs(self, *, stop_after_claim=False):
        pending = self.ledger.pending()
        if pending:
            raise Stopped(f"流水 {pending['id']} 待核对，暂缓领取家园产物")
        results = {}
        for scene, (point, _) in HOME_OUTPUTS.items():
            if scene in self.checked_home:
                continue
            frame = self.nav.go(scene)
            available = self.home_output_available(frame, scene)
            if available:
                missing_frames = 0

                def claimed(after):
                    nonlocal missing_frames
                    if self.nav.scene(after) != scene or self.home_output_available(
                        after, scene
                    ):
                        missing_frames = 0
                    else:
                        missing_frames += 1
                    return missing_frames >= 2

                self.do("home_claim", {"source": scene}, point, claimed)
            self.checked_home.add(scene)
            results[scene] = available
            if available and stop_after_claim:
                break
        return results

    def supply(self, need, wait_seconds, limit=None, ingredient=None):
        if self.nav and len(self.checked_home) < len(HOME_OUTPUTS) and limit is None:
            received = self.collect_home_outputs(stop_after_claim=True)
            self.nav.go("orders")
            # Navigation can reorder the cards. Let the caller re-read before opening one.
            return "home_claim" if any(received.values()) else "home_checked"
        wanted = (
            limit
            if ingredient is not None
            else min(need["want"] - need["have"], limit or 10**7)
        )
        try:
            name = self.enter_need(need, ingredient)
        except FieldSource as source:
            source.missing = wanted
            raise
        visited = set()
        for _ in range(8):
            frame = self.game.frame()
            scene = self.scene(frame)
            if scene in {"ranch", "gather"}:
                try:
                    stock = self.last_source_stock
                    before = stock[1] if stock and stock[0] == name else None
                    self.take_station_output(frame, name, scene, before=before)
                except Unavailable:
                    self.back()
                    raise
                self.back()
                return "gather"
            if scene != "production":
                raise Stopped(f"{name} 的来源界面未识别")
            selected, stock, units = self.product(frame)
            for _ in range(4):
                if selected == name and units is not None and stock is not None:
                    break
                self.game.sleep(0.3)
                frame = self.game.frame()
                if self.scene(frame) != "production":
                    raise Stopped("读取配方时工坊已切换")
                selected, stock, units = self.product(frame)
            if not name or selected != name or stock is None:
                self.back()
                raise Unavailable(
                    f"无法核对制作目标或数量：详情 {name}，配方 {selected}，库存 {stock}"
                )
            if name in visited:
                self.back()
                raise Unavailable(f"{name} 来源循环")
            visited.add(name)
            ready = self.ready(frame)
            if ready is not None:
                self.do(
                    "claim",
                    {"item": name, "stock_before": stock},
                    (580, 758 + ready * 131),
                    lambda f: (
                        self.scene(f) == "production"
                        and (
                            not self.match(f, "ready", ready * 131, 24)
                            or (self.product(f)[1] or 0) > stock
                        )
                    ),
                )
                self.back()
                return "claim"
            if self.active(frame):
                self.game.sleep(wait_seconds)
                self.back()
                return "waiting"
            if units != 1:
                frame = self.select_batches(name, stock, 1, units)
            ratios = self.materials(frame)
            possible = min(have // each for _, (have, each) in ratios)
            if not possible:
                xy, (have, each) = next((p, r) for p, r in ratios if r[0] < r[1])
                wanted = min(9999, each * wanted - have)
                try:
                    name = self.open_source(*xy)
                except FieldSource as source:
                    source.missing = wanted
                    raise
                continue
            batches = min(wanted, possible, 100)
            self.select_batches(name, stock, batches, 1, at_max=batches == possible)
            self.do(
                "craft",
                {"item": name, "batches": batches, "stock_before": stock},
                (2096, 1205),
                lambda f: (
                    self.scene(f) == "production"
                    and (self.active(f) or self.ready(f) is not None)
                ),
            )
            self.back()
            return "craft"
        self.back()
        raise Unavailable("原料来源层数超限")

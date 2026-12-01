"""Rank grazing candidates by their own visible products and the current day's needs."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import re
import time

import cv2
import numpy as np

from .dispatch import (
    RANCH,
    candidate_is_hovered,
    portrait,
    ranch_candidates,
    same_portrait,
    text_line,
    tooltip_portrait_matches,
)
from .vision import ASSETS


@dataclass(frozen=True)
class RanchProduct:
    name: str
    owned: int | None
    main: bool


@dataclass(frozen=True)
class RanchProfile:
    name: str
    products: tuple[RanchProduct, ...]
    bonus: int | None


PANEL = (960, 80, 1770, 1300)


class RanchSurvey:
    """Reuse identical tooltip pixels only within one uninterrupted roster scan."""

    def __init__(self):
        self.panels = {}
        self.demand = self.prices = None
        self.checked = self.rated = self.reads = self.reused = 0
        self.started = self.last_log = time.monotonic()

    @staticmethod
    def key(frame):
        return blake2b(frame.crop(PANEL).tobytes(), digest_size=16).digest()

    def panel(self, nav, frame):
        key = self.key(frame)
        if key in self.panels:
            self.reused += 1
            return self.panels[key]
        parsed = parse_panel(nav, frame)
        self.reads += 1
        header = parsed[0]
        if header:
            x, y = header
            if (
                x - 86 < PANEL[0]
                or x + 575 > PANEL[2]
                or y - 240 < PANEL[1]
                or y + 755 > PANEL[3]
            ):
                return parsed
        if len(self.panels) >= 160:
            self.panels.pop(next(iter(self.panels)))
        self.panels[key] = parsed
        return parsed

    def progress(self, runner, *, finished=False):
        now = time.monotonic()
        if finished or now - self.last_log >= 8:
            stage = "牧场候选巡查完成" if finished else "牧场候选巡查中"
            runner.log(
                f"{stage}，已查 {self.checked} 只，已评分 {self.rated} 只，"
                f"未评分 {self.checked - self.rated} 只，详情读取 {self.reads} 次、复用 {self.reused} 次，"
                f"用时 {now - self.started:.0f} 秒。",
                flush=True,
            )
            self.last_log = now


@lru_cache(maxsize=1)
def ranch_labels():
    with np.load(ASSETS / "ranch_labels.npz") as refs:
        return dict(refs)


def label_centres(frame, box, key, threshold):
    left, top, _, _ = box
    template = ranch_labels()[key]
    h, w = template.shape[:2]
    result = cv2.matchTemplate(
        np.asarray(frame.crop(box)), template, cv2.TM_CCOEFF_NORMED
    )
    found = []
    while True:
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score < threshold:
            return sorted(found, key=lambda p: p[1])
        found.append((left + x + w // 2, top + y + h // 2))
        result[max(0, y - h) : y + h + 1, :] = -1


def output_name(frame, hx, y, aligned):
    region = np.asarray(frame.crop((hx - 16, y + 7, hx + 50, y + 75)))
    ranked = sorted(
        (float(cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED).max()), key[5:])
        for key, ref in ranch_labels().items()
        if key.startswith("item:")
    )
    (score, name), (second, _) = ranked[-1], ranked[-2]
    raw = aligned[0] if len(aligned) == 1 else None
    if score < 0.78 or score - second < 0.20:
        return raw
    if raw == name:
        return name
    # A similar icon can belong to a different product. Only replace missing
    # or different OCR when the independently printed name also matches.
    title = np.asarray(frame.crop((hx + 63, y - 18, hx + 182, y + 19)))
    ref = ranch_labels()["text:" + name]
    if cv2.matchTemplate(title, ref, cv2.TM_CCOEFF_NORMED).max() >= 0.74:
        return name
    return None


def read_stock(nav, frame, labels, x, y, hx):
    # The printed 拥有 label was matched on this baseline. A numeric fragment
    # on its own could be just the last digit of a larger number.
    amount = re.compile(r"[：:]\s*(\d[\d,，]*(?:\.\d+)?万?)\s*[，,]?\Z")
    candidates = [text for text, (cx, cy) in labels if cx > x and abs(cy - y) <= 12]
    raw = next((m[1] for text in candidates if (m := amount.search(text))), None)
    if raw is None:
        text = text_line(nav.r.ocr, frame.crop((x - 33, y - 19, hx + 550, y + 21)), 2)
        match = amount.search(text)
        raw = match[1] if match else ""
    raw = raw.strip(",，").replace(",", "").replace("，", "")
    return int(raw) if raw.isdigit() else None


def parse_panel(nav, frame):
    labels = list(nav.labels(frame, PANEL))
    headers = [point for text, point in labels if text == "产出列表"]
    if len(headers) != 1:
        return None, None, "未定位到唯一的产出列表"
    header = hx, hy = headers[0]
    levels = [
        y
        for text, (x, y) in labels
        if re.fullmatch(r"Lv[.．]?\d+", text, re.I)
        and x > hx + 300
        and hy - 260 < y < hy
    ]
    if not levels:
        levels = [
            y
            for _, y in label_centres(
                frame, (hx + 345, hy - 240, hx + 575, hy - 65), "level", 0.86
            )
        ]
    if len(levels) != 1:
        return header, None, "未定位到个体等级"
    names = [
        text.lstrip("·•")
        for text, (x, y) in labels
        if hx + 110 < x < hx + 380 and abs(y - levels[0]) <= 12
    ]
    if len(names) != 1 or not re.search(r"[\u3400-\u9fff]", names[0]):
        return header, None, "未读取唯一的个体名称"
    primary = [
        y for text, (x, y) in labels if text == "主产出" and abs(x - hx) < 75 and y > hy
    ]
    if not primary:
        primary = [
            y
            for _, y in label_centres(
                frame, (hx - 85, hy + 17, hx + 67, hy + 120), "primary", 0.78
            )
        ]
    if len(primary) != 1:
        return header, None, "未核对主产出标记"
    outputs = []
    stocks = label_centres(
        frame, (hx + 300, hy + 41, hx + 552, min(1310, hy + 680)), "owned", 0.72
    )
    for text, (x, y) in labels:
        if (
            x > hx + 300
            and y > hy
            and text.startswith(("拥有：", "拥有:"))
            and not any(abs(cy - y) <= 12 for _, cy in stocks)
        ):
            stocks.append((x - 40, y))
    for x, y in sorted(stocks, key=lambda point: point[1]):
        aligned = [
            item
            for item, (ix, iy) in labels
            if hx + 55 <= ix < hx + 300
            and abs(iy - y) <= 12
            and re.fullmatch(r"[\u3400-\u9fff·]{1,16}", item)
        ]
        name = output_name(frame, hx, y, aligned)
        if not name:
            return header, None, "库存同一行的产物名称未能核对"
        outputs.append(
            RanchProduct(
                name,
                read_stock(nav, frame, labels, x, y, hx),
                -8 <= y - primary[0] <= 70,
            )
        )
    if sum(item.main for item in outputs) != 1:
        return header, None, "主产出与库存行未能核对"
    # Only an explicit modifier inside this pet's grazing tooltip qualifies.
    # The overview and labor pages show separate caretakers' facility bonuses.
    bonus = None
    for text, (x, y) in labels:
        value = re.fullmatch(r"(?:牧场|放牧)产出效率提升(\d+)[%％]", text)
        if value and hx - 60 <= x <= hx + 550 and levels[0] < y < hy:
            bonus = int(value[1])
    return header, RanchProfile(names[0], tuple(outputs), bonus), None


def pet_matches(frame, candidate, header, *, panel_frame=None):
    hx, hy = header
    return tooltip_portrait_matches(
        frame,
        candidate.point,
        (hx - 86, hy - 232, hx + 130, hy - 54),
        panel_frame=panel_frame,
    )


def inspect_ranch_profile(nav, frame, candidate, survey=None):
    if nav.scene(frame) != RANCH:
        return None, "当前界面不是牧场管理"
    if not candidate_is_hovered(frame, candidate):
        return None, "该格未出现悬停光边"
    header, profile, reason = (
        survey.panel(nav, frame) if survey else parse_panel(nav, frame)
    )
    if header and not pet_matches(frame, candidate, header):
        return None, "悬停卡片与详情头像未能核对"
    return profile, reason


def read_ranch_profile(nav, frame, candidate):
    return inspect_ranch_profile(nav, frame, candidate)[0]


def order_demand(cards):
    totals, shortages = Counter(), Counter()
    for card in cards:
        for need in card.get("needs", ()):
            item, want, have = need.get("item"), need.get("want"), need.get("have")
            if item and type(want) is int and want > 0:
                totals[item] += want
                if type(have) is int:
                    shortages[item] = max(shortages[item], want - have)
    return totals, shortages


def ranch_rank(profile, demand, prices):
    totals, board_shortages = demand

    def shortage(item):
        if item.owned is None:
            return board_shortages[item.name]
        return max(0, totals[item.name] - item.owned)

    main = next(item for item in profile.products if item.main)
    others = [item for item in profile.products if not item.main]
    main_gap = shortage(main)
    other_gap = max((shortage(item) for item in others), default=0)
    # Unit prices are comparable. Output rates and the chance of a byproduct
    # are absent from this panel, so do not manufacture an hourly valuation.
    return (
        bool(main_gap),
        bool(other_gap),
        main_gap,
        other_gap,
        profile.bonus or 0,
        prices.get(main.name, 0),
        max((prices.get(p.name, 0) for p in others), default=0),
        main.owned is not None,
        -(main.owned or 0),
        -min((p.owned for p in others if p.owned is not None), default=float("inf")),
    )


def ranch_priorities(runner, frame, candidates, on_unrated=None, survey=None):
    if not candidates:
        return {}
    survey = survey or RanchSurvey()
    if runner.nav.scene(frame) != RANCH:
        if on_unrated:
            for candidate in candidates:
                on_unrated(candidate, "当前界面不是牧场管理", frame)
        survey.checked += len(candidates)
        survey.progress(runner)
        return {}
    if survey.demand is None:
        survey.demand = order_demand(runner.unsolved)
        survey.prices = runner.db.today_prices()
    result = {}
    previous = frame
    previous_panel = survey.panels.get(survey.key(previous))
    for candidate in candidates:
        runner.check_day()
        runner.g.move(*candidate.point)
        elapsed = 0
        already_hovered = candidate_is_hovered(previous, candidate)
        for delay in (0.22, 0.23, 0.25, 0.45):
            runner.g.sleep(delay)
            elapsed += delay
            if elapsed < 0.65 and not already_hovered and previous_panel is None:
                continue
            observed = runner.g.frame()
            # The same sprite can denote another individual with different
            # stats. Give a lookalike or an unknown previous popup the normal
            # settlement time before attributing its displayed details.
            if (
                elapsed < 0.65
                and not already_hovered
                and (
                    previous_panel
                    and previous_panel[0]
                    and pet_matches(
                        observed, candidate, previous_panel[0], panel_frame=previous
                    )
                )
            ):
                continue
            profile, reason = inspect_ranch_profile(
                runner.nav, observed, candidate, survey
            )
            if profile:
                break
        if (
            not profile
            and reason == "该格未出现悬停光边"
            and candidate in ranch_candidates(observed, [candidate.base])
        ):
            original = portrait(frame, candidate.column, candidate.base)
            if same_portrait(
                original, portrait(observed, candidate.column, candidate.base)
            ):
                x, y = candidate.point
                runner.g.move(x, y + 18)
                runner.g.sleep(0.35)
                observed = runner.g.frame()
                profile, reason = inspect_ranch_profile(
                    runner.nav, observed, candidate, survey
                )
        if profile:
            result[candidate] = ranch_rank(profile, survey.demand, survey.prices)
        elif on_unrated:
            on_unrated(candidate, reason, observed)
        previous = observed
        previous_panel = survey.panels.get(survey.key(observed))
        survey.checked += 1
        survey.rated += candidate in result
        survey.progress(runner)
    return result

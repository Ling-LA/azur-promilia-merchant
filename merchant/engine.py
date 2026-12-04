import json
import math
import re
import time
from collections import Counter, defaultdict, deque
from datetime import datetime

import cv2
import numpy as np

from . import task_events
from .combat import CombatEncounter
from .facility import Facility, FieldSource, NoUsableSource, RecipeEntryMoved, SupplyDisabled, Unavailable, WorkshopQueued
from .field import Field, FieldTargetUnavailable, Sprite, ground_resource, health_bars
from .home import Home
from .item_names import split_names
from .market_list import (
    market_first_row_aligned,
    market_last_row_clipped,
    market_position,
    same_market_position,
)
from .navigation import Navigation, SceneUnavailable
from .ocr import OCRUnavailable
from .routes import recipes, replay
from .sale_categories import BASIC_SALE_CATEGORIES, allowed_sale_category, sale_category
from .store import GAME_ZONE, next_game_reset
from .strategy import (
    assess_sale,
    complete_order,
    expand_recipe,
    has_free_refresh_control,
    refresh_budget,
    reserved_for_orders,
    sale_value,
    select_order,
    valid_refresh_reading,
)
from .vision import difference, miniature, single_item_title
from .window import Stopped


SUBMIT_BUTTONS = {"提交", "提交订单", "交付", "交付订单", "完成订单", "提交材料"}


class NoMarketQuotes(Stopped):
    """A recognized market page supplied no usable quotes."""


class GameDayChanged(Stopped):
    """The board, reservations and prices must be read again for the new day."""


class ReceiptPending(Stopped):
    """The previous irreversible operation could not be verified on screen."""


class BasicMaterialCancelled(Stopped):
    """The game rejected our classification and returned to the unchanged market."""


def market_products(state):
    # The click point is 70 px below the card top. Its price ends at top + 149.
    return (
        product
        for product in state.get("products", ())
        if product["name"]
        and product["price"]
        and product["qty"]
        and 346 <= product["y"] - 70
        and product["y"] + 79 < 1160
    )


def market_cart_slots(frame):
    # Maximum-mode selections pack left to right. A filled slot has a cream
    # remove button with a dark dash and a dark quantity strip along its base.
    def slot(x, y):
        def shade(dx, dy):
            tile = frame.crop((x + dx - 6, y + dy - 1, x + dx + 7, y + dy + 2))
            return np.asarray(tile.convert("L")).mean()

        dash, above, below, strip = (
            shade(*point) for point in ((0, 0), (0, -7), (0, 7), (-7, 109))
        )
        if dash < 90 and min(above, below) > 205 and strip < 140:
            return True
        if min(dash, above, below, strip) > 190:
            return False
        return None

    first, second = slot(1884, 465), slot(2026, 472)
    if second is False and first is not None:
        return int(first)
    return None


def market_cart_icon_matches(before, product, cart):
    # Compare the item itself across the different card sizes and backgrounds.
    x, y = product["x"], product["y"]

    def gray(image, box):
        return cv2.GaussianBlur(np.asarray(image.crop(box).convert("L")), (5, 5), 1.3)

    icon = gray(before, (x + 92, y - 12, x + 148, y + 36))
    slot = gray(cart, (1887, 474, 1983, 556))
    if icon.std() < 10 or slot.std() < 10:
        return False
    return any(
        cv2.matchTemplate(
            slot, cv2.resize(icon, None, fx=scale, fy=scale), cv2.TM_CCOEFF_NORMED
        ).max()
        >= 0.84
        for scale in (0.84, 0.88, 0.92)
    )


def market_source_removed(before_names, after_names, selected):
    # After removing one card, its neighbours close the gap in the same order.
    # The viewport may gain cards at either end when the last row reflows.
    if before_names.count(selected) != 1 or selected in after_names or not all(after_names):
        return False
    remaining = tuple(name for name in before_names if name != selected)
    if not remaining:
        return not after_names
    return all(remaining) and any(
        tuple(after_names[start:start + len(remaining)]) == remaining
        for start in range(len(after_names) - len(remaining) + 1)
    )


def identity(card):
    return (
        card["name"],
        card["reward"],
        tuple((n["item"], n["want"]) for n in card["needs"]),
    )


def inspection_key(card, state):
    # A spelling change in an unreadable title does not create a new order.
    # Only limits repeated reads; transactions still use the full identity.
    needs = tuple((n.get("item") or unnamed_order_material(card), n["want"]) for n in card["needs"])
    return (card["slot"], tuple(state["quota"]), state.get("refresh"), card.get("tier"), card["reward"], needs)


def unnamed_order_material(card):
    needs = card.get("needs", ())
    if (
        len(needs) == 1
        and not needs[0].get("item")
        and card.get("reward")
        and card.get("tier") in {"普通", "中级", "高级"}
        and card.get("state") in SUBMIT_BUTTONS | {"材料不足"}
        and type(needs[0].get("want")) is int
        and needs[0]["want"] > 0
        and type(needs[0].get("have")) is int
        and needs[0]["have"] >= 0
    ):
        return single_item_title(card.get("name"))
    return None


def unidentified_order_need(card):
    if (
        card.get("name") and card.get("reward")
        and card.get("tier") in {"普通", "中级", "高级"}
        and card.get("state") in SUBMIT_BUTTONS | {"材料不足"}
    ):
        for index, need in enumerate(card["needs"]):
            if (
                not need.get("item") and type(need.get("want")) is int
                and need["want"] > 0 and type(need.get("have")) is int
                and need["have"] >= 0
            ):
                return index
    return None


def order_source_slots(cards, observations, routes):
    if not observations:
        return set(), set()
    by_need = defaultdict(set)
    for signature, old_slot, item, have, want in observations:
        by_need[item, have, want].add((signature, old_slot))
    blocked, same_card, original = set(), set(), set()
    for card in cards:
        signature = json.dumps(identity(card), ensure_ascii=False)
        slot = card["slot"]
        for need in card["needs"]:
            if (
                not need["item"]
                or need["have"] >= need["want"]
                or need["item"] in routes
            ):
                continue
            matches = by_need.get((need["item"], need["have"], need["want"]))
            if matches:
                blocked.add(slot)
                if (signature, slot) in matches:
                    original.add(slot)
                elif any(proof == signature for proof, _ in matches):
                    same_card.add(slot)
    return blocked, original or same_card


def refresh_control_matches(action, state, fresh, card, current):
    if action not in {"refresh", "refresh_no_source"}:
        return True
    if not current or fresh.get("refresh") != state["refresh"]:
        return False
    if action == "refresh_no_source":
        return has_free_refresh_control(card) and has_free_refresh_control(current)
    return current["tier"] == "普通" and current.get("refreshable", True)


def receipt_detail(kind, payload, state):
    fields = [("余额", payload.get("balance"), state.get("balance"))]
    if kind == "sell":
        week = state.get("week")
        fields.append(("本周收入", payload.get("week"), week[0] if week else None))
    elif kind == "submit":
        before, after = payload.get("quota"), state.get("quota")
        fields.append(
            ("订单余量", before[0] if before else None, after[0] if after else None)
        )
        notes = []
        for (label, old, new), updated in zip(
            fields, submission_changes(payload, state)
        ):
            if old is None:
                notes.append(f"交单前{label}未读出")
            elif new is None:
                notes.append(f"交单后{label}未读出（交单前 {old}）")
            elif updated:
                notes.append(f"{label} {old} → {new}")
            elif old == new:
                notes.append(f"{label}尚未刷新（仍为 {old}）")
            else:
                notes.append(f"{label} {old} → {new}（与本单预期变化不符）")
        return "，".join(notes)
    elif kind == "refresh":
        fields.append(("免费刷新", payload.get("remaining"), state.get("refresh")))
        replacement = next(
            (c for c in state["orders"] if c["slot"] == payload["slot"]), None
        )
        if replacement:
            if identity(replacement) == identity(payload["card"]):
                return (
                    f"免费刷新 {payload['remaining']} → {state['refresh']}，"
                    f"订单余量 {state['quota'][0]}/{state['quota'][1]}，余额 {state['balance']}，"
                    f"第{payload['slot'] + 1}张仍显示「{replacement['name']}」及相同材料"
                )
            fields.append(
                (
                    f"第{payload['slot'] + 1}张订单",
                    payload["card"]["name"],
                    replacement["name"],
                )
            )
        if payload.get("quota") and state.get("quota"):
            fields.append(("订单余量", payload["quota"][0], state["quota"][0]))
    return "，".join(
        f"{label} {before} → {after}"
        for label, before, after in fields
        if before is not None and after is not None
    )


def order_readout(state, card, slot):
    quota = state.get("quota")
    head = f"slot={slot} 看板={quota} 免费刷新={state.get('refresh')}"
    if not card:
        return f"{head} 卡片未读出"
    needs = "、".join(
        f"{n['item'] or '?'} {n['have']}/{n['want']}" for n in card["needs"]
    )
    stamp = " UP" if card.get("reward_up") else ""
    return f"{head} {card['name'] or '?'} {card['tier']} {card['reward']}{stamp} {card['state']} 库存[{needs}] 偏移={card.get('offset_y', 0)}"


def submission_payout(card):
    nominal = card["reward"]
    if card.get("reward_up") is not True:
        return nominal
    # The orange UP stamp identifies the observed 5% contract bonus. Require
    # an exact integer amount; rounding for other denominations is unverified.
    amount, remainder = divmod(nominal * 105, 100)
    return amount if not remainder else None


def submission_changes(payload, state):
    balance = state.get("balance")
    payout = submission_payout(payload["card"])
    paid = (
        balance is not None
        and payload["balance"] is not None
        and payout is not None
        and balance == payload["balance"] + payout
    )
    before, after = payload.get("quota"), state.get("quota")
    consumed = bool(
        before and after and before[1] == after[1] and after[0] == before[0] - 1
    )
    return paid, consumed


def verified(kind, payload, state):
    if kind == "sell":
        week = state.get("week")
        balance = state.get("balance")
        return (
            state["scene"] == "market"
            and state.get("income") == 0
            and week
            and week[0] == payload["week"] + payload["total"]
            and (
                balance is None
                or payload["balance"] is None
                or balance == payload["balance"] + payload["total"]
            )
        )
    if state["scene"] != "orders":
        return False
    before = payload.get("card")
    slot = next((c for c in state["orders"] if c["slot"] == payload.get("slot")), None)
    changed = slot is None or identity(slot) != identity(before)
    if kind == "refresh":
        if slot is not None and not changed:
            # A free roll can leave exactly the same visible commission. Only
            # attest the spent free use, with both wallet and full board known.
            quota = state.get("quota")
            cards = state["orders"]
            return bool(
                payload.get("order_card") == json.dumps(identity(before), ensure_ascii=False)
                and slot["slot"] == before.get("slot")
                and complete_order(before) and complete_order(slot)
                and has_free_refresh_control(before) and has_free_refresh_control(slot)
                and slot["tier"] == before["tier"]
                and slot.get("reward_up") == before.get("reward_up")
                and all(
                    type(new["have"]) is int and new["have"] == old["have"] >= 0
                    and type(new["want"]) is int and new["want"] > 0
                    for new, old in zip(slot["needs"], before["needs"])
                )
                and type(payload.get("balance")) is int
                and state.get("balance") == payload["balance"]
                and quota and tuple(quota) == tuple(payload.get("quota") or ())
                and quota[0] == len(cards) == len({c["slot"] for c in cards})
                and valid_refresh_reading(payload.get("remaining"))
                and valid_refresh_reading(state.get("refresh"))
                and state["refresh"] == payload["remaining"] - 1
            )
        previous_name = single_item_title(before.get("name"))
        new_name = unnamed_order_material(slot) if slot else None
        visible_replacement = (
            previous_name is not None
            and new_name is not None
            and complete_order(before)
            and len(set(previous_name) ^ set(new_name)) >= 3
            and payload.get("quota") is not None
            and payload.get("balance") is not None
            and state.get("balance") == payload["balance"]
        )
        return (
            slot is not None
            and sum(c["slot"] == payload["slot"] for c in state["orders"]) == 1
            and (complete_order(slot) or visible_replacement)
            and changed
            and (
                payload.get("balance") is None
                or state.get("balance") is None
                or state["balance"] == payload["balance"]
            )
            and (
                not payload.get("quota")
                or state.get("quota")
                and tuple(state["quota"]) == tuple(payload["quota"])
            )
            and state["refresh"] == payload["remaining"] - 1
        )
    if kind == "submit":
        paid, consumed = submission_changes(payload, state)
        # Identical commissions can occupy adjacent slots after a reflow.
        return (paid and consumed) or (changed and (paid or consumed))
    return False


class Runner:
    def __init__(self, game, reader, ledger, cfg, log=print):
        self.g, self.r, self.db, self.cfg, self.log = game, reader, ledger, cfg, log
        self.facility = Facility(game, reader, ledger, self.tick)
        self.nav = Navigation(game, reader, self.facility)
        self.facility.nav = self.nav
        self.routes = recipes()
        self.steps = 0
        self.unsolved = []
        self.field_retry_at = None
        self.board_scroll = 0
        self.board_view = None
        self.slot_positions = {}
        self.top_board_ids = None
        self.last_board_entry = 0
        self.order_stock = {}
        self.run_day = self.db.day
        self.field_yields = {}

    def check_day(self, *, before_transaction=False):
        if self.db.day != self.run_day:
            raise GameDayChanged("已跨游戏日，需重新读取订单和行情")
        if before_transaction:
            now = datetime.now(GAME_ZONE)
            seconds = (next_game_reset(now, self.db.reset_hour) - now).total_seconds()
            # A confirmation and its receipt can take nine seconds. Do not
            # stage an item or issue a request whose receipt straddles reset.
            if seconds <= 15:
                self.g.sleep(seconds + 0.1)
                raise GameDayChanged("已等到换日，需重新读取订单和行情")

    def read(self):
        return self.r.read(self.g.frame(), self.board_scroll)

    def sale_reservations(self):
        self.check_day()
        task_events.step("核对订单预留", "读取当日订单所需材料")
        board = self.board()
        self.check_day()
        quota = board.get("quota")
        cards = board.get("orders")
        if (
            board.get("scene") != "orders" or not quota or cards is None
            or len(cards) != quota[0] or len({c["slot"] for c in cards}) != len(cards)
            or any(
                not complete_order(card) or any(
                    type(n["have"]) is not int or n["have"] < 0
                    or type(n["want"]) is not int or n["want"] <= 0
                    for n in card["needs"]
                )
                for card in cards
            )
        ):
            raise Stopped("本游戏日的订单材料或数量未读全，暂缓出售")
        self.log(f"出售前已只读核对 {len(cards)} 张当日订单并预留材料。", flush=True)
        return cards

    def board(self, slot=None):
        task_events.step("读取订单看板", "核对全部卡位和配额" if slot is None else f"核对第 {slot + 1} 张订单")
        self.nav.go("orders")
        self.order_stock.clear()
        opened = self.nav.board_entries != self.last_board_entry
        self.last_board_entry = self.nav.board_entries
        previously_top = (self.top_board_ids is not None or bool(self.slot_positions)) and abs(self.board_scroll) <= 12
        if slot is None and (opened or previously_top):
            frame = self.g.frame()
            quota = self.r.board_quota(frame)
            if quota and 0 <= quota[0] <= 4:
                state = self.r.read(frame, 0)
                cards = state.get("orders", [])
                ids = Counter(identity(card) for card in cards)
                heads = sorted(self.r.board_heads(frame))
                stable_layout = True
                if not opened and ids != self.top_board_ids:
                    # The quota can remain unchanged when a card is replaced.
                    # Re-read the physical row without scrolling or relying on its title.
                    fresh = self.g.frame()
                    repeated = sorted(self.r.board_heads(fresh))
                    stable_layout = self.r.board_quota(fresh) == quota and len(heads) == len(repeated) and all(
                        a[0] == b[0] and abs(a[2] - b[2]) <= 8 for a, b in zip(heads, repeated)
                    )
                if (
                    state.get("quota") == quota
                    and self.is_full_top_view(state)
                    and len(heads) == len(cards)
                    and stable_layout
                ):
                    self.board_scroll = 0
                    self.board_view = state
                    self.slot_positions = {card["slot"]: 0 for card in cards}
                    self.top_board_ids = ids
                    if all(complete_order(card) for card in cards):
                        self.log(f"当前屏已读全 {len(cards)} 张订单。", flush=True)
                    else:
                        self.log(f"当前屏可见全部 {len(cards)} 个订单卡位，原地复核未识别材料。", flush=True)
                    return state
        self.board_view = None
        self.slot_positions.clear()
        self.top_board_ids = None
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.5)
            snapshot = self._scan_board(slot)
            if snapshot is not None:
                if slot is None:
                    self.log(
                        f"已完整扫描看板，共 {len(snapshot['orders'])} 张订单。",
                        flush=True,
                    )
                return snapshot
        raise Stopped("三次重读后，订单数量或滚动位置仍无法核对")

    @staticmethod
    def is_full_top_view(view):
        quota = view.get("quota")
        cards = view.get("orders", [])
        if (
            view.get("scene") != "orders"
            or not quota
            or len(cards) != quota[0]
            or len({card["slot"] for card in cards}) != len(cards)
        ):
            return False
        phase = view.get("row_phase")
        if cards and (phase is None or min(phase, 660 - phase) > 12):
            return False
        return all(
            0 <= card["slot"] < 4
            and card.get("offset_y") is not None
            and abs(card["offset_y"]) <= 12
            for card in cards
        )

    def _scan_board(self, slot):
        self.g.scroll(1670, 910, 50)
        self.g.sleep(0.45)
        self.board_scroll = 0
        seen = {}
        positions = {}
        last_picture = None
        stationary = 0
        reached_end = False
        quota = None
        refresh = None
        anchor_phase = 0
        unanchored_steps = 0
        for _ in range(36):
            state = self.read()
            if state.get("scene") != "orders" or state.get("quota") is None:
                return None
            first_view = quota is None
            if not first_view and (state["quota"] != quota or (
                refresh is not None and state.get("refresh") is not None and state["refresh"] != refresh
            )):
                return None
            quota = state["quota"]
            refresh = state.get("refresh")
            phase = state["row_phase"]
            if phase is None and state["orders"]:
                return None
            if first_view and phase is not None and min(phase, 660 - phase) > 15:
                # A wheel request alone does not establish row zero.
                return None
            if any(c["slot"] == slot and complete_order(c) for c in state["orders"]):
                self.board_view = state
                return state
            for card in state["orders"]:
                previous = seen.get(card["slot"])
                if (previous and complete_order(previous) and complete_order(card)
                        and inspection_key(previous, state) != inspection_key(card, state)):
                    # The same measured slot changed while the board was being
                    # traversed. Do not combine cards from two different boards.
                    return None
                if previous is None or (
                    not complete_order(previous) and complete_order(card)
                ):
                    seen[card["slot"]] = card
                    positions[card["slot"]] = self.board_scroll
            if len(seen) >= state["quota"][0]:
                break
            if reached_end:
                raise Stopped(
                    f"订单看板已停在同一页，重新读图仍只核对到 {len(seen)}/{quota[0]} 张，已停止滚动。"
                )
            if phase is not None:
                anchor_phase = phase
            # Submitted orders can leave an entire row empty. Pass the gap
            # without repeatedly sending small wheel movements to bare wood.
            ticks = 6 if unanchored_steps >= 2 else 2
            self.g.scroll(1670, 910, -ticks)
            self.g.sleep(0.55)
            unanchored_steps += ticks // 2
            frame = self.g.frame()
            picture = miniature(frame.crop((850, 215, 2450, 1210)), (140, 86))
            if last_picture is not None and difference(picture, last_picture) <= 1.5:
                stationary += 1
            else:
                stationary = 0
            last_picture = picture
            heads = self.r.board_heads(frame)
            if heads and stationary >= 2:
                # Both independent wheel attempts left the visible card image
                # in place. Ignore small OCR fluctuations in its measured row.
                reached_end = True
                continue
            if not heads:
                # A stationary fragment of a light order card proves the
                # physical end. Unmarked wood may still separate occupied rows.
                has_paper = (picture.min(axis=2) > 155).mean() > 0.04
                last_row = (quota[1] - 1) // 4
                passed_all_rows = self.board_scroll + 90 * unanchored_steps >= 660 * last_row + 405
                reached_end = stationary >= 2 and (has_paper or passed_all_rows)
                continue
            new_phase = heads[0][2] % 660
            advance = (anchor_phase - new_phase + 5) % 660 - 5
            if unanchored_steps > 1 or phase is None:
                # Two wheel notches move the board about 90 normalized pixels.
                # Use this only to resolve whole rows. The visible heading
                # supplies the measured pixel offset, including an end stop.
                expected = 90 * unanchored_steps
                advance += 660 * round((expected - advance) / 660)
                if advance < -4 or abs(advance - expected) > 100:
                    return None
            elif advance > 395:
                return None
            unanchored_steps = 0
            if abs(advance) > 4:
                self.board_scroll += advance
        if len(seen) != quota[0]:
            return None
        if slot is None:
            self.board_view = state
            self.slot_positions = positions
            if abs(self.board_scroll) <= 12 and self.is_full_top_view(state):
                self.top_board_ids = Counter(identity(card) for card in state["orders"])
            return dict(state, orders=sorted(seen.values(), key=lambda c: c["slot"]))
        self.board_view = state
        return state

    def locate_order(self, slot):
        if not getattr(self, "board_view", None) or slot not in self.slot_positions:
            return self.board(slot)
        target = self.slot_positions[slot]
        view = self.board_view
        if any(c["slot"] == slot for c in view["orders"]):
            self.log(f"第 {slot + 1} 张订单在当前页，原地复核。", flush=True)
            return self.read()
        # Seek from the current viewport. Limit each movement to under half a
        # row so a visible heading can disambiguate the measured scroll offset.
        still_reads = 0
        for movement in range(1, 17):
            distance = target - self.board_scroll
            if abs(distance) < 25:
                return self.read()
            ticks = min(6, max(1, round(abs(distance) / 45)))
            direction = 1 if distance > 0 else -1
            self.g.scroll(1670, 910, -direction * ticks)
            self.g.sleep(0.55)
            frame = self.g.frame()
            expected = max(0, self.board_scroll + direction * ticks * 45)
            heads = self.r.board_heads(frame)
            if heads:
                phase = heads[0][2] % 660
                measured = max(0, 660 * round((expected + phase) / 660) - phase)
                if abs(measured - expected) > 150:
                    return None
                still_reads = still_reads + 1 if abs(measured - self.board_scroll) <= 4 else 0
                self.board_scroll = measured
                view = self.r.read(frame, measured)
                if view.get("scene") != "orders" or any(
                    c["slot"] == slot for c in view["orders"]
                ):
                    self.log(
                        f"从当前页定向滚动 {movement} 次，复核第 {slot + 1} 张订单。",
                        flush=True,
                    )
                    return view
                if still_reads >= 2:
                    return None
            else:
                # Empty rows can separate occupied ones. Only a later visible
                # heading and a matching card can authorize a click.
                self.board_scroll = expected
                still_reads = 0
        return self.read()

    def confirm_order(self, state, card, action):
        slot = card["slot"]
        fresh = self.locate_order(slot)
        if fresh is None:
            self.log(
                f"slot={slot} 定向滚动后的行位置无法核对，重新扫描看板。", flush=True
            )
            return {}, None
        confirmed = 0
        for attempt in range(4):
            if attempt:
                self.g.sleep(0.3)
                fresh = self.read()
            current = next(
                (c for c in fresh.get("orders", ()) if c["slot"] == slot), None
            )
            matches = (
                fresh.get("scene") == "orders"
                and fresh.get("quota") == state["quota"]
                and current is not None
                and complete_order(current)
                and identity(current) == identity(card)
                and (
                    current["state"] == card["state"]
                    or (
                        card.get("stock_estimate")
                        and action == "submit"
                        and current["state"] in SUBMIT_BUTTONS
                    )
                )
                and current["tier"] == card["tier"]
                and (
                    action != "submit"
                    or current.get("reward_up", False) == card.get("reward_up", False)
                )
                and all(
                    seen["have"] == old["have"]
                    or (
                        card.get("stock_estimate")
                        and old["have"] == old["want"]
                        and seen["have"] >= old["want"]
                    )
                    for seen, old in zip(current["needs"], card["needs"])
                )
                and refresh_control_matches(action, state, fresh, card, current)
            )
            if matches:
                confirmed += 1
                if (attempt == 0 and action != "refresh_no_source") or confirmed == 2:
                    if getattr(self, "slot_positions", None):
                        self.board_view = fresh
                        self.slot_positions[slot] = self.board_scroll
                    return fresh, current
            else:
                confirmed = 0
                if attempt == 0:
                    self.log(
                        f"{action} 操作前读数变化，原地复读。上次 {order_readout(state, card, slot)}。当前 {order_readout(fresh, current, slot)}",
                        flush=True,
                    )
        return fresh, None

    def identify_order_material(self, state, card, expected, index=0):
        def material(view):
            if (
                not view
                or view.get("scene") != "orders"
                or view.get("quota") != state["quota"]
                or view.get("refresh") != state.get("refresh")
            ):
                return None
            rows = [c for c in view["orders"] if c["slot"] == card["slot"]]
            if len(rows) != 1:
                return None
            current = rows[0]
            if (
                identity(current) != identity(card)
                or current["tier"] != card["tier"]
                or current["state"] != card["state"]
                or unidentified_order_need(current) != index
                or any(a["have"] != b["have"] for a, b in zip(current["needs"], card["needs"]))
            ):
                return None
            return current["needs"][index]

        if not material(self.locate_order(card["slot"])):
            return False
        self.g.sleep(0.25)
        frame = self.g.frame()
        need = material(self.r.read(frame, self.board_scroll))
        if need is None:
            return False
        picture = self.r.order_item_picture(frame, need)
        self.check_day()
        self.nav.click(need["center"], need.get("y", 622))
        detail, _ = self.nav.wait({"details"})
        names = []
        for attempt in range(2):
            if attempt:
                self.g.sleep(0.25)
                detail = self.g.frame()
            if self.facility.scene(detail) != "details":
                break
            name = self.r.fields(
                detail, {"name": ("detail_name", (1090, 482, 1790, 551), False)}
            )["name"]
            if not name or name != expected:
                matches = [
                    label
                    for label, _ in self.nav.labels(detail, (1085, 482, 1785, 550))
                ]
                # Some commission titles describe the craft or abbreviate its
                # name. Require both detail readers to agree on the actual item.
                if not name and expected and matches == [expected]:
                    name = expected
                elif matches != [name]:
                    name = None
            if not name or single_item_title(name + "大量供应") != name:
                break
            names.append(name)
        if self.nav.scene(detail) == "details":
            self.nav.click(2105, 470)
        after, _ = self.nav.wait({"orders"})
        self.check_day()
        current = material(self.r.read(after, self.board_scroll))
        if len(names) != 2 or names[0] != names[1] or current is None:
            return False
        current_icon = self.r.order_item_picture(after, current)
        center = np.asarray(current_icon.convert("L"))[10:-10, 10:-10]
        dark, light = np.percentile(center, (10, 90))
        if (
            light - dark < 30
            or difference(miniature(picture, (26, 26)), miniature(current_icon, (26, 26)))
            >= 6
        ):
            return False
        self.r.remember_order_item(names[0], current_icon)
        self.log(
            f"第 {card['slot'] + 1} 张订单的第 {index + 1} 项材料已由详情双读核实为 {names[0]}，已保存卡面图标。",
            flush=True,
        )
        return names[0]

    def merge_board_view(self, state, view, submitted_slot=None):
        quota = state["quota"]
        expected = (quota[0] - int(submitted_slot is not None), quota[1])
        if (
            view.get("scene") != "orders"
            or tuple(view.get("quota") or ()) != expected
            or view.get("refresh") != state.get("refresh")
        ):
            return None
        phase = view.get("row_phase")
        if (
            phase is not None
            and abs((phase + self.board_scroll + 330) % 660 - 330) > 20
        ):
            return None
        cards = {c["slot"]: c for c in state["orders"] if c["slot"] != submitted_slot}
        for current in view["orders"]:
            old = cards.get(current["slot"])
            if old is None:
                return None
            if not complete_order(current):
                # An unreadable neighbour cannot authorize a click. Keep the
                # last identified card until we can confirm its own slot.
                continue
            if identity(current) != identity(old):
                return None
            cards[current["slot"]] = current
        if len(cards) != expected[0]:
            return None
        self.board_view = view
        for current in view["orders"]:
            self.slot_positions[current["slot"]] = self.board_scroll
        if submitted_slot is not None:
            self.slot_positions.pop(submitted_slot, None)
        self.top_board_ids = (
            Counter(identity(c) for c in view["orders"])
            if abs(self.board_scroll) <= 12 and self.is_full_top_view(view)
            else None
        )
        return {**state, **view, "orders": list(cards.values())}

    def board_after_submit(self, state, slot):
        # A board with no saved viewport cannot certify the other rows.
        if not self.slot_positions:
            return None
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.25)
            snapshot = self.merge_board_view(state, self.read(), submitted_slot=slot)
            if snapshot is not None:
                card = next(c for c in state["orders"] if c["slot"] == slot)
                for need in card["needs"]:
                    if need["item"] in self.order_stock:
                        self.order_stock[need["item"]] -= need["want"]
                self.update_order_stock(snapshot)
                self.log(
                    f"已用当前页更新看板，剩余 {len(snapshot['orders'])} 张订单。",
                    flush=True,
                )
                return snapshot
        self.log("交单后当前页与所存卡位或额度不符，重新核对完整看板。", flush=True)
        return None

    def update_order_stock(self, snapshot):
        """Project measured stock onto unseen cards. Buttons still require a live read."""
        visible = {c["slot"] for c in self.board_view["orders"] if complete_order(c)}
        evidence = defaultdict(list)
        for card in self.board_view["orders"]:
            if not complete_order(card):
                continue
            for need in card["needs"]:
                evidence[need["item"]].append((need["have"], need["want"]))
        for item, ratios in evidence.items():
            # A full card may cap its quantity at its own requirement. A short
            # card (or an uncapped surplus) gives the actual owned quantity.
            exact = {have for have, want in ratios if have != want}
            measured = next(iter(exact), self.order_stock.get(item))
            if measured is not None and all(
                have in (measured, min(measured, want)) for have, want in ratios
            ):
                self.order_stock[item] = measured
            else:
                self.order_stock.pop(item, None)
        for i, card in enumerate(snapshot["orders"]):
            if card["slot"] in visible or not complete_order(card):
                continue
            revised = [
                dict(n, have=min(n["want"], self.order_stock[n["item"]]))
                if n["item"] in self.order_stock
                else n
                for n in card["needs"]
            ]
            if revised != card["needs"] and card["state"] in SUBMIT_BUTTONS | {
                "材料不足"
            }:
                ready = all(n["have"] >= n["want"] for n in revised)
                snapshot["orders"][i] = dict(
                    card,
                    needs=revised,
                    state="提交订单" if ready else "材料不足",
                    stock_estimate=True,
                )

    def supply_view_matches(self, state, view, scroll):
        """Check every fully visible slot against its former position after re-entry."""
        if (
            view.get("scene") != "orders"
            or view.get("quota") != state["quota"]
            or state.get("refresh") is None
            or view.get("refresh") != state.get("refresh")
        ):
            return False
        phase = view.get("row_phase")
        if phase is None or abs((phase + scroll + 330) % 660 - 330) > 15:
            return False
        old = {c["slot"]: c for c in state["orders"]}
        current = {c["slot"]: c for c in view["orders"]}
        # Reader accepts cards with a visible heading and action button. Allow
        # a few pixels at the clipping edges for the heading's native offset.
        expected = {slot for slot in old if -70 <= 660 * (slot // 4) - scroll <= 405}
        return (
            bool(current)
            and expected <= current.keys()
            and all(
                slot in old
                and complete_order(c)
                and identity(c) == identity(old[slot])
                and c.get("tier") == old[slot].get("tier")
                and c.get("reward_up", False) == old[slot].get("reward_up", False)
                for slot, c in current.items()
            )
        )

    def reopen_order_view(self, state):
        self.nav.go("orders")
        self.check_day()
        if not self.slot_positions:
            return None
        opened = self.nav.board_entries != self.last_board_entry
        positions = [0] if opened else list(dict.fromkeys((self.board_scroll, 0)))
        snapshot = None
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.25)
            frame = self.g.frame()
            anchored = []
            for position in positions:
                if anchored and position == 0:
                    phase = anchored[0][1]["row_phase"]
                    if min(phase, 660 - phase) > 15:
                        continue
                view = self.r.read(frame, position)
                if self.supply_view_matches(state, view, position):
                    anchored.append((position, view))
            if len(anchored) > 1:
                # Identical rows cannot prove which one is on screen. Anchor
                # the top once, then seek the requested slot without a sweep.
                self.g.scroll(1670, 910, 50)
                positions = [0]
                continue
            if anchored:
                self.board_scroll, view = anchored[0]
                snapshot = self.merge_board_view(state, view)
                if snapshot is not None:
                    self.last_board_entry = self.nav.board_entries
                    return snapshot
        return None

    def board_after_supply(self, state, card, need, result):
        slot = card["slot"]
        self.order_stock.clear()  # This recipe may have consumed other cached materials.
        if (
            slot not in self.slot_positions
            or not isinstance(result, dict)
            or result.get("item") != need["item"]
            or result.get("after", -1) < need["want"]
        ):
            return None
        snapshot = self.reopen_order_view(state)
        if snapshot is not None:
            view = self.locate_order(slot)
            for attempt in range(3):
                if attempt:
                    self.g.sleep(0.25)
                    view = self.read()
                if not view or not self.supply_view_matches(
                    snapshot, view, self.board_scroll
                ):
                    continue
                actual = next((c for c in view["orders"] if c["slot"] == slot), None)
                if not actual:
                    continue
                live = next(
                    (
                        n
                        for n in actual["needs"]
                        if n["item"] == need["item"] and n["want"] == need["want"]
                    ),
                    None,
                )
                ready = all(n["have"] >= n["want"] for n in actual["needs"])
                expected_buttons = SUBMIT_BUTTONS if ready else {"材料不足"}
                measured = result["after"]
                if (
                    not live
                    or actual["state"] not in expected_buttons
                    or any(
                        n["have"] not in (measured, min(measured, n["want"]))
                        for c in view["orders"]
                        for n in c["needs"]
                        if n["item"] == need["item"]
                    )
                ):
                    continue
                snapshot = self.merge_board_view(snapshot, view)
                if snapshot is not None:
                    self.last_board_entry = self.nav.board_entries
                    self.order_stock[need["item"]] = result["after"]
                    self.update_order_stock(snapshot)
                    self.log(
                        f"补料后原卡位已核对第 {slot + 1} 张 {card['name']}，{need['item']} {live['have']}/{need['want']}，继续使用订单快照。",
                        flush=True,
                    )
                    return snapshot
        self.log(
            "补料后卡位、库存或看板额度无法与原记录核对，重读完整看板。", flush=True
        )
        self.board_view = self.top_board_ids = None
        return None

    def page(self, page):
        self.nav.go(page)
        if page == "market":
            task_events.step("核实市场界面", "已进入交易市场，读取商品栏和本周额度")
        state = self.read()
        if state["scene"] != page:
            raise Stopped("页签切换未生效")
        return state

    def tick(self, amount=1):
        self.check_day()
        if self.steps + amount > self.cfg["maximum_actions_per_run"]:
            raise Stopped("本轮已达到操作预算")
        self.steps += amount

    def gather_shortage(self, source):
        field = Field(
            self.nav, self.db, self.log,
            avoid_obstacles=self.cfg.get("gather_avoid_obstacles", True),
            auto_battle=self.cfg.get("gather_auto_battle", True),
        )
        missing = source.missing
        target = getattr(source, "target", None)
        initial = None
        after = None
        points_done = 0
        collected = 0
        self.log(f"配方还缺 {source.item} × {missing}，开始按需采集", flush=True)
        while missing > 0:
            # A batch, like a workshop order, has one inventory receipt.
            # Each pickup still checks the game day before sending input.
            self.tick()
            average = self.field_yields.get(source.item)
            limit = 100
            estimate = average or 1
            if average is None and ground_resource(source.item):
                # A tree can yield 16 units in one interaction. Until we have
                # a measured yield, sample up to four nearby trees or deposits.
                limit, estimate = 4, 16
            stock_plan = {}
            if target is None:
                points = min(limit, math.ceil(missing / estimate))
            else:
                # The recipe and the catalogue can observe different inventory.
                # Select the batch from the freshest catalogue reading before F.
                points = limit
                stock_plan = dict(target_stock=target, units_per_point=estimate)
            try:
                result = field.run(
                    source.item,
                    pick=True,
                    flight=self.cfg.get("gather_flight", True),
                    points=points,
                    before_pick=self.check_day,
                    **stock_plan,
                )
            except GameDayChanged:
                # Settle any already-sent pickups before discarding the old
                # commission. The catalogue's material inventory survives reset.
                self.reconcile()
                raise
            if target is not None and result.get("item") != source.item:
                raise Stopped(f"本批库存回执与采集目标 {source.item} 不符")
            enough = target is not None and result["after"] >= target
            if result["points"] > 0 and result["collected"] > 0:
                if not (
                    result.get("unconfirmed_yield") or result.get("unconfirmed_last_pick")
                ):
                    self.field_yields[source.item] = (
                        result["collected"] / result["points"]
                    )
            elif not (
                result["points"] == 0
                and result["after"] - result["before"] == result["collected"]
                and (result["collected"] > 0 or (enough and result["collected"] == 0))
            ):
                raise Stopped(f"{source.item} 本批采集点数或库存增量未核实")
            if initial is None:
                initial = result["before"]
            after = result["after"]
            points_done += result["points"]
            collected += result["collected"]
            missing = max(
                0, (target if target is not None else initial + source.missing) - after
            )
            self.log(
                f"{source.item} 库存 {result['before']} → {result['after']}，尚缺 {max(0, missing)}",
                flush=True,
            )
        return dict(
            item=source.item,
            before=initial,
            after=after,
            collected=collected,
            points=points_done,
        )

    def fulfill_need(self, need, *, limit=None, ingredient=None, source=None, absolute_target=None):
        if ingredient is not None and limit is None:
            raise ValueError("制作中间原料时需要指定数量")
        self.check_day()
        task_events.step("核对补料来源", need["item"])
        gather = (
            self.gather_shortage if self.cfg.get("auto_field_supply", True) else None
        )
        try:
            result = self.facility.supply_to_target(
                need,
                self.cfg["production_wait_seconds"],
                limit=limit,
                ingredient=ingredient,
                gather=gather,
                check_day=self.check_day,
                log=self.log,
                **({"absolute_target": absolute_target} if absolute_target is not None else {}),
                **({"source": source} if source is not None else {}),
            )
        except FieldTargetUnavailable as error:
            if self.db.pending():
                raise
            self.check_day()
            raise Unavailable(str(error)) from error
        if ingredient is None and result.get("item") != need["item"]:
            raise Stopped(f"成品库存回执与订单材料 {need['item']} 不符")
        expected = need["want"]
        if ingredient is not None:
            expected = result["before"] + limit
        elif limit is not None:
            expected = min(expected, need["have"] + limit)
        if absolute_target is not None:
            expected = absolute_target(expected)
        if result["target"] < expected or result["after"] < result["target"]:
            raise Unavailable(
                f"{result['item']} 当前库存 {result['after']}，仍未达到目标 {expected}"
            )
        self.log(
            f"{result['item']} 库存 {result['before']} → {result['after']}，目标 {result['target']} 已达到。",
            flush=True,
        )
        return result

    def fulfill_order_need(self, need, *, source=None):
        if self.cfg.get("auto_craft", True):
            return self.fulfill_need(need, **({"source": source} if source is not None else {}))
        if not self.cfg.get("auto_field_supply", True):
            raise SupplyDisabled("自动制作与野外补料均已关闭，保留缺料订单")
        if source is not None and not isinstance(source, FieldSource):
            raise RecipeEntryMoved("自动制作已关闭，从订单材料详情另查直接采集入口")
        if source is None:
            self.check_day()
            try:
                self.facility.open_source(
                    need["center"], need.get("y", 622), need["item"], stay=True, field_only=True
                )
            except FieldSource as entry:
                source = entry
            else:
                raise SupplyDisabled("未核实区域采集入口，保留缺料订单")
        return self.fulfill_need(need, source=source)

    def recorded_supply(self, state, card, need):
        slot, item, target = card["slot"], need["item"], need["want"]
        materials = {item}
        remaining = [item]
        while remaining:
            inputs = set(self.routes.get(remaining.pop(), {}).get("inputs", ()))
            remaining.extend(inputs - materials)
            materials.update(inputs)

        def visible_stock(view):
            ratios = defaultdict(list)
            for visible in (view or {}).get("orders", ()):
                if not complete_order(visible):
                    continue
                for n in visible["needs"]:
                    if n["item"] in materials and n["item"] != item:
                        if (
                            type(n["have"]) is not int
                            or type(n["want"]) is not int
                            or n["have"] < 0
                            or n["want"] < 1
                        ):
                            return None
                        ratios[n["item"]].append((n["have"], n["want"]))
            stock = {}
            for name, counts in ratios.items():
                exact = {have for have, want in counts if have != want}
                if len(exact) > 1:
                    return None
                have = next(iter(exact), max(n for n, _ in counts))
                if any(n not in (have, min(have, want)) for n, want in counts):
                    return None
                stock[name] = (have, bool(exact))
            return stock

        def current():
            snapshot = self.reopen_order_view(state)
            if snapshot is None:
                snapshot = self.board()
            if (
                snapshot["quota"] != state["quota"]
                or snapshot["refresh"] != state["refresh"]
            ):
                raise Stopped("录制路线前后订单看板已变化，需重新核实")
            view = self.locate_order(slot)
            previous = None
            for attempt in range(4):
                if attempt:
                    self.g.sleep(0.25)
                    view = self.read()
                same = next(
                    (
                        c
                        for c in (view or {}).get("orders", ())
                        if c["slot"] == slot
                        and complete_order(c)
                        and identity(c) == identity(card)
                    ),
                    None,
                )
                have = (
                    next(
                        (
                            n["have"]
                            for n in same["needs"]
                            if n["item"] == item and n["want"] == target
                        ),
                        None,
                    )
                    if same is not None
                    else None
                )
                # Once the root is complete, only its own two readings can
                # settle the receipt; no other ingredient will be replayed.
                observed = (
                    {} if type(have) is int and have >= target else visible_stock(view)
                )
                if (
                    type(have) is int
                    and have >= 0
                    and observed is not None
                    and (have, observed) == previous
                ):
                    merged = self.merge_board_view(snapshot, view)
                    if merged is not None:
                        return merged, have, observed
                previous = (have, observed)
            raise Stopped("录制路线的原卡位和材料库存未能连续核实")

        def plan(have, stock):
            try:
                return expand_recipe(item, target - have, self.routes, stock)
            except KeyError as error:
                raise Unavailable(
                    f"录制配方所需的 {error.args[0]} 没有足够的可见库存或已录制来源"
                ) from error

        self.order_stock.clear()
        snapshot, have, observed = current()
        while have < target:
            stock = Counter({name: count for name, (count, _) in observed.items()})
            todo = plan(have, stock)
            reserved = sum(batches for _, batches in todo)
            self.tick(reserved)
            self.check_day(before_transaction=True)
            number = self.db.begin(
                "route",
                dict(item=item, before=have, target=target, slot=slot, card=card),
            )
            try:
                while todo:
                    product, batches = todo[0]
                    route = self.routes[product]
                    if batches > reserved:
                        self.tick(batches - reserved)
                        reserved = batches
                    for _ in range(batches):
                        reserved -= 1
                        replay(self.g, route, before_action=self.check_day)
                    snapshot, after, fresh_stock = current()
                    if product == item or after >= target:
                        observed = fresh_stock
                        break
                    # Unlisted inputs have only the declared recipe yields.
                    # A visible shortage gives an exact stock. A full order row
                    # can be capped; it proves at least that many are available.
                    for name, units in route.get("inputs", {}).items():
                        stock[name] -= batches * units
                    stock[product] += batches * route["yield"]
                    for name, (count, exact) in fresh_stock.items():
                        if (
                            name == product
                            and exact
                            and name in observed
                            and count <= observed[name][0]
                        ):
                            raise ReceiptPending(
                                f"录制子路线后 {name} 库存未增加，流水 {number} 待核对"
                            )
                        stock[name] = count if exact else max(count, stock[name])
                    observed = fresh_stock
                    todo = plan(after, stock)
            finally:
                # A byproduct can eliminate already budgeted later operations.
                self.steps -= reserved
            if after <= have:
                raise ReceiptPending(
                    f"录制路线后 {item} 库存未增加，流水 {number} 待核对"
                )
            self.db.finish(
                number,
                "verified",
                f"原卡位 {item} 库存 {have} → {after}，目标 {target}",
            )
            have = after
        self.order_stock[item] = have
        self.update_order_stock(snapshot)
        return snapshot

    def reconcile(self):
        row = self.db.pending()
        if row:
            task_events.step("复核未决流水", f"流水 {row['id']}")
            payload = json.loads(row["payload"])
            if row["kind"] == "claim":
                if self.facility.recover_workshop_claim(row["id"], payload, row["day"]):
                    return
                raise ReceiptPending(
                    f"流水 {row['id']} 工坊领取待核对，{payload.get('item', '货品')} 领取前库存 "
                    f"{payload.get('stock_before', '未知')}。请在工坊打开对应配方，复核原完成格和领取后库存。"
                )
            if row["kind"] == "craft" and row["day"] == self.db.day and payload.get("prior_queue"):
                if self.facility.recover_queued_craft(row["id"], payload, row["day"]):
                    return
            if row["kind"] == "dispatch":
                from .dispatch import Dispatch

                if Dispatch(self).recover(row["id"], payload):
                    return
            if row["kind"] == "food_claim" and row["day"] == self.db.day:
                if Home(self).recover_food_claim(row["id"], payload) is not None:
                    return
            if row["kind"] == "field_gather":
                if self.recover_gather(
                    row["id"],
                    payload,
                    expired=row["day"] != self.db.day,
                    started_at=row["time"],
                ):
                    return
            if row["kind"] == "gather" and self.recover_station(row["id"], payload):
                return
            if (
                row["kind"] in {"home_claim", "hub_collect"}
                and row["day"] == self.db.day
            ):
                frame = self.g.frame()
                scene = self.nav.scene(frame)
                if scene == "home_reward":
                    self.db.finish(row["id"], "verified", "已核对收获物品清单")
                    return
                level_seen = "已看到家园升级，仅凭升级未能确认原收取"
                if scene == "home_level" or row["detail"] == level_seen:
                    if scene == "home_level":
                        with self.db.db:
                            self.db.db.execute(
                                "UPDATE actions SET detail=? WHERE id=? AND status='pending'",
                                (level_seen, row["id"]),
                            )
                        self.nav.close_home_receipts(scene, frame=frame)
                    if self.recovered_empty_home_source(
                        row["kind"], payload.get("source")
                    ):
                        self.db.finish(
                            row["id"],
                            "verified",
                            "关闭升级后两次核对原收取入口已无产出",
                        )
                        return
                    raise ReceiptPending(
                        f"流水 {row['id']} 仅看到家园升级，原收取结果待核对"
                    )
                if row["kind"] == "home_claim" and self.recovered_empty_home_source(
                    "home_claim", payload.get("source")
                ):
                    self.db.finish(
                        row["id"], "verified", "恢复时两次核对原设施已无可领取产出"
                    )
                    return
            if row["kind"] == "hub_collect" and row["day"] == self.db.day:
                key = payload.get("source")
                if key in {"ranch", "building"}:
                    Home(self).baskets([key], pending=row["id"])
                    return
            if row["kind"] in {"refresh", "submit", "sell"}:
                selling = row["kind"] == "sell"
                opened_market = False
                for _ in range(8 if selling else 5):
                    frame = self.g.frame()
                    state = (
                        self.r.sale_receipt(frame) if selling else
                        self.r.read(frame, payload.get("board_scroll", 0))
                    )
                    if selling and not opened_market and state["scene"] != "market":
                        scene = self.nav.scene(frame)
                        if scene in {"orders", "hub", "world", "menu", "market_settlement", "market_news"}:
                            opened_market = True
                            try:
                                frame = self.nav.go("market")
                            except SceneUnavailable:
                                continue
                            state = self.r.sale_receipt(frame)
                    if self.receipt_matches(row["kind"], row["day"], payload, state):
                        self.finish_receipt(
                            row["id"], row["kind"], row["day"], payload, state
                        )
                        return
                    if state["scene"] == "unknown":
                        self.facility.dismiss_reward(frame)
                    self.g.sleep(0.35)
                if selling:
                    week = state.get("week")
                    wallet = payload.get("balance")
                    total = payload["total"]
                    wallet_target = wallet + total if wallet is not None else "未读出"
                    weekly = week[0] if week else "未读出"
                    current_wallet = state.get("balance")
                    raise ReceiptPending(
                        f"流水 {row['id']} 待核对，出售{payload.get('name', '货品')}应收 {total}。"
                        f"预计本周收入 {payload['week'] + total}，当前 {weekly}。"
                        f"预计余额 {wallet_target}，当前 {current_wallet if current_wallet is not None else '未读出'}。"
                        "请在货品出售页查看本周收入和待售栏后重试。"
                    )
                if row["kind"] == "refresh":
                    slot = payload["slot"]
                    card = next((c for c in state.get("orders", ()) if c["slot"] == slot), {})
                    raise ReceiptPending(
                        f"流水 {row['id']}（refresh）待核对。第 {slot + 1} 张原卡「{payload['card']['name']}」，"
                        f"当前「{card.get('name') or '未读出'}」。免费刷新应从 {payload['remaining']} "
                        f"降至 {payload['remaining'] - 1}，当前 {state.get('refresh')}；"
                        f"看板 {state.get('quota')}，余额 {state.get('balance')}，界面 {state['scene']}。"
                    )
            raise ReceiptPending(
                f"流水 {row['id']}（{row['kind']}）待核对，使用 pending 查看原始读数"
            )

    def recovered_empty_home_source(self, kind, source):
        if kind == "home_claim" and source in {"buildings", "farm"}:
            dest = source

            def available(frame):
                return self.facility.home_output_available(frame, source)
        elif kind == "hub_collect" and source in {"building", "ranch"}:
            dest = "hub"
            x, y = (508, 976) if source == "building" else (2218, 1166)

            def available(frame):
                return self.nav.landmark(
                    frame, source + "_basket", (x - 65, y - 68, x + 65, y + 68)
                )
        else:
            return False
        frame = self.nav.go(dest)
        for attempt in range(2):
            if attempt:
                self.g.sleep(0.3)
                frame = self.g.frame()
            if self.nav.scene(frame) != dest or available(frame) is not False:
                return False
        return True

    def station_material_detail(self, frame, expected=None):
        if self.facility.scene(frame) != "details":
            raise Unavailable("未能确认材料详情页")
        name = self.r.fields(
            frame, {"name": ("detail_name", (1090, 482, 1790, 551), False)}
        )["name"]
        if expected and name != expected:
            if expected in [
                s for s, _ in self.nav.labels(frame, (1085, 482, 1785, 550))
            ]:
                name = expected
        if not name:
            raise Unavailable("未能确认材料详情的名称")
        stock = self.r.market_count(frame, (512, 477, 723, 514), "qty")
        sources = []
        for label, (_, cy) in self.nav.labels(frame, (1100, 657, 1830, 964)):
            if "家园" in label:
                title = label.split("家园", 1)[1].strip(" 一·．。，.-—:：")
                if title and self.facility.match(frame, "source_arrow", cy - 786, 28):
                    sources.append((title, cy))
        return name, stock, sources

    def inspect_station_need(self, need, path, item, station_prefix, legacy, branches):
        """Inspect recipe and source links without sending a collection or craft."""
        pos = (need["center"], need.get("y", 622))
        if not path:
            self.nav.click(*pos)
            frame, _ = self.nav.wait({"details"})
            child = self.station_material_detail(frame, item)
        else:
            # Use the same named source link used by normal order production.
            # Inspect each input's actual name before descending another level.
            for depth, parent in enumerate(path):
                self.facility.open_source(*pos, parent, stay=not legacy)
                frame = self.g.frame()
                if self.facility.scene(frame) != "production":
                    raise Unavailable(f"{parent} 的来源不是生产配方")
                selected = self.facility.product(frame)[0]
                if selected != parent:
                    raise Unavailable(f"所选父配方为 {selected}，期望 {parent}")
                wanted = path[depth + 1] if depth + 1 < len(path) else item
                children = []
                for pos, _ in self.facility.materials(frame):
                    self.nav.click(*pos)
                    detail, _ = self.nav.wait({"details"})
                    child = self.station_material_detail(detail, wanted)
                    children.append(child[0])
                    if child[0] == wanted and wanted == item:
                        break
                    self.nav.click(2105, 470)
                    frame, _ = self.nav.wait({"production"})
                    if self.facility.product(frame)[0] != parent:
                        raise Unavailable("原料详情关闭后父配方已变动")
                    if child[0] == wanted:
                        break
                    if (
                        legacy
                        and depth == len(path) - 1
                        and child[0] not in path
                        and any(
                            source.endswith(
                                ("室", "铺", "坊", "台", "炉", "工房", "厨房")
                            )
                            for source, _ in child[2]
                        )
                    ):
                        branches.append(child[0])
                else:
                    self.log(
                        f"{parent} 的实读原料 {children}，未见 {wanted}", flush=True
                    )
                    return None

        name, stock, sources = child
        matching = [
            (s, y)
            for s, y in sources
            if not station_prefix or station_prefix in s or s in station_prefix
        ]
        if name != item or stock is None or not matching:
            raise Unavailable(
                f"所选详情为 {name}，实存 {stock}，来源 {[s for s, _ in sources]}"
            )
        self.g.sleep(0.25)
        fresh, _ = self.nav.wait({"details"})
        second = self.station_material_detail(fresh, item)
        if second[:2] != (item, stock):
            raise Unavailable(f"{item} 两次详情库存不一致：{stock} / {second[:2]}")
        chosen = next(
            ((s, y) for s, y in second[2] if any(t == s for t, _ in matching)), None
        )
        if chosen is None:
            raise Unavailable(f"{item} 两次读取的来源不一致")
        source, y = chosen
        if legacy:
            # Legacy records have no instance ID. Verify the station reached
            # from the named material instead of assuming the currently open one.
            self.nav.click(1908, y)
            station_frame, scene = self.nav.wait({"gather", "ranch", "production"})
            if scene not in {"gather", "ranch"}:
                raise Unavailable(f"{source} 入口实际为 {scene}")
            seen = None
            for _ in range(8):
                current = self.facility.station_name(station_frame, scene)
                if seen and current == seen:
                    break
                seen = current
                self.g.sleep(0.2)
                station_frame = self.g.frame()
                if self.nav.scene(station_frame) != scene:
                    raise Unavailable(f"{source} 核对站号时设施画面已变化")
            else:
                raise Unavailable(f"{source} 站号未能稳定读出，最后读数 {seen}")
            title = re.sub(r"\s*\d+\s*[/／]\s*\d+\s*$", "", seen)
            if source not in title and title not in source:
                raise Unavailable(f"详情来源 {source} 与实际站号 {seen} 不符")
            source = f"{source}（{seen}）"
        return stock, source, path, y

    def station_empty(self, source, station):
        # Gathering facilities show enhancement counts below their title.
        # After a restart only the named item's inventory can link an
        # apparent empty grid to the original collection.
        if source == "gather":
            return False
        for attempt in range(2):
            if attempt:
                self.g.sleep(0.25)
            frame = self.g.frame()
            if (
                self.nav.scene(frame) != source
                or self.facility.station_name(frame, source) != station
                or self.facility.station_has_output(frame, source) is not False
            ):
                return False
        return True

    def recover_station(self, number, payload):
        item = payload.get("item")
        if not isinstance(item, str) or not item:
            return False
        legacy = not any(key in payload for key in ("before", "station", "parents"))
        before, station, parents = (
            payload.get(k) for k in ("before", "station", "parents")
        )
        prefix = "牧场" if legacy and payload.get("source") in ("牧场", "ranch") else ""
        if not legacy:
            source = payload.get("source")
            if (
                (before is not None and (type(before) is not int or before < 0))
                or not isinstance(station, str)
                or not station
                or source not in ("gather", "ranch")
                or not isinstance(parents, list)
                or len(parents) > 8
                or any(not isinstance(s, str) or not s for s in parents)
                or len(set(parents)) != len(parents)
                or item in parents
            ):
                return False
            if self.station_empty(source, station):
                self.db.finish(
                    number,
                    "verified",
                    f"恢复时两次核对同一{station}产出已空；原料{item}",
                )
                return True
            prefix = re.sub(r"\s*\d+\s*[/／]\s*\d+\s*$", "", station)
        board = self.board()
        choices = deque()
        for card in board["orders"]:
            for need in card["needs"]:
                root = need["item"]
                path = ([] if root == item else [root]) if legacy else parents
                if root and root == (path[0] if path else item):
                    choices.append((card, root, path))
        if not choices:
            visible = [n.get("item") for c in board["orders"] for n in c["needs"]]
            self.log(
                f"恢复 {item} 时未找到原料的订单入口，当前看板物品 {visible}。",
                flush=True,
            )
        tried = set()
        while choices:
            card, root, path = choices.popleft()
            key = (root, path[-1] if path else item)
            if key in tried:
                continue
            self.log(
                f"恢复 {item}：复核第 {card['slot'] + 1} 张订单材料 {root}，路径 {' → '.join(path) or item}。",
                flush=True,
            )
            view = self.board(card["slot"])
            current = next(
                (
                    c
                    for c in view.get("orders", [])
                    if c["slot"] == card["slot"] and identity(c) == identity(card)
                ),
                None,
            )
            if current is None:
                self.log(
                    f"第 {card['slot'] + 1} 张订单身份已变化，当前可见 {[(c['slot'] + 1, c['name']) for c in view.get('orders', [])]}",
                    flush=True,
                )
                continue
            tried.add(key)
            need = next(n for n in current["needs"] if n["item"] == root)
            branches = []
            try:
                result = self.inspect_station_need(
                    need, path, item, prefix, legacy, branches
                )
            except (Unavailable, SceneUnavailable) as exc:
                self.log(
                    f"恢复 {item} 时未能沿 {' → '.join(path) or root} 核实库存：{exc}",
                    flush=True,
                )
                continue
            if not result:
                if legacy and len(path) < 8:
                    choices.extend((card, root, [*path, branch]) for branch in branches)
                continue
            stock, source_label, ancestry, source_y = result
            origin = " → ".join([*ancestry, item, source_label])
            if legacy:
                detail = f"旧流水未记录领取前库存，首次结果未能确认。依据{origin}双次实读当前库存{stock}，按实存继续计划"
                self.db.finish(number, "unconfirmed", detail)
            elif before is not None and stock > before:
                detail = f"{origin}两次核对同名原料库存 {before} → {stock}"
                self.db.finish(number, "verified", detail)
            else:
                self.nav.click(1908, source_y)
                self.nav.wait({source, "gather", "ranch", "production"})
                if not self.station_empty(source, station):
                    return False
                detail = f"从{origin}重开并两次核对同一{station}已排空。原料实存{stock}"
                self.db.finish(number, "verified", detail)
            self.log(detail, flush=True)
            return True
        return False

    def recover_gather(self, number, payload, *, expired=False, started_at=None):
        item, before = payload.get("item"), payload.get("before")
        if not item or type(before) is not int or before < 0:
            return False
        confirmed = payload.get("confirmed_points", 0)
        if "confirmed_points" in payload and (
            type(confirmed) is not int
            or type(payload.get("points")) is not int
            or payload["points"] < 1
            or not 0 <= confirmed <= payload["points"]
        ):
            return False
        field = Field(
            self.nav, self.db, self.log,
            avoid_obstacles=self.cfg.get("gather_avoid_obstacles", True),
            auto_battle=self.cfg.get("gather_auto_battle", True),
        )
        previous = self.nav.frame_observer
        self.nav.frame_observer = field.combat.frame
        day = self.db.day
        single = (
            type(payload.get("points")) is int
            and payload["points"] == 1
            and type(payload.get("work")) is bool
        )

        def stock():
            _, first = field.select(item)
            self.g.sleep(0.35)
            frame, _ = self.nav.wait({"catalog"})
            second = field.detail(frame)
            owned = first.get("owned", "")
            if (
                item not in (first.get("name"), first.get("clean_name"))
                or item not in (second.get("name"), second.get("clean_name"))
                or not owned.isdigit()
                or owned != second.get("owned")
            ):
                return None, False, frame
            tracking = first.get("toggle") == second.get("toggle") == "取消追踪"
            return int(owned), tracking, frame

        def verified_gain(owned):
            detail = f"恢复采集时两次核对 {item} 库存 {before} → {owned}"
            if "confirmed_points" in payload:
                detail += f"，已确认 {confirmed} 个采集点"
            self.db.finish(number, "verified", detail)
            self.log(detail, flush=True)

        try:
            unchanged = 0
            delay_checked = False
            for attempt in range(4):
                if attempt:
                    self.g.sleep(0.7)
                try:
                    current = self.g.frame()
                    field.combat.frame(current)
                    if (
                        single
                        and payload["work"]
                        and self.nav.scene(current) == "world"
                        and health_bars(current)
                    ):
                        self.log(
                            f"{item} 仍有资源耐久条，等待当前作业结束再核对库存。",
                            flush=True,
                        )
                        for _ in range(90):
                            self.g.sleep(1)
                            observed, _ = self.nav.wait({"world"})
                            if not health_bars(observed):
                                break
                        else:
                            return False
                    owned, tracking, frame = stock()
                except CombatEncounter as encounter:
                    unchanged = 0
                    field.combat.resolve(encounter)
                    continue
                if owned is not None and owned - before >= max(1, confirmed):
                    verified_gain(owned)
                    return True
                if confirmed and owned is not None and owned >= before:
                    # Marker changes survived the restart. Allow late stock
                    # updates but keep the receipt pending if they fall short.
                    continue
                if owned != before:
                    return False
                unchanged += 1
                if expired or self.db.day != day:
                    if unchanged < 2:
                        continue
                    detail = (
                        f"跨日两轮复核 {item} 库存均为 {before}，无净增，结束旧采集"
                    )
                    self.db.finish(number, "cancelled", detail)
                    self.log(detail, flush=True)
                    return True
                if not (single and tracking and started_at):
                    return False
                if not delay_checked:
                    try:
                        age = (
                            datetime.now(GAME_ZONE) - datetime.fromisoformat(started_at)
                        ).total_seconds()
                    except (TypeError, ValueError):
                        return False
                    if age < 0:
                        return False
                    delay_checked = True
                    if age < 90:
                        self.g.sleep(90 - age)
                        unchanged = 0
                        continue
                if unchanged < 3:
                    continue
                self.log(
                    f"{item} 已连续三轮核对无净增，正在确认同材料的不同采集点。",
                    flush=True,
                )
                if not self.replace_unconfirmed_gather(
                    field, item, frame, payload.get("first_pick"), day
                ):
                    return False
                # A delayed reward can arrive while the map is open.
                owned, tracking, _ = stock()
                if owned is not None and owned > before:
                    verified_gain(owned)
                    return True
                if owned != before or not tracking or self.db.day != day:
                    return False
                detail = f"{item} 三轮双读库存均为 {before}，已核实改追不同点并复读无净增，结束原采集尝试"
                self.db.finish(number, "cancelled", detail)
                self.log(detail, flush=True)
                field.clear_rejected_picks(item)
                field.gathering_routes.pop(item, None)
                return True
        except CombatEncounter as encounter:
            field.combat.resolve(encounter)
            return False
        finally:
            self.nav.frame_observer = previous
        return False

    def replace_unconfirmed_gather(self, field, item, frame, first_pick, day):
        from .interaction_caption import PREFIX as caption_prefix
        from .map_target import choose_alternative

        sprite = Sprite(frame)
        self.nav.go("world")
        world, _ = self.nav.wait({"world"})
        if self.db.day != day or health_bars(world):
            return False
        same_start = False
        if isinstance(first_pick, dict):
            source = first_pick.get("row")
            original = first_pick.get("marker")
            visual = (
                isinstance(source, list)
                and len(source) == 2
                and isinstance(source[1], str)
                and source[1].startswith(caption_prefix)
            )
            if (
                isinstance(source, list)
                and len(source) == 2
                and isinstance(original, list)
                and len(original) == 3
                and all(type(v) is int for v in original)
                and 0 <= original[2] <= 6
            ):
                for attempt in range(2):
                    if attempt:
                        self.g.sleep(0.2)
                        world, _ = self.nav.wait({"world"})
                    marker = field.marker(world, sprite)
                    if (
                        marker is None
                        or marker.metres is None
                        or marker.metres > 6
                        or abs(marker.metres - original[2]) > 2
                        or math.hypot(marker.x - original[0], marker.y - original[1])
                        > 35
                    ):
                        break
                    if visual:
                        observed = field.candidate_pick(world, item, True)
                        if not observed or not field.same_resource_row(
                            world, source, observed=observed
                        ):
                            break
                    elif field.resource_row(world) != tuple(source):
                        break
                else:
                    same_start = True
            self.log(
                f"{item} 采前选项 {source[0] + ' 资源行字形' if visual else source}，标记 {original}，当前原点双帧核对{'一致' if same_start else '未证实'}。",
                flush=True,
            )
        if not choose_alternative(
            field, item, sprite, reason="待核对采集", leaving_interaction=True
        ):
            return False
        marker = field.stationary_marker(sprite)
        # Without a matching pre-F snapshot, also clear the old six-metre
        # interaction area before releasing the receipt.
        return (
            self.db.day == day
            and marker is not None
            and marker.metres is not None
            and (same_start or marker.metres > 8)
        )

    def finish_receipt(self, number, kind, action_day, payload, state):
        # The card, wallet and quota animate independently. Once the receipt is
        # proven, preserve it even if focus or OCR is lost during observation.
        try:
            if (
                kind == "submit"
                and not all(submission_changes(payload, state))
                and payload.get("balance") is not None
                and payload.get("quota")
                and action_day == self.db.day
            ):
                deadline = time.monotonic() + 1
                for _ in range(4):
                    if time.monotonic() + 0.25 > deadline + 0.01:
                        break
                    self.g.sleep(0.25)
                    if action_day != self.db.day:
                        break
                    try:
                        frame = self.g.frame()
                        if self.r.scene(frame) != "orders":
                            continue
                        observed = {
                            "quota": self.r.board_quota(frame),
                            "balance": self.r.balance(frame),
                        }
                    except OCRUnavailable:
                        break
                    if action_day == self.db.day and all(
                        submission_changes(payload, observed)
                    ):
                        state = observed
                        break
        finally:
            detail = receipt_detail(kind, payload, state)
            self.db.finish(number, "verified", detail)
        return detail

    def receipt_matches(self, kind, action_day, payload, state):
        if action_day != self.db.day:
            # A new day's free count, quota and card identities are independent
            # of yesterday's click. Require durable wallet evidence as well.
            if kind not in {"sell", "submit"} or payload.get("balance") is None:
                return False
            amount = (
                payload["total"]
                if kind == "sell"
                else submission_payout(payload["card"])
            )
            if amount is None or state.get("balance") != payload["balance"] + amount:
                return False
        if not verified(kind, payload, state):
            return False
        if kind != "refresh":
            return True
        self.g.sleep(0.25)
        other = self.r.read(self.g.frame(), payload.get("board_scroll", 0))
        if action_day != self.db.day or not verified(kind, payload, other):
            return False

        def observation(view):
            card = next(c for c in view["orders"] if c["slot"] == payload["slot"])
            return (
                identity(card),
                card["tier"],
                card["state"],
                tuple(n["have"] for n in card["needs"]),
                view["refresh"],
                view.get("quota"),
                view.get("balance"),
            )

        return observation(state) == observation(other)

    def sell_confirmation(self, frame, *, allow_ocr_only=True):
        cancel = self.nav.landmark(frame, "sell_cancel", (1218, 846, 1340, 923))
        ok = self.nav.landmark(frame, "sell_ok", (1610, 846, 1740, 923))
        if (
            cancel
            and ok
            and self.nav.landmark(frame, "sell_body", (1100, 650, 1450, 732))
        ):
            return "selected_goods"
        if not allow_ocr_only and not (cancel and ok):
            return None
        labels = self.r.ocr.fields(
            frame,
            {
                "body": ((970, 645, 1615, 724), False),
                "cancel": ((1218, 853, 1340, 913), True),
                "ok": ((1600, 852, 1740, 916), True),
            },
        )
        if not (cancel or labels["cancel"] == "取消") or not (
            ok or labels["ok"] in {"确认", "确定"}
        ):
            return None
        body = re.sub(r"[\s，,。？?！!]", "", labels["body"])
        if body in {"是否确认出售选中的货品", "确认出售选中的货品"}:
            return "selected_goods"
        if body == "确定售卖基础素材么加工后产品会获得更多收益":
            return "basic_material"
        return None

    def dialog(self, kind, frame):
        # Require both transaction-specific context and the actual confirm control.
        if kind == "sell":
            return (1670, 884) if self.sell_confirmation(frame) == "selected_goods" else None
        im = frame.crop((440, 270, 2120, 1190)).resize((1260, 690))
        words = self.r.ocr.words(im)
        body = "".join(str(w[0]) for w in words).replace(" ", "")
        expected = {"refresh": "刷新", "submit": "提交", "sell": "出售"}[kind]
        if expected not in body or any(s in body for s in ("消耗钻", "购买", "付费")):
            return None
        if kind == "refresh" and any(
            s in body
            for s in ("花费", "支付", "扣费", "消耗金币", "消耗货币", "消耗星币")
        ):
            return None
        if "取消" not in body:
            return None
        for i, (s, x, y, w, h) in enumerate(words):
            if y < 300 or x < 720:
                continue
            if s in {"确认", "确定"}:
                return round(440 + (x + w / 2) / 0.75), round(270 + (y + h / 2) / 0.75)
            if (
                s == "确"
                and i + 1 < len(words)
                and words[i + 1][0] in {"定", "认"}
                and abs(words[i + 1][2] - y) < 10
            ):
                return round(440 + (x + w) / 0.75), round(270 + (y + h / 2) / 0.75)
        return None

    def cancel_basic_material_sale(self, number, payload):
        self.facility.click(1280, 884)
        stable = 0
        last_slots = None
        for _ in range(8):
            self.g.sleep(0.35)
            frame = self.g.frame()
            state = self.r.sale_receipt(frame)
            slots = market_cart_slots(frame) if state["scene"] == "market" else None
            if (
                self.db.day != self.run_day
                or slots not in (0, 1)
                or self.sell_confirmation(frame, allow_ocr_only=False) is not None
                or not state.get("week")
                or state["week"][0] != payload["week"]
                or payload.get("balance") is None
                or state.get("balance") != payload["balance"]
                or state.get("income") != (payload["total"] if slots else 0)
            ):
                stable = 0
                continue
            stable = stable + 1 if slots == last_slots else 1
            last_slots = slots
            if stable >= 2:
                self.db.finish(number, "cancelled", "游戏提示基础素材，已取消并核对原余额、周收入和待售栏")
                raise BasicMaterialCancelled("游戏提示所选货品包含基础素材，已取消出售")
        raise ReceiptPending(f"已点击取消基础素材出售，流水 {number} 的钱包、额度或待售栏尚未核实")

    def transact(self, kind, payload, xy):
        if kind == "sell" and not allowed_sale_category(payload.get("name"), self.cfg):
            raise Stopped("商品不在所选出售分类，已停止出售")
        self.tick()
        # Sales performed this guard immediately before staging their stack.
        self.check_day(before_transaction=kind != "sell")
        n = self.db.begin(kind, payload)
        if self.db.day != self.run_day:
            self.db.finish(n, "cancelled", "换日，尚未发送游戏输入")
            raise GameDayChanged("交易前已换日，需重新读取看板")
        self.facility.click(*xy)
        confirmed = set()
        deadline = time.monotonic() + 9
        while time.monotonic() < deadline:
            frame = self.g.frame()
            state = self.r.sale_receipt(frame) if kind == "sell" else self.r.read(frame, self.board_scroll)
            if self.receipt_matches(kind, self.run_day, payload, state):
                detail = self.finish_receipt(n, kind, self.run_day, payload, state)
                self.log(f"已核对 {kind}，流水 {n}，{detail}")
                return
            unknown = state["scene"] == "unknown"
            stage, ok = kind, None
            if self.db.day == self.run_day:
                if kind == "sell" and (unknown or state["scene"] == "market"):
                    stage = self.sell_confirmation(frame, allow_ocr_only=unknown)
                    if stage == "basic_material" and sale_category(payload["name"]) not in BASIC_SALE_CATEGORIES:
                        self.cancel_basic_material_sale(n, payload)
                    if stage in {"selected_goods", "basic_material"}:
                        ok = (1670, 884)
                elif unknown and kind not in confirmed:
                    ok = self.dialog(kind, frame)
            if ok and stage not in confirmed and self.db.day == self.run_day:
                self.facility.click(*ok)
                confirmed.add(stage)
                if kind == "sell":
                    # Each distinct confirmation can start its own transition.
                    # A lingering copy of the same dialog gets no new input or time.
                    deadline = time.monotonic() + 9
                    label = "基础素材出售" if stage == "basic_material" else "所选货品出售"
                    self.log(f"流水 {n} 已确认「{label}」，等待出售回执。")
            elif unknown and not ok:
                self.facility.dismiss_reward(frame)
            self.g.sleep(0.35)
        raise Stopped(f"流水 {n} 已发送，未核对到结果，已暂停")

    def orders(
        self,
        refresh_only=False,
        refresh_limit=None,
        *,
        quote_scan_days=None,
        on_first_board=None,
        maintenance_due=None,
    ):
        if refresh_limit is not None and (not refresh_only or refresh_limit < 1):
            raise ValueError("单次任务的刷新上限必须为正整数，且仅适用于刷新任务")
        task_events.step("进入订单看板", "检查可刷新的订单" if refresh_only else "检查订单和材料缺口")
        self.page("orders")
        blocked = {}
        policy_deferred = set()
        field_retries = {}
        self.field_retry_at = None
        workshop_cards = self.db.workshop_order_cards(self.run_day)
        workshop_rechecks = {}
        workshop_started = {}
        inspected_materials = set()
        rescanned_cards = set()
        observations = self.db.unavailable_order_sources(self.run_day)
        previous_refresh = self.db.last_order_refresh(self.run_day)
        refreshed = 0
        changed_reads = Counter()
        snapshot = None
        while True:
            self.check_day()
            day = self.db.day
            state = self.board() if snapshot is None else snapshot
            snapshot = None
            self.check_day()
            if state["scene"] != "orders" or state["quota"] is None:
                raise Stopped("订单看板或数量未完整识别")
            if len(state["orders"]) != state["quota"][0]:
                raise Stopped("识别出的订单张数与看板数量不符")
            if self.db.day != day:
                continue
            if on_first_board:
                on_first_board(day, state)
                on_first_board = None
            used = self.db.count("refresh")
            last_remaining = self.db.refresh_remaining()
            no_source, original = order_source_slots(
                state["orders"], observations, self.routes
            )
            unchanged_refresh = set()
            if (
                previous_refresh
                and previous_refresh.get("card")
                and type(previous_refresh.get("remaining")) is int
                and state.get("refresh") == previous_refresh["remaining"] - 1
            ):
                unchanged_refresh = {
                    c["slot"]
                    for c in state["orders"]
                    if c["slot"] == previous_refresh.get("slot")
                    and identity(c) == identity(previous_refresh["card"])
                }
            blocked_slots = {
                c["slot"]
                for c in state["orders"]
                if identity(c) in blocked
                and any(n["have"] < n["want"] for n in c["needs"])
            }
            unreadable_slots = {
                c["slot"]
                for c in state["orders"]
                if changed_reads[inspection_key(c, state)] >= 2
            }
            now = time.monotonic()
            for key, deadline in tuple(workshop_rechecks.items()):
                if deadline <= now:
                    del workshop_rechecks[key]
            waiting_workshop = {
                identity(c): c["slot"] for c in state["orders"]
                if identity(c) in workshop_rechecks
                and any(n["have"] < n["want"] for n in c["needs"])
            }
            waiting_slots = {
                c["slot"] for c in state["orders"] if identity(c) in waiting_workshop
            }
            skip_refresh = unchanged_refresh.union(
                c["slot"] for c in state["orders"] if identity(c) in policy_deferred
                or json.dumps(identity(c), ensure_ascii=False) in workshop_cards
            )
            visible = (
                {c["slot"] for c in self.board_view["orders"]}
                if self.board_view
                else set()
            )
            ranked = dict(
                state,
                orders=sorted(
                    state["orders"],
                    key=lambda c: (
                        c["slot"] not in visible,
                        abs(
                            self.slot_positions.get(c["slot"], self.board_scroll)
                            - self.board_scroll
                        ),
                    ),
                ),
            )
            prices = self.db.today_prices()

            def choose_order(excluded=()):
                if refresh_limit is not None and refreshed >= refresh_limit:
                    return None
                return select_order(
                    ranked,
                    self.cfg,
                    used,
                    lambda _: True,
                    prices=prices,
                    blocked_slots=blocked_slots,
                    waiting_slots=(unreadable_slots | waiting_slots).union(excluded),
                    no_source_slots=no_source,
                    original_source_slots=original,
                    skip_refresh_slots=skip_refresh,
                    last_remaining=last_remaining,
                    refresh_only=refresh_only,
                    allow_quote_scan=quote_scan_days is not None
                    and day not in quote_scan_days,
                )
            choice = choose_order()
            if not refresh_only and (not choice or choice[0] != "submit"):
                unknown = next(
                    (
                        c
                        for c in ranked["orders"]
                        if unidentified_order_need(c) is not None
                        and inspection_key(c, state) not in inspected_materials
                    ),
                    None,
                )
                if unknown is not None:
                    inspected_materials.add(inspection_key(unknown, state))
                    index = unidentified_order_need(unknown)
                    try:
                        confirmed = self.identify_order_material(
                            state, unknown, unnamed_order_material(unknown), index
                        )
                    except SceneUnavailable as error:
                        self.nav.go("orders")
                        self.log(str(error), flush=True)
                        confirmed = False
                    if not confirmed:
                        self.log(
                            f"第 {unknown['slot'] + 1} 张 {unknown['name']} 的第 {index + 1} 项材料未能由详情核实，本轮保留原卡。",
                            flush=True,
                        )
                    if self.slot_positions:
                        if confirmed:
                            resolved = dict(
                                unknown,
                                needs=[
                                    dict(n, item=confirmed) if j == index else n
                                    for j, n in enumerate(unknown["needs"])
                                ],
                            )
                            state = dict(
                                state,
                                orders=[
                                    resolved if c["slot"] == unknown["slot"] else c
                                    for c in state["orders"]
                                ],
                            )
                        snapshot = self.merge_board_view(state, self.read())
                    continue
            if not choice:
                unread = {c["slot"] for c in state["orders"] if not complete_order(c)}
                untried = {
                    inspection_key(c, state) for c in state["orders"] if c["slot"] in unread
                } - rescanned_cards
                if not refresh_only and untried:
                    rescanned_cards.update(untried)
                    self.log("仍有订单的读数不全，重新扫描看板并复核材料。", flush=True)
                    inspected_materials.difference_update(untried)
                    continue
                if waiting_workshop and not refresh_only:
                    if maintenance_due and maintenance_due():
                        self.unsolved = state["orders"]
                        return None
                    first = min(waiting_workshop, key=workshop_rechecks.get)
                    delay = max(0.0, workshop_rechecks.pop(first) - time.monotonic())
                    task_events.step("回工坊核对制作", f"其他订单暂无可执行操作，重查第 {waiting_workshop[first] + 1} 张"
                                     f"订单的实际队列（上次预计剩余 {delay:.0f} 秒）")
                    snapshot = state
                    continue
                self.unsolved = state["orders"]
                self.field_retry_at = min(
                    (
                        field_retries[identity(c)]
                        for c in self.unsolved
                        if identity(c) in field_retries
                    ),
                    default=None,
                )
                state["refresh_used"] = used
                state["refresh_available"] = (
                    refresh_budget(
                        state.get("refresh"),
                        self.cfg["daily_refresh_limit"],
                        used,
                        last_remaining,
                    )
                    if self.cfg.get("auto_refresh", True)
                    else 0
                )
                if (
                    self.cfg.get("auto_refresh", True)
                    and used < self.cfg["daily_refresh_limit"]
                    and not valid_refresh_reading(state.get("refresh"), last_remaining)
                ):
                    self.log(
                        f"刷新余量未核实（本次读数 {state.get('refresh')}，上次已确认余量 {last_remaining}），已保留剩余订单。"
                    )
                if not refresh_only:
                    for c in self.unsolved:
                        reason = blocked.get(identity(c))
                        if c["slot"] in unread:
                            reason = "卡面或材料详情仍未读全"
                        elif c["slot"] in unreadable_slots:
                            reason = "操作前两次复核不一致"
                        elif c["slot"] in no_source:
                            reason = "缺料且已核实无可用来源"
                            if c["slot"] in unchanged_refresh:
                                reason += "；上次已扣 1 次免费刷新，当前仍为同一张卡，保留剩余次数"
                        needs = "、".join(
                            f"{n['item'] or '未识别材料'} {n['have']}/{n['want']}" for n in c["needs"]
                        )
                        self.log(
                            f"第 {c['slot'] + 1} 张「{c['name'] or '未识别订单'}」仍待处理："
                            f"{needs}。{reason or c['state'] or '按钮未识别'}", flush=True,
                        )
                return state
            action, card, need = choice
            if action == "scan":
                quote_scan_days.clear()
                quote_scan_days.add(day)
                self.log("有多个可刷新订单，先读取今日行情以比较材料成本。", flush=True)
                try:
                    self.market(False, execute=False)
                except NoMarketQuotes as error:
                    self.log(f"{error}，本次将按订单报酬比较。", flush=True)
                # The market visit may span a refresh or change the selected card.
                # Read the board and budget again before selecting any transaction.
                continue
            slot = card["slot"]
            source_refresh = action == "refresh" and slot in no_source
            fresh, fresh_card = self.confirm_order(
                state, card, "refresh_no_source" if source_refresh else action
            )
            if self.db.day != day:
                continue
            if fresh_card is None:
                key = inspection_key(card, state)
                changed_reads[key] += 1
                if changed_reads[key] >= 2:
                    self.log(
                        f"slot={slot} {card['name']} 两轮独立复查仍不一致，本轮保留该订单，继续检查其他卡位。",
                        flush=True,
                    )
                if self.slot_positions and (
                    action == "submit" or card.get("stock_estimate")
                ):
                    snapshot = self.merge_board_view(state, fresh)
                continue
            self.log(f"{card['name']} · {card['reward']} · {action}", flush=True)
            task_events.step(
                {"submit": "提交订单", "refresh": "刷新订单", "supply": "补齐订单材料"}[action],
                f"第 {slot + 1} 张 · {card['name']} · 报酬 {card['reward']}",
            )
            if action == "supply":
                if need:
                    need = fresh_card["needs"][card["needs"].index(need)]
                checking = need
                self.facility.order_card = json.dumps(identity(fresh_card), ensure_ascii=False)
                other_action = choose_order({slot})
                other_due = min((workshop_rechecks[k] for k in waiting_workshop
                                 if waiting_workshop[k] != slot), default=float("inf"))
                self.facility.stay_for_order_queue = lambda: (
                    other_action is None and time.monotonic() < other_due
                    and not (maintenance_due and maintenance_due())
                )
                try:
                    try:
                        result = self.fulfill_order_need(need)
                    except Unavailable:
                        if not self.cfg.get("auto_craft", True) or self.db.pending() or need["item"] not in self.routes:
                            raise
                        snapshot = self.recorded_supply(state, fresh_card, need)
                    else:
                        first_need = need
                        for following in fresh_card["needs"]:
                            if (
                                following is first_need
                                or following["have"] >= following["want"]
                            ):
                                continue
                            self.check_day()
                            checking = following
                            try:
                                source = self.facility.next_order_source(
                                    following["item"]
                                )
                                if source is None:
                                    continue
                                following_result = self.fulfill_order_need(
                                    following, source=source
                                )
                            except RecipeEntryMoved:
                                if self.db.pending():
                                    raise
                                continue
                            except Unavailable:
                                if (
                                    not self.cfg.get("auto_craft", True) or self.db.pending()
                                    or following["item"] not in self.routes
                                ):
                                    raise
                                snapshot = self.recorded_supply(
                                    state, fresh_card, following
                                )
                                break
                            need, result = following, following_result
                        if snapshot is None and self.db.day == day:
                            snapshot = self.board_after_supply(
                                state, fresh_card, need, result
                            )
                except WorkshopQueued as queue:
                    if self.db.pending():
                        raise Stopped("工坊操作尚有未决流水，需先核对")
                    self.check_day()
                    key = identity(fresh_card)
                    now = time.monotonic()
                    if queue.started or key not in workshop_started:
                        workshop_started[key] = now
                    if now - workshop_started[key] >= 3600:
                        blocked[key] = f"{queue.item} 所在工坊队列一小时仍未完成"
                    else:
                        delay = (
                            max(1, min(300, queue.seconds + 1)) if queue.seconds is not None else
                            max(1, min(30, self.cfg["production_wait_seconds"]))
                        )
                        workshop_rechecks[key] = now + delay
                    workshop_cards.add(self.facility.order_card)
                    self.order_stock.clear()
                    task_events.step("工坊排队", f"{queue}，返回看板核对其他可处理事项", state="等待中")
                    snapshot = self.reopen_order_view(state)
                    continue
                except Unavailable as error:
                    if self.db.pending():
                        raise
                    self.check_day()
                    confirmed_unavailable = (
                        isinstance(error, NoUsableSource)
                        and checking["item"] not in self.routes
                    )
                    if confirmed_unavailable:
                        self.db.remember_unavailable_order_source(
                            day,
                            json.dumps(identity(fresh_card), ensure_ascii=False),
                            slot,
                            checking,
                        )
                        observations = self.db.unavailable_order_sources(day)
                        self.log(
                            f"第 {slot + 1} 张 {card['name']} 的 {checking['item']} 已核实无可用来源，"
                            f"实存 {checking['have']}/{checking['want']}。有免费次数时优先刷新原卡。",
                            flush=True,
                        )
                    self.order_stock.clear()
                    snapshot = self.reopen_order_view(state)
                    if snapshot is not None:
                        self.update_order_stock(snapshot)
                    if not confirmed_unavailable:
                        blocked[identity(card)] = str(error)
                        if isinstance(error, SupplyDisabled):
                            policy_deferred.add(identity(card))
                        field_error = error.__cause__
                        if (
                            isinstance(field_error, FieldTargetUnavailable)
                            and field_error.retry_at is not None
                        ):
                            field_retries[identity(card)] = field_error.retry_at
                    self.log(str(error))
                    continue
                finally:
                    self.facility.order_card = None
                    self.facility.stay_for_order_queue = None
                continue
            dx = (0, 404, 807, 1210)[slot % 4] + fresh_card.get("offset_x", 0)
            dy = fresh_card.get("offset_y", 0)
            payload = dict(
                slot=slot,
                card=fresh_card,
                remaining=fresh["refresh"],
                balance=fresh["balance"],
                quota=fresh["quota"],
                board_scroll=self.board_scroll,
                order_card=json.dumps(identity(fresh_card), ensure_ascii=False),
            )
            xy = (1184 + dx, 296 + dy) if action == "refresh" else (1054 + dx, 786 + dy)
            if source_refresh:
                payload["no_usable_source"] = True
                self.log(
                    f"已两次核对第 {slot + 1} 张订单、缺口和刷新入口。优先免费刷新，"
                    f"当前免费余量 {fresh['refresh']}，今日已用 {used}/{self.cfg['daily_refresh_limit']}。",
                    flush=True,
                )
            self.transact(action, payload, xy)
            if action == "refresh":
                previous_refresh = payload
                refreshed += 1
            elif self.db.day == day:
                if maintenance_due and state["quota"][0] > 1 and maintenance_due():
                    # transact() has verified this submission. The scheduler
                    # may leave the board here, before starting any next order.
                    self.unsolved = [c for c in state["orders"] if c["slot"] != slot]
                    return None
                snapshot = self.board_after_submit(state, slot)

    def scroll(self, ticks, *, alternate=False):
        aligned = getattr(self.g, "uses_aligned_pointer", False) is True
        if aligned or getattr(self.g, "uses_background_touch", False) is True:
            if not ticks:
                return
            self.market_list_frame()
            if aligned:
                self.g.scroll(1308, 845 if alternate else 760, ticks)
            else:
                # Swipe in the gutter between both card columns. Keep enough of
                # the previous viewport in view for the next price scan.
                distance = max(-320, min(320, ticks * 64))
                middle = 850 if alternate else 730
                start = (1308, middle - distance // 2)
                end = (start[0], start[1] + distance)
                self.g.drag(start, end)
        else:
            point = (1460, 845) if alternate else (1170, 760)
            self.g.scroll(*point, ticks)
        self.g.sleep(0.5)

    def market_list_frame(self):
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.18)
            frame = self.g.frame()
            scene = self.r.scene(frame)
            if scene == "market" and (position := market_position(frame)):
                return frame, position
        if scene == "market":
            raise NoMarketQuotes("市场商品行的数量框和名称区域未能核实")
        raise SceneUnavailable("滚动商品列表前未能核实市场界面")

    def top(self):
        _, position = self.market_list_frame()
        moved = False
        probed = False
        stationary = 0
        for attempt in range(64):
            self.scroll(48, alternate=bool(stationary))
            frame, after = self.market_list_frame()
            if not same_market_position(position, after):
                position, moved, stationary = after, True, 0
                if attempt == 0 or (attempt + 1) % 5 == 0:
                    task_events.step("定位列表顶部", f"已向上翻动 {attempt + 1} 次，正在核对首行位置")
                continue
            at_top = market_first_row_aligned(after)
            if at_top and (moved or not market_last_row_clipped(after)):
                return frame, after
            stationary += 1
            if at_top and not probed:
                # From an initially full aligned page, distinguish an actual
                # top stop from a blocked wheel by moving down and back up.
                probed = True
                self.scroll(-2, alternate=True)
                frame, probe = self.market_list_frame()
                if not same_market_position(after, probe):
                    position, stationary = probe, 0
                    continue
            if stationary >= 2:
                raise SceneUnavailable(
                    f"市场商品行在两处滚动后未移动，首行位置 {after[0][1]}，尚未核实顶部"
                )
        raise SceneUnavailable("商品列表持续移动，尚未到达可核实的顶部")

    def pages(self):
        frame, position = self.top()
        for _ in range(120):
            state = self.r.read(frame, self.board_scroll)
            if state["scene"] != "market":
                raise SceneUnavailable("商品列表未识别")
            if not state["products"]:
                raise NoMarketQuotes("商品列表未识别")
            yield state
            for alternate in (False, True):
                self.scroll(-3, alternate=alternate)
                frame, after = self.market_list_frame()
                if not same_market_position(position, after):
                    position = after
                    break
            else:
                if market_last_row_clipped(position):
                    raise SceneUnavailable("市场滚动未移动，最后一行价格仍被裁切")
                return
        raise SceneUnavailable("商品列表持续移动，尚未核实底部")

    def market_offers(self, uncertain, protected, only):
        selected = set(split_names(only or ""))
        quote_day = self.db.day
        samples = defaultdict(Counter)
        task_events.step("市场扫描", "定位商品列表顶部，读取首屏报价")
        for page, state in enumerate(self.pages(), 1):
            previous = len(samples)
            products = list(market_products(state))
            for p in products:
                samples[p["name"]][p["price"], p["qty"], p["rise"]] += 1
            task_events.step(
                "市场扫描",
                f"第 {page} 屏读到 {len(products)} 张完整商品卡，"
                f"新增 {len(samples) - previous} 种，累计 {len(samples)} 种",
            )
        inventory, offers = [], []
        skipped = Counter()
        task_events.step("筛选商品", f"比对 {len(samples)} 种商品的报价、库存预留和出售门槛")
        for name, votes in samples.items():
            ranking = votes.most_common(2)
            if len(ranking) > 1 and ranking[0][1] == ranking[1][1]:
                skipped["多次报价不一致"] += 1
                continue
            price, qty, rise = ranking[0][0]
            product = dict(name=name, price=price, qty=qty, rise=rise)
            inventory.append(product)
            if only and name not in selected:
                skipped["非指定商品"] += 1
                continue
            value, reason = assess_sale(product, self.db, self.cfg, uncertain, protected)
            if value:
                offers.append(dict(name=name, price=price, qty=qty, total=value))
            elif reason:
                skipped[reason] += 1
        self.check_day()
        if not inventory:
            raise NoMarketQuotes("完整扫描没有得到可核对的商品")
        self.db.prices(inventory, day=quote_day)
        offers.sort(key=lambda p: (p["total"], p["name"]), reverse=True)
        detail = f"已记录 {len(inventory)} 种行情，符合条件 {len(offers)} 组"
        if skipped:
            reasons = "、".join(f"{reason} {n} 种" for reason, n in skipped.items())
            detail += f"。跳过 {sum(skipped.values())} 种（{reasons}）"
        task_events.step("筛选商品", detail, state="成功")
        return len(inventory), offers, state

    def verify_market_cart(self, before, product, target, before_names):
        observations = []
        corroborated = 0
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.4)
            frame = self.g.frame()
            scene = self.r.scene(frame)
            slots = market_cart_slots(frame) if scene == "market" else None
            if slots != 1:
                observations.append(f"画面={scene} 槽数={slots}")
                corroborated = 0
                continue
            try:
                income, names = self.r.market_cart_fields(frame)
                reread = (
                    self.r.market_cart_amount(frame)
                    if income != target["total"]
                    else None
                )
            except OCRUnavailable:
                observations.append("单槽，OCR暂不可用")
                corroborated = 0
                continue
            present = target["name"] in names
            # Scrolling can hide the source even when a different item with the
            # same total is staged. Require its artwork in the only occupied slot.
            same_item = (
                market_source_removed(before_names, names, target["name"])
                and market_cart_icon_matches(before, product, frame)
            )
            if same_item and income == target["total"]:
                return True
            if same_item and reread == target["total"]:
                corroborated += 1
                if corroborated >= 2:
                    return True
            else:
                corroborated = 0
            observations.append(
                f"单槽，金额={income}，橙字复读={reread}，"
                f"原商品{'仍在' if present else '图样相符' if same_item else '图样未核实'}"
            )

        self.log(
            f"待售核对 {target['name']} ×{target.get('qty', '?')}，单价{target.get('price', '?')}，"
            f"应收{target['total']}。{' / '.join(observations)}"
        )
        self.restore_market_cart(before, product)
        try:
            before.save(self.db.base / "last-market-cart-before.png")
            frame.save(self.db.base / "last-market-cart-staged.png")
        except OSError as exc:
            self.log(f"待售栏已清空，保存本次核对画面失败：{exc}")
        return False

    def restore_market_cart(self, before, product):
        # No sale input has been sent. Only undo our single selection if the
        # current minus control and artwork still identify it. This also works
        # when the OCR worker is unavailable.
        frame = self.g.frame()
        slots = market_cart_slots(frame) if self.r.scene(frame) == "market" else None
        if slots == 0:
            return
        if slots != 1 or not market_cart_icon_matches(before, product, frame):
            raise Stopped("待售栏无法确认是刚勾选的唯一商品，请核对待售栏")
        self.facility.click(1884, 465)
        for attempt in range(3):
            if attempt:
                self.g.sleep(0.4)
            frame = self.g.frame()
            if self.r.scene(frame) == "market" and market_cart_slots(frame) == 0:
                return
        raise Stopped("已撤回本次勾选，尚未读到空待售栏")

    def market(self, pending, execute, only=None, limit=None):
        if limit is not None and limit < 1:
            raise ValueError("出售组数必须为正整数")
        if execute and only is None:
            only = self.cfg.get("sale_only")
        sold = 0
        task_events.step("进入市场", "打开交易市场，准备核对待售商品" if execute else "打开交易市场，准备扫描行情")
        self.page("market")
        protected, uncertain = reserved_for_orders(
            self.unsolved if pending else [], self.routes
        )
        report = []
        deferred = {}
        rejected = set()
        while True:
            self.check_day()
            if report:
                # The sorted candidates survive a verified sale. Read the
                # wallet and cap again, then relocate the next stack on screen.
                state = self.read()
            elif not deferred or sold:
                # With only reverted selections, the initial complete quote
                # list still describes the inventory. A sale changes it.
                try:
                    quote_count, report, state = self.market_offers(
                        uncertain, protected, only
                    )
                    deferred = {p["name"]: p for p in report if p["name"] in deferred}
                    report = [p for p in report if p["name"] not in deferred and p["name"] not in rejected]
                except NoMarketQuotes as error:
                    if not sold:
                        task_events.step("市场扫描", str(error), state="失败")
                        raise
                    task_events.step("市场扫描", f"已成交 {sold} 组，复扫暂未读到有效报价", state="重试")
                    return {
                        "sold": sold,
                        "quotes": quote_count,
                        "paused": "已核实售出，复扫时没有读到可核对的库存",
                        "retry": True,
                    }
            if not execute or not report:
                if deferred:
                    task_events.step("市场出售", f"已成交 {sold} 组，另有 {len(deferred)} 组已撤回，待重新核对", state="重试")
                    return dict(
                        quotes=quote_count,
                        sold=sold,
                        retry=True,
                        deferred=list(deferred.values()),
                        paused="本轮待售金额未能核对，已确认空栏，稍后重试",
                    )
                if execute:
                    task_events.step("市场出售", f"本轮已成交 {sold} 组，已无符合条件的待售商品", state="成功" if sold else "跳过")
                else:
                    task_events.step("市场扫描", f"只读扫描完成，已记录 {quote_count} 种行情，候选 {len(report)} 组", state="成功")
                return {"quotes": quote_count, "candidates": report, "sold": sold}
            week = state.get("week")
            if not week:
                task_events.step("市场出售", "本周额度未读清，等候重新核对", state="重试")
                return {
                    "quotes": quote_count,
                    "candidates": report,
                    "paused": "无法读取周额度",
                    "retry": True,
                }
            target = next((p for p in report if p["total"] <= week[1] - week[0]), None)
            if not target:
                task_events.step("市场出售", f"本周剩余额度 {week[1] - week[0]}，不足以出售任何候选整组", state="跳过")
                return {
                    "quotes": quote_count,
                    "candidates": report,
                    "paused": "剩余周额度不足",
                }
            matched = False
            stack = f"{target['name']} ×{target['qty']}，单价 {target['price']}，应收 {target['total']}"
            task_events.step("售前复核", f"已成交 {sold} 组，正在定位 {stack}")
            for page, state in enumerate(self.pages(), 1):
                self.check_day()
                product = next(
                    (p for p in market_products(state) if p["name"] == target["name"]),
                    None,
                )
                if not product:
                    continue
                if not state["max_mode"] or state["income"] != 0:
                    task_events.step("售前复核", "须核实最大模式和空待售栏", state="停止")
                    raise Stopped("自动出售需要空的待售栏和最大模式")
                if (
                    not state["week"]
                    or state["week"][1] - state["week"][0] < target["total"]
                ):
                    task_events.step(
                        "市场出售",
                        "重新定位商品时未读到周额度" if not state["week"] else "重新定位商品后周额度不足",
                        state="重试" if not state["week"] else "跳过",
                    )
                    return {
                        "quotes": quote_count,
                        "candidates": report,
                        "paused": "无法读取周额度"
                        if not state["week"]
                        else "剩余周额度不足",
                        "retry": not bool(state["week"]),
                    }
                before = self.g.frame()
                current = self.r.read(before, self.board_scroll)
                match = next(
                    (
                        p
                        for p in market_products(current)
                        if p["name"] == product["name"]
                    ),
                    None,
                )
                if not match:
                    continue
                matched = True
                if (
                    current.get("income") != 0
                    or not current.get("max_mode")
                    or market_cart_slots(before) != 0
                    or current.get("week") != state["week"]
                    or match["qty"] != product["qty"]
                    or match["price"] != product["price"]
                    or match["qty"] != target["qty"]
                    or match["price"] != target["price"]
                    or sale_value(match, self.db, self.cfg, uncertain, protected)
                    != target["total"]
                ):
                    task_events.step("售前复核", f"{target['name']} 的商品、价格、额度或待售栏状态已变化", state="停止")
                    raise Stopped("出售前商品或价格已变化")
                self.check_day(before_transaction=True)
                if self.steps >= self.cfg["maximum_actions_per_run"]:
                    raise Stopped("本轮已达到操作预算")
                self.facility.click(match["x"], match["y"])
                task_events.step("待售核对", f"已在第 {page} 屏选中 {stack}，核对待售栏金额")
                before_names = tuple(p["name"] for p in current["products"])
                if not self.verify_market_cart(before, match, target, before_names):
                    deferred[target["name"]] = target
                    report.remove(target)
                    task_events.step("待售核对", f"{target['name']} 金额未核实，本组已撤回并暂缓", state="跳过")
                    break
                try:
                    self.check_day(before_transaction=True)
                    task_events.step("提交出售", f"待售栏已核实 {stack}，提交并等待回执")
                    self.transact(
                        "sell",
                        dict(**target, week=current["week"][0], balance=current.get("balance")),
                        (2110, 1165),
                    )
                except BasicMaterialCancelled:
                    self.restore_market_cart(before, match)
                    rejected.add(target["name"])
                    report.remove(target)
                    task_events.step("市场出售", f"{target['name']} 收到基础素材提醒，已撤回并跳过", state="跳过")
                    break
                except GameDayChanged:
                    if not self.db.pending():
                        self.restore_market_cart(before, match)
                    raise
                sold += 1
                if limit is not None and sold >= limit:
                    task_events.step("市场出售", f"已核实成交 {sold} 组，达到本次组数上限", state="成功")
                    return {"quotes": quote_count, "sold": sold, "last_sale": target}
                report.remove(target)
                break
            if not matched:
                task_events.step("售前复核", f"再次扫描未定位到 {target['name']}", state="停止")
                raise Stopped("二次核对时找不到目标商品")

import copy
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, PropertyMock, patch

from PIL import Image, ImageDraw

from merchant.engine import Runner, identity, order_source_slots, verified
from merchant.facility import FieldSource, NoUsableSource, SupplyDisabled, Unavailable, WorkshopQueued
from merchant.store import GAME_ZONE, Ledger
from merchant.strategy import policy, select_order
from merchant.vision import Reader, ROOT
from merchant.window import Stopped, normalize_frame


def card(slot, item, *, have=0, want=5, reward=160000, tier="高级"):
    return dict(
        name=item + "采购",
        slot=slot,
        reward=reward,
        tier=tier,
        state="提交订单" if have >= want else "材料不足",
        refreshable=True,
        needs=[dict(item=item, have=have, want=want, center=1058)],
    )


def board(*cards, remaining=3):
    return dict(
        scene="orders",
        quota=(len(cards), 15),
        refresh=remaining,
        balance=0,
        orders=list(cards),
    )


class NoSourceRefresh(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.reset = (datetime.now(GAME_ZONE).hour + 12) % 24
        self.db = Ledger(self.base, self.reset)
        self.addCleanup(self.db.db.close)
        self.cfg = dict(policy(), daily_refresh_limit=1)

    def runner(self, state, ledger=None):
        runner = Runner(Mock(), Mock(), ledger or self.db, self.cfg, log=Mock())
        runner.page = Mock()
        runner.routes = {}
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.read = lambda: copy.deepcopy(state)
        runner.reopen_order_view = lambda _: None
        runner.board_after_submit = lambda *_: copy.deepcopy(state)
        return runner

    def test_queued_order_yields_to_other_work_then_claims_and_submits(self):
        first = card(0, "雕花首饰盒", reward=160000)
        second = card(1, "风铜锭", reward=25000, tier="中级")
        state = board(first, second)
        runner = self.runner(state)
        runner.board_after_supply = lambda *_: copy.deepcopy(state)
        events = []

        def supply(need):
            item = need["item"]
            if item == "雕花首饰盒" and not events:
                events.append(("排产", "软木板"))
                raise WorkshopQueued("软木板", 125, started=True)
            events.append(("补齐", item))
            current = next(c for c in state["orders"] if c["needs"][0]["item"] == item)
            current["needs"][0]["have"] = need["want"]
            current["state"] = "提交订单"
            return dict(item=item, before=0, after=need["want"], target=need["want"])

        def transact(kind, payload, xy):
            self.assertEqual(kind, "submit")
            item = payload["card"]["needs"][0]["item"]
            events.append(("提交", item))
            state["orders"] = [c for c in state["orders"] if c["needs"][0]["item"] != item]
            state["quota"] = (len(state["orders"]), 15)

        runner.fulfill_need = supply
        runner.transact = transact
        self.assertEqual(runner.orders()["orders"], [])
        self.assertEqual(events, [
            ("排产", "软木板"), ("补齐", "风铜锭"), ("提交", "风铜锭"),
            ("补齐", "雕花首饰盒"), ("提交", "雕花首饰盒"),
        ])
        self.assertIsNone(runner.facility.order_card)

    def test_restart_keeps_queued_normal_order_until_submission_on_same_day(self):
        pending = card(0, "皮革", reward=15000, tier="普通")
        state = board(pending)
        order_key = json.dumps(identity(pending), ensure_ascii=False)
        number = self.db.begin("craft", dict(item="皮革", order_card=order_key))
        self.db.finish(number, "verified", "已见工坊队列")
        reopened = Ledger(self.base, self.reset)
        self.addCleanup(reopened.db.close)
        runner = self.runner(state, reopened)
        runner.fulfill_need = Mock(side_effect=SupplyDisabled("尚在等待"))
        runner.transact = Mock()
        runner.orders()
        runner.fulfill_need.assert_called_once()
        runner.transact.assert_not_called()
        self.assertFalse(reopened.workshop_order_cards("2000-01-01"))
        finished = reopened.begin("submit", dict(order_card=order_key))
        reopened.finish(finished, "verified", "已提交")
        self.assertFalse(reopened.workshop_order_cards(reopened.day))

    def test_native_all_tiers_have_their_own_arrow_and_absence_is_detected(self):
        path = ROOT / "data/calibration/soak-four-current.png"
        if not path.exists():
            self.skipTest("需要四张订单的实际截图")
        reader = Reader(None)
        with Image.open(path) as f:
            original = f.convert("RGB")
        for w in (2560, 1920, 1280, 960):
            f = normalize_frame(original.resize((w, w * 9 // 16)))
            self.assertTrue(
                all(reader.refreshable(f, dx, 0) for dx in (0, 404, 807, 1210))
            )
            ImageDraw.Draw(f).rectangle((1156, 266, 1213, 325), fill="gray")
            self.assertFalse(reader.refreshable(f, 0, 0))

    def test_submit_then_refresh_original_before_other_high_supply_and_quote_scan(self):
        known = card(2, "皮革", reward=25000, tier="中级")
        duplicate = copy.deepcopy(known)
        duplicate["slot"] = 0
        ready = card(1, "软木", have=5)
        expensive = card(3, "木鼓")
        state = board(duplicate, expensive, known, ready)
        args = dict(
            no_source_slots={0, 2}, original_source_slots={2}, allow_quote_scan=True
        )

        def choose():
            return select_order(state, self.cfg, 0, lambda _: True, **args)

        self.assertEqual(choose()[:2], ("submit", ready))
        state["orders"].remove(ready)
        self.assertEqual(choose()[:2], ("refresh", known))
        state["refresh"] = 0
        self.assertEqual(choose()[:2], ("supply", expensive))
        self.assertIsNone(
            select_order(state, self.cfg, 0, lambda _: True, refresh_only=True, **args)
        )

    def test_unknown_counter_disabled_cap_or_unread_arrow_still_processes_other_card(
        self,
    ):
        known, other = card(0, "皮革"), card(1, "软木", reward=15000, tier="普通")
        for rem, used, enabled, arrow in (
            (None, 0, True, True),
            (0, 0, True, True),
            (3, 1, True, True),
            (3, 0, False, True),
        ):
            known["refreshable"] = arrow
            result = select_order(
                board(known, other, remaining=rem),
                dict(self.cfg, auto_refresh=enabled),
                used,
                lambda _: True,
                no_source_slots={0},
            )
            self.assertEqual(result[:2], ("supply", other))
        known["refreshable"] = False
        self.assertIsNone(
            select_order(board(known), self.cfg, 0, lambda _: True, no_source_slots={0})
        )
        known["refreshable"] = True
        self.assertIsNone(
            select_order(
                board(known),
                self.cfg,
                0,
                lambda _: True,
                no_source_slots={0},
                waiting_slots={0},
            )
        )

    def test_typed_exception_refreshes_only_original_after_two_local_confirmations(
        self,
    ):
        old, other = card(0, "皮革"), card(1, "晶石", have=5)
        state = board(old, other, remaining=1)
        runner = self.runner(state)
        events = []

        def fulfill(need):
            events.append(("source", need["item"]))
            raise NoUsableSource("已核对所有入口")

        runner.fulfill_need = fulfill
        runner.read = Mock(side_effect=lambda: copy.deepcopy(state))

        def transact(kind, p, xy):
            slot = p["slot"]
            events.append((kind, slot))
            if kind == "refresh":
                self.assertGreaterEqual(runner.read.call_count, 1)
                self.assertEqual(xy, (1184, 296))
                state["refresh"] -= 1
                state["orders"] = [card(slot, "新订单", have=5)]
            else:
                state["orders"] = [c for c in state["orders"] if c["slot"] != slot]
                state["quota"] = (len(state["orders"]), 15)
            self.db.finish(self.db.begin(kind, p), "verified", "已模拟确认实际界面变化")

        runner.transact = transact
        self.assertEqual(runner.orders()["orders"], [])
        self.assertEqual(
            events, [("submit", 1), ("source", "皮革"), ("refresh", 0), ("submit", 0)]
        )
        self.assertEqual(self.db.count("refresh"), 1)

    def test_uncertain_or_pending_source_does_not_authorize_high_tier_refresh(self):
        original = card(0, "皮革")
        state = board(original)
        runner = self.runner(state)
        runner.fulfill_need = Mock(side_effect=Unavailable("来源暂无法读取"))
        runner.transact = Mock()
        self.assertEqual(runner.orders()["orders"], [original])
        self.assertEqual(self.db.unavailable_order_sources(self.db.day), [])
        runner.transact.assert_not_called()
        self.db.begin("gather", {"item": "皮革"})
        runner.fulfill_need.side_effect = NoUsableSource("流水尚未核实")
        with self.assertRaises(NoUsableSource):
            runner.orders()
        self.assertEqual(self.db.unavailable_order_sources(self.db.day), [])
        runner.transact.assert_not_called()

    def test_disabled_craft_submits_ready_and_gathers_direct_order_only(self):
        self.cfg.update(auto_craft=False, auto_field_supply=True)
        crafted = card(0, "月麻布", reward=180000)
        direct = card(1, "月麻", have=2)
        ready = card(2, "软木", have=5)
        state = board(crafted, direct, ready)
        runner = self.runner(state)
        runner.routes = {"月麻布": {"inputs": {"月麻": 3}}}
        runner.recorded_supply = Mock()
        events = []

        def direct_only(x, y, item, *, stay, field_only):
            self.assertTrue(stay and field_only)
            events.append(("source", item))
            if item == "月麻":
                raise FieldSource(item)
            raise SupplyDisabled("自动制作关闭")

        def harvest(source):
            self.assertEqual((source.item, source.missing, source.target), ("月麻", 3, 5))
            direct["needs"][0]["have"] = 5
            direct["state"] = "提交订单"
            return dict(item=source.item, before=2, after=5)

        def submit(action, payload, _):
            self.assertEqual(action, "submit")
            events.append(("submit", payload["card"]["needs"][0]["item"]))
            state["orders"].remove(next(c for c in state["orders"] if c["slot"] == payload["slot"]))
            state["quota"] = len(state["orders"]), 15

        runner.facility.open_source = Mock(side_effect=direct_only)
        runner.facility.do = Mock()
        runner.gather_shortage = Mock(side_effect=harvest)
        runner.board_after_supply = lambda *_: copy.deepcopy(state)
        runner.transact = submit
        self.assertEqual(runner.orders()["orders"], [crafted])
        self.assertEqual(events, [("submit", "软木"), ("source", "月麻布"), ("source", "月麻"), ("submit", "月麻")])
        self.assertFalse(self.db.unavailable_order_sources(self.db.day))
        runner.facility.do.assert_not_called()
        runner.recorded_supply.assert_not_called()

    def test_disabled_auto_supply_leaves_explicit_creation_available(self):
        self.cfg.update(auto_craft=False, auto_field_supply=False)
        need = card(0, "月麻布")["needs"][0]
        runner = self.runner(board())
        runner.facility.open_source = Mock()
        runner.facility.supply_to_target = Mock(return_value=dict(item="月麻布", before=0, target=2, after=2))
        with self.assertRaises(SupplyDisabled):
            runner.fulfill_order_need(need)
        runner.facility.open_source.assert_not_called()
        runner.facility.supply_to_target.assert_not_called()
        self.assertEqual(runner.fulfill_need(need, limit=2)["after"], 2)
        runner.facility.supply_to_target.assert_called_once()

    def test_market_reservations_require_complete_order_materials_and_current_day(self):
        state = board(card(0, "月麻"))
        runner = self.runner(state)
        self.assertEqual(runner.sale_reservations(), state["orders"])
        for unreadable in (
            dict(state, quota=(2, 15)),
            dict(state, orders=[dict(state["orders"][0], needs=[])]),
            dict(state, orders=[dict(state["orders"][0], needs=[dict(item="", want=20, have=10)])]),
        ):
            with self.subTest(board=unreadable):
                runner.board = Mock(return_value=unreadable)
                with self.assertRaises(Stopped):
                    runner.sale_reservations()
        runner.board = Mock(return_value=board())
        self.assertEqual(runner.sale_reservations(), [])

    def test_reports_why_same_card_is_retained_after_a_free_refresh(self):
        old = card(0, "皮革")
        self.cfg["daily_refresh_limit"] = 6
        runner = self.runner(board(old, remaining=4))
        self.db.remember_unavailable_order_source(
            self.db.day, json.dumps(identity(old), ensure_ascii=False), 0, old["needs"][0]
        )
        number = self.db.begin("refresh", dict(card=old, slot=0, remaining=5))
        self.db.finish(number, "verified", "免费余量 5 → 4")
        runner.transact = Mock()
        self.assertEqual(runner.orders()["orders"], [old])
        runner.transact.assert_not_called()
        self.assertTrue(any("保留剩余次数" in str(c) for c in runner.log.call_args_list))

    def test_same_day_reopen_skips_same_source_next_day_route_or_progress_rechecks(
        self,
    ):
        first = card(1, "皮革")
        state = board(first, remaining=0)
        runner = self.runner(state)
        runner.fulfill_need = Mock(side_effect=NoUsableSource("无可用来源"))
        self.assertEqual(runner.orders()["orders"], [first])
        runner.fulfill_need.assert_called_once()
        reopened = Ledger(self.base, self.reset)
        self.addCleanup(reopened.db.close)
        second = self.runner(state, reopened)
        second.fulfill_need = Mock(side_effect=AssertionError("重复探源"))
        second.transact = Mock()
        self.assertEqual(second.orders()["orders"], [first])
        second.fulfill_need.assert_not_called()
        second.transact.assert_not_called()
        marks = reopened.unavailable_order_sources(reopened.day)
        self.assertEqual(
            order_source_slots([dict(first, slot=3)], marks, {}), ({3}, {3})
        )
        self.assertEqual(
            order_source_slots([first], marks, {"皮革": {}}), (set(), set())
        )
        first["needs"][0]["have"] = 1
        self.assertEqual(order_source_slots([first], marks, {}), (set(), set()))
        self.assertEqual(reopened.unavailable_order_sources("2099-01-01"), [])
        first["needs"][0]["have"] = 0
        with patch.object(
            Ledger, "day", new_callable=PropertyMock, return_value="2099-01-01"
        ):
            next_day = self.runner(state, reopened)
            next_day.fulfill_need = Mock(side_effect=Unavailable("新游戏日重新核验"))
            next_day.orders()
            next_day.fulfill_need.assert_called_once()

    def test_last_verified_roll_never_clicks_its_old_card_on_stale_board(self):
        old = card(0, "皮革")
        prior = board(old, remaining=2)
        self.db.remember_unavailable_order_source(
            self.db.day,
            json.dumps(identity(old), ensure_ascii=False),
            0,
            old["needs"][0],
        )
        p = dict(slot=0, card=old, remaining=3, quota=(1, 15), balance=0)
        self.db.finish(self.db.begin("refresh", p), "verified", "已核对另一张新卡")
        self.cfg["daily_refresh_limit"] = 6
        runner = self.runner(prior)
        runner.transact = Mock()
        runner.fulfill_need = Mock()
        self.assertEqual(runner.orders()["orders"], [old])
        runner.transact.assert_not_called()
        runner.fulfill_need.assert_not_called()
        replacement = card(0, "新单")
        self.assertTrue(verified("refresh", p, board(replacement, remaining=2)))
        replacement["state"] = "材料数量未识别"
        self.assertFalse(verified("refresh", p, board(replacement, remaining=2)))

    def test_second_ingredient_is_marked_and_a_recorded_route_is_tried_first(self):
        first = card(1, "皮革")
        first["needs"].append(dict(item="兽灵之角", have=1, want=12, center=1140))
        state = board(first, remaining=0)
        runner = self.runner(state)
        runner.facility.next_order_source = Mock(return_value=("saved",))
        runner.fulfill_need = Mock(
            side_effect=[
                dict(item="皮革", before=0, after=5, target=5),
                NoUsableSource("现有入口均不可用"),
            ]
        )
        self.assertEqual(runner.orders()["orders"], [first])
        marks = self.db.unavailable_order_sources(self.db.day)
        self.assertEqual(
            [(item, have, want) for _, _, item, have, want in marks],
            [("兽灵之角", 1, 12)],
        )
        native = card(0, "木鼓")
        alternative = self.runner(board(native))
        alternative.routes = {"木鼓": {}}
        alternative.fulfill_need = Mock(side_effect=NoUsableSource("天然来源均不可用"))
        done = dict(scene="orders", quota=(0, 15), orders=[], balance=0, refresh=3)
        alternative.recorded_supply = Mock(return_value=done)
        alternative.transact = Mock()
        self.assertEqual(alternative.orders()["orders"], [])
        alternative.recorded_supply.assert_called_once()
        alternative.transact.assert_not_called()
        self.assertEqual(self.db.unavailable_order_sources(self.db.day), marks)

    def test_changed_arrow_quota_or_have_on_second_frame_never_authorizes_click(self):
        old = card(0, "皮革")
        state = board(old)
        runner = self.runner(state)
        runner.facility.click = Mock()
        for change in ("arrow", "quota", "have", "item"):
            after = copy.deepcopy(state)
            if change == "arrow":
                after["orders"][0]["refreshable"] = False
            elif change == "quota":
                after["refresh"] -= 1
            elif change == "have":
                after["orders"][0]["needs"][0]["have"] += 1
            else:
                after["orders"][0]["needs"][0]["item"] = "软木"
            runner.locate_order = Mock(return_value=state)
            runner.read = Mock(return_value=after)
            with self.subTest(change=change):
                self.assertIsNone(
                    runner.confirm_order(state, old, "refresh_no_source")[1]
                )
            runner.facility.click.assert_not_called()

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.engine import (
    Runner,
    market_cart_icon_matches,
    market_cart_slots,
    market_source_removed,
    verified,
)
from merchant.facility import Facility, FieldSource, compact_ratio
from merchant.field import NavigationStall
from merchant.ocr import OCR, OCRUnavailable
from merchant.store import Ledger
from merchant.strategy import (
    expand_recipe,
    policy,
    reserved_for_orders,
    sale_value,
    select_order,
)
from merchant.vision import INCOME, ROOT, Reader, card_rows, sale_boxes
from merchant.window import Stopped
from tests.calibration_frames import open_calibration


def card(slot, reward, have, want, tier):
    return dict(
        slot=slot,
        reward=reward,
        name=f"订单{slot}",
        tier=tier,
        state="提交订单" if have >= want else "材料不足",
        needs=[dict(item="材料", have=have, want=want, center=1058)],
    )


def cart_frame(slots=0):
    frame = Image.new("L", (2090, 600), 231)
    for x, y in [(1884, 465), (2026, 472)][:slots]:
        frame.paste(29, (x - 11, y - 2, x + 11, y + 3))
        frame.paste(75, (x - 13, y + 100, x + 1, y + 117))
    return frame


class MerchantTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Ledger(Path(temp.name))
        self.addCleanup(self.db.db.close)
        self.cfg = policy({})
        self.high = card(0, 160000, 0, 15, "高级")
        self.low = card(1, 15000, 0, 20, "普通")
        self.board = dict(
            scene="orders",
            orders=[self.high, self.low],
            refresh=6,
            quota=(2, 15),
            balance=100,
        )

    def test_production_priority_and_refresh_budget(self):
        def pick(allowed, count):
            return select_order(self.board, self.cfg, count, lambda _: allowed)

        self.assertEqual(pick(True, 0)[0], "supply")
        self.assertEqual(pick(False, 0)[:2], ("refresh", self.low))
        self.assertIsNone(pick(False, 6))
        self.high["reward"] = 1000
        self.low["tier"] = ""
        self.assertIsNone(pick(False, 0))

    def test_equal_reward_prefers_an_order_that_is_already_complete(self):
        ready = card(1, 160000, 5, 5, "高级")
        state = dict(self.board, orders=[self.high, ready])
        self.assertEqual(
            select_order(state, self.cfg, 0, lambda _: True), ("submit", ready, None)
        )

    def test_auto_completed_order_during_second_read_is_reselected(self):
        ready = card(0, 160000, 15, 15, "高级")
        beyond = dict(self.board, orders=[], quota=(0, 15))
        missing = dict(self.board, orders=[self.high], quota=(1, 15))
        complete = dict(missing, orders=[ready])
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.page = Mock()
        runner.board = Mock(side_effect=[missing, complete, complete, complete, beyond])
        runner.read = Mock(return_value=complete)
        runner.fulfill_need = Mock()
        runner.transact = Mock()
        self.assertEqual(runner.orders()["quota"], (0, 15))
        runner.fulfill_need.assert_not_called()
        runner.transact.assert_called_once()
        self.assertEqual(runner.transact.call_args.args[0], "submit")

    def test_unreachable_field_source_allows_other_orders_to_complete(self):
        other = card(1, 15000, 20, 20, "普通")
        state = dict(self.board, orders=[self.high, other])
        runner = Runner(
            Mock(), Mock(), self.db, dict(self.cfg, auto_refresh=False), log=Mock()
        )
        runner.page = Mock()
        runner.facility.back = Mock()
        runner.nav.go = Mock()
        runner.board = lambda slot=None: copy.deepcopy(state)

        def field_source(need, wait_seconds, *, gather, **kwargs):
            return gather(FieldSource("月麻"))

        runner.facility.supply_to_target = Mock(side_effect=field_source)
        runner.gather_shortage = Mock(side_effect=NavigationStall("已尝试不同采集点"))

        def submit(kind, payload, xy):
            self.assertEqual((kind, payload["slot"]), ("submit", 1))
            state["orders"].pop()
            state["quota"] = (1, 15)

        runner.transact = Mock(side_effect=submit)
        self.assertEqual(runner.orders()["orders"], [self.high])
        runner.gather_shortage.assert_called_once()
        runner.transact.assert_called_once()

    def test_weekly_and_wallet_receipt(self):
        payload = dict(week=7477, total=2016, balance=13493)
        after = dict(scene="market", week=(9493, 10000000), balance=15509, income=0)
        self.assertTrue(verified("sell", payload, after))
        self.assertFalse(verified("sell", payload, dict(after, week=(7477, 10000000))))
        self.assertFalse(verified("sell", payload, dict(after, income=2016)))

    def test_refresh_only_uses_todays_prices_and_persisted_budget(self):
        cheap = card(0, 15000, 19, 20, "普通")
        costly = card(1, 17000, 19, 20, "普通")
        high = card(2, 120000, 10, 10, "高级")
        cheap["needs"][0]["item"] = "木"
        costly["needs"][0]["item"] = "矿"
        self.db.prices(
            [
                dict(name="木", price=10, qty=20, rise=0),
                dict(name="矿", price=300, qty=20, rise=0),
            ]
        )
        self.db.finish(self.db.begin("refresh", {"remaining": 6}), "verified", "")
        self.cfg["daily_refresh_limit"] = 2
        state = dict(self.board, orders=[cheap, costly, high], quota=(3, 15), refresh=5)
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.r.read.side_effect = lambda *args: copy.deepcopy(state)
        runner.page = Mock()

        def click(x, y):
            self.assertEqual((x, y), (1588, 296))
            state["orders"][1] = card(1, 160000, 10, 10, "高级")
            state["refresh"] = 4

        runner.facility.click = Mock(side_effect=click)
        result = runner.orders(refresh_only=True)
        runner.facility.click.assert_called_once()
        self.assertEqual(result["refresh_available"], 0)
        self.assertEqual(result["refresh_used"], 2)
        self.assertEqual(self.db.refresh_remaining(), 4)
        self.assertEqual(self.db.count("submit"), 0)

    def test_refresh_needs_consistent_counter_and_second_read(self):
        self.db.finish(self.db.begin("refresh", {"remaining": 6}), "verified", "")
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.facility.click = Mock()
        runner.page = Mock()
        state = dict(self.board, orders=[self.low], quota=(1, 15))
        for suspicious in (None, 6, 51):
            runner.board = Mock(return_value=dict(state, refresh=suspicious))
            self.assertEqual(runner.orders()["refresh_available"], 0)
        first = dict(state, refresh=5)
        for changed in (
            dict(first, refresh=4),
            dict(first, orders=[dict(self.low, tier="高级")]),
        ):
            with self.subTest(changed=changed):
                runner.board = Mock(
                    side_effect=lambda slot=None: first if slot is None else changed
                )
                runner.read = Mock(return_value=changed)
                self.assertEqual(runner.orders(refresh_only=True)["orders"], [self.low])
                self.assertEqual(runner.read.call_count, 6)
        runner.facility.click.assert_not_called()
        self.assertIsNone(self.db.pending())

    def test_confirm_order_waits_for_two_consistent_frames_after_bad_wood_title(self):
        wood = card(8, 15000, 400, 400, "普通")
        wood.update(name="软木大批收购", offset_y=361)
        wood["needs"][0]["item"] = "软木"
        original = dict(self.board, orders=[wood], quota=(10, 15), refresh=2)
        unreadable = copy.deepcopy(wood)
        unreadable.update(name="软木大批刂如每", offset_y=360)
        unreadable["needs"][0]["item"] = ""
        bad_frame = dict(original, orders=[unreadable])
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.board = Mock(return_value=bad_frame)
        runner.read = Mock(side_effect=[bad_frame, original, original])
        self.assertEqual(
            runner.confirm_order(original, wood, "submit"), (original, wood)
        )
        self.assertEqual(runner.read.call_count, 3)
        line = runner.log.call_args.args[0]
        for field in (
            "slot=8",
            "看板=(10, 15)",
            "软木大批收购",
            "软木大批刂如每",
            "提交订单",
            "软木 400/400",
            "? 400/400",
        ):
            self.assertIn(field, line)

    def test_unstable_slot_does_not_block_another_ready_order(self):
        wood = card(0, 160000, 4, 4, "高级")
        soil = card(1, 15000, 6, 6, "普通")
        board = dict(self.board, orders=[wood, soil])
        unstable = dict(board, orders=[dict(wood, name="读数变化")])
        runner = Runner(
            Mock(), Mock(), self.db, dict(self.cfg, auto_refresh=False), log=Mock()
        )
        runner.page = Mock()
        runner.board = Mock(
            side_effect=lambda slot=None: copy.deepcopy(
                unstable if slot == 0 else board
            )
        )
        runner.read = Mock(return_value=unstable)

        def submit(action, payload, xy):
            self.assertEqual((action, payload["slot"]), ("submit", 1))
            board["orders"] = [wood]
            board["quota"] = (1, 15)

        runner.transact = Mock(side_effect=submit)
        self.assertEqual(runner.orders()["orders"], [wood])
        runner.transact.assert_called_once()
        self.assertIsNone(self.db.pending())

    def test_daily_refresh_scans_and_rechecks_board_before_deciding(self):
        second = card(2, 17000, 0, 20, "普通")
        second["needs"][0]["item"] = "矿"
        board = dict(self.board, orders=[self.low, second])
        runner = Runner(
            Mock(), Mock(), self.db, dict(self.cfg, daily_sell=False), log=Mock()
        )
        runner.page = Mock()
        runner.board = Mock(side_effect=lambda slot=None: copy.deepcopy(board))
        quotes = [
            dict(name=n, price=p, qty=10, rise=35, y=418)
            for n, p in [("材料", 1), ("矿", 300)]
        ]
        runner.pages = Mock(side_effect=lambda: iter([{"products": quotes}]))

        def refresh(action, payload, xy):
            self.assertEqual((action, payload["slot"]), ("refresh", 2))
            board.update(orders=[], quota=(0, 15))

        runner.transact = Mock(side_effect=refresh)
        runner.orders(quote_scan_days=set())
        self.assertEqual(self.db.today_prices(), {"材料": 1, "矿": 300})
        runner.pages.assert_called_once()
        runner.transact.assert_called_once()
        self.assertEqual(
            [call.args for call in runner.board.call_args_list[:3]], [(), (), (2,)]
        )

    def test_daily_refresh_empty_scan_once_then_fallback_across_watch_iterations(self):
        second = card(2, 17000, 0, 20, "普通")
        board = dict(self.board, orders=[self.low, second])
        days = set()
        for attempt in range(2):
            runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
            runner.page = Mock()
            runner.board = Mock(return_value=board)
            runner.pages = Mock(return_value=iter([{"products": []}]))
            runner.transact = Mock(side_effect=Stopped("测试结束"))
            with self.assertRaisesRegex(Stopped, "测试结束"):
                runner.orders(quote_scan_days=days)
            self.assertEqual(runner.pages.call_count, 1 if attempt == 0 else 0)
            self.assertEqual(
                runner.transact.call_args.args[1]["slot"], self.low["slot"]
            )

    def test_daily_quote_scan_requires_a_choice_and_verified_refresh_budget(self):
        other = card(2, 17000, 0, 10, "普通")
        for orders, refresh, enabled in [
            ([self.low], 6, True),
            ([self.low, other], 0, True),
            ([self.low, other], 51, True),
            ([self.low, other], 6, False),
            ([self.high, self.low, other], 6, True),
        ]:
            action = select_order(
                dict(self.board, orders=orders, refresh=refresh),
                dict(self.cfg, auto_refresh=enabled),
                0,
                lambda _: True,
                allow_quote_scan=True,
            )
            self.assertNotEqual(action[0] if action else None, "scan")

    def test_one_refresh_and_shifted_card(self):
        state = dict(
            self.board,
            orders=[dict(self.low, offset_x=12, offset_y=-20)],
            quota=(1, 15),
        )
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.r.read.side_effect = lambda *args: copy.deepcopy(state)
        runner.page = Mock()

        def click(x, y):
            self.assertEqual((x, y), (1600, 276))
            state["orders"][0]["reward"] += 100
            state["refresh"] -= 1

        runner.facility.click = Mock(side_effect=click)
        result = runner.orders(refresh_only=True, refresh_limit=1)
        runner.facility.click.assert_called_once()
        self.assertEqual(result["refresh_available"], 5)
        self.assertEqual(result["refresh_used"], 1)

    def test_refresh_fallback_and_blocked_cards(self):
        other = card(2, 17000, 0, 20, "普通")
        other["needs"][0]["item"] = "昂贵材料"
        board = dict(self.board, orders=[self.low, other])

        def choose(**kwargs):
            return select_order(
                board, self.cfg, 0, lambda _: True, refresh_only=True, **kwargs
            )

        self.assertEqual(choose(prices={"昂贵材料": 5000})[1], self.low)
        self.assertEqual(choose(blocked_slots={2})[1], other)
        self.cfg["auto_refresh"] = False
        self.assertIsNone(choose())

    def test_previous_game_day_does_not_limit_today(self):
        first = self.db.begin("refresh", {"remaining": 1})
        self.db.finish(first, "verified", "")
        self.db.db.execute(
            "UPDATE actions SET day=date(day,'-1 day') WHERE id=?", (first,)
        )
        self.assertIsNone(self.db.refresh_remaining())
        self.assertEqual(self.db.count("refresh"), 0)

    def test_order_receipts(self):
        p = dict(card=self.low, slot=1, remaining=6, balance=100, quota=(2, 15))
        after = copy.deepcopy(self.board)
        after["orders"][1]["reward"] = 180000
        self.assertFalse(verified("refresh", p, after))
        after["refresh"] = 5
        self.assertTrue(verified("refresh", p, after))
        after["orders"].pop()
        after["quota"] = (1, 15)
        self.assertTrue(verified("submit", p, after))

    def test_identical_consecutive_submissions_require_both_receipts(self):
        first = card(0, 160000, 29, 29, "高级")
        second = dict(copy.deepcopy(first), slot=1)
        state = dict(self.board, orders=[first, second])
        before = dict(
            card=first, slot=0, quota=state["quota"], balance=state["balance"]
        )
        self.assertFalse(verified("submit", before, dict(state, quota=(1, 15))))
        self.assertFalse(verified("submit", before, dict(state, balance=160100)))
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.r.read.side_effect = lambda *_: copy.deepcopy(state)
        runner.page = Mock()

        def click(x, y):
            self.assertEqual((x, y), (1054, 786))
            state["orders"].pop(0)
            if state["orders"]:
                state["orders"][0]["slot"] = 0
            state["balance"] += 160000
            state["quota"] = (len(state["orders"]), 15)

        runner.facility.click = Mock(side_effect=click)
        self.assertFalse(runner.orders()["orders"])
        self.assertEqual(runner.facility.click.call_count, 2)
        self.assertEqual(self.db.count("submit"), 2)
        self.assertIsNone(self.db.pending())

    def test_completed_on_site_supply_precedes_two_receipts_without_queue_poll_budget(
        self,
    ):
        low = card(1, 15000, 9, 10, "普通")
        low["needs"][0]["item"] = "软木"
        state = dict(self.board, orders=[self.high, low])
        cfg = dict(self.cfg, auto_refresh=False, maximum_actions_per_run=2)
        runner = Runner(Mock(), Mock(), self.db, cfg, log=Mock())
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.r.read.side_effect = lambda *_: copy.deepcopy(state)
        runner.page = Mock()

        def finish_production(need):
            self.high["needs"][0]["have"] = 15
            self.high["state"] = "提交订单"
            low["needs"][0]["have"] = 10
            low["state"] = "提交订单"

        runner.fulfill_need = Mock(side_effect=finish_production)
        submitted = []

        def click(x, y):
            c = next(c for c in state["orders"] if c["slot"] == (1 if x == 1458 else 0))
            state["orders"].remove(c)
            submitted.append(c["slot"])
            state["balance"] += c["reward"]
            state["quota"] = (len(state["orders"]), 15)

        runner.facility.click = Mock(side_effect=click)
        self.assertFalse(runner.orders()["orders"])
        self.assertEqual(submitted, [0, 1])
        self.assertEqual(runner.steps, 2)
        runner.fulfill_need.assert_called_once()

    def test_incomplete_board_after_submission_is_rescanned_from_top(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        runner.nav.go = Mock()
        incomplete = dict(self.board, row_phase=None, orders=[self.low])
        complete = dict(self.board, row_phase=0)
        runner.read = Mock(side_effect=[incomplete, complete])
        self.assertEqual(runner.board()["orders"], complete["orders"])
        self.assertEqual(runner.g.scroll.call_count, 2)
        runner.g.click.assert_not_called()

    def test_empty_rows_do_not_hide_outstanding_orders_or_change_their_slots(self):
        for slots in ((12,), (0, 12, 14)):
            with self.subTest(slots=slots):
                game, reader = Mock(), Mock()
                runner = Runner(game, reader, self.db, self.cfg, log=Mock())
                runner.nav.go = Mock()
                offset = 0

                def scroll(x, y, direction):
                    nonlocal offset
                    offset = 0 if direction > 0 else min(offset + 90, 1620)

                def heads(frame):
                    positions = [(s % 4, 0, 660 * (s // 4) - offset) for s in slots]
                    return [p for p in positions if -319 <= p[2] <= 667]

                def read(frame, estimated_offset):
                    positions = heads(frame)
                    cards = []
                    for col, _, y in positions:
                        if -82 <= y <= 419:
                            slot = 4 * round((y + estimated_offset) / 660) + col
                            cards.append(card(slot, 15000, 40, 40, "普通"))
                    return dict(
                        self.board,
                        orders=cards,
                        row_phase=positions[0][2] % 660 if positions else None,
                        quota=(len(slots), 15),
                    )

                game.scroll.side_effect = scroll
                reader.board_heads.side_effect = heads
                reader.read.side_effect = read
                self.assertEqual(
                    [c["slot"] for c in runner.board()["orders"]], list(slots)
                )
                self.assertIn(12, [c["slot"] for c in runner.board(12)["orders"]])

    def test_rounded_recipe_stock_needs_matching_ocr_and_exact_denominator(self):
        self.assertEqual(compact_ratio("1.3万/3", "1，3万／3"), (12000, 3))
        self.assertIsNone(compact_ratio("1.3万/3", "1.3万/5"))
        self.assertIsNone(compact_ratio("13万/3", "1.3万/3"))
        self.assertIsNone(compact_ratio("1.3万/0", "1.3万/0"))

    def test_workshop_source_is_selected_below_manual_workbench(self):
        reader, game = Mock(), Mock()
        facility = Facility(game, reader, self.db)
        frame = Image.new("RGB", (2560, 1440), "white")
        arrow = Image.fromarray(facility.refs["source_arrow"].astype("uint8")).resize(
            (49, 50)
        )
        for offset in (38, 106):
            frame.paste(arrow, (1885, 762 + offset))
        game.frame.return_value = frame
        facility.scene = Mock(side_effect=["details", "production"])
        facility.click = Mock()

        def read_fields(frame, fields):
            return {
                k: "森镜木鼓"
                if k == "item"
                else "家园·工作台"
                if k < 70
                else "家园-工作室"
                for k in fields
            }

        reader.fields.side_effect = read_fields
        self.assertEqual(facility.open_source(1865, 625, "森镜木鼓"), "森镜木鼓")
        x, y = facility.click.call_args.args
        self.assertEqual(x, 1908)
        self.assertLessEqual(abs(y - 892), 3)

    def test_daily_history_and_reserves(self):
        self.db.db.execute(
            "INSERT INTO quotes VALUES (date(?,'-1 day'),'森镜木鼓',1,20,0)", (self.db.day,)
        )
        p = dict(name="森镜木鼓", price=2, qty=500, rise=0)
        self.db.prices([p])
        self.assertEqual(sale_value(p, self.db, self.cfg, False), 1000)
        self.assertIsNone(sale_value(p, self.db, self.cfg, True))
        self.cfg["keep_stock"] = {"森镜木鼓": 1}
        self.assertIsNone(sale_value(p, self.db, self.cfg, False))

    def test_dish_reservations_cover_recipe_families_and_respect_exact_grade(self):
        stack = dict(name="优质玉米煎饼", price=20, qty=60, rise=80)
        for reserved, allowed in (("玉米煎饼", False), ("优质玉米煎饼", False), ("普通玉米煎饼", True)):
            with self.subTest(reserved=reserved):
                cfg = dict(self.cfg, keep_stock={reserved: 1})
                self.assertEqual(bool(sale_value(stack, self.db, cfg, False)), allowed)
                self.assertEqual(bool(sale_value(stack, self.db, self.cfg, False, {reserved})), allowed)
        meal = dict(stack, name="璐璐卡爱心药膳(改)")
        cfg = dict(self.cfg, keep_stock={"璐璐卡爱心药膳（改）": 1})
        self.assertIsNone(sale_value(meal, self.db, cfg, False))

    def test_unverified_actions_survive_restart(self):
        n = self.db.begin("sell", {"total": 2016})
        other = Ledger(self.db.base)
        self.addCleanup(other.db.close)
        self.assertEqual(other.pending()["id"], n)
        with self.assertRaises(RuntimeError):
            other.begin("sell", {})
        other.finish(n, "verified", "已核对")
        self.assertEqual(self.db.count("sell"), 1)

    def test_recipes_share_leftovers_and_detect_cycles(self):
        recipes = {
            "A": {"yield": 1, "inputs": {"B": 1, "C": 1}},
            "B": {"yield": 1, "inputs": {"D": 1}},
            "C": {"yield": 1, "inputs": {"D": 1}},
            "D": {"yield": 2},
        }
        self.assertEqual(
            expand_recipe("A", 1, recipes), [("D", 1), ("B", 1), ("C", 1), ("A", 1)]
        )
        recipes["D"]["inputs"] = {"A": 1}
        with self.assertRaises(ValueError):
            expand_recipe("A", 1, recipes)

    def test_simulated_daily_workflow(self):
        game, reader = Mock(), Mock()
        runner = Runner(game, reader, self.db, self.cfg, log=Mock())
        state = copy.deepcopy(self.board)
        runner.read = lambda: copy.deepcopy(state)
        reader.read.side_effect = lambda *args: copy.deepcopy(state)
        runner.board = lambda slot=None: copy.deepcopy(state)
        runner.page = Mock(side_effect=lambda _: copy.deepcopy(state))

        def supply(need):
            c = state["orders"][0]
            c["needs"][0]["have"] = need["want"]
            c["state"] = "提交订单"
            return "claim"

        def click(x, y):
            if y == 296:
                self.assertEqual(x, 1184)
                c = card(0, 200000, 20, 20, "高级")
                state["orders"] = [c]
                state["refresh"] -= 1
            elif y == 786:
                c = state["orders"].pop(0)
                state["balance"] += c["reward"]
                for i, other in enumerate(state["orders"]):
                    other["slot"] = i
                state["quota"] = (len(state["orders"]), 15)
            else:
                self.fail("意外的点击")

        runner.fulfill_need = supply
        runner.facility.click = click
        self.assertEqual(runner.orders()["orders"], [])
        self.assertEqual(self.db.count("submit"), 2)
        self.assertEqual(self.db.count("refresh"), 1)
        stack = dict(name="密文环饰", qty=36, price=56, rise=35, x=1055, y=418)
        remaining = dict(name="盐", qty=20, price=1, rise=0, x=1496, y=418)
        state = dict(
            scene="market",
            week=(7477, 10000000),
            max_mode=True,
            income=0,
            balance=13493,
            products=[stack, remaining],
        )
        runner.pages = lambda: iter([copy.deepcopy(state)])
        game.frame.side_effect = lambda: cart_frame(int(state["income"] > 0))
        reader.scene.return_value = "market"
        reader.sale_receipt.side_effect = lambda *_: copy.deepcopy(state)
        reader.market_cart_fields.side_effect = lambda _: (
            state["income"],
            tuple(p["name"] for p in state["products"]),
        )

        def cart_click(x, y):
            if (x, y) == (1055, 418):
                state["products"].pop(0)
                state["income"] = 2016
            elif (x, y) == (2110, 1165):
                state.update(income=0, week=(9493, 10000000), balance=15509)
            else:
                self.fail("意外的出售操作")

        runner.facility.click = cart_click
        with patch("merchant.engine.market_cart_icon_matches", return_value=True):
            self.assertFalse(runner.market(False, True)["candidates"])
        self.assertEqual(self.db.count("sell"), 1)
        self.assertIsNone(self.db.pending())

    def test_saved_sale_filter_limits_automatic_sales_but_records_all_quotes(self):
        runner = Runner(Mock(), Mock(), self.db, dict(self.cfg, sale_only="密文环饰，轻羽冠"))
        # Both qualify for sale. The full weekly quota leaves candidates observable
        # without issuing a sale input.
        products = [
            dict(name=name, qty=60, price=20, rise=35, x=x, y=420)
            for name, x in (("耀目的金麦", 1000), ("密文环饰", 1300), ("轻羽冠", 1300), ("闪锡矿", 1000))
        ]
        state = dict(scene="market", week=(100, 100), products=products)
        runner.page = Mock()
        runner.pages = Mock(side_effect=lambda: iter([state]))
        for execute, explicit, expected in (
            (True, None, {"密文环饰", "轻羽冠"}),
            (True, "耀目的金麦", {"耀目的金麦"}),
            (True, "耀目的金麦, 轻羽冠，闪锡矿,轻羽冠", {"耀目的金麦", "轻羽冠"}),
            (True, "金麦,羽冠", set()),
            (False, None, {"耀目的金麦", "密文环饰", "轻羽冠"}),
        ):
            with self.subTest(execute=execute, only=explicit):
                result = runner.market(False, execute, only=explicit)
                self.assertEqual(result["quotes"], 4)
                self.assertEqual({p["name"] for p in result["candidates"]}, expected)
        runner.g.click.assert_not_called()

    def test_consecutive_sales_reuse_offers_and_verify_each_receipt(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        stacks = [
            dict(name=name, qty=qty, price=20, rise=35, x=x, y=420)
            for name, qty, x in [("密文环饰", 70, 1000), ("耀目的金麦", 60, 1300), ("普通玉米煎饼", 50, 1600)]
        ]
        state = dict(
            scene="market",
            week=(0, 100000),
            max_mode=True,
            income=0,
            balance=20,
            products=stacks,
        )

        def read():
            return copy.deepcopy(state)

        runner.page = Mock(return_value=read())
        runner.read = read
        runner.r.read.side_effect = lambda *args: read()
        runner.r.sale_receipt.side_effect = lambda *_: read()
        runner.pages = Mock(side_effect=lambda: iter([read()]))
        runner.market_offers = Mock(wraps=runner.market_offers)
        runner.g.frame.side_effect = lambda: cart_frame(int(state["income"] > 0))
        runner.r.scene.return_value = "market"
        runner.r.market_cart_fields.side_effect = lambda _: (
            state["income"],
            tuple(p["name"] for p in stacks),
        )

        def click(x, y):
            if y == 420:
                product = next(p for p in stacks if p["x"] == x)
                state["income"] = product["price"] * product["qty"]
                stacks.remove(product)
            else:
                self.assertEqual((x, y), (2110, 1165))
                amount = state["income"]
                state.update(
                    week=(state["week"][0] + amount, 100000),
                    balance=state["balance"] + amount,
                    income=0,
                )

        runner.facility.click = click
        with patch("merchant.engine.market_cart_icon_matches", return_value=True):
            result = runner.market(False, True, limit=3)
        self.assertEqual(result["sold"], 3)
        self.assertEqual(self.db.count("sell"), 3)
        self.assertEqual(state["balance"], 3620)
        runner.market_offers.assert_called_once()

    def test_market_relocation_skips_clipped_target_before_complete_card(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        product = dict(name="密文环饰", qty=60, price=20, rise=35, x=1055, y=420)
        clipped = dict(product, y=1091, price=2)
        full = dict(
            scene="market",
            week=(0, 100000),
            balance=20,
            max_mode=True,
            income=0,
            products=[product],
        )
        partial = dict(full, products=[clipped])
        runner.page = Mock()
        runner.pages = Mock(side_effect=lambda: iter([partial, full]))
        runner.g.frame.return_value = cart_frame()
        runner.r.read.return_value = full
        runner.facility.click = Mock()
        runner.verify_market_cart = Mock(return_value=True)
        runner.transact = Mock()
        self.assertEqual(runner.market(False, True, limit=1)["sold"], 1)
        runner.facility.click.assert_called_once_with(1055, 420)

    def test_market_never_changes_a_preexisting_cart_even_if_income_reads_zero(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg, log=Mock())
        product = dict(name="密文环饰", qty=60, price=20, rise=35, x=1055, y=420)
        full = dict(
            scene="market",
            week=(0, 100000),
            balance=20,
            max_mode=True,
            income=0,
            products=[product],
        )
        runner.page = Mock()
        runner.pages = Mock(side_effect=lambda: iter([full]))
        runner.g.frame.return_value = cart_frame(1)
        runner.r.read.return_value = full
        runner.facility.click = Mock()
        with self.assertRaises(Stopped):
            runner.market(False, True)
        runner.facility.click.assert_not_called()
        self.assertIsNone(self.db.pending())

    def test_staged_market_cart_rereads_before_any_additional_input(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg)
        runner.g.frame.return_value = cart_frame(1)
        runner.r.scene.return_value = "market"
        target = dict(name="商品", total=1200)
        runner.r.market_cart_fields.side_effect = [
            OCRUnavailable("识别暂不可用"),
            (None, ("其它商品",)),
            (1200, ("其它商品",)),
        ]
        with patch("merchant.engine.market_cart_icon_matches", return_value=True):
            self.assertTrue(runner.verify_market_cart(cart_frame(), {}, target, ("商品", "其它商品")))
        runner.g.click.assert_not_called()
        runner.r.read.assert_not_called()

    def test_reverted_stack_allows_next_sale_and_is_deferred_until_next_run(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg)
        first = dict(name="耀目的金麦", qty=60, price=30, rise=35, x=1055, y=420)
        second = dict(first, name="森镜木鼓", qty=50, x=1496)
        available = [first, second]

        def market():
            return dict(
                scene="market",
                week=(0, 100000),
                max_mode=True,
                balance=20,
                income=0,
                products=list(available),
            )

        runner.page = Mock()
        runner.pages = Mock(side_effect=lambda: iter([market()]))
        runner.g.frame.return_value = cart_frame()
        runner.r.read.side_effect = lambda *_: market()
        runner.verify_market_cart = Mock(side_effect=[False, True])
        runner.transact = Mock(side_effect=lambda *_: available.remove(second))
        result = runner.market(False, True)
        self.assertEqual((result["sold"], result["retry"]), (1, True))
        self.assertEqual(
            result["deferred"], [dict(name="耀目的金麦", qty=60, price=30, total=1800)]
        )
        self.assertEqual(runner.verify_market_cart.call_count, 2)
        self.assertEqual(runner.transact.call_args.args[1]["name"], "森镜木鼓")

    def test_staged_market_cart_undo_only_its_own_single_item_then_verify_empty(self):
        for slots, same, undo in ((1, True, True), (1, False, False), (2, True, False)):
            with self.subTest(slots=slots, same=same):
                runner = Runner(Mock(), Mock(), self.db, self.cfg)
                runner.r.scene.return_value = "market"
                runner.g.frame.side_effect = [cart_frame(slots)] * 4 + [cart_frame()]
                runner.r.market_cart_fields.side_effect = OCRUnavailable("识别暂不可用")
                target = dict(name="商品", total=1200)
                with patch(
                    "merchant.engine.market_cart_icon_matches", return_value=same
                ):
                    if undo:
                        self.assertFalse(
                                runner.verify_market_cart(cart_frame(), {}, target, ("商品",))
                        )
                        runner.g.click.assert_called_once_with(1884, 465)
                    else:
                        with self.assertRaises(Stopped):
                            runner.verify_market_cart(cart_frame(), {}, target, ("商品",))
                        runner.g.click.assert_not_called()
                self.assertIsNone(self.db.pending())

    def test_only_reverted_stack_keeps_original_quotes_without_second_full_scan(self):
        runner = Runner(Mock(), Mock(), self.db, self.cfg)
        stack = dict(name="普通玉米煎饼", qty=162, price=18, rise=35, x=1055, y=420)
        state = dict(
            scene="market",
            week=(129712, 10000000),
            max_mode=True,
            balance=434631,
            income=0,
            products=[stack],
        )
        runner.page = Mock()
        runner.pages = Mock(side_effect=lambda: iter([state]))
        runner.market_offers = Mock(wraps=runner.market_offers)
        runner.g.frame.return_value = cart_frame()
        runner.r.read.return_value = state
        runner.verify_market_cart = Mock(return_value=False)
        runner.transact = Mock()
        result = runner.market(False, True)
        self.assertEqual(
            result["deferred"], [dict(name="普通玉米煎饼", qty=162, price=18, total=2916)]
        )
        self.assertTrue(result["retry"])
        self.assertEqual((result["quotes"], result["sold"]), (1, 0))
        runner.market_offers.assert_called_once()
        runner.transact.assert_not_called()

    def test_cart_fallback_amount_requires_two_frames_with_source_gone(self):
        target = dict(name="青铜锭", qty=162, price=18, total=2916)
        for fields, fallback, accepted in [
            ([(None, ("风铜锭",))] * 2, [2916, 2916], True),
            ([(216, ("风铜锭",))] * 3, [2916, None, 2916], False),
            ([(2916, ("青铜锭",))] * 3, [], False),
        ]:
            with self.subTest(fields=fields, fallback=fallback):
                log = Mock()
                runner = Runner(Mock(), Mock(), self.db, self.cfg, log=log)
                runner.g.frame.return_value = cart_frame(1)
                runner.r.scene.return_value = "market"
                runner.r.market_cart_fields.side_effect = fields
                runner.r.market_cart_amount.side_effect = fallback
                runner.restore_market_cart = Mock()
                with patch("merchant.engine.market_cart_icon_matches", return_value=True):
                    self.assertEqual(
                        runner.verify_market_cart(cart_frame(), {}, target, ("青铜锭", "风铜锭")), accepted
                    )
                if not accepted:
                    runner.restore_market_cart.assert_called_once()
                    self.assertIn(
                        "青铜锭 ×162，单价18，应收2916", log.call_args.args[0]
                    )
                    self.assertTrue(
                        (self.db.base / "last-market-cart-staged.png").is_file()
                    )
                runner.g.click.assert_not_called()

    def test_protection_of_outstanding_raw_materials(self):
        self.low["needs"][0]["item"] = "闪硝矿"
        names, uncertain = reserved_for_orders([self.low], {})
        self.assertEqual(names, {"闪硝矿"})
        self.assertFalse(uncertain)
        self.low["needs"][0]["item"] = "未知工艺品"
        self.assertTrue(reserved_for_orders([self.low], {})[1])


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.reader = Reader(cls.ocr)
        cls.facility = Facility(None, cls.reader, None)
        cls.addClassCleanup(cls.ocr.close)

    def frame(self, name):
        with open_calibration(name + ".png") as im:
            return im.convert("RGB")

    def test_live_orders_and_cart(self):
        state = self.reader.read(self.frame("orders"))
        self.assertEqual([c["reward"] for c in state["orders"]], [160000, 15000, 15000])
        self.assertEqual([n["want"] for n in state["orders"][1]["needs"]], [20, 67])
        self.assertEqual(state["refresh"], 6)
        cart = self.reader.read(self.frame("cart"))
        self.assertEqual(cart["income"], 2016)
        self.assertEqual(cart["week"], (7477, 10000000))
        self.assertNotIn("密文环饰", [p["name"] for p in cart["products"]])
        self.assertEqual(
            next(p["price"] for p in cart["products"] if p["name"] == "青铜锭"), 13
        )

    def test_cart_controls_and_item_identity_on_saved_market_screens(self):
        bag, cart = self.frame("uncart"), self.frame("cart")
        _, bag_names = self.reader.market_cart_fields(bag)
        _, cart_names = self.reader.market_cart_fields(cart)
        self.assertTrue(market_source_removed(bag_names, cart_names, "密文环饰"))
        self.assertFalse(market_source_removed(bag_names, cart_names, "软木板"))
        for size in ((2560, 1440), (1280, 720), (960, 540)):
            with self.subTest(size=size):
                empty = bag.resize(size).resize(bag.size)
                selected = cart.resize(size).resize(cart.size)
                self.assertEqual(market_cart_slots(empty), 0)
                self.assertEqual(market_cart_slots(selected), 1)
                for i, (x, y, *_) in enumerate(card_rows(empty)):
                    item = dict(x=x + 180, y=y + 70)
                    self.assertEqual(
                        market_cart_icon_matches(empty, item, selected), i == 0
                    )

    def test_empty_market_income_on_compressed_720p_frames(self):
        from merchant.window import normalize_frame

        for name in ("market-list-top.webp", "market-list-last.webp"):
            with Image.open(ROOT / "tests/fixtures" / name) as image:
                frame = normalize_frame(image.convert("RGB"))
            with self.subTest(frame=name):
                receipt = self.reader.sale_receipt(frame)
                self.assertEqual(
                    (receipt["income"], receipt["balance"], receipt["week"][0]),
                    (0, 13493, 7477),
                )
                # An empty cart alone does not close the historical sale.
                self.assertFalse(verified("sell", dict(total=2016, week=7477, balance=13493), receipt))
                frame.paste((225, 141, 34), (2300, 264, 2310, 290))
                self.assertNotEqual(self.reader.label(frame, INCOME, "income", 1.35), "0")
                frame.paste((217, 213, 195), INCOME)
                self.assertIsNone(self.reader.sale_receipt(frame)["income"])

    def test_saleable_artwork_alone_cannot_turn_misread_title_into_a_craft(self):
        frame = self.frame("uncart")
        x, y, *_ = card_rows(frame)[0]
        self.assertEqual(self.reader.product_name(frame, x, y, "密文环饰"), "密文环饰")
        for conflicting in ("闪锡矿", ""):
            self.assertNotEqual(self.reader.product_name(frame, x, y, conflicting), "密文环饰")

    def test_staged_goods_and_independent_income_on_real_cart_frames(self):
        for name, item, amount in (
            ("cart", "密文环饰", 2016),
            ("sale-237-cancel-0", "闪锡矿", 35110),
        ):
            with self.subTest(name=name):
                frame = self.frame(name)
                income, names = self.reader.market_cart_fields(frame)
                self.assertEqual(income, amount)
                self.assertNotIn(item, names)
                self.assertTrue(all(names))
                self.assertEqual(self.reader.market_cart_amount(frame), amount)
                # Cover an interior digit: the remaining amount is invalid.
                frame.paste("white", (2255, 244, 2293, 311))
                self.assertIsNone(self.reader.market_cart_amount(frame))

    def test_pumpkin_cart_11044_ignores_only_tokens_in_the_outer_padding(self):
        frame = Image.new("RGB", (2560, 1440))
        with Image.open(ROOT / "tests/fixtures/market-cart-income-11044.png") as tile:
            frame.paste(tile, INCOME[:2])
        self.assertEqual(self.reader.market_cart_amount(frame), 11044)
        words = [["11044", 18, 24, 165, 58], ["」", 203, 47, 2, 43]]
        with patch.object(self.reader.ocr, "words", return_value=words):
            self.assertEqual(self.reader.market_cart_amount(frame), 11044)
            words[1][1] = 180  # Last digit's core occupies columns 147 through 182.
            self.assertIsNone(self.reader.market_cart_amount(frame))
            words[:] = [["1044", 18, 24, 165, 58]]
            self.assertIsNone(self.reader.market_cart_amount(frame))

    def test_crop_grades_read_the_printed_prefix_before_inventory_protection(self):
        ledger = Mock()
        ledger.median.return_value = None
        cfg = policy()
        with Image.open(ROOT / "tests/fixtures/market-grade-cards.webp") as cards:
            titles = ["普通糖心包菜", "优质糖心包菜", "卓越糖心包菜", "普通金沙南瓜"]
            for i, title in enumerate(titles):
                frame = Image.new("RGB", (2560, 1440))
                frame.paste(cards.crop((0, 157 * i, 425, 157 * (i + 1))), (875, 600))
                for size in ((2560, 1440), (1280, 720), (960, 540)):
                    with self.subTest(title=title, size=size):
                        page = frame.resize(size, Image.Resampling.LANCZOS).resize(
                            frame.size
                        )
                        wrong_grade = (
                            "普通" if title.startswith("优质") else "优质"
                        ) + title[2:]
                        name = self.reader.product_name(page, 875, 600, wrong_grade)
                        self.assertEqual(name, title)
                        product = dict(name=name, qty=251, price=44, rise=35)
                        self.assertIsNone(
                            sale_value(product, ledger, cfg, False, {title})
                        )
                        self.assertIsNone(sale_value(product, ledger, cfg, False, {wrong_grade}))
                frame.paste("white", (895, 616, 956, 652))
                self.assertEqual(self.reader.product_name(frame, 875, 600, title), "")

    def test_resized_market_counts_and_weekly_income(self):
        source = self.frame("cart")
        for size in ((1280, 720), (1366, 768), (1600, 900), (1920, 1080)):
            with self.subTest(size=size):
                frame = source.resize(size, Image.Resampling.LANCZOS).resize(
                    source.size
                )
                market = self.reader.read(frame)
                self.assertEqual(market["week"], (7477, 10000000))
                self.assertEqual(
                    [p["qty"] for p in market["products"]],
                    [280, 355, 60, 7, 150, 140, 20, 162, 6, 3],
                )

    def test_small_stock_badges_with_touching_digits(self):
        page = Image.new("RGB", (1741, 1160))
        for sample, count in ((0, 36), (19, 2935), (59, 343), (83, 18), (104, 8)):
            with (
                self.subTest(sample=sample),
                open_calibration(f"bag/{sample:03}.png") as image,
            ):
                small = image.resize(
                    (round(image.width / 2), round(image.height / 2)),
                    Image.Resampling.LANCZOS,
                )
                page.paste(small.resize(image.size), (875, 348))
                box = sale_boxes(card_rows(page)[0])["qty"][0]
                self.assertEqual(self.reader.market_count(page, box, "qty"), count)

    def test_facility_layouts(self):
        for file, scene in [
            ("source", "production"),
            ("forge", "production"),
            ("mine", "gather"),
            ("ranch", "ranch"),
            ("soil", "details"),
        ]:
            self.assertEqual(self.facility.scene(self.frame(file)), scene)
        self.assertEqual(self.facility.materials(self.frame("source"))[0][1], (3, 5))
        self.assertEqual(self.facility.materials(self.frame("forge"))[1][1], (140, 1))
        self.assertEqual(self.facility.ready(self.frame("source")), 0)

    def test_drum_and_wooden_board_recipes(self):
        for file, name, amounts in (
            ("drum-recipe-0", "森镜木鼓", [(0, 5), (150, 5)]),
            ("drum-recipe-1", "软木板", [(12000, 3)]),
        ):
            with self.subTest(recipe=name):
                frame = self.frame(file)
                self.assertEqual(self.facility.product(frame), (name, 0, 1))
                self.assertEqual(
                    [count for _, count in self.facility.materials(frame)], amounts
                )

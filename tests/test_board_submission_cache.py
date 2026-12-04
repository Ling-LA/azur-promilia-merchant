import copy
from datetime import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from merchant.engine import ReceiptPending, Runner
from merchant.facility import Unavailable
from merchant.ocr import OCR
from merchant.store import GAME_ZONE, Ledger
from merchant.strategy import policy
from merchant.vision import ROOT, Reader


class ReachedProduction(Exception):
    """End the replay at the first request for a missing material."""


class RecordedOrderBoard:
    """Replay the ten-card scroll recording; simulate only the six click responses."""

    def __init__(self, files, reader):
        self.files = files
        self.views = []
        self.positions = []
        self.index = 0
        self.position = 0
        self.submitted = set()
        self.events = []
        self.cached = None
        self.image = None
        previous = None
        position = 0
        for path in files:
            with Image.open(path) as image:
                frame = image.convert("RGB")
            phase = reader.board_heads(frame)[0][2] % 660
            if previous is not None:
                position += (previous - phase + 5) % 660 - 5
            self.views.append(reader.read(frame, position))
            self.positions.append(position)
            previous = phase
        self.balance = self.views[0]["balance"]
        self.quantity, self.capacity = self.views[0]["quota"]
        self.stale_quota_reads = 0

    def quota(self, frame):
        if self.stale_quota_reads:
            self.stale_quota_reads -= 1
            self.events.append(("stale_quota",))
            return (self.quantity + 1, self.capacity)
        return (self.quantity, self.capacity)

    def scroll(self, x, y, ticks):
        self.events.append(("scroll", ticks))
        self.position = max(0, min(self.positions[-1], self.position - ticks * 45))
        self.index = min(
            range(len(self.positions)),
            key=lambda i: abs(self.positions[i] - self.position),
        )

    def sleep(self, seconds):
        pass

    def frame(self):
        key = (self.index, frozenset(self.submitted))
        if self.cached != key:
            with Image.open(self.files[self.index]) as source:
                self.image = source.convert("RGB")
            draw = ImageDraw.Draw(self.image)
            for slot in self.submitted:
                x = (1058, 1462, 1865, 2268)[slot % 4]
                dy = 660 * (slot // 4) - self.positions[self.index]
                top, bottom = max(203, 203 + dy), min(1232, 855 + dy)
                if bottom > top:
                    draw.rectangle((x - 188, top, x + 196, bottom), fill=(76, 67, 55))
            self.cached = key
        return self.image

    def click(self, x, y):
        # Derive the hit target from the actual recorded card at this scroll
        # position, independently of the Runner's estimated row and cached card.
        hits = []
        for card in self.views[self.index]["orders"]:
            slot = card["slot"]
            button_x = (1054, 1458, 1861, 2264)[slot % 4] + card["offset_x"]
            button_y = 786 + card["offset_y"]
            if abs(button_x - x) <= 12 and abs(button_y - y) <= 12:
                hits.append(card)
        if len(hits) != 1:
            raise AssertionError(
                f"Click {(x, y)} missed the recorded button at view {self.index}"
            )
        card = hits[0]
        if card["slot"] in self.submitted or card["state"] != "提交订单":
            raise AssertionError(
                f"Unexpected click on {card['name']} at slot {card['slot']}"
            )
        self.events.append(("click", card["slot"], card["name"]))
        self.submitted.add(card["slot"])
        self.quantity -= 1
        # The six observed 15,000 orders each yielded 15,750 in the game ledger.
        self.balance += 15750


def replay_six_submissions(ocr, *, stale_after_first=False):
    files = sorted((ROOT / "data/calibration/soak-board-comparison").glob("full-*.png"))
    if len(files) != 12:
        raise unittest.SkipTest("缺少十单实机滚动录屏帧")
    reader = Reader(ocr)
    game = RecordedOrderBoard(files, reader)
    # All slot, name, icon, amount, UP badge and button recognition still uses
    # the real Reader on the recorded pixels. Only the changing HUD is simulated.
    reader.board_quota = game.quota
    reader.balance = lambda _: game.balance
    with tempfile.TemporaryDirectory() as folder:
        ledger = Ledger(
            Path(folder), reset_hour=(datetime.now(GAME_ZONE).hour + 12) % 24
        )
        try:
            runner = Runner(
                game, reader, ledger, dict(policy(), auto_refresh=False), log=Mock()
            )
            runner.nav.go = lambda page: None
            runner.fulfill_need = Mock(side_effect=ReachedProduction)
            scan = runner._scan_board

            def measured_scan(slot):
                game.events.append(("full",) if slot is None else ("find", slot))
                return scan(slot)

            runner._scan_board = measured_scan
            if stale_after_first:
                finish = ledger.finish

                def delayed_hud(number, status, detail):
                    finish(number, status, detail)
                    if len(game.submitted) == 1 and status == "verified":
                        game.stale_quota_reads = 3

                ledger.finish = delayed_hud
            try:
                runner.orders()
            except ReachedProduction:
                pass
            verified = ledger.count("submit")
            pending = ledger.pending() is not None
        finally:
            ledger.db.close()
    clicks = [i for i, event in enumerate(game.events) if event[0] == "click"]
    batch = game.events[: clicks[-1] + 1] if clicks else game.events
    moves = [e[1] for e in batch if e[0] == "scroll"]
    return {
        "full_scans": sum(e[0] == "full" for e in batch),
        "target_scans": sum(e[0] == "find" for e in batch),
        "scroll_gestures": len(moves),
        "reset_to_top": moves.count(50),
        "stale_quota_reads": sum(e[0] == "stale_quota" for e in batch),
        "wheel_notches": moves,
        "scrolls_between_clicks": [
            sum(e[0] == "scroll" for e in game.events[a + 1 : b])
            for a, b in zip(clicks, clicks[1:])
        ],
        "clicks": [e[2] for e in batch if e[0] == "click"],
        "verified": verified,
        "pending": pending,
        "remaining": game.quantity,
        "balance": game.balance,
    }


class OrderCacheReplayTests(unittest.TestCase):
    def supply_board(self):
        cfg = dict(policy(), auto_refresh=False)
        ledger = Mock(day="2026-11-30")
        ledger.count.return_value = 0
        ledger.refresh_remaining.return_value = 2
        ledger.today_prices.return_value = {}
        ledger.unavailable_order_sources.return_value = []
        ledger.workshop_order_cards.return_value = set()
        ledger.last_order_refresh.return_value = None
        runner = Runner(Mock(), Mock(), ledger, cfg, log=Mock())
        requirements = [
            ("木鼓委托", 160000, [("木鼓", 10), ("软木板", 5)]),
            ("皮革委托", 20000, [("皮革", 40)]),
            ("月麻委托", 20000, [("月麻", 40)]),
            ("晶石委托", 20000, [("晶石", 40)]),
            ("木鼓委托", 160000, [("木鼓", 6), ("布", 20)]),
            ("木鼓委托", 160000, [("木鼓", 10), ("软木板", 5)]),
        ]
        owned = {"布": 0, "软木板": 0, "木鼓": 0}
        live = {
            "slots": dict(enumerate(requirements)),
            "scroll": 0,
            "refresh": 2,
            "scans": 0,
            "supplied": [],
            "submitted": [],
        }

        def cards():
            rows = []
            for slot, (name, reward, wants) in live["slots"].items():
                needs = [
                    dict(item=k, have=min(owned.get(k, 0), q), want=q) for k, q in wants
                ]
                ready = all(n["have"] >= n["want"] for n in needs)
                rows.append(
                    dict(
                        slot=slot,
                        name=name,
                        reward=reward,
                        tier="高级" if reward == 160000 else "普通",
                        state="提交订单" if ready else "材料不足",
                        needs=needs,
                        offset_x=0,
                        offset_y=slot // 4 * 660 - live["scroll"],
                    )
                )
            return rows

        def view(frame=None, position=None):
            current = live["scroll"]
            if position is None:
                position = runner.board_scroll
            visible = []
            for c in cards():
                if -82 <= c["offset_y"] <= 419:
                    col = c["slot"] % 4
                    row = max(0, round((c["offset_y"] + position) / 660))
                    visible.append(dict(c, slot=row * 4 + col))
            return dict(
                scene="orders",
                quota=(len(live["slots"]), 15),
                refresh=live["refresh"],
                balance=100000,
                row_phase=(-current) % 660,
                orders=visible,
            )

        def full_scan(slot=None):
            self.assertIsNone(slot, "补料回板不应调用从顶部起扫的定点扫描")
            live["scans"] += 1
            runner.board_scroll = live["scroll"]
            runner.slot_positions = {c["slot"]: 660 * (c["slot"] // 4) for c in cards()}
            runner.board_view = view()
            return dict(view(), orders=cards())

        def scroll(x, y, ticks):
            live["scroll"] = max(0, min(660, live["scroll"] - ticks * 45))

        def produce(n):
            key = n["item"]
            live["supplied"].append(key)
            owned[key] = n["want"]
            return dict(item=key, before=n["have"], after=owned[key], target=n["want"])

        runner.page = Mock()
        runner.nav.go = Mock()
        runner.r.read.side_effect = view
        runner.read = view
        runner.r.board_heads.side_effect = lambda f: [(0, 0, (-live["scroll"]) % 660)]
        runner.g.scroll.side_effect = scroll
        runner.board = Mock(side_effect=full_scan)
        runner.fulfill_need = Mock(side_effect=produce)
        return runner, live, owned

    def test_two_materials_complete_on_original_card_with_no_new_scan(self):
        runner, live, owned = self.supply_board()

        class Submitted(Exception):
            pass

        def submit(action, payload, xy):
            self.assertEqual((action, payload["slot"]), ("submit", 0))
            self.assertEqual(
                [(n["item"], n["have"]) for n in payload["card"]["needs"]],
                [("木鼓", 10), ("软木板", 5)],
            )
            raise Submitted

        runner.transact = Mock(side_effect=submit)
        with self.assertRaises(Submitted):
            runner.orders()
        self.assertEqual(live["supplied"], ["木鼓", "软木板"])
        self.assertEqual(live["scans"], 1)
        runner.g.scroll.assert_not_called()

    def test_two_known_products_share_one_return_to_submit(self):
        runner, live, owned = self.supply_board()
        selected = runner.fulfill_need.side_effect
        known = object()
        runner.facility.next_order_source = Mock(return_value=known)

        def produce(need, *, source=None):
            if need["item"] == "软木板":
                self.assertIs(source, known)
                runner.nav.go.assert_not_called()
            return selected(need)

        runner.fulfill_need.side_effect = produce
        runner.transact = Mock(side_effect=ReachedProduction)
        with self.assertRaises(ReachedProduction):
            runner.orders()
        self.assertEqual(live["supplied"], ["木鼓", "软木板"])
        self.assertEqual(live["scans"], 1)
        runner.nav.go.assert_called_once_with("orders")
        self.assertEqual(runner.transact.call_args.args[0], "submit")

    def test_short_recorded_yields_are_topped_up_on_the_same_card(self):
        runner, live, owned = self.supply_board()
        state = runner.board()
        card = state["orders"][0]
        need = card["needs"][0]
        runner.routes = {"木鼓": {"yield": 5}}
        runner.check_day = Mock()

        def recorded(game, route, *, before_action):
            self.assertEqual(before_action, runner.check_day)
            owned["木鼓"] += 2

        with patch("merchant.engine.replay", side_effect=recorded) as replay:
            result = runner.recorded_supply(state, card, need)
        self.assertEqual(replay.call_count, 5)
        self.assertEqual(result["orders"][0]["needs"][0]["have"], 10)
        self.assertEqual(live["scans"], 1)
        self.assertEqual(
            [c.args[1]["before"] for c in runner.db.begin.call_args_list],
            [0, 4, 8],
        )
        self.assertEqual(runner.db.finish.call_count, 3)

    def test_recorded_byproduct_reduces_or_eliminates_later_material_routes(self):
        for boards_found, needed_runs in ((0, 5), (3, 2), (5, 0)):
            with self.subTest(boards_found=boards_found):
                runner, live, owned = self.supply_board()
                runner.check_day = Mock()
                runner.routes = {
                    "木鼓": {"yield": 10, "inputs": {"皮革": 1, "软木板": 5}},
                    "皮革": {"yield": 1},
                    "软木板": {"yield": 1, "inputs": {"不在卡上的原木": 1}},
                    "不在卡上的原木": {"yield": 1},
                }
                state = runner.board()
                card = state["orders"][0]
                played = []

                def run(game, route, **kwargs):
                    product = next(k for k, r in runner.routes.items() if r is route)
                    played.append(product)
                    if product == "皮革":
                        owned["软木板"] += boards_found
                    for material, quantity in route.get("inputs", {}).items():
                        self.assertGreaterEqual(owned[material], quantity)
                        owned[material] -= quantity
                    owned[product] = owned.get(product, 0) + route["yield"]

                with patch("merchant.engine.replay", side_effect=run):
                    result = runner.recorded_supply(state, card, card["needs"][0])
                self.assertEqual(
                    played,
                    ["皮革"]
                    + ["不在卡上的原木"] * needed_runs
                    + ["软木板"] * needed_runs
                    + ["木鼓"],
                )
                self.assertEqual(result["orders"][0]["needs"][0]["have"], 10)
                self.assertEqual(runner.steps, len(played))
                self.assertEqual(live["scans"], 1)
                runner.db.finish.assert_called_once()

    def test_recorded_target_already_received_as_a_byproduct_skips_other_inputs(self):
        runner, _, owned = self.supply_board()
        runner.check_day = Mock()
        runner.routes = {
            "木鼓": {"yield": 10, "inputs": {"皮革": 1, "软木板": 5}},
            "皮革": {"yield": 1},
            "软木板": {"yield": 1},
        }
        state = runner.board()
        card = state["orders"][0]

        def obtain(game, route, **kwargs):
            self.assertIs(route, runner.routes["皮革"])
            owned.update(皮革=1, 木鼓=10, 软木板=5)

        with patch("merchant.engine.replay", side_effect=obtain) as replay:
            runner.recorded_supply(state, card, card["needs"][0])
            # The original second need still says 0/5; the named live card says 5/5.
            runner.recorded_supply(state, card, card["needs"][1])
        replay.assert_called_once()
        runner.db.begin.assert_called_once()
        runner.db.finish.assert_called_once()

    def test_recorded_child_without_observed_progress_is_not_replayed(self):
        runner, _, _ = self.supply_board()
        runner.check_day = Mock()
        runner.routes = {
            "木鼓": {"yield": 10, "inputs": {"皮革": 1}},
            "皮革": {"yield": 1},
        }
        state = runner.board()
        card = state["orders"][0]
        with (
            patch("merchant.engine.replay") as replay,
            self.assertRaises(ReceiptPending),
        ):
            runner.recorded_supply(state, card, card["needs"][0])
        replay.assert_called_once()
        runner.db.finish.assert_not_called()

    def test_missing_recorded_child_and_stock_does_not_start_a_route(self):
        runner, _, _ = self.supply_board()
        runner.check_day = Mock()
        runner.routes = {"木鼓": {"yield": 10, "inputs": {"未知原料": 1}}}
        state = runner.board()
        card = state["orders"][0]
        with (
            patch("merchant.engine.replay") as replay,
            self.assertRaisesRegex(Unavailable, "未知原料"),
        ):
            runner.recorded_supply(state, card, card["needs"][0])
        replay.assert_not_called()
        runner.db.begin.assert_not_called()

    def test_unconfirmed_recorded_yield_keeps_transaction_and_stops(self):
        runner, live, owned = self.supply_board()
        state = runner.board()
        card = state["orders"][0]
        runner.routes = {"木鼓": {"yield": 10}}
        runner.check_day = Mock()
        with (
            patch("merchant.engine.replay") as replay,
            self.assertRaises(ReceiptPending),
        ):
            runner.recorded_supply(state, card, card["needs"][0])
        replay.assert_called_once()
        runner.db.begin.assert_called_once()
        runner.db.finish.assert_not_called()
        self.assertEqual(live["scans"], 1)

    def test_achieved_stock_is_shared_across_pages_and_debited_once_after_submit(self):
        runner, live, owned = self.supply_board()
        state = runner.board()
        target = state["orders"][0]
        owned.update(木鼓=12, 软木板=5)
        measured = dict(item="木鼓", before=0, after=12, target=10)
        cached = runner.board_after_supply(state, target, target["needs"][0], measured)
        other = {c["slot"]: c for c in cached["orders"]}
        self.assertEqual(other[4]["needs"][0]["have"], 6)
        self.assertEqual(other[4]["needs"][1]["have"], 0)
        self.assertEqual(other[5]["needs"][0]["have"], 10)
        self.assertEqual(other[0]["state"], "提交订单")
        self.assertEqual(other[4]["state"], "材料不足")
        del live["slots"][0]
        owned.update(木鼓=2, 软木板=0)
        after = runner.board_after_submit(cached, 0)
        self.assertEqual(
            [c["needs"][0]["have"] for c in after["orders"] if c["name"] == "木鼓委托"],
            [2, 2],
        )
        self.assertEqual(live["scans"], 1)
        runner.g.scroll.assert_not_called()

    def test_returning_via_hub_seeks_saved_lower_slot_without_scanning_board(self):
        runner, live, owned = self.supply_board()
        live["scroll"] = 660
        state = runner.board()
        card = state["orders"][4]
        owned["木鼓"] = 6

        def reopen(page):
            live["scroll"] = 0
            runner.nav.board_entries += 1

        runner.nav.go.side_effect = reopen
        cached = runner.board_after_supply(
            state, card, card["needs"][0], dict(item="木鼓", after=6)
        )
        self.assertIsNotNone(cached)
        self.assertEqual(live["scans"], 1)
        ticks = [c.args[2] for c in runner.g.scroll.call_args_list]
        self.assertTrue(ticks)
        self.assertTrue(all(-6 <= t < 0 for t in ticks))
        self.assertEqual(
            next(c for c in cached["orders"] if c["slot"] == 4)["needs"][0]["have"], 6
        )

    def test_same_name_with_changed_requirements_or_header_invalidates_cache(self):
        for change in ("identity", "quota", "refresh", "stock"):
            with self.subTest(change=change):
                runner, live, owned = self.supply_board()
                state = runner.board()
                card = state["orders"][0]
                owned["木鼓"] = 10
                if change == "identity":
                    live["slots"][0] = live["slots"][4]
                elif change == "quota":
                    del live["slots"][3]
                elif change == "refresh":
                    live["refresh"] -= 1
                else:
                    owned["木鼓"] = 9
                self.assertIsNone(
                    runner.board_after_supply(
                        state, card, card["needs"][0], dict(item="木鼓", after=10)
                    )
                )
                runner.g.click.assert_not_called()
                self.assertIsNone(runner.board_view)

    def test_ten_real_cards_seek_supplied_wood_after_return_without_full_sweep(self):
        files = sorted(
            (ROOT / "data/calibration/soak-board-comparison").glob("full-*.png")
        )
        if len(files) != 12:
            self.skipTest("缺少十单实机滚动录屏帧")
        ocr = OCR()
        self.addCleanup(ocr.close)
        reader = Reader(ocr)
        game = RecordedOrderBoard(files, reader)
        ledger = Mock(day="2026-11-30")
        runner = Runner(
            game, reader, ledger, dict(policy(), auto_refresh=False), log=Mock()
        )
        runner.nav.go = Mock()
        state = copy.deepcopy(runner.board())
        card = next(c for c in state["orders"] if c["name"] == "软木大批收购")
        need = card["needs"][0]
        self.assertEqual((card["slot"], need["have"], need["want"]), (8, 400, 400))
        # Use the unmodified, post-supply pixels for all returns and seeks;
        # represent the former stock as a shortage only in the stored card.
        card["state"] = "材料不足"
        need["have"] = 395
        game.index = game.position = 0
        runner.nav.board_entries += 1
        game.events.clear()
        runner._scan_board = Mock(side_effect=AssertionError("不应全扫"))
        snapshot = runner.board_after_supply(
            state, card, need, dict(item="软木", after=400)
        )
        self.assertIsNotNone(snapshot, runner.log.call_args_list)
        wood = next(c for c in snapshot["orders"] if c["slot"] == 8)
        self.assertEqual((wood["state"], wood["needs"][0]["have"]), ("提交订单", 400))
        moves = [e[1] for e in game.events if e[0] == "scroll"]
        self.assertTrue(moves)
        self.assertTrue(all(-6 <= ticks < 0 for ticks in moves))
        self.assertLessEqual(len(moves), 6)
        self.assertFalse(game.submitted)

    def test_six_submissions_use_one_board_scan(self):
        ocr = OCR()
        self.addCleanup(ocr.close)
        report = replay_six_submissions(ocr)
        if __name__ == "__main__":
            print(json.dumps(report, ensure_ascii=False))
        self.assertEqual(report["verified"], 6, report)
        self.assertFalse(report["pending"], report)
        self.assertEqual(report["remaining"], 4)
        self.assertEqual(report["balance"], 306469)
        self.assertCountEqual(
            report["clicks"],
            [
                name + "大批收购"
                for name in ("锋锐利喙", "苔覆土壤", "兽肉", "本质之砂", "软木", "黄玉")
            ],
        )
        self.assertEqual(report["full_scans"], 1, report)
        self.assertEqual(report["target_scans"], 0, report)
        self.assertEqual(report["reset_to_top"], 1, report)
        self.assertLessEqual(report["scroll_gestures"], 16, report)
        self.assertGreaterEqual(report["scrolls_between_clicks"].count(0), 3, report)

    def test_stale_post_receipt_quota_triggers_one_rebuild_without_duplicate_clicks(
        self,
    ):
        ocr = OCR()
        self.addCleanup(ocr.close)
        report = replay_six_submissions(ocr, stale_after_first=True)
        self.assertEqual(report["stale_quota_reads"], 3, report)
        self.assertEqual(report["full_scans"], 2, report)
        self.assertEqual(report["reset_to_top"], 2, report)
        self.assertEqual(len(report["clicks"]), 6, report)
        self.assertEqual(len(set(report["clicks"])), 6, report)
        self.assertEqual(report["verified"], 6, report)
        self.assertFalse(report["pending"], report)

    def test_shared_material_consumption_changes_second_action_to_supply(self):
        ledger = Mock()
        ledger.day = "2026-11-30"
        ledger.count.return_value = 0
        ledger.refresh_remaining.return_value = 2
        ledger.today_prices.return_value = {}
        ledger.unavailable_order_sources.return_value = []
        ledger.workshop_order_cards.return_value = set()
        ledger.last_order_refresh.return_value = None
        runner = Runner(
            Mock(), Mock(), ledger, dict(policy(), auto_refresh=False), log=Mock()
        )
        cards = [
            dict(
                slot=slot,
                name=name,
                reward=15000,
                state="提交订单",
                tier="普通",
                needs=[dict(item="软木", have=40, want=40)],
            )
            for slot, name in enumerate(("软木委托甲", "软木委托乙"))
        ]
        live = dict(
            scene="orders",
            orders=cards,
            quota=(2, 15),
            balance=100,
            row_phase=0,
            refresh=2,
        )
        runner.page = Mock()
        runner.read = lambda: copy.deepcopy(live)

        def first_scan():
            runner.slot_positions = {0: 0, 1: 0}
            runner.board_view = runner.read()
            return runner.read()

        def submit(action, payload, xy):
            self.assertEqual((action, payload["slot"]), ("submit", 0))
            remaining = live["orders"][1]
            remaining["state"] = "材料不足"
            remaining["needs"][0]["have"] = 0
            live.update(orders=[remaining], quota=(1, 15), balance=15100)

        runner.board = Mock(side_effect=first_scan)
        runner.transact = Mock(side_effect=submit)
        runner.fulfill_need = Mock(side_effect=ReachedProduction)
        with self.assertRaises(ReachedProduction):
            runner.orders()
        runner.transact.assert_called_once()
        runner.board.assert_called_once()
        runner.fulfill_need.assert_called_once_with(dict(item="软木", have=0, want=40))


if __name__ == "__main__":
    unittest.main()

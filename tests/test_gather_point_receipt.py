from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from merchant_tool import gather_with_focus_recovery
from merchant.engine import ReceiptPending, Runner
from merchant.field import GatheringRoute, NodeReadTimeout, RouteSearchExhausted
from merchant.store import Ledger
from merchant.window import FocusLost, StopRequested


class GatherPointReceipt(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = Ledger(self.base)
        self.addCleanup(self.db.db.close)
        self.payload = dict(item="硬木", before=9, work=True, points=4)

    def begin(self, **extra):
        return self.db.begin("field_gather", dict(self.payload, **extra))

    def reread(self):
        return json.loads(self.db.pending()["payload"])

    def test_duplicate_and_out_of_order_concurrent_writes_preserve_greatest_count(self):
        number = self.begin()
        self.db.record_gather_point(number, 1)

        def report(count):
            writer = Ledger(self.base)
            try:
                writer.record_gather_point(number, count)
            finally:
                writer.db.close()

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(report, [2, 3, 2, 1, 3]))
        self.assertEqual(self.reread(), dict(self.payload, confirmed_points=3))

    def test_invalid_count_cannot_change_another_kind_or_closed_receipt(self):
        number = self.begin()
        for confirmed in (-1, 5, True, "2", 1.5):
            with self.subTest(confirmed=confirmed), self.assertRaises(ValueError):
                self.db.record_gather_point(number, confirmed)
        self.assertEqual(self.reread(), self.payload)
        self.db.finish(number, "verified", "已结账")
        other = self.db.begin("sell", {"points": 4})
        for invalid in (True, number, other, other + 1):
            with self.assertRaises(ValueError):
                self.db.record_gather_point(invalid, 1)
        self.assertEqual(self.reread(), {"points": 4})

    def test_focus_recovery_counts_only_this_item_and_this_run_after_reconciliation(
        self,
    ):
        old = self.begin()
        self.db.record_gather_point(old, 3)
        self.db.finish(old, "verified", "昨天的任务")
        runner, field = Mock(db=self.db), Mock()
        result = dict(item="硬木", before=18, after=36, collected=18, points=2)

        def interrupted(*_):
            other = self.begin(item="月麻")
            self.db.record_gather_point(other, 2)
            self.db.finish(other, "verified", "另一种材料")
            number = self.begin()
            self.db.record_gather_point(number, 1)
            raise FocusLost()

        def reconcile():
            if pending := self.db.pending():
                self.db.finish(pending["id"], "verified", "库存已核对")

        runner.reconcile.side_effect = reconcile
        field.gather_points.side_effect = interrupted

        def resume(*_):
            field.gather_points.side_effect = None
            field.gather_points.return_value = result

        with patch("merchant_tool.wait_for_daily_check", side_effect=resume):
            report = gather_with_focus_recovery(runner, field, "硬木", 3, 4, False)
        self.assertEqual(report["points"], 3)
        self.assertEqual(report["resumed_batch"], result)
        self.assertEqual(
            [c.args[1] for c in field.gather_points.call_args_list], [3, 2]
        )

    def test_last_confirmed_point_survives_focus_loss_without_an_extra_pick(self):
        runner, field = Mock(db=self.db), Mock()

        def final_pick(*_):
            number = self.begin(points=1)
            self.db.record_gather_point(number, 1)
            self.db.finish(number, "verified", "已确认最终点")
            raise FocusLost()

        field.gather_points.side_effect = final_pick
        with patch("merchant_tool.wait_for_daily_check"):
            self.assertEqual(
                gather_with_focus_recovery(runner, field, "硬木", 1, 3, True),
                {"item": "硬木", "points": 1},
            )
        field.gather_points.assert_called_once()

    def test_temporary_route_exhaustion_resumes_only_unfinished_points(self):
        runner, field = Mock(db=self.db), Mock()
        error = RouteSearchExhausted("已脱战，等待换点")
        error.retry_at = 570.0

        def search(*_):
            receipt = self.begin()
            self.db.record_gather_point(receipt, 2)
            self.db.finish(receipt, "verified", "库存核实")
            raise error

        def cooled(*_):
            field.gather_points.side_effect = None
            field.gather_points.return_value = {"item": "硬木", "points": 2}

        field.gather_points.side_effect = search
        with patch("merchant_tool.time.monotonic", return_value=450), patch(
            "merchant_tool.wait_for_daily_check", side_effect=cooled
        ) as wait:
            result = gather_with_focus_recovery(runner, field, "硬木", 4, 3, True)
        wait.assert_called_once()
        self.assertEqual(result["points"], 4)
        self.assertEqual([c.args[1] for c in field.gather_points.call_args_list], [4, 2])

    def test_unreadable_distance_reopens_tracking_for_unfinished_points_only(self):
        runner, field = Mock(db=self.db), Mock()

        def stop_after_first_batch(*_):
            receipt = self.begin()
            self.db.record_gather_point(receipt, 2)
            self.db.finish(receipt, "verified", "库存已核实")
            field.gather_points.side_effect = None
            field.gather_points.return_value = {"points": 1}
            raise NodeReadTimeout("读数不清")

        field.gather_points.side_effect = stop_after_first_batch
        result = gather_with_focus_recovery(runner, field, "硬木", 3, 3, True)
        self.assertEqual(result["points"], 3)
        self.assertEqual([c.args[1] for c in field.gather_points.call_args_list], [3, 1])
        self.assertEqual(runner.reconcile.call_count, 2)

    def test_unreadable_distance_retries_once_without_progress_and_never_with_a_pending_pick(self):
        runner, field = Mock(db=self.db), Mock()
        route = GatheringRoute(self.db.day, None)
        field.gathering_routes = {"硬木": route}
        field.gather_points.side_effect = NodeReadTimeout("读数不清")
        with self.assertRaisesRegex(NodeReadTimeout, "已核实 0/3"):
            gather_with_focus_recovery(runner, field, "硬木", 3, 3, True)
        self.assertEqual(field.gather_points.call_count, 2)
        self.assertFalse(route.blocked)
        self.assertFalse(route.origin_blocked)
        field.gather_points.reset_mock()
        self.begin()
        with self.assertRaises(NodeReadTimeout):
            gather_with_focus_recovery(runner, field, "硬木", 3, 3, True)
        field.gather_points.assert_called_once()

    def test_route_cooldown_rechecks_terrain_while_leaving_enemy_point(self):
        route = GatheringRoute("today", None)
        route.pins.mark_failed("地形受阻")
        route.pins.displaced()
        route.pins.mark_failed("遇敌")
        route.pins.displaced()
        route.blocked = True
        route.relocated("倚风林地")
        route.retry_at = 0
        route.resume("月麻", Mock(), avoid_hotspot=True)
        self.assertEqual([p.recheck for p in route.pins.unlocated], [True, False])

    def test_exhausted_manual_search_stops_after_six_actual_retries_without_progress(self):
        runner, field = Mock(db=self.db), Mock()
        error = RouteSearchExhausted("没有安全异点")
        error.retry_at = 650
        field.gather_points.side_effect = error
        with patch("merchant_tool.time.monotonic", return_value=530), patch(
            "merchant_tool.wait_for_daily_check"
        ) as wait, self.assertRaisesRegex(RuntimeError, "已核实 0/4"):
            gather_with_focus_recovery(runner, field, "硬木", 4, 3, True)
        self.assertEqual(wait.call_count, 6)
        self.assertEqual(field.gather_points.call_count, 7)

    def test_stop_and_unresolved_receipt_do_not_repeat_the_gather(self):
        for failure in (ReceiptPending(), StopRequested()):
            with self.subTest(failure=type(failure).__name__):
                runner, field = Mock(db=self.db), Mock()
                field.gather_points.side_effect = FocusLost()
                runner.reconcile.side_effect = [None, failure]
                with (
                    patch("merchant_tool.wait_for_daily_check"),
                    self.assertRaises(type(failure)),
                ):
                    gather_with_focus_recovery(runner, field, "硬木", 4, 3, True)
                field.gather_points.assert_called_once()

    def recovered_runner(self, readings):
        # Reopen the database, as after exiting midway through a gathering batch.
        reopened = Ledger(self.base)
        self.addCleanup(reopened.db.close)
        game = Mock()
        runner = Runner(game, Mock(), reopened, {}, log=Mock())
        runner.nav.scene = Mock(return_value="catalog")
        runner.nav.wait = Mock(return_value=(object(), "catalog"))
        runner.replace_unconfirmed_gather = Mock()
        field = self.enterContext(patch("merchant.engine.Field")).return_value
        stocks = [dict(name="硬木", owned=str(q), toggle="取消追踪") for q in readings]
        field.select.side_effect = [(object(), s) for s in stocks]
        field.detail.side_effect = stocks
        self.addCleanup(field.harvest.assert_not_called)
        self.addCleanup(game.hold.assert_not_called)
        self.addCleanup(runner.replace_unconfirmed_gather.assert_not_called)
        return runner

    def test_restart_waits_for_enough_gain_and_records_confirmed_points(self):
        number = self.begin()
        self.db.record_gather_point(number, 3)
        self.recovered_runner([10, 12]).reconcile()
        status, detail = self.db.db.execute(
            "SELECT status, detail FROM actions WHERE id=?", (number,)
        ).fetchone()
        self.assertEqual(status, "verified")
        self.assertIn("9 → 12", detail)
        self.assertIn("已确认 3 个采集点", detail)

    def test_short_stock_remains_pending_even_across_reset(self):
        number = self.begin()
        self.db.record_gather_point(number, 3)
        with self.db.db:
            self.db.db.execute(
                "UPDATE actions SET day='2000-01-01' WHERE id=?", (number,)
            )
        with self.assertRaises(ReceiptPending):
            self.recovered_runner([9, 9, 10, 11]).reconcile()
        self.assertEqual(self.reread(), dict(self.payload, confirmed_points=3))

    def test_malformed_count_stays_pending_despite_large_gain(self):
        self.begin(confirmed_points=5)
        with self.assertRaises(ReceiptPending):
            self.recovered_runner([28]).reconcile()
        self.assertEqual(self.reread()["confirmed_points"], 5)

    def test_old_receipt_retains_original_evidence_and_verifies_any_positive_gain(self):
        number = self.begin()
        self.recovered_runner([10]).reconcile()
        detail = self.db.db.execute(
            "SELECT detail FROM actions WHERE id=?", (number,)
        ).fetchone()[0]
        self.assertIn("9 → 10", detail)
        self.assertNotIn("采集点", detail)
        self.assertIsNone(self.db.pending())

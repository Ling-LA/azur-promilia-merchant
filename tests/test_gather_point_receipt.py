from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from merchant.engine import ReceiptPending, Runner
from merchant.store import Ledger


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

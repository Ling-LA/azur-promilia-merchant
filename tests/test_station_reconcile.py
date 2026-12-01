import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call

from merchant.engine import ReceiptPending, Runner
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import Reader
from tests.calibration_frames import CalibrationFrames


class StationReconciliation(unittest.TestCase):
    item = "完整的兽皮"
    parent = "精鞣皮革"
    station = "投食点1/6"

    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        cls.frames = CalibrationFrames(
            "station-recipe", "station-detail", "station-source", "hub", "home_level"
        )

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Ledger(Path(folder.name))
        self.addCleanup(self.db.db.close)
        self.g = Mock()
        self.runner = Runner(self.g, self.reader, self.db, {}, log=Mock())

    def status(self, number):
        return self.db.db.execute(
            "SELECT * FROM actions WHERE id=?", (number,)
        ).fetchone()

    def meta(self, before):
        return dict(
            item=self.item,
            station=self.station,
            source="gather",
            parents=[self.parent],
            before=before,
        )

    def replay_order(self):
        # The inventory, parent recipe and station heading are real captures.
        # Only the order card and its source-detail transition are simulated.
        self.g.frame.return_value = self.frames["hub"]
        card = dict(
            name=self.parent + "订单",
            slot=0,
            reward=15000,
            needs=[dict(item=self.parent, want=8, center=501, y=622)],
        )
        self.runner.board = Mock(return_value={"orders": [card]})
        frames = [
            self.frames["station-recipe"],
            self.frames["station-detail"],
            self.frames["station-source"],
        ]
        names = ["production", "details", "gather"]
        index = -1

        def click(x, y):
            nonlocal index
            index += 1
            self.g.frame.return_value = frames[index]

        self.runner.nav.click = Mock(side_effect=click)
        self.runner.facility.open_source = Mock(
            side_effect=lambda x, y, name, stay: click(x, y)
        )
        self.runner.nav.wait = Mock(
            side_effect=lambda *_: (frames[index], names[index])
        )

    def test_old_receipt_real_inventory_is_a_separate_unconfirmed_outcome(self):
        self.replay_order()
        number = self.db.begin("gather", {"item": self.item})
        self.runner.reconcile()
        row = self.status(number)
        self.assertEqual(row["status"], "unconfirmed")
        for expected in (self.parent, self.item, "投食点", "库存14"):
            self.assertIn(expected, row["detail"])
        self.assertIsNone(self.db.pending())
        self.assertEqual(self.db.count("gather"), 0)
        self.assertEqual(json.loads(row["payload"]), {"item": self.item})
        self.runner.facility.open_source.assert_called_once_with(
            501, 622, self.parent, stay=False
        )
        self.assertEqual(
            self.runner.nav.click.call_args_list, [call(1732, 482), call(1908, 748)]
        )
        self.g.click.assert_not_called()

    def test_empty_grid_does_not_prove_an_old_upgrade_fraction_is_a_station_id(self):
        self.g.frame.return_value = self.frames["station-source"]
        self.assertEqual(
            self.runner.facility.station_name(self.g.frame(), "gather"), "投食点"
        )
        self.assertIs(
            self.runner.facility.station_has_output(self.g.frame(), "gather"), True
        )
        self.runner.facility.station_has_output = Mock(return_value=False)
        number = self.db.begin("gather", self.meta(14))
        self.runner.board = Mock(return_value={"orders": []})
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(number)["status"], "pending")
        self.assertEqual(self.db.count("gather"), 0)
        self.g.click.assert_not_called()

    def test_wrong_station_or_unknown_second_read_preserves_pending(self):
        self.g.frame.return_value = self.frames["station-source"]
        self.runner.board = Mock(return_value={"orders": []})
        self.runner.facility.station_name = Mock(return_value="投食点2/6")
        number = self.db.begin("gather", self.meta(14))
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.runner.facility.station_name.return_value = self.station
        self.runner.facility.station_has_output = Mock(side_effect=[False, None])
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.db.pending()["id"], number)
        self.g.click.assert_not_called()

    def test_named_inventory_gain_suffices_without_reentering_station(self):
        self.replay_order()
        number = self.db.begin("gather", self.meta(10))
        self.runner.reconcile()
        row = self.status(number)
        self.assertEqual(row["status"], "verified")
        self.assertIn("10 → 14", row["detail"])
        self.assertEqual(self.runner.nav.click.call_count, 1)
        self.g.click.assert_not_called()

    def test_unchanged_stock_and_full_station_do_not_reissue_or_settle(self):
        self.replay_order()
        self.runner.facility.station_has_output = Mock(return_value=True)
        number = self.db.begin("gather", self.meta(14))
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.db.pending()["id"], number)
        self.assertEqual(self.runner.nav.click.call_count, 2)
        self.g.click.assert_not_called()

    def test_legacy_needs_two_identical_named_inventory_reads(self):
        self.replay_order()
        original = self.runner.station_material_detail
        calls = 0

        def unstable(frame, expected=None):
            nonlocal calls
            name, stock, sources = original(frame, expected)
            calls += 1
            return name, stock if calls == 1 else stock + 1, sources

        self.runner.station_material_detail = Mock(side_effect=unstable)
        n = self.db.begin("gather", {"item": self.item})
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(n)["status"], "pending")
        self.assertEqual(self.runner.nav.click.call_args_list, [call(1732, 482)])

    def test_reopening_empty_gather_page_cannot_substitute_for_inventory_gain(
        self,
    ):
        self.replay_order()
        self.runner.facility.station_has_output = Mock(return_value=False)
        n = self.db.begin("gather", self.meta(14))
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(n)["status"], "pending")
        self.g.click.assert_not_called()

    def test_bare_gather_heading_cannot_close_a_receipt_on_an_empty_grid_alone(self):
        self.g.frame.return_value = self.frames["station-source"]
        self.runner.facility.station_has_output = Mock(return_value=False)
        self.runner.board = Mock(return_value={"orders": []})
        n = self.db.begin("gather", dict(self.meta(14), station="投食点"))
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(n)["status"], "pending")
        self.g.click.assert_not_called()

    def test_lone_level_popup_needs_two_empty_source_reads_and_never_collects(self):
        self.g.frame.return_value = self.frames["home_level"]
        self.runner.nav.scene = Mock(
            side_effect=lambda f: (
                "home_level" if f is self.frames["home_level"] else "hub"
            )
        )
        self.runner.nav.close_home_receipts = Mock()
        self.runner.nav.go = Mock(return_value=self.frames["hub"])
        self.runner.nav.landmark = Mock(return_value=True)
        number = self.db.begin("hub_collect", {"source": "ranch"})
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.g.frame.return_value = self.frames["hub"]
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.runner.nav.landmark.return_value = False
        self.runner.reconcile()
        self.assertEqual(self.status(number)["status"], "verified")
        self.g.click.assert_not_called()

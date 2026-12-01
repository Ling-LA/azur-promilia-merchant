from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.engine import ReceiptPending, Runner
from merchant.field import Field, Marker
from merchant.interaction_caption import caption_signature
from merchant.navigation import Navigation
from merchant.store import GAME_ZONE, Ledger
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class PendingFieldGather(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = Ledger(base)
        self.addCleanup(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, Mock(), self.db, {}, log=Mock())
        self.runner.nav.scene = Mock(return_value="catalog")
        self.runner.nav.go = Mock()
        self.runner.nav.wait = Mock(
            side_effect=lambda expected: (object(), next(iter(expected)))
        )
        self.field = self.enterContext(patch("merchant.engine.Field")).return_value
        self.stock = dict(name="硬木", owned="7", toggle="取消追踪")
        self.field.select.side_effect = lambda item: (object(), dict(self.stock))
        self.field.detail.side_effect = lambda frame: dict(self.stock)
        self.field.stationary_marker.return_value = Marker(1500, 660, 23)
        self.enterContext(patch("merchant.engine.Sprite"))
        self.bars = self.enterContext(
            patch("merchant.engine.health_bars", return_value=[])
        )
        self.alternate = self.enterContext(
            patch("merchant.map_target.choose_alternative", return_value=True)
        )
        self.clock = self.enterContext(patch("merchant.engine.datetime"))
        self.clock.fromisoformat.side_effect = datetime.fromisoformat
        self.clock.now.return_value = datetime.now(GAME_ZONE) + timedelta(minutes=5)
        self.payload = dict(
            item="硬木", before=7, work=True, points=1, target_stock=219
        )

    def start(self, **extra):
        return self.db.begin("field_gather", dict(self.payload, **extra))

    def result(self):
        self.game.hold.assert_not_called()
        self.field.harvest.assert_not_called()
        return tuple(self.db.db.execute("SELECT status,detail FROM actions").fetchone())

    def test_196_existing_gain_reconciles_before_any_map_change(self):
        self.start()
        self.stock["owned"] = "15"
        self.runner.reconcile()
        self.assertEqual(
            self.result(), ("verified", "恢复采集时两次核对 硬木 库存 7 → 15")
        )
        self.alternate.assert_not_called()

    def test_196_unchanged_stock_changes_confirmed_site_and_never_replays_f(self):
        self.start()
        self.runner.reconcile()
        status, detail = self.result()
        self.assertEqual(status, "cancelled")
        self.assertIn("无净增", detail)
        self.assertEqual(self.field.select.call_count, 4)
        self.assertEqual(self.field.detail.call_count, 4)
        self.alternate.assert_called_once()
        self.assertEqual(self.db.count("field_gather"), 0)

    def test_legacy_receipt_stays_pending_if_new_target_remains_at_interaction_distance(
        self,
    ):
        self.start()
        self.field.stationary_marker.return_value = Marker(1500, 660, 4)
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.result()[0], "pending")

    def test_saved_original_row_and_marker_allow_another_proved_close_site(self):
        self.start(first_pick=dict(row=["axe", "欣叶树"], marker=[1260, 680, 4]))
        self.field.marker.return_value = Marker(1262, 678, 4)
        self.field.resource_row.return_value = ("axe", "欣叶树")
        self.field.stationary_marker.return_value = Marker(1500, 660, 4)
        self.runner.reconcile()
        self.assertEqual(self.result()[0], "cancelled")
        self.assertEqual(self.field.resource_row.call_count, 2)
        self.alternate.assert_called_once()

    def test_stored_visual_row_is_compared_across_resolution_without_replaying_pick(
        self,
    ):
        original = Image.new("RGB", (2560, 1440), (65, 72, 61))
        with Image.open(ROOT / "tests/fixtures/flax-interaction.png") as image:
            original.paste(image, (1390, 714))
        small = normalize_frame(original.resize((1024, 576), Image.Resampling.LANCZOS))
        row = ["pickup", caption_signature(original)]
        self.start(first_pick=dict(row=row, marker=[1260, 680, 4]))
        self.field.marker.return_value = Marker(1262, 678, 4)
        self.field.stationary_marker.return_value = Marker(1500, 660, 4)
        self.runner.nav.wait.side_effect = lambda expected: (
            small,
            next(iter(expected)),
        )
        ocr = Mock()
        ocr.fields.side_effect = lambda frame, fields: {key: "月麻" for key in fields}
        real = Field(Navigation(self.game, Reader(ocr)), self.db, Mock())
        self.field.candidate_pick.side_effect = real.candidate_pick
        self.field.same_resource_row.side_effect = real.same_resource_row
        self.runner.reconcile()
        self.assertEqual(self.result()[0], "cancelled")
        self.assertEqual(self.field.same_resource_row.call_count, 2)
        self.alternate.assert_called_once()

    def test_unknown_map_or_missing_active_tracker_cannot_release_original_receipt(
        self,
    ):
        self.start()
        self.stock["toggle"] = "追踪"
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.alternate.assert_not_called()
        self.stock["toggle"] = "取消追踪"
        self.alternate.return_value = False
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.result()[0], "pending")
        self.alternate.assert_called_once()

    def test_lower_stock_unstable_stock_and_active_work_keep_receipt(self):
        self.start()
        self.stock["owned"] = "5"
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.stock["owned"] = "7"
        self.field.detail.side_effect = lambda frame: dict(self.stock, owned="8")
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.runner.nav.scene.return_value = "world"
        self.bars.return_value = [(1248, 680, 27)]
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.field.select.call_count, 2)
        self.alternate.assert_not_called()
        self.assertEqual(self.result()[0], "pending")

    def test_gain_during_map_confirmation_is_counted_and_delayed_work_has_time_to_settle(
        self,
    ):
        self.start()
        stamp = datetime.fromisoformat(self.db.pending()["time"])
        self.clock.now.return_value = stamp + timedelta(seconds=5)

        def choose(*args, **kwargs):
            self.stock["owned"] = "9"
            return True

        self.alternate.side_effect = choose
        self.runner.reconcile()
        self.game.sleep.assert_any_call(85)
        self.assertEqual(
            self.result(), ("verified", "恢复采集时两次核对 硬木 库存 7 → 9")
        )
        self.assertEqual(self.field.select.call_count, 5)

    def test_unresolved_multi_point_batch_cannot_be_cancelled_by_a_map_change(self):
        self.start(points=4)
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.result()[0], "pending")
        self.alternate.assert_not_called()

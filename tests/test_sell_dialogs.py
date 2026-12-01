import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from merchant.engine import ReceiptPending, Runner
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.vision import Reader
from merchant.window import Stopped
from tests.calibration_frames import CalibrationFrames


class SaleDialogReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(OCR())
        cls.addClassCleanup(cls.reader.ocr.close)
        cls.frames = CalibrationFrames(
            "sale-confirm", "sale-237-live", "sale-result", "sale-done"
        )

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Ledger(Path(directory.name))
        self.addCleanup(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, self.db, policy(), log=Mock())
        self.runner.facility.click = Mock()
        self.payload = dict(
            name="闪锡矿", price=5, qty=7022, total=35110, week=0, balance=304919
        )
        self.clock = 0.0
        self.enterContext(
            patch("merchant.engine.time.monotonic", side_effect=lambda: self.clock)
        )
        self.game.sleep.side_effect = lambda seconds: setattr(
            self, "clock", self.clock + seconds
        )

    def test_both_real_sale_confirmations_are_distinct_from_reward_and_unrelated_body(
        self,
    ):
        self.assertEqual(
            self.runner.sell_confirmation(self.frames["sale-confirm"]), "selected_goods"
        )
        self.assertEqual(
            self.runner.sell_confirmation(self.frames["sale-237-live"]),
            "basic_material",
        )
        self.assertIsNone(self.runner.sell_confirmation(self.frames["sale-result"]))
        covered = self.frames["sale-237-live"].copy()
        covered.paste((230, 230, 230), (970, 645, 1615, 724))
        self.assertIsNone(self.runner.sell_confirmation(covered))
        covered = self.frames["sale-237-live"].copy()
        covered.paste((230, 230, 230), (1590, 840, 1755, 928))
        self.assertIsNone(self.runner.sell_confirmation(covered))

    def test_single_sale_handles_duplicate_frames_then_basic_material_reward_and_wallet(
        self,
    ):
        stages = (
            "sale-confirm",
            "sale-confirm",
            "sale-237-live",
            "sale-237-live",
            "sale-confirm",
            "sale-result",
            "sale-done",
        )
        self.game.frame.side_effect = [self.frames[k] for k in stages]

        def state(frame, scroll):
            if frame is self.frames["sale-done"]:
                return dict(
                    scene="market", income=0, balance=340029, week=(35110, 10000000)
                )
            if frame is self.frames["sale-237-live"]:
                return dict(
                    scene="market", income=35110, week=(0, 10000000), balance=304919
                )
            return {"scene": "unknown"}

        with patch.object(self.reader, "read", side_effect=state):
            self.runner.transact("sell", self.payload, (2110, 1165))
        self.assertEqual(
            self.runner.facility.click.call_args_list,
            [call(2110, 1165), call(1670, 884), call(1670, 884), call(1280, 1200)],
        )
        self.assertEqual(self.db.count("sell"), 1)
        self.assertIsNone(self.db.pending())

    def test_same_basic_dialog_staying_open_is_clicked_only_once_and_times_out_pending(
        self,
    ):
        self.game.frame.return_value = self.frames["sale-237-live"]
        self.game.sleep.side_effect = lambda _: setattr(self, "clock", self.clock + 4)
        with patch.object(self.reader, "read", return_value={"scene": "unknown"}):
            with self.assertRaises(Stopped):
                self.runner.transact("sell", self.payload, (2110, 1165))
        self.assertEqual(
            self.runner.facility.click.call_args_list,
            [call(2110, 1165), call(1670, 884)],
        )
        self.assertIsNotNone(self.db.pending())

    def test_preexisting_pending_sale_is_not_confirmed_from_warning_alone(self):
        self.db.begin("sell", self.payload)
        self.game.frame.return_value = self.frames["sale-237-live"]
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.runner.facility.click.assert_not_called()
        self.assertIsNotNone(self.db.pending())

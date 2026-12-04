import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from merchant.engine import BasicMaterialCancelled, ReceiptPending, Runner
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
            "sale-confirm", "sale-237-live", "sale-237-cancel-0", "sale-result", "sale-done", "hub"
        )

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Ledger(Path(directory.name))
        self.addCleanup(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, self.db, policy({}), log=Mock())
        self.runner.facility.click = Mock()
        self.payload = dict(
            name="密文环饰", price=5, qty=7022, total=35110, week=0, balance=304919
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

    def test_single_sale_handles_duplicate_frames_then_reward_and_wallet(
        self,
    ):
        stages = (
            "sale-confirm",
            "sale-confirm",
            "sale-result",
            "sale-done",
        )
        self.game.frame.side_effect = [self.frames[k] for k in stages]

        def state(frame):
            if frame is self.frames["sale-done"]:
                return dict(
                    scene="market", income=0, balance=340029, week=(35110, 10000000)
                )
            return {"scene": "unknown"}

        with patch.object(self.reader, "sale_receipt", side_effect=state):
            self.runner.transact("sell", self.payload, (2110, 1165))
        self.assertEqual(
            self.runner.facility.click.call_args_list,
            [call(2110, 1165), call(1670, 884), call(1280, 1200)],
        )
        self.assertEqual(self.db.count("sell"), 1)
        self.assertIsNone(self.db.pending())

    def test_basic_material_warning_after_normal_confirmation_blocks_sale(self):
        self.game.frame.side_effect = [
            self.frames[name] for name in
            ("sale-confirm", "sale-237-live", "sale-237-cancel-0", "sale-237-cancel-0")
        ]
        with self.assertRaises(BasicMaterialCancelled):
            self.runner.transact("sell", self.payload, (2110, 1165))
        self.assertEqual(
            self.runner.facility.click.call_args_list,
            [call(2110, 1165), call(1670, 884), call(1280, 884)],
        )
        self.assertIsNone(self.db.pending())
        self.assertEqual(self.db.count("sell"), 0)
        self.assertEqual(self.db.db.execute("SELECT status FROM actions").fetchone()[0], "cancelled")

    def test_warning_cancel_with_changed_wallet_does_not_clear_unverified_receipt(self):
        self.game.frame.side_effect = [self.frames["sale-237-live"]] + [self.frames["sale-237-cancel-0"]] * 8
        with self.assertRaises(ReceiptPending):
            self.runner.transact("sell", dict(self.payload, balance=12), (2110, 1165))
        self.assertEqual(self.runner.facility.click.call_args_list, [call(2110, 1165), call(1280, 884)])
        self.assertIsNotNone(self.db.pending())

    def test_disabled_ore_cannot_start_a_sale_even_with_a_specific_name(self):
        self.runner.cfg["sale_only"] = "闪锡矿"
        self.runner.cfg["sell_minerals"] = False
        with self.assertRaisesRegex(Stopped, "分类"):
            self.runner.transact("sell", dict(self.payload, name="闪锡矿"), (2110, 1165))
        self.runner.facility.click.assert_not_called()
        self.assertIsNone(self.db.pending())

    def test_enabled_ore_confirms_each_distinct_stage_once(self):
        self.runner.cfg["sell_minerals"] = True
        self.game.frame.side_effect = [
            self.frames[name] for name in
            ("sale-confirm", "sale-237-live", "sale-237-live", "sale-done")
        ]
        payload = dict(name="闪锡矿", week=7477, balance=13493, total=2016)
        self.runner.transact("sell", payload, (2110, 1165))
        self.assertEqual(self.runner.facility.click.call_args_list, [
            call(2110, 1165), call(1670, 884), call(1670, 884),
        ])
        self.assertEqual(self.db.count("sell"), 1)

    def test_recovery_returns_to_market_and_verifies_without_repeating_sale(self):
        self.db.begin("sell", dict(name="密文环饰", week=7477, balance=13493, total=2016))
        self.game.frame.return_value = self.frames["hub"]
        self.runner.nav.go = Mock(return_value=self.frames["sale-done"])
        self.runner.reconcile()
        self.runner.nav.go.assert_called_once_with("market")
        self.runner.facility.click.assert_not_called()
        self.assertEqual(self.db.count("sell"), 1)

    def test_preexisting_pending_sale_is_not_confirmed_from_warning_alone(self):
        self.db.begin("sell", self.payload)
        self.game.frame.return_value = self.frames["sale-237-live"]
        with self.assertRaisesRegex(ReceiptPending, "应收 35110"):
            self.runner.reconcile()
        self.runner.facility.click.assert_not_called()
        self.assertIsNotNone(self.db.pending())

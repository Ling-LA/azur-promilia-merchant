import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.engine import Runner, ReceiptPending
from merchant.facility import Unavailable
from merchant.home import Home
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.vision import Reader, ROOT
from merchant.window import Stopped


class FoodReceipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ledger = Ledger(Path(temp.name))
        self.addCleanup(self.ledger.db.close)
        self.runner = Runner(Mock(), Mock(), self.ledger, policy(), log=Mock())
        self.home = Home(self.runner)
        self.home.nav = Mock()
        self.home.nav.scene.return_value = "kitchen"
        self.home.nav.wait.return_value = (None, "kitchen")
        self.home.fac = Mock()
        self.name = "普通惊奇爆谷"
        self.stock = 0
        self.ready = True
        self.icon = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        self.home.fac.product.side_effect = lambda _: (self.name, self.stock, 1)
        self.home.fac.match.side_effect = self.matches
        self.home.ready_food_slot = Mock(
            side_effect=lambda *_: (8, self.icon) if self.ready else None
        )
        self.clock = 0

        def advance(duration):
            self.clock += duration

        self.home.g.sleep.side_effect = advance
        p = patch("merchant.home.time.monotonic", side_effect=lambda: self.clock)
        p.start()
        self.addCleanup(p.stop)

    def matches(self, f, key, offset, _):
        if key == "ready":
            return self.ready and offset == 0
        return key == "emptyqueue" and (offset != -131 or not self.ready)

    def finish(self, *_):
        self.stock = 8
        self.ready = False

    def test_stable_ready_slot_retries_same_receipt_only_after_no_effect(self):
        def click(*xy):
            if self.home.nav.click.call_count == 2:
                self.finish()

        self.home.nav.click.side_effect = click
        with self.assertRaisesRegex(Stopped, "领取结果未能核对"):
            self.home.claim_food(None, self.name, 0, 0)
        self.assertEqual(self.home.nav.click.call_count, 1)
        pending = self.ledger.pending()
        frame, stock = self.home.recover_food_claim(pending["id"], json.loads(pending["payload"]))
        self.assertEqual(stock, 8)
        self.assertEqual(self.home.nav.click.call_count, 2)
        self.assertEqual(self.ledger.count("food_claim"), 1)
        self.assertIsNone(self.ledger.pending())

    def test_four_portion_finish_animates_then_claims_once_after_stable_reads(self):
        reads = [None, (4, self.icon), None, (4, self.icon), (4, self.icon)]

        def row(*_):
            return reads.pop(0) if reads else ((4, self.icon) if self.ready else None)

        def click(*_):
            self.assertFalse(reads)
            self.assertEqual(json.loads(self.ledger.pending()["payload"])["stock_target"], 4)
            self.ready, self.stock = False, 4

        self.home.ready_food_slot.side_effect = row
        self.home.nav.click.side_effect = click
        self.assertEqual(self.home.claim_food(None, self.name, 0, 0, expected_amount=4)[1], 4)
        self.home.nav.click.assert_called_once()
        self.assertIsNone(self.ledger.pending())

    def test_preclaim_never_adopts_a_replaced_slot_or_different_recipe(self):
        replacement = np.full_like(self.icon, 255)
        for rows, names in (
            ([(4, self.icon), None, (4, replacement)], [self.name] * 3),
            ([(4, self.icon), (3, self.icon)], [self.name] * 2),
            ([(4, self.icon), (4, self.icon)], [self.name, "普通玉米煎饼"]),
        ):
            with self.subTest(names=names):
                self.home.ready_food_slot.side_effect = rows
                self.home.fac.product.side_effect = [(name, 0, 1) for name in names]
                with self.assertRaises(Unavailable):
                    self.home.claim_food(None, self.name, 0, 0, expected_amount=4)
                self.assertEqual(self.ledger.last_action_id(), 0)
                self.home.nav.click.assert_not_called()

    def test_unreadable_or_wrong_batch_stops_before_receipt(self):
        for row in (None, (3, self.icon)):
            self.home.ready_food_slot.side_effect = None
            self.home.ready_food_slot.return_value = row
            with self.assertRaisesRegex(Unavailable, "未连续核实"):
                self.home.claim_food(None, self.name, 0, 0, expected_amount=4)
            self.assertEqual(self.ledger.last_action_id(), 0)
            self.home.nav.click.assert_not_called()

    def test_empty_slot_without_full_new_batch_in_stock_preserves_receipt(self):
        def partial(*_):
            self.ready, self.stock = False, 3

        self.home.nav.click.side_effect = partial
        with self.assertRaisesRegex(Stopped, "领取结果未能核对"):
            self.home.claim_food(None, self.name, 0, 0, expected_amount=8)
        pending = self.ledger.pending()
        self.stock = 8
        self.assertEqual(self.home.recover_food_claim(pending["id"], json.loads(pending["payload"]))[1], 8)
        self.home.nav.click.assert_called_once()

    def test_reopened_kitchen_uses_verified_unclaimed_batch_for_stock_target(self):
        prior = self.ledger.begin("cook", dict(item=self.name, count=8, before=0))
        self.ledger.finish(prior, "verified", "")
        self.assertIsNone(self.ledger.unclaimed_food_batch("2000-01-01", self.name, 0))
        self.assertIsNone(self.ledger.unclaimed_food_batch(self.ledger.day, self.name, 3))
        self.assertIsNone(self.ledger.unclaimed_food_batch(self.ledger.day, "其他菜品", 0))

        def click(*_):
            self.assertEqual(json.loads(self.ledger.pending()["payload"])["stock_target"], 8)
            self.finish()

        self.home.nav.click.side_effect = click
        self.assertEqual(self.home.claim_food(None, self.name, 0, 0)[1], 8)
        self.assertIsNone(self.ledger.unclaimed_food_batch(self.ledger.day, self.name, 0))
        self.home.nav.click.assert_called_once()

    def test_changed_unclaimed_slot_and_previous_retry_limit_preserve_receipt(self):
        payload = {
            "selected": self.name,
            "before": 0,
            "slot": 0,
            "amount": 8,
            "ready_count": 1,
            "icon": self.icon.tobytes().hex(),
        }
        number = self.ledger.begin("food_claim", payload)
        self.icon = np.full((8, 8, 3), 255, dtype=np.uint8)
        self.assertIsNone(self.home.recover_food_claim(number, payload))
        self.home.nav.click.assert_not_called()
        self.icon = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        with self.ledger.db:
            self.ledger.db.execute(
                "UPDATE actions SET detail='领取尝试 2' WHERE id=?", (number,)
            )
        self.assertIsNone(self.home.recover_food_claim(number, payload))
        self.home.nav.click.assert_not_called()
        self.assertEqual(self.ledger.pending()["id"], number)

    def test_legacy_claim_cannot_retry_without_matching_preceding_cook(self):
        payload = {"selected": self.name, "before": 0, "slot": 0}
        self.ledger.begin("food_claim", payload)
        with patch("merchant.engine.Home", return_value=self.home):
            with self.assertRaises(ReceiptPending):
                self.runner.reconcile()
            self.home.nav.click.assert_not_called()
            self.finish()
            self.runner.reconcile()
        self.assertIsNone(self.ledger.pending())
        self.assertEqual(self.ledger.count("food_claim"), 1)
        self.home.nav.click.assert_not_called()

    def test_legacy_claim_uses_prior_batch_and_same_slot_art(self):
        prior = self.ledger.begin("cook", dict(item=self.name, count=8, before=0))
        self.ledger.finish(prior, "verified", "")
        number = self.ledger.begin(
            "food_claim", dict(selected=self.name, before=0, slot=0)
        )
        payload = json.loads(self.ledger.pending()["payload"])
        self.home.selected_food_in_first_slot = Mock(return_value=False)
        self.assertIsNone(self.home.recover_food_claim(number, payload))
        self.home.nav.click.assert_not_called()
        self.home.selected_food_in_first_slot.return_value = True
        self.home.nav.click.side_effect = self.finish
        with patch("merchant.engine.Home", return_value=self.home):
            self.runner.reconcile()
        self.assertIsNone(self.ledger.pending())
        self.home.nav.click.assert_called_once_with(466, 819)

    def test_saved_real_ready_slot_has_product_art_and_complete_quantity(self):
        path = ROOT / "data" / "calibration" / "soak-kitchen-77.png"
        if not path.is_file():
            self.skipTest("需要含原始完成槽的厨房回放")
        ocr = OCR()
        self.addCleanup(ocr.close)
        home = Home(Runner(Mock(), Reader(ocr), self.ledger, policy()))
        with Image.open(path) as image:
            f = image.convert("RGB")
        self.assertEqual(home.nav.scene(f), "kitchen")
        self.assertEqual(home.fac.product(f)[:2], (self.name, 0))
        self.assertEqual(home.ready_food_slot(f, 0)[0], 8)
        self.assertTrue(home.selected_food_in_first_slot(f))
        recovered = path.with_name("kitchen-77-recovered.png")
        if recovered.is_file():
            with Image.open(recovered) as image:
                after = image.convert("RGB")
            self.assertTrue(home.fac.match(after, "emptyqueue", -131, 22))
            self.assertEqual(home.fac.product(after)[:2], (self.name, 8))
            frames = [f, after]
            home.g.frame.side_effect = lambda: frames[0]
            home.g.click.side_effect = lambda *_: frames.pop(0)
            home.g.sleep.side_effect = self.home.g.sleep.side_effect
            self.assertEqual(home.claim_food(f, self.name, 0, 0)[1], 8)
            home.g.click.assert_called_once_with(466, 819)
            self.assertIsNone(self.ledger.pending())

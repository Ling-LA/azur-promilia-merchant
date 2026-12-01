import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.engine import Runner, ReceiptPending
from merchant.home import Home
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.vision import Reader, ROOT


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
        frame, stock = self.home.claim_food(None, self.name, 0, 0)
        self.assertEqual(stock, 8)
        self.assertEqual(self.home.nav.click.call_count, 2)
        self.assertEqual(self.ledger.count("food_claim"), 1)
        self.assertIsNone(self.ledger.pending())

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

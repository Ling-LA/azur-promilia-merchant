from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.engine import ReceiptPending, Runner
from merchant.facility import Unavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import ROOT, Reader
from merchant.workshop_queue import claim_basket


class WorkshopClaimTests(unittest.TestCase):
    item = "雕花首饰盒"

    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        folder = ROOT / "tests" / "fixtures"
        with Image.open(folder / "workshop-claim-ready.webp") as source:
            cls.ready = source.convert("RGB")
        with Image.open(folder / "workshop-claim-collected.webp") as source:
            cls.claimed = source.convert("RGB")
        cls.other_pulse = cls.ready.copy()
        with Image.open(folder / "workshop-ready-jewelbox.webp") as row:
            cls.other_pulse.paste(row, (235, 712))

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Ledger(Path(directory.name))
        self.addCleanup(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, self.db, {"maximum_actions_per_run": 10})
        self.facility = self.runner.facility

    def pending(self, *, current=False):
        batch = self.db.begin("craft", dict(item=self.item, stock_before=0, batches=29, queue_slot=0))
        self.db.finish(batch, "verified", "")
        payload = dict(item=self.item, stock_before=2, slot=0)
        if current:
            payload["ready_units"] = 27
        return self.db.begin("claim", payload)

    def status(self, number):
        return self.db.db.execute("SELECT status FROM actions WHERE id=?", (number,)).fetchone()[0]

    def test_legacy_click_still_ready_is_cancelled_without_input(self):
        number = self.pending()
        self.game.frame.side_effect = (self.ready, self.other_pulse)
        self.runner.reconcile()
        self.assertEqual(self.status(number), "cancelled")
        self.game.click.assert_not_called()

    def test_receipt_matches_exact_stock_and_vacated_row_twice(self):
        number = self.pending()
        self.game.frame.side_effect = (self.ready, self.claimed, self.claimed)
        self.runner.reconcile()
        self.assertEqual(self.status(number), "verified")
        self.game.click.assert_not_called()

    def test_vacated_row_with_unchanged_or_partial_stock_stays_pending(self):
        number = self.pending()
        unchanged = self.claimed.copy()
        box = (1650, 270, 1970, 390)
        unchanged.paste(self.ready.crop(box), box[:2])
        self.game.frame.return_value = unchanged
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(number), "pending")
        self.facility.product = Mock(return_value=(self.item, 3, 1))
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(number), "pending")
        self.game.click.assert_not_called()

    def test_corrected_basket_click_is_never_automatically_repeated(self):
        number = self.pending(current=True)
        self.game.frame.side_effect = (self.ready, self.other_pulse)
        with self.assertRaises(ReceiptPending):
            self.runner.reconcile()
        self.assertEqual(self.status(number), "pending")
        self.game.click.assert_not_called()

    def test_normal_entry_clicks_identified_basket_once_and_verifies_inventory(self):
        self.game.frame.side_effect = (self.ready, self.other_pulse, self.claimed, self.claimed)
        self.assertTrue(self.facility.claim_workshop(self.item, 2, 0))
        self.game.click.assert_called_once_with(583, 756)
        self.assertEqual(self.db.count("claim"), 1)
        self.assertIsNone(self.db.pending())

    def test_missing_basket_and_conflicting_art_do_not_allow_claim(self):
        missing = self.ready.copy()
        missing.paste("black", (539, 721, 629, 794))
        self.assertIsNone(claim_basket(missing, 0))
        self.game.frame.return_value = missing
        self.assertFalse(self.facility.claim_workshop(self.item, 2, 0))
        self.game.click.assert_not_called()
        self.assertIsNone(self.db.pending())
        self.facility.queue_icons = Mock()
        self.facility.queue_icons.identify.return_value = "软木板"
        self.assertEqual(self.facility.order_slots(self.ready, self.item)[0], ("ready", None))

    def test_final_rejection_preserves_capture_and_raw_fraction_readings(self):
        self.game.frame.return_value = self.ready
        self.facility.values = Mock(return_value={0: "98/9B", 1: "", 2: "98/98", 3: "98/90"})
        with self.assertRaisesRegex(Unavailable, "原始读数.*98/9B.*last_workshop_claim.png"):
            self.facility.claim_workshop(self.item, 2, 0, diagnose=True)
        with Image.open(self.db.base / "last_workshop_claim.png") as saved:
            self.assertEqual(saved.tobytes(), self.ready.tobytes())
        self.game.click.assert_not_called()
        self.assertIsNone(self.db.pending())

    def test_charcoal_ready_clicked_and_empty_frames_verify_the_112_unit_batch(self):
        with Image.open(ROOT / "tests/fixtures/workshop-charcoal-claim.webp") as atlas:
            self.db.learn_workshop_icon("木炭", atlas.crop((0, 691, 40, 731)).convert("RGB").tobytes())
            frames = []
            for x in (0, 420, 840):
                frame = self.ready.copy()
                frame.paste(atlas.crop((x, 0, x + 400, 565)), (235, 710))
                frame.paste(atlas.crop((x, 570, x + 277, 671)), (1678, 272))
                frames.append(frame)
        ready, click_effect, empty = frames
        self.assertEqual(self.facility.completed_workshop_row(ready, "木炭", 0), (112, (583, 756)))
        self.assertIsNone(self.facility.completed_workshop_row(click_effect, "木炭", 0))
        self.assertIsNone(self.facility.workshop_claim_state(click_effect, "木炭", 0, 0, 112))
        self.assertEqual(self.facility.workshop_claim_state(empty, "木炭", 0, 0, 112), "verified")


if __name__ == "__main__":
    unittest.main()

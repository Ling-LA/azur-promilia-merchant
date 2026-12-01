from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.ocr import OCR
from merchant.pickup_drops import DropObserver
from merchant.window import normalize_frame


class PickupDropReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.empty, cls.items = [
            Image.new("RGB", (2560, 1440), (52, 57, 55)) for _ in range(2)
        ]
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-loot-before-after.webp"
        ) as atlas:
            for i, frame in enumerate((cls.empty, cls.items)):
                frame.paste(atlas.crop((416 * i, 0, 416 * (i + 1), 276)), (24, 764))

    def test_real_feed_adds_only_the_requested_named_material_at_both_client_sizes(
        self,
    ):
        for size in ((2560, 1440), (1280, 720)):
            before, after = [
                frame.resize(size, Image.Resampling.LANCZOS)
                for frame in (self.empty, self.items)
            ]
            for name, expected in (
                ("硬木", 1),
                ("普通派派", 4),
                ("软木", 0),
                ("派派", 0),
            ):
                with self.subTest(size=size, name=name):
                    drops = DropObserver(name, self.ocr)
                    self.assertEqual(drops.observe(after), 0)
                    drops.baseline(before)
                    self.assertEqual(drops.observe(after), expected)
                    self.assertEqual(drops.observe(after.copy()), 0)
                    drops.baseline(after)
                    self.assertEqual(drops.observe(after), 0)
            if size == (1280, 720):
                drops = DropObserver("硬木", self.ocr)
                drops.baseline(normalize_frame(before))
                self.assertEqual(drops.observe(normalize_frame(after)), 1)

    def test_old_toast_scrolling_and_an_ocr_miss_do_not_create_an_extra_unit(self):
        ocr = Mock(wraps=self.ocr)
        drops = DropObserver("硬木", ocr)
        only = self.items.copy()
        row = self.items.crop((24, 924, 385, 970))
        only.paste(row, (24, 924))
        moved = self.empty.copy()
        moved.paste(row, (24, 870))
        drops.baseline(only)
        self.assertEqual(drops.observe(moved), 0)
        ocr.words.return_value = []
        self.assertEqual(drops.observe(only), 0)
        self.assertEqual(drops.observe(moved), 0)
        ocr.words.side_effect = self.ocr.words
        self.assertEqual(drops.observe(only), 0)
        both = only.copy()
        both.paste(row, (24, 870))
        self.assertEqual(drops.observe(both), 1)
        self.assertEqual(drops.observe(both), 0)
        with patch("merchant.pickup_drops.time.monotonic", side_effect=(10.0, 10.4)):
            self.assertEqual(drops.observe(only), 0)
            self.assertEqual(drops.observe(only.copy()), 0)
        self.assertEqual(drops.observe(both), 1)

    def test_old_fading_text_missed_in_baseline_still_blocks_the_same_new_ocr_read(
        self,
    ):
        ocr = Mock(wraps=self.ocr)
        ocr.words.return_value = []
        drops = DropObserver("硬木", ocr)
        drops.baseline(self.items)
        ocr.words.side_effect = self.ocr.words
        moved = self.empty.copy()
        moved.paste(self.items.crop((24, 924, 385, 970)), (24, 870))
        self.assertEqual(drops.observe(moved), 0)

    def test_same_quantity_can_reappear_after_the_old_name_and_glyph_disappear(self):
        drops = DropObserver("硬木", self.ocr)
        drops.baseline(self.empty)
        self.assertEqual(drops.observe(self.items), 1)
        with patch("merchant.pickup_drops.time.monotonic", side_effect=(10.0, 10.45)):
            self.assertEqual(drops.observe(self.empty), 0)
            self.assertEqual(drops.observe(self.empty.copy()), 0)
        self.assertEqual(drops.observe(self.items), 1)

    def test_only_last_digit_changes_from_one_to_four_and_back_in_same_hud_row(self):
        # Recolor the numeral 4 from the lower real drop and replace only the
        # numeral 1. Leave the printed name and multiplication sign untouched.
        four = self.items.copy()
        digit = np.asarray(four.crop((227, 982, 243, 1013))).min(axis=2)
        alpha = np.clip((digit.astype(float) - 60) / 170, 0, 1)[:, :, None]
        paper = np.asarray(four.crop((272, 929, 288, 960)))
        updated = np.round(alpha * (27, 185, 218) + (1 - alpha) * paper).astype(
            np.uint8
        )
        four.paste(Image.fromarray(updated), (174, 929))
        for size in ((2560, 1440), (1280, 720)):
            with self.subTest(size=size):
                one, many = [
                    f.resize(size, Image.Resampling.LANCZOS) for f in (self.items, four)
                ]
                drops = DropObserver("硬木", self.ocr)
                drops.baseline(one)
                self.assertEqual(drops.observe(many), 3)
                self.assertEqual(drops.observe(many.copy()), 0)
                with patch(
                    "merchant.pickup_drops.time.monotonic", side_effect=(10.0, 10.4)
                ):
                    self.assertEqual(drops.observe(one), 0)
                    self.assertEqual(drops.observe(one.copy()), 0)
                self.assertEqual(drops.observe(many), 3)

    def test_changing_background_cannot_shorten_the_time_to_confirm_disappearance(self):
        changed = self.empty.copy()
        changed.putpixel((374, 1022), (235, 151, 20))
        drops = DropObserver("硬木", self.ocr)
        drops.baseline(self.empty)
        self.assertEqual(drops.observe(self.items), 1)
        with patch("merchant.pickup_drops.time.monotonic") as now:
            now.return_value = 12.0
            self.assertEqual(drops.observe(self.empty), 0)
            now.return_value = 12.1
            self.assertEqual(drops.observe(changed), 0)
            self.assertEqual(drops.observe(self.items), 0)
            now.return_value = 13.0
            self.assertEqual(drops.observe(self.empty), 0)
            now.return_value = 13.36
            self.assertEqual(drops.observe(changed), 0)
            self.assertEqual(drops.observe(self.items), 1)

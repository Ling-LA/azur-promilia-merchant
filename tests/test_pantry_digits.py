import unittest
from pathlib import Path

from PIL import Image

from merchant.pantry_digits import pantry_digits
from merchant.vision import Reader
from tests.calibration_frames import open_calibration


class PantryDigits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(None)
        with open_calibration("house-table-page2.png") as table:
            cls.table = table.convert("RGB")

    def test_photographed_effects_and_stock_at_each_window_size(self):
        for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
            with self.subTest(size=size):
                frame = self.table.resize(size).resize(self.table.size)
                self.assertEqual(
                    [pantry_digits(self.reader, frame, i) for i in range(4)],
                    [(2, 1), (2, 2), (2, 1), (16, 8)],
                )
                self.assertEqual(pantry_digits(self.reader, frame, 4), (None, None))

    def test_an_unseen_number_after_the_same_plus_is_not_a_known_effect(self):
        frame = self.table.copy()
        # Replace the 2 on the first card by the photographed final 6 of +16.
        # The label, plus and quantity all remain intact.
        frame.paste(self.table.crop((1136, 1202, 1148, 1221)), (562, 1202))
        for size in ((2560, 1440), (960, 540)):
            scaled = frame.resize(size).resize(frame.size)
            self.assertEqual(pantry_digits(self.reader, scaled, 0), (None, 1))

    def test_full_pantry_preserves_food_values_and_entire_stack_counts(self):
        with Image.open(Path(__file__).parent / "fixtures/dining-eight-stacks.webp") as strip:
            original = Image.new("RGB", (2560, 1440))
            original.paste(strip, (448, 1183))
        expected = [(27, 20), (2, 3), (2, 17), (2, 350), (2, 618), (2, 309), (2, 231), (5, 2)]
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                frame = original.resize((width, width * 9 // 16)).resize(original.size)
                self.assertEqual([pantry_digits(self.reader, frame, i) for i in range(8)], expected)

    def test_empty_quantity_is_not_inferred_from_food_appearance(self):
        frame = self.table.copy()
        frame.paste((57, 60, 63), (482, 1334, 595, 1363))
        self.assertEqual(pantry_digits(self.reader, frame, 0), (2, None))

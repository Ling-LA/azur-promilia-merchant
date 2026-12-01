from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw

from merchant.pickup_key import soft_pickup_key


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
KEY_BOX = (1428, 732, 1485, 789)
SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720), (960, 540))


class SoftPickupKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / "assets" / "navigation.npz") as bank:
            cls.refs = {"pickup_key": bank["pickup_key"]}

    def replay(self, name):
        canvas = Image.new("RGB", (2560, 1440))
        with Image.open(FIXTURES / name) as original:
            strip = original.crop((0, 0, original.width, min(162, original.height)))
        canvas.paste(strip, (1390, 714))
        return canvas

    def test_real_selected_key_from_native_and_small_clients(self):
        for name in (
            "hardwood-xinye-one-metre.png",
            "hardwood-autumn-axe.png",
            "flax-interaction.png",
        ):
            source = self.replay(name)
            for width, height in SIZES:
                with self.subTest(name=name, size=(width, height)):
                    capture = source.resize((width, height))
                    normalized = capture.resize(source.size)
                    self.assertTrue(
                        soft_pickup_key(normalized.crop(KEY_BOX), self.refs)
                    )
                    raw_box = tuple(
                        round(value * (height / 1440 if i % 2 else width / 2560))
                        for i, value in enumerate(KEY_BOX)
                    )
                    self.assertTrue(soft_pickup_key(capture.crop(raw_box), self.refs))

    def test_genuine_no_prompt_and_other_visible_shortcut_keys(self):
        with Image.open(FIXTURES / "near-field-0615.jpg") as saved:
            world = saved.resize((2560, 1440))
        # The bank screenshot has no F at the marker. The right shortcuts are
        # T, G, U, Z; the lower right includes white letters on a dark HUD.
        for center in (
            (1456, 760),
            (2466, 868),
            (2466, 968),
            (2466, 1016),
            (2466, 1068),
            (2192, 1396),
            (2464, 1396),
        ):
            x, y = center
            tile = world.crop((x - 28, y - 28, x + 29, y + 29))
            self.assertFalse(soft_pickup_key(tile, self.refs), center)

    def test_keycap_with_e_or_p_and_uncapped_f_are_not_interaction(self):
        source = self.replay("hardwood-xinye-one-metre.png")
        tile = source.crop(KEY_BOX)
        for tag, extra in (("E", (26, 33, 34, 35)), ("P", (31, 22, 34, 29))):
            wrong = tile.copy()
            ImageDraw.Draw(wrong).rectangle(extra, fill="white")
            for size in ((57, 57), (28, 28), (21, 22)):
                with self.subTest(key=tag, size=size):
                    self.assertFalse(soft_pickup_key(wrong.resize(size), self.refs))
        no_cap = Image.new("RGB", (57, 57), (43, 43, 43))
        no_cap.paste(tile.crop((24, 20, 35, 37)), (24, 20))
        self.assertFalse(soft_pickup_key(no_cap, self.refs))
        self.assertFalse(soft_pickup_key(tile, {}))
        self.assertFalse(soft_pickup_key(tile.resize((13, 13)), self.refs))

    def test_second_unselected_xinye_row_has_no_f(self):
        source = self.replay("hardwood-xinye-one-metre.png")
        for size in SIZES:
            world = source.resize(size).resize(source.size)
            lower = world.crop((1428, 804, 1485, 861))
            self.assertFalse(soft_pickup_key(lower, self.refs), size)


if __name__ == "__main__":
    unittest.main()

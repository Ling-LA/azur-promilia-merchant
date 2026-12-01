import unittest
from itertools import count
from unittest.mock import Mock, call, patch

from PIL import Image, ImageDraw

from merchant.facility import Facility
from merchant.navigation import BUILDING_RECIPE_LABELS, Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class BuildingRecipeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        with Image.open(ROOT / "tests/fixtures/building-workshop.webp") as image:
            cls.saved = image.convert("RGB")

    def setUp(self):
        self.game = Mock()
        self.facility = Facility(self.game, self.reader, Mock())
        self.nav = Navigation(self.game, self.reader, self.facility)
        self.facility.nav = self.nav

    def sample(self, file):
        path = ROOT / "data/calibration" / file
        if not path.exists():
            self.skipTest(f"未保存该次回放图 {file}")
        with Image.open(path) as image:
            return normalize_frame(image)

    def test_building_tab_at_six_client_widths(self):
        for width in (2560, 1920, 1600, 1280, 1024, 960):
            with self.subTest(width=width):
                frame = normalize_frame(self.saved.resize((width, width * 9 // 16)))
                self.assertEqual(self.nav.scene(frame), "building_recipe")

    def test_dynamic_building_and_stock_do_not_determine_the_scene(self):
        frame = normalize_frame(self.saved)
        changed = frame.copy()
        ImageDraw.Draw(changed).rectangle((1680, 281, 2200, 463), fill="white")
        self.assertTrue(self.nav.building_recipe(changed))
        for region in (
            BUILDING_RECIPE_LABELS["building_close"][0],
            BUILDING_RECIPE_LABELS["building_zao"][0],
            BUILDING_RECIPE_LABELS["building_title"][0],
            (802, 213, 866, 309),
        ):
            changed = frame.copy()
            ImageDraw.Draw(changed).rectangle(region, fill="gray")
            with self.subTest(region=region):
                self.assertFalse(self.nav.building_recipe(changed))

    def test_other_workshop_goods_and_facilities_remain_distinct(self):
        for file in (
            "drum-recipe-0.png",
            "craft-live.png",
            "forge.png",
            "kitchen.png",
            "buildings.png",
        ):
            with self.subTest(file=file):
                frame = self.sample(file)
                self.assertFalse(self.nav.building_recipe(frame))
                self.assertNotEqual(self.nav.scene(frame), "building_recipe")

    def test_to_orders_closes_the_building_page_before_any_click(self):
        building = normalize_frame(self.saved)
        hub = self.sample("hub.png")
        orders = self.sample("board-live.png")
        self.game.frame.side_effect = [building, building, hub, hub, orders, orders]
        self.assertIs(self.nav.go("orders"), orders)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)])
        self.game.click.assert_called_once_with(2054, 1286)

    def test_still_open_times_out_after_one_escape_without_any_click(self):
        self.game.frame.return_value = normalize_frame(self.saved)
        with patch("merchant.navigation.time.monotonic", side_effect=count()):
            with self.assertRaises(SceneUnavailable):
                self.nav.go("orders")
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()

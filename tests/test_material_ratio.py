import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.facility import Facility
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class MaterialCountReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def setUp(self):
        self.facility = Facility(None, self.reader, None)

    def frame(self, path):
        path = ROOT / "data/calibration" / path
        if not path.is_file():
            self.skipTest(f"缺少实拍 {path.name}")
        with Image.open(path) as im:
            return im.convert("RGB")

    def test_real_linen_recipe_at_one_serving(self):
        for path in ("frame-024.jpg", "frame-030.jpg"):
            frame = self.frame("terrain-live-210318/" + path).resize((2560, 1440))
            self.assertEqual(self.facility.product(frame), ("月麻布", 10, 1))
            self.assertEqual(self.facility.materials(frame), [((1732, 482), (41, 3))])

    def test_true_three_and_five_survive_downsampling(self):
        for path, ratio in (("hardwood-recipe.png", (104, 3)), ("source.png", (3, 5))):
            image = self.frame(path)
            for width in (2560, 1920, 1280, 960):
                with self.subTest(path=path, width=width):
                    frame = image.resize((width, width * 9 // 16)).resize(image.size)
                    self.assertEqual(self.facility.materials(frame)[0][1], ratio)

    def test_partially_unreadable_stock_never_turns_a_visible_three_into_ocr_five(self):
        self.facility.ratio_text = Mock(
            side_effect=["?6/3", "5?/3", "5?/3", "?6/3", "?6/3"]
        )
        self.facility.values = Mock(return_value={"ratio": "56/5"})
        self.assertEqual(
            self.facility.material_ratio(None, (1732, 482), "56/5"), (56, 3)
        )
        for candidates in (["56/?"] * 5, ["56/3"] * 3 + ["56/5"] * 2):
            self.facility.ratio_text.side_effect = candidates
            self.assertIsNone(self.facility.material_ratio(None, (1732, 482), "56/5"))

    def test_softwood_compact_stock_requires_entire_ratio_including_the_cost(self):
        frame = Image.new("RGB", (2560, 1440), "white")
        with Image.open(ROOT / "tests/fixtures/workshop-softwood-material.png") as crop:
            frame.paste(crop, (1647, 510))
        for width in (2560, 1920, 1600, 1366, 1280):
            with self.subTest(width=width):
                preview = frame.resize((width, round(width * 9 / 16))).resize(frame.size)
                self.assertEqual(self.facility.material_ratio(preview, (1732, 482), "万/5"), (45000, 3))

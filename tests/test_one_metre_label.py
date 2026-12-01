import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from merchant.field import Field, Marker, Sprite
from merchant.field_distance import one_metre_label
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.window import normalize_frame


class OneMetreHardwoodReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).parent / "fixtures"
        cls.frame = Image.new("RGB", (2560, 1440), (59, 66, 69))
        with Image.open(fixtures / "hardwood-xinye-one-metre.png") as atlas:
            cls.frame.paste(atlas.crop((0, 0, 535, 162)), (1390, 714))
            cls.frame.paste(atlas.crop((0, 162, 200, 320)), (1175, 891))
        catalog = Image.new("RGB", cls.frame.size)
        with Image.open(fixtures / "hardwood-portrait.png") as icon:
            catalog.paste(icon, (1688, 288))
        cls.sprite = Sprite(catalog)
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.field = Field(Navigation(Mock(), Reader(cls.ocr)), Mock())

    def test_actual_selected_row_and_unselected_row_at_one_metre(self):
        for width in (2560, 1920, 1280, 1024, 960):
            with self.subTest(width=width):
                im = normalize_frame(
                    self.frame.resize(
                        (width, width * 9 // 16), Image.Resampling.LANCZOS
                    )
                )
                self.assertEqual(
                    self.field.marker(im, self.sprite), Marker(1267, 953, 1)
                )
                self.assertTrue(self.field.has_prompt_key(im.crop(self.field.KEY_BOX)))
                self.assertTrue(self.field.prompt(im, "硬木", near=True))
                self.assertEqual(
                    self.field.candidate_pick(im, "硬木", True), ("axe", "欣叶树")
                )
                self.assertEqual(
                    self.field.candidate_pick(im, "硬木", True, 72), ("axe", "欣叶树")
                )
                self.assertIsNone(self.field.candidate_pick(im, "硬木", True, 144))
                mark = Marker(1267, 953, 1)
                self.assertEqual(
                    self.field.first_pick_evidence(
                        "硬木",
                        self.sprite,
                        mark,
                        im,
                        im,
                        expected=("axe", "欣叶树"),
                        origin=mark,
                    ),
                    {"marker": [1267, 953, 1], "row": ["axe", "欣叶树"]},
                )

    def test_missing_unit_missing_digit_and_extra_digit_do_not_prove_one_metre(self):
        # The numeral and lowercase unit straddle the character's bright hair.
        number = (1260, 995, 1270, 1014)
        unit = (1272, 1002, 1289, 1015)
        for changed in ("number", "unit", "leading_digit", "off_centre"):
            with self.subTest(changed=changed):
                frame = self.frame.copy()
                if changed == "leading_digit":
                    frame.paste(frame.crop(number), (1249, 995))
                elif changed == "off_centre":
                    patch = frame.crop((1254, 989, 1296, 1019))
                    frame.paste((60, 60, 60), (1254, 989, 1296, 1019))
                    frame.paste(patch, (1264, 989))
                else:
                    frame.paste((60, 60, 60), number if changed == "number" else unit)
                low = normalize_frame(
                    frame.resize((960, 540), Image.Resampling.LANCZOS)
                )
                self.assertFalse(one_metre_label(low, 1267, 953))

    def test_other_actual_short_range_is_not_one(self):
        with Image.open(
            Path(__file__).parent / "fixtures/near-field-0615.jpg"
        ) as image:
            im = normalize_frame(image)
        marker = self.field.marker(im, self.sprite)
        self.assertIsNotNone(marker)
        self.assertFalse(one_metre_label(im, marker.x, marker.y))


if __name__ == "__main__":
    unittest.main()

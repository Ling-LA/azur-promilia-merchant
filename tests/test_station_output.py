import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw, ImageFilter

from merchant.facility import Facility
from merchant.ocr import OCR
from merchant.station_output import inspect_output
from merchant.station_preview import cell, dividers, whole_name
from merchant.vision import ROOT, Reader


class StationOutputReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = {}
        for name in (
            "station-source",
            "station-preview-top",
            "station-preview-bottom",
            "station-detail",
            "station-live-detail-完整的兽皮",
            "hardwood-source",
            "hardwood-detail",
        ):
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.exists():
                raise unittest.SkipTest(f"缺少实机截图 {name}")
            with Image.open(path) as im:
                cls.images[name] = im.convert("RGB")
        cls.ocr = OCR()
        cls.fac = Facility(Mock(), Reader(cls.ocr), Mock())

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def test_actual_station_before_and_after_output_accumulates(self):
        for shot in ("station-source", "station-preview-top", "station-preview-bottom"):
            frame = self.images[shot]
            for name in ("破损的兽皮", "新鲜的禽肉", "新鲜的兽肉"):
                with self.subTest(shot=shot, name=name):
                    self.assertIs(inspect_output(self.fac, frame, name), True)
            with self.subTest(shot=shot):
                self.assertIs(
                    inspect_output(
                        self.fac, frame, "完整的兽皮", self.images["station-detail"]
                    ),
                    False,
                )

    def test_preview_egg_is_not_a_ready_egg(self):
        self.assertIs(
            inspect_output(
                self.fac, self.images["station-preview-top"], "普通的恩赞奇波蛋"
            ),
            False,
        )

    def test_scaled_station_capture_distinguishes_both_pelts(self):
        frame = self.images["station-preview-bottom"]
        for size in ((1920, 1080), (1280, 720), (960, 540)):
            with self.subTest(size=size):
                normalized = frame.resize(size, Image.Resampling.LANCZOS).resize(
                    frame.size, Image.Resampling.LANCZOS
                )
                self.assertIs(inspect_output(self.fac, normalized, "破损的兽皮"), True)
                self.assertIs(
                    inspect_output(
                        self.fac,
                        normalized,
                        "完整的兽皮",
                        self.images["station-detail"],
                    ),
                    False,
                )

    def test_wrong_reference_name_or_scene_cannot_authorize_a_pickup(self):
        frame = self.images["station-source"]
        for ref in (frame, self.images["station-detail"]):
            self.assertIsNone(inspect_output(self.fac, frame, "破损的兽皮", ref))
        self.assertIsNone(
            inspect_output(self.fac, self.images["station-detail"], "完整的兽皮")
        )

    def test_unclear_real_occupied_card_or_footer_is_inconclusive(self):
        frame = self.images["station-source"]
        icon_box = (894, 332, 1054, 482)
        footer = (899, 491, 1035, 523)
        for mode in (
            "missing_icon",
            "blurred_icon",
            "unclear_footer",
            "missing_footer",
        ):
            with self.subTest(mode=mode):
                copy = frame.copy()
                if mode == "blurred_icon":
                    copy.paste(
                        frame.crop(icon_box).filter(ImageFilter.GaussianBlur(22)),
                        icon_box,
                    )
                else:
                    rect = icon_box if mode == "missing_icon" else footer
                    color = 158 if mode == "unclear_footer" else 220
                    ImageDraw.Draw(copy).rectangle(rect, fill=(color,) * 3)
                self.assertIsNone(
                    inspect_output(
                        self.fac, copy, "完整的兽皮", self.images["station-detail"]
                    )
                )

    def test_synthetic_complete_pelt_in_real_grid_matches_only_its_name(self):
        # No actual ready complete-pelt screenshot exists. Composite a second named
        # detail capture into the occupied first slot, preserving its real quantity.
        detail = self.images["station-live-detail-完整的兽皮"]
        sprite = detail.crop((638, 595, 890, 823)).resize(
            (160, 150), Image.Resampling.LANCZOS
        )
        frame = self.images["station-source"].copy()
        frame.paste(sprite, (894, 332))
        self.assertIs(
            inspect_output(
                self.fac, frame, "完整的兽皮", self.images["station-detail"]
            ),
            True,
        )
        self.assertIsNot(inspect_output(self.fac, frame, "破损的兽皮"), True)

    def test_partially_visible_fourth_row_cannot_prove_absence(self):
        frame = self.images["station-source"].copy()
        frame.paste(frame.crop((895, 362, 1049, 396)), (895, 1000))
        self.assertIsNone(
            inspect_output(self.fac, frame, "完整的兽皮", self.images["station-detail"])
        )

    def test_six_orchard_outputs_and_named_hardwood_detail_across_real_layouts(self):
        source, detail = self.images["hardwood-source"], self.images["hardwood-detail"]
        names = ("苦阳果", "汁石", "纤维", "红果", "斑红菇", "软木")
        for width in (2560, 1920, 1280, 960):
            size = (width, width * 9 // 16)
            shown, ref = (
                im.resize(size, Image.Resampling.LANCZOS).resize(
                    im.size, Image.Resampling.LANCZOS
                )
                for im in (source, detail)
            )
            with self.subTest(width=width):
                self.assertIs(inspect_output(self.fac, shown, "硬木", ref), False)
                self.assertIsNone(inspect_output(self.fac, shown, "软木", ref))
                for name in names:
                    self.assertIs(inspect_output(self.fac, shown, name), True, name)
                preview = [
                    cell(self.ocr, shown.convert("L"), x, end)
                    for end in dividers(shown)
                    for x in (466, 682)
                ]
                self.assertEqual(
                    preview,
                    [(n, "available") for n in ("软木", "纤维", "斑红菇", "红果")],
                )

    def test_unknown_occupied_orchard_card_preserves_unknown_even_for_visible_softwood(
        self,
    ):
        frame = self.images["hardwood-source"].copy()
        ImageDraw.Draw(frame).rectangle((894, 332, 1054, 482), fill=(220, 220, 220))
        self.assertIsNone(
            inspect_output(self.fac, frame, "硬木", self.images["hardwood-detail"])
        )
        self.assertIsNone(inspect_output(self.fac, frame, "软木"))

    def test_named_bag_hardwood_inserted_in_orchard_does_not_match_softwood(self):
        # Ground truth is the separately named bag item. The original orchard
        # contained softwood; we have no real pending hardwood station capture.
        frame = self.images["hardwood-source"].copy()
        bag = ROOT / "data/calibration/bag/031.png"
        with Image.open(bag) as photo:
            sprite = photo.crop((228, 33, 351, 139)).resize(
                (160, 138), Image.Resampling.LANCZOS
            )
        frame.paste(sprite, (1899, 338))
        self.assertIs(
            inspect_output(self.fac, frame, "硬木", self.images["hardwood-detail"]),
            True,
        )
        self.assertIs(inspect_output(self.fac, frame, "软木"), False)

    def test_unknown_wrapped_preview_name_cannot_be_identified_by_its_second_line(self):
        frame = self.images["station-source"].convert("L")
        incomplete = Mock()
        incomplete.words.return_value = [("波蛋", 141, 152, 45, 30)]
        self.assertIsNone(whole_name(incomplete, frame, 682, 1122))
        incomplete.fields.assert_not_called()

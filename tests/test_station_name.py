import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from merchant.facility import Facility, StationUnreadable, source_key
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader, ROOT


class StationTitleReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def setUp(self):
        self.facility = Facility(Mock(), self.reader, Mock())

    def frame(self, name):
        path = ROOT / "data/calibration" / (name + ".png")
        if not path.exists():
            self.skipTest(f"缺少实拍 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_upgrade_capacity_never_becomes_a_station_number(self):
        for file, expected in [
            ("hardwood-source", "林果园"),
            ("mine", "镜铁矿场"),
            ("station-source", "投食点"),
            ("station-preview-bottom", "投食点"),
        ]:
            frame = self.frame(file)
            for width in (2560, 1920, 1280, 960):
                with self.subTest(file=file, width=width):
                    shown = frame.resize((width, width * 9 // 16)).resize(frame.size)
                    self.assertEqual(
                        self.facility.station_name(shown, "gather"), expected
                    )
            # Corrupt every capacity counter; the actual displayed facility name is intact.
            ImageDraw.Draw(frame).rectangle((74, 373, 400, 602), fill="black")
            self.assertEqual(self.facility.station_name(frame, "gather"), expected)

    def test_material_source_must_agree_with_visible_heading(self):
        mine = self.frame("mine")
        self.facility.last_source_detail = ("镜铁矿", None, "家园一镜铁矿场", ())
        self.assertEqual(self.facility.station_name(mine, "gather"), "镜铁矿场")
        self.facility.last_source_detail = ("完整的兽皮", None, "家园一投食点", ())
        self.assertIsNone(self.facility.station_name(mine, "gather"))

    def test_hardwood_opens_named_orchard_not_its_lumber_camp_upgrade(self):
        source = self.frame("hardwood-source")
        detail = self.frame("hardwood-detail")
        self.facility.last_source_detail = (
            "硬木",
            detail,
            "9家园一林果园",
            ("9家园一林果园", "9区域采集"),
        )
        self.assertEqual(self.facility.station_name(source, "gather"), "林果园")
        self.facility.last_source_detail = ("硬木", detail, "家园一伐木场", ())
        self.assertIsNone(self.facility.station_name(source, "gather"))

    def test_real_open_source_and_initial_station_check_in_four_client_sizes(self):
        fac = self.facility
        fac.nav = Navigation(fac.game, self.reader, fac)
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):

                def screen(name):
                    image = self.frame("hardwood-" + name)
                    return image.resize((width, width * 9 // 16)).resize(image.size)

                shown = screen("recipe")
                detail, source = screen("detail"), screen("source")
                clicks = []

                def clicked(x, y):
                    nonlocal shown
                    self.assertIn((x, y), ((1732, 482), (1908, 786)))
                    clicks.append((x, y))
                    shown = detail if x == 1732 else source

                fac.game.click.side_effect = clicked
                fac.game.frame.side_effect = lambda: shown
                area = set()
                self.assertEqual(
                    fac.open_source(1732, 482, "硬木", stay=True, area_items=area),
                    "硬木",
                )
                self.assertEqual(area, {"硬木"})
                self.assertEqual(source_key(fac.last_source_detail[2]), "家园林果园")
                self.assertEqual(fac.station_name(shown, "gather"), "林果园")
                # The actual six items do not include hardwood. Keeping the
                # real scroll stationary deliberately leaves the roster unknown.
                with self.assertRaisesRegex(StationUnreadable, "没有硬木"):
                    fac.take_station_output(shown, "硬木", "gather")
                self.assertEqual(clicks, [(1732, 482), (1908, 786)])
                fac.ledger.begin.assert_not_called()
                if width == 2560:
                    shown = screen("recipe")
                    clicks.clear()
                    fac.ledger.pending.return_value = None

                    # Stop at the actual field handoff. No field action or
                    # receipt is simulated beyond the station under test.
                    class ReachedField(Exception):
                        pass

                    def field_handoff(entry):
                        self.assertEqual(
                            (entry.item, entry.target, entry.missing),
                            ("硬木", 219, 115),
                        )
                        raise ReachedField

                    with self.assertRaises(ReachedField):
                        fac.supply_to_target(
                            dict(item="硬木", have=104, want=219, center=1732, y=482),
                            1,
                            gather=field_handoff,
                        )
                    self.assertEqual(clicks, [(1732, 482), (1908, 786)])
                    fac.ledger.begin.assert_not_called()

    def test_transient_title_is_read_again_before_use_and_persistent_blank_can_fall_back(
        self,
    ):
        fac = self.facility
        fac.nav = Navigation(fac.game, self.reader, fac)
        source = self.frame("hardwood-source")
        blank = source.copy()
        ImageDraw.Draw(blank).rectangle((123, 221, 610, 280), fill="black")
        detail = self.frame("hardwood-detail")
        fac.last_source_detail = (
            "硬木",
            detail,
            "家园一林果园",
            ("家园一林果园", "区域采集"),
        )
        fac.game.frame.side_effect = [blank, source]
        with patch.object(
            fac,
            "check_station_material",
            side_effect=StationUnreadable("已核对实名清单"),
        ) as check:
            with self.assertRaisesRegex(StationUnreadable, "已核对实名清单"):
                fac.take_station_output(blank, "硬木", "gather")
            check.assert_called_once_with(source, "硬木", "林果园")
        with (
            TemporaryDirectory() as folder,
            patch("merchant.facility.ROOT", Path(folder)),
        ):
            (Path(folder) / "data").mkdir()
            fac.game.frame.side_effect = [blank, blank]
            with self.assertRaisesRegex(StationUnreadable, "家园一林果园"):
                fac.take_station_output(blank, "硬木", "gather")
            self.assertTrue(
                (Path(folder) / "data/last_station_unreadable.png").is_file()
            )
        fac.game.click.assert_not_called()
        fac.ledger.begin.assert_not_called()

    def test_missing_heading_section_or_unrelated_scene_stays_unidentified(self):
        for box in ((123, 221, 610, 280), (132, 319, 467, 370)):
            frame = self.frame("mine")
            ImageDraw.Draw(frame).rectangle(box, fill="black")
            self.assertIsNone(self.facility.station_name(frame, "gather"))
        self.assertIsNone(self.facility.station_name(self.frame("backmine"), "gather"))

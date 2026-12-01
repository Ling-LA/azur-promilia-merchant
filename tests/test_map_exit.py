import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class MapExitReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        for key, name in (
            ("free", "field-map-exit-live"),
            ("world", "world"),
            ("detail", "near-target-row"),
            ("overlap", "near-target-selected"),
        ):
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.is_file():
                raise unittest.SkipTest(f"缺少实拍 {name}")
            with Image.open(path) as image:
                setattr(cls, key, image.convert("RGB"))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)

    def test_delayed_esc_reaches_world_without_clicking_close(self):
        self.game.frame.side_effect = [self.free, self.free, self.free, self.world]
        self.assertIs(self.nav.go("world"), self.world)
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()

    def test_native_1024_capture_recognises_the_free_map_and_closes_it(self):
        path = ROOT / "data/calibration/field-map-exit-live.jpg"
        if not path.is_file():
            self.skipTest("缺少现场1024地图实拍")
        with Image.open(path) as image:
            frame = normalize_frame(image)
        self.assertEqual(self.nav.scene(frame), "map")
        self.game.frame.side_effect = [frame] * 4 + [self.world]
        self.assertIs(self.nav.go("world"), self.world)
        self.game.click.assert_called_once_with(2491, 60)

    def test_stable_free_map_closes_once_even_if_first_post_click_frame_is_old(self):
        self.game.frame.side_effect = [self.free] * 5 + [self.world]
        self.assertIs(self.nav.go("world"), self.world)
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_called_once_with(2491, 60)

    def test_late_detail_then_overlap_close_before_the_free_map_button(self):
        self.game.frame.side_effect = [
            self.free,
            self.detail,
            self.detail,
            self.overlap,
            self.overlap,
            *[self.free] * 5,
            self.world,
        ]
        self.assertIs(self.nav.go("world"), self.world)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.1)] * 4)
        self.game.click.assert_called_once_with(2491, 60)

    def test_interrupted_button_observations_need_three_new_frames_within_two_pixels(
        self,
    ):
        self.game.frame.side_effect = [self.free] * 7 + [self.world]
        with patch(
            "merchant.navigation.map_close_button",
            side_effect=[
                (2491, 60),
                (2491, 60),
                None,
                (2491, 60),
                (2492, 59),
                (2490, 60),
            ],
        ) as detect:
            self.assertIs(self.nav.go("world"), self.world)
            self.assertEqual(detect.call_count, 6)
        self.game.click.assert_called_once_with(2490, 60)

    def test_reaching_the_free_map_from_detail_does_not_close_the_map(self):
        self.game.frame.side_effect = [self.detail, self.free, self.free]
        self.assertIs(self.nav.go("map"), self.free)
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()

    def test_covered_close_glyph_and_failed_close_never_repeat_input(self):
        covered = self.free.copy()
        covered.paste((50, 50, 50), (2430, 5, 2550, 130))
        self.game.frame.return_value = covered
        with self.assertRaisesRegex(SceneUnavailable, "未能连续确认"):
            self.nav.go("world")
        self.game.click.assert_not_called()
        self.game.reset_mock()
        self.game.frame.return_value = self.free
        with self.assertRaisesRegex(SceneUnavailable, "已点一次"):
            self.nav.go("world")
        self.game.click.assert_called_once_with(2491, 60)
        self.game.hold.assert_called_once_with("ESC", 0.10)

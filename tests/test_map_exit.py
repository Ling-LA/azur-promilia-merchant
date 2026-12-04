import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from merchant.map_place import empty_terrain_point
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class MapExitLoading(unittest.TestCase):
    def test_waypoint_return_finds_flat_ground_between_sample_grid_positions(self):
        texture = np.empty((1440, 2560), dtype=np.uint8)
        texture[:, ::2] = 20
        texture[:, 1::2] = 225
        first = Image.fromarray(texture).convert("RGB")
        first.paste((90, 120, 75), (618, 810, 690, 890))
        second = first.copy()
        second.paste("white", (618, 810, 634, 890))
        x, y = empty_terrain_point(first, second)
        self.assertTrue(634 + 26 <= x < 690 - 26)
        self.assertTrue(810 + 26 <= y < 890 - 26)
        self.assertIsNone(empty_terrain_point(first, Image.new("RGB", first.size)))

    def test_background_waypoint_details_closes_using_terrain_in_both_frames(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        first = Image.new("RGB", (2560, 1440), "teal")
        second = first.copy()
        second.paste("white", (748, 450, 770, 466))
        nav.g.frame.side_effect = [first, second]
        nav.scene.return_value = "waypoint_details"
        Navigation.close_map_details(nav, "waypoint_details")
        point = empty_terrain_point(first, second)
        self.assertNotEqual(point, (756, 455))
        nav.click.assert_called_once_with(*point)
        nav.press.assert_not_called()
        nav.wait.assert_called_once_with({"map", "map_overlap", "world"})

    def test_buildings_uses_the_curved_return_arrow_on_two_matching_frames(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        nav.scene.return_value = "buildings"
        nav.item_receipt.return_value = False
        with (patch("merchant.navigation.buildings_back_button", return_value=(2492, 60)) as arrow,
              patch("merchant.navigation.top_right_close_button") as close):
            Navigation.close_home_panel(nav, "buildings")
        self.assertEqual(arrow.call_count, 2)
        close.assert_not_called()
        nav.click.assert_called_once_with(2492, 60)

    def test_background_world_opens_menu_by_its_visible_spiral(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        nav.scene.side_effect = ["world", "world", "menu"]
        with patch("merchant.navigation.world_menu_button", return_value=(67, 63)):
            Navigation.go(nav, "menu")
        nav.click.assert_called_once_with(67, 63)
        nav.press.assert_not_called()

    def test_background_overlap_closes_on_verified_x_and_accepts_world(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        nav.scene.side_effect = ["map_overlap"] * 4 + ["world"]
        nav.leave_map_layer.side_effect = lambda scene: Navigation.leave_map_layer(nav, scene)
        with patch("merchant.navigation.top_right_close_button", return_value=(2491, 60)):
            result = Navigation.go(nav, "world")
        self.assertIs(result, nav.g.frame.return_value)
        nav.click.assert_called_once_with(2491, 60)
        nav.press.assert_not_called()

    def test_background_world_uses_two_confirmed_minimap_rims(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        nav.scene.side_effect = ["world", "world", "map"]
        with (patch("merchant.navigation.world_minimap_button", side_effect=[(193, 161), (194, 162)]),
              patch("merchant.navigation.map_layers_ready", return_value=True)):
            Navigation.go(nav, "map")
        nav.click.assert_called_once_with(194, 162)
        nav.press.assert_not_called()

    def test_background_world_does_not_click_if_an_overlay_replaces_the_minimap(self):
        nav = Mock()
        nav.g.uses_background_touch = True
        nav.scene.side_effect = ["world", "menu"]
        with patch("merchant.navigation.world_minimap_button", return_value=(193, 161)):
            with self.assertRaisesRegex(SceneUnavailable, "小地图"):
                Navigation.go(nav, "map")
        nav.click.assert_not_called()

    def test_long_transition_while_exiting_never_repeats_an_input(self):
        nav = Mock()
        for after_click in (False, True):
            with self.subTest(after_click=after_click):
                nav.reset_mock()
                nav.scene.side_effect = (["map"] * 3 if after_click else []) + ["unknown"] * 20 + ["world"]
                with patch("merchant.navigation.map_close_button", return_value=(2491, 60)):
                    _, scene = Navigation.leave_map_layer(nav, "map")
                self.assertEqual(scene, "world")
                nav.press.assert_called_once_with("ESC")
                self.assertEqual(nav.click.call_count, int(after_click))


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

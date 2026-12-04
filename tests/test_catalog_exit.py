import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.field import Field
from merchant.map_close import catalog_entry_button, top_right_close_button
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.vision import ROOT


class CatalogueReturn(unittest.TestCase):
    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, Mock())
        self.nav.scene = lambda frame: frame

    def test_recover_catalog_from_overlap_with_settling_map_and_ignored_first_click(self):
        frames = ["map", "map_overlap", "unknown"] + ["map"] * 7 + ["catalog"]
        self.game.frame.side_effect = frames
        point = (2469, 953)
        with patch("merchant.navigation.catalog_entry_button", return_value=point):
            self.assertEqual(self.nav.go("catalog"), "catalog")
        self.assertEqual(self.game.click.call_args_list, [call(*point), call(*point)])
        self.game.hold.assert_not_called()

    def test_catalog_entry_disappears_while_resource_details_open(self):
        frames = ["map", "resource_details", "resource_details", "map", "map", "map", "catalog"]
        self.game.frame.side_effect = frames
        point = (2469, 953)
        with patch("merchant.navigation.catalog_entry_button", return_value=point):
            self.assertEqual(self.nav.go("catalog"), "catalog")
        self.game.click.assert_called_once_with(*point)
        self.game.hold.assert_called_once_with("ESC", 0.10)

    def test_missing_entry_on_recognized_map_never_clicks_the_canvas(self):
        self.game.frame.return_value = "map"
        with (
            patch("merchant.navigation.catalog_entry_button", return_value=None),
            patch("merchant.navigation.time.monotonic", side_effect=[0, 1, 2, 13]),
            self.assertRaisesRegex(SceneUnavailable, "0 次"),
        ):
            self.nav.go("catalog")
        self.game.click.assert_not_called()

    def test_real_entry_visible_on_map_and_hidden_behind_editor(self):
        path = ROOT / "data/calibration/map.png"
        if not path.is_file():
            self.skipTest("缺少地图校准帧")
        with Image.open(path) as im, Image.open(ROOT / "tests/fixtures/map-pin-editor-open.jpg") as editor:
            for width in (960, 1280, 1920, 2560):
                size = (width, width * 9 // 16)
                self.assertEqual(catalog_entry_button(im.resize(size).resize((2560, 1440))), (2469, 953))
                self.assertIsNone(catalog_entry_button(editor.resize(size).resize((2560, 1440))))

    def test_transfer_then_m_can_restore_catalogue_without_clicking_its_entry(self):
        self.game.frame.side_effect = ["world", "catalog", "catalog"]
        self.assertEqual(self.nav.go("catalog"), "catalog")
        self.game.hold.assert_called_once_with("M", 0.10)
        self.game.click.assert_not_called()

    def test_stale_catalog_after_esc_can_close_and_resume_in_world(self):
        self.game.frame.side_effect = ["catalog"] * 5 + ["world"]
        with patch(
            "merchant.navigation.top_right_close_button", return_value=(2491, 60)
        ):
            self.assertEqual(self.nav.go("world"), "world")
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_called_once_with(2491, 60)

    def test_delayed_return_does_not_click_world_or_reopen_catalogue(self):
        self.game.frame.side_effect = [
            "catalog",
            *(["unknown"] * 14),
            "catalog",
            "world",
        ]
        with patch(
            "merchant.navigation.top_right_close_button", return_value=(2491, 60)
        ):
            self.assertEqual(self.nav.go("world"), "world")
        self.game.click.assert_not_called()

    def test_catalogue_can_return_to_map_and_then_world(self):
        self.game.frame.side_effect = ["catalog", "map", "map", "world"]
        self.assertEqual(self.nav.go("world"), "world")
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)] * 2)
        self.game.click.assert_not_called()

    def test_m_restores_catalogue_then_free_map_after_closing_to_hud(self):
        self.game.frame.side_effect = [
            "world",
            "catalog",
            "catalog",
            "world",
            "world",
            "map",
            "map",
        ]
        with patch("merchant.navigation.map_layers_ready", return_value=True):
            self.assertEqual(self.nav.go("map"), "map")
        self.assertEqual(
            self.game.hold.call_args_list,
            [call("M", 0.10), call("ESC", 0.10), call("M", 0.10)],
        )

    def test_persistent_catalogue_with_hidden_or_unresponsive_close_is_bounded(self):
        self.game.frame.return_value = "catalog"
        for point, clicks in ((None, 0), ((2491, 60), 1)):
            with (
                self.subTest(point=point),
                patch("merchant.navigation.top_right_close_button", return_value=point),
            ):
                self.game.reset_mock()
                with self.assertRaisesRegex(SceneUnavailable, "采集图鉴"):
                    self.nav.go("world")
                self.game.hold.assert_called_once_with("ESC", 0.10)
                self.assertEqual(self.game.click.call_count, clicks)

    def test_close_glyph_on_actual_tracked_and_untracked_catalogue(self):
        for name in ("catalog_tracked", "catalog"):
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.is_file():
                self.skipTest("本机没有图鉴原图")
            with self.subTest(name=name), Image.open(path) as image:
                frame = image.convert("RGB")
                self.assertEqual(top_right_close_button(frame), (2491, 60))
                frame.paste((60, 60, 60), (2430, 5, 2550, 130))
                self.assertIsNone(top_right_close_button(frame))

    def test_post_transfer_tracking_reads_existing_stock_then_leaves_through_map(self):
        frames = []
        for name in ("world", "catalog_tracked", "field-map-exit-live"):
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.is_file():
                self.skipTest("本机没有传送后导航回放所需的画面")
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        world, catalog, free_map = frames
        ocr = OCR()
        self.addCleanup(ocr.close)
        nav = Navigation(self.game, Reader(ocr))
        self.game.frame.side_effect = [world, *[catalog] * 7, free_map, free_map, world]
        sprite, owned = Field(nav, None).tracking("月麻")
        self.assertIsNotNone(sprite)
        self.assertEqual(owned, 1)
        self.assertEqual(
            self.game.hold.call_args_list,
            [call("M", 0.10), call("ESC", 0.10), call("ESC", 0.10)],
        )
        self.game.click.assert_called_once_with(2491, 60)

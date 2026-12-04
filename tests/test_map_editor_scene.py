import unittest
from itertools import count
from unittest.mock import Mock, call, patch

from PIL import Image, ImageDraw

from merchant.navigation import MAP_EDITOR_TEXT, Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class MapPinEditorReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        with Image.open(ROOT / "tests/fixtures/map-pin-editor-open.jpg") as im:
            cls.original = im.convert("RGB")

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)

    def sample(self, filename):
        path = ROOT / "data/calibration" / filename
        if not path.exists():
            self.skipTest(f"缺少地图对照样本 {filename}")
        with Image.open(path) as im:
            return normalize_frame(im.convert("RGB"))

    def test_editor_caption_and_controls_at_four_client_sizes(self):
        for width in (2560, 1920, 1280, 960):
            frame = normalize_frame(self.original.resize((width, width * 9 // 16)))
            with self.subTest(width=width):
                self.assertEqual(self.nav.scene(frame), "map_pin_editor")
                # Hide the stock of saved pins, icon selection and the name
                # placeholder, as if the player had edited that field.
                draw = ImageDraw.Draw(frame)
                draw.rectangle((1926, 140, 2540, 540), fill="gray")
                draw.rectangle(MAP_EDITOR_TEXT["editor_name_prompt"], fill="white")
                self.assertEqual(self.nav.scene(frame), "map_pin_editor")

    def test_editor_closes_once_with_escape_and_observes_the_free_map(self):
        editor = normalize_frame(self.original)
        free = self.sample("map-pin-editor-live.png")
        self.assertEqual(self.nav.scene(free), "map")
        self.game.frame.side_effect = [editor, editor, free, free]
        self.assertIs(self.nav.go("map"), free)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)])
        self.game.click.assert_not_called()

    def test_persistent_editor_tries_the_map_key_once_without_clicking_editor(self):
        self.game.frame.return_value = normalize_frame(self.original)
        with patch("merchant.navigation.time.monotonic", side_effect=count(0, 1)):
            with self.assertRaises(SceneUnavailable):
                self.nav.go("map")
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10), call("M", 0.10)])
        self.game.click.assert_not_called()

    def test_map_toggle_can_return_a_stuck_editor_to_the_world(self):
        editor = normalize_frame(self.original)
        world = self.sample("world.png")
        self.game.frame.side_effect = lambda: world if self.game.hold.call_count == 2 else editor
        self.assertIs(self.nav.go("world"), world)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10), call("M", 0.10)])
        self.game.click.assert_not_called()

    def test_opening_map_from_world_can_reveal_a_previous_editor(self):
        editor = normalize_frame(self.original)
        free = self.sample("map-pin-editor-live.png")
        stage = [self.sample("world.png"), editor, free]
        self.game.frame.side_effect = lambda: stage[self.game.hold.call_count]
        self.assertIs(self.nav.go("map"), free)
        self.assertEqual(
            self.game.hold.call_args_list, [call("M", 0.10), call("ESC", 0.10)]
        )
        self.game.click.assert_not_called()

    def test_missing_title_map_context_or_both_create_buttons_stays_unconfirmed(self):
        for group in (
            ("editor_title",),
            ("editor_map_heading",),
            ("editor_create_track", "editor_create"),
        ):
            frame = normalize_frame(self.original)
            draw = ImageDraw.Draw(frame)
            for key in group:
                x, y, r, b = MAP_EDITOR_TEXT[key]
                draw.rectangle((x - 8, y - 8, r + 8, b + 8), fill="gray")
            with self.subTest(removed=group):
                self.assertFalse(self.nav.map_pin_editor(frame))
                self.game.frame.return_value = frame
                with self.assertRaises(SceneUnavailable):
                    self.nav.go("map")
                self.game.hold.assert_not_called()
                self.game.click.assert_not_called()

    def test_free_maps_waypoint_and_resource_details_are_not_the_editor(self):
        for file in (
            "map.png",
            "map-pin-editor-live.png",
            "map-overlap-feeding.png",
            "map-route-231157/011-waypoint_details.jpg",
            "map-route-231157/007-resource_details.jpg",
            "hub.png",
            "world.png",
        ):
            with self.subTest(file=file):
                self.assertFalse(self.nav.map_pin_editor(self.sample(file)))

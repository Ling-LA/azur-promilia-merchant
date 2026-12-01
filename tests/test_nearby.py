import math
import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.field import Sprite
from merchant.navigation import Navigation, SceneUnavailable, map_layers_ready
from merchant.nearby import map_player, nearby_resources
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class NearbyResourceReplay(unittest.TestCase):
    def captured(self, name):
        path = ROOT / "data/calibration/map-route-231157" / name
        if not path.exists():
            self.skipTest(f"缺少实机地图留档 {name}")
        with Image.open(path) as frame:
            return frame.convert("RGB")

    def frame(self, name):
        path = ROOT / "data/calibration" / f"{name}.png"
        if not path.exists():
            self.skipTest(f"缺少地图校准样本 {name}")
        with Image.open(path) as f:
            return f.convert("RGB")

    def test_verified_nearest_flax_pin_at_all_supported_sizes(self):
        raw = self.frame("near-target-map")
        flax = Sprite(self.frame("catalog_tracked"))
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                frame = normalize_frame(raw.resize((width, width * 9 // 16)))
                self.assertLess(math.dist(map_player(frame), (1280, 720)), 4)
                points = nearby_resources(frame, flax)
                self.assertGreaterEqual(len(points), 15)
                self.assertLess(math.dist((points[0].x, points[0].y), (1371, 623)), 4)
                self.assertLess(abs(points[0].distance_px - 134), 3)
                self.assertEqual(
                    points, sorted(points, key=lambda point: point.distance_px)
                )

    def test_panning_moves_player_and_target_together(self):
        sprite = Sprite(self.frame("catalog_tracked"))
        before = self.frame("near-target-map")
        after = self.frame("near-target-selected")
        a, b = nearby_resources(before, sprite)[0], nearby_resources(after, sprite)[0]
        self.assertLess(math.dist(map_player(after), (1189, 823)), 3)
        self.assertLess(math.dist((b.x, b.y), (1279, 726)), 4)
        self.assertLess(abs(a.distance_px - b.distance_px), 4)
        self.assertLess(math.dist((b.x - a.x, b.y - a.y), (-91, 103)), 3)

    def test_screen_centre_would_pick_a_farther_resource(self):
        frame = self.frame("soak-unknown-after-map")
        sprite = Sprite(self.frame("catalog_tracked"))
        self.assertLess(math.dist(map_player(frame), (1041, 843)), 4)
        points = nearby_resources(frame, sprite)
        centre_choice = min(points, key=lambda p: math.hypot(p.x - 1280, p.y - 720))
        self.assertLess(math.dist((points[0].x, points[0].y), (1045, 538)), 4)
        self.assertGreater(centre_choice.distance_px - points[0].distance_px, 100)

    def test_menu_thumbnails_and_water_are_not_resource_pins(self):
        frame = self.frame("near-target-selected")
        # On this live frame the popup contains two actual flax portraits.
        sprite = Mock()
        sprite.matches.return_value = [
            (0, 1561, 756),
            (0, 1561, 832),
            (15, 1153, 1088),
            (41, 1279, 726),
        ]
        self.assertEqual(
            [(p.x, p.y) for p in nearby_resources(frame, sprite)], [(1279, 726)]
        )
        self.assertFalse(nearby_resources(frame, Sprite(self.frame("catalog"))))

    def test_missing_or_duplicate_player_does_not_guess_a_centre(self):
        missing = self.frame("waypoint-map")
        ambiguous = self.frame("near-target-map")
        ambiguous.paste(ambiguous.crop((1220, 658, 1340, 782)), (750, 942))
        sprite = Mock()
        for frame in (missing, ambiguous):
            self.assertIsNone(map_player(frame))
            self.assertEqual(nearby_resources(frame, sprite), [])
        sprite.matches.assert_not_called()

    def test_player_arrow_rotates_and_can_overlap_a_waypoint(self):
        for name, centre in [
            ("map-result", (1280, 720)),
            ("map_tracked", (1280, 720)),
            ("travel-map", (1280, 720)),
            ("travel-zoom", (1274, 722)),
        ]:
            with self.subTest(name=name):
                self.assertLess(math.dist(map_player(self.frame(name)), centre), 4)

    def test_gold_pointer_on_map_rail_is_not_the_player_location(self):
        for filename, expected in (
            ("005-map.jpg", (2460, 244)),
            ("016-map.jpg", (2460, 228)),
        ):
            with self.subTest(frame=filename):
                frame = self.captured(filename)
                self.assertIsNone(map_player(frame))
                self.assertLess(
                    math.dist(map_player(frame, edge_pointer=True), expected), 3
                )
                self.assertEqual(nearby_resources(frame, Mock()), [])
                x, y = expected
                arrow = frame.crop((x - 26, y - 26, x + 27, y + 27))
                frame.paste((57, 72, 63), (x - 60, y - 60, x + 61, y + 61))
                frame.paste(arrow, (x - 26, y - 26))
                self.assertIsNone(map_player(frame))
                self.assertIsNone(map_player(frame, edge_pointer=True))
        actual = self.captured("042-map.jpg")
        self.assertLess(math.dist(map_player(actual), (1280, 719)), 3)
        self.assertIsNone(map_player(actual, edge_pointer=True))

    def test_live_teleport_reads_drawn_player_and_resource_markers_after_fade(self):
        game = Mock()
        ocr = OCR()
        self.addCleanup(ocr.close)
        nav = Navigation(game, Reader(ocr))
        sprite = Sprite(self.captured("041-catalog.jpg"))
        for dark_name, bright_name in (
            ("017-map.jpg", "014-map.jpg"),
            ("044-map.jpg", "042-map.jpg"),
        ):
            with self.subTest(dark=dark_name):
                dark, bright = self.captured(dark_name), self.captured(bright_name)
                self.assertEqual(nav.scene(dark), "map")
                self.assertFalse(map_layers_ready(dark))
                self.assertTrue(map_layers_ready(bright))
                game.frame.side_effect = [dark, dark, bright]
                reached = nav.go("map")
                self.assertIs(reached, bright)
                self.assertLess(math.dist(map_player(reached), (1280, 720)), 3)
                self.assertGreaterEqual(len(nearby_resources(reached, sprite)), 3)
        game.click.assert_not_called()
        game.hold.assert_not_called()
        game.frame.side_effect = None
        game.frame.return_value = dark
        with self.assertRaisesRegex(SceneUnavailable, "过渡"):
            nav.go("map")
        game.click.assert_not_called()
        game.hold.assert_not_called()


if __name__ == "__main__":
    unittest.main()

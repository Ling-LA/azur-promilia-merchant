import unittest
from pathlib import Path

from PIL import Image, ImageChops

from merchant.field import Marker
from merchant.world_motion import marker_displacement


class MarkerDisplacementReplay(unittest.TestCase):
    def capture(self, name):
        path = Path(__file__).parents[1] / "data" / "calibration" / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少地图标记采集回放 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def forest(self):
        path = Path(__file__).parent / "fixtures" / "enemy-bearings-forest.webp"
        with Image.open(path) as image:
            return image.convert("RGB").resize((1280, 720))

    def test_two_adjacent_flax_nodes_change_at_unreadable_range(self):
        distance = marker_displacement(
            self.capture("field-chain-before-2"),
            self.capture("field-chain-after-2"),
            Marker(1328, 849, 2),
            Marker(1144, 835, None),
        )
        self.assertIsNotNone(distance)
        self.assertGreater(distance, 165)
        self.assertLess(distance, 200)

    def test_another_confirmed_flax_handoff_increases_range_only_one_metre(self):
        distance = marker_displacement(
            self.capture("field-series-before-2"),
            self.capture("field-series-after-2"),
            Marker(1192, 811, 3),
            Marker(1086, 721, 4),
        )
        self.assertIsNotNone(distance)
        self.assertGreater(distance, 125)
        self.assertLess(distance, 150)

    def test_large_real_camera_turn_does_not_identify_a_different_43m_node(self):
        self.assertIsNone(
            marker_displacement(
                self.capture("world-right"),
                self.capture("world-center"),
                Marker(2090, 613, 43),
                Marker(1300, 533, 43),
            )
        )

    def test_persistent_badge_follows_background_through_camera_jolt(self):
        before = self.forest()
        after = ImageChops.offset(before, 46, -14)
        distance = marker_displacement(
            before, after, Marker(606, 422, 3), Marker(652, 408, 3)
        )
        self.assertIsNotNone(distance)
        self.assertLess(distance, 4)

    def test_moving_foreground_and_fade_cannot_move_stationary_badge(self):
        before = self.forest()
        after = before.copy()
        after.paste(
            ImageChops.offset(before.crop((475, 275, 800, 630)), 65, 0), (475, 275)
        )
        old = Marker(610, 410, 4)
        distance = marker_displacement(before, after, old, old)
        self.assertIsNotNone(distance)
        self.assertLess(distance, 4)
        self.assertIsNone(
            marker_displacement(before, Image.new("RGB", before.size), old, old)
        )

    def test_single_patch_of_visible_terrain_is_not_a_camera_reference(self):
        forest = self.forest()
        limited = Image.new("RGB", forest.size)
        limited.paste(forest.crop((85, 235, 425, 600)), (85, 235))
        self.assertIsNone(
            marker_displacement(
                limited, limited, Marker(600, 420, 3), Marker(520, 450, 4)
            )
        )


if __name__ == "__main__":
    unittest.main()

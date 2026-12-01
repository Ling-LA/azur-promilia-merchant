from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from merchant.enemy_indicators import enemy_directions


FIXTURES = Path(__file__).parent / "fixtures"
CALIBRATION = FIXTURES.parents[1] / "data" / "calibration"


class EnemyBearingReplay(unittest.TestCase):
    def frame(self, label):
        with Image.open(FIXTURES / f"enemy-bearings-{label}.webp") as image:
            return image.convert("RGB")

    def assert_bearings(self, frame, expected):
        observed = sorted(enemy_directions(frame))
        self.assertEqual(len(observed), len(expected))
        for (x, y), (u, v) in zip(observed, sorted(expected)):
            self.assertAlmostEqual(x * x + y * y, 1.0, places=5)
            self.assertGreater(x * u + y * v, 0.99)

    def test_flying_player_request_plus_independent_actual_encounters(self):
        for label, expected in (
            ("flight", ((-0.28, 0.96), (0.07, 0.998), (0.51, 0.86))),
            ("field", ((-0.51, 0.86), (-0.02, 1.0), (0.49, 0.87))),
            ("forest", ((0.06, 0.998),)),
        ):
            frame = self.frame(label)
            for width in (2560, 1920, 1280, 960):
                with self.subTest(label=label, width=width):
                    self.assert_bearings(
                        frame.resize((width, width * 9 // 16)), expected
                    )

    def test_single_pair_rotates_with_its_star_at_other_screen_edges(self):
        # Isolate one unmarked real HUD sprite. Preserve both dots and the
        # asymmetric tail as it rotates through the four quadrants.
        tile = self.frame("flight").crop((667, 547, 721, 601))
        for rotation, position, direction in (
            (0, (650, 565), (0.07, 0.998)),
            (90, (1070, 315), (0.998, -0.07)),
            (180, (605, 100), (-0.07, -0.998)),
            (270, (150, 337), (-0.998, 0.07)),
        ):
            with self.subTest(rotation=rotation):
                frame = Image.new("RGB", (1280, 720), (110, 120, 130))
                frame.paste(tile.rotate(rotation), position)
                self.assert_bearings(frame, [direction])

    def test_single_star_or_one_dot_cannot_identify_an_enemy(self):
        source = self.frame("flight")
        tile = source.crop((667, 547, 721, 601))
        for dots in ((9, 28), (39, 26)):
            with self.subTest(removed=dots):
                masked = tile.copy()
                x, y = dots
                ImageDraw.Draw(masked).rectangle(
                    (x - 3, y - 3, x + 3, y + 3), fill=(142, 152, 173)
                )
                frame = Image.new("RGB", (1280, 720), (110, 120, 130))
                frame.paste(masked, (667, 547))
                self.assertEqual(enemy_directions(frame), ())

    def test_actual_flight_wings_gathering_sparkles_and_station_icons(self):
        for filename in (
            "flight-live.png",
            "flax-bright-wing.png",
            "station-source.png",
            "near-target-row.png",
            "field-series-before-1.png",
        ):
            with self.subTest(filename=filename):
                path = CALIBRATION / filename
                if not path.exists():
                    self.skipTest(f"缺少现场回放 {filename}")
                with Image.open(path) as frame:
                    self.assertEqual(enemy_directions(frame), ())

    def test_f2_shortcut_does_not_pass_as_a_star_in_the_world(self):
        with Image.open(FIXTURES / "enemy-f2-decoration.png") as shortcut:
            for where in ((1840, 0), (2080, 810)):
                frame = Image.new("RGB", (2560, 1440), (118, 145, 149))
                frame.paste(shortcut, where)
                self.assertEqual(enemy_directions(frame), ())

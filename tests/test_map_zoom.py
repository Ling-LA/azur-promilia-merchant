from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from merchant.map_target import mounted_pin_order, zoom_knob
from merchant.nearby import MapResource


class MapZoomSliderTests(unittest.TestCase):
    def frame(self, row=0):
        frame = Image.new("L", (2560, 1440))
        with Image.open(Path(__file__).parent / "fixtures/map-zoom-slider.png") as strips:
            frame.paste(strips.crop((0, row * 19, 480, (row + 1) * 19)), (1040, 1334))
        return frame

    def test_real_pin_across_the_track_and_other_recorded_stops(self):
        for row, expected in enumerate((1279, 1279, 1257, 1235, 1213, 1124)):
            with self.subTest(row=row):
                self.assertEqual(zoom_knob(self.frame(row)), expected)

    def test_simple_bright_streak_with_a_pin_is_not_the_star(self):
        frame = self.frame()
        frame.paste(20, (1250, 1334, 1310, 1353))
        self.assertIsNone(zoom_knob(frame))
        frame.paste(255, (1277, 1334, 1282, 1353))
        self.assertIsNone(zoom_knob(frame))

    def test_two_possible_stars_are_ambiguous(self):
        frame = self.frame()
        frame.paste(frame.crop((1257, 1334, 1302, 1353)), (1357, 1334))
        self.assertIsNone(zoom_knob(frame))

    def test_unknown_and_unmeasured_scales_preserve_point_order(self):
        blank = Image.new("L", (2560, 1440), 220)
        self.assertIsNone(zoom_knob(blank))
        pins = [MapResource(1451, 534, 251.9), MapResource(1061, 522, 294.6)]
        with patch("merchant.map_target.player_arrow") as pointer:
            for frame in (blank, self.frame(5)):
                self.assertEqual(mounted_pin_order(frame, pins), pins)
            pointer.assert_not_called()

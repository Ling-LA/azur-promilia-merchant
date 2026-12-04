import math
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import Marker
from merchant.map_target import choose_alternative, mounted_pin_order
from merchant.nearby import MapResource, player_arrow
from merchant.vision import ROOT


class MountedPinOrder(unittest.TestCase):
    def map_frame(self, left=0):
        frame = Image.new("RGB", (2560, 1440), (56, 62, 68))
        # Unmodified crops of the arrival at 帝那图姆 and of the measured mounted
        # dash, followed by the original zoom slider. All use normalized client pixels.
        with Image.open(ROOT / "tests/fixtures/mounted-map-arrows.png") as sample:
            frame.paste(sample.crop((left, 0, left + 81, 81)), (1240, 679))
            frame.paste(sample.crop((0, 82, 480, 101)), (1040, 1334))
        return frame

    def test_recorded_arrival_prefers_forward_flax_over_the_closer_side_pin(self):
        frame = self.map_frame()
        # Real same-name pins from map-route-231157/042-map.jpg, read with the
        # verified flax catalogue portrait; their original order is by distance.
        side = MapResource(1451, 534, 251.9)
        forward = MapResource(1061, 522, 294.6)
        self.assertEqual(mounted_pin_order(frame, [side, forward]), [forward, side])

    def test_measured_dash_direction_and_off_axis_real_map_preserve_existing_order(self):
        frame = self.map_frame(100)
        position, (ux, uy) = player_arrow(frame)
        self.assertLess(math.dist(position, (1280, 719)), 3)
        observed = math.atan2(49.9233, -63.8414)
        self.assertLess(abs(math.degrees(math.atan2(uy, ux) - observed)), 0.5)
        off_axis = [MapResource(1181, 562, 185.6), MapResource(1371, 918, 218.8), MapResource(1161, 1064, 364.9)]
        self.assertEqual(mounted_pin_order(frame, off_axis), off_axis)
        # Two near-axis pins in the same band keep the existing priority, and
        # a pin farther than four dashes never jumps ahead of other options.
        far = MapResource(959, 941, 390.3)
        near = MapResource(1216, 741, 67.7)
        next_dash = MapResource(1152, 791, 146.9)
        self.assertEqual(mounted_pin_order(frame, [far, near, next_dash]), [near, next_dash, far])

    def test_missing_arrow_or_uncalibrated_zoom_keeps_all_candidates(self):
        frame = self.map_frame()
        points = [MapResource(1451, 534, 251.9), MapResource(1061, 522, 294.6)]
        with patch("merchant.map_target.zoom_knob", return_value=1124):
            self.assertEqual(mounted_pin_order(frame, points), points)
        frame.paste(frame.crop((1240, 679, 1321, 760)), (900, 440))
        self.assertIsNone(player_arrow(frame))
        self.assertEqual(mounted_pin_order(frame, points), points)

    def test_only_mounted_recovery_changes_the_verified_tracking_attempt(self):
        frame = self.map_frame()
        side, forward = MapResource(1451, 534, 251.9), MapResource(1061, 522, 294.6)
        for enabled, riding, expected in ((False, True, side), (True, False, side), (True, True, forward)):
            with self.subTest(enabled=enabled, riding=riding):
                field = Mock()
                field.nav.go.return_value = frame
                field.flying.return_value = riding
                field.stationary_marker.side_effect = [Marker(450, 700, 55), Marker(1280, 720, 27)]
                with (
                    patch("merchant.map_target.nearby_resources", return_value=[side, forward]),
                    patch("merchant.map_target.pin_action", return_value="追踪") as select,
                ):
                    self.assertTrue(choose_alternative(field, "月麻", Mock(), reason="地形受阻", check_mounted_heading=enabled))
                self.assertEqual(select.call_args.args[-1], expected)
                self.assertEqual(field.flying.call_count, int(enabled))

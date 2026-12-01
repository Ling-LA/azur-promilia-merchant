import unittest
from unittest.mock import Mock

from PIL import ImageChops

from merchant.field import Field, FlightOriginBlocked, Marker
from merchant.window import StopRequested, normalize_frame
from merchant.world_motion import world_motion
from tests.calibration_frames import open_calibration


class RoofFlightReplay(unittest.TestCase):
    def load_roof(self, count):
        self.roof = []
        for index in range(120, 120 + count):
            with open_calibration(f"terrain-live-111523/frame-{index:03}.jpg") as image:
                self.roof.append(normalize_frame(image.convert("RGB")))

    def setUp(self):
        self.f = Field(Mock(), Mock(), Mock())
        self.f.combat = Mock()
        self.f.flying = Mock(return_value=True)
        self.f.has_prompt_key = Mock(return_value=False)
        self.f.select_prompt = Mock(return_value=False)
        self.f.prompt = Mock(return_value=False)
        self.f.candidate_pick = Mock(return_value=None)
        self.f.takeoff = Mock()
        self.f.new_prompt = Mock(return_value=False)
        self.marker = Marker(1245, 681, 153)
        self.f.marker = Mock(return_value=self.marker)
        self.f.g.hold.return_value = False

    def run_escape(self):
        return self.f.clear_flight_origin(
            "硬木", object(), self.roof[0], self.marker, "A", self.f.new_prompt
        )

    def keys(self):
        return [call.args[:2] for call in self.f.g.hold.call_args_list]

    def test_logged_153_metre_hover_has_fixed_terrain_despite_flapping_wings(self):
        self.load_roof(4)
        self.f.flying = Field.flying.__get__(self.f)
        self.assertTrue(all(self.f.flying(frame) for frame in self.roof))
        for a, b in zip(self.roof, self.roof[1:]):
            self.assertEqual(world_motion(a, b).state, "still")
        sequence = iter(self.roof + [self.roof[-1]] * 10)
        self.f.nav.wait.side_effect = lambda *_: (next(sequence), "world")
        self.f.clear_flight_origin = Mock(side_effect=StopRequested("已进入飞行脱困"))
        with self.assertRaisesRegex(StopRequested, "已进入飞行脱困"):
            self.f.approach_node("硬木", object(), 3, True, True)
        self.assertGreaterEqual(self.keys().count(("W", 0.95)), 2)
        self.f.clear_flight_origin.assert_called_once()

    def test_no_response_to_pure_rise_or_short_retreat_marks_origin_only(self):
        self.load_roof(4)
        self.f.nav.wait.side_effect = [(self.roof[i], "world") for i in (1, 2, 3, 3)]
        with self.assertRaises(FlightOriginBlocked):
            self.run_escape()
        self.assertEqual(self.keys(), [("SPACE", 0.85), (("S", "A"), 0.48)])

    def test_rise_after_backing_out_requires_independent_terrain_and_badge_motion(self):
        self.load_roof(3)
        backed = ImageChops.offset(self.roof[2], 24, 8)
        lifted = ImageChops.offset(backed, 0, 32)
        self.f.nav.wait.side_effect = [
            (frame, "world")
            for frame in (self.roof[1], self.roof[2], backed, backed, lifted, lifted)
        ]
        self.f.marker.side_effect = [
            self.marker,
            self.marker,
            Marker(1260, 685, 155),
            Marker(1260, 685, 155),
            Marker(1260, 708, 154),
            Marker(1260, 708, 154),
        ]
        self.assertTrue(self.run_escape())
        self.assertEqual(
            self.keys(), [("SPACE", 0.85), (("S", "A"), 0.48), ("SPACE", 0.95)]
        )

    def test_lost_badge_mount_or_interrupt_never_authorises_retreat(self):
        self.load_roof(2)
        for failure in ("marker", "mount", "interrupt"):
            with self.subTest(failure=failure):
                self.f.g.hold.reset_mock()
                self.f.g.hold.return_value = failure == "interrupt"
                self.f.nav.wait.return_value = self.roof[1], "world"
                self.f.marker.return_value = (
                    None if failure == "marker" else self.marker
                )
                self.f.flying.return_value = failure != "mount"
                self.assertFalse(self.run_escape())
                self.assertEqual(self.keys(), [("SPACE", 0.85)])

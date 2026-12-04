import unittest
from unittest.mock import Mock, patch

from PIL import ImageChops

from merchant.field import BatchCheckpoint, Field, FlightOriginBlocked, Marker, NodeProgress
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

    def test_near_rock_crosses_at_new_height_even_when_ground_marker_shifts_down(self):
        self.load_roof(1)
        lifted = ImageChops.offset(self.roof[0], 2, 30)
        beyond = ImageChops.offset(lifted, 8, 20)
        self.f.nav.wait.side_effect = [(x, "world") for x in (lifted, lifted, beyond, beyond)]
        self.f.marker.side_effect = [
            Marker(1245, 940, 12), Marker(1245, 940, 12),
            Marker(1255, 955, 9), Marker(1255, 955, 9),
        ]
        self.assertTrue(self.f.clear_flight_origin(
            "月麻", object(), self.roof[0], Marker(1245, 810, 11), "A",
            self.f.new_prompt, low_rim=True,
        ))
        self.assertEqual(self.keys(), [("SPACE", 0.85), ("W", 0.40)])

    def vine_replay(self, samples):
        """Each pulse is followed by two stationary world reads."""
        frames, pins = [], []
        motion, walls = {}, {}
        for first, second, wall, flow in samples:
            for pin in (first, second):
                frame = object()
                frames.append((frame, "world"))
                pins.append(pin)
                motion[frame], walls[frame] = flow, wall
        self.f.nav.wait.side_effect = frames
        self.f.marker.side_effect = pins
        with (
            patch("merchant.field.world_motion", side_effect=lambda old, new: Mock(state=motion[new])),
            patch("merchant.field.obstacle_ahead", side_effect=lambda a, b, **kw: Mock(blocked=walls[b])),
        ):
            return self.f.clear_flight_origin(
                "月麻", object(), object(), Marker(1280, 767, 22), "D",
                self.f.new_prompt, vine_cliff=True,
            )

    def test_vine_cliff_keeps_climbing_while_the_rim_is_visible_and_checks_forward_progress(self):
        first = Marker(1279, 863, 21)  # observed 96px drop after the ascent at 22m
        high, beyond = Marker(1276, 935, 22), Marker(1285, 941, 18)
        result = self.vine_replay([
            (first, first, True, "unknown"), (high, high, False, "unknown"),
            (beyond, beyond, False, "unknown"),
        ])
        self.assertEqual(result, beyond)
        self.assertEqual([key for key, _ in self.keys()], ["SPACE", "SPACE", "W"])

    def test_vine_cliff_backs_out_of_a_confirmed_overhang_then_climbs_again(self):
        start, backed = Marker(1280, 767, 22), Marker(1298, 750, 25)
        high, beyond = Marker(1299, 837, 26), Marker(1286, 850, 21)
        result = self.vine_replay([
            (start, start, True, "still"), (backed, backed, True, "changed"),
            (high, high, False, "unknown"), (beyond, beyond, False, "changed"),
        ])
        self.assertEqual(result, beyond)
        self.assertEqual([key for key, _ in self.keys()], ["SPACE", ("S", "D"), "SPACE", "W"])

    def test_vine_cliff_never_advances_into_a_persistent_wall_or_after_inconsistent_badges(self):
        # All five pulses did rise, but none revealed a forward path.
        samples = []
        for i in range(1, 6):
            pin = Marker(1280, 767 + 36 * i, 22)
            samples.append((pin, pin, True, "unknown"))
        self.assertFalse(self.vine_replay(samples))
        self.assertEqual([key for key, _ in self.keys()], ["SPACE"] * 5)
        self.f.g.hold.reset_mock()
        self.assertFalse(self.vine_replay([
            (Marker(1280, 863, 21), Marker(1280, 768, 22), False, "unknown"),
        ]))
        self.assertEqual([key for key, _ in self.keys()], ["SPACE"])

    def test_vine_cliff_observes_batch_checkpoint_before_movement(self):
        self.f.node_progress = NodeProgress(0)
        with self.assertRaises(BatchCheckpoint):
            self.vine_replay([])
        self.f.g.hold.assert_not_called()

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

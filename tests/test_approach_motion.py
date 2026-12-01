import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image, ImageChops

from merchant.field import (
    Field,
    Marker,
    NavigationStall,
    WorldMarkerLost,
    moves_along_hud_edge,
)
from merchant.window import StopRequested


class ApproachMotionReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "fixtures" / "enemy-bearings-forest.webp"
        with Image.open(path) as sample:
            cls.world = sample.convert("RGB").resize((2560, 1440))

    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.field.nav.wait.return_value = self.world, "world"
        self.field.takeoff = Mock()
        self.field.flying = Mock(return_value=True)
        self.field.select_prompt = Mock(return_value=False)
        self.field.has_prompt_key = Mock(return_value=False)
        self.field.prompt = Mock(return_value=False)
        self.field.marker = Mock(return_value=Marker(1290, 720, None))
        self.now = 0.0
        self.strides = []
        self.clearances = []
        self.forward_cap = None
        self.field.g.sleep.side_effect = self.advance
        self.field.g.hold.side_effect = self.hold
        self.enterContext(
            patch("merchant.field.time.monotonic", side_effect=lambda: self.now)
        )

    def advance(self, seconds):
        self.now += seconds

    def hold(self, keys, duration, interrupt):
        if keys == "W":
            held = (
                duration
                if self.forward_cap is None
                else min(duration, self.forward_cap)
            )
            self.strides.append(held)
            self.advance(held)
            return held < duration
        self.clearances.append((keys, len(self.strides), sum(self.strides)))
        self.advance(duration)
        return False

    def approach(self, flight=True):
        return self.field.approach("月麻", object(), flight=flight, pick=True)

    def replay_until(self, moves, count, *, flight=True):
        wait = self.field.nav.wait

        def next_frame(scenes):
            if len(moves) >= count:
                raise StopRequested("回放结束")
            return wait(scenes)

        self.field.nav.wait = next_frame
        with self.assertRaisesRegex(StopRequested, "回放结束"):
            self.approach(flight=flight)
        self.assertEqual(len(moves), count)

    def test_44_metre_flax_bearing_uses_yaw_until_it_leaves_the_hud_edge(self):
        # All 12 consecutive readings from verified-chain-66f5073b, after
        # the first confirmed node. The last observation below is in view.
        positions = (
            (-630, 307),
            (-723, 233),
            (-770, 179),
            (-825, 57),
            (-826, -47),
            (-805, -113),
            (-752, -197),
            (-701, -249),
            (-620, -309),
            (-577, -335),
            (-528, -359),
            (-487, -377),
        )
        bearings = [Marker(1280 + x, 720 + y, 44) for x, y in positions]
        visible = Marker(1050, 530, 44)
        self.field.marker.side_effect = [
            bearings[0],
            *bearings,
            visible,
            StopRequested("回放结束"),
        ]
        with self.assertRaisesRegex(StopRequested, "回放结束"):
            self.approach()
        turns = [call.args for call in self.field.g.turn.call_args_list]
        self.assertEqual(len(turns), len(bearings) + 1)
        self.assertTrue(all(dx < 0 and dy == 0 for dx, dy in turns[1:-1]))
        self.assertLess(turns[-1][1], 0)
        self.assertEqual(self.strides + self.clearances, [])

    def test_near_or_changing_range_and_a_single_edge_sample_keep_normal_pitch(self):
        a = Marker(650, 1027, 44)
        self.assertTrue(moves_along_hud_edge(a, Marker(557, 953, 44)))
        self.assertFalse(moves_along_hud_edge(a, a))
        self.assertFalse(moves_along_hud_edge(a, Marker(557, 953, 39)))
        self.assertFalse(
            moves_along_hud_edge(Marker(650, 1027, 5), Marker(557, 953, 5))
        )
        self.assertFalse(moves_along_hud_edge(Marker(1200, 650, 44), a))

    def test_lost_marker_saves_last_visible_and_first_missing_views(self):
        marker = Marker(650, 1027, 44)
        first_missing = Image.new("RGB", self.world.size, (250, 90, 20))
        subsequent = Image.new("RGB", self.world.size)
        self.field.marker.side_effect = [marker, marker, *([None] * 10)]
        self.field.nav.wait.side_effect = (
            [(self.world, "world")] * 2
            + [(first_missing, "world")]
            + [(subsequent, "world")] * 9
        )
        with TemporaryDirectory() as directory:
            self.field.db.base = Path(directory)
            with self.assertRaises(WorldMarkerLost):
                self.approach()
            self.assertTrue((self.field.db.base / "last_field_visible.jpg").is_file())
            with Image.open(self.field.db.base / "last_field_missing.jpg") as sample:
                self.assertLess(
                    max(
                        abs(a - b)
                        for a, b in zip(sample.getpixel((20, 20)), (250, 90, 20))
                    ),
                    4,
                )

    def test_still_flight_raises_only_after_two_failed_clearances(self):
        with self.assertRaisesRegex(NavigationStall, "两次"):
            self.approach()
        self.assertEqual(
            [row[0] for row in self.clearances], [("SPACE",), ("D", "SPACE")]
        )
        first, second = self.clearances
        self.assertGreaterEqual(first[1], 3)
        self.assertGreaterEqual(first[2], 1.15)
        self.assertGreaterEqual(second[2] - first[2], 1.15)
        self.assertGreaterEqual(sum(self.strides) - second[2], 1.15)

    def test_on_foot_first_clearance_is_lateral_with_no_forward_key(self):
        self.field.marker.return_value = Marker(1250, 720, None)
        self.replay_until(self.clearances, 1, flight=False)
        self.assertEqual([row[0] for row in self.clearances], [("A",)])

    def test_unknown_motion_does_not_establish_a_blockage(self):
        self.field.nav.wait.return_value = (
            Image.new("RGB", self.world.size, "gray"),
            "world",
        )
        self.replay_until(self.strides, 12)
        self.assertEqual(self.clearances, [])

    def test_world_scrolls_while_badge_and_unreadable_distance_stay_fixed(self):
        # The locked tracking badge remains in the same place while scenery
        # translates. Use real background pixels and the actual motion reader.
        moving = (
            self.world,
            ImageChops.offset(self.world, 16, 0),
        )
        self.field.nav.wait.side_effect = lambda *args: (
            moving[len(self.strides) % 2],
            "world",
        )
        self.replay_until(self.strides, 10)
        self.assertEqual(self.clearances, [])

    def test_short_interrupted_inputs_count_only_actual_hold_time(self):
        self.forward_cap = 0.05
        self.replay_until(self.strides, 13)
        self.assertAlmostEqual(sum(self.strides), 0.65)
        self.assertEqual(self.clearances, [])

    def test_receding_screen_position_cannot_be_a_static_marker(self):
        self.field.marker.side_effect = lambda *args: Marker(
            1280 + 8 * (len(self.strides) % 2), 720, None
        )
        self.replay_until(self.strides, 10)
        self.assertEqual(self.clearances, [])

    def test_distance_decreases_even_when_background_is_visually_still(self):
        self.field.marker.side_effect = lambda *args: Marker(
            1290, 720, 80 - 3 * len(self.strides)
        )
        self.replay_until(self.strides, 10)
        self.assertEqual(self.clearances, [])

    def test_consecutive_one_metre_gains_do_not_trigger_clearance(self):
        self.field.marker.side_effect = lambda *args: Marker(
            1290, 720, 80 - len(self.strides)
        )
        self.replay_until(self.strides, 10)
        self.assertEqual(self.clearances, [])

    def test_one_metre_display_jitter_without_net_progress_keeps_attempt_budget(self):
        # Neither a single digit of OCR sway nor a brief return after drifting
        # backwards represents travel beyond the same obstruction.
        self.forward_cap = 0.35
        self.field.marker.side_effect = lambda *args: Marker(
            1290, 720, 80 + len(self.strides) % 2
        )
        with self.assertRaisesRegex(NavigationStall, "两次"):
            self.approach()
        self.assertEqual(
            [row[0] for row in self.clearances], [("SPACE",), ("D", "SPACE")]
        )

    def test_progress_across_occasional_unreadable_digits_clears_stall(self):
        def bearing(*args):
            stride = len(self.strides)
            metres = 80 - stride if stride % 2 == 0 else None
            return Marker(1290, 720, metres)

        self.field.marker.side_effect = bearing
        self.replay_until(self.strides, 10)
        self.assertEqual(self.clearances, [])

    def test_real_distance_gain_after_clearance_resets_attempts(self):
        # Keep the requested W interruptible as in actual gathering. The first
        # clearance moves from the original 50 m obstruction to a new 45 m one.
        self.forward_cap = 0.35
        self.field.marker.side_effect = lambda *args: Marker(
            1290, 720, 45 if self.clearances else 50
        )
        self.replay_until(self.clearances, 2)
        self.assertEqual([row[0] for row in self.clearances], [("SPACE",), ("SPACE",)])

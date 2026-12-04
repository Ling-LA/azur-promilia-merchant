import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import Field, Marker, NavigationStall
from merchant.obstacle_vision import ObstacleObservation
from merchant.window import StopRequested


class ReplayFinished(StopRequested):
    pass


class VisualAvoidanceMovementTests(unittest.TestCase):
    """Replay normal approach decisions with controlled marker and vision readings."""

    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.sprite = object()
        self.log = []
        self.frames = []
        self.now = 0.0
        self.field.nav.wait.side_effect = self.next_frame
        self.field.marker = Mock(side_effect=self.marker)
        self.field.g.sleep.side_effect = self.advance
        self.field.g.hold.side_effect = self.hold
        self.field.combat = Mock()
        self.field.combat.poll.return_value = False
        self.field.takeoff = Mock(return_value=True)
        self.field.flying = Mock(return_value=False)
        self.field.prompt = Mock(return_value=False)
        self.field.select_prompt = Mock(return_value=False)
        self.field.selected_prompt_key = Mock(return_value=False)
        self.field.candidate_pick = Mock(return_value=None)
        self.vision = self.enterContext(patch("merchant.field.obstacle_ahead"))
        self.vision.return_value = self.obstacle("left")
        self.enterContext(
            patch("merchant.field.time.monotonic", side_effect=lambda: self.now)
        )
        self.enterContext(
            patch("merchant.field.world_motion", return_value=Mock(state="changed"))
        )

    @staticmethod
    def obstacle(side):
        return ObstacleObservation(True, side, "前方立面", 0.8)

    def advance(self, seconds):
        self.now += seconds

    def hold(self, keys, seconds, interrupt):
        self.log.append(keys)
        self.advance(seconds)
        return False

    def next_frame(self, expected):
        self.assertEqual(expected, {"world"})
        if len(self.frames) >= 18:
            raise ReplayFinished()
        # The pixel reader is tested separately. Distinct screen objects let us
        # verify which two observations were made on either side of an input.
        frame = Image.new("L", (2560, 1440), len(self.frames))
        self.frames.append(frame)
        return frame, "world"

    def marker(self, frame, sprite, last=None):
        self.assertIs(sprite, self.sprite)
        return Marker(1280, 720, 85 - 2 * self.log.count("W"))

    def run_until_end(self, *, flight=False, pick=False):
        self.field.flying.return_value = flight
        with self.assertRaises(ReplayFinished):
            self.field.approach("月麻", self.sprite, flight=flight, pick=pick)

    def check_side_then_forward(self, side, key, *, pick, flight=False):
        clear = ObstacleObservation(False, None, "", 0.0)
        self.vision.side_effect = [self.obstacle(side), *[clear] * 18]
        self.run_until_end(pick=pick, flight=flight)
        self.assertIn(key, self.log)
        first = self.log.index(key)
        self.assertGreater(
            first, 0, "A stationary initial image cannot predict a collision"
        )
        self.assertEqual(self.log[:first], ["W"] * first)
        self.assertEqual(
            self.log[first + 1], "W", "Re-evaluate the same target after the sidestep"
        )
        self.assertEqual(self.log.count(key), 1)
        self.assertEqual(set(self.log), {"W", key})
        control = self.field.g.hold.call_args_list[first].args
        self.assertGreater(control[1], 0)
        self.assertLess(control[1], 1)
        self.assertTrue(callable(control[2]))
        self.field.nav.go.assert_not_called()

    def test_gathering_follows_the_clear_left_side_while_distance_still_decreases(self):
        self.check_side_then_forward("left", "A", pick=True)

    def test_approach_only_follows_the_clear_right_side(self):
        self.check_side_then_forward("right", "D", pick=False)

    def test_uncertain_or_unconfirmed_side_does_not_cause_lateral_input(self):
        self.vision.side_effect = lambda *args, **kwargs: (
            self.obstacle(None)
            if len(self.frames) % 2
            else ObstacleObservation(False, "left", "", 0.0)
        )
        self.run_until_end()
        self.assertTrue(self.vision.called)
        self.assertEqual(set(self.log), {"W"})

    def test_disabled_observer_preserves_the_ordinary_walking_stride(self):
        self.field.avoid_obstacles = False
        self.run_until_end()
        self.vision.assert_not_called()
        self.assertEqual(set(self.log), {"W"})
        self.assertGreater(
            max(c.args[1] for c in self.field.g.hold.call_args_list), 0.8
        )

    def test_unknown_range_does_not_trigger_a_predictive_sidestep(self):
        self.field.marker.side_effect = None
        self.field.marker.return_value = Marker(1280, 720, None)
        self.run_until_end()
        self.vision.assert_not_called()
        self.assertEqual(set(self.log), {"W"})

    def test_near_interaction_wins_before_any_avoidance_input(self):
        self.field.marker.side_effect = None
        self.field.marker.return_value = Marker(1280, 790, 4)
        self.field.prompt.return_value = True
        result = self.field.approach("月麻", self.sprite, flight=False, pick=True)
        self.assertTrue(result["prompt"])
        self.assertEqual(result["metres"], 4)
        self.field.g.hold.assert_not_called()
        self.vision.assert_not_called()

    def test_unrelated_shrub_prompt_does_not_block_avoidance_on_a_distant_flax_route(
        self,
    ):
        self.field.selected_prompt_key.return_value = True
        self.field.near_interaction_label = Mock(return_value="坚岩灌木")
        self.field.marker.side_effect = lambda *args: Marker(
            1280, 720, 232 - self.log.count("W")
        )
        self.check_side_then_forward("right", "D", pick=True)
        self.field.select_prompt.assert_not_called()
        self.assertNotIn("F", self.log)

    def test_matching_interaction_at_a_distant_badge_suppresses_the_sidestep(self):
        self.field.selected_prompt_key.return_value = True
        self.field.prompt.return_value = True
        self.run_until_end(pick=True)
        self.assertEqual(set(self.log), {"W"})

    def test_offscreen_marker_only_turns_the_camera(self):
        self.field.marker.side_effect = None
        self.field.marker.return_value = Marker(700, 720, 70)
        self.run_until_end()
        self.assertTrue(self.field.g.turn.called)
        self.field.g.hold.assert_not_called()
        self.vision.assert_not_called()

    def test_interrupted_forward_motion_does_not_supply_a_stride_pair(self):
        def interrupt_each_stride(keys, seconds, interrupt):
            self.log.append(keys)
            self.advance(0.02)
            return True

        self.field.g.hold.side_effect = interrupt_each_stride
        self.run_until_end()
        self.assertEqual(set(self.log), {"W"})
        self.vision.assert_not_called()

    def test_camera_turn_expires_the_previous_forward_image(self):
        def marker(frame, *args):
            x = 1700 if frame.getpixel((0, 0)) == 4 else 1280
            return Marker(x, 720, 85 - 2 * self.log.count("W"))

        self.field.marker.side_effect = marker
        self.vision.return_value = self.obstacle(None)
        self.run_until_end()
        self.assertTrue(self.field.g.turn.called)
        sampled = [call.args[1].getpixel((0, 0)) for call in self.vision.call_args_list]
        self.assertTrue(any(index < 4 for index in sampled))
        self.assertTrue(any(index > 5 for index in sampled))
        self.assertNotIn(4, sampled)
        self.assertNotIn(5, sampled)

    def test_repeated_visual_blockage_returns_to_stall_recovery(self):
        self.field.marker.side_effect = None
        self.field.marker.return_value = Marker(1280, 720, 90)
        self.field.detour = Mock()
        self.run_until_end()
        self.assertEqual(self.log.count("A"), 2)
        self.assertTrue(self.field.detour.called)

    def test_flying_towards_a_distant_marker_uses_a_flight_observation(self):
        self.check_side_then_forward("right", "D", pick=True, flight=True)
        self.assertTrue(
            all(call.kwargs["flight"] for call in self.vision.call_args_list)
        )

    def test_in_flight_obstacle_without_a_clear_side_tries_verified_escape_after_climb(
        self,
    ):
        self.field.marker.side_effect = None
        self.field.marker.return_value = Marker(1280, 720, 90)
        self.field.detour = Mock()
        self.vision.return_value = self.obstacle(None)
        self.field.clear_flight_origin = Mock(return_value=False)
        self.field.flying.return_value = True
        with self.assertRaisesRegex(NavigationStall, "岩壁"):
            self.field.approach("月麻", self.sprite, flight=True)
        self.assertEqual(self.log.count("SPACE"), 1)
        index = self.log.index("SPACE")
        self.assertEqual(self.log[index + 1], "W")
        self.assertLess(self.field.g.hold.call_args_list[index].args[1], 1)
        self.field.clear_flight_origin.assert_called_once()

    def test_open_flight_path_keeps_cruising_without_a_climb(self):
        self.vision.return_value = ObstacleObservation(False, None, "", 0.0)
        self.run_until_end(flight=True)
        self.assertTrue(self.vision.called)
        self.assertEqual(set(self.log), {"W"})
        self.assertGreater(
            max(c.args[1] for c in self.field.g.hold.call_args_list), 0.8
        )

    def test_vine_cliff_at_22m_requires_a_stalled_same_badge_without_an_interaction(self):
        self.field.flying.return_value = True
        self.field.new_prompt = Mock(return_value=False)
        self.vision.return_value = ObstacleObservation(True, None, "藤蔓遮挡的连续岩面", 0.78)
        self.field.clear_flight_origin = Mock(side_effect=ReplayFinished())
        for new_x, distance, has_key, should_climb in (
            (1300, 22, False, True),
            (1300, 20, False, False),
            (1380, 22, False, False),
            (1300, 22, True, False),
        ):
            with self.subTest(new_x=new_x, metres=distance, has_key=has_key):
                self.field.clear_flight_origin.reset_mock()
                self.field.selected_prompt_key.return_value = has_key
                start = Marker(1300, 745, 22)
                self.field.marker.side_effect = [
                    start, start, Marker(new_x, 750, distance), ReplayFinished(),
                ]
                with self.assertRaises(ReplayFinished):
                    self.field.approach("月麻", self.sprite, flight=True, pick=True)
                self.assertEqual(self.field.clear_flight_origin.called, should_climb)
                if should_climb:
                    self.assertTrue(self.field.clear_flight_origin.call_args.kwargs["vine_cliff"])

    def test_eleven_metre_rim_is_handled_before_turn_with_temporarily_hidden_digits(self):
        f = self.field
        f.new_prompt = Mock(return_value=False)
        f.land = Mock()
        f.flying.return_value = True
        f.marker.side_effect = [
            Marker(1330, 820, 11), Marker(1330, 820, 11),
            Marker(1380, 825, None), ReplayFinished(),
        ]
        self.vision.return_value = ObstacleObservation(True, None, "前方低矮岩壁", 0.85)
        reacquired = Marker(1318, 938, 8)
        f.clear_flight_origin = Mock(return_value=reacquired)
        with self.assertRaises(ReplayFinished):
            f.approach("月麻", self.sprite, flight=True, pick=True)
        self.assertEqual(self.log, ["W"])
        f.g.turn.assert_not_called()
        f.land.assert_not_called()
        f.clear_flight_origin.assert_called_once()
        call = f.clear_flight_origin.call_args
        self.assertIs(call.args[1], self.sprite)
        self.assertTrue(call.kwargs["low_rim"])
        self.assertIs(f.marker.call_args.args[-1], reacquired)

    def test_rim_escape_retries_once_from_a_retreat_then_defers_without_descending(self):
        f = self.field
        f.new_prompt = Mock(return_value=False)
        f.land = Mock()
        f.marker.side_effect = None
        f.marker.return_value = Marker(1250, 800, 11)
        self.vision.return_value = ObstacleObservation(True, None, "前方低矮岩壁", 0.85)
        f.clear_flight_origin = Mock(return_value=False)
        f.flying.return_value = True
        with self.assertRaisesRegex(NavigationStall, "低矮岩壁"):
            f.approach_node("月麻", self.sprite, 3, True, True)
        self.assertEqual([c.kwargs["retreat_first"] for c in f.clear_flight_origin.call_args_list],
                         [False, True])
        self.assertNotIn("CTRL", self.log)
        f.land.assert_not_called()

    def test_observed_rock_persists_after_two_sides_then_clears_once_on_same_target(self):
        f = self.field
        f.detour = Mock()
        f.marker.side_effect = lambda frame, sprite, last=None: Marker(
            1307, 670, 59 if not f.clear_flight_origin.called else 56
        )
        self.vision.side_effect = lambda *a, **kw: (
            self.obstacle("right") if not f.clear_flight_origin.called
            else ObstacleObservation(False, None, "", 0.0)
        )
        f.clear_flight_origin = Mock(return_value=True)
        self.run_until_end(flight=True)
        f.clear_flight_origin.assert_called_once()
        self.assertIs(f.clear_flight_origin.call_args.args[1], self.sprite)
        self.assertEqual(self.log.count("D"), 2)
        self.assertEqual(self.log[-1], "W")
        f.nav.go.assert_not_called()

    def test_cannot_clear_cliff_after_two_sides_stops_forward_motion(self):
        f = self.field
        f.detour = Mock()
        f.marker.side_effect = lambda *args: Marker(1307, 670, 59)
        f.clear_flight_origin = Mock(return_value=False)
        f.flying.return_value = True
        self.vision.return_value = self.obstacle("right")
        with self.assertRaisesRegex(NavigationStall, "岩壁"):
            f.approach("月麻", self.sprite, flight=True)
        f.clear_flight_origin.assert_called_once()
        self.assertEqual(self.log.count("D"), 2)

    def test_46m_bottom_edge_rechecks_heading_and_bounds_descent(self):
        f = self.field
        f.marker.side_effect = lambda *args: Marker(1268, 1189, 47)
        f.flying.return_value = True
        with self.assertRaisesRegex(NavigationStall, "下沿方位"):
            f.approach("月麻", self.sprite, flight=True)
        self.assertEqual(self.log, ["CTRL", "CTRL"])
        turns = [x.args for x in f.g.turn.call_args_list if x.args[0]]
        self.assertEqual(turns, [(-180, 0)] * 2)
        self.assertLess(self.now, 6)

    def test_bottom_edge_that_rotates_away_returns_to_forward_flight(self):
        f = self.field
        positions = [(1268, 1189)] * 3 + [(1490, 1172), (1700, 1121), (1300, 720)]
        f.marker.side_effect = [Marker(x, y, 47) for x, y in positions] + [ReplayFinished()]
        self.run_until_end(flight=True)
        self.assertNotIn("CTRL", self.log)
        self.assertEqual(self.log[-1], "W")
        f.nav.go.assert_not_called()

    def test_stop_during_the_sidestep_is_propagated_before_another_stride(self):
        def stop_on_side(keys, seconds, interrupt):
            if keys == "A":
                raise StopRequested("已按 F8")
            return self.hold(keys, seconds, interrupt)

        self.field.g.hold.side_effect = stop_on_side
        with self.assertRaisesRegex(StopRequested, "已按 F8"):
            self.field.approach_node("月麻", self.sprite, 3, False, True)
        self.assertEqual(self.field.g.hold.call_args_list[-1].args[0], "A")

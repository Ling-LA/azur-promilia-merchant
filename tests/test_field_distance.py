import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.field import (
    ApproachDistance,
    BatchCheckpoint,
    Field,
    Marker,
    NavigationStall,
    NodeProgress,
    horizontal_turn,
)
from merchant.window import FocusLost, StopRequested


class FieldDistanceReplay(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.field.nav.wait.return_value = (Mock(), "world")
        self.field.takeoff = Mock()
        self.field.land = Mock()
        self.field.flying = Mock(return_value=True)
        self.field.detour = Mock()
        self.field.prompt = Mock(return_value=False)
        self.field.select_prompt = Mock(return_value=False)
        self.field.has_prompt_key = Mock(return_value=False)

    def sequence(self, values):
        frames = [Marker(1270, 710, n) for n in values]
        self.field.marker = Mock(side_effect=[*frames, StopRequested("回放结束")])

    def test_two_digit_wall_ranges_are_not_shortened_to_the_final_digit(self):
        sprite = Mock()
        sprite.matches.return_value = [(0, 1300, 675)]
        self.field.r.ocr.words.return_value = [("9m", 0, 0, 10, 10)]
        with Image.open(Path(__file__).parent / "fixtures/flax-rock-range.png") as strips:
            for row, value in enumerate((99, 98)):
                frame = Image.new("RGB", (2560, 1440))
                frame.paste(strips.crop((0, row * 135, 156, (row + 1) * 135)), (1222, 615))
                with self.subTest(value=value):
                    self.assertEqual(self.field.marker(frame, sprite), Marker(1300, 675, value))
                    with patch.object(self.field, "digits", {"0": np.zeros((24, 16))}):
                        self.assertIsNone(self.field.marker(frame, sprite).metres)

    def test_failed_takeoff_under_tree_walks_to_same_marker_without_remounting(self):
        f = self.field
        f.combat = Mock()
        f.flying.return_value = False
        f.takeoff = Mock(wraps=Field.takeoff.__get__(f))
        self.sequence([19, 19, 15, 12, 9, 7, 7, 5, 5, 3, 3])
        self.assertEqual(f.approach("硬木", object()), {"prompt": False, "metres": 3})
        f.takeoff.assert_called_once_with()
        keys = [c.args[0] for c in f.g.hold.call_args_list]
        self.assertEqual(keys.count("SPACE"), 12)
        self.assertGreater(keys.count("W"), 5)
        f.g.turn.assert_not_called()
        f.nav.go.assert_not_called()

    def test_unsuccessful_midroute_remount_switches_to_walking_for_rest_of_leg(self):
        f = self.field
        f.flying.return_value = False
        f.takeoff.side_effect = [True, False]
        self.sequence([30, 30, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 7, 5, 5, 3, 3])
        self.assertEqual(f.approach("硬木", object()), {"prompt": False, "metres": 3})
        self.assertEqual(f.takeoff.call_count, 2)
        f.nav.go.assert_not_called()

    def test_stopped_or_unfocused_during_takeoff_does_not_start_walking(self):
        for error in (StopRequested, FocusLost):
            with self.subTest(error=error):
                self.field.flying.return_value = False
                self.field.g.hold.reset_mock()
                self.field.g.hold.side_effect = error("已停止")
                with self.assertRaises(error):
                    Field.takeoff(self.field)
                self.field.g.hold.assert_called_once_with("SPACE", 0.09)

    def test_actual_pinned_camera_traces_reach_forward_alignment_sooner(self):
        tracks = [
            (
                145,
                [
                    828,
                    831,
                    832,
                    833,
                    832,
                    829,
                    826,
                    823,
                    822,
                    821,
                    822,
                    825,
                    588,
                    401,
                    276,
                    117,
                    60,
                ],
                {3},
            ),
            (
                263,
                [
                    825,
                    825,
                    825,
                    827,
                    829,
                    831,
                    831,
                    831,
                    829,
                    825,
                    819,
                    817,
                    817,
                    821,
                    703,
                    509,
                    353,
                    183,
                    65,
                ],
                {2, 17, 18},
            ),
        ]

        def original(offset, *args):
            return round(np.clip(offset * 0.38, -95, 95)) if abs(offset) > 36 else 0

        for metres, offsets, missing in tracks:
            # Sample the badge against the accumulated mouse input from the
            # actual 月麻 and 镜铁矿 logs; interpolate between recorded headings.
            path = np.cumsum([0, *(original(x) for x in offsets[:-1])])
            counts = []
            for control in (original, horizontal_turn):
                yaw = 0

                def marker(*_):
                    ix = min(
                        len(offsets) - 1,
                        int(np.searchsorted(path, yaw, side="right")) - 1,
                    )
                    x = round(float(np.interp(yaw, path, offsets)))
                    return Marker(1280 + x, 720, None if ix in missing else metres)

                def turn(dx, dy):
                    nonlocal yaw
                    yaw += dx

                self.field.marker = Mock(side_effect=marker)
                self.field.g.turn = Mock(side_effect=turn)
                self.field.g.hold = Mock(side_effect=StopRequested("开始前进"))
                self.field.g.sleep.reset_mock()
                with (
                    patch("merchant.field.horizontal_turn", control),
                    self.assertRaises(StopRequested),
                ):
                    self.field.approach("月麻", Mock(), flight=False)
                self.assertLessEqual(abs(marker().x - 1280), 90)
                self.assertEqual(self.field.g.hold.call_args.args[0], "W")
                counts.append(self.field.g.turn.call_count)
                self.assertEqual(self.field.g.sleep.call_count, counts[-1])
            with self.subTest(distance=metres):
                self.assertEqual(counts[0], len(offsets) - 1)
                self.assertGreaterEqual(counts[0] - counts[1], 6)

    def test_uncertain_near_or_interacting_targets_keep_the_fine_turn(self):
        for offset, previous, distance, prompt in (
            (826, None, 145, False),
            (700, 827, 145, False),
            (827, -826, 145, False),
            (830, 830, 12, False),
            (830, 831, None, False),
            (830, 830, 145, True),
        ):
            self.assertEqual(horizontal_turn(offset, previous, distance, prompt), 95)
        self.assertEqual(horizontal_turn(-825, -830, 145, False), -260)

    def test_stationary_turn_keeps_confirmed_range_when_edge_digits_disappear(self):
        self.field.marker = Mock(side_effect=[
            Marker(2100, 720, 19), Marker(2097, 720, 19),
            Marker(2098, 720, None), StopRequested("回放结束"),
        ])
        with self.assertRaises(StopRequested):
            self.field.approach("月麻", Mock(), flight=False)
        self.assertEqual([c.args[0] for c in self.field.g.turn.call_args_list], [95, 260, 260])
        self.field.g.hold.assert_not_called()

    def test_near_handoff_to_flax_below_a_flying_mount_lands_before_walking(self):
        for metres, dy in ((5, 383), (3, 469), (1, 469)):
            with self.subTest(metres=metres):
                f = self.field
                f.land.reset_mock()
                f.flying.side_effect = lambda frame: not f.land.called
                f.prompt.side_effect = lambda *args, **kwargs: f.land.called
                f.marker = Mock(return_value=Marker(1314, 720 + dy, metres))
                reached = f.approach("月麻", object(), pick=True)
                self.assertTrue(reached["prompt"])
                f.land.assert_called_once()
                f.takeoff.assert_not_called()
                f.g.hold.assert_not_called()

    def test_four_metre_handoff_waits_for_same_marker_before_dismounting(self):
        f = self.field
        settled = False
        blanks = 2

        def sleep(seconds):
            nonlocal settled
            if seconds == 0.45:
                settled = True

        def marker(*args):
            nonlocal blanks
            if settled and blanks:
                blanks -= 1
                return Marker(1302, 905, None)
            return Marker(1302, 905, 4)

        f.g.sleep.side_effect = sleep
        f.marker = Mock(side_effect=marker)
        f.prompt.side_effect = lambda *a, **k: f.land.called
        reached = f.approach("月麻", object(), flight=False, pick=True)
        self.assertTrue(reached["named"])
        self.assertTrue(settled)
        self.assertEqual(blanks, 0)
        f.land.assert_called_once()
        f.detour.assert_not_called()

    def test_grounded_near_obstruction_uses_settled_prompt_or_one_lateral_step(self):
        for appears in ("settled", "side", "never"):
            with self.subTest(appears=appears):
                f = Field(Mock(), Mock(), Mock())
                f.nav.wait.return_value = (Mock(), "world")
                f.flying = Mock(return_value=False)
                f.land = Mock()
                f.select_prompt = Mock(return_value=False)
                f.marker = Mock(return_value=Marker(1282, 905, 4))
                actions = set()

                def sleep(seconds):
                    if seconds == 0.45:
                        actions.add("settled")

                def hold(keys, *args):
                    if keys == "D":
                        actions.add("side")

                f.g.sleep.side_effect = sleep
                f.g.hold.side_effect = hold
                f.prompt = Mock(side_effect=lambda *a, **k: appears in actions)
                if appears == "never":
                    with self.assertRaises(NavigationStall):
                        f.approach("月麻", object(), flight=False, pick=True)
                else:
                    self.assertTrue(f.approach("月麻", object(), flight=False, pick=True)["named"])
                keys = [call.args[0] for call in f.g.hold.call_args_list]
                self.assertEqual(keys.count("D"), int(appears != "settled"))
                self.assertNotIn("F", keys)
                f.land.assert_not_called()

    def test_changed_near_marker_after_stop_cancels_local_adjustment(self):
        f = self.field
        changed = iter([Marker(1610, 905, 4), StopRequested("回放结束")])

        def read(*args):
            if any(c.args == (0.45,) for c in f.g.sleep.call_args_list):
                following = next(changed)
                if isinstance(following, StopRequested):
                    raise following
                return following
            return Marker(1302, 905, 4)

        f.marker = Mock(side_effect=read)
        with self.assertRaises(StopRequested):
            f.approach("月麻", object(), flight=False, pick=True)
        f.land.assert_not_called()
        keys = [call.args[0] for call in f.g.hold.call_args_list]
        self.assertNotIn("D", keys)

    def test_long_flight_with_dropped_leading_digit_triggers_no_detours(self):
        # First approach to 月麻 in the Nov 30 soak after the second drum order.
        self.sequence(
            [
                1020,
                1014,
                None,
                1002,
                None,
                992,
                983,
                None,
                None,
                974,
                66,
                958,
                948,
                None,
                937,
                932,
                924,
                915,
                908,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                890,
                882,
                872,
                864,
                855,
            ]
        )
        with self.assertRaises(StopRequested):
            self.field.approach("月麻", Mock())
        messages = [entry.args[0] for entry in self.field.log.call_args_list]
        self.assertFalse(any(" 66 米" in text for text in messages))
        self.assertTrue(any(" 958 米" in text for text in messages))
        self.assertTrue(any(" 855 米" in text for text in messages))
        self.field.detour.assert_not_called()
        forward = [
            entry.args[1]
            for entry in self.field.g.hold.call_args_list
            if entry.args[0] == "W"
        ]
        self.assertEqual(forward[0], 0.22)
        self.assertTrue(all(seconds == 0.95 for seconds in forward[1:]))

    def test_far_marker_briefly_read_as_two_metres_cannot_land_or_authorize_generic_pick(
        self,
    ):
        self.sequence([974, 966, 2, 958, 948, 937, 929, 920])
        self.field.prompt.side_effect = lambda frame, item, near=False: near
        with self.assertRaises(StopRequested):
            self.field.approach("软木", Mock(), pick=True)
        self.field.land.assert_not_called()
        self.assertFalse(
            any(entry.args[-1] is True for entry in self.field.prompt.call_args_list)
        )
        self.field.detour.assert_not_called()

    def test_closing_on_new_node_requires_two_readings_at_its_stop_distance(self):
        self.sequence([3, 28, 25, 21, 15, 8, 7, 5, 5, 2, 8, 5, 3, 3])
        self.assertEqual(self.field.approach("月麻", Mock(), flight=False)["metres"], 3)
        self.assertEqual(self.field.marker.call_count, 14)
        self.sequence([1050, 1045])
        with self.assertRaises(StopRequested):
            self.field.approach("月麻", Mock(), flight=False)
        self.assertIn("1045 米", self.field.log.call_args.args[0])

    def test_sustained_progress_can_continue_past_220_control_iterations(self):
        self.sequence([*range(2400, 0, -8), 6, 5, 3, 3])
        self.assertEqual(self.field.approach("月麻", Mock())["metres"], 3)
        self.assertGreater(self.field.marker.call_count, 220)
        self.field.detour.assert_not_called()

    def test_obstruction_still_tries_four_detours_then_defers(self):
        self.sequence([73, 73, 74, 72, 73, None] * 30)
        with self.assertRaises(NavigationStall):
            self.field.approach("月麻", Mock())
        self.assertEqual(
            [entry.args[0] for entry in self.field.detour.call_args_list], [1, 2, 3, 4]
        )

    def test_watch_reapproach_from_45_to_38_does_not_turn_away_from_the_plant_again(
        self,
    ):
        # November 30, watch-1a22c44583d, the actual observations around the
        # first 30 m obstruction. The old controller reversed again at 38 m.
        recorded = [
            (52, 84, -33),
            (43, 101, -1),
            (42, 48, 7),
            (34, 59, 39),
            (30, 100, 79),
            (30, 55, 55),
            (None, 54, 58),
            (30, 53, 58),
            (30, 54, 58),
            (30, 53, 58),
            (30, 54, 58),
            (45, 828, -51),
            (45, 825, -63),
            (None, 820, -81),
            (None, 729, -55),
            (45, 512, -55),
            (45, 341, -55),
            (None, 212, -55),
            (45, 61, -55),
            (45, 64, -55),
            (38, 109, -49),
        ]
        for sign, side in [(1, "D"), (-1, "A")]:
            with self.subTest(side=side):
                frames = [Marker(1280 + sign * x, 720 + y, m) for m, x, y in recorded]
                frames.extend(
                    Marker(1280, 720, m) for m in (32, 25, 18, 10, 6, 5, 3, 3)
                )
                self.field.marker = Mock(side_effect=frames)
                self.field.detour.reset_mock()
                result = self.field.approach("月麻", Mock())
                self.assertEqual(result["metres"], 3)
                self.field.detour.assert_called_once()
                self.assertEqual(self.field.detour.call_args.kwargs["first_side"], side)

    def test_interrupted_forward_steps_are_not_obstruction_evidence(self):
        self.sequence([39] * 15)
        self.field.g.hold.return_value = True
        with self.assertRaises(StopRequested):
            self.field.approach("月麻", Mock(), pick=True)
        self.field.detour.assert_not_called()

    def test_sparse_39_metre_trace_requires_a_new_distance_and_yields_to_closing_progress(
        self,
    ):
        # Watch lines 345–384: the 39 m readings are separated by 21 blanks.
        # An aligned marker alone looks stationary even when flying straight.
        first = [
            (None, -830, 17),
            (None, -829, -23),
            (45, -824, -57),
            (None, -773, -169),
            (45, -640, -123),
            (45, -497, -87),
            (45, -356, -61),
            (45, -211, -65),
            (45, -106, -67),
            (45, -49, -39),
            (None, -94, -15),
            (None, -43, -7),
        ]
        first += [(None, -40, -7)] * 5 + [(39, -39, -7)] + [(None, -41, -7)] * 21
        for reading, blocked in ((39, True), (30, False)):
            frames = [Marker(1280 + x, 720 + y, m) for m, x, y in first]
            frames.append(Marker(1240, 713, reading))
            self.field.marker = Mock(side_effect=[*frames, StopRequested("结束")])
            self.field.detour.reset_mock()
            caught = []
            self.field.detour.side_effect = lambda *a, **k: caught.append(
                self.field.marker.call_count
            )
            with self.assertRaises(StopRequested):
                self.field.approach("月麻", Mock())
            self.assertEqual(caught, [len(frames)] if blocked else [])

    def test_named_pickup_after_one_short_detour_stops_all_movement(self):
        closing = iter((24, 20, 16, 12, 8, 5, 5))

        def observe(*args):
            metres = next(closing, 5) if self.field.detour.called else 30
            return Marker(1270, 710, metres)

        holds_at_prompt = []

        def named(frame, item, near=False):
            if near:
                holds_at_prompt.append(self.field.g.hold.call_count)
            return self.field.detour.called

        self.field.marker = Mock(side_effect=observe)
        self.field.prompt.side_effect = named
        out = self.field.approach("月麻", Mock(), pick=True)
        self.assertTrue(out["named"])
        self.assertLessEqual(out["metres"], 6)
        self.field.detour.assert_called_once()
        self.assertEqual(holds_at_prompt, [self.field.g.hold.call_count])

    def test_unrelated_interaction_at_39_metres_cannot_hide_a_genuine_obstruction(self):
        self.sequence([39] * 130)
        self.field.has_prompt_key.return_value = True
        with self.assertRaises(NavigationStall):
            self.field.approach("月麻", Mock(), pick=True)
        self.assertEqual(self.field.detour.call_count, 4)
        self.assertNotIn(
            "F", [call.args[0] for call in self.field.g.hold.call_args_list]
        )

    def test_briefly_lost_badge_reacquires_without_drifting_to_one_side_or_walking(
        self,
    ):
        frames = [Marker(1280, 720, 39), Marker(1280, 720, 39)] + [None] * 7
        self.field.marker = Mock(
            side_effect=[*frames, Marker(1280, 720, 38), StopRequested("回放结束")]
        )
        with self.assertRaises(StopRequested):
            self.field.approach("月麻", Mock(), flight=False)
        turns = [c.args[0] for c in self.field.g.turn.call_args_list]
        self.assertEqual(turns, [55, -110, 55])
        self.assertEqual(self.field.g.hold.call_count, 3)
        self.field.detour.assert_not_called()

    def test_consistently_longer_readings_can_replace_a_bad_initial_anchor(self):
        history = ApproachDistance({3, 4, 6, 8})
        self.assertIsNone(history.read(65, 0))
        self.assertEqual(history.read(66, 0.22), 66)
        for i, n in enumerate((957, 949, 941), 1):
            observed = history.read(n, 0.22 + i)
        self.assertTrue(history.rebased)
        self.assertEqual(observed, 941)

    def test_29m_after_a_long_unreadable_stalled_stride_rejects_one_129m_spike(self):
        ranges = ApproachDistance({3, 4, 6, 8})
        ranges.read(29, 0)
        self.assertEqual(ranges.read(29, 0), 29)
        for i in range(1, 32):
            self.assertIsNone(ranges.read(None, i * 0.22))
        for i, reading in enumerate((129, None, 129, 129, None)):
            self.assertIsNone(ranges.read(reading, 7 + i * 0.22))
            self.assertFalse(ranges.rebased)
        self.assertEqual(ranges.read(28, 8.4), 28)

    def test_inward_jump_after_pushing_against_a_wall_needs_consecutive_reads(self):
        ranges = ApproachDistance({3, 4, 6, 8})
        ranges.read(98, 0)
        self.assertEqual(ranges.read(98, 0), 98)
        self.assertIsNone(ranges.read(9, 4.0))
        self.assertIsNone(ranges.read(None, 4.2))
        self.assertIsNone(ranges.read(9, 4.4))
        self.assertEqual(ranges.read(99, 4.6), 99)
        self.assertIsNone(ranges.read(40, 8.0))
        self.assertEqual(ranges.read(38, 8.2), 38)

    def test_verified_larger_range_restarts_progress_without_extending_batch_deadline(self):
        ranges = ApproachDistance({3, 4, 6, 8})
        progress = NodeProgress(28)
        samples = ((0, 29, 0), (0.2, 29, 0), (19, None, 6), (20, 129, 6.2),
                   (21, 129, 6.4), (22, 128, 6.6))
        for now, raw, travel in samples:
            with patch("merchant.field.time.monotonic", return_value=now):
                distance = ranges.read(raw, travel)
                progress.observe(distance, travel, rebased=ranges.rebased)
        self.assertEqual((progress.best, progress.since), (128, 22))
        with patch("merchant.field.time.monotonic", return_value=28), self.assertRaises(BatchCheckpoint):
            progress.observe(125, 7.6)

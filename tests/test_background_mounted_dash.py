import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from merchant import mounted_dash
from merchant.field import Field, Marker, MountedApproachUnavailable


class MountedDashTests(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.field = Field(self.nav, None, log=Mock())
        self.game = self.nav.g
        self.game.uses_aligned_pointer = True
        self.clock = 0.0
        self.game.sleep.side_effect = self.sleep
        self.enterContext(patch("merchant.field.time.monotonic", side_effect=lambda: self.clock))
        self.field.combat = Mock()
        self.field.flying = Mock(return_value=True)
        self.field.prompt_key_offset = Mock(return_value=None)
        self.field.land = Mock()
        self.field.takeoff = Mock()
        self.points = [Marker(1179, 1029, 32), Marker(1130, 1181, 13)]
        self.nav.wait.side_effect = lambda *_: (self.game.click.call_count, "world")
        self.game.frame.side_effect = lambda: self.game.click.call_count
        self.nav.scene.return_value = "world"
        self.field.marker = Mock(side_effect=lambda index, *_, **__: self.points[index])
        self.read_icon = mounted_dash.dash_ready
        self.ready = self.enterContext(patch.object(mounted_dash, "dash_ready", return_value=True))
        self.obstacle = self.enterContext(patch("merchant.field.obstacle_ahead"))
        self.obstacle.return_value.blocked = False

    def sleep(self, seconds):
        self.clock += seconds

    def go(self, *, flight=True):
        return self.field.approach("硬木", object(), flight=flight, pick=True)

    def test_hardwood_moves_closer_once_then_stops_at_the_lower_edge(self):
        with self.assertRaisesRegex(MountedApproachUnavailable, "保留当前追踪"):
            self.go()
        self.game.click.assert_called_once_with(2442, 1320)
        self.assertIn("32→13", str(self.field.log.call_args))
        self.field.land.assert_not_called()
        self.game.hold.assert_not_called()

    def test_distant_side_target_rock_and_cooldown_never_dispatch_a_dash(self):
        for point, blocked, ready in [
            (Marker(1753, 1107, 48), False, True),
            (Marker(1179, 1029, 32), True, True),
            (Marker(1179, 1029, 32), False, False),
        ]:
            with self.subTest(point=point, blocked=blocked, ready=ready):
                self.points = [point]
                self.obstacle.return_value.blocked = blocked
                self.ready.return_value = ready
                with self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.game.click.assert_not_called()

    def test_ran_farther_or_lost_target_cannot_repeat_dash(self):
        for after in (Marker(1174, 1010, 38), None):
            with self.subTest(after=after):
                self.game.click.reset_mock()
                self.points[1] = after
                with self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.game.click.assert_called_once_with(2442, 1320)

    def test_visible_matching_row_wins_before_flight_or_distance_actions(self):
        self.field.prompt_key_offset.return_value = -65
        self.field.prompt = Mock(return_value=True)
        self.field.candidate_pick = Mock(return_value=("axe", "硬木"))
        result = self.go(flight=False)
        self.assertEqual(result["candidate"], ("axe", "硬木"))
        self.assertTrue(result["named"])
        self.game.click.assert_not_called()
        self.field.land.assert_not_called()
        self.field.takeoff.assert_not_called()

    def test_both_stationary_observations_must_authorize_the_next_step(self):
        self.points = [Marker(1179, 1029, 32), Marker(1180, 910, 20), Marker(1150, 1181, 8)]
        self.ready.side_effect = lambda index: index == 0 or self.clock >= 3
        with self.assertRaisesRegex(MountedApproachUnavailable, "保留当前追踪"):
            self.go()
        self.assertEqual(self.game.click.call_count, 2)

    def test_narrow_76_metre_target_is_rechecked_after_each_of_four_dashes(self):
        self.points = [Marker(1361, 513, metres) for metres in (76, 57, 38, 19, 5)]
        self.field.prompt_key_offset.side_effect = lambda index: 0 if index == 4 else None
        self.field.prompt = Mock(return_value=True)
        self.field.candidate_pick = Mock(return_value=("pickup", "月麻"))
        result = self.field.approach("月麻", object(), pick=True)
        self.assertEqual((result["named"], result["metres"]), (True, 5))
        self.assertEqual(self.game.click.call_count, 4)

    def test_longer_initial_range_adds_budget_only_for_a_forward_target(self):
        self.assertEqual(mounted_dash.world_dash_budget(85), 5)
        self.assertEqual(mounted_dash.world_dash_budget(240), mounted_dash.MAX_WORLD_DASHES)
        self.assertTrue(mounted_dash.forward_target(Marker(1361, 513, 85)))
        self.assertTrue(mounted_dash.forward_target(Marker(1361, 513, 240), 1))
        self.assertFalse(mounted_dash.forward_target(Marker(1361, 513, 85), 0))
        for point in (Marker(1390, 513, 76),
                      Marker(1361, 1029, 76), Marker(1361, 380, 70)):
            with self.subTest(point=point):
                self.points = [point]
                with self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.game.click.assert_not_called()

    def test_stair_exception_requires_a_completed_full_step_and_only_the_broad_plane(self):
        for reason, has_step, expects_next in [
            ("前方大面积立面", True, True), ("前方大面积立面", False, False),
            ("前方低矮岩壁", True, False), ("翼侧岩壁遮挡航路", True, False),
        ]:
            with self.subTest(reason=reason, has_step=has_step):
                self.game.click.reset_mock()
                self.points = ([Marker(1360, 513, 76)] if has_step else []) + [
                    Marker(1387, 507, 56), Marker(1548, 1180, 37)]
                self.obstacle.side_effect = lambda *_args, **_kw: Mock(
                    blocked=not has_step or self.game.click.called, reason=reason)
                with patch("merchant.field.stairs_on_heading", return_value=True), self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.assertEqual(self.game.click.call_count, int(has_step) + int(expects_next))

    def test_76_metre_target_without_progress_is_not_dashed_again(self):
        start = Marker(1361, 513, 76)
        for after, expected in ((Marker(1361, 513, 76), 1), (Marker(1361, 513, 67), 2)):
            with self.subTest(after=after, expected=expected):
                self.game.click.reset_mock()
                self.points = [start, after, after]
                with self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.assertEqual(self.game.click.call_count, expected)

    def test_same_tracked_resource_reaches_the_transient_named_row_on_fourth_dash(self):
        self.points = [
            Marker(1360, 513, 76), Marker(1388, 507, 57), Marker(1430, 583, 37),
            Marker(1548, 779, 18), Marker(1505, 945, 5),
        ]
        times = []
        self.game.click.side_effect = lambda *_: times.append(self.clock)
        self.field.prompt_key_offset.side_effect = lambda i: (
            0 if i == 4 and .10 < self.clock - times[-1] < .38 else None
        )
        self.field.prompt = Mock(return_value=True)
        self.field.candidate_pick = Mock(return_value=("pickup", "月麻"))
        reached = self.field.approach("月麻", object(), pick=True)
        self.assertEqual(self.game.click.call_count, 4)
        self.assertEqual((reached["named"], reached["candidate"]), (True, ("pickup", "月麻")))
        self.assertLess(self.clock - times[-1], .38)

    def test_off_axis_finish_requires_full_continuous_steps_in_this_approach(self):
        target = Marker(1548, 779, 18)
        for points, expected in [
            ([target], 0),
            ([Marker(1360, 513, 76), Marker(1388, 507, 57), Marker(1430, 583, 46), target], 3),
            ([Marker(1360, 513, 76), Marker(1388, 507, 57), Marker(1140, 583, 37), target], 3),
            ([Marker(1360, 513, 76), Marker(1388, 507, 57), Marker(1430, 583, 37),
              Marker(1548, 1040, 18)], 3),
        ]:
            with self.subTest(points=points):
                self.points = points
                self.game.click.reset_mock()
                with self.assertRaises(MountedApproachUnavailable):
                    self.go()
                self.assertEqual(self.game.click.call_count, expected)

    def test_last_dash_without_a_visible_row_never_credits_pickup_or_sends_a_fifth(self):
        self.points = [Marker(1360, 513, 76), Marker(1388, 507, 57), Marker(1430, 583, 37),
                       Marker(1548, 779, 18), Marker(1400, 800, 5)]
        with self.assertRaises(MountedApproachUnavailable):
            self.go()
        self.assertEqual(self.game.click.call_count, 4)
        self.game.hold.assert_not_called()

    def test_near_trace_accepts_continuous_camera_rotation_and_a_single_unread_range(self):
        start = Marker(1550, 778, 19)
        trace = [Marker(1556, 791, 16), Marker(1586, 825, None), Marker(1642, 861, 9),
                 Marker(1748, 911, 6), Marker(1904, 992, 5),
                 Marker(1936, 1011, 5), Marker(1934, 1011, 5)]
        self.assertEqual(mounted_dash.close_dash_receipt(start, trace), trace[-1])
        for bad in ([trace[0], *trace[-2:]], [*trace[:2], None, *trace[2:]],
                    [*trace, Marker(1934, 1011, 19)], [*trace, Marker(1934, 1011, 9), *trace[-2:]]):
            with self.subTest(trace=bad):
                self.assertIsNone(mounted_dash.close_dash_receipt(start, bad))

    def test_named_row_after_animation_is_read_on_two_fresh_world_frames(self):
        self.game.frame.side_effect = lambda: self.clock
        self.field.prompt_key_offset.side_effect = lambda at: 0 if at > 2.9 else None
        self.field.prompt = Mock(return_value=True)
        self.field.marker.return_value = Marker(1936, 1011, 5)
        self.field.marker.side_effect = None
        self.field.candidate_pick = Mock(return_value=("pickup", "月麻"))
        result = self.field.finish_mounted_dash("月麻", object(), Marker(1550, 778, 19))
        self.assertTrue(result["named"])
        self.assertGreater(self.field.prompt.call_args_list[1].args[0], self.field.prompt.call_args_list[0].args[0])
        self.game.click.assert_not_called()
        self.game.hold.assert_not_called()

    def test_traced_landing_without_row_waits_then_reports_the_actual_distance(self):
        trace = [Marker(1556, 791, 16), Marker(1586, 825, None), Marker(1642, 861, 9),
                 Marker(1748, 911, 6), Marker(1904, 992, 5), Marker(1936, 1011, 5)]
        self.game.frame.side_effect = lambda: min(int(self.clock / .38), len(trace) - 1)
        self.field.marker.side_effect = lambda index, *_, **__: trace[index]
        with self.assertRaisesRegex(MountedApproachUnavailable, "19→5 米.*仍无"):
            self.field.finish_mounted_dash("月麻", object(), Marker(1550, 778, 19))
        self.assertGreaterEqual(self.clock, 4.5)
        self.game.click.assert_not_called()
        self.game.press.assert_not_called()

    def test_fifteen_metre_level_badge_yields_to_the_actual_row_after_landing(self):
        self.points = [Marker(1181, 799, 15), Marker(917, 1143, 5)]
        self.field.prompt_key_offset.side_effect = lambda index: 0 if index and self.clock > 1.5 else None
        self.field.prompt = Mock(return_value=True)
        self.field.candidate_pick = Mock(return_value=("hand", "月麻"))
        self.assertTrue(self.field.approach("月麻", object(), pick=True)["named"])
        self.game.click.assert_called_once_with(2442, 1320)
        self.field.land.assert_not_called()
        self.assertFalse(mounted_dash.forward_target(Marker(1181, 1029, 15)))
        self.assertFalse(mounted_dash.forward_target(Marker(1050, 799, 15)))

    def test_recorded_ready_icon_rejects_visible_cooldown(self):
        frame = Image.new("RGB", (2560, 1440))
        path = Path(__file__).parent / "fixtures" / "mounted-dash-states.png"
        with Image.open(path) as atlas:
            for index, ready in enumerate((True, False)):
                frame.paste(atlas.crop((0, index * 52, 75, (index + 1) * 52)), (2408, 1294))
                self.assertEqual(bool(self.read_icon(frame)), ready)

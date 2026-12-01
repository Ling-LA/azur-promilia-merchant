import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from merchant.engine import GameDayChanged, Runner
from merchant.field import Field, Marker, PickupPromptChanged
from merchant.window import FocusLost, Stopped, StopRequested


class FieldPromptRecovery(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(
            nav=Mock(),
            db=Mock(),
            cfg={},
            log=Mock(),
            tick=Mock(),
            check_day=Mock(),
            field_yields={},
        )
        self.f = Field(self.runner.nav, self.runner.db, self.runner.log)
        self.sprite = object()
        self.stock = 11
        self.f.tracking = Mock(
            side_effect=lambda *args, **kw: (self.sprite, self.stock)
        )
        self.f.select = Mock(
            side_effect=lambda item: (object(), {"owned": str(self.stock)})
        )
        self.f.nav.wait.return_value = (object(), "world")
        self.f.nav.landmark.return_value = False
        self.f.combat = Mock()
        marker = Marker(1290, 723, 4)
        self.evidence = dict(prompt=True, metres=4, named=True, candidate_marker=marker)
        self.f.approach = Mock(return_value=self.evidence)
        self.f.first_pick_evidence = Mock(
            return_value={"marker": [1290, 723, 4], "row": ["pickup", "月麻"]}
        )
        self.f.candidate_pick = Mock(return_value=("pickup", "月麻"))
        self.f.prompt = Mock(return_value=True)
        self.f.prompt_key_offset = Mock(return_value=0)
        self.f.resource_row = Mock(return_value=None)  # No adjacent F options.
        self.f.select_prompt = Mock(return_value=False)
        self.f.next_field_marker = Mock(return_value=Marker(1440, 620, 16))
        self.f.db.begin.return_value = 19
        self.f.marker = Mock(return_value=marker)

        def hold(key, *args):
            if key == "F":
                self.stock += 1

        self.f.g.hold.side_effect = hold

    def test_watch_one_confirmed_then_first_approach_wrong_continues_to_60(self):
        self.stock = 17
        observations = iter(
            (
                self.evidence,
                PickupPromptChanged("下一点提示错位"),
                PickupPromptChanged("同一世界标记复读仍错位"),
            )
        )
        self.f.approach.side_effect = lambda *a: self.observation(observations)
        self.f.adjust_at_node = Mock(return_value=True)
        with (
            patch("merchant.engine.Field", return_value=self.f),
            patch("merchant.field.MapEscape") as escape,
        ):
            result = Runner.gather_shortage(
                self.runner, SimpleNamespace(item="月麻", missing=43, target=60)
            )
        self.assertEqual(
            (result["before"], result["after"], result["collected"]), (17, 60, 43)
        )
        self.assertEqual(self.f.g.hold.call_count, 43)
        self.assertEqual(self.f.db.begin.call_count, 2)
        self.f.adjust_at_node.assert_not_called()
        self.f.nav.go.assert_not_called()
        escape.assert_not_called()

    def test_manual_gather_reacquires_first_flashing_row_without_reopening_tracking(
        self,
    ):
        pick_prompt = self.f.pick_prompt
        attempts = []

        def flicker(*args):
            attempts.append(1)
            if len(attempts) == 1:
                raise PickupPromptChanged("F 行闪烁")
            return pick_prompt(*args)

        self.f.pick_prompt = flicker
        self.f.adjust_at_node = Mock(return_value=True)
        result = self.f.gather_points("月麻", 1)
        self.assertEqual((result["points"], result["collected"]), (1, 1))
        self.assertEqual(len(attempts), 2)
        self.f.adjust_at_node.assert_called_once_with(self.sprite)
        self.f.tracking.assert_called_once()
        self.f.g.hold.assert_called_once_with("F", 0.10)

    def test_second_point_reselects_a_changed_f_row_in_the_open_batch(self):
        valid = {"marker": [1290, 723, 4], "row": ["pickup", "月麻"]}
        self.f.pick_guard = Mock(
            side_effect=[(None, valid), (None, valid), (None, {"recheck_near": True}), (None, valid)]
        )
        self.f.recover_near_guard = Mock(return_value=None)
        result = self.f.gather_points("月麻", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        self.assertEqual(self.f.approach.call_count, 3)
        self.assertEqual(self.f.g.hold.call_count, 2)
        self.f.db.begin.assert_called_once()
        self.f.db.finish.assert_called_once()
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()

    def observation(self, sequence):
        value = next(sequence, self.evidence)
        if isinstance(value, BaseException):
            raise value
        return value

    def test_stuck_unsent_prompt_changes_waypoint_once_then_finishes_same_order(self):
        self.stock = 59
        self.f.approach.side_effect = [
            PickupPromptChanged("错位"),
            PickupPromptChanged("仍然错位"),
            self.evidence,
        ]
        self.f.adjust_at_node = Mock(return_value=False)
        self.f.check_waypoint_target = Mock()
        with patch("merchant.field.MapEscape") as escape:
            escape.return_value.relocate.return_value = "新星脉"
            result = self.f.run("月麻", pick=True, points=5, target_stock=60)
        self.assertEqual(result["after"], 60)
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.begin.assert_called_once()
        escape.return_value.relocate.assert_called_once()
        self.f.check_waypoint_target.assert_called_once_with("月麻", self.sprite)
        self.f.nav.go.assert_not_called()

    def test_unverified_f_is_not_treated_as_an_unsent_prompt_change(self):
        self.f.harvest = Mock(side_effect=Stopped("已发送F后无法确认结果"))
        with patch("merchant.field.MapEscape") as escape, self.assertRaises(Stopped):
            self.f.run("月麻", pick=True, points=10, target_stock=60)
        self.f.db.begin.assert_called_once()
        self.f.db.finish.assert_not_called()
        self.f.harvest.assert_called_once()
        escape.assert_not_called()

    def test_live_second_prompt_recovers_in_world_and_finishes_all_49_in_one_batch(
        self,
    ):
        # Nov 30: field stock 11, target 60, the first F succeeded and the
        # native next badge was 16 m away before its selected F row vanished.
        reads = [True] + [False] * 5
        self.f.prompt.side_effect = lambda *a: reads.pop(0) if reads else True
        with patch("merchant.engine.Field", return_value=self.f):
            result = Runner.gather_shortage(
                self.runner, SimpleNamespace(item="月麻", missing=49, target=60)
            )
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (11, 60, 49)
        )
        batches = [
            (c.args[1]["before"], c.args[1]["points"])
            for c in self.f.db.begin.call_args_list
        ]
        self.assertEqual(batches, [(11, 49)])
        self.assertIn("11 → 60", self.f.db.finish.call_args.args[2])
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()
        self.assertTrue(all(c.args[0] == "F" for c in self.f.g.hold.call_args_list))
        self.assertEqual(self.f.g.hold.call_count, 49)
        self.f.nav.go.assert_not_called()

    def test_first_prompt_can_be_reacquired_with_one_small_move_at_confirmed_marker(
        self,
    ):
        self.f.prompt.side_effect = [False] * 6 + [True]
        self.f.marker.return_value = Marker(1290, 723, 4)
        self.assertEqual(self.f.run("月麻", True)["after"], 12)
        self.assertEqual(
            [c.args[:2] for c in self.f.g.hold.call_args_list],
            [("W", 0.16), ("F", 0.10)],
        )
        self.f.tracking.assert_called_once()

    def test_reordering_named_row_is_rechecked_before_f(self):
        self.f.prompt.side_effect = [False, True]
        self.f.select_prompt.return_value = True
        self.assertEqual(self.f.run("月麻", True)["after"], 12)
        self.f.select_prompt.assert_called_once()
        self.f.g.hold.assert_called_once_with("F", 0.10)

    def test_unconfirmed_first_target_is_order_local_without_any_pick_or_travel(self):
        self.f.prompt.return_value = False
        self.f.marker.return_value = Marker(1250, 720, 17)
        with self.assertRaises(PickupPromptChanged):
            self.f.run("月麻", True)
        self.f.g.hold.assert_not_called()
        self.f.db.begin.assert_not_called()
        self.f.nav.go.assert_not_called()

    def test_named_prompt_cannot_fall_back_to_a_different_axe_or_mining_row(self):
        self.f.prompt.side_effect = lambda frame, item, near: near
        self.f.marker.return_value = Marker(1240, 722, 2)
        with self.assertRaises(PickupPromptChanged):
            self.f.pick_prompt(
                "软木",
                dict(
                    prompt=True,
                    metres=2,
                    named=True,
                    candidate_marker=Marker(1240, 722, 2),
                ),
                self.sprite,
            )
        self.assertGreaterEqual(self.f.marker.call_count, 2)
        self.f.g.hold.assert_not_called()
        self.assertTrue(all(not c.args[2] for c in self.f.prompt.call_args_list))

    def test_generic_work_row_requires_two_fresh_matching_near_badges(self):
        self.f.prompt.side_effect = lambda frame, item, near: near
        self.f.candidate_pick.return_value = ("axe", "软木")
        self.f.marker.side_effect = [
            Marker(1250, 720, 15),
            Marker(1250, 720, 4),
            Marker(1252, 720, 3),
        ]
        self.assertTrue(
            self.f.pick_prompt(
                "软木",
                dict(
                    prompt=True,
                    metres=2,
                    named=False,
                    candidate_marker=Marker(1250, 720, 2),
                ),
                self.sprite,
            )[1]
        )
        self.f.prompt.assert_called_once()
        self.assertIs(self.f.prompt.call_args.args[2], True)
        self.assertEqual(self.f.marker.call_count, 3)

    def test_focus_stop_or_reset_during_prompt_recheck_preserves_pending_batch(self):
        for error in (FocusLost, StopRequested, GameDayChanged):
            with self.subTest(error=error):
                self.f.g.hold.reset_mock()
                self.f.prompt.side_effect = [True, error("中断")]
                with self.assertRaises(error):
                    self.f.run("月麻", pick=True, points=3)
                self.f.g.hold.assert_called_once_with("F", 0.10)
                self.f.db.finish.assert_not_called()

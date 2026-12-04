import unittest
from unittest.mock import Mock, patch

from merchant.combat import CombatEncounter
from merchant.field import Field, Marker, NavigationStall
from merchant.window import FocusLost, Stopped, StopRequested


class FieldAfterWaypoint(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        f = self.field
        self.sprite = object()
        f.tracking = Mock(return_value=(self.sprite, 7))
        f.select = Mock(return_value=(object(), dict(owned="10")))
        f.nav.wait.return_value = (object(), "world")
        f.prompt = Mock(return_value=False)
        f.combat = Mock()
        f.combat.resolve.return_value = "warning"
        f.approach = Mock(return_value={"prompt": True})
        f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        f.pick_prompt = Mock(return_value=(object(), False))
        f.next_field_marker = Mock(return_value=Marker(1500, 670, 28))
        self.choose = self.enterContext(patch("merchant.map_target.choose_nearer"))
        self.travel = self.enterContext(
            patch("merchant.field.MapEscape")
        ).return_value.relocate
        self.travel.return_value = "雾叶密林·星脉节点"

    def test_distant_target_checked_once_after_obstacle_and_before_pick(self):
        f = self.field
        f.approach.side_effect = [
            NavigationStall("受阻"),
            {"prompt": True},
            {"prompt": True},
        ]
        f.marker = Mock(side_effect=[Marker(1421, 680, x) for x in (932, 66, 930, 931)])
        with patch(
            "merchant.map_target.choose_alternative", side_effect=[False, True]
        ) as replacement:
            result = f.run("月麻", pick=True, points=2)
        self.assertEqual(result["points"], 2)
        self.assertEqual(replacement.call_count, 2)
        self.assertTrue(
            all(c.kwargs["reason"] == "地形受阻" for c in replacement.call_args_list)
        )
        self.choose.assert_not_called()
        self.travel.assert_called_once()
        self.assertEqual(f.tracking.call_count, 2)
        self.assertEqual(f.select.call_count, 1)

    def test_rejected_rows_survive_failed_transfer_but_clear_before_next_tracking_read(
        self,
    ):
        f = self.field
        rejected = {("pickup", "邻近材料")}
        f.rejected_picks["月麻"] = rejected.copy()
        f.approach.side_effect = NavigationStall("受阻")
        with patch("merchant.map_target.choose_alternative", return_value=False):
            self.travel.return_value = None
            with self.assertRaisesRegex(Stopped, "未能核实新的星脉"):
                f.run("月麻", pick=True)
            self.assertEqual(f.rejected_picks["月麻"], rejected)
            self.travel.return_value = "雾叶密林·星脉节点"
            f.tracking.side_effect = [(self.sprite, 7), StopRequested("新地图已到达")]
            with self.assertRaisesRegex(StopRequested, "新地图已到达"):
                f.run("月麻", pick=True)
        self.assertNotIn("月麻", f.rejected_picks)

    def test_only_successful_map_reselection_releases_old_row(self):
        f = self.field
        f.rejected_picks["月麻"] = {("pickup", "邻近材料")}
        f.stationary_distance = Mock(return_value=501)
        self.choose.side_effect = [False, True]
        f.check_waypoint_target("月麻", self.sprite)
        self.assertIn("月麻", f.rejected_picks)
        f.check_waypoint_target("月麻", self.sprite)
        self.assertNotIn("月麻", f.rejected_picks)

    def test_same_day_runner_recreation_preserves_rows_next_game_day_releases_them(
        self,
    ):
        f = self.field
        f.db.day = "2026-12-01"
        f.sync_rejected_pick_day()
        f.rejected_picks["月麻"] = {("pickup", "邻近材料")}
        resumed = Field(f.nav, f.db, Mock())
        self.assertIn("月麻", resumed.rejected_picks)
        resumed.tracking = Mock(return_value=(self.sprite, 10))
        f.db.day = "2026-12-02"
        out = resumed.run("月麻", pick=True, target_stock=10)
        self.assertEqual(out["points"], 0)
        self.assertNotIn("月麻", f.rejected_picks)

    def test_read_near_target_exact_threshold_and_unstable_or_wrong_badge_without_reopening_map(
        self,
    ):
        f = self.field
        for values in [
            [Marker(860, 640, 150), Marker(861, 640, 151)],
            [Marker(860, 640, 21), Marker(861, 640, 21)],
            [None] * 5,
            [Marker(860 + i * 80, 640, 950) for i in range(5)],
        ]:
            with self.subTest(values=values):
                f.marker = Mock(side_effect=values)
                f.check_waypoint_target("月麻", self.sprite)
                self.choose.assert_not_called()
                self.assertTrue(
                    all(c.args[1] is self.sprite for c in f.marker.call_args_list)
                )
                f.nav.go.assert_not_called()
                f.g.hold.assert_not_called()

    def test_two_confirmed_combat_retreats_trigger_one_post_transfer_check(self):
        f = self.field
        f.rejected_picks["月麻"] = {("pickup", "邻近材料")}
        at_tracking = []

        def track(*args, **kwargs):
            at_tracking.append("月麻" in f.rejected_picks)
            return self.sprite, 7

        f.tracking.side_effect = track
        f.approach.side_effect = [
            CombatEncounter(),
            CombatEncounter(),
            {"prompt": True},
        ]
        f.marker = Mock(side_effect=[Marker(1279, 713, 700), Marker(1279, 715, 701)])
        f.run("月麻", pick=True)
        self.assertEqual(f.combat.resolve.call_count, 2)
        self.assertEqual(at_tracking, [True, True, False])
        self.travel.assert_called_once_with()
        self.choose.assert_called_once_with(f, "月麻", self.sprite, 700)
        f.g.hold.assert_called_once_with("F", 0.10)

    def test_normal_start_native_handoff_and_focus_restart_do_not_reselect(self):
        f = self.field
        f.stationary_distance = Mock()
        f.run("月麻", pick=True, points=3)
        self.assertEqual(f.tracking.call_count, 1)
        f.stationary_distance.assert_not_called()
        self.travel.assert_not_called()
        self.choose.assert_not_called()

        f.tracking.reset_mock()
        f.approach.side_effect = [NavigationStall("受阻"), {"prompt": True}]
        with (
            patch(
                "merchant.map_target.choose_alternative",
                side_effect=[False, FocusLost("失焦")],
            ),
            self.assertRaises(FocusLost),
        ):
            f.run("月麻", pick=True)
        self.assertEqual(f.tracking.call_count, 2)
        f.stationary_distance.reset_mock()
        f.stationary_distance.side_effect = None
        with patch("merchant.map_target.choose_alternative", return_value=True):
            f.run("月麻", pick=True)
        f.stationary_distance.assert_not_called()
        self.choose.assert_not_called()
        self.travel.assert_called_once()

    def test_directional_encounter_selects_new_resource_before_approaching_again(self):
        f = self.field
        threat = CombatEncounter()
        threat.avoid_target = True
        events = []

        def arrive(*args):
            events.append("接近")
            if len(events) == 1:
                raise threat
            return {"prompt": True}

        f.approach.side_effect = arrive
        def escape(_encounter):
            events.append("已脱战")
            return "warning"

        f.combat.resolve.side_effect = escape
        with patch(
            "merchant.map_target.choose_alternative",
            side_effect=lambda *a, **k: events.append("换点") or True,
        ):
            out = f.run("月麻", pick=True, target_stock=8)
        self.assertEqual(events, ["接近", "已脱战", "换点", "接近"])
        self.assertGreaterEqual(out["after"], 8)
        f.g.hold.assert_called_once_with("F", 0.10)
        self.travel.assert_not_called()
        self.choose.assert_not_called()

    def test_unknown_alternative_after_transfer_keeps_hotspot_excluded_without_pickup(
        self,
    ):
        f = self.field
        f.unsafe_items.add("月麻")
        with patch(
            "merchant.map_target.choose_alternative", return_value=False
        ) as other:
            with self.assertRaisesRegex(NavigationStall, "有别于遇敌点"):
                f.run("月麻", pick=True, target_stock=20)
        self.assertEqual(other.call_count, 2)
        self.travel.assert_called_once()
        self.assertIn("月麻", f.unsafe_items)
        resumed = Field(f.nav, f.db, Mock())
        self.assertIn("月麻", resumed.unsafe_items)
        f.approach.assert_not_called()
        f.g.hold.assert_not_called()

    def test_interrupted_ground_work_meeting_absolute_stock_stops_without_reselecting(
        self,
    ):
        f = self.field
        encounter = CombatEncounter()
        encounter.avoid_target = True
        encounter.receipt, encounter.before, encounter.points = 90, 18, 0
        f.collect = Mock(side_effect=encounter)
        f.select = Mock(return_value=(None, {"owned": "20"}))
        with patch("merchant.map_target.choose_alternative") as other:
            out = f.run("软木", pick=True, target_stock=20, points=2)
        self.assertEqual(
            (out["before"], out["after"], out["collected"], out["points"]),
            (18, 20, 2, 0),
        )
        f.collect.assert_called_once()
        other.assert_not_called()
        self.travel.assert_not_called()

    def test_verified_interrupted_stock_preserves_all_prior_units_and_target_before_next_point(
        self,
    ):
        f = self.field
        encounter = CombatEncounter()
        encounter.avoid_target = True
        encounter.receipt, encounter.before, encounter.points = 90, 18, 7
        f.collect = Mock(
            side_effect=[
                encounter,
                dict(item="月麻", before=25, after=60, collected=35, points=35),
            ]
        )
        f.select = Mock(return_value=(None, {"owned": "25"}))
        out = f.run("月麻", pick=True, points=42, target_stock=60)
        self.assertEqual(
            (out["before"], out["after"], out["collected"], out["points"]),
            (18, 60, 42, 42),
        )
        retry = f.collect.call_args.kwargs
        self.assertEqual(
            (retry["points"], retry["target_stock"], retry["avoid_hotspot"]),
            (35, 60, True),
        )
        f.db.finish.assert_called_once_with(90, "verified", "战斗中断后库存 18 → 25")

    def test_insufficient_inventory_to_verify_seven_confirmed_pickups_preserves_receipt(
        self,
    ):
        f = self.field
        encounter = CombatEncounter()
        encounter.avoid_target = True
        encounter.receipt, encounter.before, encounter.points = 90, 18, 7
        f.collect = Mock(side_effect=encounter)
        f.select = Mock(return_value=(None, {"owned": "20"}))
        with self.assertRaisesRegex(Stopped, "保留流水"):
            f.run("月麻", pick=True, points=42, target_stock=60)
        f.db.finish.assert_not_called()
        f.collect.assert_called_once()
        self.travel.assert_not_called()

    def test_f8_and_failed_teleport_propagate_with_zero_picks(self):
        f = self.field
        f.approach.side_effect = NavigationStall("受阻")
        for err in (FocusLost("失焦"), StopRequested("F8")):
            self.travel.side_effect = err
            with (
                patch("merchant.map_target.choose_alternative", return_value=False),
                self.assertRaises(type(err)),
            ):
                f.run("月麻", pick=True)
        self.assertEqual(self.travel.call_count, 2)
        self.choose.assert_not_called()
        f.g.hold.assert_not_called()

import unittest
from unittest.mock import Mock, patch

from merchant.field import (
    Field,
    FieldTargetUnavailable,
    FlightOriginBlocked,
    Marker,
    NavigationStall,
    NodeProgress,
    NodeReadTimeout,
    PickupPromptChanged,
)
from merchant.window import Stopped


class TerrainRouteReplay(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), Mock())
        self.f.combat = Mock()
        self.f.db.day = "2026-11-30"
        self.f.nav.wait.return_value = object(), "world"
        self.stock = 27
        self.events = []
        self.f.tracking = Mock(side_effect=lambda *a, **k: ("sprite", self.stock))
        self.f.approach = Mock(return_value={"prompt": True, "named": True})
        self.f.prompt = Mock(return_value=False)
        self.f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        self.f.pick_prompt = Mock(return_value=(object(), False))
        self.f.next_field_marker = Mock(return_value=Marker(1310, 815, 19))
        self.f.select = Mock(
            side_effect=lambda *a: (object(), {"owned": str(self.stock)})
        )
        self.f.db.finish.side_effect = lambda index, status, detail: self.events.append(
            ("结算", detail)
        )
        self.f.harvest = Mock(side_effect=self.pick)
        self.waypoint = self.enterContext(patch("merchant.field.MapEscape"))
        self.other = self.enterContext(patch("merchant.map_target.choose_alternative"))

    def pick(self, *args):
        self.stock += 1

    def run_batch(self, **kwargs):
        return self.f.run("月麻", pick=True, points=100, target_stock=60, **kwargs)

    def test_trapped_departure_preserves_partial_inventory_then_transfers_without_blacklisting_tree(
        self,
    ):
        blocked = True

        def approach(*args):
            nonlocal blocked
            if self.stock == 28 and blocked:
                blocked = False
                raise FlightOriginBlocked("从屋檐侧退和升高均未移动")
            return {"prompt": True, "named": True}

        self.f.approach.side_effect = approach
        self.waypoint.return_value.relocate.return_value = "其他星脉"
        partial = self.run_batch()
        self.assertEqual((partial["before"], partial["after"]), (27, 28))
        route = self.f.gathering_routes["月麻"]
        self.assertTrue(route.origin_blocked)
        self.assertFalse(route.pins.needs_identity)
        self.assertEqual(route.pins.failed, [])
        self.waypoint.return_value.relocate.assert_not_called()
        self.f.check_waypoint_target = Mock()
        result = self.run_batch()
        self.assertEqual(result["after"], 60)
        self.waypoint.return_value.relocate.assert_called_once()
        self.other.assert_not_called()

    def test_trapped_flight_before_first_pick_changes_departure_instead_of_switching_tree(
        self,
    ):
        self.stock = 59
        self.f.approach.side_effect = [
            FlightOriginBlocked("原位未动"),
            {"prompt": True, "named": True},
        ]
        self.waypoint.return_value.relocate.return_value = "另一处星脉"
        self.f.check_waypoint_target = Mock()
        result = self.run_batch()
        self.assertEqual((result["before"], result["after"]), (59, 60))
        self.waypoint.return_value.relocate.assert_called_once()
        self.other.assert_not_called()
        self.f.harvest.assert_called_once()

    def test_watch_45_46_49_rechecks_after_cooldown_and_finishes_all_60(self):
        self.stock = 45
        interruptions = {
            46: PickupPromptChanged("交互提示与目标不符"),
            49: NavigationStall("74米，六十秒没有进一步接近"),
        }

        def approach(*args):
            if self.stock in interruptions:
                raise interruptions.pop(self.stock)
            return {"prompt": True, "named": True}

        self.f.approach.side_effect = approach
        self.other.return_value = False
        self.waypoint.return_value.relocate.side_effect = [
            "帝那图姆·简易节点",
            "迹影崖谷·星脉节点",
            "雾叶密林·星脉节点",
        ]
        now = [1000.0]
        with patch("merchant.field.time.monotonic", side_effect=lambda: now[0]):
            first = self.run_batch()
            # The transient prompt at 46 is reread on the same world marker.
            # Only the proven terrain obstruction at 49 closes this first batch.
            self.assertEqual(
                (first["before"], first["after"], first["points"]), (45, 49, 4)
            )
            with self.assertRaisesRegex(NavigationStall, "两个不同"):
                self.run_batch()
            route = self.f.gathering_routes["月麻"]
            self.assertTrue(route.blocked)
            self.assertTrue(route.pins.needs_identity)
            self.assertEqual(route.transfers, 2)
            searches = self.other.call_count
            reads = self.f.tracking.call_count
            now[0] += 15
            resumed = Field(self.f.nav, self.f.db, self.f.log)
            resumed.tracking = Mock()
            with self.assertRaisesRegex(FieldTargetUnavailable, "105 秒"):
                resumed.run("月麻", pick=True, points=100, target_stock=60)
            self.assertIs(resumed.gathering_routes["月麻"], route)
            resumed.tracking.assert_not_called()
            self.assertEqual(self.other.call_count, searches)
            self.assertEqual(self.f.tracking.call_count, reads)
            self.assertEqual(self.f.harvest.call_count, 4)
            now[0] += 106
            self.other.side_effect = [False, True]
            result = self.run_batch()
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (49, 60, 11)
        )
        self.assertIs(self.other.call_args.kwargs["history"], route.pins)
        self.assertEqual(
            self.waypoint.return_value.relocate.call_args.kwargs["excluded"],
            {"迹影崖谷·星脉节点"},
        )
        self.assertEqual(self.f.harvest.call_count, 15)
        self.assertEqual(self.f.db.finish.call_count, 2)

    def test_tracking_toggle_records_loss_of_old_pin_identity_only_when_reenabled(self):
        route = Mock()
        self.f.gathering_routes["月麻"] = route
        self.f.nav.wait.return_value = object(), "map"
        self.f.r.ocr.fields.return_value = {"target": "月麻追踪中"}
        self.assertTrue(self.f.confirm_tracking("月麻", Mock(), {"toggle": "取消追踪"}))
        route.pins.tracking_restarted.assert_not_called()
        self.assertTrue(self.f.confirm_tracking("月麻", Mock(), {"toggle": "追踪"}))
        route.pins.tracking_restarted.assert_called_once_with()
        self.f.nav.click.assert_called_once_with(1870, 1126)

    def test_watch_27_34_36_60_settles_before_both_retargets_and_does_not_retry_the_failed_marker(
        self,
    ):
        stops = [34, 36]
        blocked = False

        def approach(*args):
            nonlocal blocked
            if blocked:
                self.fail("已知受阻点被再次接近")
            if stops and self.stock == stops[0]:
                blocked = True
                stops.pop(0)
                raise NavigationStall("19米，无进一步接近")
            return {"prompt": True, "named": True}

        def switch(field, item, sprite, *, history, reason):
            nonlocal blocked
            self.assertTrue(blocked)
            self.assertEqual(reason, "地形受阻")
            self.events.append(("换点", self.stock))
            blocked = False
            return True

        self.f.approach.side_effect = approach
        self.other.side_effect = switch
        batches = [self.run_batch() for _ in range(3)]
        self.assertEqual(
            [(r["before"], r["after"]) for r in batches], [(27, 34), (34, 36), (36, 60)]
        )
        self.assertEqual(
            [e[0] for e in self.events], ["结算", "换点", "结算", "换点", "结算"]
        )
        self.assertEqual(self.f.harvest.call_count, 33)
        self.assertIs(
            self.other.call_args_list[0].kwargs["history"],
            self.other.call_args_list[1].kwargs["history"],
        )
        self.waypoint.assert_not_called()
        self.f.nav.go.assert_not_called()

    def test_checkpoint_during_approach_settles_before_more_input_and_leaves_target_eligible(
        self,
    ):
        clock = [0.0]

        def arrive(*args):
            if self.stock > 27:
                clock[0] = 3.0
                self.f.node_progress.observe(19, 0)
                self.fail("已到回执期限仍继续移动")
            return {"prompt": True}

        self.f.approach.side_effect = arrive
        with patch("merchant.field.time.monotonic", side_effect=lambda: clock[0]):
            result = self.run_batch(checkpoint_at=2.0)
        self.assertEqual((result["after"], result["points"]), (28, 1))
        self.assertFalse(self.f.gathering_routes["月麻"].blocked)
        self.f.db.finish.assert_called_once()
        self.other.assert_not_called()
        self.waypoint.assert_not_called()

    def test_named_f_arriving_at_fallback_is_used_before_opening_the_map(self):
        self.f.prompt.return_value = True
        self.stock = 59
        self.f.approach.side_effect = [NavigationStall("受阻"), {"prompt": True}]
        self.assertEqual(self.run_batch()["after"], 60)
        self.f.harvest.assert_called_once()
        self.other.assert_not_called()
        self.waypoint.assert_not_called()

    def test_unverified_batch_is_never_treated_as_permission_to_change_the_target(self):
        self.f.approach.side_effect = [{"prompt": True}, NavigationStall("19米受阻")]
        self.f.select.side_effect = lambda *a: (object(), {"owned": "27"})
        with self.assertRaises(Stopped):
            self.run_batch()
        self.f.db.finish.assert_not_called()
        self.other.assert_not_called()

    def test_unreadable_distance_timeout_settles_stock_without_marking_terrain_as_blocked(
        self,
    ):
        now = [0.0]
        with patch("merchant.field.time.monotonic", side_effect=lambda: now[0]):
            guard = NodeProgress(None)
            guard.observe(None, 0)
            now[0] = 61.0
            with self.assertRaises(NodeReadTimeout):
                guard.observe(None, 10)
        self.f.approach.side_effect = [{"prompt": True}, NodeReadTimeout("距离不清")]
        result = self.run_batch()
        self.assertEqual((result["after"], result["points"]), (28, 1))
        self.assertFalse(self.f.gathering_routes["月麻"].blocked)
        self.f.db.finish.assert_called_once()
        self.other.assert_not_called()

    def test_observed_19_metre_plateau_aborts_before_old_220_steps_and_gradual_progress_extends_route(
        self,
    ):
        clock = [0.0]
        with patch("merchant.field.time.monotonic", side_effect=lambda: clock[0]):
            guard = NodeProgress(None)
            guard.observe(22, 0)
            clock[0] = 3.0
            guard.observe(19, 1)
            for i in range(1, 16):
                clock[0] += 1.0
                guard.observe(None if i % 5 == 0 else 19, 1 + i * 0.4)
            clock[0] += 1.0
            with self.assertRaisesRegex(NavigationStall, "16 秒"):
                guard.observe(19, 7.4)
            guard = NodeProgress(None)
            for i in range(23):
                clock[0] += 6.0
                guard.observe(212 - 3 * i, 4 * i)

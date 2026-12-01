import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.engine import ReceiptPending
from merchant.field import Field, FieldTargetUnavailable, Marker, PickupFeedback
from merchant.window import FocusLost, Stopped


class VerifiedGatherPointCount(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.field.db.day = "2026-12-01"

    def test_sixteen_units_without_a_point_then_two_confirmed_single_points(self):
        field = self.field
        field.run = Mock(
            side_effect=[
                dict(before=9, after=25, collected=16, points=0),
                dict(before=25, after=37, collected=12, points=1),
                dict(before=37, after=45, collected=8, points=1),
            ]
        )
        self.assertEqual(
            field.gather_points("硬木", 2, 4, False),
            dict(item="硬木", before=9, after=45, collected=36, points=2),
        )
        self.assertEqual(
            field.run.call_args_list,
            [
                call("硬木", True, 4, False, points=n, verify_points=True)
                for n in (2, 2, 1)
            ],
        )
        self.assertNotIn("硬木", field.gathering_routes)

    def test_four_consecutive_batches_with_stock_only_stop_the_count(self):
        field = self.field
        field.run = Mock(
            side_effect=[
                dict(before=9 + i * 16, after=25 + i * 16, collected=16, points=0)
                for i in range(4)
            ]
        )
        with self.assertRaisesRegex(FieldTargetUnavailable, "四次.*64"):
            field.gather_points("硬木", 2)
        self.assertEqual(field.run.call_count, 4)
        self.assertTrue(all(c.kwargs["points"] == 2 for c in field.run.call_args_list))

    def mock_field_hud(self):
        f = self.field
        f.combat = Mock()
        f.tracking = Mock(side_effect=lambda *a, **kw: ("sprite", self.stock))
        f.approach = Mock(return_value={"prompt": True, "named": True})
        f.pick_prompt = Mock(return_value=(object(), False))
        f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "月麻"]}
        )
        self.stock = 9
        f.select = Mock(side_effect=lambda item: (object(), {"owned": str(self.stock)}))

        def hold(key, _):
            self.assertEqual(key, "F")
            self.stock += 1

        f.g.hold.side_effect = hold
        f.db.begin.side_effect = [259, 260]

    def test_rechecks_same_node_in_place_then_requires_an_alternative_before_another_f(
        self,
    ):
        self.mock_field_hud()
        f = self.field
        f.next_field_marker = Mock(
            side_effect=[
                PickupFeedback.UNKNOWN,
                PickupFeedback.SAME,
                Marker(1490, 820, 16),
            ]
        )

        def alternative(fac, item, sprite, *, history, reason, leaving_interaction):
            self.assertIs(fac, f)
            self.assertEqual(
                (item, sprite, reason), ("月麻", "sprite", "采后未确认换点")
            )
            self.assertTrue(leaving_interaction)
            self.assertTrue(f.gathering_routes[item].blocked)
            self.assertEqual(f.next_field_marker.call_count, 2)
            self.assertEqual(f.g.hold.call_count, 1)
            self.assertEqual(f.db.finish.call_count, 1)
            return True

        with patch(
            "merchant.map_target.choose_alternative", side_effect=alternative
        ) as choose:
            result = f.gather_points("月麻", 1)
        choose.assert_called_once()
        self.assertEqual(
            result, dict(item="月麻", before=9, after=11, collected=2, points=1)
        )
        self.assertEqual(f.g.hold.call_count, 2)
        self.assertEqual(f.next_field_marker.call_count, 3)
        self.assertNotIn("月麻", f.gathering_routes)

    def test_guard_and_pending_receipt_interrupt_without_a_replacement_batch(self):
        for error in (FocusLost("窗口失焦"), ReceiptPending("流水尚未对账")):
            with self.subTest(error=type(error).__name__):
                self.field.run = Mock(side_effect=error)
                with self.assertRaises(type(error)):
                    self.field.gather_points("月麻", 2)
                self.field.run.assert_called_once()
                self.field.g.hold.assert_not_called()

    def test_uncertain_short_handoff_can_guide_without_counting_or_opening_map(self):
        self.mock_field_hud()
        field = self.field
        old = Marker(1205, 1013, 1)
        nearby = Marker(942, 681, 5)
        field.approach.return_value["pick_marker"] = old
        field.nav.wait.return_value = (object(), "world")
        field.marker = Mock(return_value=nearby)
        field.next_field_marker = Mock(
            side_effect=[
                PickupFeedback.UNKNOWN,
                PickupFeedback.UNKNOWN,
                nearby,
                Marker(1250, 665, 18),
            ]
        )
        with patch("merchant.map_target.choose_alternative") as choose:
            result = field.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 3))
        self.assertEqual(field.g.hold.call_count, 3)
        self.assertEqual(
            field.db.record_gather_point.call_args_list, [call(259, 1), call(259, 2)]
        )
        field.tracking.assert_called_once()
        field.select.assert_called_once()
        choose.assert_not_called()

    def test_stale_or_flickering_world_badge_is_not_a_followable_destination(self):
        field = self.field
        old = Marker(1205, 1013, 1)
        field.nav.wait.return_value = (object(), "world")
        for readings in (
            [old] * 3,
            [None, Marker(942, 681, 5), None],
            [Marker(942, 681, 5), Marker(1400, 600, 5), None],
        ):
            field.marker = Mock(side_effect=readings)
            self.assertFalse(field.can_follow_world_marker(object(), old))

    def test_equally_near_shifted_badge_can_guide_only_after_old_f_row_clears(self):
        field = self.field
        field.nav.wait.return_value = (object(), "world")
        field.marker = Mock(return_value=Marker(1510, 950, 2))
        origin = Marker(1250, 840, 2)
        for offset, expected in ((None, True), (0, False)):
            field.prompt_key_offset = Mock(return_value=offset)
            self.assertEqual(field.can_follow_world_marker(object(), origin), expected)

    def test_temporarily_hidden_two_metre_badge_with_tree_camera_drift_is_not_a_new_point(self):
        self.mock_field_hud()
        field = self.field
        # The two positions were observed around a single Xinye chop in nearby-wood-91d9dc73.
        field.approach.return_value["pick_marker"] = Marker(1233, 809, 2)
        field.next_field_marker = Mock(return_value=PickupFeedback.CLEARED)
        field.stationary_marker = Mock(return_value=Marker(1296, 833, 2))
        field.can_follow_world_marker = Mock(return_value=False)
        result = field.run("硬木", pick=True, points=2, verify_points=True)
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        field.db.record_gather_point.assert_not_called()
        self.assertEqual(field.g.hold.call_count, 1)

    def test_delayed_next_world_badge_after_clear_keeps_the_batch_open(self):
        self.mock_field_hud()
        field = self.field
        field.approach.return_value["pick_marker"] = Marker(1205, 1013, 1)
        field.next_field_marker = Mock(return_value=PickupFeedback.CLEARED)
        field.stationary_marker = Mock(return_value=Marker(890, 710, 6))
        with patch("merchant.map_target.choose_alternative") as choose:
            result = field.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        field.stationary_marker.assert_called_once_with(
            "sprite", samples=8, require_distance=False
        )
        field.tracking.assert_called_once()
        field.select.assert_called_once()
        choose.assert_not_called()

    def replay_68m_loss(self):
        self.mock_field_hud()
        f = self.field
        self.stock = 25
        f.db.begin.side_effect = [263, 264]
        f.nav.wait.return_value = Image.new("RGB", (2560, 1440)), "world"
        f.marker = Mock(return_value=None)
        f.has_prompt_key = Mock(return_value=False)
        arrived = {"prompt": True, "named": True}

        def approach(*args):
            if f.approach.call_count == 2:
                f.db.record_gather_point.assert_called_once_with(263, 1)
                return Field.approach(f, "硬木", "sprite", flight=False, pick=True)
            if f.approach.call_count == 3:
                f.db.finish.assert_called_once()
                self.assertEqual(f.db.finish.call_args.args[:2], (263, "verified"))
            return arrived.copy()

        def fell(key, _):
            self.assertEqual(key, "F")
            self.stock += 16

        f.g.hold.side_effect = fell
        f.approach.side_effect = approach
        f.next_field_marker = Mock(
            side_effect=[Marker(1480, 800, 68), PickupFeedback.CLEARED]
        )

    def test_68m_handoff_then_actual_lost_marker_settles_first_and_retracks_only_one(
        self,
    ):
        self.replay_68m_loss()
        f = self.field
        result = f.gather_points("硬木", 2)
        self.assertEqual(
            result, dict(item="硬木", before=25, after=57, collected=32, points=2)
        )
        self.assertEqual(
            f.db.record_gather_point.call_args_list, [call(263, 1), call(264, 1)]
        )
        self.assertEqual(
            [c.args[1]["points"] for c in f.db.begin.call_args_list], [2, 1]
        )
        self.assertEqual(f.g.hold.call_args_list, [call("F", 0.10)] * 2)
        self.assertEqual(f.g.turn.call_count, 3)
        self.assertEqual(f.tracking.call_args_list, [call("硬木"), call("硬木")])

    def test_lost_marker_and_unconfirmed_stock_preserve_proved_point_and_pending_receipt(
        self,
    ):
        self.replay_68m_loss()
        f = self.field
        f.select.return_value = (None, {"owned": "25"})
        f.select.side_effect = None
        with self.assertRaisesRegex(Stopped, "库存尚未核对"):
            f.gather_points("硬木", 2)
        f.db.begin.assert_called_once()
        f.db.record_gather_point.assert_called_once_with(263, 1)
        f.db.finish.assert_not_called()
        f.g.hold.assert_called_once_with("F", 0.10)

    def test_inconclusive_post_pick_inventory_keeps_the_actual_receipt_pending(self):
        self.mock_field_hud()
        f = self.field
        f.next_field_marker = Mock(return_value=PickupFeedback.UNKNOWN)
        f.select = Mock(return_value=(object(), {"owned": ""}))
        with (
            patch("merchant.map_target.choose_alternative") as choose,
            self.assertRaises(Stopped),
        ):
            f.gather_points("月麻", 1)
        f.db.begin.assert_called_once()
        f.db.finish.assert_not_called()
        f.g.hold.assert_called_once_with("F", 0.10)
        choose.assert_not_called()

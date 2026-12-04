import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from merchant.combat import CombatEncounter
from merchant.engine import Runner
from merchant.field import Field, Marker, PickupFeedback


class FieldStockTarget(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(
            nav=Mock(),
            db=Mock(),
            log=Mock(),
            cfg={},
            tick=Mock(),
            check_day=Mock(),
            field_yields={},
        )
        self.field = Field(self.runner.nav, self.runner.db, self.runner.log)
        self.stock = 0
        self.drop = 1
        self.field.select = Mock(side_effect=self.select)
        self.field.combat = Mock()
        self.field.approach = Mock(return_value={"prompt": True})
        self.field.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        self.field.pick_prompt = Mock(return_value=(object(), False))
        self.field.next_field_marker = Mock(return_value=Marker(1400, 500, 13))
        self.field.g.hold.side_effect = self.pick
        self.field.db.begin.return_value = 41
        self.enterContext(patch("merchant.engine.Field", return_value=self.field))
        self.sprite = self.enterContext(patch("merchant.field.Sprite"))

    def select(self, item):
        return object(), dict(name=item, owned=str(self.stock), toggle="取消追踪")

    def pick(self, key, seconds):
        self.assertEqual(key, "F")
        self.stock += self.drop

    def supply(self, have, target, item="月麻"):
        return Runner.gather_shortage(
            self.runner,
            SimpleNamespace(item=item, missing=target - have, target=target),
        )

    def test_confirmed_existing_stock_skips_tracking_travel_receipt_and_first_pick(
        self,
    ):
        self.runner.cfg.update(gather_nodes=100, gather_targets="月麻")
        self.stock = 65
        self.assertEqual(
            self.supply(10, 60),
            dict(item="月麻", before=65, after=65, collected=0, points=0),
        )
        self.assertEqual(self.field.select.call_count, 2)
        self.field.nav.go.assert_not_called()
        self.field.approach.assert_not_called()
        self.field.db.begin.assert_not_called()
        self.field.g.hold.assert_not_called()
        self.sprite.assert_not_called()

    def test_increased_stock_caps_actual_inputs_and_persists_absolute_target(self):
        self.runner.cfg.update(gather_nodes=1, gather_targets="软木")
        self.stock = 58
        result = self.supply(10, 60)
        self.assertEqual(
            (result["collected"], result["points"], self.field.g.hold.call_count),
            (2, 2, 2),
        )
        self.field.db.begin.assert_called_once_with(
            "field_gather",
            dict(
                item="月麻",
                before=58,
                work=False,
                points=2,
                target_stock=60,
                first_pick=self.field.first_pick_evidence.return_value,
            ),
        )

    def test_decreased_stock_grows_first_batch_without_extra_tracker_visit(self):
        self.stock = 3
        result = self.supply(54, 60)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (3, 60, 57)
        )
        self.field.db.begin.assert_called_once()
        self.field.nav.go.assert_called_once_with("world")

    def test_stock_can_drop_between_the_initial_two_catalogue_reads(self):
        self.stock = 60
        reads = 0

        def changing(item):
            nonlocal reads
            reads += 1
            if reads == 2:
                self.stock -= 3
            return self.select(item)

        self.field.select.side_effect = changing
        self.assertEqual(self.supply(30, 60)["points"], 3)

    def test_next_batch_resizes_from_its_own_stock_read(self):
        self.stock = 5
        reads = 0

        def other_income(item):
            nonlocal reads
            reads += 1
            if reads == 3:
                self.stock += 44
            return self.select(item)

        self.field.select.side_effect = other_income
        result = self.supply(2, 150)
        self.assertEqual(
            [args.args[1]["points"] for args in self.field.db.begin.call_args_list],
            [100, 1],
        )
        self.assertEqual(
            (result["after"], result["points"], result["collected"]), (150, 101, 101)
        )

    def test_last_tree_can_bring_more_than_the_required_stock(self):
        self.stock = 58
        self.drop = 7
        self.runner.field_yields["软木"] = 7
        result = self.supply(2, 60, "软木")
        self.assertEqual((result["after"], result["points"]), (65, 1))
        self.assertEqual(self.field.g.hold.call_count, 1)

    def test_first_trees_share_one_receipt_before_sizing_from_actual_yield(self):
        self.drop = 10
        result = self.supply(0, 90, "硬木")
        batches = [c.args[1]["points"] for c in self.field.db.begin.call_args_list]
        self.assertEqual(batches, [4, 5])
        self.assertEqual((result["points"], result["after"]), (9, 90))
        self.assertEqual(self.field.select.call_count, 4)

    def test_first_batch_respects_small_live_shortage_for_an_unknown_ground_yield(self):
        self.stock = 98
        self.drop = 7
        result = self.supply(2, 100, "硬木")
        self.assertEqual((result["points"], result["after"]), (1, 105))
        self.assertEqual(self.field.g.hold.call_count, 1)

    def test_stock_receipts_at_same_pin_do_not_change_yield_or_interrupt_supply(self):
        self.stock = 157
        self.field.next_field_marker.return_value = PickupFeedback.SAME
        result = self.supply(157, 160, "硬木")
        self.assertEqual(
            (result["before"], result["after"], result["collected"], result["points"]),
            (157, 160, 3, 0),
        )
        self.assertNotIn("硬木", self.runner.field_yields)
        self.assertEqual(self.field.g.hold.call_count, 3)
        self.assertTrue(
            all(
                c.args[1]["target_stock"] == 160
                for c in self.field.db.begin.call_args_list
            )
        )
        self.assertNotIn(
            ("orders",), [c.args for c in self.field.nav.go.call_args_list]
        )

    def test_one_thousand_confirmed_switches_need_only_batch_inventory_receipts(self):
        self.stock = 11
        result = self.supply(11, 1014)
        self.assertEqual(
            (result["points"], result["collected"], result["after"]), (1003, 1003, 1014)
        )
        self.assertEqual(
            [c.args[1]["points"] for c in self.field.db.begin.call_args_list],
            [100] * 10 + [3],
        )
        self.assertEqual(self.field.db.finish.call_count, 11)
        self.assertLessEqual(self.field.select.call_count, 44)
        self.assertNotIn(
            ("orders",), [c.args for c in self.field.nav.go.call_args_list]
        )

    def test_combat_receipt_that_meets_target_never_starts_a_second_pick(self):
        self.stock = 56
        self.drop = 4
        self.field.next_field_marker.side_effect = CombatEncounter()
        result = self.supply(10, 60)
        self.assertEqual((result["after"], result["points"]), (60, 0))
        self.assertEqual(self.field.g.hold.call_count, 1)
        self.field.combat.resolve.assert_called_once()
        self.field.db.begin.assert_called_once()

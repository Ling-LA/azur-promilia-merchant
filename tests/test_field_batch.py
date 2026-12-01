import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.combat import CombatEncounter
from merchant.field import Field, GatheringRoute, Marker, Sprite
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Stopped


class FieldBatch(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        field = self.field
        field.combat = Mock()
        field.tracking = Mock(return_value=("月麻图标", 7))
        field.approach = Mock(return_value={"prompt": True, "metres": 2})
        field.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        field.pick_prompt = Mock(return_value=(Image.new("RGB", (2560, 1440)), False))
        field.next_field_marker = Mock(return_value=Marker(1540, 620, 25))
        field.select = Mock(return_value=(None, {"owned": "10"}))
        field.db.begin.return_value = 9

    def test_three_points_use_one_tracker_and_one_stock_receipt(self):
        hook = Mock()
        result = self.field.run("月麻", pick=True, points=3, before_pick=hook)
        self.assertEqual((result["points"], result["collected"]), (3, 3))
        self.field.tracking.assert_called_once_with("月麻")
        self.field.select.assert_called_once_with("月麻")
        self.field.nav.go.assert_not_called()
        self.field.db.begin.assert_called_once()
        self.field.db.finish.assert_called_once()
        self.assertEqual(self.field.g.hold.call_args_list, [call("F", 0.10)] * 3)
        self.assertEqual(hook.call_count, 3)

    def test_time_checkpoint_closes_at_a_verified_point(self):
        result = self.field.run("月麻", pick=True, points=3, checkpoint_at=0)
        self.assertEqual(result["points"], 1)
        # A node may grant several units.
        self.assertEqual(result["collected"], 3)
        self.field.g.hold.assert_called_once_with("F", 0.10)
        self.field.select.assert_called_once()

    def test_budget_between_picks_retains_the_batch_and_issues_no_second_input(self):
        hook = Mock(side_effect=[None, Stopped("操作预算")])
        with self.assertRaisesRegex(Stopped, "操作预算"):
            self.field.run("月麻", pick=True, points=3, before_pick=hook)
        self.field.g.hold.assert_called_once_with("F", 0.10)
        self.field.db.begin.assert_called_once_with(
            "field_gather",
            {
                "item": "月麻",
                "before": 7,
                "work": False,
                "points": 3,
                "first_pick": self.field.first_pick_evidence.return_value,
            },
        )
        self.field.db.finish.assert_not_called()

    def test_unconfirmed_handoff_only_adds_the_material_proved_by_stock(self):
        self.field.next_field_marker.return_value = None
        self.field.select.return_value = (None, {"owned": "8"})
        result = self.field.run("月麻", pick=True, points=3)
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        self.field.g.hold.assert_called_once_with("F", 0.10)

    def test_net_stock_must_cover_every_reported_point(self):
        self.field.select.return_value = (None, {"owned": "9"})
        with self.assertRaisesRegex(Stopped, "库存尚未核对"):
            self.field.run("月麻", pick=True, points=3)
        self.field.db.finish.assert_not_called()

    def test_old_enemy_probe_counts_separate_verified_receipts_for_its_material(self):
        f = self.field
        route = GatheringRoute("2026-12-01", 219)
        f.gathering_routes["硬木"] = route
        history = route.pins
        history.mark_failed("遇敌")
        history.displaced()
        f.select.return_value = None, {"owned": "67"}
        f.finish_batch("月麻", 64, 30, 1, "")
        with self.assertRaises(Stopped):
            f.finish_batch("硬木", 67, 31, 1, "")
        self.assertEqual(history.unlocated[0].verified_batches, 0)
        f.finish_batch("硬木", 64, 32, 1, "")
        self.assertIsNone(history.hostile_trial_reason())
        f.select.return_value = None, {"owned": "82"}
        f.finish_batch("硬木", 67, 33, 2, "")
        self.assertIsNotNone(history.hostile_trial_reason())
        self.assertIsNone(history.hostile_trial_reason(require_elapsed=True))

    def test_combat_between_nodes_settles_prior_stock_then_resumes_same_item(self):
        self.field.approach.side_effect = [
            {"prompt": True, "metres": 2},
            CombatEncounter(),
            {"prompt": True, "metres": 1},
            {"prompt": True, "metres": 2},
        ]
        self.field.tracking.side_effect = [("月麻图标", 7), ("月麻图标", 8)]
        self.field.select.side_effect = [
            (None, {"owned": "8"}),
            (None, {"owned": "10"}),
        ]
        self.field.db.begin.side_effect = [9, 10]
        result = self.field.run("月麻", pick=True, points=3)
        self.assertEqual((result["points"], result["collected"]), (3, 3))
        self.field.combat.retreat.assert_called_once()
        self.assertEqual(self.field.g.hold.call_args_list, [call("F", 0.10)] * 3)
        self.assertEqual(self.field.tracking.call_args_list, [call("月麻")] * 2)
        self.assertEqual(self.field.db.finish.call_count, 2)

    def test_wood_health_must_finish_before_next_marker_or_movement(self):
        frame = self.field.pick_prompt.return_value[0]
        self.field.pick_prompt.return_value = (frame, True)
        self.field.g.frame.return_value = frame
        with (
            patch(
                "merchant.field.health_bars",
                side_effect=[
                    [],
                    [(1210, 415, 80)],
                    [(1210, 415, 45)],
                    [(1210, 415, 45)],
                ],
            ),
            patch("merchant.field.time.monotonic", side_effect=[0, 2, 4, 91]),
        ):
            with self.assertRaisesRegex(Stopped, "作业结束状态未核实"):
                self.field.run("软木", pick=True, points=2)
        self.field.g.hold.assert_called_once_with("F", 0.10)
        self.field.approach.assert_called_once()
        self.field.next_field_marker.assert_not_called()
        self.field.db.finish.assert_not_called()


class AdjacentNodeReplay(unittest.TestCase):
    def test_one_of_two_named_rows_disappears_and_tracking_shifts_to_the_other(self):
        directory = ROOT / "data" / "calibration"
        names = ("field-chain-before-2", "field-chain-after-2", "field-chain-stock")
        if not all((directory / (name + ".png")).is_file() for name in names):
            self.skipTest("需要两株相邻月麻的实机样本")
        frames = []
        for name in names:
            with Image.open(directory / (name + ".png")) as image:
                frames.append(image.convert("RGB"))
        before, after, stock = frames
        ocr = OCR()
        self.addCleanup(ocr.close)
        nav = Navigation(Mock(), Reader(ocr))
        field = Field(nav, Mock())
        sprite = Sprite(stock)
        nav.wait = Mock(return_value=(after, "world"))
        self.assertEqual(field.interaction_count(before, "月麻"), 2)
        self.assertEqual(field.interaction_count(after, "月麻"), 1)
        self.assertTrue(field.prompt(after, "月麻"))
        following = field.next_field_marker("月麻", sprite, before)
        self.assertIsNotNone(following)
        self.assertLess(following.x, 1200)

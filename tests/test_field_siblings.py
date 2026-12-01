import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.field import Field, FieldTargetUnavailable, Marker, PickupFeedback, Sprite
from merchant.interaction_siblings import layout
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader


class AdjacentTrees(unittest.TestCase):
    row = ("axe", "欣叶树")

    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).parent / "fixtures"
        cls.two = Image.new("RGB", (2560, 1440), (37, 52, 34))
        with Image.open(fixtures / "wood-xinye-user-rows.webp") as crop:
            cls.two.paste(crop, (1390, 714))
        with Image.open(fixtures / "wood-xinye-user-hardwood-marker.webp") as crop:
            cls.two.paste(crop, (1202, 883))
        cls.single = cls.two.copy()
        cls.single.paste((37, 52, 34), (1390, 796, 1840, 872))
        cls.rotated = cls.single.copy()
        cls.rotated.paste(cls.two.crop((1390, 796, 1840, 872)), (1390, 652))
        cls.catalog = Image.new("RGB", cls.two.size)
        with Image.open(fixtures / "hardwood-portrait.png") as crop:
            cls.catalog.paste(crop, (1688, 288))
        cls.sprite = Sprite(cls.catalog)
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, Reader(self.ocr))
        self.field = Field(self.nav, Mock(), Mock())
        self.field.combat = Mock()
        self.field.flying = Mock(return_value=False)
        self.field.wait_for_work = Mock(side_effect=self.work)
        self.field.db.day = "2026-12-01"
        self.field.db.begin.side_effect = [263, 264]
        self.screen = self.two
        self.stock = 9
        self.after_first = self.single
        self.nav.wait = Mock(side_effect=lambda *_: (self.screen, "world"))
        self.game.frame.side_effect = lambda: self.screen
        self.game.hold.side_effect = self.fell
        self.field.tracking = Mock(side_effect=lambda *_: (self.sprite, self.stock))
        self.field.select = Mock(
            side_effect=lambda *_: (self.catalog, {"owned": str(self.stock)})
        )
        self.field.next_field_marker = Mock(
            side_effect=[
                PickupFeedback.SAME,
                PickupFeedback.SAME,
                Marker(1410, 843, 68),
            ]
        )

    def work(self, item, health, receipt):
        health.finished = True
        health.high, health.low = 71, 28

    def fell(self, key, seconds):
        self.assertEqual((key, seconds), ("F", 0.1))
        self.stock += 16
        if self.game.hold.call_count == 1:
            self.screen = self.after_first
        else:
            self.field.db.finish.assert_not_called()
            self.field.select.assert_not_called()
            self.assertEqual(self.field.db.record_gather_point.call_count, 0)

    def assert_two_actions_one_point(self):
        result = self.field.gather_points("硬木", 1)
        self.assertEqual(
            result, dict(item="硬木", before=9, after=41, collected=32, points=1)
        )
        self.assertEqual(self.game.hold.call_count, 2)
        self.field.db.finish.assert_called_once()
        self.field.tracking.assert_called_once_with("硬木")
        self.field.select.assert_called_once_with("硬木")
        self.field.db.record_gather_point.assert_called_once_with(263, 1)

    def test_actual_two_rows_promote_into_one_and_only_world_switch_counts(self):
        self.assertEqual(self.field.marker(self.two, self.sprite), Marker(1267, 953, 1))
        self.assertEqual(layout(self.field, self.two, self.row), (0, 1))
        self.assertEqual(layout(self.field, self.single, self.row), (0, 0))
        self.assert_two_actions_one_point()
        self.game.wheel.assert_not_called()
        observations = [
            c.args[1]["first_pick"]["same_rows"]
            for c in self.field.db.begin.call_args_list
        ]
        self.assertEqual(observations, [[0, 1]])

    def test_middle_of_three_rows_can_harvest_both_survivors_before_settlement(self):
        # Reuse the photographed selected and unselected Xinye captions in three slots.
        three = self.two.copy()
        three.paste(self.rotated.crop((1390, 652, 1840, 728)), (1390, 652))
        self.assertEqual(layout(self.field, three, self.row), (1, 1))
        for remaining in (self.rotated, self.two):
            with self.subTest(surviving_layout=layout(self.field, remaining, self.row)):
                self.screen = three
                states = iter((remaining, self.single, self.single))
                self.field.db.reset_mock()
                self.field.db.begin.side_effect = [263]
                self.field.select.reset_mock()
                self.field.tracking.reset_mock()
                self.game.hold.reset_mock()
                self.field.next_field_marker.side_effect = [
                    *([PickupFeedback.SAME] * 4), Marker(1410, 843, 68)
                ]

                def fell(key, secs):
                    self.assertEqual((key, secs), ("F", 0.1))
                    self.field.select.assert_not_called()
                    self.assertEqual(self.field.db.record_gather_point.call_count, 0)
                    self.stock += 1
                    self.screen = next(states)

                self.game.hold.side_effect = fell
                result = self.field.gather_points("硬木", 1)
                self.assertEqual((result["points"], result["collected"]), (1, 3))
                self.assertEqual(self.game.hold.call_count, 3)
                self.field.select.assert_called_once()
                self.field.tracking.assert_called_once()
                self.field.db.record_gather_point.assert_called_once_with(263, 1)
                self.game.wheel.assert_not_called()

    def test_two_identical_rows_require_a_new_selected_rank_after_scroll(self):
        self.after_first = self.two

        def scroll(steps):
            self.assertEqual(steps, -1)
            self.field.select.assert_not_called()
            self.screen = self.rotated

        self.game.wheel.side_effect = scroll
        self.assertEqual(layout(self.field, self.rotated, self.row), (1, 0))
        self.assert_two_actions_one_point()
        self.game.wheel.assert_called_once_with(-1)
        self.assertEqual(layout(self.field, self.screen, self.row), (1, 0))

    def test_invisible_scroll_is_reversed_and_another_map_point_required(self):
        self.after_first = self.two
        with patch(
            "merchant.map_target.choose_alternative",
            side_effect=FieldTargetUnavailable("已改查其他点"),
        ):
            with self.assertRaisesRegex(FieldTargetUnavailable, "已改查其他点"):
                self.field.gather_points("硬木", 1)
        self.assertEqual(self.game.wheel.call_args_list, [call(-1), call(1)])
        self.game.hold.assert_called_once()
        self.field.db.record_gather_point.assert_not_called()

    def test_promoted_option_replaced_before_f_settles_only_the_first_pick(self):
        self.game.frame.side_effect = lambda: (
            self.two if self.game.hold.call_count else self.screen
        )
        with patch(
            "merchant.map_target.choose_alternative",
            side_effect=FieldTargetUnavailable("换点复核"),
        ):
            with self.assertRaisesRegex(FieldTargetUnavailable, "换点复核"):
                self.field.gather_points("硬木", 1)
        self.assertEqual(
            [c.args[1] for c in self.field.db.finish.call_args_list],
            ["verified"],
        )
        self.game.hold.assert_called_once()
        self.field.db.record_gather_point.assert_not_called()

    def test_another_resource_in_the_lower_slot_does_not_prove_promotion(self):
        self.after_first = self.single.copy()
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-autumn-axe.png"
        ) as other:
            self.after_first.paste(other.crop((120, 9, 445, 78)), (1520, 795))
        with patch(
            "merchant.map_target.choose_alternative",
            side_effect=FieldTargetUnavailable("换点复核"),
        ):
            with self.assertRaisesRegex(FieldTargetUnavailable, "换点复核"):
                self.field.gather_points("硬木", 1)
        self.game.hold.assert_called_once()
        self.game.wheel.assert_not_called()

    def test_rejection_distinguishes_first_and_second_occurrence(self):
        self.assertTrue(self.field.reject_pick("硬木", self.two))
        self.assertTrue(self.field.row_rejected("硬木", self.two))
        self.assertFalse(self.field.row_rejected("硬木", self.two, 72))
        self.assertEqual(
            self.field.candidate_pick(self.two, "硬木", True, 72), self.row
        )

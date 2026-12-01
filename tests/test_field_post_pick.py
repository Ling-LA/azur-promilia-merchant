import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.engine import GameDayChanged
from merchant.field import Field, Marker, PickupFeedback, Sprite
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.world_motion import MotionEvidence
from merchant.window import Stopped


class PostPickMarkerReplay(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.old = Marker(1300, 810, 3)
        self.next = Marker(1480, 790, 3)
        self.frame = Image.new("RGB", (2560, 1440))
        self.field.nav.wait.return_value = self.frame, "world"
        self.motion = self.enterContext(
            patch(
                "merchant.field.world_motion",
                return_value=MotionEvidence("still", 0, 5),
            )
        )
        self.register = self.enterContext(
            patch("merchant.world_motion.marker_displacement", return_value=None)
        )

    def read(self, observations, guard=None):
        self.field.marker = Mock(
            side_effect=[self.old, guard or self.old, *observations]
        )
        return self.field.next_field_marker(
            "月麻", object(), self.frame, reference=self.frame
        )

    def test_one_different_observation_and_brief_disappearance_do_not_switch(self):
        self.assertIs(
            self.read([self.next, None, None, self.old, self.old, self.old, self.old]),
            PickupFeedback.SAME,
        )

    def test_only_persistently_absent_world_badge_qualifies_as_cleared(self):
        self.assertIs(self.read([None] * 7), PickupFeedback.CLEARED)
        self.assertIs(self.read([self.old] * 4 + [None] * 3), PickupFeedback.UNKNOWN)
        self.motion.return_value = MotionEvidence("changed", 8, 5)
        self.assertIs(self.read([None] * 7), PickupFeedback.UNKNOWN)

    def test_camera_rotation_alone_does_not_switch_to_identical_resource_portrait(self):
        self.motion.return_value = MotionEvidence("changed", 25, 5)
        self.register.return_value = 3
        self.assertIs(self.read([self.next] * 7), PickupFeedback.UNKNOWN)
        self.assertGreater(self.register.call_count, 0)

    def test_two_stable_changed_locations_confirm_new_badge_without_readable_range(
        self,
    ):
        new = Marker(1490, 810, None)
        self.assertEqual(
            self.read([new, Marker(1495, 814, None)]), Marker(1495, 814, None)
        )
        self.assertEqual(self.field.nav.wait.call_count, 2)

    def test_range_change_requires_consistent_observations_before_and_after_f(self):
        self.motion.return_value = MotionEvidence("changed", 40, 5)
        far = Marker(self.old.x, self.old.y, 25)
        self.assertEqual(self.read([far, far]), far)
        self.assertIs(
            self.read([far] * 7, guard=Marker(self.old.x, self.old.y, 119)),
            PickupFeedback.UNKNOWN,
        )

    def test_one_range_beyond_switch_threshold_cannot_supply_a_second_point(self):
        close = Marker(self.old.x, self.old.y, 7)
        one_far = Marker(self.old.x, self.old.y, 9)
        self.assertIs(
            self.read(
                [close, one_far, self.old, self.old, self.old, self.old, self.old]
            ),
            PickupFeedback.SAME,
        )

    def test_the_confirmed_f_marker_anchors_the_comparison_in_a_crowded_view(self):
        self.field.marker = Mock(side_effect=[self.old, self.next, self.next])
        self.assertEqual(
            self.field.next_field_marker(
                "硬木", object(), self.frame, reference=self.frame, origin=self.old
            ),
            self.next,
        )
        self.assertEqual(self.field.marker.call_args_list[0].args[-1], self.old)

    def test_no_initial_target_cannot_prove_that_one_disappeared(self):
        self.field.marker = Mock(return_value=None)
        self.assertIs(
            self.field.next_field_marker("月麻", object(), self.frame),
            PickupFeedback.UNKNOWN,
        )

    def test_nearby_tree_after_work_camera_moves(self):
        root = Path(__file__).resolve().parents[1]
        with np.load(root / "assets/navigation.npz") as bank:
            self.field.nav.refs = dict(bank)
        with Image.open(root / "tests/fixtures/wood-five-metre-handoff.webp") as atlas:
            frames = []
            for y, badge_at in ((0, (1145, 969)), (118, (881, 637))):
                frame = Image.new("RGB", (2560, 1440))
                frame.paste(atlas.crop((0, y, 183, y + 118)), (96, 94))
                frame.paste(atlas.crop((183, y, 240, y + 57)), (1428, 732))
                frame.paste(atlas.crop((240, y, 360, y + 118)), badge_at)
                frames.append(frame)
        before, after = frames
        self.motion.return_value = MotionEvidence("changed", 12, 3)
        catalogue = Image.new("RGB", before.size)
        with Image.open(root / "tests/fixtures/hardwood-portrait.png") as portrait:
            catalogue.paste(portrait, (1688, 288))
        sprite = Sprite(catalogue)
        old = self.field.marker(before, sprite)
        following = self.field.marker(after, sprite)
        self.assertEqual(old, Marker(1205, 1013, 1))
        self.assertEqual(following, Marker(941, 681, 5))
        moved = after.copy()
        moved.paste(after.crop((96, 94, 279, 212)), (100, 94))
        retained = after.copy()
        retained.paste(before.crop((1428, 732, 1485, 789)), (1428, 732))
        for name, end, metres, depleted, residual, expected in (
            ("real-five-metres", after, 5, True, None, True),
            ("four-metres", after, 4, True, None, True),
            ("same-range", after, 1, True, None, False),
            ("within-range-jitter", after, 3, True, None, False),
            ("player-moved-on-minimap", moved, 5, True, None, False),
            ("old-prompt-still-visible", retained, 5, True, None, False),
            ("bar-not-depleted", after, 5, False, None, False),
            ("badge-follows-camera", after, 5, True, 4, False),
        ):
            with self.subTest(name=name):
                new = Marker(following.x, following.y, metres)
                self.field.nav.wait.reset_mock()
                self.field.nav.wait.return_value = end, "world"
                self.field.marker = Mock(side_effect=[old, old] + [new] * 7)
                self.register.return_value = residual
                health = Mock(finished=depleted, shrinking=depleted, watched=True)
                health.depleted.return_value = False
                health.anchor = None
                got = self.field.next_field_marker(
                    "硬木", object(), before, reference=before, health=health
                )
                if expected:
                    self.assertEqual(got, new)
                    self.assertEqual(self.field.nav.wait.call_count, 3)
                else:
                    self.assertIs(got, PickupFeedback.UNKNOWN)

    def test_named_mounted_pickup_requires_stationary_terrain_throughout(self):
        ocr = OCR()
        self.addCleanup(ocr.close)
        nav = Navigation(Mock(), Reader(ocr))
        field = Field(nav, Mock())
        atlas_path = Path(__file__).parent / "fixtures/flax-six-metre-handoff.webp"
        with Image.open(atlas_path) as atlas:
            frames = []
            for line, badge_at in ((0, (1168, 820)), (188, (1102, 265))):
                frame = Image.new("RGB", (2560, 1440))
                frame.paste(atlas.crop((0, line, 183, line + 118)), (96, 94))
                frame.paste(atlas.crop((183, line, 503, line + 64)), (1418, 726))
                frame.paste(atlas.crop((183, line + 69, 303, line + 187)), badge_at)
                for col, (x, y) in ((320, (71, 204)), (365, (461, 104))):
                    tile = atlas.crop((col, line + 69, col + 42, line + 110))
                    frame.paste(
                        tile.resize((168, 164), Image.Resampling.NEAREST),
                        (x * 4, y * 4),
                    )
                frames.append(frame)
            catalogue = Image.new("RGB", frames[0].size)
            catalogue.paste(atlas.crop((0, 376, 358, 574)), (1688, 288))
        sprite = Sprite(catalogue)
        before, after = frames
        self.assertEqual(field.resource_row(before), ("pickup", "月麻"))
        self.assertIsNone(field.resource_row(after))
        old, new = field.marker(before, sprite), field.marker(after, sprite)
        self.assertEqual((old.metres, new.metres), (1, 6))
        self.motion.return_value = MotionEvidence("unknown", None, 2)
        raised = after.copy()
        raised.paste(after.crop((284, 816, 452, 980)), (284, 836))
        unnamed = before.copy()
        unnamed.paste((30, 30, 30), (1600, 734, 1738, 783))
        for label, start, guard, views, expected_count in (
            ("verified", before, before, [after] * 3, True),
            ("height-changed", before, before, [raised] * 7, False),
            (
                "moves-mid-observation",
                before,
                before,
                [after, raised] * 3 + [after],
                False,
            ),
            ("unreadable-pre-F-name", before, unnamed, [after] * 7, False),
            ("unreadable-original-name", unnamed, before, [after] * 7, False),
        ):
            with self.subTest(label=label):
                nav.wait = Mock(side_effect=[(frame, "world") for frame in views])
                field.marker = Mock(side_effect=[old, old] + [new] * len(views))
                got = field.next_field_marker("月麻", sprite, start, reference=guard)
                self.assertEqual(got, new if expected_count else PickupFeedback.UNKNOWN)
                self.assertEqual(nav.wait.call_count, len(views))


class PostPickReceiptReplay(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), Mock())
        self.f.combat = Mock()
        self.f.db.begin.return_value = 18
        self.f.db.day = "2026-12-01"
        self.f.tracking = Mock(return_value=(object(), 10))
        self.f.approach = Mock(return_value={"prompt": True, "named": True})
        self.first, self.second = object(), object()
        self.f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        self.f.pick_prompt = Mock(
            side_effect=[(self.first, False), (self.second, False)]
        )
        self.f.reject_pick = Mock(return_value=True)
        self.f.clear_rejected_picks = Mock()
        self.next = Marker(1450, 702, 21)

    def test_wrong_other_pickup_is_closed_before_next_candidate_without_changing_target(
        self,
    ):
        self.f.next_field_marker = Mock(side_effect=[PickupFeedback.SAME, self.next])
        self.f.select = Mock(
            side_effect=[(None, {"owned": n}) for n in ("10", "10", "10", "11")]
        )
        self.f.db.begin.side_effect = [18, 19]
        result = self.f.run("月麻", pick=True, points=1, target_stock=11)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (10, 11, 1)
        )
        self.assertEqual(
            [c.args[1] for c in self.f.db.finish.call_args_list],
            ["cancelled", "verified"],
        )
        self.f.reject_pick.assert_called_once_with("月麻", self.first)
        self.assertEqual(self.f.next_field_marker.call_count, 2)
        self.assertEqual(self.f.g.hold.call_count, 2)

    def test_one_large_previous_yield_does_not_also_credit_unchanged_second_node(self):
        self.f.next_field_marker = Mock(side_effect=[self.next, PickupFeedback.SAME])
        self.f.select = Mock(return_value=(None, {"owned": "26"}))
        result = self.f.run("硬木", pick=True, points=5, target_stock=30)
        self.assertEqual(
            (result["after"], result["collected"], result["points"]), (26, 16, 1)
        )
        self.f.reject_pick.assert_called_once_with("硬木", self.second)

    def test_unreadable_row_signature_changes_map_target_before_another_f(self):
        del self.f.reject_pick
        self.f.resource_row = Mock(return_value=None)
        self.f.next_field_marker = Mock(return_value=PickupFeedback.SAME)
        self.f.select = Mock(return_value=(None, {"owned": "10"}))
        with patch(
            "merchant.map_target.choose_alternative", side_effect=Stopped("已改查新点")
        ) as other:
            with self.assertRaisesRegex(Stopped, "已改查新点"):
                self.f.run("月麻", pick=True, points=1, target_stock=20)
        other.assert_called_once()
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.assertEqual(self.f.db.finish.call_args.args[1], "cancelled")

    def test_uncertain_inventory_or_switch_with_missing_stock_cannot_cancel_receipt(
        self,
    ):
        for feedback, stocks in [
            (PickupFeedback.SAME, ("10", "", "10")),
            (PickupFeedback.UNKNOWN, ("10",) * 3),
            (self.next, ("10",) * 3),
        ]:
            with self.subTest(feedback=feedback, stocks=stocks):
                self.f.pick_prompt = Mock(return_value=(self.first, False))
                self.f.next_field_marker = Mock(return_value=feedback)
                self.f.select = Mock(side_effect=[(None, {"owned": n}) for n in stocks])
                with self.assertRaisesRegex(Stopped, "库存尚未核对"):
                    self.f.run("月麻", pick=True, points=1, target_stock=20)
                self.f.db.finish.assert_not_called()
                self.f.reject_pick.assert_not_called()

    def test_day_change_during_zero_stock_check_keeps_receipt_for_rollover(self):
        self.f.next_field_marker = Mock(return_value=PickupFeedback.SAME)

        def inventory(item):
            self.f.db.day = "2026-12-02"
            return None, {"owned": "10"}

        def day():
            if self.f.db.day == "2026-12-02":
                raise GameDayChanged("换日")

        self.f.select = Mock(side_effect=inventory)
        with self.assertRaises(GameDayChanged):
            self.f.run("月麻", pick=True, points=3, target_stock=20, before_pick=day)
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.finish.assert_not_called()
        self.f.reject_pick.assert_not_called()

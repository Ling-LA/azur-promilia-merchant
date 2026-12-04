from pathlib import Path
import unittest
from unittest.mock import Mock

from PIL import Image, ImageChops

from merchant.field import Field, FootPromptMissing, Marker, PickupPromptChanged
from merchant.interaction_siblings import layout, next_sibling
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.pickup_key import KEY_BOX, KEY_COLUMN
from merchant.vision import Reader


class SelectedResourceRowReplay(unittest.TestCase):
    fixtures = Path(__file__).parent / "fixtures"
    tree = ("axe", "欣叶树")

    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        cls.second = Image.new("RGB", (2560, 1440), (42, 55, 41))
        # Crop of the actual two rows in the zero-metre capture. The F is on
        # the lower row. The older one-metre capture has it on the upper row.
        with Image.open(cls.fixtures / "xinye-second-selected.png") as strip:
            cls.second.paste(strip, (1390, 714))
        cls.first = Image.new("RGB", cls.second.size, (42, 55, 41))
        with Image.open(cls.fixtures / "hardwood-xinye-one-metre.png") as atlas:
            cls.first.paste(atlas.crop((0, 0, 535, 162)), (1390, 714))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.field = Field(self.nav, Mock(), Mock())
        self.field.combat = Mock()
        self.marker = Marker(1346, 1069, 0)
        self.field.marker = Mock(return_value=self.marker)
        self.sprite = object()

    def test_real_lower_f_at_all_client_sizes_and_during_motion_poll(self):
        for size in (
            (2560, 1440),
            (1920, 1080),
            (1600, 900),
            (1366, 768),
            (1280, 720),
            (1024, 576),
            (960, 540),
        ):
            with self.subTest(size=size):
                world = self.second.resize(size).resize(self.second.size)
                self.assertEqual(self.field.prompt_key_offset(world), 72)
                self.assertFalse(self.field.has_prompt_key(world.crop(KEY_BOX)))
                self.assertEqual(self.field.resource_row(world), self.tree)
                self.assertEqual(
                    self.field.candidate_pick(world, "硬木", True), self.tree
                )
                self.assertTrue(self.field.prompt(world, "硬木", near=True))
                self.assertTrue(self.field.prompt(world, "软木", near=True))
                self.assertEqual(layout(self.field, world, self.tree), (1, 0))
                self.game.region.side_effect = world.crop
                self.assertTrue(self.field.new_prompt())
                self.game.region.assert_called_with(KEY_COLUMN)
        self.game.wheel.assert_not_called()
        self.game.hold.assert_not_called()

    def test_background_click_uses_verified_selected_tree_and_keeps_work_receipt(self):
        self.game.uses_aligned_pointer = True
        self.game.frame.return_value = self.second.copy()
        reached = {"pick_marker": self.marker, "candidate_marker": self.marker, "same_rows": (1, 0)}
        frame, evidence = self.field.pick_guard(
            "硬木", self.sprite, reached, self.second, self.tree, None, None
        )
        self.assertEqual(evidence["row"], list(self.tree))
        self.assertEqual(evidence["same_rows"], [1, 0])
        self.field.wait_for_work = Mock()
        health = object()
        self.field.harvest("硬木", True, health, 44, frame)
        self.game.click.assert_called_once_with(1642, 831)
        self.game.hold.assert_not_called()
        self.field.wait_for_work.assert_called_once_with("硬木", health, 44)

    def test_background_guard_does_not_accept_reused_frame_or_another_identical_row(self):
        self.game.uses_aligned_pointer = True
        for guard in (self.second, self.first):
            with self.subTest(same_frame=guard is self.second):
                evidence = self.field.first_pick_evidence(
                    "硬木", self.sprite, self.marker, self.second, guard,
                    expected=self.tree, origin=self.marker
                )
                self.assertNotIn("row", evidence)
        self.game.click.assert_not_called()
        self.game.hold.assert_not_called()

    def test_background_missing_selected_row_never_dispatches_an_interaction(self):
        self.game.uses_aligned_pointer = True
        with self.assertRaises(PickupPromptChanged):
            self.field.harvest("月麻", False, None, 42, Image.new("RGB", (2560, 1440)))
        self.game.click.assert_not_called()
        self.game.hold.assert_not_called()
        self.field.scroll_prompt(72, -1)
        self.game.scroll.assert_called_once_with(1642, 831, -1)
        self.game.wheel.assert_not_called()

    def test_guard_refuses_rank_change_between_two_identical_named_trees(self):
        self.nav.wait = Mock(return_value=(self.second, "world"))
        reached = {
            "prompt": True,
            "named": False,
            "candidate": self.tree,
            "candidate_marker": self.marker,
        }
        _, work = self.field.pick_prompt("硬木", reached, self.sprite)
        self.assertTrue(work)
        self.assertEqual(reached["same_rows"], (1, 0))
        self.game.frame.return_value = self.second
        _, confirmed = self.field.pick_guard(
            "硬木", self.sprite, reached, self.second, self.tree, None, None
        )
        self.assertEqual(confirmed["same_rows"], [1, 0])
        self.assertEqual(confirmed["row"], list(self.tree))
        self.game.frame.return_value = self.first
        self.assertEqual(layout(self.field, self.first, self.tree), (0, 1))
        _, changed = self.field.pick_guard(
            "硬木", self.sprite, reached, self.second, self.tree, None, None
        )
        self.assertNotIn("row", changed)
        self.assertIn("new_rank", changed)
        fresh = self.field.recover_near_guard(
            "硬木",
            self.sprite,
            reached,
            self.second,
            self.tree,
            None,
            None,
            new_rank=changed["new_rank"],
        )
        self.assertIsNotNone(fresh)
        self.assertEqual(reached["same_rows"], (0, 1))
        _, accepted = self.field.pick_guard(
            "硬木", self.sprite, reached, fresh[0], self.tree, None, None
        )
        self.assertEqual(accepted["same_rows"], [0, 1])
        reached["sibling"] = Mock(slots=(1, 0))
        reached["sibling"].still_selected.return_value = False
        _, tried = self.field.pick_guard(
            "硬木", self.sprite, reached, self.second, self.tree, None, None
        )
        self.assertNotIn("new_rank", tried)
        self.assertNotIn("row", tried)
        self.game.hold.assert_not_called()
        self.game.wheel.assert_not_called()

    def test_last_stride_can_close_from_two_metres_to_zero_across_both_guards(self):
        # Ranges/positions from local-loot-00f29904; replay the matching named
        # axe row against world terrain so camera stability is independently read.
        with Image.open(self.fixtures / "near-field-0615.jpg") as terrain:
            frame = terrain.convert("RGB").resize(self.first.size)
        frame.paste(self.first.crop((1385, 420, 1920, 1120)), (1385, 420))
        first = Marker(1209, 823, 2)
        settled = Marker(1199, 907, 1)
        reached = dict(
            prompt=True, named=False, candidate=self.tree, candidate_marker=first
        )
        self.field.marker.return_value = settled
        self.nav.wait = Mock(side_effect=lambda *_: (frame.copy(), "world"))
        selected, work = self.field.pick_prompt("硬木", reached, self.sprite)
        self.assertTrue(work)
        self.assertEqual(reached["pick_marker"], settled)
        # The independent on-commit guard can also see the last metre close.
        reached.update(
            candidate_marker=Marker(1187, 1023, 1), pick_marker=Marker(1187, 1023, 1)
        )
        self.field.marker.return_value = Marker(1131, 1125, 0)
        self.game.frame.side_effect = frame.copy
        _, evidence = self.field.pick_guard(
            "硬木", self.sprite, reached, selected, self.tree, None, None
        )
        self.assertEqual(evidence["marker"], [1131, 1125, 0])
        self.assertEqual(evidence["row"], list(self.tree))
        self.game.hold.assert_not_called()

    def test_equal_or_sideways_badge_jump_and_different_source_are_not_last_stride(
        self,
    ):
        with Image.open(self.fixtures / "near-field-0615.jpg") as terrain:
            frame = terrain.convert("RGB").resize(self.first.size)
        frame.paste(self.first.crop((1385, 420, 1920, 1120)), (1385, 420))
        for marker, row in (
            (Marker(1199, 907, 2), self.tree),
            (Marker(1319, 907, 1), self.tree),
            (Marker(1199, 907, 1), ("pickup", "派派树")),
        ):
            with self.subTest(marker=marker, row=row):
                reached = dict(
                    prompt=True,
                    named=False,
                    candidate=row,
                    candidate_marker=Marker(1209, 823, 2),
                )
                self.field.marker.return_value = marker
                self.nav.wait = Mock(return_value=(frame, "world"))
                with self.assertRaises(PickupPromptChanged):
                    self.field.pick_prompt("硬木", reached, self.sprite)
        self.game.hold.assert_not_called()

    def test_delayed_lower_f_at_feet_is_collected_without_turning_or_walking(self):
        missing = self.second.copy()
        missing.paste((42, 55, 41), (1428, 804, 1485, 861))
        frames = iter([missing] * 5)
        self.nav.wait = Mock(
            side_effect=lambda *_: (next(frames, self.second), "world")
        )
        metres = iter([1, 1, None, 6, 0])
        self.field.marker.side_effect = lambda *_: Marker(1346, 1069, next(metres, 0))
        reached = self.field.approach("硬木", self.sprite, pick=True)
        _, work = self.field.pick_prompt("硬木", reached, self.sprite)
        self.assertTrue(work)
        self.assertEqual(reached["pick_row"], self.tree)
        self.assertEqual(reached["same_rows"], (1, 0))
        self.game.turn.assert_not_called()
        self.game.hold.assert_not_called()
        self.game.wheel.assert_not_called()

    def test_unreadable_f_with_visible_rows_at_feet_stays_put(self):
        missing = self.second.copy()
        missing.paste((42, 55, 41), (1428, 804, 1485, 861))
        self.nav.wait = Mock(return_value=(missing, "world"))
        with self.assertRaisesRegex(FootPromptMissing, "脚下标记"):
            self.field.approach("硬木", self.sprite, pick=True)
        self.assertEqual(self.nav.wait.call_count, 8)
        self.field.marker.return_value = Marker(1340, 814, 0)
        self.assertTrue(self.field.adjust_at_node(self.sprite))
        self.game.turn.assert_not_called()
        self.game.hold.assert_not_called()
        self.game.wheel.assert_not_called()

    def test_visible_matching_f_during_camera_sweep_does_not_authorize_new_anchor(self):
        with Image.open(self.fixtures / "near-field-0615.jpg") as terrain:
            still = terrain.convert("RGB").resize(self.first.size)
        shifted = ImageChops.offset(still, 48, 24)
        for f in (still, shifted):
            f.paste(self.first.crop((1385, 420, 1920, 1120)), (1385, 420))
        self.nav.wait = Mock(side_effect=[(f, "world") for f in (still, shifted) * 3])
        self.field.marker.return_value = Marker(1199, 907, 1)
        reached = dict(
            prompt=True,
            named=False,
            candidate=self.tree,
            candidate_marker=Marker(1209, 823, 2),
        )
        with self.assertRaises(PickupPromptChanged):
            self.field.pick_prompt("硬木", reached, self.sprite)
        self.game.hold.assert_not_called()

    def test_bare_ground_at_feet_allows_one_short_step_then_acquires_lower_row(self):
        bare = Image.new("RGB", self.second.size, (42, 55, 41))
        self.nav.wait = Mock(
            side_effect=lambda *_: (
                self.second if self.game.hold.called else bare,
                "world",
            )
        )
        reached = self.field.approach("硬木", self.sprite, pick=True)
        self.assertEqual(reached["candidate"], self.tree)
        self.game.hold.assert_called_once_with("D", 0.18, self.field.new_prompt)
        self.game.turn.assert_not_called()

    def test_bare_ground_that_never_shows_a_row_does_not_repeat_the_adjustment(self):
        bare = Image.new("RGB", self.second.size, (42, 55, 41))
        self.nav.wait = Mock(return_value=(bare, "world"))
        self.field.marker.return_value = Marker(1260, 990, 1)
        with self.assertRaises(FootPromptMissing):
            self.field.approach("硬木", self.sprite, pick=True)
        self.game.hold.assert_called_once_with("S", 0.18, self.field.new_prompt)
        self.game.turn.assert_not_called()

    def test_mixed_materials_only_process_the_row_with_f_and_scroll_up_to_flax(self):
        mixed = self.second.copy()
        with Image.open(self.fixtures / "flax-interaction.png") as flax:
            mixed.paste(flax.crop((120, 8, 490, 81)), (1510, 722))
        self.assertEqual(self.field.resource_row(mixed), self.tree)
        self.assertEqual(self.field.resource_row(mixed, -72), ("pickup", "月麻"))
        self.assertFalse(self.field.prompt(mixed, "月麻"))
        self.assertTrue(self.field.select_prompt(mixed, "月麻"))
        self.game.wheel.assert_called_once_with(1)
        self.game.hold.assert_not_called()

    def test_lower_pick_promotes_upper_tree_only_if_old_physical_slot_is_empty(self):
        remaining = self.first.copy()
        remaining.paste((42, 55, 41), (1390, 795, 1920, 880))
        reached = dict(pick_row=self.tree, pick_marker=self.marker, same_rows=(1, 0))
        self.nav.wait = Mock(return_value=(remaining, "world"))
        option, examined = next_sibling(self.field, self.sprite, reached, self.second)
        self.assertTrue(examined)
        self.assertTrue(option.promoted)
        self.assertEqual(option.vacated_offset, 72)
        self.assertTrue(option.still_selected(self.field, remaining))
        replaced = remaining.copy()
        with Image.open(self.fixtures / "flax-interaction.png") as other:
            replaced.paste(other.crop((120, 8, 490, 81)), (1510, 794))
        self.nav.wait.return_value = replaced, "world"
        self.assertEqual(
            next_sibling(self.field, self.sprite, reached, self.second), (None, True)
        )
        self.game.hold.assert_not_called()

    def test_two_f_glyphs_or_none_never_authorize_an_interaction(self):
        duplicate = self.second.copy()
        duplicate.paste(self.first.crop(KEY_BOX), KEY_BOX[:2])
        missing = self.second.copy()
        missing.paste((42, 55, 41), (1428, 804, 1485, 861))
        for world in (duplicate, missing):
            with self.subTest(two_keys=world is duplicate):
                self.assertIsNone(self.field.prompt_key_offset(world))
                self.assertIsNone(self.field.candidate_pick(world, "硬木", True))
                self.nav.wait = Mock(return_value=(world, "world"))
                with self.assertRaises(PickupPromptChanged):
                    self.field.pick_prompt(
                        "硬木",
                        {
                            "prompt": True,
                            "candidate": self.tree,
                            "named": False,
                            "candidate_marker": self.marker,
                        },
                        self.sprite,
                    )
        self.game.wheel.assert_not_called()
        self.game.hold.assert_not_called()

import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from merchant.field import Field, Marker, PickupPromptChanged, Sprite
from merchant.interaction_caption import PREFIX, caption_signature, same_caption
from merchant.interaction_siblings import layout
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader


class LiveHardwoodGuard(unittest.TestCase):
    marker = Marker(1232, 985, 1)
    row = ("axe", "薰风树")

    @classmethod
    def setUpClass(cls):
        # The original F row and world badge from the stationary #258 capture.
        cls.frame = Image.new("RGB", (2560, 1440), (32, 44, 26))
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-near-guard.png"
        ) as atlas:
            cls.frame.paste(atlas.crop((0, 0, 520, 94)), (1390, 714))
            cls.frame.paste(atlas.crop((0, 94, 144, 225)), (1160, 924))
        catalogue = Image.new("RGB", cls.frame.size)
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-portrait.png"
        ) as portrait:
            catalogue.paste(portrait, (1688, 288))
        cls.sprite = Sprite(catalogue)
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def setUp(self):
        self.game = Mock()
        self.field = Field(Navigation(self.game, self.reader), Mock(), Mock())
        self.field.combat = Mock()
        self.field.db.day = "2026-12-01"
        self.reached = {
            "candidate_marker": self.marker,
            "pick_marker": self.marker,
            "pick_row": self.row,
        }

    def guard(self, frames):
        self.game.frame.side_effect = frames
        return self.field.pick_guard(
            "硬木",
            self.sprite,
            self.reached,
            self.frame,
            self.row,
            self.field.db.day,
            None,
        )

    def assert_stationary(self):
        self.game.hold.assert_not_called()
        self.game.turn.assert_not_called()
        self.game.click.assert_not_called()
        self.game.wheel.assert_not_called()

    def test_live_digit_and_selected_row_at_native_and_scaled_resolutions(self):
        for size in (self.frame.size, (1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                frame = self.frame
                if size != frame.size:
                    frame = frame.resize(size, Image.Resampling.LANCZOS).resize(
                        frame.size, Image.Resampling.LANCZOS
                    )
                observed = {}
                evidence = self.field.first_pick_evidence(
                    "硬木",
                    self.sprite,
                    self.marker,
                    frame,
                    frame,
                    expected=self.row,
                    origin=self.marker,
                    observed=observed,
                )
                self.assertEqual(observed["marker"], self.marker)
                self.assertEqual(observed["row"], self.row)
                self.assertEqual(evidence["row"], list(self.row))
                self.assertEqual(evidence["marker"], [1232, 985, 1])
                self.game.frame.side_effect = iter([frame] * 5)
                _, guarded = self.field.pick_guard(
                    "硬木",
                    self.sprite,
                    self.reached,
                    frame,
                    self.row,
                    self.field.db.day,
                    None,
                )
                self.assertEqual(guarded["marker"], [1232, 985, 1])
                self.assertEqual(guarded["row"], list(self.row))
                self.assert_stationary()

    def test_unreadable_then_two_fresh_measured_frames_reconfirm_original_node(self):
        masked = self.frame.copy()
        masked.paste((32, 44, 26), (1218, 1023, 1258, 1054))
        frames = [masked] + [self.frame.copy() for _ in range(4)]
        final_frame, evidence = self.guard(iter(frames))
        self.assertEqual(evidence["marker"], [1232, 985, 1])
        self.assertEqual(evidence["row"], list(self.row))
        reads = self.game.frame.call_count
        self.assertGreaterEqual(reads, 3)
        self.assertIs(final_frame, frames[reads - 1])
        self.assert_stationary()

    def test_consistently_hidden_digit_is_inconclusive(self):
        masked = self.frame.copy()
        masked.paste((32, 44, 26), (1218, 1023, 1258, 1054))
        self.assertEqual(
            self.field.marker(masked, self.sprite, self.marker), Marker(1232, 985, None)
        )
        _, evidence = self.guard(iter([masked] * 5))
        self.assertFalse({"marker", "row"}.issubset(evidence))
        self.assert_stationary()

    def test_different_selected_resource_row_is_inconclusive(self):
        # Synthetic negative: retain the real 1m hardwood badge but swap the F row.
        covered = self.frame.copy()
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-autumn-axe.png"
        ) as row:
            covered.paste(row, (1390, 714))
        self.assertEqual(
            self.field.candidate_pick(covered, "硬木", True), ("axe", "秋橡树")
        )
        _, evidence = self.guard(iter([covered] * 5))
        self.assertFalse({"marker", "row"}.issubset(evidence))
        self.assert_stationary()

    def configure_gather(self, marker, points):
        reached = dict(
            prompt=True,
            named=False,
            candidate_marker=marker,
            pick_marker=marker,
            candidate=self.row,
            pick_row=self.row,
        )
        self.field.tracking = Mock(return_value=(self.sprite, 10))
        self.field.approach_node = Mock(side_effect=lambda *a, **kw: dict(reached))
        self.field.pick_prompt = Mock(return_value=(self.frame, True))
        self.field.wait_for_work = Mock()
        self.field.select = Mock(return_value=(self.frame, {"owned": str(10 + points)}))
        self.field.next_field_marker = Mock(return_value=Marker(1200, 550, 30))

    def test_five_metre_edge_recovers_with_one_toward_step_after_cancelled_receipt(
        self,
    ):
        edge = Image.new("RGB", self.frame.size, (65, 72, 61))
        with Image.open(
            Path(__file__).parent / "fixtures/hardwood-five-metre-edge.png"
        ) as atlas:
            edge.paste(atlas.crop((0, 0, 520, 94)), (1390, 714))
            edge.paste(atlas.crop((0, 94, 144, 226)), (960, 835))
        start = self.field.marker(edge, self.sprite, Marker(1032, 899, 5))
        self.assertEqual(start, Marker(1032, 899, 5))
        self.assertIsNone(self.field.prompt_key_offset(edge))
        self.configure_gather(start, 1)
        self.field.db.begin.side_effect = (41, 42)
        stepped = False

        def move(keys, seconds, *args):
            nonlocal stepped
            if keys != "F":
                self.assertFalse(stepped)
                self.assertEqual(keys, ("W", "A"))
                self.field.db.finish.assert_called_once_with(
                    41, "cancelled", "首个拾取输入尚未发送"
                )
                stepped = True

        self.game.hold.side_effect = move
        self.game.frame.side_effect = lambda: (
            self.frame if stepped or not self.field.db.begin.called else edge
        )
        self.field.marker = Mock(
            side_effect=lambda *args: Marker(1033, 899, 3) if stepped else start
        )
        result = self.field.run("硬木", pick=True, points=1)
        self.assertEqual(result["points"], 1)
        self.assertEqual(
            [c.args[0] for c in self.game.hold.call_args_list], [("W", "A"), "F"]
        )
        self.assertEqual(self.field.db.begin.call_count, 2)
        self.assertEqual(self.field.tracking.call_count, 1)

    def test_second_point_with_flickering_range_resumes_in_same_open_batch(self):
        start = Marker(1232, 985, 4)
        self.configure_gather(start, 2)
        self.field.db.begin.return_value = 45
        no_distance = self.frame.copy()
        gap = 0

        def capture():
            nonlocal gap
            if self.game.hold.call_count == 1 and gap < 7:
                gap += 1
                return no_distance
            return self.frame

        self.game.frame.side_effect = capture
        self.field.marker = Mock(
            side_effect=lambda frame, *a: (
                Marker(start.x, start.y, None) if frame is no_distance else start
            )
        )
        result = self.field.run("硬木", pick=True, points=2)
        self.assertEqual((gap, result["points"]), (7, 2))
        self.assertEqual([c.args[0] for c in self.game.hold.call_args_list], ["F", "F"])
        self.assertEqual(self.field.db.begin.call_count, 1)
        self.assertEqual(self.field.tracking.call_count, 1)
        self.assertEqual(self.field.select.call_count, 1)

    def test_persistently_empty_edge_gets_only_one_step_and_no_receipt_or_f(self):
        start = Marker(1032, 899, 5)
        self.configure_gather(start, 1)
        self.field.marker = Mock(return_value=start)
        self.game.frame.return_value = Image.new("RGB", self.frame.size, (65, 72, 61))
        with self.assertRaises(PickupPromptChanged):
            self.field.run("硬木", pick=True, points=1)
        self.assertEqual(
            [c.args[0] for c in self.game.hold.call_args_list], [("W", "A")]
        )
        self.field.db.begin.assert_not_called()
        self.field.tracking.assert_called_once()

    def test_landing_settles_to_a_new_verified_intent_only_for_the_known_material(self):
        scenes = [Image.new("RGB", self.frame.size, (65, 72, 61)) for _ in range(2)]
        previous = Image.new("RGB", self.frame.size, (65, 72, 61))
        with Image.open(
            Path(__file__).parent / "fixtures/xinye-landing-guard.webp"
        ) as atlas:
            for i, frame in enumerate(scenes):
                frame.paste(atlas.crop((0, i * 164, 520, (i + 1) * 164)), (1390, 714))
                frame.paste(atlas.crop((i * 144, 328, (i + 1) * 144, 460)), (1162, 744))
            previous.paste(atlas.crop((288, 328, 432, 460)), (1094, 523))
        old = self.field.marker(previous, self.sprite, Marker(1156, 587, 5))
        self.assertEqual(old, Marker(1156, 587, 5))
        row = ("axe", "欣叶树")
        # Seed the old intention with the last saved approach position. Both
        # independent stopped captures contain an actual named row and badge.
        for item, stale, sibling in (
            ("月麻", old, None),
            ("硬木", Marker(1234, 809, 32), None),
            ("硬木", Marker(930, 809, 2), None),
            ("硬木", old, Mock(slots=(0, 1))),
            ("硬木", old, None),
        ):
            with self.subTest(item=item, stale=stale, sibling=bool(sibling)):
                self.game.frame.side_effect = scenes * 6
                reached = dict(
                    pick_marker=stale,
                    candidate_marker=stale,
                    same_rows=(0, 1),
                    sibling=sibling,
                )
                _, failed = self.field.pick_guard(
                    item, self.sprite, reached, scenes[0], row, None, None
                )
                self.assertNotIn("row", failed)
                if item != "硬木" or stale != old or sibling:
                    self.assertNotIn("new_rank", failed)
                    continue
                intent = failed["new_rank"]
                self.assertEqual(intent.marker, Marker(1234, 809, 2))
                fresh = self.field.recover_near_guard(
                    item,
                    self.sprite,
                    reached,
                    scenes[0],
                    row,
                    None,
                    None,
                    new_rank=intent,
                )
                self.assertIsNotNone(fresh)
                _, confirmed = self.field.pick_guard(
                    item, self.sprite, reached, fresh[0], row, None, None
                )
                self.assertEqual(
                    confirmed,
                    dict(marker=[1234, 809, 2], row=list(row), same_rows=[0, 1]),
                )
        self.assert_stationary()


class FlaxGuardReplay(unittest.TestCase):
    row = ("pickup", "月麻")
    marker = Marker(1150, 359, 4)

    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        # The guard crop comes from the stopped #269 job. The older flax
        # capture provides an independent frame whose selected name OCR reads.
        cls.named, cls.unread = [
            Image.new("RGB", (2560, 1440), (65, 72, 61)) for _ in range(2)
        ]
        for frame, name in (
            (cls.named, "flax-interaction.png"),
            (cls.unread, "flax-guard-unreadable.png"),
        ):
            with Image.open(Path(__file__).parent / "fixtures" / name) as crop:
                frame.paste(crop, (1390, 714))

    def setUp(self):
        self.game = Mock()
        self.field = Field(Navigation(self.game, self.reader), Mock(), Mock())
        self.field.marker = Mock(return_value=self.marker)

    def evidence(self, frame):
        return self.field.first_pick_evidence(
            "月麻",
            object(),
            self.marker,
            self.named,
            frame,
            expected=self.row,
            origin=self.marker,
        )

    def test_original_named_row_matches_independent_field_glyph_on_first_guard(self):
        self.assertEqual(self.field.resource_row(self.named), self.row)
        self.assertTrue(self.field.resource_row(self.unread)[1].startswith(PREFIX))
        self.game.frame.return_value = self.unread
        _, evidence = self.field.pick_guard(
            "月麻",
            object(),
            {"candidate_marker": self.marker, "pick_marker": self.marker},
            self.named,
            self.row,
            None,
            None,
        )
        self.assertEqual(evidence["row"], list(self.row))
        self.game.frame.assert_called_once()
        self.game.hold.assert_not_called()

    def test_two_flax_rows_keep_their_rank_across_partial_ocr_in_both_directions(self):
        scenes = [Image.new("RGB", (2560, 1440), (65, 72, 61)) for _ in range(2)]
        catalogue = Image.new("RGB", scenes[0].size)
        with Image.open(
            Path(__file__).parent / "fixtures/flax-stacked-guard.webp"
        ) as atlas:
            for i, frame in enumerate(scenes):
                frame.paste(atlas.crop((0, i * 164, 520, (i + 1) * 164)), (1390, 714))
                frame.paste(
                    atlas.crop((i * 144, 328, (i + 1) * 144, 473)), (1330, 1115)
                )
            catalogue.paste(atlas.crop((0, 473, 358, 671)), (1688, 288))
        sprite = Sprite(catalogue)
        del self.field.marker
        self.assertEqual(self.field.resource_row(scenes[0], 72), self.row)
        self.assertTrue(self.field.resource_row(scenes[1], 72)[1].startswith(PREFIX))
        for source, current in (scenes, scenes[::-1]):
            marker = self.field.marker(source, sprite, Marker(1406, 1185, 1))
            self.assertEqual(marker.metres, 1)
            slots = layout(self.field, source, self.row)
            self.assertEqual(slots, (0, 1))
            self.game.frame.reset_mock()
            self.game.frame.return_value = current
            _, evidence = self.field.pick_guard(
                "月麻",
                sprite,
                dict(candidate_marker=marker, pick_marker=marker, same_rows=slots),
                source,
                self.row,
                None,
                None,
            )
            self.assertEqual(evidence["same_rows"], [0, 1])
            self.assertEqual(evidence["row"], list(self.row))
            self.assertEqual(evidence["marker"][2], 1)
            self.game.frame.assert_called_once()

    def test_one_changed_glyph_in_the_same_resource_action_is_rejected(self):
        changed = self.unread.copy()
        changed.paste(self.unread.crop((1634, 746, 1657, 775)), (1611, 746))
        self.assertTrue(self.field.resource_row(changed)[1].startswith(PREFIX))
        self.assertNotIn("row", self.evidence(changed))

    def test_same_glyph_on_next_selected_line_is_rejected(self):
        lower = Image.new("RGB", self.unread.size, (65, 72, 61))
        lower.paste(self.unread.crop((1390, 714, 1910, 808)), (1390, 786))
        lower.paste(self.unread.crop((1602, 714, 1908, 808)), (1613, 786))
        self.assertEqual(self.field.prompt_key_offset(lower), 72)
        self.assertTrue(
            same_caption(caption_signature(self.named), caption_signature(lower, 72))
        )
        self.assertNotIn("row", self.evidence(lower))

    def test_one_capture_or_different_action_cannot_bridge_name_and_glyph(self):
        shape = caption_signature(self.unread)
        for frame, action in ((self.named, "pickup"), (self.unread, "axe")):
            self.field.candidate_pick = Mock(side_effect=[self.row, (action, shape)])
            self.assertNotIn("row", self.evidence(frame))

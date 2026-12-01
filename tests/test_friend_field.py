import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.engine import GameDayChanged
from merchant.field import Field, Marker, Sprite
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class FriendPanelDuringGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = ROOT / "tests/fixtures"
        with Image.open(fixtures / "friend-profile.webp") as saved:
            cls.panel = normalize_frame(saved)
        cls.world = Image.new("RGB", (2560, 1440), (32, 44, 26))
        with Image.open(fixtures / "hardwood-near-guard.png") as atlas:
            cls.world.paste(atlas.crop((0, 0, 520, 94)), (1390, 714))
            cls.world.paste(atlas.crop((0, 94, 144, 225)), (1160, 924))
        catalog = Image.new("RGB", cls.world.size)
        with Image.open(fixtures / "hardwood-portrait.png") as portrait:
            catalog.paste(portrait, (1688, 288))
        cls.sprite = Sprite(catalog)
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.db = Mock(day="2026-12-01")
        self.db.begin.return_value = 42
        self.field = Field(self.nav, self.db, Mock())
        self.field.combat = Mock()
        self.marker = Marker(1232, 985, 1)
        self.row = ("axe", "薰风树")
        self.reached = dict(
            prompt=True,
            named=False,
            pick_row=self.row,
            pick_marker=self.marker,
            candidate_marker=self.marker,
        )
        self.clock = 0.0
        self.game.sleep.side_effect = self.advance
        self.enterContext(
            patch("merchant.field.time.monotonic", side_effect=lambda: self.clock)
        )

    def advance(self, seconds):
        self.clock += seconds

    def prepare_batch(self, work):
        self.field.tracking = Mock(return_value=(self.sprite, 7))
        self.field.approach = Mock(return_value=self.reached)
        self.field.pick_prompt = Mock(side_effect=[(self.world, flag) for flag in work])
        self.field.next_field_marker = Mock(return_value=Marker(1430, 830, 20))
        self.field.select = Mock(return_value=(self.world, {"owned": "10"}))

    def test_guard_uses_fresh_world_and_same_original_row_after_close(self):
        second_world = self.world.copy()
        self.game.frame.side_effect = [self.panel, second_world]
        self.nav.wait = Mock(return_value=(self.world, "world"))
        guard, evidence = self.field.pick_guard(
            "硬木",
            self.sprite,
            self.reached,
            self.world,
            self.row,
            self.db.day,
            None,
        )
        self.nav.wait.assert_called_once_with({"world"})
        self.assertIs(guard, second_world)
        self.assertEqual(self.game.frame.call_count, 2)
        self.assertEqual(evidence, {"marker": [1232, 985, 1], "row": list(self.row)})
        self.assertNotIn(call(self.panel), self.field.combat.frame.call_args_list)
        self.game.hold.assert_not_called()
        self.db.begin.assert_not_called()

    def test_reset_during_post_ledger_guard_cancels_only_before_any_f(self):
        self.prepare_batch([False])
        self.game.frame.side_effect = lambda: (
            self.panel
            if self.db.begin.called and not self.nav.wait.called
            else self.world
        )

        def reveal(expected):
            self.assertEqual(expected, {"world"})
            self.db.day = "2026-12-02"
            return self.world, "world"

        def check_day():
            if self.db.day != "2026-12-01":
                raise GameDayChanged("已换日")

        self.nav.wait = Mock(side_effect=reveal)
        with self.assertRaises(GameDayChanged):
            self.field.run("硬木", pick=True, points=1, before_pick=check_day)
        self.nav.wait.assert_called_once_with({"world"})
        self.game.hold.assert_not_called()
        self.db.begin.assert_called_once()
        self.db.finish.assert_called_once()
        self.assertEqual(self.db.finish.call_args.args[:2], (42, "cancelled"))

    def test_last_f_with_shrinking_tree_bar_preserves_both_points_and_one_receipt(self):
        self.prepare_batch([False, True])
        large, shrunk = self.world.copy(), self.world.copy()
        pressed = []
        closed_at = []
        self.game.hold.side_effect = lambda *_: pressed.append(self.clock)

        def frame():
            if len(pressed) < 2 or closed_at:
                return self.world
            elapsed = self.clock - pressed[-1]
            if elapsed < 0.3:
                return large
            if elapsed < 0.5:
                return shrunk
            return self.panel

        def reveal(expected):
            self.assertEqual(expected, {"world"})
            self.assertEqual(len(pressed), 2)
            self.advance(5)
            closed_at.append(self.clock)
            return self.world, "world"

        def bars(image):
            self.assertIsNot(image, self.panel)
            if image is large:
                return [(1210, 415, 80)]
            return [(1210, 415, 40)] if image is shrunk else []

        self.game.frame.side_effect = frame
        self.nav.wait = Mock(side_effect=reveal)
        with patch("merchant.field.health_bars", side_effect=bars):
            result = self.field.run("硬木", pick=True, points=2)
        self.assertEqual((result["points"], result["collected"]), (2, 3))
        self.nav.wait.assert_called_once_with({"world"})
        self.assertGreaterEqual(self.clock - closed_at[0], 1.5)
        self.assertEqual(self.game.hold.call_args_list, [call("F", 0.10)] * 2)
        self.db.begin.assert_called_once()
        self.assertEqual(
            self.db.record_gather_point.call_args_list, [call(42, 1), call(42, 2)]
        )
        self.db.finish.assert_called_once()
        self.assertEqual(self.db.finish.call_args.args[:2], (42, "verified"))
        self.assertIn("80 → 40", self.db.finish.call_args.args[2])

    def test_final_f_with_unresolved_cover_keeps_pending_input(self):
        self.prepare_batch([True])
        self.game.frame.side_effect = lambda: (
            self.panel if self.game.hold.called else self.world
        )
        self.nav.wait = Mock(side_effect=SceneUnavailable("没有回到世界"))
        with self.assertRaises(SceneUnavailable):
            self.field.run("硬木", pick=True, points=1)
        self.game.hold.assert_called_once_with("F", 0.10)
        self.db.begin.assert_called_once()
        self.db.finish.assert_not_called()
        self.db.record_gather_point.assert_not_called()
        self.field.select.assert_not_called()

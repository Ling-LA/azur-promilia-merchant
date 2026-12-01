import unittest
from unittest.mock import Mock, call

from PIL import Image

from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class HubExitReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        for name in ("hub", "menu", "world"):
            source = ROOT / "data" / "calibration" / f"{name}.png"
            if not source.exists():
                raise unittest.SkipTest("缺少家园中枢、菜单或大世界的实机样本")
            with Image.open(source) as image:
                setattr(cls, name, image.convert("RGB"))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)

    def test_delayed_exit_waits_in_hub_and_reaches_world(self):
        self.game.frame.side_effect = [self.hub] * 4 + [self.world, self.world]
        self.assertIs(self.nav.go("world"), self.world)
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()

    def test_continuously_visible_hub_retries_a_missed_exit(self):
        self.game.frame.side_effect = lambda: (
            self.hub if self.game.hold.call_count < 2 else self.world
        )
        self.assertIs(self.nav.go("world"), self.world)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)] * 2)
        self.game.click.assert_not_called()
        self.assertEqual(self.nav.board_entries, 0)

    def test_persistent_hub_stops_after_one_retry(self):
        self.game.frame.return_value = self.hub
        with self.assertRaisesRegex(SceneUnavailable, "两次退出"):
            self.nav.go("world")
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)] * 2)
        self.game.click.assert_not_called()

    def test_intermittent_unknown_never_authorizes_a_second_escape(self):
        unknown = Image.new("RGB", self.hub.size)
        # The blank capture models an unreadable transition between real hub frames.
        self.game.frame.side_effect = [self.hub] + [unknown, self.hub] * 5
        with self.assertRaisesRegex(SceneUnavailable, "仍在过渡"):
            self.nav.go("world")
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()

    def test_hub_can_return_through_menu_without_entering_the_board(self):
        frames = [self.hub, self.menu, self.world]
        self.game.frame.side_effect = lambda: frames[self.game.hold.call_count]
        self.assertIs(self.nav.go("world"), self.world)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)] * 2)
        self.game.click.assert_not_called()
        self.assertEqual(self.nav.board_entries, 0)

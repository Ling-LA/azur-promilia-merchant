import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.friend_profile import PROFILE_LANDMARKS, friend_profile_open
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class FriendProfileReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        with Image.open(ROOT / "tests/fixtures/friend-profile.webp") as saved:
            cls.panel = normalize_frame(saved)
        # The genuine world HUD behind the pane stays visible on its right.
        cls.world = cls.panel.copy()
        cls.world.paste((39, 53, 42), (0, 0, 1520, 1440))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.clock = 0.0
        self.enterContext(
            patch("merchant.navigation.time.monotonic", side_effect=lambda: self.clock)
        )
        self.game.sleep.side_effect = self.advance

    def advance(self, duration):
        self.clock += duration

    def test_real_panel_overrides_visible_world_and_its_combat_observer(self):
        observer = Mock()
        self.nav.frame_observer = observer
        for width in (2560, 1920, 1280, 1024, 960):
            with self.subTest(width=width):
                small = normalize_frame(self.panel.resize((width, width * 9 // 16)))
                self.assertEqual(self.nav.scene(small), "friend_profile")
        observer.assert_not_called()
        self.assertEqual(self.nav.scene(self.world), "world")
        observer.assert_called_once_with(self.world)

    def test_other_pages_and_partial_profile_never_authorize_escape(self):
        frames = [self.world]
        for name in ("world-right.png", "menu.png", "house-ranch-filter.png"):
            path = ROOT / "data/calibration" / name
            if path.is_file():
                with Image.open(path) as image:
                    frames.append(normalize_frame(image))
        for box in PROFILE_LANDMARKS.values():
            partial = self.panel.copy()
            partial.paste((40, 44, 40), box)
            frames.append(partial)
        for frame in frames:
            self.assertFalse(friend_profile_open(frame))
            with self.assertRaises(SceneUnavailable):
                self.nav.close_home_receipts("friend_profile", frame=frame)
        self.game.hold.assert_not_called()
        self.game.click.assert_not_called()

    def test_wait_and_go_only_dismiss_and_return_fresh_world(self):
        for wait in (True, False):
            with self.subTest(wait=wait):
                self.game.reset_mock()
                self.game.frame.side_effect = [
                    self.panel,
                    self.panel,
                    self.world,
                    self.world,
                ]
                result = self.nav.wait({"world"})[0] if wait else self.nav.go("world")
                self.assertIs(result, self.world)
                self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)])
                self.game.click.assert_not_called()

    def test_partial_friends_list_cannot_be_accepted_as_world_or_trigger_another_escape(
        self,
    ):
        partial = self.panel.copy()
        partial.paste((59, 63, 64), (610, 15, 1515, 1410))
        self.assertEqual(self.nav.scene(partial), "unknown")
        self.game.frame.side_effect = [self.panel, partial, partial, self.world]
        returned, scene = self.nav.wait({"world"})
        self.assertEqual(scene, "world")
        self.assertIs(returned, self.world)
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()

    def test_unresponsive_verified_pane_has_bounded_exit(self):
        self.game.frame.return_value = self.panel
        with self.assertRaisesRegex(SceneUnavailable, "两次关闭"):
            self.nav.wait({"world"})
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.10)] * 2)
        self.game.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()

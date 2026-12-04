from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from merchant import game_login
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader


class OfficialLauncherPrompt(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new("RGB", (2560, 1440))
        with Image.open(Path(__file__).parent / "fixtures/login-launcher-dialog.png") as dialog:
            self.frame.paste(dialog, (632, 550))
        ocr = OCR()
        self.addCleanup(ocr.close)
        self.nav = Navigation(Mock(), Reader(ocr))

    def test_named_modal_and_official_confirm_button_at_five_client_sizes(self):
        for width in (2560, 1920, 1600, 1280, 960):
            with self.subTest(width=width):
                frame = self.frame.resize((width, width * 9 // 16)).resize(self.frame.size)
                point = game_login.launcher_required_button(self.nav, frame)
                self.assertIsNotNone(point)
                self.assertLess(abs(point[0] - 1802), 5)
                self.assertLess(abs(point[1] - 893), 5)

    def test_missing_title_changed_message_or_missing_action_never_authorizes_confirm(self):
        for area in (
            (732, 575, 800, 623), (1210, 702, 1340, 755),
            (1405, 864, 1486, 920), (1760, 864, 1840, 920),
        ):
            with self.subTest(area=area):
                frame = self.frame.copy()
                ImageDraw.Draw(frame).rectangle(area, fill="gray")
                self.assertIsNone(game_login.launcher_required_button(self.nav, frame))

    def test_entry_reports_two_consecutive_confirmations_without_clicking(self):
        game = Mock()
        game.frame.side_effect = [self.frame, self.frame]
        self.nav.scene = Mock(return_value="unknown")
        with self.assertRaises(game_login.LauncherRequired) as seen:
            game_login._wait_for_entry(game, self.nav, float("inf"), False)
        self.assertEqual(game.frame.call_count, 2)
        self.assertLess(abs(seen.exception.point[0] - 1802), 5)
        game.click.assert_not_called()

    def test_one_matching_frame_followed_by_a_different_scene_does_not_request_launcher(self):
        blank = Image.new("RGB", self.frame.size)
        game = Mock()
        game.frame.side_effect = [self.frame, blank, blank]
        self.nav.scene = Mock(side_effect=["unknown", "world", "world"])
        with patch.object(game_login.time, "monotonic", side_effect=[0, 0, 1, 1, 4, 4]):
            game_login._wait_for_entry(game, self.nav, 10, False)
        game.click.assert_not_called()

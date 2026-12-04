from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from merchant import game_login
from merchant.map_close import keep_resource_tracking_button
from merchant.navigation import SceneUnavailable
from merchant.vision import ASSETS
from merchant.waypoint import MapEscape, Waypoints


class TrackingConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dialog = Image.new("RGB", (2560, 1440))
        with Image.open(Path(__file__).with_name("fixtures") / "map-cancel-resource-tracking.webp") as crop:
            cls.dialog.paste(crop, (637, 540))
        cls.button = (1280, 881)

    def test_title_question_and_both_actions_are_required(self):
        for width in (2560, 1920, 1280, 1024, 960):
            frame = self.dialog.resize((width, width * 9 // 16)).resize(self.dialog.size)
            with self.subTest(width=width):
                self.assertEqual(keep_resource_tracking_button(frame), self.button)
        for box in ((736, 560, 927, 607), (900, 692, 1250, 736),
                    (1239, 854, 1321, 909), (1639, 854, 1721, 909)):
            frame = self.dialog.copy()
            ImageDraw.Draw(frame).rectangle(box, fill="gray")
            self.assertIsNone(keep_resource_tracking_button(frame))

    def test_entry_with_tracking_confirmation_preserves_target_and_resumes(self):
        game, nav = Mock(), Mock()
        game.frame.return_value = self.dialog
        nav.scene.side_effect = ["unknown", "unknown", "map", "map"]
        nav.labels.return_value = []
        with patch.object(game_login.time, "monotonic", side_effect=[0, 0.1, 1, 1.1, 3, 3.1, 6, 6.1]):
            game_login._wait_for_entry(game, nav, 300, True)
        game.click.assert_called_once_with(*self.button)

    def test_waypoint_rejects_resource_prompt_and_returns_to_a_verified_map(self):
        nav = Mock()
        nav.scene.side_effect = ["unknown", "map", "map"]
        escape = MapEscape(nav, log=Mock())
        fresh_map = Image.new("RGB", (2560, 1440))
        nav.g.frame.side_effect = [self.dialog, fresh_map]
        nav.settled_map.return_value = fresh_map
        frame, scene = escape.selection_frame(self.dialog)
        self.assertEqual(escape.inspect(frame, set(), scene=scene), (None, True))
        nav.click.assert_called_once_with(*self.button)
        nav.settled_map.assert_called_once_with(fresh_map)

    def test_waypoint_does_not_dismiss_a_changed_prompt(self):
        nav = Mock()
        nav.scene.return_value = "unknown"
        escape = MapEscape(nav, log=Mock())
        frame, scene = escape.selection_frame(self.dialog)
        nav.g.frame.return_value = Image.new("RGB", self.dialog.size)
        with self.assertRaisesRegex(SceneUnavailable, "弹窗发生变化"):
            escape.inspect(frame, set(), scene=scene)
        nav.click.assert_not_called()

    def test_waypoint_hidden_behind_visible_tracking_control_is_skipped(self):
        frame = Image.new("RGB", (2560, 1440))
        with np.load(ASSETS / "waypoints.npz") as assets:
            icon = Image.fromarray(assets["flame"])
        for x in (1050, 1373):
            frame.paste(icon, (x - icon.width // 2, 211 - icon.height // 2))
        finder = Waypoints()
        for control, expected in ((None, [1050, 1373]), ((1373, 211), [1050])):
            with patch("merchant.waypoint.tracking_banner_close", return_value=control):
                found = sorted(x for _, x, _ in finder.find(frame))
            self.assertEqual(found, expected)

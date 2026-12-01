import unittest
from unittest.mock import Mock, call

from PIL import Image

from merchant.combat import CombatEncounter
from merchant.field import Field, Marker, Sprite
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Stopped


class TerrainMarkerProbe(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), Mock())
        self.f.combat = Mock()
        self.sprite = object()
        self.f.stationary_marker = Mock()

    def probe(self, observations, *, advance=False):
        self.f.stationary_marker.side_effect = observations
        return self.f.terrain_marker(self.sprite, advance=advance)

    def test_real_world_badge_with_distance_needs_no_input(self):
        folder = ROOT / "data/calibration"
        paths = [folder / "world-right.png", folder / "catalog_tracked.png"]
        if not all(p.is_file() for p in paths):
            self.skipTest("缺少实拍世界标记和图鉴")
        ocr = OCR()
        self.addCleanup(ocr.close)
        game = Mock()
        nav = Navigation(game, Reader(ocr))
        field = Field(nav, Mock(), Mock())
        with Image.open(paths[0]) as image, Image.open(paths[1]) as catalogue:
            frame, sprite = image.convert("RGB"), Sprite(catalogue.convert("RGB"))
        nav.wait = Mock(return_value=(frame, "world"))
        self.assertEqual(field.terrain_marker(sprite, advance=True).metres, 43)
        self.assertEqual(nav.wait.call_args_list, [call({"world"})] * 2)
        game.turn.assert_not_called()
        game.hold.assert_not_called()

    def test_unmeasured_portrait_centres_with_turns_only(self):
        expected = Marker(1291, 734, None)
        result = self.probe(
            [Marker(2000, 950, None), Marker(1420, 750, None), expected, expected]
        )
        self.assertEqual(result, expected)
        self.assertEqual(self.f.g.turn.call_args_list, [call(95, 60), call(53, 0)])
        self.assertEqual(
            self.f.stationary_marker.call_args_list,
            [call(self.sprite, require_distance=False)] * 4,
        )
        self.f.g.hold.assert_not_called()

    def test_distance_appearing_after_camera_settles_avoids_both_forward_steps(self):
        measured = Marker(1280, 735, 73)
        self.assertEqual(
            self.probe([Marker(1279, 733, None), measured], advance=True), measured
        )
        self.f.g.turn.assert_not_called()
        self.f.g.hold.assert_not_called()

    def test_pinned_or_missing_portrait_cannot_authorise_forward_motion(self):
        edge = Marker(440, 700, None)
        self.assertEqual(self.probe([edge] * 6, advance=True), edge)
        self.assertEqual(self.f.g.turn.call_count, 5)
        self.assertIsNone(self.probe([edge, None], advance=True))
        self.f.g.hold.assert_not_called()

    def test_two_short_steps_recheck_world_and_stop_immediately_on_change(self):
        centre = Marker(1290, 730, None)
        for last, steps in (
            (Marker(1278, 733, 48), 1),
            (Marker(1450, 730, None), 1),
            (None, 1),
            (centre, 2),
        ):
            with self.subTest(last=last):
                self.f.g.reset_mock()
                observations = (
                    [centre, centre, last]
                    if steps == 1
                    else [centre, centre, centre, centre]
                )
                self.assertEqual(self.probe(observations, advance=True), last)
                self.assertEqual(
                    self.f.g.hold.call_args_list,
                    [call("W", 0.35, self.f.combat.poll)] * steps,
                )
                self.f.g.turn.assert_not_called()

    def test_combat_scene_and_focus_interrupts_propagate_without_second_step(self):
        centre = Marker(1280, 730, None)
        self.f.combat.poll.side_effect = CombatEncounter()
        with self.assertRaises(CombatEncounter):
            self.probe([centre, centre], advance=True)
        self.f.g.hold.assert_not_called()
        self.f.combat.poll.side_effect = None
        self.f.g.hold.side_effect = Stopped("游戏失焦")
        with self.assertRaisesRegex(Stopped, "失焦"):
            self.probe([centre, centre], advance=True)
        self.f.g.hold.assert_called_once()
        self.f.g.hold.reset_mock(side_effect=True)
        with self.assertRaises(SceneUnavailable):
            self.probe([centre, centre, SceneUnavailable("已离开世界")], advance=True)
        self.f.g.hold.assert_called_once()

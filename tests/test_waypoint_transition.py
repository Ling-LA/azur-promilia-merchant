import unittest
from unittest.mock import Mock, call

from PIL import Image, ImageDraw

from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.waypoint import MapEscape, waypoint_details
from merchant.window import FocusLost, StopRequested, normalize_frame


class WaypointTransition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        folder = ROOT / "data/calibration/map-route-231157"
        if not (folder / "011-waypoint_details.jpg").is_file():
            raise unittest.SkipTest("缺少地图到节点详情的实拍")
        with Image.open(folder / "010-map.jpg") as image:
            cls.map = normalize_frame(image)
        with Image.open(folder / "011-waypoint_details.jpg") as image:
            cls.node = normalize_frame(image)
        cls.partial = cls.node.copy()
        # The panel body is visible while its name and action are unreadable.
        ImageDraw.Draw(cls.partial).rectangle((1950, 40, 2530, 135), fill=(57, 56, 57))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.escape = MapEscape(self.nav, log=Mock())
        self.escape.finder.find = Mock(return_value=[(0.96, 1120, 650)])
        self.escape.wait_arrival = Mock()

    def test_partial_panel_and_returning_map_settle_without_reclicking(self):
        self.assertEqual(self.nav.scene(self.partial), "unknown")
        self.game.frame.side_effect = (
            [self.map, self.map, self.partial, self.partial]
            + [self.map] * 4
            + [self.node]
        )
        name, action = waypoint_details(self.nav, self.node)
        self.assertEqual(self.escape.relocate(), name)
        self.assertEqual(
            self.game.click.call_args_list, [call(1120, 650), call(*action)]
        )
        self.escape.wait_arrival.assert_called_once()

    def test_unreadable_selection_is_a_short_scene_retry_not_a_route_exhaustion(self):
        self.game.frame.side_effect = [self.map, self.map] + [self.partial] * 9
        with self.assertRaisesRegex(SceneUnavailable, "仍在过渡"):
            self.escape.relocate()
        self.game.click.assert_called_once_with(1120, 650)
        self.game.hold.assert_not_called()
        self.escape.wait_arrival.assert_not_called()

    def test_repeated_unchanged_free_map_is_not_an_identified_node(self):
        self.game.frame.return_value = self.map
        frame, scene = self.escape.selection_frame(self.map)
        self.assertEqual(scene, "map")
        self.assertEqual(self.escape.inspect(frame, set(), scene=scene), (None, False))
        self.game.click.assert_not_called()

    def test_urgent_interrupts_during_passive_selection_reads_propagate(self):
        for error in (StopRequested("F8"), FocusLost("窗口失焦")):
            with self.subTest(error=type(error).__name__):
                self.game.frame.side_effect = error
                with self.assertRaises(type(error)):
                    self.escape.selection_frame(self.partial)
        self.game.click.assert_not_called()
        self.escape.wait_arrival.assert_not_called()

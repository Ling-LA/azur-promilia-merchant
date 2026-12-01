import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.map_target import MapChoice, choose_nearer, pin_action
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.waypoint import MapEscape, waypoint_details
from merchant.window import normalize_frame


class MapEditorRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        for key, rel in (
            ("editor", "tests/fixtures/map-pin-editor-open.jpg"),
            ("free", "data/calibration/near-target-map.png"),
            ("resource", "data/calibration/near-target-row.png"),
            ("node", "data/calibration/soak-unknown-after-map.png"),
        ):
            path = ROOT / rel
            if not path.exists():
                raise unittest.SkipTest(f"缺少实机{key}画面")
            with Image.open(path) as image:
                setattr(cls, key, normalize_frame(image))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.field = Mock(nav=self.nav, g=self.game)

    def test_resource_miss_only_dismisses_the_editor(self):
        self.game.frame.side_effect = [self.editor, self.free]
        choice = MapChoice()
        action = pin_action(
            self.field, "月麻", Mock(), MapResource(1140, 700, 140), choice=choice
        )
        self.assertIsNone(action)
        self.assertTrue(choice.dismissed_panel)
        self.game.click.assert_called_once_with(1140, 700)
        self.game.hold.assert_called_once_with("ESC", 0.10)

    def test_nearest_choice_rescans_and_skips_the_recentered_blank_location(self):
        self.nav.go = Mock(return_value=self.free)
        self.field.stationary_distance.return_value = 34
        self.game.frame.side_effect = [self.editor, self.free, self.resource]
        before = [MapResource(1320, 710, 41), MapResource(1410, 700, 132)]
        after = [MapResource(1340, 720, 41), MapResource(1430, 710, 132)]
        with (
            patch("merchant.map_target.nearby_resources", side_effect=[before, after]),
            patch(
                "merchant.map_target.map_player", side_effect=[(1280, 720), (1300, 730)]
            ),
        ):
            self.assertTrue(choose_nearer(self.field, "月麻", Mock(), 90))
        self.assertEqual(
            self.game.click.call_args_list,
            [call(1320, 710), call(1430, 710), call(2232, 1335)],
        )
        self.game.hold.assert_called_once_with("ESC", 0.10)

    def test_waypoint_search_closes_the_editor_and_opens_another_verified_node(self):
        self.game.frame.side_effect = [
            self.free,
            self.free,
            self.editor,
            self.free,
            self.free,
            self.node,
        ]
        travel = MapEscape(self.nav, log=Mock())
        travel.finder.find = Mock(return_value=[(0.96, 1282, 690), (0.94, 1430, 650)])
        travel.wait_arrival = Mock()
        name, button = waypoint_details(self.nav, self.node)
        self.assertEqual(travel.relocate(), name)
        self.assertEqual(
            self.game.click.call_args_list,
            [call(1282, 690), call(1430, 650), call(*button)],
        )
        self.game.hold.assert_called_once_with("ESC", 0.10)
        travel.wait_arrival.assert_called_once()

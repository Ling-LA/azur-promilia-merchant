import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.map_target import MapChoice, choose_nearer, pin_action, resource_details
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.waypoint import MapEscape, waypoint_details
from merchant.window import normalize_frame


class PlaceRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        for key, name in (
            ("place", "unknown-map-1016.png"),
            ("small", "unknown-map-1016.jpg"),
            ("free", "near-target-map.png"),
            ("node", "soak-unknown-after-map.png"),
            ("resource", "near-target-row.png"),
            ("world", "world.png"),
        ):
            path = ROOT / "data/calibration" / name
            if not path.is_file():
                raise unittest.SkipTest(f"缺少实拍 {name}")
            with Image.open(path) as image:
                setattr(cls, key, normalize_frame(image))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.field = Mock(nav=self.nav, g=self.game)

    def test_specific_panels_take_priority_at_native_and_small_resolution(self):
        for width in (2560, 1024):
            for image, kind in (
                (self.place, "map_place_details"),
                (self.resource, "resource_details"),
                (self.node, "waypoint_details"),
            ):
                with self.subTest(width=width, kind=kind):
                    sample = normalize_frame(
                        image.resize((width, width * 9 // 16), Image.Resampling.LANCZOS)
                    )
                    self.assertEqual(self.nav.scene(sample), kind)
        self.assertEqual(self.nav.scene(self.small), "map_place_details")
        self.assertIsNone(waypoint_details(self.nav, self.place))
        self.assertIsNone(resource_details(self.nav, self.place))

    def test_activity_with_real_travel_button_exits_via_escape(self):
        self.game.frame.side_effect = [self.place, self.free, self.free, self.world]
        self.assertIs(self.nav.go("world"), self.world)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.1)] * 2)
        self.game.click.assert_not_called()

    def test_collection_after_activity_rescans_recentered_map_for_other_named_pin(self):
        self.nav.go = Mock(return_value=self.free)
        self.field.stationary_distance.return_value = 34
        self.game.frame.side_effect = [self.place, self.free, self.resource]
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

    def test_waypoint_rejects_activity_and_only_travels_on_named_node(self):
        self.game.frame.side_effect = [
            self.free,
            self.free,
            self.place,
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

    def test_other_place_with_tracking_footer_never_selects_or_cancels_it(self):
        trackable = self.place.copy()
        box = (1900, 1275, 2520, 1395)
        trackable.paste(self.resource.crop(box), box[:2])
        self.game.frame.side_effect = [trackable, self.free]
        choice = MapChoice()
        self.assertIsNone(
            pin_action(
                self.field, "月麻", Mock(), MapResource(1140, 700, 140), choice=choice
            )
        )
        self.assertTrue(choice.dismissed_panel)
        self.game.click.assert_called_once_with(1140, 700)
        self.game.hold.assert_called_once_with("ESC", 0.1)

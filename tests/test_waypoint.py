import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from merchant.navigation import Navigation
from merchant.map_target import MapTerrain
from merchant.ocr import OCR
from merchant.vision import ASSETS, ROOT, Reader
from merchant.waypoint import MapEscape, Waypoints, unchecked_waypoints
from merchant.window import Stopped, normalize_frame


class WaypointReplay(unittest.TestCase):
    def test_two_rejected_waypoints_follow_the_terrain_through_pans_and_zoom(self):
        directory = ROOT / "data/calibration/map-route-231157"
        if not (directory / "037-map.jpg").exists():
            self.skipTest("缺少星脉重复搜索的实机地图")

        def frame(number):
            with Image.open(directory / f"{number:03}-map.jpg") as image:
                return image.convert("RGB")

        finder = Waypoints()
        start = frame(20)
        origin = MapTerrain(start)
        checked = [(origin, (x, y)) for _, x, y in finder.find(start)]
        self.assertEqual({point for _, point in checked}, {(2047, 484), (1281, 714)})
        for number, expected in ((22, []), (24, []), (26, []), (37, [(113, 976)])):
            with self.subTest(frame=number):
                view = frame(number)
                _, remaining = unchecked_waypoints(view, finder.find(view), checked)
                self.assertEqual([(x, y) for _, x, y in remaining], expected)

    def test_old_hud_followed_by_loading_requires_a_new_stable_hud(self):
        nav = Mock()
        clock = [0.0]
        nav.g.sleep.side_effect = lambda duration: clock.__setitem__(
            0, clock[0] + duration
        )
        with patch("merchant.waypoint.time.monotonic", side_effect=lambda: clock[0]):
            nav.scene.side_effect = ["world", "unknown", "unknown"] + ["world"] * 8
            MapEscape(nav).wait_arrival()
        self.assertGreaterEqual(nav.scene.call_count, 9)

    def test_two_active_designs_and_translucent_locked_point(self):
        frame = Image.new("RGB", (2560, 1440), (45, 114, 89))
        with np.load(ASSETS / "waypoints.npz") as data:
            for key, xy in [
                ("leaf", (450, 700)),
                ("flame", (800, 460)),
                ("inactive", (1100, 1000)),
            ]:
                frame.paste(Image.fromarray(data[key]), xy)
        found = Waypoints().find(frame)
        self.assertEqual({(x, y) for _, x, y in found}, {(471, 730), (821, 490)})

    def test_separate_real_map_crop(self):
        path = ROOT / "data/calibration/waypoint-map.png"
        if not path.exists():
            self.skipTest("本机没有独立地图样本")
        with Image.open(path) as frame:
            found = Waypoints().find(frame.convert("RGB"))
        self.assertEqual(len(found), 1)
        _, x, y = found[0]
        self.assertLess(abs(x - 1167) + abs(y - 800), 10)

    def test_only_active_travel_button_on_waypoint_details(self):
        nav = Mock()
        escape = MapEscape(nav)
        active = Image.new("RGB", (2560, 1440), (50, 50, 53))
        disabled = Image.new("RGB", active.size, (175, 175, 175))
        for title, action, frame, ok in [
            ("雾叶密林·星脉节点", "传送", active, True),
            ("雾叶密林·星脉节点", "前往", active, False),
            ("雾叶密林·星脉节点", "传送", disabled, False),
            ("雾叶密林·星脉节点未解锁", "传送", active, False),
            ("唤雷遗迹·简易节点", "传送", active, True),
            ("唤雷遗迹·简易节点", "传送", disabled, False),
            ("唤雷遗迹·简易节点未激活", "传送", active, False),
            ("星脉矿石", "传送", active, False),
            ("月麻", "传送", active, False),
        ]:
            with self.subTest(title=title, action=action, ok=ok):
                nav.labels.side_effect = [
                    [(title, (2120, 90))],
                    [(action, (2230, 1333))],
                ]
                self.assertEqual(bool(escape.panel(frame)), ok)


class WaypointNavigationReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)

    def image(self, name):
        path = ROOT / "data/calibration" / (name + ".png")
        if not path.exists():
            self.skipTest("本机缺少该次实机截图")
        with Image.open(path) as f:
            return normalize_frame(f)

    def test_restarted_on_simple_node_returns_via_map_and_hub_to_orders(self):
        node = self.image("soak-unknown-after-map")
        map_screen, world, menu, hub, board = (
            self.image(name) for name in ("map", "world", "menu_720", "hub", "orders")
        )
        self.game.frame.side_effect = [
            node,
            map_screen,
            map_screen,
            world,
            world,
            menu,
            menu,
            hub,
            hub,
            board,
            board,
        ]
        self.assertIs(self.nav.go("orders"), board)
        self.assertEqual(self.game.hold.call_args_list, [call("ESC", 0.1)] * 3)
        # Only the home menu and the order board are clicked.
        self.assertEqual(self.game.click.call_count, 2)
        self.assertEqual(self.game.click.call_args_list[-1], call(2054, 1286))

    def test_relocate_uses_enabled_simple_node_and_confirms_arrival(self):
        map_screen = self.image("map")
        node = self.image("soak-unknown-after-map")
        self.game.frame.side_effect = [map_screen, map_screen, node]
        travel = MapEscape(self.nav, log=Mock())
        travel.finder.find = Mock(return_value=[(0.95, 1280, 720)])
        travel.wait_arrival = Mock()
        self.assertEqual(travel.relocate(), "唤雷遗迹·简易节点")
        self.assertEqual(
            self.game.click.call_args_list, [call(1280, 720), call(2232, 1335)]
        )
        travel.wait_arrival.assert_called_once()

    def test_node_name_and_travel_caption_at_supported_resolutions(self):
        node = self.image("soak-unknown-after-map")
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                frame = normalize_frame(node.resize((width, width * 9 // 16)))
                self.assertEqual(self.nav.scene(frame), "waypoint_details")
                name, (x, y) = MapEscape(self.nav).panel(frame)
                self.assertEqual(name, "唤雷遗迹·简易节点")
                self.assertLess(max(abs(x - 2232), abs(y - 1335)), 5)

    def test_unrelated_page_or_missing_map_heading_cannot_close_or_teleport(self):
        node = self.image("soak-unknown-after-map")
        for box in ((110, 32, 283, 98), (1995, 42, 2516, 134)):
            with self.subTest(box=box):
                altered = node.copy()
                altered.paste((57, 56, 57), box)
                self.assertEqual(self.nav.scene(altered), "unknown")
                self.assertIsNone(MapEscape(self.nav).panel(altered))
                self.game.frame.return_value = altered
                with self.assertRaisesRegex(Stopped, "无法识别"):
                    self.nav.go("map")
                self.game.hold.assert_not_called()
                self.game.click.assert_not_called()

    def test_inactive_button_on_real_node_can_be_closed_but_cannot_travel(self):
        node = self.image("soak-unknown-after-map")
        node.paste((175, 175, 175), (1999, 1318, 2071, 1348))
        self.assertEqual(self.nav.scene(node), "waypoint_details")
        self.assertIsNone(MapEscape(self.nav).panel(node))
        self.game.click.assert_not_called()

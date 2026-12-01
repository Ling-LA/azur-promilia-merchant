import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.field import Field, FieldTargetUnavailable
from merchant.map_target import pin_action
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.waypoint import MapEscape, NoAlternativeWaypoint, UnverifiedWaypoint
from merchant.window import normalize_frame


class OverlapRouteReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def setUp(self):
        self.g = Mock()
        self.nav = Navigation(self.g, self.reader)
        self.popup = self.image("map-overlap-feeding.png")
        self.free = self.image("map.png")
        self.resource = self.image("near-target-row.png")
        self.node = self.image("soak-unknown-after-map.png")

    def image(self, name):
        path = ROOT / "data/calibration" / name
        if not path.is_file():
            self.skipTest(f"缺少实测截图 {name}")
        with Image.open(path) as frame:
            return normalize_frame(frame)

    def test_map_menu_is_distinct_from_the_map_on_both_live_captures(self):
        for frame in (self.popup, self.image("terrain-live-210318/frame-048.jpg")):
            self.assertEqual(self.nav.scene(frame), "map_overlap")
        self.assertEqual(self.nav.scene(self.free), "map")

    def test_catalog_stock_recovery_closes_list_and_opens_the_catalog_once(self):
        catalog = self.image("catalog_tracked.png")
        self.g.frame.side_effect = [
            self.popup,
            self.free,
            self.free,
            catalog,
            catalog,
            catalog,
        ]
        field = Field(self.nav, Mock(), Mock())
        _, state = field.select("月麻")
        self.assertEqual(state["name"], "月麻")
        self.assertTrue(state["owned"].isdigit())
        self.g.hold.assert_called_once_with("ESC", 0.1)
        self.g.click.assert_called_once_with(2467, 955)

    def test_named_material_picks_second_row_and_reads_its_detail(self):
        self.g.frame.side_effect = [self.popup, self.resource]
        field = Mock(g=self.g, nav=self.nav)
        action = pin_action(field, "月麻", Mock(), MapResource(1280, 720, 20))
        self.assertEqual(action, "追踪")
        self.assertEqual(
            self.g.click.call_args_list, [call(1280, 720), call(1674, 828)]
        )

    def test_missing_material_closes_the_list_without_selecting_either_row(self):
        self.g.frame.side_effect = [self.popup, self.popup, self.free]
        field = Mock(g=self.g, nav=self.nav)
        self.assertIsNone(pin_action(field, "软木", Mock(), MapResource(1280, 720, 20)))
        self.g.hold.assert_called_once_with("ESC", 0.1)
        self.g.click.assert_called_once_with(1280, 720)

    def test_excluded_node_in_the_open_list_is_closed_without_a_click(self):
        self.g.frame.side_effect = [self.popup, self.popup, self.free] + [self.free] * 7
        travel = MapEscape(self.nav, Mock())
        travel.finder.find = Mock(return_value=[])
        with self.assertRaises(NoAlternativeWaypoint):
            travel.relocate(excluded={"帝那图姆·简易节点"})
        self.g.hold.assert_called_once_with("ESC", 0.1)
        self.g.click.assert_not_called()

    def test_travel_only_picks_first_row_and_transfers_when_place_matches(self):
        for title, allowed in (
            ("帝那图姆·简易节点", True),
            ("唤雷遗迹·简易节点", False),
        ):
            with (
                self.subTest(title=title),
                patch(
                    "merchant.waypoint.waypoint_details",
                    return_value=(title, (2232, 1335)),
                ),
            ):
                self.g.reset_mock()
                self.g.frame.side_effect = [
                    self.popup,
                    self.node,
                    self.node,
                    self.free,
                ] + [self.free] * 7
                travel = MapEscape(self.nav, Mock())
                travel.finder.find = Mock(return_value=[])
                travel.wait_arrival = Mock()
                if allowed:
                    self.assertEqual(travel.relocate(), title)
                    travel.wait_arrival.assert_called_once()
                    self.assertEqual(
                        self.g.click.call_args_list, [call(1658, 755), call(2232, 1335)]
                    )
                else:
                    with self.assertRaises(UnverifiedWaypoint):
                        travel.relocate()
                    self.g.click.assert_called_once_with(1658, 755)
                    travel.wait_arrival.assert_not_called()

    def test_unverified_map_temporarily_defers_only_current_field_target(self):
        field = Field(Mock(), Mock(), Mock())
        problem = UnverifiedWaypoint("未核实其他星脉")
        with (
            patch.object(field, "collect", side_effect=problem),
            self.assertRaises(FieldTargetUnavailable) as fail,
        ):
            field.run("月麻", pick=True)
        self.assertIs(fail.exception.__cause__, problem)
        field.db.begin.assert_not_called()


if __name__ == "__main__":
    unittest.main()

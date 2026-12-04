import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.field import Field, FieldTargetUnavailable
from merchant.map_overlap import OverlapRow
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
        self.g.click.assert_called_once_with(2469, 953)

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
        self.g.frame.side_effect = (
            [self.popup, self.popup, self.free] + [self.free] * 7 + [self.image("world.png")]
        )
        travel = MapEscape(self.nav, Mock())
        travel.finder.find = Mock(return_value=[])
        with self.assertRaises(NoAlternativeWaypoint):
            travel.relocate(excluded={"帝那图姆·简易节点"})
        self.assertEqual(self.g.hold.call_args_list, [call("ESC", 0.1), call("ESC", 0.1)])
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
                ] + [self.free] * 7 + [self.image("world.png")]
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


class AnonymousNodePreview(unittest.TestCase):
    def test_only_a_stable_icon_and_two_matching_active_detail_reads_can_transfer(self):
        first = OverlapRow((1658, 755), (0, 0, 76, 60), None, "waypoint_preview")
        moved = OverlapRow((1682, 755), first.icon_box, None, "waypoint_preview")
        valid = ("帝那图姆·简易节点", (2232, 1335))
        for rows, second, excluded, expected in (
            ([[first], [first]], valid, set(), [call(*first.xy), call(*valid[1])]),
            ([[first], [moved]], valid, set(), []),
            ([[first, moved], [first, moved]], valid, set(), []),
            (
                [[first], [first]],
                ("唤雷遗迹·简易节点", valid[1]),
                set(),
                [call(*first.xy)],
            ),
            ([[first], [first]], (valid[0], None), set(), [call(*first.xy)]),
            ([[first], [first]], valid, {"帝那图姆简易节点"}, [call(*first.xy)]),
        ):
            with self.subTest(rows=rows, second=second, excluded=excluded):
                nav = Mock()
                travel = MapEscape(nav, Mock())
                travel.wait_arrival = Mock()
                travel.selection_frame = Mock(
                    side_effect=[
                        ("next_menu", "map_overlap"),
                        ("panel", "waypoint_details"),
                    ]
                )
                nav.scene.return_value = "waypoint_details"
                with (
                    patch("merchant.waypoint.overlap_rows", side_effect=rows),
                    patch(
                        "merchant.waypoint.waypoint_details",
                        side_effect=[valid, second],
                    ),
                ):
                    chosen, _ = travel.inspect(
                        "first_menu", excluded, scene="map_overlap"
                    )
                self.assertEqual(nav.click.call_args_list, expected)
                self.assertEqual(chosen, valid[0] if len(expected) == 2 else None)
                self.assertEqual(
                    travel.wait_arrival.call_count, int(len(expected) == 2)
                )


if __name__ == "__main__":
    unittest.main()

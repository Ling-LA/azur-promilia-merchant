import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import Field, Marker, Sprite
from merchant.map_target import (
    choose_alternative,
    choose_nearer,
    matching_row,
    resource_details,
)
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import Reader, ROOT


class PointSelection(unittest.TestCase):
    def setUp(self):
        self.field = Mock()
        self.nav = self.field.nav
        self.point = MapResource(1371, 622, 134.0)
        self.field.stationary_distance.return_value = 34
        target = patch(
            "merchant.map_target.nearby_resources", return_value=[self.point]
        )
        self.points = target.start()
        self.addCleanup(target.stop)

    def choose(self):
        return choose_nearer(self.field, "月麻", object(), 896)

    def test_matching_detail_and_measured_shorter_distance(self):
        self.nav.wait.side_effect = [
            ("list", "map_overlap"),
            ("detail", "resource_details"),
        ]
        with (
            patch("merchant.map_target.matching_row", return_value=(1634, 758)),
            patch(
                "merchant.map_target.resource_details", return_value=("月麻", "追踪")
            ),
        ):
            self.assertTrue(self.choose())
        self.assertEqual(
            [entry.args for entry in self.nav.click.call_args_list],
            [(1371, 622), (1634, 758), (2232, 1335)],
        )
        self.nav.go.assert_called_with("world")

    def test_wrong_resource_or_waypoint_cannot_authorize_selection(self):
        for scene, details in [
            ("resource_details", ("红果", "追踪")),
            ("waypoint_details", None),
        ]:
            with (
                self.subTest(scene=scene),
                patch("merchant.map_target.resource_details", return_value=details),
                patch("merchant.map_target.map_player", return_value=None),
            ):
                self.nav.wait.return_value = ("frame", scene)
                self.nav.click.reset_mock()
                self.assertFalse(self.choose())
                self.nav.click.assert_called_once_with(1371, 622)
        self.field.stationary_distance.assert_not_called()

    def test_already_tracked_and_still_far_requires_no_toggle(self):
        self.nav.wait.return_value = ("frame", "resource_details")
        self.field.stationary_distance.return_value = 896
        with patch(
            "merchant.map_target.resource_details", return_value=("月麻", "取消追踪")
        ):
            self.assertFalse(self.choose())
        self.nav.click.assert_called_once_with(1371, 622)

    def test_without_verified_player_or_material_there_is_no_map_click(self):
        self.points.return_value = []
        self.nav.go.return_value = Image.new("RGB", (2560, 1440))
        self.assertFalse(self.choose())
        self.nav.click.assert_not_called()
        self.nav.go.assert_called_with("world")

    def test_hostile_point_is_skipped_and_a_different_nearby_world_bearing_is_confirmed(
        self,
    ):
        self.points.return_value = [self.point, MapResource(1570, 571, 230)]
        self.field.stationary_marker.side_effect = [
            Marker(1280, 720, 29),
            Marker(1610, 810, 42),
        ]
        with (
            patch("merchant.map_target.map_player", return_value=(1280, 720)),
            patch(
                "merchant.map_target.pin_action", side_effect=["取消追踪", "追踪"]
            ) as inspect,
        ):
            self.assertTrue(choose_alternative(self.field, "月麻", object()))
        self.assertEqual(
            [call.args[-1] for call in inspect.call_args_list], self.points.return_value
        )
        self.nav.click.assert_called_once_with(2232, 1335)
        self.field.g.hold.assert_not_called()

    def test_unknown_far_or_same_approach_cannot_resume_toward_a_challenge(self):
        for new in (None, Marker(1282, 723, 31), Marker(1700, 720, 151)):
            with self.subTest(new=new):
                self.field.stationary_marker.side_effect = [Marker(1280, 720, 26), new]
                with (
                    patch("merchant.map_target.map_player", return_value=(1280, 720)),
                    patch("merchant.map_target.pin_action", return_value="追踪"),
                ):
                    self.assertFalse(choose_alternative(self.field, "月麻", object()))
                self.nav.go.assert_called_with("world")
                self.field.g.hold.assert_not_called()

    def test_recovery_can_leave_a_four_metre_tree_for_a_confirmed_tree_on_the_same_bearing(
        self,
    ):
        with (
            patch("merchant.map_target.map_player", return_value=(1280, 720)),
            patch("merchant.map_target.pin_action", return_value="追踪"),
        ):
            for metres, expected in ((7, False), (30, True), (155, False)):
                with self.subTest(metres=metres):
                    self.field.stationary_marker.side_effect = [
                        Marker(1280, 720, 4),
                        Marker(1282, 722, metres),
                    ]
                    self.assertIs(
                        choose_alternative(
                            self.field, "硬木", object(), leaving_interaction=True
                        ),
                        expected,
                    )
        self.field.g.hold.assert_not_called()


class PointScreens(unittest.TestCase):
    def test_actual_hud_map_overlap_and_34_metre_replacement_with_unreadable_old_range(
        self,
    ):
        folder = ROOT / "data/calibration"
        names = (
            "near-target-map",
            "near-target-selected",
            "near-target-row",
            "catalog_tracked",
            "near-target-hud-before",
            "near-target-hud-after",
        )
        if not all((folder / (name + ".png")).is_file() for name in names):
            self.skipTest("缺少同材料近点换点实拍")
        frames = []
        for name in names:
            with Image.open(folder / (name + ".png")) as image:
                frames.append(image.convert("RGB"))
        free, popup, detail, catalog, old, new = frames
        nav = Navigation(Mock(), Reader(OCR()))
        self.addCleanup(nav.r.ocr.close)
        field = Field(nav, None, Mock())
        sprite = Sprite(catalog)
        tracked = False
        selections = iter([(popup, "map"), (detail, "resource_details")])

        def wait(scenes):
            if scenes == {"world"}:
                return (new if tracked else old), "world"
            return next(selections)

        def click(x, y):
            nonlocal tracked
            if (x, y) == (2232, 1335):
                tracked = True

        nav.go = Mock(side_effect=lambda scene: free if scene == "map" else new)
        nav.wait = Mock(side_effect=wait)
        nav.click = Mock(side_effect=click)
        self.assertTrue(choose_alternative(field, "月麻", sprite))
        self.assertEqual(nav.click.call_args_list[0].args, (1371, 622))
        self.assertIn("34 米", field.log.call_args.args[0])
        nav.g.hold.assert_not_called()

    def test_real_map_overlap_and_named_action(self):
        base = ROOT / "data" / "calibration"
        filenames = [
            "near-target-map",
            "near-target-selected",
            "near-target-row",
            "catalog_tracked",
        ]
        if not all((base / (name + ".png")).is_file() for name in filenames):
            self.skipTest("本机缺少传送后近点实拍")
        frames = []
        for name in filenames:
            with Image.open(base / (name + ".png")) as image:
                frames.append(image.convert("RGB"))
        free, popup, detail, catalog = frames
        nav = Navigation(None, Reader(OCR()))
        self.addCleanup(nav.r.ocr.close)
        sprite = Sprite(catalog)
        self.assertIsNone(matching_row(nav, free, "月麻", sprite))
        self.assertIsNotNone(matching_row(nav, popup, "月麻", sprite))
        self.assertIsNone(matching_row(nav, popup, "软木", sprite))
        self.assertEqual(nav.scene(detail), "resource_details")
        self.assertEqual(resource_details(nav, detail), ("月麻", "追踪"))

import math
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from merchant.field import Marker, Sprite
from merchant.map_overlap import OverlapRow
from merchant.map_target import (
    MapChoice,
    MapTerrain,
    PointHistory,
    choose_alternative,
    matching_row,
    relocate_menu_pin,
    remember_tracked,
)
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class StackedMapReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = ROOT / "data/calibration"
        images = []
        for name in (
            "near-target-map",
            "near-target-selected",
            "near-target-row",
            "catalog_tracked",
        ):
            path = folder / (name + ".png")
            if not path.is_file():
                raise unittest.SkipTest("缺少采集叠点回放实图")
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        cls.free, cls.menu, cls.detail, catalog = images
        cls.sprite = Sprite(catalog)
        cls.terrain = MapTerrain(cls.free)
        cls.group = MapResource(1371, 622, 134)
        cls.old = (1043, 572)
        # Re-centre a different real map location, with the same selection ring
        # and details panel, to replay "same name, geographically different".
        x, y = cls.old
        moved = cv2.warpAffine(
            np.asarray(cls.free),
            np.float32([[1, 0, 1279 - x], [0, 1, 726 - y]]),
            cls.free.size,
        )
        cls.old_detail = Image.fromarray(moved)
        for box in ((1185, 625, 1375, 815), (1890, 0, 2560, 1440)):
            cls.old_detail.paste(cls.detail.crop(box), box[:2])

    def setUp(self):
        self.f = Mock()
        self.history = PointHistory()
        self.history.located_failure(self.terrain, self.old)
        self.f.stationary_marker.side_effect = [
            Marker(1080, 780, 22),
            Marker(1540, 805, 65),
        ]

    def test_real_two_named_rows_and_same_group_after_map_recentres(self):
        ocr = OCR()
        self.addCleanup(ocr.close)
        n = Navigation(Mock(), Reader(ocr))
        first = MapChoice()
        xy1 = matching_row(n, self.menu, "月麻", self.sprite, choice=first)
        second = MapChoice(row_index=1, menu_signature=first.menu_signature)
        xy2 = matching_row(n, self.menu, "月麻", self.sprite, choice=second)
        self.assertEqual(first.row_count, 2)
        self.assertGreater(xy2[1] - xy1[1], 50)
        found = relocate_menu_pin(
            self.terrain, (self.group.x, self.group.y), self.detail, self.sprite
        )
        self.assertLess(math.hypot(found.x - 1279, found.y - 726), 4)
        self.assertGreater(
            math.hypot(found.x - self.group.x, found.y - self.group.y), 100
        )

    def play(self, buttons, indices, *, changed=False, blank=False):
        rows = [
            OverlapRow((1658, 755 + 72 * i), (), "硬木", "resource")
            for i in range(len(buttons))
        ]
        state = {"group": 0, "row": None, "scene": "map"}
        self.clicks = []
        self.selected = []

        def go(scene):
            state["scene"] = scene
            if scene == "map":
                return self.detail if state["group"] else self.free

        def click(x, y):
            self.clicks.append((x, y))
            if (x, y) == (2232, 1335):
                self.selected.append(state["row"])
            elif (x, y) in [r.xy for r in rows]:
                state["row"] = [r.xy for r in rows].index((x, y))
                state["scene"] = "resource_details"
            else:
                state["group"] += 1
                state["scene"] = "map_overlap"

        def wait(scenes):
            scene = state["scene"]
            if scene == "resource_details":
                return (
                    self.old_detail if state["row"] in indices else self.detail
                ), scene
            if scene == "map_overlap" and "map_overlap" not in scenes:
                state["scene"] = "map"
                return self.detail, "map"
            return self.menu, scene

        def menu(*a, **kw):
            nonlocal changed
            if changed and state["group"] > 1:
                if changed == "transient":
                    changed = False
                return rows[:-1]
            return rows

        self.f.nav.go.side_effect = go
        self.f.nav.click.side_effect = click
        self.f.nav.wait.side_effect = wait
        self.enterContext(patch("merchant.map_target.overlap_rows", side_effect=menu))
        self.enterContext(
            patch(
                "merchant.map_target.resource_details",
                side_effect=lambda *a: ("硬木", buttons[state["row"]]),
            )
        )
        self.enterContext(
            patch("merchant.map_target.nearby_resources", return_value=[self.group])
        )
        self.enterContext(
            patch("merchant.map_target.map_player", return_value=(1279, 720))
        )
        if blank:
            self.enterContext(
                patch("merchant.map_target.relocate_menu_pin", return_value=None)
            )

    def test_first_row_failed_location_second_row_is_verified_and_tracked(self):
        self.play(["追踪", "追踪"], {0})
        self.assertTrue(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [1])
        self.assertEqual(self.clicks[1], (1658, 755))
        self.assertLess(math.dist(self.clicks[2], (1279, 726)), 4)
        self.assertEqual(self.clicks[3], (1658, 827))
        self.assertLess(
            math.dist(
                self.history.current[0].locate(self.history.current[1], self.terrain)[
                    :2
                ],
                (1371, 622),
            ),
            4,
        )

    def test_cancel_tracking_and_same_failed_detail_both_skipped_before_third_row(self):
        self.play(["取消追踪", "追踪", "追踪"], {0, 1})
        self.assertTrue(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [2])
        self.assertEqual(self.clicks[-2:], [(1658, 899), (2232, 1335)])

    def test_all_named_rows_lead_to_same_site_no_track_button_is_pressed(self):
        self.play(["追踪", "追踪"], {0, 1})
        self.assertFalse(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [])
        self.assertIn((1658, 827), self.clicks)

    def test_failed_map_icon_can_open_another_named_row_without_retracking_old_site(
        self,
    ):
        self.play(["追踪", "追踪"], {1})
        self.history = PointHistory()
        self.history.located_failure(self.terrain, (self.group.x, self.group.y))
        self.assertTrue(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [1])
        terrain, point = self.history.current
        self.assertLess(math.dist(terrain.locate(point, self.terrain)[:2], self.old), 4)

    def test_second_row_requires_same_menu_after_recentering(self):
        self.play(["追踪", "追踪"], {0}, changed=True)
        self.assertFalse(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [])
        self.assertNotIn((1658, 827), self.clicks)

    def test_partially_drawn_reopened_menu_is_read_again_before_clicking(self):
        self.play(["追踪", "追踪"], {0}, changed="transient")
        self.assertTrue(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.selected, [1])

    def test_registration_failure_does_not_replay_old_map_or_row_coordinates(self):
        self.play(["追踪", "追踪"], {0}, blank=True)
        self.assertFalse(
            choose_alternative(self.f, "硬木", self.sprite, history=self.history)
        )
        self.assertEqual(self.clicks, [(1371, 622), (1658, 755)])

    def test_reopened_map_can_finish_drawing_the_exact_group_after_the_first_row(self):
        self.play(["追踪", "追踪"], {0})
        go = self.f.nav.go.side_effect
        reopened = []
        # Terrain and controls can already be visible while the resource
        # icon at the registered position has not finished drawing.
        loading = self.detail.copy()
        loading.paste(self.detail.crop((1010, 770, 1180, 940)), (1195, 640))

        def draw_map(scene):
            frame = go(scene)
            if scene == "map" and len(self.clicks) == 2:
                reopened.append(frame)
                if len(reopened) < 3:
                    return loading
            return frame

        self.f.nav.go.side_effect = draw_map
        self.assertTrue(choose_alternative(self.f, "硬木", self.sprite, history=self.history))
        self.assertEqual(len(reopened), 3)
        self.assertEqual(self.selected, [1])
        self.assertNotEqual(self.clicks[0], self.clicks[2])

    def test_old_tracked_site_can_be_on_second_row(self):
        self.play(["追踪", "取消追踪"], {1})
        history = PointHistory()
        history.mark_failed()
        with (
            patch("merchant.map_target.large_pointer", return_value=False),
            patch("merchant.map_target.tracked_banner", return_value=True),
        ):
            self.assertTrue(remember_tracked(self.f, "硬木", self.sprite, history))
        self.assertEqual(self.selected, [])
        terrain, point = history.failed[0]
        self.assertLess(math.dist(terrain.locate(point, self.terrain)[:2], self.old), 4)


if __name__ == "__main__":
    unittest.main()

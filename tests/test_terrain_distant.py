import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from merchant.field import Marker, Sprite
from merchant.map_target import (
    MapChoice,
    MapTerrain,
    PendingSelection,
    PointHistory,
    UnlocatedPoint,
    choose_alternative,
    distant_detail,
)
from merchant.navigation import Navigation
from merchant.nearby import MapResource, map_player
from merchant.ocr import OCR
from merchant.vision import Reader
from tests.calibration_frames import open_calibration


class Terrain:
    descriptors = True
    xy = range(16)

    def locate(self, position, view):
        return (*position, 42)


class TerrainMapScreens(unittest.TestCase):
    def test_catalogue_portrait_is_repeatable_after_other_map_scans(self):
        with open_calibration("catalog_tracked.png") as source:
            frame = source.convert("RGB")
        cv2.setRNGSeed(0)
        original = Sprite(frame)
        # With a different initial colour clustering the same flax portrait
        # included the light catalogue background and missed its named map pin.
        cv2.setRNGSeed(61)
        reopened = Sprite(frame)
        np.testing.assert_array_equal(reopened.mask, original.mask)

    def test_reopens_the_same_map_pin_even_though_the_named_detail_recentres_terrain(
        self,
    ):
        frames = []
        for name in (
            "near-target-map",
            "near-target-selected",
            "near-target-row",
            "catalog_tracked",
        ):
            with open_calibration(name + ".png") as image:
                frames.append(image.convert("RGB"))
        free, overlap, detail, catalogue = frames
        original = MapTerrain(free)
        anchor = MapTerrain(detail), (1279, 726)
        group = original, (1371, 622)
        pending = PendingSelection(
            anchor,
            (original, map_player(free)),
            Marker(450, 700, None),
            False,
            False,
            overview=group,
        )
        history = PointHistory()
        history.failed.append((original, (1043, 571)))
        ocr = OCR()
        self.addCleanup(ocr.close)
        nav = Navigation(Mock(), Reader(ocr))
        nav.go = Mock(return_value=free)
        nav.wait = Mock(
            side_effect=[
                (overlap, "map_overlap"),
                (detail, "resource_details"),
                (detail, "resource_details"),
            ]
        )
        action, site = distant_detail(
            Mock(nav=nav), "月麻", Sprite(catalogue), history, pending
        )
        self.assertEqual(action, "追踪")
        self.assertTrue(history.matches_any([anchor], *site))
        self.assertNotIn(
            (2232, 1335), [call.args for call in nav.g.click.call_args_list]
        )


class TerrainDistanceReplay(unittest.TestCase):
    def setUp(self):
        self.field = Mock()
        self.terrain = Terrain()
        self.history = PointHistory()
        self.history.current = (self.terrain, (960, 380))
        self.history.mark_failed()
        self.points = [MapResource(x, 580, 90) for x in (1120, 1390, 1700)]
        self.ranges = dict(zip(self.points, (237, 167, 216)))
        self.selected = self.inspected = None
        self.actions = []
        self.unreadable = set()
        self.failed_clicks = set()
        self.enterContext(
            patch("merchant.map_target.MapTerrain", return_value=self.terrain)
        )
        self.enterContext(
            patch("merchant.map_target.map_player", return_value=(1280, 720))
        )
        self.enterContext(
            patch("merchant.map_target.nearby_resources", return_value=self.points)
        )
        self.enterContext(
            patch("merchant.map_target.pin_details", side_effect=self.details)
        )
        self.field.stationary_marker.side_effect = self.marker
        self.field.terrain_marker.return_value = None
        self.field.nav.click.side_effect = self.click

    def details(self, field, item, sprite, point, frame, *, choice=None):
        self.inspected = point
        if point in self.unreadable:
            action = None
        else:
            action = "取消追踪" if point == self.selected else "追踪"
        yield action, choice or MapChoice()

    def click(self, x, y):
        self.assertEqual((x, y), (2232, 1335))
        self.actions.append(self.inspected)
        if (
            self.inspected,
            self.actions.count(self.inspected),
        ) not in self.failed_clicks:
            self.selected = self.inspected

    def marker(self, sprite, *, require_distance=True):
        if not self.selected:
            return Marker(1280, 720, None)
        distance = self.ranges[self.selected]
        return (
            Marker(1680, 720, distance)
            if distance is not None or not require_distance
            else None
        )

    def choose(self, reason="地形受阻"):
        result = choose_alternative(
            self.field, "硬木", object(), history=self.history, reason=reason
        )
        self.field.g.hold.assert_not_called()
        return result

    def test_237_167_216_metres_reselects_confirmed_167_when_no_near_point_works(self):
        self.assertTrue(self.choose())
        self.assertEqual(self.actions, [*self.points, self.points[1]])
        self.assertEqual(self.history.current[1], (self.points[1].x, self.points[1].y))
        self.assertIsNone(self.history.pending)

    def test_near_point_is_preferred_even_after_a_stable_far_read(self):
        self.ranges[self.points[2]] = 88
        self.assertTrue(self.choose())
        self.assertEqual(self.actions, self.points)
        self.assertEqual(self.history.current[1][0], self.points[2].x)

    def test_unreadable_near_candidate_preserves_previous_237_metre_choice(self):
        self.ranges[self.points[1]] = None
        self.unreadable.add(self.points[2])
        self.assertTrue(self.choose())
        self.assertEqual(self.actions, [*self.points[:2], self.points[0]])

    def test_unsuccessful_reselection_cannot_accept_a_similar_stale_distance(self):
        self.ranges = dict(zip(self.points, (237, 167, 169)))
        self.failed_clicks.add((self.points[1], 2))
        self.assertTrue(self.choose())
        self.assertEqual(self.selected, self.points[2])
        self.assertEqual(self.history.current[1][0], self.points[2].x)
        self.assertEqual(self.actions, [*self.points, self.points[1]])

    def test_distant_fallback_is_not_available_for_hostile_or_receipt_recovery(self):
        for reason in ("遇敌", "待核对采集"):
            with self.subTest(reason=reason):
                self.selected = None
                self.assertFalse(self.choose(reason))
                self.assertIsNone(self.history.current)

    def test_unlocated_blocked_point_or_enemy_cannot_authorize_far_choice(self):
        self.history.failed = []
        self.history.active_failed = None
        self.assertFalse(self.choose())
        self.history.unlocated = [UnlocatedPoint([], 0, True)]
        self.assertFalse(self.choose())
        self.assertIsNone(self.history.current)

    def pending(self, point):
        origin = self.terrain, (point.x, point.y)
        return PendingSelection(
            origin,
            (self.terrain, (1280, 720)),
            Marker(1280, 720, None),
            False,
            False,
            overview=origin,
        )

    def test_previous_237_metre_tracking_confirmation_survives_the_next_scan(self):
        point = self.points[0]
        del self.points[1:]
        self.selected = point
        self.history.pending = self.pending(point)
        self.field.nav.wait.return_value = object(), "resource_details"
        with patch(
            "merchant.map_target.resource_details", return_value=("硬木", "取消追踪")
        ):
            self.assertTrue(self.choose())
        self.assertEqual(self.actions, [])
        self.assertEqual(self.history.current[1], (point.x, point.y))

    def test_gold_pulsing_pin_needs_the_same_named_detail_centre(self):
        point = self.points[0]
        pending = self.pending(point)
        del self.points[:]
        with (
            patch("merchant.map_target.tracked_banner", return_value=True),
            patch("merchant.map_target.active_pin_candidates", return_value=[point]),
            patch("merchant.map_target.pin_details") as details,
        ):
            for shifted in (0, 35):
                with self.subTest(shifted=shifted):
                    anchor = self.terrain, (point.x + shifted, point.y)
                    details.return_value = [
                        ("取消追踪", MapChoice(require_centre=True, anchor=anchor))
                    ]
                    action, site = distant_detail(
                        self.field, "硬木", object(), self.history, pending
                    )
                    self.assertEqual(action, None if shifted else "取消追踪")
                    self.assertEqual(site, None if shifted else pending.anchor)
        self.assertEqual(self.actions, [])

    def test_stably_tracked_unknown_range_can_recover_distance_after_camera_settles(
        self,
    ):
        self.ranges[self.points[0]] = None
        self.unreadable.update(self.points[1:])

        # The post-turn bearing is identical to the baseline, with a newly
        # legible range. Identity comes from the active pin's geographical site.
        def after_turn(_):
            self.assertIsNone(self.history.pending.old_marker)
            return Marker(1280, 720, 83)

        self.field.terrain_marker.side_effect = after_turn
        self.assertTrue(self.choose())
        self.assertEqual(self.actions, [self.points[0]])
        self.field.terrain_marker.assert_called_once()
        self.assertNotIn("advance", self.field.terrain_marker.call_args.kwargs)

    def test_two_failed_range_reads_use_one_bounded_probe_then_try_a_different_site(
        self,
    ):
        self.ranges = dict.fromkeys(self.points, None)
        self.unreadable.update(self.points[1:])
        self.field.terrain_marker.return_value = Marker(1280, 720, None)
        self.assertFalse(self.choose())
        self.assertEqual(
            sum(
                call.kwargs.get("advance", False)
                for call in self.field.terrain_marker.call_args_list
            ),
            1,
        )
        deferred = self.selected
        self.assertTrue(
            self.history.terrain_deferred((self.terrain, (deferred.x, deferred.y)))
        )
        self.actions.clear()
        self.unreadable.remove(self.points[1])
        self.field.terrain_marker.side_effect = lambda _, *, advance=False: Marker(
            1280, 720, 37 if advance else None
        )
        self.assertTrue(self.choose())
        self.assertNotEqual(self.selected, deferred)
        self.assertNotIn(deferred, self.actions)

    def test_two_visible_portraits_try_the_next_site_in_the_same_pass(self):
        self.ranges = dict.fromkeys(self.points, None)
        self.unreadable.add(self.points[2])
        advances = []

        def read(_, *, advance=False):
            if advance:
                advances.append(self.selected)
            return Marker(1280, 720, 61 if len(advances) == 2 else None)

        self.field.terrain_marker.side_effect = read
        self.assertTrue(self.choose())
        self.assertEqual(advances, self.points[:2])
        self.assertEqual(self.history.current[1][0], self.points[1].x)

    def test_temporarily_unreadable_map_site_is_revisited_after_five_minutes(self):
        pending = self.pending(self.points[0])
        with patch("merchant.map_target.time.monotonic", return_value=100) as clock:
            self.history.defer_terrain(pending)
            clock.return_value = 399
            self.assertTrue(self.history.terrain_deferred(pending.anchor))
            self.assertFalse(
                self.history.terrain_deferred(self.pending(self.points[1]).anchor)
            )
            clock.return_value = 401
            self.assertFalse(self.history.terrain_deferred(pending.anchor))

    def test_only_measure_after_exact_pin_is_actually_tracked(self):
        self.ranges[self.points[0]] = None
        self.unreadable.update(self.points[1:])
        self.failed_clicks.update([(self.points[0], 1), (self.points[0], 2)])
        self.assertFalse(self.choose())
        self.field.terrain_marker.assert_not_called()

    def test_previous_invisible_badge_does_not_prevent_inspection_of_another_known_map_site(
        self,
    ):
        self.field.stationary_marker.side_effect = lambda sprite, **kw: (
            self.marker(sprite, **kw) if self.selected else None
        )
        self.unreadable.update(self.points[:2])
        self.ranges[self.points[2]] = 74
        self.field.terrain_marker.return_value = Marker(1279, 720, 74)
        self.assertTrue(self.choose())
        self.assertEqual(self.actions, [self.points[2]])

    def test_invisible_badge_and_unknown_current_origin_cannot_use_an_older_failure(
        self,
    ):
        self.history.active_failed = None
        self.history.mark_failed()
        self.assertIsNone(self.history.last_failure_site)
        self.field.stationary_marker.return_value = None
        self.field.stationary_marker.side_effect = None
        self.assertFalse(self.choose())
        self.assertEqual(self.actions, [])
        self.field.terrain_marker.assert_not_called()

    def test_hostile_or_unlocated_or_receipt_does_not_turn_or_walk_on_missing_range(
        self,
    ):
        self.ranges = dict.fromkeys(self.points, None)
        for reason in ("遇敌", "待核对采集", "地形受阻"):
            with self.subTest(reason=reason):
                if reason == "地形受阻":
                    self.history.rechecking = True
                self.selected = None
                self.assertFalse(self.choose(reason))
                self.field.terrain_marker.assert_not_called()

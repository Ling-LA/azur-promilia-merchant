import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from merchant.field import Marker, Sprite
from merchant.map_target import (
    MapChoice,
    MapTerrain,
    PendingSelection,
    PointHistory,
    choose_alternative,
    choose_nearer,
    confirm_pending_selection,
    large_pointer,
    map_centre_sample,
    map_resource_points,
    pin_action,
    recentered_pin,
    remember_tracked,
    resource_details,
    selected_pin,
    tracked_banner,
)
from merchant.navigation import Navigation
from merchant.nearby import MapResource
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class PointHistoryReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = ROOT / "data/calibration"
        images = []
        for name in ("near-target-map", "near-target-row", "catalog_tracked"):
            path = directory / (name + ".png")
            if not path.is_file():
                raise unittest.SkipTest("缺少地图平移实拍")
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        cls.free, cls.panned, catalog = images
        cls.sprite = Sprite(catalog)

    def test_panned_real_map_and_zoom_keep_the_failed_site_excluded(self):
        a = MapTerrain(self.free)
        b = MapTerrain(self.panned)
        history = PointHistory()
        history.current = (a, (1371, 622))
        history.mark_failed()
        history.mark_handoff()
        x, y, radius = history.exclusions(b)[0]
        self.assertLess(np.hypot(x - 1279, y - 726), 3)
        self.assertGreater(radius, 10)
        affine = np.float32([[1.22, 0, -240], [0, 1.22, -156]])
        zoom = Image.fromarray(
            cv2.warpAffine(np.asarray(self.free), affine, self.free.size)
        )
        x, y, radius = history.exclusions(MapTerrain(zoom))[0]
        target = affine @ (1371, 622, 1)
        self.assertLess(np.hypot(x - target[0], y - target[1]), 4)
        self.assertGreater(radius, 50)
        self.assertIsNone(
            history.exclusions(MapTerrain(Image.new("RGB", self.free.size)))
        )

    def test_each_map_pair_is_aligned_once_for_all_candidate_points(self):
        original, current = MapTerrain(self.free), MapTerrain(self.panned)
        with patch.object(original, "_align", wraps=original._align) as align:
            first = original.locate((1371, 622), current)
            second = original.locate((1391, 642), current)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertGreater(np.hypot(second[0] - first[0], second[1] - first[1]), 10)
        align.assert_called_once_with(current)

    def test_loading_map_with_no_pins_waits_for_the_resource_layer(self):
        field = Mock()
        field.nav.go.return_value = self.free
        point = MapResource(1371, 622, 134)
        with patch("merchant.map_target.nearby_resources", side_effect=[[], [], [point]]):
            frame, points = map_resource_points(field, self.sprite, self.free)
        self.assertIs(frame, self.free)
        self.assertEqual(points, [point])
        field.nav.click.assert_not_called()

    def test_split_tracking_banner_checks_the_actual_name_in_its_reading_order(self):
        nav = Mock()
        nav.r.ocr.fields.return_value = {"item": "月麻踪中"}
        nav.labels.return_value = iter([("追踪中", (1250, 203)), ("月麻", (1180, 215))])
        self.assertTrue(tracked_banner(nav, self.free, "月麻"))
        nav.labels.return_value = iter([("硬木", (1180, 215)), ("追踪中", (1250, 203))])
        self.assertFalse(tracked_banner(nav, self.free, "月麻"))

    def test_confirmed_pick_at_an_alternative_retires_only_the_old_terrain_shortlist(self):
        history, view = PointHistory(), MapTerrain(self.free)
        anchor = view, (1371, 622)
        for reason in ("地形受阻", "遇敌"):
            history.mark_failed(reason)
            history.proved_other(*anchor)
            history.displaced()
        history.current = anchor
        history.verified_gather()
        history.mark_failed("地形受阻")
        self.assertEqual([entry.hostile for entry in history.unlocated], [True])
        self.assertIn(anchor, history.failed)

    def test_farther_marker_on_same_bearing_requires_the_exact_selected_map_pin(self):
        view, point = MapTerrain(self.free), MapResource(1371, 622, 134)
        for selected in (True, False):
            with self.subTest(selected=selected):
                history, field = PointHistory(), Mock()
                history.current = view, (710, 1020)
                history.mark_failed()
                field.nav.go.side_effect = lambda dest: self.free if dest == "map" else None
                field.stationary_marker.side_effect = [
                    Marker(1300, 720, 4), Marker(1310, 725, 38), Marker(1310, 725, 39),
                ]
                with (
                    patch("merchant.map_target.pin_action", return_value="追踪"),
                    patch("merchant.map_target.nearby_resources", return_value=[point]),
                    patch("merchant.map_target.tracked_terrain_site",
                          return_value=(view, (point.x, point.y)) if selected else None) as verify,
                ):
                    self.assertEqual(choose_alternative(field, "月麻", self.sprite,
                                      history=history, reason="地形受阻"), selected)
                verify.assert_called_once()
                field.nav.click.assert_called_once_with(2232, 1335)

    def test_reverse_map_alignment_preserves_known_non_hostile_candidates(self):
        history, original, current = PointHistory(), Mock(), Mock()
        history.mark_failed("遇敌")
        history.proved_other(original, (570, 635))
        history.displaced()
        original.locate.return_value = None
        current.locate.side_effect = lambda xy, _: (xy[0]-200, xy[1]+100, 42)
        options = [MapResource(770, 535, 10), MapResource(810, 540, 15)]
        self.assertEqual(history.known_alternatives(current, options), {(770, 535)})
        self.assertTrue(history.unlocated[0].hostile)

    def test_resumed_terrain_selection_accepts_only_a_stable_farther_target_on_same_bearing(self):
        terrain = MapTerrain(self.free)
        player, anchor = (1150, 700), (terrain, (1371, 622))
        cases = (
            # First/second world distance, actual pin centre, result, HUD reads.
            (38, 39, anchor[1], True, 2),
            (38, 44, anchor[1], False, 2),
            (24, 24, anchor[1], False, 1),
            (38, 38, (1043, 572), None, 0),
        )
        for first, second, pin, expected, reads in cases:
            with self.subTest(first=first, second=second, pin=pin):
                history, field = PointHistory(), Mock()
                history.current = (terrain, (710, 1020))
                history.mark_failed()
                pending = PendingSelection(
                    anchor, (terrain, player), Marker(1280, 720, 11), False, False,
                    overview=anchor,
                )
                history.pending = pending
                field.nav.wait.return_value = self.free, "resource_details"
                field.stationary_marker.side_effect = [
                    Marker(1290, 725, first), Marker(1290, 725, second),
                ]
                with patch("merchant.map_target.resource_details", return_value=("月麻", "取消追踪")):
                    result = confirm_pending_selection(
                        field, "月麻", self.sprite, history, terrain, player,
                        (terrain, pin), False, distant=[], unmeasured=[],
                    )
                self.assertIs(result, expected)
                self.assertIs(history.pending, None if expected else pending)
                self.assertEqual(field.stationary_marker.call_count, reads)
                field.nav.click.assert_not_called()

    def test_unchanged_world_marker_retries_only_a_proven_inactive_named_pin(self):
        view, point = MapTerrain(self.free), MapResource(1371, 622, 134)
        anchor = view, (point.x, point.y)
        for action, presses in (("追踪", 2), ("取消追踪", 1)):
            with self.subTest(action=action):
                history, field = PointHistory(), Mock()
                history.current = view, (710, 1020)
                history.mark_failed()
                field.nav.go.side_effect = lambda dest: self.free if dest == "map" else None
                field.stationary_marker.side_effect = [
                    Marker(1300, 720, 4), Marker(1300, 720, 4), Marker(1590, 720, 39)
                ]
                with (
                    patch("merchant.map_target.pin_action", return_value="追踪"),
                    patch("merchant.map_target.nearby_resources", return_value=[point]),
                    patch("merchant.map_target.distant_detail",
                          side_effect=[(action, anchor), ("取消追踪", anchor)]),
                ):
                    self.assertTrue(choose_alternative(
                        field, "月麻", self.sprite, history=history, reason="地形受阻"
                    ))
                self.assertEqual([c.args for c in field.nav.click.call_args_list],
                                 [(2232, 1335)] * presses)
                self.assertEqual(history.current, anchor)

    def test_different_sites_are_picked_after_a_failed_selection_even_if_map_and_player_move(
        self,
    ):
        field = Mock()
        a, b, c = (
            MapResource(x, y, 100) for x, y in ((1371, 622), (1043, 572), (1065, 513))
        )
        # The second view has translated around the selected point; the player's
        # new arrow position need not have the same delta as the map.
        a2, b2, c2 = (
            MapResource(p.x - 91, p.y + 103, p.distance_px) for p in (a, b, c)
        )
        history = PointHistory()
        history.current = (MapTerrain(self.free), (a.x, a.y))
        history.mark_failed()
        field.nav.go.side_effect = lambda scene: self.free if scene == "map" else None
        field.stationary_marker.side_effect = [
            Marker(1100, 720, 30),
            Marker(1500, 720, 45),
            Marker(1450, 700, 20),
            Marker(1150, 650, 36),
        ]
        with (
            patch("merchant.map_target.pin_action", return_value="追踪") as action,
            patch(
                "merchant.map_target.map_player", side_effect=[(1280, 720), (970, 640)]
            ),
            patch(
                "merchant.map_target.nearby_resources",
                side_effect=[[a, b, c], [a2, b2, c2]],
            ),
        ):
            self.assertTrue(
                choose_alternative(
                    field, "月麻", self.sprite, history=history, reason="地形受阻"
                )
            )
            self.assertEqual(action.call_args.args[-1], b)
            history.mark_failed()
            field.nav.go.side_effect = lambda scene: (
                self.panned if scene == "map" else None
            )
            self.assertTrue(
                choose_alternative(
                    field, "月麻", self.sprite, history=history, reason="地形受阻"
                )
            )
            self.assertEqual(action.call_args.args[-1], c2)

    def test_active_clamped_icon_is_recorded_only_at_the_named_centred_selection(self):
        field = Mock()
        history = PointHistory()
        history.mark_failed()
        self.assertTrue(selected_pin(self.panned, 1279, 726))
        self.assertFalse(selected_pin(self.free, 1371, 622))
        field.stationary_marker.side_effect = [
            Marker(450, 699, None),
            Marker(2110, 763, 34),
        ]
        field.nav.go.side_effect = lambda scene: self.free if scene == "map" else None
        field.nav.wait.return_value = (self.panned, "resource_details")
        points = [MapResource(1371, 622, 134), MapResource(1043, 572, 279)]
        with (
            patch(
                "merchant.map_target.pin_action", side_effect=["取消追踪", "追踪"]
            ) as action,
            patch(
                "merchant.map_target.resource_details",
                return_value=("月麻", "取消追踪"),
            ),
            patch("merchant.map_target.nearby_resources", return_value=points),
        ):
            self.assertTrue(
                choose_alternative(
                    field, "月麻", self.sprite, history=history, reason="地形受阻"
                )
            )
        self.assertLess(
            np.hypot(
                action.call_args_list[0].args[-1].x - 662,
                action.call_args_list[0].args[-1].y - 1339,
            ),
            3,
        )
        self.assertEqual(action.call_args_list[1].args[-1], points[1])
        x, y, _ = history.exclusions(MapTerrain(self.free))[0]
        self.assertLess(np.hypot(x - 1371, y - 622), 3)

    def test_no_proof_of_the_previous_active_pin_prevents_issuing_a_tracking_change(
        self,
    ):
        field = Mock()
        history = PointHistory()
        history.mark_failed()
        field.nav.go.return_value = self.free
        field.stationary_marker.return_value = Marker(1250, 700, 19)
        with (
            patch("merchant.map_target.pin_action", return_value="追踪"),
            patch("merchant.map_target.nearby_resources", return_value=[]),
        ):
            self.assertFalse(
                choose_alternative(
                    field, "月麻", self.sprite, history=history, reason="地形受阻"
                )
            )
        field.nav.click.assert_not_called()
        self.assertTrue(history.needs_identity)

    def test_74m_failed_hud_without_a_map_centre_can_switch_then_skip_unknown_pins(
        self,
    ):
        f, sprite = Mock(), Mock()
        sprite.matches.return_value = []
        f.nav.r.ocr.fields.return_value = {"item": "月麻追踪中"}
        f.nav.go.side_effect = lambda name: self.free if name == "map" else None
        a, b = MapResource(1371, 622, 134), MapResource(1043, 572, 279)
        unproven = MapResource(1065, 513, 300)
        history = PointHistory()
        history.mark_failed()
        history.relocated("帝那图姆·简易节点")
        f.stationary_marker.side_effect = [Marker(1250, 720, 74), Marker(1610, 670, 34)]
        with (
            patch("merchant.map_target.nearby_resources", return_value=[a, b]),
            patch("merchant.map_target.pin_action", return_value="追踪"),
        ):
            self.assertTrue(
                choose_alternative(
                    f, "月麻", sprite, history=history, reason="地形受阻"
                )
            )
        self.assertEqual(len(history.unlocated), 1)
        self.assertEqual(len(history.unlocated[0].others), 2)
        self.assertFalse(history.needs_identity)
        self.assertEqual(f.nav.click.call_args_list[0].args, (2232, 1335))
        view = MapTerrain(self.free)
        self.assertEqual(history.known_alternatives(view, [b, unproven]), {(b.x, b.y)})

    def test_tracking_break_and_cooldown_only_release_missing_terrain_options_after_travel(
        self,
    ):
        h, v = PointHistory(), MapTerrain(self.free)
        a, b = MapResource(1371, 622, 1), MapResource(1043, 572, 2)
        h.mark_failed()
        h.proved_other(v, (a.x, a.y))
        h.tracking_restarted()
        h.mark_handoff()
        h.relocated("迹影崖谷·星脉节点")
        self.assertEqual(h.known_alternatives(v, [b]), set())
        h.retry_unlocated_terrain()
        # If the old authorised pin appears again, the whitelist stays intact.
        self.assertEqual(h.known_alternatives(v, [a, b]), {(a.x, a.y)})
        self.assertEqual(h.known_alternatives(v, [b]), set())
        h.retry_unlocated_terrain()
        self.assertEqual(h.known_alternatives(v, [b]), {(b.x, b.y)})
        self.assertTrue(h.rechecking)
        for hostile in (False, True):
            with self.subTest(hostile=hostile):
                h = PointHistory()
                h.mark_failed()
                h.tracking_restarted()
                if hostile:
                    h.mark_hazard()
                h.retry_unlocated_terrain()
                self.assertEqual(h.known_alternatives(v, [b]), set())
                h.relocated("帝那图姆·简易节点")
                h.retry_unlocated_terrain()
                self.assertEqual(
                    h.known_alternatives(v, [b]), set() if hostile else {(b.x, b.y)}
                )

    def test_clicked_pin_with_temporarily_unreadable_hud_resumes_across_cooldown(self):
        f = Mock()
        history = PointHistory()
        history.mark_failed()
        history.inspected = history.active_seen = True
        a, b = MapResource(1043, 572, 100), MapResource(952, 675, 100)
        history.proved_other(MapTerrain(self.free), (a.x, a.y))
        f.nav.wait.return_value = (self.panned, "resource_details")
        current = self.free
        f.nav.go.side_effect = lambda name: current if name == "map" else None
        old, new = Marker(1280, 720, 4), Marker(1550, 710, 42)
        f.stationary_marker.side_effect = [old, None, new, new]
        with (
            patch(
                "merchant.map_target.map_player",
                side_effect=lambda frame: (
                    (1230, 680) if frame is self.free else (1139, 783)
                ),
            ),
            patch(
                "merchant.map_target.nearby_resources",
                side_effect=lambda frame, sprite: [a] if frame is self.free else [b],
            ),
            patch("merchant.map_target.pin_action", side_effect=["追踪", "取消追踪"]),
            patch(
                "merchant.map_target.resource_details",
                return_value=("硬木", "取消追踪"),
            ),
        ):
            self.assertFalse(
                choose_alternative(
                    f, "硬木", self.sprite, history=history, reason="地形受阻"
                )
            )
            self.assertIsNotNone(history.pending)
            current = self.panned
            history.retry_unlocated_terrain()
            self.assertTrue(
                choose_alternative(
                    f, "硬木", self.sprite, history=history, reason="地形受阻"
                )
            )
        f.nav.click.assert_called_once_with(2232, 1335)
        self.assertIsNone(history.pending)
        self.assertEqual(history.current[1], (b.x, b.y))
        self.assertEqual(len(history.unlocated), 1)

    def test_exhausted_whitelist_reopens_after_terrain_cooldown_only(self):
        view = MapTerrain(self.free)
        a, b = MapResource(1371, 622, 40), MapResource(1043, 572, 80)
        for hostile in (False, True):
            with self.subTest(hostile=hostile):
                h = PointHistory()
                h.mark_failed("遇敌" if hostile else "地形受阻")
                h.proved_other(view, (a.x, a.y))
                h.displaced()
                f = Mock()
                f.nav.go.side_effect = lambda name: self.free if name == "map" else None
                f.stationary_marker.return_value = Marker(1280, 720, 4)
                with (
                    patch("merchant.map_target.map_player", return_value=(1200, 720)),
                    patch("merchant.map_target.nearby_resources", return_value=[a, b]),
                    patch(
                        "merchant.map_target.pin_action", return_value="取消追踪"
                    ) as action,
                ):
                    self.assertFalse(
                        choose_alternative(f, "硬木", self.sprite, history=h)
                    )
                self.assertEqual(action.call_count, 1)
                f.nav.click.assert_not_called()
                self.assertEqual(h.known_alternatives(view, [a, b]), {(a.x, a.y)})
                h.retry_unlocated_terrain()
                available = h.known_alternatives(view, [a, b])
                self.assertEqual((b.x, b.y) in available, not hostile)
                self.assertEqual(h.rechecking, not hostile)

    def test_six_unreadable_near_points_do_not_hide_the_seventh_on_next_pass(self):
        f, h = Mock(), PointHistory()
        points = [MapResource(550 + 65 * i, 721, 65 * i) for i in range(8)]
        f.nav.go.side_effect = lambda name: self.free if name == "map" else None
        f.stationary_marker.side_effect = [
            Marker(1280, 720, 4),
            Marker(1280, 720, 4),
            Marker(1600, 720, 42),
        ]
        visited = []

        def open_detail(field, item, sprite, point, **kwargs):
            visited.append(point)
            return "追踪" if point == points[6] else None

        with (
            patch("merchant.map_target.map_player", return_value=(1200, 720)),
            patch("merchant.map_target.nearby_resources", return_value=points),
            patch("merchant.map_target.pin_action", side_effect=open_detail),
        ):
            self.assertFalse(choose_alternative(f, "硬木", self.sprite, history=h))
            self.assertEqual(visited, points[:6])
            h.retry_unlocated_terrain()
            self.assertTrue(choose_alternative(f, "硬木", self.sprite, history=h))
        self.assertEqual(visited[-1], points[6])
        f.nav.click.assert_called_once_with(2232, 1335)

    def test_unlocated_terrain_without_visible_known_points_first_reads_controls(self):
        h, view, f = PointHistory(), MapTerrain(self.free), Mock()
        h.mark_failed()
        h.displaced()
        points = [MapResource(1371, 622, 5), MapResource(1043, 572, 10)]
        f.nav.go.side_effect = lambda name: self.free if name == "map" else None
        f.stationary_marker.return_value = Marker(1300, 730, 10)
        with (
            patch("merchant.map_target.map_player", return_value=(1200, 720)),
            patch("merchant.map_target.nearby_resources", return_value=points),
            patch("merchant.map_target.pin_action", return_value="追踪") as read,
        ):
            self.assertFalse(choose_alternative(f, "硬木", self.sprite, history=h))
        self.assertEqual(read.call_count, 2)
        f.nav.click.assert_not_called()
        self.assertEqual(h.known_alternatives(view, points), set())
        h.retry_unlocated_terrain()
        self.assertEqual(
            h.known_alternatives(view, points), {(p.x, p.y) for p in points}
        )

    def test_missing_hostile_alternatives_require_registered_detail_before_tracking(
        self,
    ):
        view, detail = MapTerrain(self.free), MapTerrain(self.panned)
        proxy = MapResource(915, 843, 50)
        other = MapResource(1187, 689, 70)
        for matches, expected in ((True, True), (False, False)):
            with self.subTest(matches=matches):
                history, f = PointHistory(), Mock()
                history.mark_failed("遇敌")
                history.proved_other(view, (1371, 622))
                history.displaced()
                f.nav.go.side_effect = lambda name: self.free if name == "map" else None
                f.stationary_marker.side_effect = [
                    Marker(550, 710, 45),
                    Marker(1260, 725, 43),
                ]
                calls = []

                def read(field, item, sprite, point, *, choice):
                    self.assertTrue(choice.require_centre)
                    calls.append(point)
                    choice.anchor = (
                        detail,
                        (1279, 726) if matches and point == other else (1250, 713),
                    )
                    return "追踪"

                with (
                    patch(
                        "merchant.map_target.nearby_resources",
                        return_value=[proxy, other],
                    ),
                    patch("merchant.map_target.pin_action", side_effect=read),
                ):
                    self.assertEqual(
                        choose_alternative(f, "硬木", self.sprite, history=history),
                        expected,
                    )
                self.assertEqual(calls, [proxy, other])
                self.assertEqual(len(history.unlocated), 1)
                self.assertTrue(history.unlocated[0].hostile)
                if expected:
                    f.nav.click.assert_called_once_with(2232, 1335)
                    self.assertEqual(history.current[1], (1279, 726))
                else:
                    f.nav.click.assert_not_called()
                    history.retry_unlocated_terrain()
                    self.assertFalse(history.unlocated[0].recheck)

    def test_single_detail_centre_probe_waits_for_two_named_aligned_frames(self):
        o = OCR()
        self.addCleanup(o.close)
        f = Mock()
        f.nav = Navigation(Mock(), Reader(o))
        f.nav.click = Mock()
        f.nav.wait = Mock(side_effect=[(self.panned, "resource_details")] * 2)
        choice = MapChoice(require_centre=True)
        self.assertEqual(
            pin_action(f, "月麻", self.sprite, MapResource(915, 843, 0), choice=choice),
            "追踪",
        )
        self.assertEqual(f.nav.wait.call_count, 2)
        self.assertFalse(choice.stacked)
        self.assertLess(
            np.hypot(choice.anchor[1][0] - 1279, choice.anchor[1][1] - 726), 4
        )
        f.nav.click.assert_called_once_with(915, 843)

    def test_old_unlocated_enemy_allows_one_close_probe_after_stock_or_elapsed_time(
        self,
    ):
        terrain = MapTerrain(self.free)
        points = [MapResource(915, 843, 123), MapResource(1100, 700, 200)]
        for batches, age, distance, east, fixed, expected_click, expected_result in (
            (1, 599, 42, 1500, False, False, False),
            (2, 0, 42, 1500, False, True, True),
            (0, 600, 80, 1500, False, True, True),
            (0, 600, 81, 1500, False, True, False),
            (0, 600, 42, 1000, False, True, False),
            (2, 900, 42, 1500, True, False, False),
        ):
            with self.subTest(
                batches=batches, age=age, distance=distance, east=east, fixed=fixed
            ):
                f, h = Mock(), PointHistory()
                h.mark_failed("遇敌")
                h.displaced()
                h.unlocated[0].last_trial = 100
                for _ in range(batches):
                    h.verified_gather()
                if fixed:
                    h.failed.append((terrain, (1371, 622)))
                f.nav.go.side_effect = lambda name: self.free if name == "map" else None
                f.stationary_marker.side_effect = [
                    Marker(1000, 700, 42),
                    Marker(east, 700, distance),
                ]

                def read(field, item, sprite, point, *, choice):
                    self.assertTrue(choice.require_centre)
                    choice.anchor = terrain, (1371, 622)
                    return "追踪"

                with (
                    patch("merchant.map_target.time.monotonic", return_value=100 + age),
                    patch("merchant.map_target.nearby_resources", return_value=points),
                    patch("merchant.map_target.pin_action", side_effect=read),
                ):
                    self.assertEqual(
                        choose_alternative(
                            f, "硬木", self.sprite, history=h, reason="地形受阻"
                        ),
                        expected_result,
                    )
                    if expected_click:
                        f.nav.click.assert_called_once_with(2232, 1335)
                        self.assertIsNone(h.hostile_trial_reason())
                    else:
                        f.nav.click.assert_not_called()
                self.assertTrue(h.unlocated[0].hostile)

    def test_new_enemy_resets_stock_evidence_and_old_trial_window(self):
        for notify in (lambda h: h.mark_failed("遇敌"), lambda h: h.mark_hazard()):
            h = PointHistory()
            h.mark_failed("遇敌")
            h.displaced()
            h.unlocated[0].last_trial = 0
            h.verified_gather()
            h.verified_gather()
            self.assertTrue(h.hostile_trial_reason())
            notify(h)
            self.assertIsNone(h.hostile_trial_reason())

    def test_highlight_only_records_failed_pin_from_confirmed_named_active_detail(self):
        candidate = MapResource(1181, 488, 242)
        anchor = MapTerrain(self.panned), (1279, 726)
        for action in (None, "追踪", "取消追踪"):
            with self.subTest(action=action):
                f, h, sprite = Mock(), PointHistory(), Mock()
                sprite.matches.return_value = []
                f.nav.go.return_value = self.free
                h.mark_failed("遇敌")

                def detail(field, item, sprite, point, *, choice):
                    self.assertTrue(choice.require_centre)
                    self.assertEqual(point, candidate)
                    choice.anchor = anchor if action else None
                    return action

                with (
                    patch("merchant.map_target.tracked_banner", return_value=True),
                    patch(
                        "merchant.map_target.active_pin_candidates",
                        return_value=[candidate],
                    ),
                    patch("merchant.map_target.nearby_resources", return_value=[]),
                    patch("merchant.map_target.pin_action", side_effect=detail),
                ):
                    self.assertEqual(
                        remember_tracked(f, "硬木", sprite, h), action == "取消追踪"
                    )
                self.assertEqual(h.failed, [anchor] if action == "取消追踪" else [])
                self.assertEqual(h.other_pins, [anchor] if action == "追踪" else [])
                f.nav.click.assert_not_called()

    def test_hostile_point_memory_inspects_distinct_candidates_despite_list_reordering(
        self,
    ):
        f, history, sprite = Mock(), PointHistory(), Mock()
        history.mark_failed("遇敌")
        sprite.matches.return_value = []
        f.nav.go.return_value = self.free
        points = [MapResource(760 + 65 * i, 705, 80 + 65 * i) for i in range(7)]
        with (
            patch("merchant.map_target.tracked_banner", return_value=True),
            patch(
                "merchant.map_target.nearby_resources",
                side_effect=[points, points[1:] + points[:1], *[points] * 4],
            ),
            patch("merchant.map_target.pin_action", return_value="追踪") as read,
        ):
            self.assertFalse(remember_tracked(f, "硬木", sprite, history))
        self.assertEqual([call.args[-1] for call in read.call_args_list], points[:6])
        self.assertEqual(len(history.other_pins), 6)
        f.nav.click.assert_not_called()

    def test_pending_site_never_authorizes_a_different_pin_or_player_position(self):
        h, f = PointHistory(), Mock()
        terrain = MapTerrain(self.free)
        player, pin = (1150, 700), (1371, 622)
        anchor = terrain, pin
        pending = PendingSelection(
            anchor, (terrain, player), Marker(1280, 720, 4), True, False
        )
        h.pending = pending
        for candidate, standing in (((1043, 572), player), (pin, (1180, 710))):
            self.assertIsNone(
                confirm_pending_selection(
                    f,
                    "硬木",
                    self.sprite,
                    h,
                    terrain,
                    standing,
                    (terrain, candidate),
                    False,
                )
            )
        f.nav.wait.assert_not_called()
        f.nav.wait.return_value = self.free, "resource_details"
        f.stationary_marker.return_value = Marker(1281, 719, 4)
        with patch(
            "merchant.map_target.resource_details", return_value=("硬木", "取消追踪")
        ):
            self.assertFalse(
                confirm_pending_selection(
                    f, "硬木", self.sprite, h, terrain, player, anchor, False
                )
            )
        f.nav.click.assert_not_called()
        for invalidation in (
            lambda: h.relocated("新星脉"),
            h.tracking_restarted,
            h.mark_hazard,
            h.mark_handoff,
        ):
            h.pending = pending
            invalidation()
            self.assertIsNone(h.pending)

    def test_same_zoom_and_distinct_local_ground_can_exclude_an_unregistered_region(
        self,
    ):
        a = MapTerrain(self.free)
        path = ROOT / "data/calibration/map-overlap-feeding.png"
        if not path.is_file():
            self.skipTest("缺少投食点地区地图")
        with Image.open(path) as image:
            b = MapTerrain(image.convert("RGB"))
        original = (560, 790)
        candidate = (400, 430)
        self.assertIsNone(a.locate(original, b))
        self.assertTrue(a.distinct_ground(original, b, candidate))
        self.assertFalse(a.distinct_ground(original, a, original))
        h = PointHistory()
        h.current = a, original
        h.mark_failed()
        self.assertFalse(h.permits(b, candidate, [None]))
        h.relocated("帝那图姆·简易节点")
        self.assertTrue(h.permits(b, candidate, [None]))
        b.zoom = None
        self.assertFalse(h.permits(b, candidate, [None]))

    def test_only_continuously_tracked_failure_can_use_the_other_named_control_after_travel(
        self,
    ):
        h = PointHistory()
        old = MapTerrain(self.free)
        h.current = old, (1371, 622)
        h.mark_failed()
        h.relocated("迹影崖谷·星脉节点")
        here = MapTerrain(self.panned)
        # Simulate a map without enough overlapping landmarks. The candidate's
        # similar surroundings cannot disprove an identical site by themselves.
        xy = (1279, 726)
        self.assertFalse(h.permits(here, xy, [None]))
        self.assertTrue(h.permits(here, xy, [None], active_confirmed=True))
        self.assertFalse(h.permits(here, xy, [(1279, 726, 42)], active_confirmed=True))
        h.tracking_restarted()
        self.assertFalse(h.permits(here, xy, [None], active_confirmed=True))

    def test_real_stacked_same_name_rows_record_the_open_detail_not_the_menu_click(
        self,
    ):
        path = ROOT / "data/calibration/near-target-selected.png"
        if not path.is_file():
            self.skipTest("缺少地图同名叠点实图")
        with Image.open(path) as image:
            menu = image.convert("RGB")
        o = OCR()
        self.addCleanup(o.close)
        f = Mock()
        f.nav = Navigation(Mock(), Reader(o))
        f.nav.click = Mock()
        f.nav.wait = Mock(
            side_effect=[
                (self.free, "map"),
                (self.free, "map"),
                (self.free, "map"),
                (menu, "map_overlap"),
                (self.free, "map"),
                (self.panned, "resource_details"),
                (self.panned, "resource_details"),
            ]
        )
        record = MapChoice()
        clicked = MapResource(1371, 622, 134)
        self.assertEqual(
            pin_action(f, "月麻", self.sprite, clicked, choice=record), "追踪"
        )
        self.assertTrue(record.stacked)
        self.assertIsNotNone(record.anchor)
        terrain, xy = record.anchor
        self.assertLess(np.hypot(xy[0] - 1279, xy[1] - 726), 4)
        mapped = terrain.locate(xy, MapTerrain(self.free))
        self.assertLess(np.hypot(mapped[0] - 1371, mapped[1] - 622), 4)

    def test_live_edge_badge_centres_remote_map_before_opening_the_named_pin(self):
        folder = ROOT / "data/calibration/map-route-231157"
        paths = [
            folder / name
            for name in (
                "003-map.jpg",
                "005-map.jpg",
                "014-map.jpg",
                "016-map.jpg",
                "007-resource_details.jpg",
            )
        ]
        if not all(p.is_file() for p in paths):
            self.skipTest("缺少屏边原标定位实拍")
        images = []
        for p in paths:
            with Image.open(p) as image:
                images.append(image.convert("RGB"))
        source, centred, second_source, second_centre, named = images
        o = OCR()
        self.addCleanup(o.close)
        nav = Navigation(Mock(), Reader(o))
        for before, after, y in (
            (source, centred, 1195),
            (second_source, second_centre, 1211),
        ):
            p = MapResource(100, y, 0)
            self.assertTrue(large_pointer(before, 100, y))
            self.assertFalse(
                large_pointer(before, 162, 1164)
            )  # nearby permanent control
            self.assertIsNone(
                recentered_pin(
                    nav, before, "月麻", self.sprite, map_centre_sample(before), p
                )
            )
            self.assertIsNone(
                recentered_pin(
                    nav, after, "硬木", self.sprite, map_centre_sample(before), p
                )
            )
            self.assertEqual(
                recentered_pin(
                    nav, after, "月麻", self.sprite, map_centre_sample(before), p
                )[0],
                (1279, 726),
            )
        self.assertEqual(nav.scene(named), "resource_details")
        self.assertEqual(resource_details(nav, named), ("月麻", "追踪"))
        # Preserve the first destination's geography. The independently observed
        # named detail provides only the right-hand panel for the scripted reply.
        detail = centred.copy()
        detail.paste(named.crop((1890, 0, 2560, 1440)), (1890, 0))
        f = Mock()
        f.nav = nav
        nav.go = Mock(side_effect=lambda s: source if s == "map" else None)
        nav.click = Mock()
        nav.wait = Mock(
            side_effect=[
                (source, "map"),
                (centred, "map"),
                (second_centre, "map"),
                (detail, "resource_details"),
            ]
        )
        h = PointHistory()
        h.mark_failed()
        self.assertTrue(remember_tracked(f, "月麻", self.sprite, h))
        self.assertEqual(
            [c.args for c in nav.click.call_args_list], [(100, 1195), (1279, 726)]
        )
        self.assertEqual(h.failed[0][1], (1279, 726))
        self.assertFalse(h.needs_identity)

    def test_fading_map_has_no_invented_tracking_name_and_waypoint_is_not_an_item(self):
        folder = ROOT / "data/calibration/map-route-231157"
        if not (folder / "044-map.jpg").is_file():
            self.skipTest("缺少地图淡入实拍")
        o = OCR()
        self.addCleanup(o.close)
        nav = Navigation(Mock(), Reader(o))
        for n, expected in (("044-map.jpg", False), ("042-map.jpg", True)):
            with Image.open(folder / n) as f:
                self.assertEqual(tracked_banner(nav, f, "月麻"), expected)
                self.assertFalse(tracked_banner(nav, f, "硬木"))
                self.assertFalse(tracked_banner(nav, f, "麻"))
        with Image.open(folder / "011-waypoint_details.jpg") as f:
            self.assertIsNone(resource_details(nav, f))

    def test_edge_player_arrow_reopens_once_and_only_ranks_points_on_a_centred_map(
        self,
    ):
        folder = ROOT / "data/calibration/map-route-231157"
        if not (folder / "016-map.jpg").is_file():
            self.skipTest("缺少远处资源地图")
        with Image.open(folder / "016-map.jpg") as image:
            remote = image.convert("RGB")
        with Image.open(folder / "042-map.jpg") as image:
            local = image.convert("RGB")
        for restored in (False, True):
            f = Mock()
            destination = local if restored else remote
            maps = iter((remote, destination))
            f.nav.go.side_effect = lambda scene: next(maps) if scene == "map" else None
            f.stationary_marker.side_effect = [
                Marker(1000, 720, 74),
                Marker(1500, 700, 32),
            ]
            with (
                patch(
                    "merchant.map_target.nearby_resources",
                    return_value=[MapResource(1180, 650, 120)],
                ) as rank,
                patch("merchant.map_target.pin_action", return_value="追踪"),
            ):
                self.assertEqual(choose_alternative(f, "月麻", self.sprite), restored)
                self.assertEqual(
                    [c.args[0] for c in f.nav.go.call_args_list],
                    ["map", "world", "map", "world"],
                )
                if restored:
                    rank.assert_called_once_with(local, self.sprite)
                else:
                    rank.assert_not_called()

    def test_post_transfer_reopens_panned_map_once_without_delaying_visible_nearby_resources(
        self,
    ):
        folder = ROOT / "data/calibration/map-route-231157"
        if not (folder / "016-map.jpg").is_file():
            self.skipTest("缺少角色屏边指向实拍")
        with Image.open(folder / "016-map.jpg") as f:
            remote = f.convert("RGB")
        with Image.open(folder / "042-map.jpg") as f:
            local = f.convert("RGB")
        for frames, success in (
            ([remote, local], True),
            ([remote, remote], False),
            ([local], True),
        ):
            with self.subTest(maps=len(frames), success=success):
                game = Mock()
                maps = iter(frames)
                game.nav.go.side_effect = lambda scene: (
                    next(maps) if scene == "map" else None
                )
                game.stationary_distance.return_value = 34
                with patch(
                    "merchant.map_target.pin_action", return_value="追踪"
                ) as act:
                    self.assertEqual(
                        choose_nearer(game, "月麻", self.sprite, 896), success
                    )
                    self.assertEqual(
                        [c.args[0] for c in game.nav.go.call_args_list],
                        ["map", "world"] * len(frames),
                    )
                    if success:
                        self.assertEqual(act.call_count, 1)
                    else:
                        act.assert_not_called()
                        game.nav.click.assert_not_called()

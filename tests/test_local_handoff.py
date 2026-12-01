from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image, ImageChops

from merchant.field import Field, GatheringRoute, Marker, PickupFeedback, Sprite
from merchant.interaction_caption import caption_signature
from merchant.interaction_siblings import layout, local_sibling_after_handoff
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.pickup_drops import DropObserver
from merchant.vision import Reader
from merchant.window import StopRequested, normalize_frame


class LocalHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).parent / "fixtures"
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        frames = []
        with Image.open(fixtures / "paipai-five-metre-rows.webp") as atlas:
            for y in (0, 228):
                frame = Image.new("RGB", (2560, 1440), (65, 72, 61))
                frame.paste(atlas.crop((0, y, 227, y + 228)), (56, 68))
                frame.paste(atlas.crop((227, y, 550, y + 157)), (1418, 716))
                frame.paste(atlas.crop((550, y, 682, y + 118)), (1131, 617))
                frames.append(frame)
        cls.two, cls.one = frames
        cls.empty = cls.one.copy()
        cls.empty.paste((65, 72, 61), (1418, 716, 1741, 873))
        cls.with_toast = cls.one.copy()
        with Image.open(fixtures / "hardwood-loot-before-after.webp") as feed:
            cls.with_toast.paste(feed.crop((416, 0, 832, 276)), (24, 764))
        catalogue = Image.new("RGB", cls.two.size)
        with Image.open(fixtures / "hardwood-portrait.png") as portrait:
            catalogue.paste(portrait, (1688, 288))
        cls.sprite = Sprite(catalogue)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, Reader(self.ocr))
        self.f = Field(self.nav, Mock(), Mock())
        self.f.db.day = "2026-12-01"
        self.f.db.begin.return_value = 501
        self.f.combat = Mock()
        self.f.flying = Mock(return_value=False)
        self.screen = self.two
        self.after_local = self.empty
        self.stock = 9
        self.f.select = Mock(side_effect=lambda _: (None, {"owned": str(self.stock)}))
        self.f.tracking = Mock(return_value=(self.sprite, self.stock))
        self.nav.wait = Mock(side_effect=lambda *_: (self.screen, "world"))
        self.game.frame.side_effect = lambda: self.screen
        self.far = Marker(1050, 800, 44)
        raw = self.f.marker
        # The user captures show a 5m badge both times. Replay the case where
        # the same row transition is accompanied by a confirmed distant handoff.
        self.assertEqual(raw(self.two, self.sprite).metres, 5)
        self.assertEqual(raw(self.one, self.sprite).metres, 5)
        self.f.marker = Mock(
            side_effect=lambda frame, *a: (
                raw(frame, *a) if frame is self.two else self.far
            )
        )
        self.f.next_field_marker = Mock(return_value=self.far)
        self.nav.go = Mock(side_effect=AssertionError("本地采集期间打开了地图"))
        self.game.hold.side_effect = self.pick
        self.row = ("pickup", "派派树")
        self.reached = dict(
            same_rows=(0, 1), pick_row=self.row, pick_marker=Marker(1191, 661, 5)
        )

    def pick(self, key, duration):
        self.assertEqual((key, duration), ("F", 0.10))
        self.stock += 1
        self.screen = self.one if self.screen is self.two else self.after_local

    def test_completes_second_named_local_node_before_approaching_44m(self):
        self.assertEqual(layout(self.f, self.two, self.row), (0, 1))
        self.assertEqual(layout(self.f, self.one, self.row), (0, 0))
        self.f.approach_node = Mock(wraps=self.f.approach_node)
        result = self.f.gather_points("硬木", 2)
        self.assertEqual(
            (result["points"], result["before"], result["after"]), (2, 9, 11)
        )
        self.assertEqual(
            self.f.db.record_gather_point.call_args_list, [call(501, 1), call(501, 2)]
        )
        self.f.approach_node.assert_called_once()
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()
        self.f.db.finish.assert_called_once()
        self.assertEqual(self.game.hold.call_count, 2)

    def test_one_point_request_leaves_sibling_alone(self):
        result = self.f.gather_points("硬木", 1)
        self.assertEqual((result["points"], result["after"]), (1, 10))
        self.assertEqual(self.game.hold.call_count, 1)

    def add_static_terrain(self):
        with Image.open(Path(__file__).parent / "fixtures/near-field-0615.jpg") as photo:
            terrain = normalize_frame(photo.convert("RGB"))
        def world(crops):
            frame = terrain.copy()
            for box in ((56, 68, 283, 296), (1418, 716, 1741, 873), (1131, 617, 1263, 735)):
                frame.paste(crops.crop(box), box[:2])
            return frame

        self.two, self.one, self.after_local = map(world, (self.two, self.one, self.empty))
        self.screen = self.two

    def test_confirmed_nearby_handoff_keeps_the_remaining_local_row_before_walking(self):
        # Only the new target's six-metre coordinates are supplied by this scenario.
        self.add_static_terrain()
        self.far = Marker(1050, 800, 6)
        self.f.next_field_marker = Field.next_field_marker.__get__(self.f)
        approach = self.f.approach_node

        def approach_once(*args):
            self.assertEqual(self.game.hold.call_count, 0, "应先采脚边剩余的一行")
            return approach(*args)

        self.f.approach_node = Mock(side_effect=approach_once)
        result = self.f.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        self.assertEqual(self.f.db.record_gather_point.call_args_list, [call(501, 1), call(501, 2)])
        self.f.approach_node.assert_called_once()
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()

    def test_cleared_portrait_keeps_verified_local_row_on_stationary_terrain(self):
        self.add_static_terrain()
        self.far = None
        self.f.next_field_marker = Field.next_field_marker.__get__(self.f)
        self.f.approach_node = Mock(wraps=self.f.approach_node)
        result = self.f.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        self.f.approach_node.assert_called_once()
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()
        self.assertEqual(self.game.hold.call_count, 2)

    def test_cleared_marker_alone_cannot_identify_a_neighbour_after_scene_motion(self):
        self.add_static_terrain()
        panorama = ImageChops.offset(self.one, 24, 12)
        for box in ((56, 68, 283, 296), (1418, 716, 1741, 873)):
            panorama.paste(self.one.crop(box), box[:2])
        partial = self.one.copy()
        partial.paste(self.one.crop((0, 300, 2300, 690)), (76, 350))
        self.far = None
        for shift, self.screen in (("full", panorama), ("partial", partial)):
            with self.subTest(shift=shift):
                self.assertIsNone(local_sibling_after_handoff(
                    self.f, "硬木", self.sprite, self.reached, self.two, PickupFeedback.CLEARED
                ))
                self.game.hold.assert_not_called()

    def test_jitter_around_the_original_near_pin_cannot_be_used_as_a_handoff(self):
        self.screen = self.one
        for following in (Marker(1193, 671, 6), Marker(1261, 661, 4), Marker(1291, 661, None)):
            self.far = following
            self.assertIsNone(
                local_sibling_after_handoff(
                    self.f, "硬木", self.sprite, self.reached, self.two, following
                )
            )
        self.game.hold.assert_not_called()

    def test_separately_located_new_portrait_can_keep_the_local_row_without_a_range(self):
        self.far = Marker(1010, 810, None)
        self.f.next_field_marker.return_value = self.far
        self.f.approach_node = Mock(wraps=self.f.approach_node)
        result = self.f.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        self.f.approach_node.assert_called_once()
        self.f.tracking.assert_called_once()
        self.f.select.assert_called_once()

    def test_only_approaches_remote_node_after_ledger_contains_both_local_points(self):
        original = self.f.approach_node

        def approach(*args, **kwargs):
            if self.f.approach_node.call_count == 1:
                return original(*args, **kwargs)
            self.assertEqual(self.game.hold.call_count, 2)
            self.assertEqual(
                self.f.db.record_gather_point.call_args_list,
                [call(501, 1), call(501, 2)],
            )
            raise StopRequested("开始接近远处第三个点")

        self.f.approach_node = Mock(side_effect=approach)
        with self.assertRaisesRegex(StopRequested, "第三个点"):
            self.f.run("硬木", pick=True, points=3, verify_points=True)
        self.f.select.assert_not_called()

    def test_unchanged_line_after_local_action_is_not_counted_or_pressed_again(self):
        self.after_local = self.one
        result = self.f.run("硬木", pick=True, points=2, verify_points=True)
        self.assertEqual(result["points"], 1)
        self.assertTrue(result["unconfirmed_yield"])
        self.assertEqual(self.game.hold.call_count, 2)
        self.f.db.record_gather_point.assert_called_once_with(501, 1)

    def test_new_toast_confirms_one_local_input_even_if_the_row_is_still_visible(self):
        self.after_local = self.with_toast
        result = self.f.gather_points("硬木", 2)
        self.assertEqual(result["points"], 2)
        self.assertEqual(self.game.hold.call_count, 2)
        self.assertEqual(
            self.f.db.record_gather_point.call_args_list, [call(501, 1), call(501, 2)]
        )

    def test_same_old_toast_and_unchanged_row_cannot_confirm_the_local_input(self):
        def pick(key, duration):
            self.stock += 1
            self.screen = self.with_toast

        self.game.hold.side_effect = pick
        result = self.f.run("硬木", pick=True, points=2, verify_points=True)
        self.assertTrue(result["unconfirmed_yield"])
        self.assertEqual(result["points"], 1)
        self.f.db.record_gather_point.assert_called_once_with(501, 1)

    def test_toasts_from_both_inputs_stop_at_inventory_target_before_third_node(self):
        both = self.empty.copy()
        both.paste(self.with_toast.crop((24, 764, 440, 1040)), (24, 764))
        both.paste(self.with_toast.crop((24, 924, 385, 970)), (24, 870))

        def pick(key, duration):
            self.stock += 1
            self.screen = self.with_toast if self.screen is self.two else both

        def following(*args, health, **kwargs):
            health.observe_drops(self.screen)
            return self.far

        self.game.hold.side_effect = pick
        self.f.next_field_marker.side_effect = following
        self.f.approach_node = Mock(wraps=self.f.approach_node)
        result = self.f.run(
            "硬木", pick=True, points=3, target_stock=11, units_per_point=0.5
        )
        self.assertEqual((result["points"], result["after"]), (2, 11))
        self.f.approach_node.assert_called_once()
        self.assertEqual(self.game.hold.call_count, 2)
        self.assertEqual(
            self.f.db.record_gather_point.call_args_list, [call(501, 1), call(501, 2)]
        )

    def test_requires_source_reduced_rank_vacant_old_slot_and_stationary_player(self):
        moved = self.one.copy()
        moved.paste(self.one.crop((56, 68, 283, 296)), (72, 68))
        other = self.one.copy()
        with Image.open(
            Path(__file__).parent / "fixtures/flax-interaction.png"
        ) as crop:
            other.paste(crop.crop((121, 10, 348, 75)), (1511, 796))
        for item, frame in (
            ("软木", self.one),
            ("硬木", self.two),
            ("硬木", moved),
            ("硬木", other),
        ):
            with self.subTest(item=item, frame=frame):
                self.screen = frame
                self.assertIsNone(
                    local_sibling_after_handoff(
                        self.f, item, self.sprite, self.reached, self.two, self.far
                    )
                )
        self.game.hold.assert_not_called()

    def test_rechecks_before_local_input_and_requires_finished_axe_work(self):
        self.screen = self.one
        stop = Mock(side_effect=StopRequested("停止"))
        with self.assertRaises(StopRequested):
            list(
                self.f.harvest_local_siblings(
                    "硬木",
                    self.sprite,
                    self.reached,
                    self.two,
                    self.far,
                    1,
                    501,
                    self.f.db.day,
                    stop,
                    None,
                    DropObserver("硬木", self.ocr),
                )
            )
        self.game.hold.assert_not_called()
        local = Mock(row=("axe", "欣叶树"))
        self.f.harvest = Mock()
        with patch("merchant.field.local_sibling_after_handoff", return_value=local):
            proved = list(
                self.f.harvest_local_siblings(
                    "硬木",
                    self.sprite,
                    self.reached,
                    self.two,
                    self.far,
                    1,
                    501,
                    self.f.db.day,
                    None,
                    None,
                    DropObserver("硬木", self.ocr),
                )
            )
        self.assertEqual(proved, [(False, 0)])
        local.after_pick.assert_not_called()

    def test_unreadable_printed_name_needs_a_proven_source_for_this_material_and_day(
        self,
    ):
        self.screen = self.one
        raw = self.f.resource_row

        def glyph(frame, dy=0):
            row = raw(frame, dy)
            if not row:
                return None
            return row[0], caption_signature(
                frame, self.f.prompt_key_offset(frame) + dy
            )

        self.f.resource_row = Mock(side_effect=glyph)
        reached = dict(self.reached, pick_row=glyph(self.two))
        route = GatheringRoute(self.f.db.day, None)
        self.f.gathering_routes["硬木"] = route

        def remaining(item):
            return local_sibling_after_handoff(
                self.f, item, self.sprite, reached, self.two, self.far
            )

        self.assertIsNone(remaining("硬木"))
        route.verified_visual_rows.add(reached["pick_row"])
        self.assertIsNotNone(remaining("硬木"))
        self.assertIsNone(remaining("软木"))
        self.f.db.day = "2026-12-02"
        self.assertIsNone(remaining("硬木"))

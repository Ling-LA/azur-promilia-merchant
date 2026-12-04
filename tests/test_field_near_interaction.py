import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import (
    Field,
    Marker,
    NavigationStall,
    PickupFeedback,
    PickupPromptChanged,
)
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Stopped, StopRequested, normalize_frame


class NearWoodReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.reader = Reader(cls.ocr)

        def hud(name):
            frame = Image.new("RGB", (2560, 1440), (65, 72, 61))
            with Image.open(ROOT / "tests" / "fixtures" / name) as crop:
                frame.paste(crop, (1390, 714))
            return frame

        cls.other = hud("flax-interaction.png")
        cls.paipai = hud("hardwood-paipai.png")
        cls.three = hud("hardwood-paipai-three.png")
        cls.two = cls.three.copy()
        cls.two.paste((65, 72, 61), (1390, 861, 2015, 947))
        cls.autumn = hud("hardwood-autumn-axe.png")
        cls.xinye = hud("wood-xinye-shrub.webp")
        cls.unnamed_wood = hud("wood-axe-interaction.png")

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def setUp(self):
        self.g = Mock()
        self.nav = Navigation(self.g, self.reader)
        self.f = Field(self.nav, Mock(), Mock())
        self.f.combat = Mock()
        self.f.flying = Mock(return_value=False)
        self.f.takeoff, self.f.land = Mock(), Mock()
        save = Image.Image.save

        def save_replay(image, target, *args, **kwargs):
            if (
                isinstance(target, (str, Path))
                and Path(target) == ROOT / "data/last_field_near.png"
            ):
                return
            return save(image, target, *args, **kwargs)

        self.enterContext(patch.object(Image.Image, "save", save_replay))
        self.metres, self.x = 6, 0
        self.nav.wait = Mock(side_effect=lambda *a: (self.frame(), "world"))
        self.g.frame = Mock(wraps=lambda: self.nav.wait({"world"})[0])
        self.f.marker = Mock(
            side_effect=lambda *a: Marker(1280 + self.x, 1165, self.metres)
        )
        self.sprite = object()

    def frame(self):
        return self.autumn if self.metres <= 2 else self.other

    def approach(self):
        return self.f.approach("硬木", self.sprite, pick=True)

    def collect_xinye(self, target, drops, feedback):
        self.metres = 4
        self.nav.wait.side_effect = lambda *args: (self.xinye, "world")
        self.nav.go = Mock()
        self.g.frame.return_value = self.xinye
        self.f.next_field_marker = Mock(return_value=feedback)
        self.f.wait_for_work = Mock()
        self.f.db.begin.return_value = 81
        initial = {"硬木": 10, "软木": 40}
        stock = initial.copy()

        def select(item):
            return self.xinye, dict(
                name=item, owned=str(stock[item]), toggle="取消追踪"
            )

        def fell(key, seconds, *args):
            self.assertEqual(key, "F", "已经选中可产目标材料的树")
            for item, units in drops.items():
                stock[item] += units

        self.f.select = Mock(side_effect=select)
        self.g.hold.side_effect = fell
        self.enterContext(patch("merchant.field.Sprite", return_value=self.sprite))
        result = self.f.run(
            target, pick=True, points=1, target_stock=initial[target] + 1
        )
        self.g.hold.assert_called_once_with("F", 0.10)
        self.g.wheel.assert_not_called()
        self.f.takeoff.assert_not_called()
        self.f.wait_for_work.assert_called_once()
        self.assertEqual(self.f.wait_for_work.call_args.args[0], target)
        self.f.db.begin.assert_called_once_with(
            "field_gather",
            dict(
                item=target,
                before=initial[target],
                work=True,
                points=1,
                target_stock=initial[target] + 1,
                first_pick={
                    "marker": [1280, 1165, 4],
                    "row": ["axe", "欣叶树"],
                    "same_rows": [0, 1],
                },
            ),
        )
        self.assertEqual(
            [c.args[0] for c in self.f.select.call_args_list], [target, target]
        )
        return result, stock

    def test_batch_receipt_keeps_first_selected_tree_before_either_f(self):
        self.metres = 4
        self.f.tracking = Mock(return_value=(self.sprite, 7))
        self.f.select = Mock(return_value=(self.paipai, {"owned": "9"}))
        self.f.next_field_marker = Mock(return_value=Marker(1400, 855, 15))
        self.f.wait_for_work = Mock()

        def visible():
            return self.paipai if self.g.hold.called else self.xinye

        def begin(kind, payload):
            self.g.hold.assert_not_called()
            self.assertEqual(kind, "field_gather")
            self.assertEqual(payload["points"], 2)
            self.assertEqual(
                payload["first_pick"],
                {
                    "marker": [1280, 1165, 4],
                    "row": ["axe", "欣叶树"],
                    "same_rows": [0, 1],
                },
            )
            return 196

        self.nav.wait.side_effect = lambda *_: (visible(), "world")
        self.g.frame.side_effect = visible
        self.f.db.begin.side_effect = begin
        result = self.f.run("硬木", pick=True, points=2, target_stock=219)
        self.assertEqual((result["points"], self.g.hold.call_count), (2, 2))
        self.f.db.begin.assert_called_once()
        self.assertEqual(
            self.f.db.begin.call_args.args[1]["first_pick"]["row"], ["axe", "欣叶树"]
        )
        self.assertEqual(self.g.frame.call_count, 3)

    def test_first_pick_refuses_disagreeing_marker_or_selected_row(self):
        self.metres = 4
        self.nav.wait.side_effect = lambda *_: (self.xinye, "world")
        self.f.tracking = Mock(return_value=(self.sprite, 7))
        self.f.harvest = Mock(side_effect=StopRequested("F8"))
        origin = Marker(1280, 1165, 4)
        other = Marker(1560, 1165, 40)
        for frame, last_marker in (
            (self.xinye.copy(), other),
            (self.paipai, origin),
            (self.paipai, other),
        ):
            with self.subTest(marker=last_marker, same_row=frame is not self.paipai):
                self.f.db.begin.reset_mock()
                self.g.frame.reset_mock()
                self.g.frame.return_value = frame
                self.f.marker.side_effect = lambda img, *_: (
                    last_marker if img is frame else origin
                )
                with self.assertRaises(PickupPromptChanged):
                    self.f.run("硬木", pick=True, points=1, target_stock=219)
                self.f.db.begin.assert_not_called()
                self.assertEqual(self.g.frame.call_count, 5)
        self.f.harvest.assert_not_called()
        self.f.db.finish.assert_not_called()
        self.g.hold.assert_not_called()

    def test_near_double_xinye_counts_hardwood_then_skips_satisfied_softwood(self):
        result, stock = self.collect_xinye(
            "硬木", {"硬木": 7, "软木": 16}, PickupFeedback.SAME
        )
        self.assertEqual(
            result, dict(item="硬木", before=10, after=17, collected=7, points=0)
        )
        self.assertEqual(stock["软木"], 56)
        soft = self.f.run("软木", pick=True, points=8, target_stock=50)
        self.assertEqual(
            soft, dict(item="软木", before=56, after=56, collected=0, points=0)
        )
        self.assertEqual(
            [c.args[0] for c in self.f.select.call_args_list],
            ["硬木", "硬木", "软木", "软木"],
        )
        self.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.begin.assert_called_once()
        self.nav.go.assert_called_once_with("world")

    def test_near_double_xinye_counts_softwood_independently_of_hardwood(self):
        result, stock = self.collect_xinye(
            "软木", {"硬木": 7, "软木": 16}, Marker(1560, 720, 41)
        )
        self.assertEqual(
            result, dict(item="软木", before=40, after=56, collected=16, points=1)
        )
        self.assertEqual(stock["硬木"], 17)

    def test_xinye_other_drops_cannot_verify_unchanged_target_stock(self):
        with self.assertRaisesRegex(Stopped, "软木.*库存"):
            self.collect_xinye("软木", {"硬木": 7}, Marker(1560, 720, 41))
        self.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.finish.assert_not_called()

    def test_both_xinye_rows_are_eligible_near_each_tracked_wood(self):
        for offset in (0, 72):
            for item in ("软木", "硬木"):
                with self.subTest(offset=offset, item=item):
                    self.assertEqual(
                        self.f.candidate_pick(self.xinye, item, True, offset),
                        ("axe", "欣叶树"),
                    )

    def test_known_second_xinye_can_be_selected_and_reread_at_tracked_site(self):
        self.metres = 4
        rows = self.xinye.copy()
        first_row = (1390, 714, 1900, 796)
        rows.paste(self.other.crop(first_row), first_row[:2])
        self.nav.wait.side_effect = None
        self.nav.wait.return_value = (rows, "world")

        def select_next(direction):
            self.nav.wait.return_value = (self.xinye, "world")

        self.g.wheel.side_effect = select_next
        self.g.hold.side_effect = AssertionError("已见目标来源时即可切换对应行")
        reached = self.f.approach("软木", self.sprite, pick=True)
        frame, work = self.f.pick_prompt("软木", reached, self.sprite)
        self.assertIs(frame, self.xinye)
        self.assertTrue(work)
        self.g.wheel.assert_called_once_with(-1)
        self.f.takeoff.assert_not_called()

    def test_far_marker_precedes_visible_tree_exact_crop_and_unknown_resource(self):
        class FollowingMarker(Exception):
            pass

        self.f.marker = Mock(return_value=Marker(1280, 720, 32))

        def move(key, seconds, *args):
            self.assertEqual(key, "W")
            raise FollowingMarker

        self.g.hold.side_effect = move
        self.nav.wait.side_effect = None
        for target, frame in (
            ("硬木", self.xinye),
            ("软木", self.xinye),
            ("月麻", self.other),
            ("未登记的采集物", self.other),
        ):
            with self.subTest(target=target):
                self.nav.wait.return_value = (frame, "world")
                with self.assertRaises(FollowingMarker):
                    self.f.approach(target, self.sprite, flight=False, pick=True)
        self.g.wheel.assert_not_called()
        self.f.db.begin.assert_not_called()

    def test_unregistered_material_can_try_an_ordinary_pickup_at_its_tracked_site(self):
        self.metres = 4
        self.nav.wait.side_effect = lambda *args: (self.other, "world")
        reached = self.f.approach(
            "未登记的采集物", self.sprite, flight=False, pick=True
        )
        selected, work = self.f.pick_prompt("未登记的采集物", reached, self.sprite)
        self.assertIs(selected, self.other)
        self.assertFalse(work)
        self.g.hold.assert_not_called()

    def test_distance_change_before_f_requires_fresh_near_marker_even_for_exact_name(
        self,
    ):
        self.metres = 4
        self.nav.wait.side_effect = lambda *args: (self.other, "world")
        reached = self.f.approach("月麻", self.sprite, flight=False, pick=True)
        self.metres = 32
        with self.assertRaises(PickupPromptChanged):
            self.f.pick_prompt("月麻", reached, self.sprite)
        self.g.hold.assert_not_called()

    def test_equal_range_at_a_different_marker_rejects_readable_rows(self):
        self.metres = 4
        for item, frame in (
            ("月麻", self.other),
            ("硬木", self.xinye),
            ("未登记材料", self.other),
        ):
            with self.subTest(item=item):
                self.x = 0
                self.nav.wait.side_effect = lambda *_: (frame, "world")
                reached = self.f.approach(item, self.sprite, flight=False, pick=True)
                self.x = 280
                with self.assertRaises(PickupPromptChanged):
                    self.f.pick_prompt(item, reached, self.sprite)
        self.g.hold.assert_not_called()

    def test_first_selected_row_changes_during_ledger_commit(self):
        self.metres = 3
        self.nav.wait.side_effect = lambda *_: (self.other, "world")
        self.g.frame.side_effect = lambda: (
            self.paipai if self.f.db.begin.called else self.other
        )
        self.f.tracking = Mock(return_value=(self.sprite, 7))
        self.f.db.begin.return_value = 197
        with self.assertRaisesRegex(PickupPromptChanged, "流水建立后"):
            self.f.run("月麻", pick=True, points=2)
        self.g.hold.assert_not_called()
        self.f.db.finish.assert_called_once_with(
            197, "cancelled", "首个拾取输入尚未发送"
        )

    def test_brief_loss_after_ledger_commit_requires_two_new_original_observations(
        self,
    ):
        self.metres = 3
        self.nav.wait.side_effect = lambda *_: (self.other, "world")
        self.g.frame.side_effect = [
            self.other,
            self.paipai,
            self.other,
            self.paipai,
            self.other,
            self.other,
        ]
        self.f.tracking = Mock(return_value=(self.sprite, 7))
        self.f.select = Mock(return_value=(self.other, {"owned": "8"}))
        self.f.next_field_marker = Mock(return_value=Marker(1450, 800, 22))

        def pickup(key, seconds):
            self.assertEqual((key, seconds, self.g.frame.call_count), ("F", 0.10, 6))

        self.g.hold.side_effect = pickup
        result = self.f.run("月麻", pick=True, points=1)
        self.assertEqual((result["after"], result["points"]), (8, 1))
        self.f.db.begin.assert_called_once()
        self.g.hold.assert_called_once_with("F", 0.10)

    def test_exact_name_seen_off_row_cannot_authorize_selected_different_resource(self):
        self.metres = 3
        self.nav.wait.side_effect = lambda *_: (self.paipai, "world")
        self.f.prompt = Mock(return_value=True)
        reached = dict(
            prompt=True,
            named=True,
            candidate=("pickup", "派派树"),
            candidate_marker=Marker(1280, 1165, 3),
        )
        with self.assertRaises(PickupPromptChanged):
            self.f.pick_prompt("月麻", reached, self.sprite)
        self.g.hold.assert_not_called()

    def reject_second_guard(self, guard, marker):
        origin = Marker(1280, 1165, 3)
        self.nav.wait.side_effect = lambda *_: (self.other, "world")
        self.g.frame.side_effect = [self.other, self.other] + [guard] * 5
        self.f.marker.side_effect = lambda frame, *_: (
            marker if frame is guard else origin
        )
        self.f.tracking = Mock(return_value=(self.sprite, 7))
        self.f.db.begin.return_value = 198
        self.f.select = Mock(return_value=(self.other, {"owned": "8"}))
        self.f.next_field_marker = Mock(return_value=Marker(1550, 720, 18))
        result = self.f.run("月麻", pick=True, points=2)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (7, 8, 1)
        )
        self.g.hold.assert_called_once_with("F", 0.10)
        self.f.next_field_marker.assert_called_once()
        self.assertEqual(self.f.db.finish.call_args.args[1], "verified")

    def test_next_pick_refuses_changed_selected_resource_row_and_settles_first(self):
        self.reject_second_guard(self.paipai, Marker(1280, 1165, 3))

    def test_next_pick_refuses_identical_row_and_range_on_another_marker(self):
        self.reject_second_guard(self.other.copy(), Marker(1550, 1165, 3))

    def test_three_identical_paipai_rows_use_selected_f_without_rotating_list(self):
        for row in range(3):
            labels = self.nav.labels(
                self.three, (1599, 735 + 72 * row, 1830, 783 + 72 * row)
            )
            self.assertIn("派派树", [name for name, _ in labels])
        self.nav.wait.side_effect = lambda *a: (self.three, "world")
        reached = self.approach()
        self.assertTrue(reached["prompt"])
        self.assertFalse(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.g.wheel.assert_not_called()
        self.g.hold.assert_not_called()
        self.f.takeoff.assert_not_called()

    def test_nearby_flax_row_is_not_a_hardwood_source(self):
        self.assertEqual(self.f.near_interaction_label(self.other), "月麻")
        self.assertFalse(self.f.prompt(self.other, "硬木", near=True))
        self.assertFalse(self.f.select_prompt(self.other, "硬木", near=True))
        self.g.wheel.assert_not_called()

    def test_flax_behind_a_shrub_approaches_or_sidesteps_until_flax_is_selected(self):
        occluded = Image.new("RGB", self.other.size, (65, 72, 61))
        with Image.open(ROOT / "tests/fixtures/flax-marker-covering-shrub.webp") as actual:
            occluded.paste(actual, (1390, 714))
        self.assertTrue(self.f.selected_prompt_key(occluded))
        self.assertIsNone(self.f.resource_row(occluded))
        shrub = self.other.copy()
        shrub.paste(self.xinye.crop((1520, 869, 1910, 939)), (1520, 725))
        self.assertEqual(self.f.resource_row(shrub), ("pickup", "灌木"))
        for distance, movement, scene in ((4, "W", occluded), (1, "D", shrub)):
            with self.subTest(metres=distance):
                self.metres, self.x = distance, 295
                self.g.reset_mock()
                self.nav.wait.side_effect = lambda *_: (
                    self.other if self.g.hold.called else scene, "world"
                )
                self.g.turn.side_effect = lambda dx, _dy: setattr(self, "x", self.x - dx)
                reached = self.f.approach("月麻", self.sprite, pick=True)
                self.assertTrue(reached["named"])
                self.assertEqual(reached["candidate"], ("pickup", "月麻"))
                self.assertEqual([c.args[0] for c in self.g.hold.call_args_list], [movement])
                self.assertTrue(self.g.turn.called)
                self.f.takeoff.assert_not_called()

    def test_flax_moves_below_a_shrub_while_confirming_the_next_pick(self):
        mixed = self.other.copy()
        row_box = (1520, 725, 1910, 795)
        mixed.paste(self.other.crop(row_box), (1520, 797))
        mixed.paste(self.xinye.crop((1520, 869, 1910, 939)), row_box[:2])
        self.metres = 4
        self.nav.wait.side_effect = lambda *_: (
            self.other if self.g.wheel.called else mixed, "world"
        )
        reached = dict(prompt=True, named=True, candidate=("pickup", "月麻"),
                       candidate_marker=Marker(1280, 1165, 4))
        _frame, work = self.f.pick_prompt("月麻", reached, self.sprite)
        self.assertFalse(work)
        self.assertEqual(reached["pick_row"], ("pickup", "月麻"))
        self.g.wheel.assert_called_once_with(-1)
        self.g.hold.assert_not_called()

    def test_existing_softwood_axe_interaction_still_uses_its_nearby_badge(self):
        self.assertFalse(self.f.prompt(self.unnamed_wood, "软木"))
        self.assertTrue(self.f.prompt(self.unnamed_wood, "软木", near=True))

    def test_user_screenshots_distinguish_paipai_pickup_and_autumn_axe(self):
        for frame, name, work in [
            (self.paipai, "派派树", False),
            (self.autumn, "秋橡树", True),
        ]:
            with self.subTest(name=name):
                self.assertEqual(self.f.near_interaction_label(frame), name)
                self.assertFalse(self.f.prompt(frame, "硬木"))
                self.assertTrue(self.f.prompt(frame, "硬木", near=True))
                self.nav.wait.side_effect = lambda *a: (frame, "world")
                reached = self.approach()
                self.assertIs(self.f.pick_prompt("硬木", reached, self.sprite)[1], work)

    def test_small_client_paipai_row_at_hardwood_marker_is_pickup(self):
        path = ROOT / "data" / "calibration" / "latest-hardwood-near.jpg"
        if not path.exists():
            self.skipTest("本机没有该次小窗口实拍")
        with Image.open(path) as image:
            frame = normalize_frame(image)
        self.assertTrue(self.f.prompt(frame, "硬木", near=True))
        self.assertEqual(self.f.near_interaction_label(frame), "派派树")
        self.nav.wait.side_effect = lambda *a: (frame, "world")
        reached = self.approach()
        self.assertFalse(self.f.pick_prompt("硬木", reached, self.sprite)[1])

    def test_paipai_rows_at_distant_badge_do_not_authorize_another_f(self):
        self.metres = 10
        self.nav.wait.side_effect = lambda *a: (self.three, "world")
        with self.assertRaises(PickupPromptChanged):
            self.f.pick_prompt("硬木", {"prompt": True, "named": False}, self.sprite)
        self.g.hold.assert_not_called()

    def test_small_client_still_requires_a_work_icon_and_near_badge(self):
        frame = normalize_frame(self.autumn.resize((1024, 576)))
        self.assertFalse(self.f.prompt(frame, "硬木"))
        self.assertTrue(self.f.prompt(frame, "硬木", near=True))
        self.nav.wait.return_value = (frame, "world")
        self.nav.wait.side_effect = None
        self.metres = 2
        self.assertTrue(
            self.f.pick_prompt(
                "硬木",
                {
                    "prompt": True,
                    "named": False,
                    "candidate_marker": Marker(1280, 1165, 2),
                },
                self.sprite,
            )[1]
        )
        self.assertEqual(self.f.marker.call_count, 2)

    def test_ground_stride_reaches_real_axe_after_unrelated_flax_row(self):
        self.f.reject_pick("硬木", self.other)
        self.x = 239
        self.g.turn.side_effect = lambda *a: setattr(self, "x", self.x // 2)

        def advance(key, duration, interrupt):
            self.assertEqual(key, "W")
            self.assertLessEqual(duration, 0.19)
            self.metres -= 1

        self.g.hold.side_effect = advance
        reached = self.approach()
        self.assertTrue(reached["prompt"])
        self.assertFalse(reached["named"])
        self.assertTrue(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.assertEqual(self.g.hold.call_count, 4)
        self.assertGreater(self.g.turn.call_count, 0)
        self.f.takeoff.assert_not_called()
        self.f.land.assert_not_called()
        self.g.wheel.assert_not_called()
        self.f.db.begin.assert_not_called()

    def test_fixed_six_metres_one_ground_sidestep_then_replace_node(self):
        self.f.reject_pick("硬木", self.other)
        with self.assertRaisesRegex(NavigationStall, "短距调整后仍无对应作业选项"):
            self.approach()
        holds = [c.args[:2] for c in self.g.hold.call_args_list]
        self.assertEqual([key for key, _ in holds if key != "W"], ["D"])
        self.assertLessEqual(sum(s for key, s in holds if key == "W"), 1.55)
        self.assertTrue(all(s <= 0.19 for key, s in holds if key == "W"))
        self.f.takeoff.assert_not_called()
        self.g.wheel.assert_not_called()
        self.f.db.begin.assert_not_called()

    def test_other_row_at_contact_can_turn_toward_trunk_without_walking_past_it(self):
        self.f.reject_pick("硬木", self.other)
        self.metres, self.x = 2, -200
        self.g.turn.side_effect = lambda *a: setattr(self, "x", self.x // 2)
        self.nav.wait.side_effect = lambda *a: (
            self.other if abs(self.x) > 45 else self.autumn,
            "world",
        )
        reached = self.approach()
        self.assertTrue(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.assertTrue(all(c.args[0] < 0 for c in self.g.turn.call_args_list))
        self.g.hold.assert_not_called()
        self.f.takeoff.assert_not_called()

    def test_one_axe_row_below_pickup_can_be_selected_only_at_tracked_tree(self):
        mixed = self.other.copy()
        # Move an actual felling icon and caption into the second visible row.
        mixed.paste(self.autumn.crop((1520, 725, 1830, 795)), (1520, 797))
        self.assertFalse(self.f.select_prompt(mixed, "硬木"))
        self.assertTrue(self.f.select_prompt(mixed, "硬木", near=True))
        self.g.wheel.assert_called_once_with(-1)
        self.assertFalse(self.f.prompt(mixed, "硬木", near=True))
        self.g.hold.assert_not_called()

    def test_selected_shrub_scrolls_to_named_paipai_before_authorizing_hardwood(self):
        # Move the real F selector to the lower shrub in the captured three-row
        # list. Put the real Paipai caption in the immediately preceding row.
        mixed = self.xinye.copy()
        key = mixed.crop(self.f.KEY_BOX)
        x, y, _, _ = self.f.KEY_BOX
        mixed.paste((65, 72, 61), self.f.KEY_BOX)
        mixed.paste(key, (x, y + 144))
        mixed.paste(self.three.crop((1520, 799, 1850, 865)), (1520, 799))
        self.assertEqual(self.f.resource_row(mixed), ("pickup", "灌木"))
        self.assertIsNone(self.f.candidate_pick(mixed, "硬木", True))
        self.assertIsNone(self.f.candidate_pick(mixed, "软木", True))
        self.assertEqual(self.f.candidate_pick(mixed, "灌木", True), ("pickup", "灌木"))
        self.assertFalse(self.f.prompt(mixed, "硬木", near=True))
        selected = mixed.copy()
        selected.paste((65, 72, 61), (x, y + 144, x + key.width, y + 144 + key.height))
        selected.paste(key, (x, y + 72))
        self.nav.wait.side_effect = lambda *_: (
            selected if self.g.wheel.called else mixed,
            "world",
        )
        self.metres = 4
        reached = self.approach()
        self.assertEqual(reached["candidate"], ("pickup", "派派树"))
        self.assertFalse(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.g.wheel.assert_called_once_with(1)
        self.g.hold.assert_not_called()
        # The wheel selection can revert between arrival and the final reread.
        self.g.wheel.reset_mock()
        self.assertFalse(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.g.wheel.assert_called_once_with(1)
        self.g.hold.assert_not_called()

    def test_lower_paipai_row_is_scrolled_into_selected_position_before_pick(self):
        mixed = self.three.copy()
        mixed.paste(self.other.crop((1390, 714, 1880, 802)), (1390, 714))
        self.assertFalse(self.f.prompt(mixed, "硬木", near=True))
        self.nav.wait.side_effect = lambda *a: (
            self.three if self.g.wheel.called else mixed,
            "world",
        )
        reached = self.approach()
        self.assertTrue(reached["prompt"])
        self.assertFalse(self.f.pick_prompt("硬木", reached, self.sprite)[1])
        self.g.wheel.assert_called_once_with(-1)
        self.g.hold.assert_not_called()

    def test_wrong_real_flax_pick_rejected_then_lower_paipai_supplies_same_order(self):
        self.replay_wrong_then_productive_row("硬木")

    def test_unregistered_material_rejects_wrong_row_then_credits_observed_stock(self):
        self.replay_wrong_then_productive_row("未登记的采集物")

    def replay_wrong_then_productive_row(self, target):
        mixed = self.three.copy()
        mixed.paste(self.other.crop((1390, 714, 1880, 802)), (1390, 714))
        after = self.other.copy()
        selected = []
        stock = 157

        def visible():
            if len(selected) == 2:
                return after
            if self.g.wheel.called:
                return self.three
            return mixed if selected else self.other

        self.nav.wait.side_effect = lambda *a: (visible(), "world")
        self.g.frame.side_effect = visible
        self.f.marker = Mock(
            side_effect=lambda frame, *a: Marker(1300, 810, 25 if frame is after else 6)
        )
        self.f.tracking = Mock(side_effect=lambda *a, **kw: (self.sprite, stock))
        self.f.select = Mock(side_effect=lambda *a: (visible(), {"owned": str(stock)}))
        self.f.db.begin.side_effect = [181, 182]

        def pick(key, seconds, *args):
            nonlocal stock
            self.assertEqual((key, seconds), ("F", 0.10))
            source = self.f.resource_row(visible())[1]
            self.assertNotIn(source, selected)
            selected.append(source)
            stock += source == "派派树"

        self.g.hold.side_effect = pick
        result = self.f.run(target, pick=True, points=3, target_stock=158)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (157, 158, 1)
        )
        self.assertEqual(selected, ["月麻", "派派树"])
        self.assertEqual(
            [c.args[1] for c in self.f.db.finish.call_args_list],
            ["cancelled", "verified"],
        )
        self.assertNotIn(target, self.f.rejected_picks)
        self.g.wheel.assert_called_once_with(-1)

    def test_paipai_f_receipt_uses_hardwood_stock_without_waiting_for_health_bar(self):
        self.nav.wait.side_effect = lambda *a: (self.paipai, "world")
        self.f.tracking = Mock(return_value=(self.sprite, 157))
        self.f.select = Mock(return_value=(self.paipai, {"owned": "158"}))
        with patch.object(
            self.f,
            "wait_for_work",
            side_effect=AssertionError("普通派派树无进度却等待作业"),
        ):
            result = self.f.run("硬木", pick=True, points=1, target_stock=219)
        self.assertEqual(
            (result["before"], result["after"], result["collected"]), (157, 158, 1)
        )
        self.assertFalse(self.f.db.begin.call_args.args[1]["work"])
        self.g.hold.assert_called_once_with("F", 0.10)
        self.f.select.assert_called_once_with("硬木")
        self.assertEqual(self.f.db.finish.call_args.args[1], "verified")

    def test_unchanged_marker_and_three_equal_stock_reads_reject_the_attempted_row(
        self,
    ):
        self.nav.wait.side_effect = lambda *a: (self.three, "world")
        self.f.tracking = Mock(
            side_effect=[(self.sprite, 157), Stopped("复查其他选项")]
        )
        self.f.select = Mock(return_value=(self.three, {"owned": "157"}))
        self.f.reject_pick = Mock()
        with self.assertRaisesRegex(Stopped, "复查其他选项"):
            self.f.run("硬木", pick=True, points=3, target_stock=219)
        self.g.hold.assert_called_once_with("F", 0.10)
        self.f.reject_pick.assert_called_once_with("硬木", self.three)
        self.assertEqual(self.f.db.finish.call_args.args[1], "cancelled")

    def test_three_to_two_to_one_rows_at_same_badge_require_actual_target_stock(self):
        frames = [self.three, self.two, self.paipai, self.other]
        picks = []
        self.nav.wait.side_effect = lambda *a: (frames[len(picks)], "world")
        self.f.tracking = Mock(
            side_effect=lambda *a, **k: (self.sprite, 157 + len(picks))
        )
        self.f.select = Mock(
            side_effect=lambda *a: (self.other, {"owned": str(157 + len(picks))})
        )
        self.f.db.begin.return_value = 164

        def pickup(key, seconds):
            self.assertEqual((key, seconds), ("F", 0.10))
            self.assertLess(len(picks), 3)
            picks.append(key)

        self.g.hold.side_effect = pickup
        with patch.object(
            self.f,
            "wait_for_work",
            side_effect=AssertionError("普通拾取无进度却等待作业"),
        ):
            result = self.f.run("硬木", pick=True, points=3, target_stock=160)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (157, 160, 0)
        )
        self.assertEqual(picks, ["F"] * 3)
        self.f.db.begin.assert_called_once()
        self.f.db.finish.assert_called_once()
        self.f.select.assert_called_once_with("硬木")
        self.f.db.record_gather_point.assert_not_called()
        self.f.takeoff.assert_not_called()

    def test_single_frame_row_loss_that_reappears_does_not_trigger_second_f(self):
        observed = iter([self.two, self.three])
        self.nav.wait.side_effect = lambda *a: (
            next(observed, self.three) if self.g.hold.called else self.three,
            "world",
        )
        self.f.tracking = Mock(return_value=(self.sprite, 157))
        self.f.select = Mock(return_value=(self.three, {"owned": "158"}))
        result = self.f.run("硬木", pick=True, points=3, target_stock=160)
        self.g.hold.assert_called_once_with("F", 0.10)
        self.assertEqual((result["after"], result["points"]), (158, 0))

    def test_axe_completion_does_not_chain_nearby_pickups_from_row_count_alone(self):
        mixed = self.three.copy()
        mixed.paste(self.autumn.crop((1390, 714, 1880, 802)), (1390, 714))
        self.f.harvest = Mock()
        self.nav.wait.side_effect = lambda *a: (
            self.two if self.f.harvest.called else mixed,
            "world",
        )
        self.f.tracking = Mock(return_value=(self.sprite, 157))
        self.f.select = Mock(return_value=(self.two, {"owned": "168"}))
        result = self.f.run("硬木", pick=True, points=3, target_stock=219)
        self.f.harvest.assert_called_once()
        self.assertIs(self.f.harvest.call_args.args[1], True)
        self.assertEqual((result["after"], result["points"]), (168, 0))

    def test_stop_during_sidestep_preserves_control_flow(self):
        self.f.reject_pick("硬木", self.other)

        def hold(key, duration, interrupt):
            if key == "D":
                raise StopRequested("F8")

        self.g.hold.side_effect = hold
        with self.assertRaisesRegex(StopRequested, "F8"):
            self.approach()
        self.f.db.begin.assert_not_called()

    def test_tree_receipt_settles_before_retargeting_same_hardwood_order(self):
        self.metres = 1
        self.stock = 130
        events = []
        self.f.tracking = Mock(side_effect=lambda *a, **kw: (self.sprite, self.stock))
        self.f.select = Mock(
            side_effect=lambda *a: (self.frame(), {"owned": str(self.stock)})
        )
        self.f.next_field_marker = Mock(
            side_effect=[
                Marker(1280, 1165, 6),
                PickupFeedback.SAME,
                Marker(1400, 805, 22),
            ]
        )
        self.f.db.begin.return_value = 164
        self.f.db.finish.side_effect = lambda *a: events.append(("库存", self.stock))

        def harvest(item, work, health, receipt, selected_frame=None):
            if not work:
                self.assertEqual(self.metres, 6)
                events.append(("试采月麻", self.stock))
                return
            self.assertEqual((item, work, receipt, self.metres), ("硬木", True, 164, 1))
            events.append(("作业", self.stock))
            self.stock += 16
            self.metres = 6

        def replace(field, item, sprite, *, history, reason):
            self.assertEqual(
                (field, item, sprite, reason), (self.f, "硬木", self.sprite, "地形受阻")
            )
            events.append(("换点", self.stock))
            self.metres = 1
            return True

        self.f.harvest = Mock(side_effect=harvest)
        with (
            patch(
                "merchant.map_target.choose_alternative", side_effect=replace
            ) as alternative,
            patch("merchant.field.MapEscape") as transfer,
        ):
            first = self.f.run("硬木", pick=True, points=6, target_stock=219)
            self.assertEqual(
                (first["before"], first["after"], first["points"]), (130, 146, 1)
            )
            self.assertIn(
                self.f.resource_row(self.other), self.f.rejected_picks["硬木"]
            )
            alternative.assert_not_called()
            second = self.f.run("硬木", pick=True, points=1, target_stock=219)
            self.assertEqual((second["before"], second["after"]), (146, 162))
            alternative.assert_called_once()
            transfer.assert_not_called()
        self.assertEqual(
            events,
            [
                ("作业", 130),
                ("试采月麻", 146),
                ("库存", 146),
                ("换点", 146),
                ("作业", 146),
                ("库存", 162),
            ],
        )
        self.assertEqual(
            [c.kwargs["target_stock"] for c in self.f.tracking.call_args_list],
            [219, 219],
        )
        self.assertTrue(all(c.args[0] != "F" for c in self.g.hold.call_args_list))


if __name__ == "__main__":
    unittest.main()

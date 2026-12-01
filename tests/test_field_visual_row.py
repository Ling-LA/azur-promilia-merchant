import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.field import Field, Marker, PickupFeedback, PickupPromptChanged
from merchant.interaction_caption import PREFIX
from merchant.navigation import Navigation
from merchant.vision import ROOT, Reader
from merchant.window import Stopped, normalize_frame


def hud(name):
    frame = Image.new("RGB", (2560, 1440), (65, 72, 61))
    with Image.open(ROOT / "tests/fixtures" / name) as crop:
        frame.paste(crop, (1390, 714))
    return frame


class VisualPick(unittest.TestCase):
    def setUp(self):
        self.raw = hud("flax-interaction.png")
        self.small = normalize_frame(
            self.raw.resize((1024, 576), Image.Resampling.LANCZOS)
        )
        self.game, self.ocr = Mock(), Mock()
        self.ocr.fields.side_effect = lambda frame, fields: {key: "?" for key in fields}
        self.ocr.words.return_value = []
        self.nav = Navigation(self.game, Reader(self.ocr))
        self.f = Field(self.nav, Mock(), Mock())
        self.f.combat = Mock()
        self.f.flying = Mock(return_value=False)
        self.nav.wait = Mock(return_value=(self.raw, "world"))
        self.game.frame.return_value = self.small
        self.f.marker = Mock(return_value=Marker(1300, 760, 3))
        self.f.tracking = Mock(return_value=(object(), 10))
        self.f.select = Mock(return_value=(self.small, {"owned": "11"}))
        self.f.next_field_marker = Mock(return_value=Marker(1470, 771, 25))
        self.f.db.begin.return_value = 196

    def collect(self):
        return self.f.run("未登记材料", pick=True, points=4, target_stock=20)

    def observed_inventory(self):
        def stock():
            return 10 + sum(c.args[0] == "F" for c in self.game.hold.call_args_list)

        self.f.tracking.side_effect = lambda *a, **kw: (object(), stock())
        self.f.select.side_effect = lambda *_: (self.small, {"owned": str(stock())})

    def test_unread_caption_with_proved_stock_and_marker_then_chains_four_nodes(self):
        self.observed_inventory()
        result = self.f.gather_points("未登记材料", 5)
        self.assertEqual((result["points"], result["collected"]), (5, 5))
        self.assertEqual(self.game.hold.call_count, 5)
        self.assertEqual(self.f.next_field_marker.call_count, 5)
        self.assertEqual(self.f.tracking.call_count, 2)
        self.assertEqual(self.f.select.call_count, 2)
        self.assertEqual(
            [c.args[1]["points"] for c in self.f.db.begin.call_args_list], [1, 4]
        )

    def test_same_caption_on_another_tracked_material_requires_an_independent_trial(
        self,
    ):
        self.observed_inventory()
        self.collect()
        result = self.f.run("另一材料", pick=True, points=4, target_stock=20)
        self.assertEqual(result["points"], 1)
        self.assertEqual(
            [c.args[1]["points"] for c in self.f.db.begin.call_args_list], [1, 1]
        )
        self.assertEqual(
            [c.args[0] for c in self.f.select.call_args_list],
            ["未登记材料", "另一材料"],
        )

    def test_previously_proven_caption_loses_its_credit_after_unchanged_marker(self):
        self.observed_inventory()
        self.collect()
        route = self.f.gathering_routes["未登记材料"]
        self.assertEqual(len(route.verified_visual_rows), 1)
        self.f.next_field_marker.return_value = PickupFeedback.SAME
        result = self.collect()
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        self.assertFalse(route.verified_visual_rows)
        self.assertEqual(self.game.hold.call_count, 2)

    def test_marker_change_without_the_material_gain_never_teaches_the_caption(self):
        self.f.select.return_value = self.small, {"owned": "10"}
        with self.assertRaisesRegex(Stopped, "库存尚未核对"):
            self.collect()
        self.assertFalse(self.f.gathering_routes["未登记材料"].verified_visual_rows)
        self.game.hold.assert_called_once_with("F", 0.1)

    def test_one_near_trial_rereads_selected_caption_and_accounts_only_actual_stock(
        self,
    ):
        result = self.collect()
        self.assertEqual(
            (result["points"], result["collected"], result["after"]), (1, 1, 11)
        )
        self.game.hold.assert_called_once_with("F", 0.10)
        self.f.next_field_marker.assert_called_once()
        self.f.select.assert_called_once_with("未登记材料")
        payload = self.f.db.begin.call_args.args[1]
        self.assertEqual(payload["points"], 1)
        row = payload["first_pick"]["row"]
        self.assertEqual(row[0], "pickup")
        self.assertTrue(row[1].startswith(PREFIX))
        self.assertTrue(self.f.same_resource_row(self.small, row))

    def test_new_caption_or_missing_f_or_far_marker_on_final_guard_sends_no_f(self):
        wrong = hud("hardwood-paipai.png")
        no_key = self.raw.copy()
        no_key.paste((80, 80, 80), self.f.KEY_BOX)
        for frame, metres in ((wrong, 3), (no_key, 3), (self.small, 14)):
            with self.subTest(metres=metres, frame=id(frame)):
                self.game.frame.return_value = frame
                self.f.marker.side_effect = lambda image, *args: Marker(
                    1300, 760, metres if image is frame else 3
                )
                with self.assertRaises(PickupPromptChanged):
                    self.collect()
                self.game.hold.assert_not_called()
                self.f.db.begin.assert_not_called()

    def test_same_distance_to_a_different_marker_after_arrival_does_not_confirm_caption(
        self,
    ):
        sprite = object()
        reached = self.f.approach("未登记材料", sprite, pick=True)
        self.assertTrue(reached["candidate"][1].startswith(PREFIX))
        self.f.marker.return_value = Marker(1480, 760, 3)
        with self.assertRaises(PickupPromptChanged):
            self.f.pick_prompt("未登记材料", reached, sprite)
        self.game.hold.assert_not_called()

    def test_same_marker_after_measured_gain_blocks_this_row_even_if_ocr_recovers(self):
        self.f.next_field_marker.return_value = PickupFeedback.SAME
        result = self.collect()
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        self.assertFalse(self.f.gathering_routes["未登记材料"].verified_visual_rows)
        self.assertIsNone(self.f.candidate_pick(self.small, "未登记材料", True))
        self.ocr.fields.side_effect = lambda frame, fields: {k: "月麻" for k in fields}
        self.assertIsNone(self.f.candidate_pick(self.raw, "未登记材料", True))
        self.assertIsNone(self.f.candidate_pick(self.raw, "另一材料", False))
        self.game.hold.assert_called_once_with("F", 0.10)

    def test_blank_caption_or_unverified_icon_is_not_a_resource_option(self):
        for box in ((1600, 735, 1900, 784), (1530, 735, 1588, 784)):
            with self.subTest(box=box):
                frame = self.raw.copy()
                frame.paste((223, 223, 223), box)
                self.assertIsNone(self.f.candidate_pick(frame, "未登记材料", True))

    def test_valid_lower_row_can_be_selected_under_non_resource_without_activating_it(
        self,
    ):
        mixed = hud("wood-xinye-shrub.webp")
        mixed.paste((223, 223, 223), (1530, 735, 1588, 784))
        self.assertIsNone(self.f.candidate_pick(mixed, "未登记材料", True))
        self.assertFalse(self.f.select_prompt(mixed, "未登记材料", near=False))
        self.assertTrue(self.f.select_prompt(mixed, "未登记材料", near=True))
        self.game.wheel.assert_called_once_with(-1)
        self.game.hold.assert_not_called()

    def test_unchanged_target_and_zero_increment_exclude_the_attempted_shape(self):
        self.f.next_field_marker.return_value = PickupFeedback.SAME
        self.f.select.return_value = self.small, {"owned": "10"}
        self.f.tracking.side_effect = [(object(), 10), Stopped("复查结束")]
        with self.assertRaisesRegex(Stopped, "复查结束"):
            self.collect()
        self.assertEqual(self.f.select.call_count, 3)
        self.assertEqual(self.f.db.finish.call_args.args[1], "cancelled")
        self.assertIsNone(self.f.candidate_pick(self.small, "未登记材料", True))
        self.game.hold.assert_called_once_with("F", 0.10)

import unittest
from unittest.mock import Mock, patch

from merchant.facility import Facility, Unavailable
from merchant.food_recipes import KNOWN_FOOD_RECIPES, configured_recipes
from merchant.home import Home
from merchant.navigation import Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.window import normalize_frame
from tests.calibration_frames import open_calibration


class CookingSelection(unittest.TestCase):
    def setUp(self):
        self.home = Home(Mock())
        self.home.kitchen = Mock(return_value="pot")
        self.home.fac.ready.return_value = None
        self.home.fac.active.return_value = False
        self.home.cook = Mock(return_value=3)

    def pot(self, dishes):
        # Each row is (name, satiety, ingredient-limited portions, slider maximum).
        self.home.cooking_candidates = Mock(
            side_effect=lambda names: (
                (name, "普通" + name, 0)
                for name in dishes
                if not names or name in names
            )
        )
        self.home.food_preview = Mock(
            side_effect=lambda frame, selected, stock: (frame, *dishes[frame][:2])
        )
        self.home.kitchen_quantity = Mock(
            side_effect=lambda selected, stock: ("preview", dishes[selected[2:]][2])
        )

    def test_ordered_list_and_legacy_single_recipe(self):
        self.assertEqual(
            configured_recipes({"food_recipe": " 惊奇爆谷，玉米煎饼,惊奇爆谷 "}),
            ["惊奇爆谷", "玉米煎饼"],
        )
        self.assertEqual(configured_recipes({"food_auto_select": True}), [])
        self.home.cook_configured({"food_recipe": "惊奇爆谷"}, 8)
        self.home.cook.assert_called_once_with("惊奇爆谷", 8)
        self.home.kitchen.assert_not_called()

    def test_actual_kitchen_card_titles_and_click_positions(self):
        with open_calibration("kitchen_all.png") as source:
            frame = normalize_frame(source.convert("RGB"))
        ocr = OCR()
        self.addCleanup(ocr.close)
        self.home.nav = Navigation(None, Reader(ocr))
        cards = dict(self.home.recipe_cards(frame))
        for title, center in (("惊奇爆谷", 959), ("玉米煎饼", 790)):
            x, y = cards[title]
            self.assertLess(abs(x - center), 10)
            self.assertLess(abs(y - 466), 10)
        self.assertIn("清爽沙拉", cards)
        self.assertIn("卷卷蛋饼", cards)
        self.assertEqual(len(cards), 20)
        self.assertTrue(set(cards).issubset(KNOWN_FOOD_RECIPES))
        self.assertLess(abs(cards["璐璐卡爱心药膳(改)"][1] - 1089), 8)
        self.home.ocr = ocr
        self.home.fac = Facility(None, self.home.nav.r, None)
        self.home.nav = Mock()
        self.home.nav.wait.return_value = (frame, "kitchen")
        selected, stock, _ = self.home.fac.product(frame)
        self.assertEqual((selected, stock), ("普通玉米煎饼", 0))
        _, effect, portions = self.home.food_preview(frame, selected, stock)
        self.assertEqual((effect, portions), (23, 85))

    def test_wrapped_caption_can_locate_but_cannot_authorize_a_different_recipe(self):
        frame = Mock()
        self.home.nav.labels.side_effect = lambda _, box: (
            [("璐璐卡爰心", (946, 1141)), ("膳（改）", (959, 1170))] if box[0] == 861 else []
        )
        self.assertEqual(list(self.home.recipe_cards(frame)), [("璐璐卡爱心药膳(改)", (946, 1089))])
        self.home.nav.wait.return_value = (frame, "kitchen")
        self.home.fac.product.return_value = ("普通璐璐卡营养餐", 3, 1)
        with patch("merchant.home.miniature", return_value=0), patch("merchant.home.difference", return_value=0):
            self.assertEqual(list(self.home.cooking_candidates(["璐璐卡爱心药膳(改)"])), [])
        self.home.nav.click.assert_called_once_with(946, 1089)
        self.home.fac.do.assert_not_called()

    def test_a_players_satiety_cannot_qualify_a_recipe_for_the_pets_table(self):
        self.home.kitchen_quantity = Mock(return_value=("pot", 1))
        self.home.ocr.fields.return_value = {"value": "角色饱腹值+80"}
        with self.assertRaises(Unavailable):
            self.home.food_preview("pot", "食谱", 0)
        self.home.fac.materials.assert_not_called()

    def test_auto_compares_actual_ingredient_and_slider_limits_then_overfill(self):
        self.pot(
            {
                "爆谷": (16, 40, 5),  # only +80, despite ingredients for 40
                "煎饼": (35, 30, 30),  # +105
                "沙拉": (20, 8, 8),  # +100, exact target
            }
        )
        self.assertEqual(
            self.home.cook_configured({"food_auto_select": True}, deficit=100), 3
        )
        self.home.cooking_candidates.assert_called_once_with([])
        self.home.cook.assert_called_once_with("沙拉", limit=None, deficit=100)
        self.home.fac.do.assert_not_called()

    def test_manual_multiple_respects_requested_order_and_skips_unavailable(self):
        self.pot({"先出现在锅中": (100, 20, 20), "优先": (2, 5, 5), "缺料": (10, 0, 0)})
        cfg = {"food_recipe": "缺料，优先,先出现在锅中", "food_auto_select": False}
        self.home.cook_configured(cfg, limit=7)
        self.home.cook.assert_called_once_with("优先", limit=7, deficit=None)

    def test_unreadable_preview_and_unrelated_selection_never_start_cooking(self):
        self.pot({"甲": (2, 1, 1)})
        self.home.food_preview.side_effect = Unavailable("食材未识别")
        with self.assertRaises(Unavailable):
            self.home.cook_configured({"food_auto_select": True}, limit=1)
        self.home.cook.assert_not_called()
        self.home.food_preview.side_effect = SceneUnavailable("食谱选择已改变")
        with self.assertRaises(SceneUnavailable):
            self.home.cook_configured({"food_auto_select": True}, limit=1)
        self.home.cook.assert_not_called()

    def test_active_queue_and_claimed_food_do_not_start_another_recipe(self):
        self.home.fac.active.return_value = True
        with self.assertRaisesRegex(Unavailable, "已有进行中的队列"):
            self.home.cook_configured({"food_auto_select": True}, deficit=30)
        self.home.fac.ready.return_value = 0
        self.home.fac.product.return_value = ("普通惊奇爆谷", 2, None)
        self.home.collect_ready_food = Mock(return_value=("pot", 5, True))
        self.assertEqual(
            self.home.cook_configured({"food_auto_select": True}, deficit=30), 3
        )
        self.home.cook.assert_not_called()

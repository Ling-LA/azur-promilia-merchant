import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.facility import Unavailable
from merchant.food_recipes import (
    CATALOGUE_ONLY_FOOD_RECIPES,
    KNOWN_FOOD_RECIPES,
    POT_FOOD_RECIPES,
    SHOP_ONLY_FOOD_RECIPES,
    configured_recipes,
)
from merchant.home import Home
from merchant.navigation import SceneUnavailable


class RecipeCatalogue(unittest.TestCase):
    def test_offline_choices_group_dishes_without_materials_or_quality_duplicates(self):
        pot, shop = set(POT_FOOD_RECIPES), set(SHOP_ONLY_FOOD_RECIPES)
        self.assertEqual((len(pot), len(shop), len(KNOWN_FOOD_RECIPES)), (38, 11, 49))
        self.assertFalse(pot & shop)
        self.assertLessEqual({"奶香薯泥", "中份波波饼", "幸运甜糕", "滋滋盐焗肉"}, pot)
        self.assertEqual(CATALOGUE_ONLY_FOOD_RECIPES, ("红茄烘蛋",))
        self.assertLessEqual({"友爱团子", "卷卷蛋饼", "珍珠薯泥", "大份波波饼"}, shop)
        self.assertFalse({"金麦面粉", "玉米粉", "派派粉", "狼椒粉", "红茄酱", "新月薯泥"} & (pot | shop))
        self.assertEqual(
            configured_recipes({"food_recipe": "优质中份波波饼,臻品中份波波饼,未知新菜"}),
            ["中份波波饼", "未知新菜"],
        )

    def pages(self, detail):
        home = Home(Mock())
        pages = [Image.new("RGB", (2560, 1440), color) for color in ("white", "gray")]
        state = {"page": 0, "selected": "普通惊奇爆谷", "clicks": []}
        home.kitchen = Mock(return_value=pages[0])
        home.nav.wait.side_effect = lambda _: (pages[state["page"]], "kitchen")
        home.fac.product.side_effect = lambda _: (state["selected"], 5, 1)

        def scroll(x, y, amount):
            state["page"] = int(amount < 0)

        def labels(frame, box):
            if box[0] != 690:
                return []
            return [(("惊奇爆谷" if frame is pages[0] else "幸运甜糕"), (770, 515))]

        def click(x, y):
            state["clicks"].append((state["page"], x, y))
            state["selected"] = detail

        home.g.scroll.side_effect = scroll
        home.nav.labels.side_effect = labels
        home.nav.click.side_effect = click
        return home, state, pages

    def test_manual_and_auto_reach_the_later_page_and_verify_its_detail(self):
        for automatic in (False, True):
            with self.subTest(automatic=automatic):
                home, state, pages = self.pages("卓越幸运甜糕")
                if automatic:
                    found = list(home.cooking_candidates(["幸运甜糕"]))
                else:
                    found = [home.recipe("幸运甜糕")]
                self.assertEqual(found, [(pages[1], "卓越幸运甜糕", 5)])
                self.assertEqual(state["clicks"], [(1, 770, 463)])
                home.fac.do.assert_not_called()

    def test_unlocked_detail_of_another_dish_never_authorizes_a_match(self):
        for target in ("幸运甜糕", "自定义未知菜"):
            with self.subTest(target=target):
                home, _, _ = self.pages("普通惊奇爆谷")
                with self.assertRaisesRegex(Unavailable, "未能核对"):
                    home.cook(target, 1)
                self.assertFalse(list(home.cooking_candidates([target])))
                home.fac.do.assert_not_called()

    def test_locked_or_disabled_production_control_refuses_to_start(self):
        home = Home(Mock())
        selected = "普通友爱团子"
        home.collect_ready_food = Mock(side_effect=lambda f, s, n: (f, n, False))
        home.fac.active.return_value = False
        home.fac.materials.return_value = [("金麦", (4, 1))]
        for color, caption, quantity in (
            ("#333333", "前往料理铺", None),
            ("#333333", "未解锁", 1),
            ("#dddddd", "开始生产", 1),
        ):
            with self.subTest(caption=caption, color=color):
                frame = Image.new("RGB", (2560, 1440), color)
                home.recipe = Mock(return_value=(frame, selected, 2))
                home.ocr.fields.side_effect = lambda f, fields: (
                    {"action": caption} if "action" in fields else {"value": "奇波饱腹值+6"}
                )
                home.kitchen_quantity = (
                    Mock(return_value=(frame, quantity)) if quantity
                    else Mock(side_effect=SceneUnavailable("未能读取份数"))
                )
                with self.assertRaisesRegex(Unavailable, "料理铺"):
                    home.cook("友爱团子", 1)
                home.fac.do.assert_not_called()

    def test_automatic_ranking_skips_a_disabled_dish_and_selects_the_enabled_one(self):
        home = Home(Mock())
        locked = Image.new("RGB", (2560, 1440), "#cccccc")
        ready = Image.new("RGB", (2560, 1440), "#333333")
        home.kitchen = Mock(return_value=locked)
        home.fac.ready.return_value = None
        home.fac.active.return_value = False
        home.cooking_candidates = Mock(return_value=[
            (locked, "普通友爱团子", 3), (ready, "普通幸运甜糕", 2)
        ])
        home.kitchen_quantity = Mock(side_effect=lambda name, stock: (
            locked if name == "普通友爱团子" else ready, 1
        ))
        home.ocr.fields.side_effect = lambda _, fields: (
            {"action": "开始生产"} if "action" in fields else {"value": "奇波饱腹值+6"}
        )
        home.fac.materials.return_value = [("金麦", (1, 1))]
        home.cook = Mock(return_value=1)
        self.assertEqual(home.cook_auto(["友爱团子", "幸运甜糕"], limit=1), 1)
        home.cook.assert_called_once_with("幸运甜糕", limit=1, deficit=None)

    def test_reopened_winner_cannot_start_when_its_final_control_is_disabled(self):
        home = Home(Mock())
        frame = Image.new("RGB", (2560, 1440), "#333333")
        name = "普通中份波波饼"
        home.recipe = Mock(return_value=(frame, name, 2))
        home.fac.active.return_value = False
        home.collect_ready_food = Mock(return_value=(frame, 2, False))
        home.fac.materials.return_value = [("金麦", (4, 1))]
        home.kitchen_quantity = Mock(side_effect=[(frame, 1), (frame, 1)])
        home.ocr.fields.side_effect = [
            {"value": "奇波饱腹值+6"}, {"action": "开始生产"}, {"action": "尚未解锁"}
        ]
        with self.assertRaisesRegex(Unavailable, "尚未解锁"):
            home.cook("中份波波饼", 4)
        home.fac.do.assert_not_called()

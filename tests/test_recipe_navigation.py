from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from merchant.facility import Facility, Unavailable
from merchant.navigation import Navigation, SceneUnavailable, recipe_depth
from merchant.ocr import OCR
from merchant.recipe_navigation import WorkshopRecipe, building_points
from merchant.vision import ROOT, Reader


class WorkshopRecipeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.reader = Reader(cls.ocr)

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def setUp(self):
        self.game = Mock()
        self.fac = Facility(self.game, self.reader, None)
        self.nav = Navigation(self.game, self.reader, self.fac)
        self.fac.nav = self.nav

    def frame(self, name):
        path = ROOT / "data/calibration" / Path(name + ".png")
        if not path.exists():
            self.skipTest(f"缺少该次实机截图 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def child_on_flat_list(self):
        child = self.frame("drum-recipe-1")
        parent = self.frame("drum-recipe-0")
        rail = (2280, 170, 2490, 1300)
        child.paste(parent.crop(rail), rail)
        return child

    def test_wood145_returns_to_original_drum_with_one_escape(self):
        parent = self.frame("soak-parent-after-wood145")
        child = self.frame("soak-wood145-queue")
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        self.assertEqual((saved.depth, recipe_depth(child)), (0, 2))
        self.assertEqual(self.fac.product(child), ("软木板", 0, 145))
        self.game.frame.side_effect = [child, child, parent]
        self.nav.go = Mock(side_effect=AssertionError("已退到父配方，不应访问建筑列表"))
        self.assertIs(saved.restore(), parent)
        self.assertEqual(self.fac.product(parent), ("森镜木鼓", 0, 1))
        self.game.hold.assert_called_once_with("ESC", 0.10)
        self.game.click.assert_not_called()
        self.game.scroll.assert_not_called()

    def test_navigation_can_leave_nested_production_before_exiting_parent(self):
        child = self.frame("soak-wood145-queue")
        parent = self.frame("soak-parent-after-wood145")
        orders = self.frame("orders")
        self.game.frame.side_effect = [child, parent, parent, orders, orders]
        self.assertIs(self.nav.go("orders"), orders)
        self.assertEqual(self.game.hold.call_count, 2)
        self.game.click.assert_not_called()

    def test_changed_product_at_same_visible_depth_needs_two_matching_frames(self):
        child = self.frame("forge")
        new = self.frame("soak-wood145-queue")
        self.assertEqual(recipe_depth(child), recipe_depth(new))
        self.game.frame.side_effect = [child, new, new]
        frame, scene = self.nav.leave_recipe(child, recipe_depth(child))
        self.assertIs(frame, new)
        self.assertEqual(scene, "production")
        self.assertEqual(self.game.frame.call_count, 3)
        self.game.hold.assert_called_once_with("ESC", 0.10)

    def test_unconfirmed_back_can_use_same_building_recipe_list(self):
        parent = self.frame("soak-parent-after-wood145")
        child = self.frame("soak-wood145-queue")
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        self.nav.leave_recipe = Mock(side_effect=SceneUnavailable("未退出"))
        self.nav.go = Mock(side_effect=AssertionError("本工坊里可选父配方"))
        self.game.frame.side_effect = [child, child, parent]
        self.assertIs(saved.restore(), parent)
        self.nav.leave_recipe.assert_called_once()
        self.game.click.assert_called_once()

    def test_same_workshop_reselects_parent_in_place(self):
        parent = self.frame("drum-recipe-0")
        child = self.child_on_flat_list()
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        self.assertEqual((saved.title, saved.tab), ("工作室", "商品"))
        self.assertTrue(saved.same_facility(self.frame("craft-live")))
        self.game.frame.side_effect = [child, parent]
        self.assertIs(saved.restore(), parent)
        [(args, _)] = self.game.click.call_args_list
        self.assertLess(abs(args[0] - 1466), 7)
        self.assertLess(abs(args[1] - 882), 7)
        self.game.scroll.assert_not_called()

    def test_two_column_forge_and_tannery_labels(self):
        for filename, name, title, point in [
            ("forge", "镜铁锭", "熔炼铺", (751, 718)),
            ("soak-craft-three-leather", "精鞣皮革", "制革铺", (1220, 338)),
        ]:
            with self.subTest(name=name):
                frame = self.frame(filename)
                saved = WorkshopRecipe.capture(self.fac, frame, name)
                self.assertEqual((saved.title, saved.tab), (title, None))
                xy = saved.visible_recipe(frame)
                self.assertLess(max(abs(x - y) for x, y in zip(xy, point)), 8)
                self.assertTrue(saved.same_facility(frame))
                self.game.frame.return_value = frame
                self.assertIs(saved.restore(), frame)
                self.game.click.assert_not_called()

    def test_returns_to_original_category_before_selecting_recipe(self):
        parent = self.frame("drum-recipe-0")
        child = self.child_on_flat_list()
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        different_tab = child.copy()
        for x, enabled in [(833, True), (1222, False)]:
            box = (x - 45, 205, x + 45, 309)
            tile = np.array(different_tab.crop(box), dtype=int)
            r, g, b = tile.transpose(2, 0, 1)
            if enabled:
                tile[(r > g) & (g > b) & (r < 179) & (r > 90)] = [227, 145, 58]
            else:
                tile[(r - g > 32) & (g - b > 38) & (r > 170)] = [155, 143, 125]
            different_tab.paste(Image.fromarray(tile.astype(np.uint8)), box)
        self.game.frame.side_effect = [different_tab, child, parent]
        self.assertIs(saved.restore(), parent)
        self.assertEqual(self.game.click.call_args_list[0].args, (1222, 250))
        self.assertEqual(self.game.click.call_count, 2)

    def test_offscreen_recipe_is_sought_after_current_view(self):
        parent = self.frame("drum-recipe-0")
        child = self.child_on_flat_list()
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        offscreen = child.copy()
        offscreen.paste((220, 214, 205), (687, 331, 1577, 1225))
        self.game.frame.side_effect = [offscreen, child, parent]
        self.assertIs(saved.restore(), parent)
        self.game.scroll.assert_called_once_with(1220, 803, 36)
        self.game.click.assert_called_once()

    def test_model_search_in_real_building_list(self):
        buildings = self.frame("buildings")
        stove = np.asarray(self.frame("kitchen").crop((350, 525, 426, 562)))
        [(x, y)] = building_points(buildings, stove)
        self.assertLess(abs(x - 1777), 10)
        self.assertLess(abs(y - 407), 10)
        for file, name in (("forge", "镜铁锭"), ("drum-recipe-0", "森镜木鼓")):
            saved = WorkshopRecipe.capture(self.fac, self.frame(file), name)
            self.assertEqual(building_points(buildings, saved.model), [])

    def test_field_to_buildings_requires_model_title_and_product(self):
        parent = self.frame("drum-recipe-0")
        child = self.frame("drum-recipe-1")
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        # The archived list shows other buildings. Insert the roof from the
        # live parent frame to exercise a positive list traversal separately.
        buildings = self.frame("buildings")
        buildings.paste(Image.fromarray(saved.model), (773, 697))
        self.nav.go = Mock(return_value=buildings)
        self.game.frame.side_effect = [self.frame("world"), buildings, child, parent]
        self.assertIs(saved.restore(), parent)
        self.nav.go.assert_called_once_with("buildings")
        building, recipe = (c.args for c in self.game.click.call_args_list)
        self.assertLess(max(abs(x - y) for x, y in zip(building, (814, 717))), 8)
        self.assertLess(abs(recipe[0] - 1466), 7)

    def test_matching_list_label_with_wrong_detail_stops_after_one_selection(self):
        parent = self.frame("drum-recipe-0")
        child = self.child_on_flat_list()
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        self.game.frame.return_value = child
        with self.assertRaisesRegex(Unavailable, "右侧产品名称"):
            saved.restore()
        self.game.click.assert_called_once()
        self.game.scroll.assert_not_called()

    def test_duplicate_visible_buildings_stop_before_selecting(self):
        parent = self.frame("drum-recipe-0")
        saved = WorkshopRecipe.capture(self.fac, parent, "森镜木鼓")
        buildings = self.frame("buildings")
        for xy in ((773, 697), (1230, 697)):
            buildings.paste(Image.fromarray(saved.model), xy)
        self.nav.go = Mock(return_value=buildings)
        self.game.frame.side_effect = [self.frame("world"), buildings]
        with self.assertRaisesRegex(Unavailable, "多个匹配"):
            saved.restore()
        self.game.click.assert_not_called()

    def test_capture_checks_product_before_saving(self):
        with self.assertRaisesRegex(Unavailable, "正在查看"):
            WorkshopRecipe.capture(self.fac, self.frame("drum-recipe-1"), "森镜木鼓")
        self.game.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()

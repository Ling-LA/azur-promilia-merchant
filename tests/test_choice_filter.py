import tkinter as tk
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import merchant_ui
from merchant.food_recipes import SHOP_ONLY_FOOD_RECIPES
from merchant.ui_materials import ChoiceField, split_names


class FilteredChoices(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def dialog(self, names, selected="", **kwargs):
        target = tk.StringVar(self.root, selected)
        field = ChoiceField(self.root, target, "选择", lambda: names, **kwargs)
        field.pack()
        field.choose.invoke()
        self.root.update()
        return target, field.dialog

    def test_bulk_actions_only_change_results_and_keep_order_across_queries(self):
        target, dialog = self.dialog(["月麻", "硬木", "红果", "软木"], "红果")
        dialog.search.insert(0, "木")
        self.assertEqual(dialog.visible, ["硬木", "软木"])
        self.assertFalse(dialog.options["红果"][1].winfo_manager())
        self.assertIn("匹配", dialog.all.cget("text"))
        self.assertIn("匹配", dialog.clear.cget("text"))
        dialog.all.invoke()
        self.assertEqual(dialog.selected, ["红果", "硬木", "软木"])
        self.assertIn("匹配 2 项", dialog.count.get())
        dialog.query.set("硬")
        dialog.clear.invoke()
        self.assertEqual(dialog.selected, ["红果", "软木"])
        dialog.query.set("")
        self.assertEqual(dialog.clear.cget("text"), "清空")
        dialog.apply.invoke()
        self.assertEqual(split_names(target.get()), ["红果", "软木"])

    def test_shop_annotations_can_be_searched_but_only_names_are_saved(self):
        target, dialog = self.dialog(
            ["清爽沙拉", "试验料理", "面包"],
            annotations={"试验料理": "料理铺"},
        )
        self.assertEqual(
            dialog.options["试验料理"][1].cget("text"), "试验料理（料理铺）"
        )
        dialog.query.set("料理铺")
        self.assertEqual(dialog.visible, ["试验料理"])
        dialog.all.invoke()
        dialog.apply.invoke()
        self.assertEqual(target.get(), "试验料理")

    def test_empty_results_keep_selection_and_explicit_custom_addition(self):
        target, dialog = self.dialog(["红果", "月麻"], "月麻")
        dialog.query.set(" 星石 ")
        self.assertEqual(dialog.visible, [])
        self.assertTrue(dialog.empty.winfo_manager())
        self.assertEqual(dialog.all.cget("state"), "disabled")
        dialog.clear.invoke()
        dialog.input.insert(0, "亮星石，旧木材")
        dialog.add_custom()
        self.assertEqual(dialog.visible, ["亮星石"])
        self.assertEqual(dialog.selected, ["月麻", "亮星石", "旧木材"])
        dialog.clear.invoke()
        dialog.apply.invoke()
        self.assertEqual(split_names(target.get()), ["月麻", "旧木材"])

    def test_keyboard_traversal_skips_hidden_checkboxes(self):
        _, dialog = self.dialog(["木甲", "红果", "木乙"])
        dialog.query.set("木")
        first = dialog.options["木甲"][1]
        last = dialog.options["木乙"][1]
        with patch.object(first, "focus_set") as focus:
            self.assertEqual(dialog.move_focus(None, 1), "break")
            focus.assert_called_once()
        with patch.object(last, "focus_set") as focus:
            dialog.move_focus("木甲", 1)
            focus.assert_called_once()
        dialog.query.set("不存在")
        self.assertEqual(dialog.move_focus(None, 1), "break")

    def test_home_page_marks_actual_shop_recipes_and_saves_plain_name(self):
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)

        with TemporaryDirectory() as temp:
            settings = Path(temp) / "policy.json"
            with patch.object(merchant_ui, "SETTINGS", settings):
                panel = merchant_ui.Panel(
                    self.root, jobs_dir=Path(temp) / "jobs", discover=False
                )
                panel.nav_buttons["home"].invoke()
                field = next(
                    w for w in descendants(panel.body) if isinstance(w, ChoiceField)
                )
                field.choose.invoke()
                dialog = field.dialog
                dialog.clear.invoke()
                dialog.query.set("料理铺")
                self.assertEqual(set(dialog.visible), set(SHOP_ONLY_FOOD_RECIPES))
                name = SHOP_ONLY_FOOD_RECIPES[0]
                dialog.options[name][1].invoke()
                dialog.apply.invoke()
                self.assertEqual(
                    json.loads(settings.read_text("utf-8"))["food_recipe"], name
                )

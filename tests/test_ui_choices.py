import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import patch
from uuid import uuid4

import merchant_ui
from merchant.food_recipes import KNOWN_FOOD_RECIPES, configured_recipes
from merchant.sale_categories import SALE_CATALOGUE, sale_category
from merchant.ui_materials import (
    CATALOGUE_MATERIALS,
    ChoiceField,
    material_choices,
    sale_choices,
    split_names,
)
from merchant_ui import task_arguments


class ChoiceSources(unittest.TestCase):
    def test_sale_catalogue_matches_all_exchange_names_and_reads_local_history_without_writes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "merchant.sqlite"
            names = sale_choices(path)
            self.assertFalse(path.exists())
            # Digest of the sorted localized names for every itemId with a positive
            # price in the CN 1.0.1 home_exchange_item table (independent of this code).
            self.assertEqual(len(names), 404)
            self.assertEqual(
                hashlib.sha256("\n".join(names).encode()).hexdigest(),
                "b909ffaed75b3c495f7104cd41ddcb9225495216cbd40f999ea6d5bb3c7c52a6",
            )
            for name, group in (
                ("臻品蜂蜜松饼", "sell_dishes"), ("臻品金麦奶早餐", "sell_dishes"),
                ("白银", "sell_minerals"), ("空铁锭", "sell_minerals"),
                ("云棉布", "sell_raw_materials"), ("旋转小马音乐盒", "sell_crafts"),
            ):
                self.assertEqual(SALE_CATALOGUE[name], group)
                self.assertEqual(sale_category(name), group)
            db = sqlite3.connect(path)
            with db:
                db.execute("CREATE TABLE quotes(name TEXT, price INTEGER, qty INTEGER)")
                db.executemany("INSERT INTO quotes VALUES(?, ?, ?)", [
                    ("兽肉", 2, 0), ("白银", 4, 0), ("品派派", 41, 12), ("泞石", 0, 0),
                ])
            db.close()
            before = path.read_bytes()
            self.assertEqual(set(sale_choices(path)) - set(names), {"兽肉"})
            self.assertEqual(path.read_bytes(), before)

    @unittest.skipUnless(sys.platform == "win32", "Windows 原生桌面回放")
    def test_click_and_keyboard_open_choose_accept_and_cancel(self):
        # A mapped window is required for Tk key events. Use another desktop
        # in a child process so neither the mouse nor focus affects the user.
        import win32api
        import win32con
        import win32event
        import win32gui
        import win32process
        import win32service

        expected = os.environ.get("MERCHANT_PRIVATE_CHOICE_TEST")
        if not expected:
            # COM can create a hidden window as merchant_ui is imported.
            # Attach the child before any imports can bind its initial thread.
            expected = "choice-" + uuid4().hex
            desktop = win32service.CreateDesktop(expected, 0, 0x000F01FF, None)
            try:
                startup = win32process.STARTUPINFO()
                startup.lpDesktop = expected
                case = f"tests.test_ui_choices.{type(self).__name__}.{self._testMethodName}"
                with TemporaryDirectory() as temp:
                    log = Path(temp) / "result.txt"
                    command = subprocess.list2cmdline([
                        sys.executable, "-c",
                        "import sys,unittest; sys.stderr=open(sys.argv.pop(1),'w',encoding='utf-8'); unittest.main(module=None)",
                        str(log), case,
                    ])
                    proc, thread, _, _ = win32process.CreateProcess(
                        sys.executable, command, None, None, False, subprocess.CREATE_NO_WINDOW,
                        {**os.environ, "MERCHANT_PRIVATE_CHOICE_TEST": expected},
                        str(Path(__file__).resolve().parents[1]), startup,
                    )
                    thread.Close()
                    try:
                        if win32event.WaitForSingleObject(proc, 15000) != win32event.WAIT_OBJECT_0:
                            win32api.TerminateProcess(proc, 1)
                            win32event.WaitForSingleObject(proc, 5000)
                            self.fail("私有桌面的选择器测试超时")
                        self.assertEqual(win32process.GetExitCodeProcess(proc), 0, log.read_text(encoding="utf-8"))
                    finally:
                        proc.Close()
            finally:
                desktop.CloseDesktop()
            return
        actual = win32service.GetThreadDesktop(win32api.GetCurrentThreadId())
        self.assertEqual(win32service.GetUserObjectInformation(actual, win32service.UOI_NAME), expected)
        root = tk.Tk()
        self.addCleanup(root.destroy)
        target = tk.StringVar(root, "旧材料")
        field = ChoiceField(root, target, "目标材料", lambda: ("月麻", "红果"))
        field.pack()
        root.update()
        field.preview.focus_force()
        root.update()

        def click(widget):
            widget.event_generate("<Enter>", x=8, y=8)
            widget.event_generate("<ButtonPress-1>", x=8, y=8)
            widget.event_generate("<ButtonRelease-1>", x=8, y=8)
            root.update()

        click(field.preview)
        dialog = field.dialog
        current = dialog.options["旧材料"][1]
        self.assertIs(root.focus_get(), current)
        current.event_generate("<KeyPress-Down>")
        root.update()
        flax = dialog.options["月麻"][1]
        self.assertIs(root.focus_get(), flax)
        flax.event_generate("<KeyPress-space>")
        root.update()
        flax.event_generate("<KeyPress-Return>")
        root.update()
        self.assertFalse(dialog.winfo_exists())
        self.assertEqual(split_names(target.get()), ["旧材料", "月麻"])
        field.preview.focus_force()
        root.update()
        field.preview.event_generate("<KeyPress-Return>")
        root.update()
        dialog = field.dialog
        click(dialog.options["红果"][1])
        self.assertEqual(dialog.selected, ["旧材料", "月麻", "红果"])
        dialog.apply.focus_force()
        root.update()
        dialog.apply.event_generate("<KeyPress-Return>")
        root.update()
        self.assertEqual(split_names(target.get()), ["旧材料", "月麻", "红果"])
        click(field.preview)
        dialog = field.dialog
        click(dialog.options["红果"][1])
        self.assertEqual(dialog.selected, ["旧材料", "月麻"])
        dialog.focus_force()
        root.update()
        dialog.event_generate("<Escape>")
        root.update()
        self.assertFalse(dialog.winfo_exists())
        self.assertEqual(split_names(target.get()), ["旧材料", "月麻", "红果"])

        goods = tk.StringVar(root, "月麻，硬木")
        sale = ChoiceField(root, goods, "仅售商品", lambda: ("月麻", "硬木", "白银"), editable=True)
        sale.pack(fill="x")
        entry = sale.preview
        entry.configure(width=25)
        root.update()
        click(entry)
        self.assertIsNone(sale.dialog)
        self.assertIs(root.focus_get(), entry)
        x, y, _, height = entry.tk.call(entry._w, "bbox", 3)
        entry.event_generate("<ButtonPress-1>", x=x + 1, y=y + height // 2, time=10000)
        entry.event_generate("<ButtonRelease-1>", x=x + 1, y=y + height // 2, time=10010)
        self.assertEqual(entry.index("insert"), 3)
        entry.event_generate("<KeyPress-a>")
        root.update()
        self.assertEqual(entry.get(), "月麻，a硬木")
        win32gui.SendMessage(entry.winfo_id(), win32con.WM_CHAR, ord("铜"), 1)
        root.update()
        self.assertEqual(goods.get(), "月麻，a铜硬木")
        # Exercise the normal Tk paste binding without replacing the user's Windows clipboard.
        root.tk.call("rename", "::tk::GetSelection", "::tk::OriginalGetSelection")
        try:
            root.tk.call("proc", "::tk::GetSelection", "w selection", "return 白银，")
            entry.event_generate("<<Paste>>")
            root.update()
        finally:
            root.tk.call("rename", "::tk::GetSelection", "")
            root.tk.call("rename", "::tk::OriginalGetSelection", "::tk::GetSelection")
        self.assertEqual(goods.get(), "月麻，a铜白银，硬木")
        sale.choose.invoke()
        self.assertEqual(sale.dialog.selected, ["月麻", "a铜白银", "硬木"])
        sale.dialog.options["白银"][1].invoke()
        sale.dialog.destroy()
        self.assertEqual(entry.get(), "月麻，a铜白银，硬木")
        sale.choose.invoke()
        sale.dialog.clear.invoke()
        sale.dialog.apply.invoke()
        self.assertEqual(entry.get(), "")

    def test_local_history_only_adds_verified_field_targets_without_creating_a_database(
        self,
    ):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "merchant.sqlite"
            self.assertEqual(material_choices(path), CATALOGUE_MATERIALS)
            self.assertFalse(path.exists())
            with sqlite3.connect(path) as db:
                db.execute(
                    "CREATE TABLE actions (kind TEXT, status TEXT, payload TEXT)"
                )
                db.executemany(
                    "INSERT INTO actions VALUES(?,?,?)",
                    [
                        (kind, status, json.dumps({"item": item}))
                        for kind, status, item in (
                            ("field_gather", "verified", "图鉴新材料"),
                            ("field_gather", "verified", "月麻"),
                            ("field_gather", "pending", "未确认"),
                            ("craft", "verified", "工坊成品"),
                        )
                    ],
                )
            db.close()
            self.assertEqual(
                material_choices(path), (*CATALOGUE_MATERIALS, "图鉴新材料")
            )


class ChoiceDialogs(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def field(self, text, choices=CATALOGUE_MATERIALS, **kwargs):
        var = tk.StringVar(self.root, text)
        picker = ChoiceField(self.root, var, "选择", lambda: choices, **kwargs)
        picker.pack()
        self.assertTrue(picker.preview.bind("<Button-1>"))
        picker.choose.invoke()
        self.root.update()
        return var, picker, picker.dialog

    def test_picker_preserves_target_order_and_supports_one_click_and_custom_names(
        self,
    ):
        target, field, dialog = self.field("旧目标,月麻，旧目标")
        self.assertEqual(dialog.selected, ["旧目标", "月麻"])
        dialog.options["红果"][1].invoke()
        dialog.input.insert(0, "新增材料，红果")
        dialog.apply.invoke()
        names = ["旧目标", "月麻", "红果", "新增材料"]
        self.assertEqual(split_names(target.get()), names)
        cfg = dict(gather_targets=target.get(), gather_flight=True, gather_nodes=2, auto_field_supply=False)
        self.assertEqual(
            task_arguments("gather", cfg, slot=1, need=1, count=1),
            [
                "gather",
                names[0],
                "--count",
                "2",
                "--next",
                names[1],
                "--next",
                names[2],
                "--next",
                names[3],
            ],
        )
        self.assertEqual(task_arguments("watch", cfg, slot=1, need=1, count=1), ["watch"])
        field.choose.invoke()
        dialog = field.dialog
        dialog.clear.invoke()
        dialog.all.invoke()
        self.assertEqual(
            set(dialog.selected), set(CATALOGUE_MATERIALS) | {"旧目标", "新增材料"}
        )
        dialog.clear.invoke()
        dialog.destroy()
        self.assertEqual(split_names(target.get()), names)
        field.choose.invoke()
        field.dialog.clear.invoke()
        field.dialog.apply.invoke()
        self.assertEqual(target.get(), "")

    def test_recipe_mode_decides_whether_empty_selection_is_accepted(self):
        automatic = tk.BooleanVar(self.root, False)
        target, _, dialog = self.field(
            "旧版食谱",
            KNOWN_FOOD_RECIPES,
            require_selection=lambda: not automatic.get(),
        )
        dialog.clear.invoke()
        dialog.apply.invoke()
        self.assertTrue(dialog.winfo_exists())
        self.assertIn("请至少选择", dialog.message.get())
        self.assertEqual(target.get(), "旧版食谱")
        automatic.set(True)
        dialog.apply.invoke()
        self.assertEqual(
            configured_recipes({"food_recipe": target.get(), "food_auto_select": True}),
            [],
        )

    def test_keyboard_traversal_reveals_items_below_first_page(self):
        _, _, dialog = self.field("月麻")
        dialog.update_idletasks()
        names = list(dialog.options)
        self.assertIn("<Key-Down>", dialog.options[names[0]][1].bind())
        self.assertTrue(dialog.bind_class("Checkbutton", "<space>"))
        dialog.reveal(dialog.options[names[-1]][1])
        self.assertGreater(dialog.canvas.yview()[0], 0)

    def test_dashboard_dialogs_save_immediately_and_start_the_selected_materials(self):
        def picker(parent):
            for child in parent.winfo_children():
                if isinstance(child, ChoiceField):
                    return child
                found = picker(child)
                if found:
                    return found
            return None

        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            with (
                patch.object(merchant_ui, "SETTINGS", path),
                patch.object(merchant_ui, "spawn_worker") as spawn,
            ):
                panel = merchant_ui.Panel(
                    self.root, jobs_dir=path.parent / "jobs", discover=False
                )
                self.root.after_cancel(panel.timer)
                panel.timer = None
                panel.minimize.set(False)
                panel.nav_buttons["home"].invoke()
                recipe = picker(panel.body)
                recipe.choose.invoke()
                recipe.dialog.clear.invoke()
                for name in ("清爽沙拉", "惊奇爆谷"):
                    recipe.dialog.options[name][1].invoke()
                recipe.dialog.apply.invoke()
                self.assertEqual(
                    configured_recipes(json.loads(path.read_text("utf-8"))),
                    ["清爽沙拉", "惊奇爆谷"],
                )
                panel.nav_buttons["market"].invoke()
                goods = picker(panel.body)
                self.assertEqual(str(goods.preview.cget("state")), "normal")
                goods.preview.insert(0, "带空格 ")
                goods.preview.insert("end", "名称")
                self.assertEqual(json.loads(path.read_text("utf-8"))["sale_only"], "带空格 名称")
                goods.preview.delete(0, "end")
                goods.preview.insert(0, "旧版手输商品")
                self.assertEqual(json.loads(path.read_text("utf-8"))["sale_only"], "旧版手输商品")
                goods.choose.invoke()
                dialog = goods.dialog
                self.assertEqual(dialog.selected, ["旧版手输商品"])
                dialog.query.set("空铁")
                self.assertIn("空铁锭", dialog.visible)
                self.assertNotIn("软木", dialog.visible)
                dialog.options["空铁锭"][1].invoke()
                dialog.query.set("蜂蜜松饼")
                dialog.options["卓越蜂蜜松饼"][1].invoke()
                dialog.input.insert(0, "自定义新品，空铁锭")
                dialog.apply.invoke()
                saved = json.loads(path.read_text("utf-8"))["sale_only"]
                self.assertEqual(goods.preview.get(), saved)
                self.assertEqual(split_names(saved), ["旧版手输商品", "空铁锭", "卓越蜂蜜松饼", "自定义新品"])
                self.assertEqual(task_arguments("sell", {"sale_only": saved}, slot=1, need=1, count=1),
                                 ["sell", "--only", saved])
                goods.choose.invoke()
                goods.dialog.options["旧版手输商品"][1].invoke()
                goods.dialog.destroy()
                self.assertEqual(panel.only.get(), saved)
                self.assertEqual(json.loads(path.read_text("utf-8"))["sale_only"], saved)
                goods.choose.invoke()
                goods.dialog.options["旧版手输商品"][1].invoke()
                goods.dialog.apply.invoke()
                self.assertEqual(split_names(json.loads(path.read_text("utf-8"))["sale_only"]),
                                 ["空铁锭", "卓越蜂蜜松饼", "自定义新品"])
                goods.choose.invoke()
                goods.dialog.clear.invoke()
                goods.dialog.apply.invoke()
                self.assertEqual(goods.preview.get(), "")
                self.assertEqual(json.loads(path.read_text("utf-8"))["sale_only"], "")
                panel.nav_buttons["field"].invoke()
                field = picker(panel.body)
                field.choose.invoke()
                field.dialog.clear.invoke()
                for name in ("红果", "硬木"):
                    field.dialog.options[name][1].invoke()
                field.dialog.apply.invoke()
                self.assertEqual(
                    split_names(json.loads(path.read_text("utf-8"))["gather_targets"]),
                    ["红果", "硬木"],
                )
                panel.start("gather")
                spawn.assert_called_once_with(panel.folder, elevated=True)
                args = json.loads((panel.folder / "args.json").read_text("utf-8"))
                self.assertEqual(args[:2], ["gather", "红果"])
                self.assertEqual(args[-2:], ["--next", "硬木"])

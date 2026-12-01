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
from merchant.ui_materials import (
    CATALOGUE_MATERIALS,
    ChoiceField,
    material_choices,
    split_names,
)
from merchant_ui import task_arguments


class ChoiceSources(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows 原生桌面回放")
    def test_click_and_keyboard_open_choose_accept_and_cancel(self):
        # A mapped window is required for Tk key events. Use another desktop
        # in a child process so neither the mouse nor focus affects the user.
        if "MERCHANT_PRIVATE_CHOICE_TEST" not in os.environ:
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    f"tests.test_ui_choices.{type(self).__name__}.{self._testMethodName}",
                ],
                env={**os.environ, "MERCHANT_PRIVATE_CHOICE_TEST": "1"},
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            return
        import ctypes as ct

        user = ct.WinDLL("user32", use_last_error=True)
        user.CreateDesktopW.argtypes = (
            ct.c_wchar_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_void_p,
        )
        user.CreateDesktopW.restype = ct.c_void_p
        user.SetThreadDesktop.argtypes = (ct.c_void_p,)
        desktop = user.CreateDesktopW(
            "choice-" + uuid4().hex, None, None, 0, 0x10000000, None
        )
        if not desktop or not user.SetThreadDesktop(desktop):
            raise ct.WinError(ct.get_last_error())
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
        cfg = dict(gather_targets=target.get(), gather_flight=True, gather_nodes=2)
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

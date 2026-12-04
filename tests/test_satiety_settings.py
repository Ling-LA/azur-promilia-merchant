from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import call, patch

import merchant_tool
import merchant_ui
from merchant import strategy


class SatietySettingsTests(unittest.TestCase):
    def test_feed_and_manual_cook_keep_their_distinct_arguments(self):
        cfg = dict(
            strategy.policy({}),
            food_target_satiety=6250,
            food_recipe="惊奇爆谷",
            food_batch=7,
        )
        with ExitStack() as mocks:
            for name in ("Ledger", "Game", "OCR", "Reader", "Runner", "show"):
                mocks.enter_context(patch.object(merchant_tool, name))
            mocks.enter_context(patch.object(merchant_tool, "policy", return_value=cfg))
            home = mocks.enter_context(patch.object(merchant_tool, "Home")).return_value
            merchant_tool.main(["cook"])
            merchant_tool.main(["cook", "--recipe", "玉米煎饼", "--count", "2"])
            merchant_tool.main(["feed"])
            merchant_tool.main(["kitchen-day"])
            home.cook_configured.assert_called_once_with(cfg, limit=7)
            home.cook.assert_called_once_with("玉米煎饼", 2)
            self.assertEqual(
                home.maintain.call_args_list,
                [call(cfg, cook_if_needed=False), call(cfg)],
            )

    def test_hidden_panel_saves_reopens_and_preserves_manual_count(self):
        old = strategy.policy()
        old.pop("food_target_satiety")
        old.update(food_target_percent=75, food_batch=7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            with (
                patch.object(strategy, "ROOT", path.parent),
                patch.object(merchant_ui, "SETTINGS", path),
                patch.object(merchant_ui.messagebox, "showerror") as error,
            ):
                root = tk.Tk()
                root.withdraw()
                try:
                    panel = merchant_ui.Panel(root)
                    self.assertFalse(root.winfo_ismapped())
                    self.assertEqual(panel.vars["food_target_satiety"].get(), "4000")
                    panel.vars["food_target_satiety"].set("6250")
                    panel.save()
                    error.assert_not_called()
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(saved["food_target_satiety"], 6250)
                    self.assertNotIn("food_target_percent", saved)
                    self.assertEqual(saved["food_batch"], 7)
                finally:
                    root.destroy()

                root = tk.Tk()
                root.withdraw()
                try:
                    panel = merchant_ui.Panel(root)
                    self.assertEqual(panel.vars["food_target_satiety"].get(), "6250")
                    self.assertEqual(panel.vars["food_batch"].get(), "7")
                    panel.vars["food_target_satiety"].set("999")
                    panel.save()
                    self.assertIn("未保存", panel.status.get())
                    self.assertIn("1000", panel.status.get())
                    error.assert_not_called()
                    self.assertEqual(strategy.food_target(), 6250)
                    self.assertFalse(root.winfo_ismapped())
                finally:
                    root.destroy()

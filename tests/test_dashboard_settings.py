from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import merchant_tool
import merchant_ui
from merchant import strategy


class DashboardSettings(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.path = self.base / "policy.json"
        self.enterContext(patch.object(strategy, "ROOT", self.base))
        self.enterContext(patch.object(merchant_ui, "ROOT", self.base))
        self.enterContext(patch.object(merchant_ui, "SETTINGS", self.path))

    def write(self, data):
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def panel(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        panel = merchant_ui.Panel(root, jobs_dir=self.base / "jobs", discover=False)
        root.after_cancel(panel.timer)
        panel.timer = None
        return panel

    def test_missing_blank_empty_and_legacy_settings_share_cli_and_gui_defaults(self):
        for raw in (None, b"", b"\xef\xbb\xbf \t\n", b"{}"):
            with self.subTest(raw=raw):
                if raw is not None:
                    self.path.write_bytes(raw)
                ui = merchant_ui.Panel.read_settings()
                cli = strategy.policy()
                for key, expected in (
                    ("high_order_reward", 100000),
                    ("daily_refresh_limit", 6),
                    ("minimum_rise_percent", 30),
                    ("minimum_stack_income", 500),
                    ("history_days", 14),
                    ("keep_stock", {}),
                    ("sell_while_orders_pending", []),
                    ("maximum_actions_per_run", 100),
                    ("day_starts_at_hour", 4),
                    ("production_wait_seconds", 15),
                    ("food_target_satiety", 4000),
                    ("daily_sell", True),
                    ("sell_crafts", True),
                    ("sell_raw_materials", False),
                    ("sell_minerals", False),
                    ("sell_golden_crops", True),
                    ("sell_dishes", True),
                    ("food_auto_select", True),
                    ("gather_avoid_obstacles", True),
                    ("gather_auto_battle", True),
                ):
                    self.assertEqual((ui[key], cli[key]), (expected, expected))
                if raw is None:
                    self.assertFalse(self.path.exists())
                else:
                    self.assertEqual(self.path.read_bytes(), raw)
        self.write(
            {
                "daily_dispatch": False,
                "food_target_percent": 80,
                "food_recipe": "旧食谱",
                "keep_stock": {"盐": 2},
            }
        )
        cfg = merchant_ui.Panel.read_settings()
        self.assertFalse(cfg["daily_labor_dispatch"])
        self.assertFalse(cfg["daily_ranch_dispatch"])
        self.assertFalse(cfg["food_auto_select"])
        self.assertEqual(
            (cfg["food_recipe"], cfg["food_target_satiety"], cfg["keep_stock"]),
            ("旧食谱", 4000, {"盐": 2}),
        )

    def test_obstacle_switch_persists_when_disabled(self):
        panel = self.panel()
        panel.avoid_obstacles.set(False)
        self.assertFalse(strategy.policy()["gather_avoid_obstacles"])
        self.assertFalse(self.panel().avoid_obstacles.get())

    def test_legacy_launch_flag_is_removed_and_entry_picker_preserves_official_fallback(self):
        old_link = "C:/游戏/旧入口.lnk"
        self.write({"game_entry": old_link, "direct_game_launch": False})
        self.assertNotIn("direct_game_launch", merchant_ui.Panel.read_settings())
        panel = object.__new__(merchant_ui.Panel)
        panel.root, panel.status = Mock(), Mock()
        client, replacement = self.base / "AzurPromilia.exe", self.base / "launcher.exe"
        with patch("merchant.game_launch.choose_entry", side_effect=[client, replacement]):
            self.assertEqual(panel.choose_game_entry(), client)
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["game_entry"], old_link)
            self.assertEqual(saved["game_client"], str(client))
            self.assertNotIn("direct_game_launch", saved)
            self.assertEqual(panel.choose_game_entry(), replacement)
            saved = strategy.policy()
            self.assertEqual(saved["game_entry"], str(replacement))
            self.assertNotIn("game_client", saved)

    def test_start_button_resolves_a_newly_selected_shortcut_to_its_client(self):
        panel = object.__new__(merchant_ui.Panel)
        panel.root, panel.status, panel.launch_button = Mock(), Mock(), Mock()
        link, client = self.base / "游戏.lnk", self.base / "AzurPromilia.exe"
        link.touch()
        client.touch()
        self.write({"direct_game_launch": False})
        with (patch("merchant.game_launch.game_open", return_value=False),
              patch("merchant.game_launch._install_roots", return_value=[]),
              patch("merchant.game_launch.official_entry", return_value=None),
              patch("merchant.game_launch.choose_entry", return_value=link),
              patch("merchant.game_launch._shortcut_target", return_value=client),
              patch("merchant.game_login.launch_from_panel", return_value="已确认游戏客户端画面") as launch,
              patch.object(merchant_ui, "Thread", side_effect=lambda target, daemon: SimpleNamespace(start=target))):
            panel.launch_game()
        entry, cfg, _ = launch.call_args.args
        self.assertEqual(entry, client)
        self.assertEqual(cfg["game_entry"], str(link))
        self.assertNotIn("direct_game_launch", cfg)

    def test_battle_switch_persists_independently_from_avoidance(self):
        panel = self.panel()
        panel.auto_battle.set(False)
        self.assertFalse(strategy.policy()["gather_auto_battle"])
        reopened = self.panel()
        self.assertFalse(reopened.auto_battle.get())
        self.assertTrue(reopened.avoid_obstacles.get())

    def test_sale_category_switches_save_individually_and_can_all_be_disabled(self):
        panel = self.panel()
        panel.select_page("market")
        panel.sale_categories["sell_crafts"].set(False)
        panel.sale_categories["sell_raw_materials"].set(True)
        loaded = self.panel()
        self.assertFalse(loaded.sale_categories["sell_crafts"].get())
        self.assertTrue(loaded.sale_categories["sell_raw_materials"].get())
        self.assertFalse(loaded.sale_categories["sell_minerals"].get())
        self.assertTrue(loaded.sale_categories["sell_golden_crops"].get())
        self.assertTrue(loaded.sale_categories["sell_dishes"].get())
        for flag in panel.sale_categories.values():
            flag.set(False)
        saved = strategy.policy()
        self.assertFalse(any(saved[key] for key in panel.sale_categories))

    def test_invalid_nonempty_settings_are_reported_and_preserved(self):
        for raw in (
            "{broken",
            "null",
            "[]",
            '{"high_order_reward": 0}',
            '{"daily_sell": "false"}',
        ):
            self.path.write_text(raw, encoding="utf-8")
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                merchant_ui.Panel.read_settings()
            self.assertEqual(self.path.read_text(encoding="utf-8"), raw)

    def test_other_window_sale_limit_and_daily_switch_survive_pending_input_and_start(
        self,
    ):
        self.write({"ui_minimize_on_start": False})
        a, b = self.panel(), self.panel()
        self.enterContext(
            patch.object(merchant_ui, "spawn_worker")
        ).return_value.poll.return_value = None
        a.count.set("7")
        b.only.set("镜铁矿")
        b.switches["daily_sell"].set(False)
        a.on_settings_focus(SimpleNamespace(widget=a.root))
        self.assertEqual((a.only.get(), a.count.get()), ("镜铁矿", "7"))
        # A second edit lands after the old window received focus, before Start.
        b.only.set("红果")
        b.save()
        a.nav_buttons["market"].invoke()
        sell = next(button for button in a.actions if button["text"] == "按条件出售")
        sell.invoke()
        args = json.loads((a.folder / "args.json").read_text("utf-8"))
        self.assertEqual(args, ["sell", "--only", "红果"])
        self.assertEqual((a.only.get(), a.count.get()), ("红果", "7"))
        a.proc.poll.return_value = 0
        a.poll()
        a.once.invoke()
        snapshot = json.loads((a.folder / "policy.json").read_text("utf-8"))
        self.assertFalse(snapshot["daily_sell"])
        self.assertEqual(snapshot["sale_only"], "红果")
        self.assertEqual(snapshot["gather_nodes"], 7)
        self.assertEqual(json.loads(self.path.read_text("utf-8")), snapshot)

    def test_concurrent_nonoverlapping_edits_hold_one_lock_through_atomic_replace(self):
        # Tk widgets belong to the UI thread. Use immutable field values in the
        # two writer threads and exercise the real save, validation and replacement.
        def writer(key, value):
            panel = object.__new__(merchant_ui.Panel)
            panel.dirty, panel.save_timer = {key}, None
            panel.settings_vars, panel.vars = {key: Mock()}, {}
            panel.settings_vars[key].get.return_value = value
            panel.status, panel.sync_settings = Mock(), Mock()
            return panel

        first = writer("daily_food", False)
        second = writer("sale_only", "红果")
        reading, release, competing, finished_read = (Event() for _ in range(4))
        original = merchant_ui.Panel.read_settings

        def read_first():
            cfg = original()
            reading.set()
            if not release.wait(3):
                raise TimeoutError("测试等待写入超时")
            return cfg

        def read_second():
            finished_read.set()
            return original()

        def compete():
            competing.set()
            second.save()

        first.read_settings, second.read_settings = read_first, read_second
        ta, tb = Thread(target=first.save), Thread(target=compete)
        ta.start()
        try:
            self.assertTrue(reading.wait(3))
            tb.start()
            self.assertTrue(competing.wait(3))
            self.assertFalse(finished_read.wait(0.08))
        finally:
            release.set()
            ta.join(4)
            if tb.ident is not None:
                tb.join(4)
        self.assertTrue(finished_read.is_set())
        stored = json.loads(self.path.read_text("utf-8"))
        self.assertFalse(stored["daily_food"])
        self.assertEqual(stored["sale_only"], "红果")

    def test_worker_snapshot_legacy_job_cli_and_watcher_live_food_target(self):
        folder = self.base / "test-job"
        folder.mkdir()
        (folder / "args.json").write_text('["watch"]', encoding="utf-8")
        snapshot = folder / "policy.json"
        snapshot.write_text(
            '{"daily_sell": false, "food_target_satiety": 2000}', encoding="utf-8"
        )
        self.write({"daily_sell": True, "food_target_satiety": 6000})
        runs = []

        def daily(game, reader, db, cfg, watch, *, read_food_target=None):
            runs.append(
                (
                    watch,
                    cfg["daily_sell"],
                    cfg["food_target_satiety"],
                    read_food_target() if read_food_target else None,
                )
            )

        with ExitStack() as mocks:
            for name in ("Ledger", "Game", "OCR", "Reader"):
                mocks.enter_context(patch.object(merchant_tool, name))
            mocks.enter_context(
                patch.object(
                    merchant_tool, "keep_system_awake", side_effect=nullcontext
                )
            )
            mocks.enter_context(
                patch.object(merchant_tool, "run_daily", side_effect=daily)
            )
            previous_stop_file = os.environ.get("MERCHANT_STOP_FILE")
            if previous_stop_file is None:
                mocks.callback(os.environ.pop, "MERCHANT_STOP_FILE", None)
            else:
                mocks.callback(os.environ.__setitem__, "MERCHANT_STOP_FILE", previous_stop_file)
            self.assertEqual(merchant_ui.worker(folder), 0)
            snapshot.unlink()
            self.assertEqual(merchant_ui.worker(folder), 0)
            self.write({"daily_sell": False, "food_target_satiety": 7000})
            merchant_tool.main(["run"])
        self.assertEqual(
            runs,
            [
                (True, False, 2000, 6000),
                (True, True, 6000, 6000),
                (False, False, 7000, None),
            ],
        )

    def test_window_and_log_distinguish_user_stop_from_a_failed_sale_receipt(self):
        self.write({"ui_minimize_on_start": False})
        panel = self.panel()
        worker = self.enterContext(
            patch.object(merchant_ui, "spawn_worker")
        ).return_value
        for reason, badge, state in [
            ("F8 已停止运行", "已停止", "停止"),
            ("收款回执不符，请用户核对余额", "已失败", "失败"),
        ]:
            worker.poll.return_value = None
            panel.start("sell")
            (panel.folder / "log.txt").write_text(
                f"[12:32:01] 任务停止 · {reason}\n", encoding="utf-8"
            )
            panel.poll()
            self.assertEqual(panel.badge.get(), badge)
            worker.poll.return_value = 1
            panel.poll()
            self.assertFalse(panel.busy)
            self.assertEqual((panel.stage.get(), panel.badge.get()), (badge, badge))
            self.assertIn(reason, panel.task_detail.get())
            self.assertIn(f"【{state}】", panel.log.get("1.0", "end"))

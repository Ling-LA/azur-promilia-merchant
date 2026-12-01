import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import merchant_ui
from merchant.ui_dashboard import OPTIONS, PAGES, PAGE_OPTIONS
from merchant.ui_widgets import Switch


class DashboardTests(unittest.TestCase):
    """A real Tk layout embedded in a withdrawn host never displays or takes focus."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.jobs = base / "jobs"
        self.enterContext(patch.object(merchant_ui, "SETTINGS", base / "policy.json"))
        self.spawn = self.enterContext(patch.object(merchant_ui, "spawn_worker"))
        self.worker = self.spawn.return_value
        self.worker.poll.return_value = None
        self.find = self.enterContext(patch.object(merchant_ui, "find_active_job"))
        self.alive = self.enterContext(patch.object(merchant_ui, "job_is_active"))
        try:
            self.host = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk 图形环境不可用：{exc}")
        self.host.withdraw()
        self.addCleanup(self.host.destroy)
        self.surface = tk.Frame(self.host, container=True)
        self.surface.place(x=0, y=0, width=1170, height=780)
        self.host.update_idletasks()
        self.root = tk.Tk(use=str(self.surface.winfo_id()))
        self.addCleanup(self.root.destroy)
        self.panel = merchant_ui.Panel(self.root, jobs_dir=self.jobs, discover=False)
        self.root.after_cancel(self.panel.timer)
        self.panel.timer = None
        self.panel.minimize.set(False)
        self.layout()

    def layout(self):
        # Embedded native windows deliver Configure events between interpreters.
        self.host.update()
        self.root.update()

    def test_independent_dispatch_switches_persist_and_rebuild_legacy_master(self):
        s = self.panel.switches
        s["daily_labor_dispatch"].set(False)
        s["daily_ranch_dispatch"].set(False)
        stored = json.loads(merchant_ui.SETTINGS.read_text(encoding="utf-8"))
        self.assertFalse(stored["daily_dispatch"])
        s["daily_ranch_dispatch"].set(True)
        stored = json.loads(merchant_ui.SETTINGS.read_text(encoding="utf-8"))
        self.assertTrue(stored["daily_dispatch"])
        self.assertFalse(stored["daily_labor_dispatch"])
        self.assertTrue(stored["daily_ranch_dispatch"])

    def test_numeric_input_debounces_and_an_invalid_value_does_not_block_other_switches(
        self,
    ):
        def saved():
            return json.loads(merchant_ui.SETTINGS.read_text(encoding="utf-8"))

        value = self.panel.vars["minimum_rise_percent"]
        initial = int(value.get())
        final = 41 if initial != 41 else 42
        with patch.object(self.panel, "persist", wraps=self.panel.persist) as persist:
            value.set("")
            value.set("4")
            value.set(str(final))
            persist.assert_not_called()
            self.assertEqual(saved()["minimum_rise_percent"], initial)
            deadline = time.monotonic() + 3
            while self.panel.save_timer is not None and time.monotonic() < deadline:
                self.root.update()
                time.sleep(0.01)
            persist.assert_called_once()
            self.assertEqual(saved()["minimum_rise_percent"], final)
        value.set("无法识别")
        toggle = self.panel.switches["daily_food"]
        toggle.set(not toggle.get())
        self.assertEqual(saved()["minimum_rise_percent"], final)
        self.assertEqual(saved()["daily_food"], toggle.get())
        self.assertIn("未保存", self.panel.status.get())
        self.assertEqual(self.panel.dirty, {"minimum_rise_percent"})

    def test_window_close_flushes_in_progress_number_before_destroying_the_window(self):
        self.panel.count.set("37")
        self.assertIsNotNone(self.panel.save_timer)
        at_close = []

        def observe_destroy():
            at_close.append(
                json.loads(merchant_ui.SETTINGS.read_text(encoding="utf-8"))
            )

        with patch.object(self.root, "destroy", side_effect=observe_destroy) as destroy:
            self.panel.close()
        destroy.assert_called_once()
        self.assertEqual(at_close[0]["gather_nodes"], 37)
        self.assertIsNone(self.panel.save_timer)

    def test_workspaces_share_all_daily_switches_and_start_persists_them(self):
        def controls(parent):
            for child in parent.winfo_children():
                if isinstance(child, Switch):
                    yield child
                else:
                    yield from controls(child)

        self.surface.place_configure(width=900, height=625)
        seen = set()
        for page, options in PAGE_OPTIONS.items():
            self.panel.nav_buttons[page].invoke()
            self.layout()
            switches = list(controls(self.panel.body))
            for key, _ in options:
                switch = next(
                    s for s in switches if s.variable is self.panel.switches[key]
                )
                self.assert_inside(switch)
                self.assertEqual(
                    switch.title.winfo_width(), switch.title.winfo_reqwidth()
                )
                if key not in seen:
                    switch.variable.set(True)
                    switch.toggle()
                    seen.add(key)
                self.assertFalse(switch.variable.get())
        self.assertEqual(seen, set(OPTIONS))
        self.panel.nav_buttons["overview"].invoke()
        overview = list(controls(self.panel.body))
        for key in seen:
            switch = next(s for s in overview if s.variable is self.panel.switches[key])
            self.assertFalse(switch.variable.get())
        self.panel.once.invoke()
        self.assertTrue(self.panel.busy)
        stored = json.loads(merchant_ui.SETTINGS.read_text(encoding="utf-8"))
        self.assertTrue(all(stored[key] is False for key in seen))
        self.assertFalse(stored["daily_dispatch"])

    def test_policy_preserves_disabled_legacy_dispatch_and_rejects_text_switch(self):
        cfg = dict(
            merchant_ui.policy(), daily_dispatch=False, daily_labor_dispatch=True
        )
        loaded = merchant_ui.policy(cfg)
        self.assertFalse(loaded["daily_labor_dispatch"])
        self.assertFalse(loaded["daily_ranch_dispatch"])
        with self.assertRaisesRegex(ValueError, "daily_sell"):
            merchant_ui.policy(dict(loaded, daily_sell="false"))

    def test_real_readonly_worker_reports_completion_to_the_hidden_dashboard(self):
        # Only redirect storage for this child. Its real CLI, ledger, worker
        # lock, stdout redirection and panel polling all run normally.
        script = (
            "import sys; from pathlib import Path; "
            "from merchant import store, strategy; "
            "from merchant_ui import worker; "
            "store.ROOT=strategy.ROOT=Path(sys.argv[1]); "
            "sys.exit(worker(Path(sys.argv[2])))"
        )

        def start(folder, *, elevated):
            self.assertFalse(elevated)
            return subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(merchant_ui.SETTINGS.parent),
                    str(folder),
                ],
                cwd=merchant_ui.ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        self.spawn.side_effect = start
        self.panel.start("pending")
        process = self.panel.proc
        try:
            deadline = time.monotonic() + 12
            while self.panel.busy and time.monotonic() < deadline:
                self.panel.poll()
                time.sleep(0.025)
            self.assertFalse(self.panel.busy)
            self.assertEqual(process.returncode, 0)
            self.assertEqual(self.panel.badge.get(), "已完成")
            self.assertIn("任务完成", self.panel.log.get("1.0", "end"))
            self.assertTrue(
                (merchant_ui.SETTINGS.parent / "data/merchant.sqlite").is_file()
            )
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()

    def assert_inside(self, widget):
        # A withdrawn Windows host does not have a stable desktop origin.
        # Geometry manager positions are relative to the dashboard itself.
        x = y = 0
        parent = widget
        while parent is not self.root:
            x += parent.winfo_x()
            y += parent.winfo_y()
            parent = parent.master
        self.assertGreaterEqual(x, 0, widget)
        self.assertGreaterEqual(y, 0, widget)
        self.assertGreater(widget.winfo_width(), 1, widget)
        self.assertGreater(widget.winfo_height(), 1, widget)
        self.assertLessEqual(x + widget.winfo_width(), self.root.winfo_width(), widget)
        self.assertLessEqual(
            y + widget.winfo_height(), self.root.winfo_height(), widget
        )

    def test_sale_steps_reach_the_panel_while_worker_is_still_running(self):
        self.panel.start("sell")
        path = self.panel.folder / "log.txt"
        with path.open("w", encoding="utf-8") as log, merchant_ui.record_steps(log):
            merchant_ui.step("扫描商品列表", "第 1 屏，已记录 8 种行情")
            self.panel.poll()
            self.assertTrue(self.panel.busy)
            self.assertEqual(self.panel.stage.get(), "扫描商品列表")
            self.assertIn("已记录 8 种行情", self.panel.log.get("1.0", "end"))
            json.dump({"quotes": 83, "candidates": [], "sold": 0}, log, indent=2)
            log.write("\n[18:45:09] 任务完成\n")
        self.worker.poll.return_value = 0
        self.panel.poll()
        text = self.panel.log.get("1.0", "end")
        self.assertIn("已读取 83 条行情", text)
        self.assertIn("已售出 0 组", text)
        self.assertNotIn('"quotes"', text)
        self.assertIn('"quotes"', path.read_text(encoding="utf-8"))

    def test_all_five_pages_fit_both_normal_and_minimum_layout(self):
        for width, height in ((1170, 780), (900, 625)):
            self.surface.place_configure(width=width, height=height)
            for page, title in PAGES.items():
                with self.subTest(size=(width, height), page=title):
                    self.panel.nav_buttons[page].invoke()
                    self.layout()
                    self.assertEqual(self.panel.page_name.get(), title)
                    self.assertEqual(
                        (self.root.winfo_width(), self.root.winfo_height()),
                        (width, height),
                    )
                    for widget in (
                        *self.panel.nav_buttons.values(),
                        *self.panel.actions,
                        self.panel.watch,
                        self.panel.once,
                        self.panel.log,
                    ):
                        self.assert_inside(widget)
                    self.assertGreater(self.panel.log.winfo_height(), 35)
        self.spawn.assert_not_called()

    def test_start_stop_and_end_use_the_same_fake_worker(self):
        self.panel.watch.invoke()
        self.assertTrue(self.panel.busy)
        folder = self.panel.folder
        self.assertEqual(
            json.loads((folder / "args.json").read_text(encoding="utf-8")), ["watch"]
        )
        self.spawn.assert_called_once_with(folder, elevated=True)
        self.assertTrue(self.panel.stop.winfo_manager())
        self.assertFalse(self.panel.watch.winfo_manager())
        self.panel.nav_buttons["field"].invoke()
        for button in self.panel.actions:
            self.assertEqual(str(button.cget("state")), "disabled")
            button.invoke()
        self.panel.start("sell")
        self.assertEqual(self.spawn.call_count, 1)
        log = folder / "log.txt"
        log.write_text(
            "硬木 图鉴库存 99，目标 219，本批最多采 1 点。\n", encoding="utf-8"
        )
        self.panel.poll()
        self.assertIn("目标 219", self.panel.task_detail.get())
        row = "硬木 已选中相邻同名选项第 2/2 行，准备采集。"
        with log.open("a", encoding="utf-8") as output:
            output.write(row + "\n")
        self.panel.poll()
        self.assertEqual(self.panel.stage.get(), "复核交互选项")
        self.assertIn(row, self.panel.task_detail.get())
        self.assertIn("目标 219", self.panel.task_detail.get())
        self.assertIn(row, self.panel.log.get("1.0", "end"))
        self.panel.stop.invoke()
        self.assertTrue((folder / "stop").is_file())
        self.assertEqual(self.panel.badge.get(), "正在停止")
        self.assertEqual(str(self.panel.stop.cget("state")), "disabled")
        with log.open("a", encoding="utf-8") as output:
            output.write("任务停止 · F8 已停止运行")
        self.worker.poll.return_value = 1
        self.panel.poll()
        self.assertEqual(self.panel.badge.get(), "已停止")
        self.assertIn("F8", self.panel.task_detail.get())
        self.assertNotIn("目标 219", self.panel.task_detail.get())
        self.assertFalse(self.panel.busy)
        self.assertTrue(self.panel.watch.winfo_manager())
        self.assertFalse(self.panel.stop.winfo_manager())

    def test_reattach_to_external_job_keeps_history_separate_from_live_output(self):
        folder = self.jobs / "existing"
        folder.mkdir(parents=True)
        (folder / "args.json").write_text(
            '["gather","硬木","--count","2"]', encoding="utf-8"
        )
        log = folder / "log.txt"
        log.write_text(
            "硬木 图鉴库存 99，目标 219，本批最多采 2 点。\n", encoding="utf-8"
        )
        self.find.return_value = folder
        self.panel.discovery = True
        with patch.object(
            merchant_ui,
            "Thread",
            side_effect=lambda *, target, daemon: Mock(start=target),
        ):
            self.panel.poll()
            self.panel.poll()
        self.assertEqual(self.panel.folder, folder)
        self.assertIsNone(self.panel.proc)
        self.find.assert_called_once_with(self.jobs)
        self.spawn.assert_not_called()
        self.assertIn("硬木", self.panel.task_name.get())
        self.assertIn("历史记录", self.panel.log.get("1.0", "end"))
        self.assertFalse(self.panel.loading_history)
        with log.open("a", encoding="utf-8") as output:
            output.write("[15:46:19] 任务完成\n")
        self.panel.responses.put((folder, False))
        self.panel.poll()
        shown = self.panel.log.get("1.0", "end")
        self.assertEqual(shown.count("图鉴库存"), 1)
        self.assertIn("15:46:19", shown)
        self.assertEqual(self.panel.stage.get(), "已完成")
        self.assertFalse((folder / "stop").exists())

    def test_abrupt_exit_and_next_task_never_keep_the_last_material_target(self):
        self.panel.watch.invoke()
        folder = self.panel.folder
        (folder / "log.txt").write_text(
            "硬木 图鉴库存 99，目标 219，本批最多采 1 点。\n", encoding="utf-8"
        )
        self.panel.poll()
        self.assertIn("目标 219", self.panel.task_detail.get())
        self.worker.poll.return_value = 7
        self.panel.poll()
        self.assertEqual(self.panel.badge.get(), "已停止")
        self.assertIn("退出码 7", self.panel.task_detail.get())
        self.worker.poll.return_value = None
        self.panel.once.invoke()
        self.assertNotEqual(folder, self.panel.folder)
        self.assertEqual(self.panel.task_detail.get(), "")
        self.assertEqual(self.panel.activity.progress, "")

    def test_append_preserves_history_view_and_follows_when_back_at_end(self):
        self.panel.once.invoke()
        log = self.panel.folder / "log.txt"
        log.write_text("".join(f"历史行 {i}\n" for i in range(110)), encoding="utf-8")
        self.panel.poll()
        self.layout()
        self.assertGreater(self.panel.log.yview()[1], 0.99)

        self.panel.follow.set(False)
        self.panel.log.yview_moveto(0.18)
        top = self.panel.log.index("@0,0")
        with log.open("a", encoding="utf-8") as output:
            output.write("停在历史时追加\n")
        self.panel.poll()
        self.layout()
        self.assertEqual(self.panel.log.index("@0,0"), top)
        self.panel.follow.set(True)
        self.panel.follow_latest()
        self.assertGreater(self.panel.log.yview()[1], 0.99)
        self.panel.log.yview_moveto(0.30)
        top = self.panel.log.index("@0,0")
        with log.open("a", encoding="utf-8") as output:
            output.write("手动上翻时追加\n")
        self.panel.poll()
        self.layout()
        self.assertEqual(self.panel.log.index("@0,0"), top)
        self.panel.follow_latest()
        with log.open("a", encoding="utf-8") as output:
            output.write("继续跟随最后一行\n")
        self.panel.poll()
        self.layout()
        self.assertGreater(self.panel.log.yview()[1], 0.99)

    def test_alert_filter_and_expanded_log_keep_tracking_the_task(self):
        self.panel.once.invoke()
        path = self.panel.folder / "log.txt"
        path.write_text("[11:00:00] 已核对库存\n", encoding="utf-8")
        self.panel.poll()
        self.panel.alerts_only.set(True)
        self.panel.apply_log_filter()
        self.assertEqual(self.panel.empty_log.cget("text"), "当前任务暂无提醒或错误。")
        self.assertFalse(any(self.panel.log.count("1.0", "2.0", "displaychars") or ()))
        self.panel.expand_log.invoke()
        self.layout()
        self.assertFalse(self.panel.body.winfo_manager())
        with path.open("a", encoding="utf-8") as stream:
            stream.write("[11:00:02] 遇敌，暂停采集\n")
        self.panel.poll()
        self.assertFalse(self.panel.empty_log.winfo_manager())
        self.assertTrue(self.panel.log.tag_nextrange("attention", "1.0"))
        self.assertTrue(self.panel.busy)
        self.assertEqual(self.panel.badge.get(), "运行中")
        self.panel.nav_buttons["field"].invoke()
        self.assertTrue(self.panel.body.winfo_manager())
        self.panel.alerts_only.set(False)
        self.panel.apply_log_filter()
        self.assertGreater(self.panel.log.count("1.0", "2.0", "displaychars")[0], 0)

    def test_long_task_detail_rewraps_after_resizing_a_running_job(self):
        self.panel.once.invoke()
        self.panel.task_detail.set("原地复核同名采集行与当前目标库存。" * 6)
        self.panel.progress_line.grid()
        self.layout()
        line = self.panel.progress_line
        wide = line.winfo_pixels(line.cget("wraplength"))
        self.surface.place_configure(width=900, height=625)
        self.layout()
        narrow = line.winfo_pixels(line.cget("wraplength"))
        self.assertLess(narrow, wide)
        self.assertLessEqual(narrow, line.winfo_width())
        self.assert_inside(self.panel.stop)
        self.assert_inside(self.panel.log)

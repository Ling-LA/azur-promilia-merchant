import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from merchant.ui_activity import (
    ActivityState,
    LogEntry,
    LogTail,
    _worker_folder,
    find_active_job,
    job_is_active,
    worker_presence,
)


class JobActivityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.jobs = Path(self.temp.name)

    def job(self, name):
        folder = self.jobs / name
        folder.mkdir()
        (folder / "args.json").write_text('["watch"]', encoding="utf-8")
        return folder

    def test_only_the_live_lock_owns_the_job_even_if_another_log_is_newer(self):
        own = self.job("first")
        old = self.job("last")
        (old / "log.txt").write_text("正在运行", encoding="utf-8")
        with patch("merchant.ui_activity._legacy_workers", return_value=set()):
            with worker_presence(own):
                self.assertTrue(job_is_active(own))
                self.assertFalse(job_is_active(old))
                self.assertEqual(find_active_job(self.jobs), own)
                (own / "stop").touch()
                self.assertTrue(job_is_active(own))
            self.assertFalse(job_is_active(own))
            self.assertIsNone(find_active_job(self.jobs))

    def test_os_releases_the_job_lock_after_an_abrupt_worker_exit(self):
        own = self.job("crash")
        code = (
            "import os,sys\nfrom merchant.ui_activity import worker_presence\n"
            "with worker_presence(sys.argv[1]):\n"
            " print('ready',flush=True)\n sys.stdin.readline()\n os._exit(5)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code, str(own)],
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), "ready")
                self.assertTrue(job_is_active(own))
            finally:
                child.communicate("\n", timeout=5)
        self.assertEqual(child.returncode, 5)
        self.assertFalse(job_is_active(own))

    @unittest.skipUnless(os.name == "nt", "Windows 旧工作进程的命令行格式")
    def test_legacy_worker_must_use_this_script_and_this_jobs_folder(self):
        own = self.job("有 空格")
        root = Path(__file__).resolve().parents[1]
        script = root / "merchant_ui.py"
        args = [r"C:\Python314\python.exe", "-u", str(script), "--worker", str(own)]
        self.assertEqual(_worker_folder(subprocess.list2cmdline(args), self.jobs), own)
        for changed, value in (
            (0, "other.exe"),
            (2, self.jobs / script.name),
            (3, "--other"),
            (4, self.jobs.parent),
        ):
            invalid = args.copy()
            invalid[changed] = str(value)
            self.assertIsNone(
                _worker_folder(subprocess.list2cmdline(invalid), self.jobs)
            )
        duplicate = args + ["--worker", str(own)]
        self.assertIsNone(_worker_folder(subprocess.list2cmdline(duplicate), self.jobs))
        args[1] = "utf8"  # A different script can take the same trailing arguments.
        self.assertIsNone(_worker_folder(subprocess.list2cmdline(args), self.jobs))

    def test_legacy_discovery_needs_positive_process_evidence(self):
        own, unrelated = self.job("watch"), self.job("other")
        (own / "stop").touch()
        with patch("merchant.ui_activity._legacy_workers", return_value={own}):
            self.assertTrue(job_is_active(own))
            self.assertFalse(job_is_active(unrelated))
            self.assertEqual(find_active_job(self.jobs), own)

    def test_failed_legacy_probe_cannot_end_an_attached_job(self):
        own = self.job("watch")
        with patch(
            "merchant.ui_activity._legacy_workers", side_effect=[None, {own}, set()]
        ):
            self.assertIsNone(job_is_active(own))
            self.assertIs(job_is_active(own), True)
            self.assertIs(job_is_active(own), False)

    def test_finished_modern_workers_never_trigger_a_legacy_process_scan(self):
        own = self.job("finished")
        with worker_presence(own):
            pass
        with patch("merchant.ui_activity._legacy_workers") as scan:
            self.assertIsNone(find_active_job(self.jobs))
            scan.assert_not_called()


class ActivityLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "log.txt"

    def test_partial_utf8_and_unterminated_final_line_are_reassembled_once(self):
        tail = LogTail(self.path, chunk_size=5)
        self.assertEqual(tail.read(), [])
        self.path.write_bytes("在工坊".encode()[:-1])
        self.assertFalse(tail.read())
        self.assertFalse(tail.read())
        with self.path.open("ab") as log:
            log.write("在工坊".encode()[-1:] + "制作\r\n任务完成".encode())
        entries = tail.read(final=True)
        self.assertFalse(tail.at_eof)
        while not tail.at_eof:
            entries.extend(tail.read(final=True))
        self.assertEqual([e.text for e in entries], ["在工坊制作", "任务完成"])
        self.assertEqual(entries[-1].tag, "success")
        self.assertEqual(tail.read(final=True), [])
        self.assertTrue(tail.at_eof)

    def test_transient_final_read_error_does_not_reuse_the_previous_eof(self):
        tail = LogTail(self.path)
        self.path.write_text("工作中\n", encoding="utf-8")
        self.assertEqual([line.text for line in tail.read()], ["工作中"])
        self.assertTrue(tail.at_eof)
        with self.path.open("a", encoding="utf-8") as log:
            log.write("任务完成")
        with patch.object(Path, "open", side_effect=PermissionError("temporary")):
            with self.assertRaises(PermissionError):
                tail.read(final=True)
        self.assertFalse(tail.at_eof)
        self.assertEqual([line.text for line in tail.read(final=True)], ["任务完成"])
        self.assertTrue(tail.at_eof)

    def test_truncate_and_replacement_discard_partial_old_text(self):
        tail = LogTail(self.path)
        self.path.write_bytes("旧日志\n残缺".encode())
        self.assertEqual([e.text for e in tail.read()], ["旧日志"])
        self.path.write_bytes("新\n".encode())
        self.assertEqual([e.text for e in tail.read()], ["新"])
        other = self.path.with_suffix(".new")
        other.write_bytes("完全替换\n".encode())
        other.replace(self.path)
        self.assertEqual([e.text for e in tail.read()], ["完全替换"])
        self.path.write_bytes("截断后写了更长的日志\n".encode())
        self.assertEqual([e.text for e in tail.read()], ["截断后写了更长的日志"])

    def test_recent_view_skips_a_partial_line_and_preserves_one_at_a_boundary(self):
        self.path.write_bytes(b"older\n123456789\nsource\n")
        self.assertEqual(
            [e.text for e in LogTail(self.path, recent=True, chunk_size=10).read()],
            ["source"],
        )
        self.assertEqual(
            [e.text for e in LogTail(self.path, recent=True, chunk_size=7).read()],
            ["source"],
        )

    def test_recorded_time_and_observation_time_are_distinguishable(self):
        for stamp in ("[07:12:09]", "2026-12-01 07:12:09", "2026-12-01T07:12:09+08:00"):
            entry = LogEntry.parse(stamp + " 任务完成", "18:00:00")
            self.assertEqual(
                (entry.time, entry.text, entry.observed),
                ("07:12:09", "任务完成", False),
            )
        entry = LogEntry.parse("下次检查 12-01 13:29:02，F8 停止。", "12:59:00")
        self.assertEqual((entry.time, entry.observed), ("12:59:00", True))

    def test_replay_order_gather_trade_pause_and_new_activity(self):
        # Actual lines from watch-1a22edd9070 and watch-1a22feb352b.
        state = ActivityState()
        stages = [
            (
                "游戏日 2026-12-01 · 首个完整看板 1/15 · 免费刷新 3 · 订单 1. 硬木板大量供应",
                "检查订单",
            ),
            (
                "硬木板 尚需制作 73 份，原料库存 99，每份消耗 3，原料目标 219。",
                "工坊制作",
            ),
            ("硬木 图鉴库存 99，目标 219，本批最多采 1 点。", "野外采集"),
            ("硬木 11 米，水平 -465，垂直 +391", "接近采集点"),
            ("硬木 下一点交互提示变化，沿当前世界标记重新接近。", "接近采集点"),
            (
                "硬木 仍能定位世界标记，本次作业未确认换点，不计入完成点数。",
                "核对采集结果",
            ),
            ("硬木 已核实 1/3 点，继续跟随世界标记。", "接近采集点"),
            ("硬木 第 1/1 点已采，世界自动追踪下一点（7 米）。", "野外采集"),
            ("批末图鉴核实 硬木 库存 99 → 116，净增 17。", "野外采集"),
            (
                "已核对 sell，流水 238，余额 304919 → 340029，本周收入 0 → 35110",
                "市场出售",
            ),
            ('  "sold": 13,', "市场出售"),
            ('  "paused": "本轮待售金额未能核对，已确认空栏，稍后重试"', "等待重试"),
            ("下次检查 12-01 13:29:02，F8 停止。", "等待重试"),
            ("当前屏已读全 1 张订单。", "检查订单"),
            ("任务停止 · F8 已停止运行", "已停止"),
            ("任务停止 · 面板后台已关闭。", "已停止"),
            ("任务停止 · 后台运行已关闭，正在恢复游戏窗口和声音", "已停止"),
        ]
        for line, phase in stages:
            state.feed(LogEntry.parse(line, "17:00:00"))
            self.assertEqual(state.phase, phase, line)
            if line.startswith("下次检查"):
                self.assertEqual(state.next_check, "12-01 13:29:02")
                self.assertEqual(state.progress, "")
                self.assertIn("待售金额未能核对", state.detail)
            elif line.startswith("当前屏已读全"):
                self.assertEqual(state.next_check, "")
            elif "水平" in line:
                self.assertIn("目标 219", state.progress)

    def test_quantities_only_follow_the_same_material_during_field_work(self):
        stocked = "硬木 图鉴库存 99，目标 219，本批最多采 7 点。"
        for end in (
            "月麻 8 米，水平 +20，垂直 -1",
            "任务完成",
            "任务停止 · 硬木 交互提示已改变，未发送拾取，已保持原位",
            "本轮暂停，10 秒后重新识别。等待回执",
            "下次检查 12-01 13:29:02，F8 停止。",
            '"烹饪状态": "无需补餐"',
            "上一笔操作尚未核实，重新读取回执。",
            "已核对 sell，流水 238，余额 0 → 10",
        ):
            state = ActivityState()
            for line in (
                stocked,
                "硬木 8 米，水平 +20，垂直 -1",
                "采集遇敌，暂停采集并核对撤离方向。",
                "已脱战，准备改采别处的 硬木。",
                "硬木 正在核对资源作业进度。",
            ):
                state.feed(LogEntry.parse(line, "17:00:00"))
                self.assertEqual(state.progress, stocked)
            state.feed(LogEntry.parse(end, "17:00:00"))
            self.assertNotIn("目标 219", state.progress or state.detail)

    def test_sibling_handoff_and_stock_are_visible_in_task_card(self):
        state = ActivityState()
        stock = "硬木 图鉴库存 99，目标 219，本批最多采 7 点。"
        state.feed(LogEntry.parse(stock, "17:00:00"))
        for line, phase in (
            ("硬木 原追踪点仍在，先核对目标材料的库存。", "核对采集结果"),
            ("硬木 已核实 0/7 点，原位复核另一条同名选项。", "复核交互选项"),
            ("硬木 已选中相邻同名选项第 2/2 行，准备采集。", "复核交互选项"),
            ("硬木 追踪变化未能核实，先核对目标材料的库存。", "核对采集结果"),
            ("硬木 原追踪标记持续消失，核对本批库存。", "核对采集结果"),
        ):
            state.feed(LogEntry.parse(line, "17:00:00"))
            self.assertEqual(state.phase, phase)
            self.assertTrue(state.display_detail.startswith(line))
            self.assertIn(stock, state.display_detail)
        transferred = "硬木 第 1/7 点已采，世界自动追踪下一点（7 米）。"
        state.feed(LogEntry.parse(transferred, "17:00:00"))
        self.assertEqual(state.display_detail, transferred)
        moved = "月麻 原标仍在，排除刚尝试的选项，继续核对当前目标。"
        state.feed(LogEntry.parse(moved, "17:00:00"))
        self.assertEqual(state.display_detail, moved)

    def test_live_loot_and_completed_gather_keep_the_reported_points_and_total(self):
        state = ActivityState()
        for line in (
            "硬木 图鉴库存 151，目标 170，本批最多采 2 点。",
            "硬木 正在核对资源作业进度。",
            "左侧新增掉落「硬木 ×7」，已确认本次采集。",
        ):
            state.feed(LogEntry.parse(line, "17:00:00"))
        self.assertEqual(state.phase, "核对采集结果")
        self.assertIn("硬木 ×7", state.display_detail)
        self.assertIn("目标 170", state.display_detail)
        follow = "硬木 已收到目标掉落，继续在大世界寻找附近的采集点。"
        state.feed(LogEntry.parse(follow, "17:00:00"))
        self.assertEqual(state.phase, "接近采集点")
        self.assertTrue(state.display_detail.startswith(follow))
        # Actual final output of loot-chain-ee68e880, including the report emitted by show().
        lines = [
            "批末图鉴核实 硬木 库存 151 → 170，净增 19。",
            "{",
            '  "item": "硬木",',
            '  "before": 151,',
            '  "after": 170,',
            '  "collected": 19,',
            '  "points": 2',
            "}",
            "任务完成",
        ]
        for line in lines:
            state.feed(LogEntry.parse(line, "17:00:00"))
        self.assertEqual(state.phase, "已完成")
        self.assertEqual(
            state.display_detail, "硬木 已采 2 点，库存 151 → 170，净增 19。"
        )

    def test_interrupted_or_nested_report_cannot_claim_a_completed_gather(self):
        for body in (
            ('  "collected": 19,', '  "points": true'),
            ('  "collected": 19,', "任务停止 · F8", '  "points": 2'),
            ('  "collected": 19,', '  "points": 2', "  }"),
        ):
            state = ActivityState()
            for line in (
                "{",
                '  "item": "硬木",',
                '  "before": 151,',
                '  "after": 170,',
                *body,
                "}",
                "任务完成",
            ):
                state.feed(LogEntry.parse(line, "17:00:00"))
            self.assertNotIn("已采", state.display_detail)

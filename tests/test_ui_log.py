import json
import unittest

from merchant.ui_activity import ActivityState, LogEntry
from merchant.ui_log import LogPresenter


def replay(presenter, *lines):
    return [
        row
        for line in lines
        for row in presenter.feed(LogEntry.parse(line, "17:00:00"))
    ]


class LogPresenterTests(unittest.TestCase):
    def test_window_probe_coalesces_normal_samples_but_keeps_timeouts_and_recovery(self):
        p = LogPresenter(command="minimized-soak")
        ok = 'wm_null {"responsive": true}'
        timeout = 'wm_null {"responsive": false}'
        rows = replay(
            p,
            "2026-12-04T12:48:55.551+08:00 " + ok,
            "2026-12-04T12:49:55.470+08:00 " + ok,
            "2026-12-04T12:53:55.909+08:00 " + timeout,
        )
        rows.extend(replay(p, timeout, ok, ok))
        self.assertEqual([row.tag for row in rows], ["info", "warning", "warning", "info"])
        self.assertTrue(all(row.state == "监测" and row.action == "窗口响应检查" for row in rows))
        self.assertEqual((rows[0].time, rows[0].observed), ("12:48:55", False))
        self.assertIn("超时", rows[1].detail)
        self.assertIn("恢复响应", rows[-1].detail)
        self.assertIn("游戏回执", p.activity.display_detail)

    def test_window_probe_preserves_business_step_and_other_diagnostic_records(self):
        p = LogPresenter(command="watch")
        replay(p, '@step {"action":"读取订单","detail":"等待看板画面","state":"等待"}')
        (row,) = replay(p, 'wm_null {"responsive": true}')
        self.assertEqual(row.state, "监测")
        self.assertEqual((p.activity.phase, p.state), ("读取订单", "等待"))
        self.assertEqual(p.activity.display_detail, "等待看板画面")
        (sample,) = replay(p, 'sampling_gap {"awake_s": 3.2}')
        self.assertIn("sampling_gap", sample.detail)
        (unexpected,) = replay(p, 'wm_null {"responsive": true, "error": "new diagnostic"}')
        self.assertIn("new diagnostic", unexpected.detail)

    def test_new_steps_use_worker_time_and_show_state_action_and_detail(self):
        presenter = LogPresenter()
        for state, tag in (
            ("执行中", "progress"),
            ("成功", "success"),
            ("跳过", "info"),
            ("等待", "info"),
            ("重试", "warning"),
            ("失败", "error"),
            ("停止", "warning"),
        ):
            with self.subTest(state=state):
                message = json.dumps(
                    dict(action="筛选商品", detail="复核整组报价", state=state),
                    ensure_ascii=False,
                )
                (row,) = replay(presenter, "[12:13:14] @step " + message)
                self.assertEqual(
                    (
                        row.time,
                        row.observed,
                        row.state,
                        row.action,
                        row.detail,
                        row.tag,
                    ),
                    ("12:13:14", False, state, "筛选商品", "复核整组报价", tag),
                )
                self.assertEqual(presenter.activity.display_detail, row.detail)
                self.assertEqual(presenter.activity.phase, row.action)

    def test_market_report_as_dict_json_or_individually_timestamped_lines(self):
        report = {"quotes": 83, "candidates": [], "sold": 0}
        for lines in (
            [str(report)],
            [json.dumps(report)],
            [
                "[11:03:00] " + line
                for line in json.dumps(report, indent=2).splitlines()
            ],
        ):
            with self.subTest(lines=lines):
                p = LogPresenter(command="sell")
                (row,) = replay(p, *lines)
                self.assertEqual(row.state, "跳过")
                self.assertIn("83 条行情", row.detail)
                self.assertIn("没有符合出售条件", row.detail)
                self.assertIn("已售出 0 组", row.detail)
                self.assertNotRegex(row.detail, r"[{}]|quotes|sold|candidates")
                self.assertEqual(row.observed, len(lines) == 1)
                replay(p, "任务完成")
                self.assertEqual(p.activity.display_detail, row.detail)
        p = LogPresenter(command="scan")
        report["candidates"] = [{"name": "含 {花纹} 的箱子", "total": 1800}]
        (row,) = replay(
            p, *json.dumps(report, ensure_ascii=False, indent=2).splitlines()
        )
        self.assertEqual((row.action, row.state), ("扫描行情", "成功"))
        self.assertIn("1 种商品", row.detail)

    def test_market_pause_and_pending_rows_are_readable_and_filterable(self):
        p = LogPresenter(command="watch")
        (row,) = replay(
            p,
            "{",
            '  "quotes": 83,',
            '  "sold": 2,',
            '  "paused": "待售金额未能核对",',
            '  "retry": true',
            "}",
        )
        self.assertEqual((row.state, row.tag), ("重试", "warning"))
        self.assertIn("待售金额未能核对", row.detail)
        self.assertIn("2 组", row.detail)
        replay(p, "下次检查 12-01 13:29:02，F8 停止。")
        self.assertEqual(p.activity.phase, "等待重试")
        self.assertIn("待售金额未能核对", p.activity.display_detail)
        p = LogPresenter(command="pending")
        self.assertIn("暂无待核对", replay(p, "[]")[0].detail)
        (row,) = replay(p, '{"id":31,"kind":"sell","before_json":"..."}')
        self.assertEqual(row.tag, "warning")
        self.assertIn("31", row.detail)
        self.assertNotIn("before_json", row.detail)
        (row,) = replay(p, json.dumps({
            "id": 6, "kind": "sell",
            "payload": json.dumps(dict(name="月麻", total=20, week=100, balance=88)),
        }))
        for field in ("月麻", "应收 20", "本周收入 100 → 120", "余额 88 → 108"):
            self.assertIn(field, row.detail)

    def test_field_telemetry_coalesces_across_polls_but_new_target_and_loot_survive(
        self,
    ):
        activity = ActivityState()
        p = LogPresenter(activity, command="gather")
        stock = "硬木 图鉴库存 151，目标 170，本批最多采 2 点。"
        rows = replay(
            p,
            stock,
            "硬木 15 米，水平 -62，垂直 +71",
            "硬木 ? 米，水平 -81，垂直 +53",
            "硬木 3 米，水平 -81，垂直 +53",
        )
        self.assertEqual(len(rows), 2)
        self.assertNotIn("水平", rows[-1].detail)
        self.assertIn("3 米", activity.display_detail)
        self.assertIn("目标 170", activity.display_detail)
        rows = replay(
            p,
            "左侧新增掉落「硬木 ×7」，已确认本次采集。",
            "月麻 8 米，水平 +20，垂直 -1",
        )
        self.assertEqual([r.state for r in rows], ["成功", "执行中"])
        self.assertIn("硬木 ×7", rows[0].detail)
        self.assertIn("月麻", rows[1].detail)
        self.assertNotIn(stock, activity.display_detail)

    def test_structured_navigation_preserves_only_the_matching_field_target(self):
        p = LogPresenter()
        stock = "硬木 图鉴库存 151，目标 170，本批最多采 2 点。"
        replay(
            p, stock, '@step {"action":"接近采集点","detail":"硬木","state":"执行中"}'
        )
        self.assertIn(stock, p.activity.display_detail)
        replay(p, '@step {"action":"接近采集点","detail":"月麻","state":"执行中"}')
        self.assertNotIn(stock, p.activity.display_detail)
        (row,) = replay(
            p,
            "本轮暂停，10 秒后重新识别。未进入预期界面 ['home_reward', 'orders']，当前 hub",
        )
        self.assertIn("10 秒", row.detail)
        self.assertIn("目标界面", row.detail)
        self.assertNotIn("home_reward", p.activity.display_detail)

    def test_indented_gather_and_dispatch_reports_become_natural_language(self):
        p = LogPresenter()
        gather = dict(item="硬木", before=151, after=170, collected=19, points=2)
        (row,) = replay(
            p, *json.dumps(gather, indent=2, ensure_ascii=False).splitlines()
        )
        self.assertEqual(row.detail, "硬木 已采 2 点，库存 151 → 170，净增 19。")
        home = {
            "building": "已收取",
            "ranch": "无可收取产出",
            "奇波派遣": {
                "劳作管理": {"occupied": 8, "capacity": 10, "assigned": 2},
                "牧场管理": {"assigned": 0, "skipped": "中枢未显示可核实的未放养数量"},
            },
        }
        rows = replay(p, *json.dumps(home, indent=2, ensure_ascii=False).splitlines())
        self.assertEqual([r.state for r in rows], ["成功", "跳过", "成功", "跳过"])
        self.assertIn("8/10", rows[-2].detail)
        self.assertIn("未放养", rows[-1].detail)

    def test_resumed_gather_distinguishes_total_points_from_last_batch_stock(self):
        p = LogPresenter(command="gather")
        report = {"item": "月麻", "points": 6, "resumed_batch": {"collected": 2}}
        (row,) = replay(p, json.dumps(report))
        self.assertIn("累计已核实 6 个采集点", row.detail)
        self.assertIn("这一批净增 2 件", row.detail)
        del report["resumed_batch"]
        (row,) = replay(p, json.dumps(report))
        self.assertEqual(row.detail, "月麻 累计已核实 6 个采集点。")

    def test_interrupted_report_and_malformed_event_never_hide_a_stop_or_next_step(
        self,
    ):
        p = LogPresenter()
        rows = replay(
            p,
            "{",
            '  "quotes": 83,',
            "任务停止 · F8 已停止运行",
            '  "sold": 0',
            "}",
            '@step {"state":{},"action":"a","detail":""}',
            '  @step {"state":"成功","action":"读取订单","detail":"已读取 2 张订单"}',
        )
        self.assertEqual([r.state for r in rows], ["停止", "成功"])
        self.assertIn("已停止运行", rows[0].detail)
        self.assertEqual(p.activity.display_detail, "已读取 2 张订单")


if __name__ == "__main__":
    unittest.main()

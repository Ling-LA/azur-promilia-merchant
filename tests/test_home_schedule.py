from contextlib import ExitStack, closing, redirect_stdout
import copy
import json
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import merchant_tool
from merchant.engine import Runner
from merchant.navigation import OrderEntryUnavailable, SceneUnavailable
from merchant.store import GAME_ZONE, Ledger
from merchant.strategy import policy
from merchant.window import FocusLost, StopRequested, Stopped


class HomeScheduleTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.now = datetime(2026, 11, 30, 12, tzinfo=GAME_ZONE)
        clock = Mock()
        clock.now.side_effect = lambda tz=None: self.now.astimezone(tz)
        clock.fromisoformat.side_effect = datetime.fromisoformat
        for module in ("merchant_tool", "merchant.store"):
            stack.enter_context(patch(module + ".datetime", clock))
        self.db = Ledger(self.base, reset_hour=4)
        stack.callback(self.db.db.close)
        self.game = Mock()
        self.events = []
        self.cfg = dict(
            daily_building=True,
            daily_ranch=True,
            daily_dispatch=True,
            daily_food=True,
            daily_sell=True,
            daily_refresh_limit=6,
        )
        self.empty = dict(refresh=2, refresh_used=0, refresh_available=2, orders=[])
        self.house = Mock()
        self.house.collect_daily.side_effect = lambda cfg: (
            self.events.append("collect") or {}
        )
        self.house.maintain.side_effect = lambda cfg: self.events.append("food") or {}
        self.orders = Mock(
            side_effect=lambda **_: self.events.append("orders") or self.empty
        )
        self.runners = []

        def runner(*_):
            run = Mock(run_day=self.db.day, unsolved=[])
            self.runners.append(run)
            run.orders = self.orders
            run.market.side_effect = lambda *a, **kw: self.events.append("market") or {}
            run.reconcile.side_effect = self.reconcile
            return run

        stack.enter_context(patch.object(merchant_tool, "Runner", side_effect=runner))
        stack.enter_context(
            patch.object(merchant_tool, "Home", return_value=self.house)
        )
        self.wait = stack.enter_context(
            patch.object(merchant_tool, "wait_for_daily_check")
        )
        self.wait.side_effect = StopRequested("结束测试")
        stack.enter_context(redirect_stdout(StringIO()))

    def reconcile(self):
        pending = self.db.pending()
        if pending:
            self.events.append("reconcile_" + pending["kind"])
            self.db.finish(pending["id"], "verified", "本测试已确认库存变化")

    def watch(self):
        with self.assertRaises(StopRequested):
            merchant_tool.run_daily(self.game, Mock(), self.db, self.cfg, watch=True)

    def test_unsolved_material_route_wakes_at_its_actual_retry_time(self):
        def orders(**_):
            self.runners[-1].unsolved = [{"name": "月麻布大量供应"}]
            self.runners[-1].field_retry_at = 1120.0
            return dict(self.empty, orders=self.runners[-1].unsolved)

        self.orders.side_effect = orders
        with patch("merchant_tool.time.monotonic", return_value=1015.0):
            self.watch()
        self.assertEqual(self.wait.call_args.args[1], self.now + timedelta(seconds=105))

    def test_background_input_probe_runs_after_pending_recovery_and_failure_ends_watch(self):
        self.cfg["background_run"] = True
        self.db.begin("field_gather", {})

        def unavailable(nav):
            self.assertIsNone(self.db.pending())
            self.assertEqual(self.events, ["reconcile_field_gather"])
            raise Stopped("看板未响应后台输入")

        self.game.verify_world_controls.side_effect = unavailable
        with self.assertRaisesRegex(Stopped, "未响应后台输入"):
            merchant_tool.run_daily(self.game, Mock(), self.db, self.cfg, watch=True)
        self.orders.assert_not_called()
        self.wait.assert_not_called()

    def test_later_unresponsive_hub_shortcut_does_not_loop_in_background(self):
        self.cfg["background_run"] = True
        self.orders.side_effect = OrderEntryUnavailable("两次点击后订单看板入口仍在家园中枢")
        with self.assertRaisesRegex(Stopped, "未响应后台输入"):
            merchant_tool.run_daily(self.game, Mock(), self.db, self.cfg, watch=True)
        self.wait.assert_not_called()

    def test_disabled_orders_keep_home_and_reuse_reservations_until_new_game_day(self):
        self.cfg["daily_orders"] = False
        checked, sold_with = [], []
        original = merchant_tool.Runner.side_effect

        def make(*args):
            runner = original(*args)
            def reserve():
                checked.append(self.db.day)
                return [{"name": self.db.day}]

            def market(pending, execute):
                self.assertTrue(pending and execute)
                sold_with.append(runner.unsolved[0]["name"])
                return {"retry": len(sold_with) == 1}

            runner.sale_reservations.side_effect = reserve
            runner.market.side_effect = market
            return runner

        def wake(_, at):
            if self.wait.call_count == 1:
                self.now = at
            elif self.wait.call_count == 2:
                self.now += timedelta(days=1)
            else:
                raise StopRequested("结束")

        merchant_tool.Runner.side_effect = make
        self.wait.side_effect = wake
        self.watch()
        self.orders.assert_not_called()
        self.assertEqual(checked, ["2026-11-30", "2026-12-01"])
        self.assertEqual(sold_with, [checked[0], checked[0], checked[1]])
        self.assertEqual(self.events, ["collect", "food", "collect", "food"])

    def test_orders_disabled_with_uncertain_board_holds_sale_and_runs_home(self):
        self.cfg["daily_orders"] = False
        original = merchant_tool.Runner.side_effect

        def make(*args):
            runner = original(*args)
            runner.sale_reservations.side_effect = Stopped("当日订单未读全")
            return runner

        merchant_tool.Runner.side_effect = make
        self.watch()
        self.orders.assert_not_called()
        self.runners[0].market.assert_not_called()
        self.assertEqual(self.events, ["collect", "food"])

    def test_disabled_orders_and_sales_dont_open_board(self):
        self.cfg.update(daily_orders=False, daily_sell=False)
        merchant_tool.run_daily(self.game, Mock(), self.db, self.cfg, watch=False)
        self.orders.assert_not_called()
        self.runners[0].sale_reservations.assert_not_called()
        self.assertEqual(self.events, ["collect", "food"])

    def test_market_retry_reuses_empty_order_board(self):
        first = True

        def market(*args, **kwargs):
            nonlocal first
            self.events.append("market")
            retry, first = first, False
            return {"retry": retry}

        def wake(_, at):
            if self.wait.call_count == 1:
                self.assertEqual(at, self.now + timedelta(minutes=10))
                self.now = at
                return
            raise StopRequested("结束")

        self.wait.side_effect = wake
        original = merchant_tool.Runner.side_effect

        def runner(*args):
            worker = original(*args)
            worker.market.side_effect = market
            return worker

        merchant_tool.Runner.side_effect = runner
        self.watch()
        self.assertEqual(self.events, ["collect", "food", "orders", "market", "market"])

    def test_partially_gathered_order_and_focus_resume_before_overdue_home(self):
        def orders(**args):
            self.events.append("orders")
            if self.orders.call_count == 1:
                self.now += timedelta(minutes=32)
                self.events.append("picked_one")
                self.db.begin("field_gather", {"item": "月麻"})
                raise Stopped("拾取后待核查库存")
            if self.orders.call_count == 2:
                raise FocusLost("已失焦")
            if self.orders.call_count == 3:
                self.assertTrue(args["maintenance_due"]())
                self.events.append("submitted")
                return None
            return self.empty

        self.orders.side_effect = orders
        self.wait.side_effect = [None, StopRequested("结束")]
        self.watch()
        self.assertEqual(
            self.events,
            [
                "collect",
                "food",
                "orders",
                "picked_one",
                "reconcile_field_gather",
                "orders",
                "orders",
                "submitted",
                "collect",
                "food",
                "orders",
                "market",
            ],
        )

    def test_receiptless_order_recognition_retry_does_not_repeat_home(self):
        def orders(**_):
            self.events.append("orders")
            if self.orders.call_count == 1:
                raise Stopped("现场读数待复查")
            return self.empty

        def wake(_, at):
            if self.wait.call_count > 1:
                raise StopRequested("结束")
            self.assertEqual(at, self.now + timedelta(minutes=10))
            self.now = at

        self.orders.side_effect = orders
        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(self.events, ["collect", "food", "orders", "orders", "market"])

    def test_workshop_transition_rechecks_early_then_backs_off_if_it_persists(self):
        delays = []

        def orders(**_):
            self.events.append("orders")
            if self.orders.call_count <= 3:
                raise SceneUnavailable("未进入预期界面，当前 production")
            return self.empty

        def wake(_, at):
            if len(delays) == 3:
                raise StopRequested("结束")
            delays.append((at - self.now).total_seconds())
            self.now = at

        self.orders.side_effect = orders
        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(delays, [3, 10, 600])
        self.assertEqual(
            self.events,
            ["collect", "food", "orders", "orders", "orders", "orders", "market"],
        )

    def test_workshop_transition_with_pending_input_reconciles_before_any_retry(self):
        def orders(**_):
            self.events.append("orders")
            if self.orders.call_count == 1:
                self.db.begin("craft", dict(item="软木板", batches=145))
                raise SceneUnavailable("当前 production，排产回执待核对")
            return self.empty

        self.orders.side_effect = orders
        self.watch()
        self.assertEqual(
            self.events,
            ["collect", "food", "orders", "reconcile_craft", "orders", "market"],
        )
        self.assertEqual(self.wait.call_count, 1)

    def test_verified_hub_entry_failure_has_its_own_short_retry_after_map_failures(
        self,
    ):
        errors = [
            SceneUnavailable("当前 map"),
            SceneUnavailable("当前 map"),
            OrderEntryUnavailable("仍确认位于家园中枢"),
            OrderEntryUnavailable("仍确认位于家园中枢"),
        ]
        self.orders.side_effect = [*errors, self.empty]
        delays = []

        def wake(_, at):
            if len(delays) == len(errors):
                raise StopRequested("结束")
            delays.append((at - self.now).total_seconds())
            self.now = at

        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(delays, [3, 10, 10, 10])
        self.assertEqual(self.orders.call_count, 5)
        self.assertEqual(self.house.collect_daily.call_count, 1)

    def test_real_order_loop_checks_due_only_after_a_verified_submission(self):
        runner = Runner(
            self.game, Mock(), self.db, dict(policy(), auto_refresh=False), log=Mock()
        )
        runner.page = Mock()
        cards = [
            dict(
                slot=i,
                name=item + "委托",
                reward=price,
                tier="高级",
                state="材料不足",
                needs=[dict(item=item, have=0, want=3)],
            )
            for i, (item, price) in enumerate([("月麻布", 160000), ("软木板", 150000)])
        ]
        state = dict(
            scene="orders", quota=(2, 15), refresh=2, balance=100000, orders=cards
        )
        runner.board = lambda slot=None: copy.deepcopy(state)

        def produce(need):
            self.events.append("produce_3_on_site")
            cards[0]["needs"][0]["have"] = 3
            cards[0]["state"] = "提交订单"
            return dict(item=need["item"], after=3, target=3)

        def transact(kind, payload, xy):
            self.assertEqual((kind, payload["slot"]), ("submit", 0))
            self.db.finish(self.db.begin(kind, payload), "verified", "交单回执已确认")
            self.events.append("receipt")

        def boundary():
            self.assertEqual(self.db.count("submit"), 1)
            self.events.append("maintenance_boundary")
            return True

        runner.fulfill_need = produce
        runner.transact = transact
        self.assertIsNone(runner.orders(maintenance_due=boundary))
        self.assertEqual(runner.unsolved, [cards[1]])
        self.assertEqual(
            self.events, ["produce_3_on_site", "receipt", "maintenance_boundary"]
        )

    def test_home_only_wake_after_30_minutes_does_not_rescan_done_orders(self):
        def wake(_, at):
            self.assertEqual(at, self.now + timedelta(minutes=30))
            if self.wait.call_count == 2:
                raise StopRequested("结束")
            self.now = at

        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(
            self.events, ["collect", "food", "orders", "market", "collect", "food"]
        )

    def test_watch_reads_only_saved_satiety_target_when_food_stage_is_due(self):
        path = self.base / "policy.json"
        path.write_text('{"food_target_satiety": 4000}', encoding="utf-8")
        self.cfg.update(food_recipe="惊奇爆谷", food_batch=8, food_target_satiety=4000)

        def wake(_, at):
            self.now = at
            if self.wait.call_count == 1:
                path.write_text(
                    json.dumps(
                        {
                            "food_target_satiety": 6250,
                            "food_recipe": "其他食谱",
                            "food_batch": 99,
                            "daily_food": False,
                        }
                    ),
                    encoding="utf-8",
                )
            elif self.wait.call_count == 2:
                path.write_text('{"food_target_satiety": 7}', encoding="utf-8")
            else:
                raise StopRequested("结束")

        self.wait.side_effect = wake
        with (
            patch("merchant.strategy.ROOT", self.base),
            self.assertRaises(StopRequested),
        ):
            merchant_tool.run_daily(
                self.game,
                Mock(),
                self.db,
                self.cfg,
                watch=True,
                read_food_target=merchant_tool.food_target,
            )
        observed = [call.args[0] for call in self.house.maintain.call_args_list]
        self.assertEqual(
            [cfg["food_target_satiety"] for cfg in observed], [4000, 6250, 6250]
        )
        self.assertTrue(
            all(
                cfg["food_recipe"] == "惊奇爆谷" and cfg["food_batch"] == 8
                for cfg in observed
            )
        )
        self.assertEqual(self.cfg["food_target_satiety"], 4000)

    def test_pending_cook_rechecks_only_food_at_ten_minutes(self):
        def food(cfg):
            self.events.append("food")
            return {"retry": self.house.maintain.call_count == 1}

        def wake(_, at):
            if self.wait.call_count == 1:
                self.assertEqual(at, self.now + timedelta(minutes=10))
                self.now = at
                return
            self.assertEqual(at, self.now + timedelta(minutes=20))
            raise StopRequested("结束")

        self.house.maintain.side_effect = food
        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(self.events, ["collect", "food", "orders", "market", "food"])

    def test_process_restart_resumes_order_and_run_once_always_performs_home(self):
        self.watch()
        self.now += timedelta(minutes=5)
        reopened = Ledger(self.base, reset_hour=4)
        self.addCleanup(reopened.db.close)
        self.db = reopened
        self.events.clear()
        self.watch()
        self.assertEqual(self.events, ["orders", "market"])
        self.events.clear()
        merchant_tool.run_daily(self.game, Mock(), self.db, self.cfg, watch=False)
        self.assertEqual(self.events, ["collect", "food", "orders", "market"])
        self.assertEqual(
            self.db.db.execute("SELECT COUNT(*) FROM actions").fetchone()[0], 0
        )

    def test_worker_restart_with_overdue_legacy_stages_first_finishes_order(self):
        origin = self.now
        self.now -= timedelta(minutes=35)
        for kind in ("home_claim", "cook"):
            self.db.finish(self.db.begin(kind, {}), "verified", "旧版同游戏日家园回执")
        self.now = origin

        def finish(**args):
            self.events.append("orders")
            if self.orders.call_count == 1:
                self.assertTrue(args["maintenance_due"]())
                self.events.append("submitted")
                return None
            return self.empty

        self.orders.side_effect = finish
        self.watch()
        self.assertEqual(
            self.events, ["orders", "submitted", "collect", "food", "orders", "market"]
        )

    def test_game_reset_reopens_both_home_stages_and_orders(self):
        self.now = self.now.replace(hour=3, minute=54)

        def wake(_, at):
            if self.wait.call_count == 1:
                self.assertEqual((at.hour, at.minute), (4, 1))
                self.now = at
                return
            raise StopRequested("结束")

        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(self.events, ["collect", "food", "orders", "market"] * 2)
        self.assertEqual(
            self.db.db.execute("SELECT COUNT(*) FROM home_maintenance").fetchone()[0], 4
        )

    def test_legacy_migration_ignores_unverified_receipts_and_unrelated_days(self):
        old_path = self.base / "old"
        old_path.mkdir()
        with closing(sqlite3.connect(old_path / "merchant.sqlite")) as old, old:
            old.execute(
                "CREATE TABLE actions(id INTEGER PRIMARY KEY, day TEXT, time TEXT, kind TEXT, status TEXT, payload TEXT, detail TEXT)"
            )
            for idx, (stage, when, status) in enumerate(
                [
                    ("cook", self.now - timedelta(days=1), "verified"),
                    ("home_claim", self.now - timedelta(minutes=5), "verified"),
                    ("cook", self.now - timedelta(minutes=3), "verified"),
                    ("food_claim", self.now, "pending"),
                ]
            ):
                old.execute(
                    "INSERT INTO actions VALUES(?,?,?,?,?,'{}','')",
                    (idx, self.db.day_at(when), when.isoformat(), stage, status),
                )
        db = Ledger(old_path, reset_hour=4)
        self.addCleanup(db.db.close)
        self.assertEqual(
            db.home_checks(db.day),
            {
                "collect": self.now + timedelta(minutes=25),
                "food": self.now + timedelta(minutes=7),
            },
        )
        self.assertEqual(db.db.execute("SELECT COUNT(*) FROM actions").fetchone()[0], 4)
        self.assertEqual(
            db.db.execute(
                "SELECT COUNT(completed_at) FROM home_maintenance"
            ).fetchone()[0],
            0,
        )

    def test_dispatch_only_still_runs_collection_stage(self):
        self.cfg.update(daily_building=False, daily_ranch=False, daily_food=False)
        self.watch()
        self.assertEqual(self.events, ["collect", "orders", "market"])

    def test_seed_only_still_runs_collection_stage(self):
        self.cfg.update(daily_building=False, daily_ranch=False, daily_food=False,
                        daily_dispatch=False, daily_seeds=True)
        self.watch()
        self.house.collect_daily.assert_called_once_with(self.cfg)

    def test_dispatch_uses_already_seen_orders_until_reset_without_board_visit(self):
        self.now = self.now.replace(hour=3, minute=20)
        cards = [
            dict(slot=1, name="采购", needs=[dict(item="兽灵之角", want=800, have=4)])
        ]
        observed = []
        self.house.collect_daily.side_effect = lambda _: observed.append(
            list(self.runners[-1].unsolved)
        )
        self.orders.side_effect = [dict(self.empty, orders=cards), self.empty]

        def wake(_, at):
            if self.wait.call_count == 3:
                raise StopRequested("结束")
            self.now = at

        self.wait.side_effect = wake
        self.watch()
        self.assertEqual(observed, [[], cards, []])
        self.assertEqual(self.orders.call_count, 2)

    def test_post_submission_yield_passes_exact_remaining_cards_to_dispatch(self):
        remaining = [dict(slot=3, name="兽灵之角采购", needs=[])]
        observed = []
        self.house.collect_daily.side_effect = lambda _: observed.append(
            list(self.runners[-1].unsolved)
        )

        def orders(**kw):
            if self.orders.call_count == 1:
                self.now += timedelta(minutes=31)
                self.assertTrue(kw["maintenance_due"]())
                self.runners[-1].unsolved = remaining
                return None
            return self.empty

        self.orders.side_effect = orders
        self.watch()
        self.assertEqual(observed, [[], remaining])


if __name__ == "__main__":
    unittest.main()

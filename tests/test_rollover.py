import copy
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import merchant_tool
from merchant.engine import GameDayChanged, ReceiptPending, Runner
from merchant.field import Field, Marker
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCRUnavailable
from merchant.store import GAME_ZONE, Ledger, next_game_reset
from merchant.strategy import policy
from merchant.window import FocusLost, Game, StopRequested, Stopped


class RolloverTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 1, 3, 55, tzinfo=GAME_ZONE)
        self.clock = Mock()
        self.clock.now.side_effect = lambda tz=None: self.now.astimezone(tz)
        self.clock.fromisoformat.side_effect = datetime.fromisoformat
        stack = ExitStack()
        self.addCleanup(stack.close)
        for module in ("merchant.store", "merchant.engine", "merchant_tool"):
            stack.enter_context(patch(module + ".datetime", self.clock))
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        self.db = Ledger(folder, reset_hour=4)
        self.addCleanup(self.db.db.close)
        self.cfg = dict(
            policy({}),
            auto_refresh=False,
            daily_sell=False,
            daily_food=False,
            daily_building=False,
            daily_seeds=False,
            daily_ranch=False,
            daily_dispatch=False,
        )
        self.game = Mock()
        self.reader = Mock()
        self.card = dict(
            slot=0,
            name="换日新订单",
            reward=15000,
            tier="普通",
            state="提交订单",
            needs=[dict(item="红果", want=10, have=10, center=1058)],
        )

    def test_normal_watch_entry_wakes_for_new_board_and_submits_new_order(self):
        # Yesterday's exhausted local refresh quota deliberately differs from today's.
        self.db.finish(self.db.begin("refresh", {"remaining": 1}), "verified", "测试")
        day_one = dict(scene="orders", quota=(0, 15), orders=[], balance=200, refresh=0)
        day_two = dict(
            scene="orders", quota=(1, 15), orders=[self.card], balance=200, refresh=6
        )
        days = {"2026-11-30": day_one, "2026-12-01": day_two}
        runners = []

        def make_runner(game, reader, db, cfg):
            runner = Runner(game, reader, db, cfg)
            runner.page = Mock()
            runner.nav.go = Mock()
            runner.board = Mock(
                side_effect=lambda slot=None: copy.deepcopy(days[db.day])
            )
            reader.read.side_effect = lambda *args: copy.deepcopy(days[db.day])

            def submit(x, y):
                self.assertEqual((x, y), (1054, 786))
                self.assertEqual(db.day, "2026-12-01")
                self.assertEqual(db.count("refresh"), 0)
                day_two.update(quota=(0, 15), orders=[], balance=15200)

            runner.facility.click = Mock(side_effect=submit)
            runners.append(runner)
            return runner

        def wake(game, when):
            if len(runners) == 1:
                self.assertEqual(when, datetime(2026, 12, 1, 4, 1, tzinfo=GAME_ZONE))
                self.now = when
            else:
                raise StopRequested("测试结束")

        console = io.StringIO()
        with (
            patch.object(merchant_tool, "Ledger", return_value=self.db),
            patch.object(merchant_tool, "Game", return_value=self.game),
            patch.object(merchant_tool, "OCR"),
            patch.object(merchant_tool, "Reader", return_value=self.reader),
            patch.object(merchant_tool, "policy", return_value=self.cfg),
            patch.object(merchant_tool, "Runner", side_effect=make_runner),
            patch.object(merchant_tool, "wait_for_daily_check", side_effect=wake),
            redirect_stdout(console),
            self.assertRaises(StopRequested),
        ):
            merchant_tool.main(["watch"])
        self.assertEqual(len(runners), 2)
        runners[0].facility.click.assert_not_called()
        runners[1].facility.click.assert_called_once()
        runners[1].nav.go.assert_called_once_with("hub")
        self.assertEqual(self.db.count("submit"), 1)
        self.assertIsNone(self.db.pending())
        self.assertIn("2026-11-30 · 首个完整看板 0/15", console.getvalue())
        self.assertIn(
            "2026-12-01 · 首个完整看板 1/15 · 免费刷新 6 · 订单 1. 换日新订单",
            console.getvalue(),
        )

    def test_scanning_across_reset_discards_mixed_prices_and_stale_reservations(self):
        runner = Runner(self.game, self.reader, self.db, self.cfg)
        runner.page = Mock()
        runner.facility.click = Mock()

        def pages():
            for name in ("昨日商品", "次日商品"):
                yield {
                    "products": [
                        {"name": name, "price": 20, "qty": 100, "rise": 35, "y": 400}
                    ]
                }
                self.now += timedelta(minutes=6)

        runner.pages = pages
        with self.assertRaises(GameDayChanged):
            runner.market(False, execute=True)
        self.assertEqual(
            self.db.db.execute("SELECT COUNT(*) FROM quotes").fetchone()[0], 0
        )
        runner.facility.click.assert_not_called()

    def test_market_retry_with_no_orders_respects_confirmed_week_limit(self):
        self.now = self.now.replace(hour=12)
        empty = {"refresh": 5, "orders": [], "refresh_used": 1, "refresh_available": 5}
        for report, due in (
            (
                {"paused": "无法读取周额度", "retry": True},
                self.now + timedelta(minutes=10),
            ),
            (
                {"paused": "剩余周额度不足"},
                next_game_reset(self.now, 4) + timedelta(minutes=1),
            ),
        ):
            with self.subTest(report=report):
                runner = Mock(run_day=self.db.day, unsolved=[])
                runner.orders.return_value = empty
                runner.market.return_value = report
                with (
                    patch.object(merchant_tool, "Runner", return_value=runner),
                    patch.object(
                        merchant_tool,
                        "wait_for_daily_check",
                        side_effect=StopRequested("测试结束"),
                    ) as wait,
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(StopRequested),
                ):
                    merchant_tool.run_daily(
                        self.game,
                        self.reader,
                        self.db,
                        dict(self.cfg, daily_sell=True),
                        watch=True,
                    )
                wait.assert_called_once_with(self.game, due)

    def test_ocr_outage_waits_with_pending_receipt_and_never_replays_it(self):
        self.now = self.now.replace(hour=12)
        self.db.begin("refresh", {"slot": 1, "remaining": 5})
        outage = Mock(run_day=self.db.day)
        outage.reconcile.side_effect = OCRUnavailable("工作进程再次超时")
        recovered = Mock(run_day=self.db.day)
        recovered.reconcile.side_effect = ReceiptPending("已恢复识别，仍无确凿回执")
        with (
            patch.object(merchant_tool, "Runner", side_effect=[outage, recovered]),
            patch.object(merchant_tool, "wait_for_daily_check") as wait,
            redirect_stdout(io.StringIO()),
            self.assertRaises(ReceiptPending),
        ):
            merchant_tool.run_daily(
                self.game, self.reader, self.db, self.cfg, watch=True
            )
        wait.assert_called_once_with(self.game, self.now + timedelta(minutes=10))
        self.assertIsNotNone(self.db.pending())
        outage.orders.assert_not_called()
        recovered.orders.assert_not_called()

    def test_deferred_home_task_still_runs_orders_and_market(self):
        self.now = self.now.replace(hour=12)
        runner = Mock(run_day=self.db.day, unsolved=[])
        runner.orders.return_value = dict(
            refresh=5, orders=[], refresh_used=1, refresh_available=5
        )
        runner.market.return_value = {}
        house = Mock()
        house.collect_daily.return_value = {"ranch": "已收取"}
        house.maintain.side_effect = SceneUnavailable("未识别餐桌")
        with (
            patch.object(merchant_tool, "Runner", return_value=runner),
            patch.object(merchant_tool, "Home", return_value=house),
            patch.object(
                merchant_tool,
                "wait_for_daily_check",
                side_effect=StopRequested("测试结束"),
            ) as wait,
            redirect_stdout(io.StringIO()),
            self.assertRaises(StopRequested),
        ):
            merchant_tool.run_daily(
                self.game,
                self.reader,
                self.db,
                dict(self.cfg, daily_food=True, daily_sell=True),
                watch=True,
            )
        runner.orders.assert_called_once()
        runner.market.assert_called_once_with(False, execute=True)
        wait.assert_called_once_with(self.game, self.now + timedelta(minutes=10))

    def test_old_refresh_cannot_be_verified_by_new_day_counter(self):
        payload = dict(card=self.card, slot=0, remaining=6, quota=(1, 15), balance=200)
        action = self.db.begin("refresh", payload)
        self.now += timedelta(minutes=10)
        runner = Runner(self.game, self.reader, self.db, self.cfg)
        changed = dict(self.card, name="另一张订单")
        self.reader.read.return_value = dict(
            scene="orders", orders=[changed], refresh=5, quota=(1, 15), balance=200
        )
        with self.assertRaisesRegex(Stopped, "待核对"):
            runner.reconcile()
        self.assertEqual(self.db.pending()["id"], action)
        self.assertEqual(self.db.count("refresh"), 0)

    def gather_replay(self):
        runner = Runner(self.game, self.reader, self.db, self.cfg, log=Mock())
        field = Field(runner.nav, self.db, runner.log)
        field.combat = Mock()
        field.tracking = Mock(return_value=(object(), 7))
        field.approach = Mock(return_value={"prompt": True})
        field.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )
        field.pick_prompt = Mock(return_value=(object(), False))
        field.next_field_marker = Mock(return_value=Marker(1500, 620, 20))
        entry = {"name": "月麻", "owned": "8"}
        field.select = Mock(return_value=(object(), entry))
        field.detail = Mock(return_value=dict(entry))
        runner.nav.wait = Mock(return_value=(object(), "catalog"))
        return runner, field

    def test_old_batch_stops_before_another_f_and_verifies_durable_inventory(self):
        runner, field = self.gather_replay()
        self.game.hold.side_effect = lambda *args: setattr(
            self, "now", self.now.replace(hour=4)
        )
        with (
            patch("merchant.engine.Field", return_value=field),
            self.assertRaises(GameDayChanged),
        ):
            runner.gather_shortage(SimpleNamespace(item="月麻", missing=4))
        self.game.hold.assert_called_once_with("F", 0.10)
        field.select.assert_called_once_with("月麻")
        field.detail.assert_called_once()
        self.reader.read.assert_not_called()
        self.assertIsNone(self.db.pending())
        row = self.db.db.execute("SELECT day,status,detail FROM actions").fetchone()
        self.assertEqual((row["day"], row["status"]), ("2026-11-30", "verified"))
        self.assertIn("月麻 库存 7 → 8", row["detail"])

    def test_expired_order_before_first_pick_creates_no_receipt(self):
        runner, field = self.gather_replay()

        def reach(*args):
            self.now = self.now.replace(hour=4)
            return {"prompt": True}

        field.approach.side_effect = reach
        with (
            patch("merchant.engine.Field", return_value=field),
            self.assertRaises(GameDayChanged),
        ):
            runner.gather_shortage(SimpleNamespace(item="月麻", missing=4))
        self.game.hold.assert_not_called()
        field.select.assert_not_called()
        self.assertEqual(
            self.db.db.execute("SELECT count(*) FROM actions").fetchone()[0], 0
        )

    def test_reset_during_first_pick_ledger_write_cancels_without_an_f(self):
        runner, field = self.gather_replay()
        begin = self.db.begin

        def cross_reset(*args):
            number = begin(*args)
            self.now = self.now.replace(hour=4)
            return number

        with (
            patch("merchant.engine.Field", return_value=field),
            patch.object(self.db, "begin", side_effect=cross_reset),
            self.assertRaises(GameDayChanged),
        ):
            runner.gather_shortage(SimpleNamespace(item="月麻", missing=4))
        self.game.hold.assert_not_called()
        field.select.assert_not_called()
        self.assertEqual(
            self.db.db.execute("SELECT status FROM actions").fetchone()[0], "cancelled"
        )

    def test_reset_during_last_stock_read_requires_two_new_catalogue_frames(self):
        runner, field = self.gather_replay()
        stock = {"name": "月麻", "owned": "8"}

        def read_stock(item):
            self.now = self.now.replace(hour=4)
            return object(), dict(stock)

        field.select.side_effect = read_stock
        with (
            patch("merchant.engine.Field", return_value=field),
            self.assertRaises(GameDayChanged),
        ):
            runner.gather_shortage(SimpleNamespace(item="月麻", missing=1))
        self.game.hold.assert_called_once_with("F", 0.10)
        self.assertEqual(field.select.call_count, 2)
        field.detail.assert_called_once()
        self.assertIsNone(self.db.pending())

    def test_new_runner_recovers_old_pick_only_from_same_material_and_stock(self):
        self.db.begin("field_gather", dict(item="月麻", before=7, points=6))
        self.now = self.now.replace(hour=4)
        runner, field = self.gather_replay()
        with patch("merchant.engine.Field", return_value=field):
            for bad in ({"name": "红果", "owned": "8"}, {"name": "月麻", "owned": "9"}):
                field.detail.return_value = bad
                with self.assertRaises(ReceiptPending):
                    runner.reconcile()
                self.assertIsNotNone(self.db.pending())
            field.detail.return_value = {"name": "月麻", "owned": "8"}
            runner.reconcile()
        self.assertIsNone(self.db.pending())
        self.reader.read.assert_not_called()
        self.game.hold.assert_not_called()

    def test_expired_receipt_with_repeated_zero_gain_releases_without_a_retry(self):
        self.db.begin("field_gather", dict(item="月麻", before=7, points=4))
        self.now = self.now.replace(hour=4)
        runner, field = self.gather_replay()
        stock = {"name": "月麻", "owned": "7"}
        field.select.return_value = (object(), stock)
        field.detail.return_value = dict(stock)
        with patch("merchant.engine.Field", return_value=field):
            runner.reconcile()
        self.assertEqual(field.select.call_count, 2)
        self.assertEqual(field.detail.call_count, 2)
        self.assertIsNone(self.db.pending())
        row = self.db.db.execute("SELECT status,detail FROM actions").fetchone()
        self.assertEqual(row["status"], "cancelled")
        self.assertIn("无净增", row["detail"])
        self.reader.read.assert_not_called()
        self.game.hold.assert_not_called()

    def test_prior_day_submit_needs_wallet_evidence(self):
        payload = dict(card=self.card, slot=0, quota=(2, 15), balance=200)
        self.db.begin("submit", payload)
        self.now += timedelta(minutes=10)
        runner = Runner(self.game, self.reader, self.db, self.cfg)
        state = dict(scene="orders", orders=[], refresh=6, quota=(1, 15), balance=200)
        self.reader.read.return_value = state
        with self.assertRaisesRegex(Stopped, "待核对"):
            runner.reconcile()
        state["balance"] = 15200
        runner.reconcile()
        self.assertIsNone(self.db.pending())
        self.assertEqual(self.db.count("submit"), 0)

    def test_no_transaction_dispatched_just_before_reset(self):
        self.now = next_game_reset(self.now, 4) - timedelta(seconds=3)
        runner = Runner(self.game, self.reader, self.db, self.cfg)
        runner.facility.click = Mock()
        self.game.sleep.side_effect = lambda seconds: setattr(
            self, "now", self.now + timedelta(seconds=seconds)
        )
        with self.assertRaises(GameDayChanged):
            runner.transact("refresh", {}, (1, 1))
        runner.facility.click.assert_not_called()
        self.assertIsNone(self.db.pending())

    def test_idle_watch_waits_for_foreground_without_focusing_it(self):
        self.game.foreground.side_effect = [False, False, True]
        with patch("merchant_tool.time.sleep"), redirect_stdout(io.StringIO()):
            merchant_tool.wait_for_daily_check(self.game, self.now)
        self.game.focus.assert_not_called()
        self.game.check.assert_called_once()
        self.assertGreaterEqual(self.game.check_stop.call_count, 2)

    def test_initial_focus_timeout_uses_watch_foreground_recovery(self):
        with (
            patch("merchant.window.user32") as win,
            patch("merchant.window.time.sleep"),
        ):
            game = Game()
            win.GetForegroundWindow.return_value = 0
            with self.assertRaises(FocusLost):
                game.focus()

    def test_replaced_client_window_is_only_adopted_during_idle_wait(self):
        game = Game.__new__(Game)
        game.hwnd = 11
        with patch("merchant.window.user32") as win:
            win.FindWindowW.return_value = 22
            win.GetForegroundWindow.return_value = 22
            win.IsIconic.return_value = False
            self.assertFalse(game.foreground())
            win.FindWindowW.assert_not_called()
            self.assertTrue(game.foreground(reconnect=True))
            self.assertEqual(game.hwnd, 22)
            win.SetForegroundWindow.assert_not_called()

    def test_only_watch_holds_system_awake_and_releases_it_on_exit(self):
        for command, stop in (("run", False), ("watch", False), ("watch", True)):
            with self.subTest(command=command, stop=stop), ExitStack() as stack:
                for key, result in (
                    ("Ledger", self.db),
                    ("Game", self.game),
                    ("OCR", Mock()),
                    ("Reader", self.reader),
                    ("policy", self.cfg),
                ):
                    stack.enter_context(
                        patch.object(merchant_tool, key, return_value=result)
                    )
                request = stack.enter_context(
                    patch(
                        "merchant.window.kernel32.SetThreadExecutionState",
                        return_value=0x80000000,
                    )
                )

                def daily(*args, watch, read_food_target=None):
                    self.assertEqual(watch, command == "watch")
                    if watch:
                        self.assertIs(read_food_target, merchant_tool.food_target)
                        request.assert_called_once_with(0x80000001)
                    else:
                        self.assertIsNone(read_food_target)
                        request.assert_not_called()
                    if stop:
                        raise StopRequested("测试停止驻留")

                stack.enter_context(
                    patch.object(merchant_tool, "run_daily", side_effect=daily)
                )
                if stop:
                    with self.assertRaises(StopRequested):
                        merchant_tool.main([command])
                else:
                    merchant_tool.main([command])
                self.assertEqual(
                    [call.args[0] for call in request.call_args_list],
                    [0x80000001, 0x80000000] if command == "watch" else [],
                )

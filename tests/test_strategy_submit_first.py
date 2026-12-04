import unittest
from types import SimpleNamespace
from unittest.mock import ANY, DEFAULT, Mock, call, patch

import merchant_tool

from merchant.engine import Runner
from merchant.facility import Unavailable
from merchant.strategy import select_order


def order(slot, name, reward, have, want, button):
    return dict(
        slot=slot,
        name=name,
        reward=reward,
        tier="普通" if reward < 100000 else "高级",
        state=button,
        needs=[dict(item=name, have=have, want=want)],
    )


class SubmitFirstTests(unittest.TestCase):
    def setUp(self):
        self.cards = [
            order(0, "锋锐利喙", 15000, 40, 40, "提交订单"),
            order(1, "森镜木鼓", 160000, 0, 29, "材料不足"),
            order(2, "苔覆土壤", 15000, 133, 133, "提交订单"),
        ]

    def choose(self, **kwargs):
        return select_order(
            dict(orders=self.cards, refresh=2),
            dict(high_order_reward=100000, daily_refresh_limit=6),
            4,
            lambda _: True,
            **kwargs,
        )

    def test_submit_all_ready_cards_before_shortages_or_rerolls(self):
        for slot in [0, 2]:
            action, card, _ = self.choose(allow_quote_scan=True)
            self.assertEqual((action, card["slot"]), ("submit", slot))
            self.cards.remove(card)
        self.assertEqual(self.choose()[0], "supply")

    def test_ready_high_reward_first_and_skip_unconfirmed_button(self):
        self.cards[1].update(state="提交订单")
        self.cards[1]["needs"][0]["have"] = 29
        self.assertEqual(self.choose()[1]["slot"], 1)
        self.cards[1].update(state="材料不足")
        self.assertEqual(self.choose()[1]["slot"], 0)

    def test_refresh_command_preserves_fulfilled_cards(self):
        self.assertIsNone(self.choose(refresh_only=True))
        self.cards.append(order(3, "红果", 15000, 12, 400, "材料不足"))
        action, card, _ = self.choose(refresh_only=True)
        self.assertEqual((action, card["slot"]), ("refresh", 3))

    def field_runner(self):
        return SimpleNamespace(
            nav=Mock(),
            db=Mock(),
            log=Mock(),
            cfg={"maximum_actions_per_run": 100},
            tick=Mock(),
            check_day=Mock(),
            steps=0,
            field_yields={},
        )

    def test_long_gather_finishes_actual_shortage_without_board_visits(self):
        runner = self.field_runner()
        source = SimpleNamespace(item="月麻", missing=6)
        with patch("merchant.engine.Field") as field:
            field.return_value.run.side_effect = [
                dict(before=5, after=7, collected=2, points=2),
                dict(before=7, after=11, collected=4, points=4),
            ]
            result = Runner.gather_shortage(runner, source)
            self.assertEqual(
                result, dict(item="月麻", before=5, after=11, collected=6, points=6)
            )
            self.assertEqual(
                [c.kwargs["points"] for c in field.return_value.run.call_args_list],
                [6, 4],
            )
            self.assertTrue(
                all(
                    "checkpoint_at" not in c.kwargs
                    for c in field.return_value.run.call_args_list
                )
            )
            runner.nav.go.assert_not_called()

    def test_single_order_or_explicit_production_finishes_requested_quantity(self):
        runner = self.field_runner()
        source = SimpleNamespace(item="软木", missing=60)
        with patch("merchant.engine.Field") as field:
            field.return_value.run.side_effect = [
                dict(before=1, after=41, collected=40, points=4),
                dict(before=41, after=61, collected=20, points=2),
            ]
            Runner.gather_shortage(runner, source)
            self.assertEqual(
                [c.kwargs["points"] for c in field.return_value.run.call_args_list],
                [4, 2],
            )
            self.assertIn("尚缺 0", runner.log.call_args.args[0])

    def test_mixed_pick_evidence_updates_stock_but_preserves_last_trusted_yield(self):
        source = SimpleNamespace(item="硬木", missing=60)
        for flag in ("unconfirmed_yield", "unconfirmed_last_pick"):
            with self.subTest(flag=flag), patch("merchant.engine.Field") as field:
                runner = self.field_runner()
                runner.field_yields["硬木"] = 10
                field.return_value.run.side_effect = [
                    dict(before=5, after=45, collected=40, points=2, **{flag: True}),
                    dict(before=45, after=65, collected=20, points=2),
                ]
                result = Runner.gather_shortage(runner, source)
                self.assertEqual((result["collected"], result["after"]), (60, 65))
                self.assertEqual(
                    [c.kwargs["points"] for c in field.return_value.run.call_args_list],
                    [6, 2],
                )

    def test_large_order_batches_past_one_hundred_points_without_reopening_orders(self):
        runner = self.field_runner()
        stock = 7

        def gather(item, *, points, before_pick, **kwargs):
            nonlocal stock
            before = stock
            for _ in range(points):
                before_pick()
            stock += points
            return dict(before=before, after=stock, collected=points, points=points)

        with patch("merchant.engine.Field") as field:
            field.return_value.run.side_effect = gather
            result = Runner.gather_shortage(
                runner, SimpleNamespace(item="月麻", missing=250)
            )
            self.assertEqual(result["after"], 257)
            self.assertEqual(
                [c.kwargs["points"] for c in field.return_value.run.call_args_list],
                [100, 100, 50],
            )
        self.assertEqual(runner.tick.call_count, 3)
        self.assertEqual(runner.check_day.call_count, 250)
        runner.nav.go.assert_not_called()

    def test_interrupted_gather_reconciles_only_a_stable_increase_for_same_item(self):
        runner = self.field_runner()
        runner.g = Mock()
        runner.nav.wait.return_value = (object(), "catalog")
        previous = runner.nav.frame_observer
        first = {"name": "月麻", "owned": "8"}
        payload = {"item": "月麻", "before": 5, "points": 5}
        with patch("merchant.engine.Field") as factory:
            field = factory.return_value
            field.select.return_value = (object(), first)
            for observed in [dict(first, owned="5"), dict(first, name="红果")]:
                field.detail.return_value = observed
                self.assertFalse(Runner.recover_gather(runner, 73, payload))
                runner.db.finish.assert_not_called()
            field.detail.return_value = first
            self.assertTrue(Runner.recover_gather(runner, 73, payload))
            self.assertIn("库存 5 → 8", runner.db.finish.call_args.args[2])
            field.run.assert_not_called()
            self.assertIs(runner.nav.frame_observer, previous)

    def test_fulfillment_requires_actual_target_stock_before_returning(self):
        runner = self.field_runner()
        runner.cfg["production_wait_seconds"] = 15
        runner.facility = Mock()
        runner.gather_shortage = Mock()
        need = dict(item="月麻布", have=10, want=30)
        runner.facility.supply_to_target.return_value = dict(
            item="月麻布", before=10, after=13, target=13
        )
        with self.assertRaisesRegex(Unavailable, "仍未达到目标 30"):
            Runner.fulfill_need(runner, need)
        runner.facility.supply_to_target.return_value = dict(
            item="月麻布", before=10, after=30, target=30
        )
        self.assertEqual(Runner.fulfill_need(runner, need)["after"], 30)
        runner.nav.go.assert_not_called()

    def test_gather_command_passes_requested_point_count_for_each_material(self):
        with patch.multiple(
            merchant_tool,
            Game=DEFAULT,
            Ledger=DEFAULT,
            Runner=DEFAULT,
            OCR=DEFAULT,
            Reader=DEFAULT,
            Field=DEFAULT,
            Home=DEFAULT,
            show=DEFAULT,
        ) as app:
            field = app["Field"].return_value
            field.gather_points.return_value = dict(points=3)
            merchant_tool.main(["gather", "月麻", "--count", "3", "--next", "红果"], cfg={})
            self.assertEqual(
                field.gather_points.call_args_list,
                [call("月麻", 3, 3, True), call("红果", 3, 3, True)],
            )
            field.run.assert_not_called()

    def test_targeted_production_enters_once_and_returns_after_the_full_request(self):
        with patch.multiple(
            merchant_tool,
            Game=DEFAULT,
            Ledger=DEFAULT,
            Runner=DEFAULT,
            OCR=DEFAULT,
            Reader=DEFAULT,
            Home=DEFAULT,
            show=DEFAULT,
        ) as app:
            runner = app["Runner"].return_value
            need = dict(item="月麻布", have=10, want=30)
            runner.board.return_value = dict(
                orders=[dict(name="月麻布大量供应", slot=0, reward=15000, needs=[need])]
            )
            runner.fulfill_need.return_value = dict(
                item="月麻布", before=10, after=30, target=30
            )
            merchant_tool.main(["produce", "--slot", "1", "--count", "20"], cfg={})
            runner.board.assert_called_once_with(0)
            runner.fulfill_need.assert_called_once_with(
                need, limit=20, ingredient=None, absolute_target=ANY
            )
            runner.nav.go.assert_called_once_with("orders")

    def test_manual_production_keeps_original_stock_target_after_focus_loss(self):
        db, runner = Mock(), Mock()
        db.db.execute.return_value = []
        runner.db = db
        before = order(0, "月麻布", 15000, 10, 100, "材料不足")
        resumed = order(0, "月麻布", 15000, 18, 100, "材料不足")
        runner.board.side_effect = [dict(orders=[before]), dict(orders=[resumed])]
        targets = []

        def fulfill(need, *, limit, ingredient, absolute_target):
            targets.append(absolute_target(need["have"] + limit))
            if len(targets) == 1:
                raise merchant_tool.FocusLost("测试切离游戏")
            return dict(item=need["item"], before=need["have"], after=30, target=targets[-1])

        runner.fulfill_need.side_effect = fulfill
        args = SimpleNamespace(command="produce", slot=1, need=1, count=20, ingredient=None)
        with (
            patch.object(merchant_tool, "Runner", return_value=runner),
            patch.object(merchant_tool, "wait_after_focus_loss") as wait,
            patch.object(merchant_tool, "show") as show,
        ):
            game = Mock()
            merchant_tool.run_individual_task(game, Mock(), db, {}, args)

        self.assertEqual(targets, [30, 30])
        self.assertEqual(runner.reconcile.call_count, 2)
        wait.assert_called_once_with(game)
        runner.nav.go.assert_called_once_with("orders")
        show.assert_called_once_with(dict(item="月麻布", before=18, after=30, target=30))

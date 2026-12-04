import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from merchant.engine import BasicMaterialCancelled, Runner, market_source_removed
from merchant.sale_categories import SALE_CATEGORIES
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.task_events import record_steps
from tests.test_merchant import cart_frame


def product(name, **overrides):
    return dict(dict(name=name, price=20, qty=60, rise=35, x=1055, y=420), **overrides)


def events(stream):
    return [
        json.loads(line.split(" @step ", 1)[1])
        for line in stream.getvalue().splitlines()
    ]


class MarketEvents(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Ledger(Path(folder))
        self.addCleanup(self.db.db.close)
        self.runner = Runner(
            Mock(),
            Mock(),
            self.db,
            dict(
                policy({}),
                minimum_stack_income=1000,
                minimum_rise_percent=30,
                sale_only="",
            ),
            log=Mock(),
        )
        self.runner.page = Mock()
        self.stream = io.StringIO()

    def test_category_choices_filter_preview_and_execution_but_record_all_quotes(self):
        stacks = [product(name, rise=90) for name in (
            "森镜木鼓", "耀目的金沙南瓜", "优质玉米煎饼", "闪锡矿", "普通金沙南瓜",
            "臻品金麦", "黄金矿石", "耀目的金麦种子", "普通玉米粉", "未知摆件",
        )]
        runner = self.runner
        runner.pages = lambda: iter([dict(scene="market", products=stacks, week=(5, 5))])
        runner.facility.click = Mock()
        for selection, expected in (
            ((True, False, False, True, True), {"森镜木鼓", "耀目的金沙南瓜", "优质玉米煎饼"}),
            ((False, True, False, False, False), {"普通金沙南瓜", "臻品金麦", "普通玉米粉"}),
            ((False, False, True, False, False), {"闪锡矿"}),
            ((False, False, False, False, True), {"耀目的金沙南瓜"}),
            ((False, False, False, False, False), set()),
        ):
            runner.cfg.update(zip(SALE_CATEGORIES, selection))
            for execute in (False, True):
                with self.subTest(selection=selection, execute=execute):
                    report = runner.market(False, execute)
                    self.assertEqual(report["quotes"], len(stacks))
                    self.assertEqual({p["name"] for p in report["candidates"]}, expected)
            ores = runner.market(False, True, only="闪锡矿")["candidates"]
            self.assertEqual([ore["name"] for ore in ores], ["闪锡矿"] if "闪锡矿" in expected else [])
        self.assertEqual(self.db.db.execute("SELECT COUNT(*) FROM quotes").fetchone()[0], len(stacks))
        runner.facility.click.assert_not_called()

    def test_scan_streams_each_page_before_reading_the_next_and_explains_skips(self):
        sell = product("轻羽冠")
        held = product("订单材料")
        low = product("凝辉吊坠", qty=1)
        tied = product("报价冲突")
        clipped = product("半张商品", y=1130)
        runner = self.runner
        runner.unsolved = [
            dict(state="可提交", needs=[dict(item="订单材料", have=1, want=1)])
        ]

        def pages():
            self.assertIn("定位商品列表顶部", self.stream.getvalue())
            yield dict(scene="market", products=[sell, held, tied, clipped])
            self.assertIn(
                "第 1 屏读到 3 张完整商品卡，新增 3 种", self.stream.getvalue()
            )
            yield dict(scene="market", products=[sell, low, {**tied, "price": 19}])

        runner.pages = pages
        with record_steps(self.stream):
            result = runner.market(True, False)
        logs = events(self.stream)
        self.assertIn(
            "第 2 屏读到 3 张完整商品卡，新增 1 种，累计 4 种",
            [e["detail"] for e in logs],
        )
        filtered = next(
            e for e in logs if e["action"] == "筛选商品" and e["state"] == "成功"
        )
        for detail in (
            "已记录 3 种行情",
            "符合条件 1 组",
            "订单用料预留 1 种",
            "整组收入低于门槛 1 种",
            "多次报价不一致 1 种",
        ):
            self.assertIn(detail, filtered["detail"])
        self.assertEqual((result["quotes"], result["sold"]), (3, 0))
        self.assertEqual([card["name"] for card in result["candidates"]], ["轻羽冠"])
        self.assertEqual(logs[-1]["state"], "成功")
        runner.g.click.assert_not_called()

    def test_sale_events_follow_cart_amount_and_wallet_receipts(self):
        runner = self.runner
        stack = product("密文环饰")
        state = dict(
            scene="market",
            products=[stack, product("其他商品")],
            week=(0, 10000),
            max_mode=True,
            income=0,
            balance=100,
        )
        runner.pages = lambda: iter([state.copy()])
        runner.g.frame.side_effect = lambda: cart_frame(int(state["income"] > 0))
        runner.r.read.side_effect = lambda *_: state.copy()
        runner.r.sale_receipt.side_effect = lambda *_: state.copy()
        runner.r.scene.return_value = "market"
        runner.r.market_cart_fields.return_value = 1200, ("其他商品",)

        def click(x, y):
            if (x, y) == (stack["x"], stack["y"]):
                self.assertNotIn("提交出售", self.stream.getvalue())
                state.update(products=state["products"][1:], income=1200)
            else:
                self.assertEqual((x, y), (2110, 1165))
                self.assertIsNotNone(self.db.pending())
                self.assertIn("提交出售", self.stream.getvalue())
                self.assertNotIn("已核实成交", self.stream.getvalue())
                state.update(income=0, week=(1200, 10000), balance=1300)

        runner.facility.click = click
        with record_steps(self.stream), patch("merchant.engine.market_cart_icon_matches", return_value=True):
            result = runner.market(False, True, limit=1)
        self.assertEqual((result["sold"], self.db.count("sell")), (1, 1))
        log = events(self.stream)
        actions = [entry["action"] for entry in log]
        self.assertLess(actions.index("待售核对"), actions.index("提交出售"))
        self.assertIn(
            "密文环饰 ×60，单价 20，应收 1200",
            next(e["detail"] for e in log if e["action"] == "待售核对"),
        )
        self.assertEqual((log[-1]["action"], log[-1]["state"]), ("市场出售", "成功"))

    def test_changed_market_row_cannot_authorize_different_artwork_at_same_price(self):
        runner = self.runner
        runner.r.scene.return_value = "market"
        runner.g.frame.return_value = cart_frame(1)
        runner.r.market_cart_fields.return_value = 1200, ("其他商品",)
        runner.restore_market_cart = Mock()
        with patch("merchant.engine.market_cart_icon_matches", return_value=False):
            self.assertFalse(runner.verify_market_cart(
                cart_frame(), product("密文环饰"), dict(name="密文环饰", total=1200), ("密文环饰", "其他商品")
            ))
        runner.restore_market_cart.assert_called_once()
        runner.g.click.assert_not_called()

    def test_same_artwork_and_total_still_require_expected_neighbours(self):
        before = ("软木", "耀目的金麦", "普通金麦", "臻品金麦", "密文环饰")
        after = ("软木", "普通金麦", "臻品金麦", "密文环饰", "红果")
        self.assertTrue(market_source_removed(before, after, "耀目的金麦"))
        for wrong in (after[1:], ("软木", "", "臻品金麦", "密文环饰"),
                      ("其他商品",), tuple(reversed(after)), before):
            self.assertFalse(market_source_removed(before, wrong, "耀目的金麦"))

    def test_confirmed_material_cancellation_clears_own_cart_and_skips_same_item(self):
        stack = product("密文环饰")
        state = dict(scene="market", products=[stack], week=(0, 100000),
                     max_mode=True, income=0, balance=100)
        runner = self.runner
        runner.pages = lambda: iter([state])
        runner.g.frame.return_value = cart_frame()
        runner.r.read.return_value = state
        runner.facility.click = Mock()
        runner.verify_market_cart = Mock(return_value=True)
        runner.restore_market_cart = Mock()
        runner.transact = Mock(side_effect=BasicMaterialCancelled())
        result = runner.market(False, True)
        self.assertEqual(result["sold"], 0)
        runner.transact.assert_called_once()
        runner.restore_market_cart.assert_called_once_with(runner.g.frame.return_value, stack)

    def test_quota_skip_is_visible_in_gui_and_keeps_cli_output_unchanged(self):
        runner = self.runner
        runner.pages = lambda: iter(
            [dict(scene="market", products=[product("轻羽冠")], week=(999, 1000))]
        )
        with record_steps(self.stream):
            report = runner.market(False, True)
        last = events(self.stream)[-1]
        self.assertEqual(last["state"], "跳过")
        self.assertIn("剩余额度 1", last["detail"])
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(runner.market(False, True), report)
        self.assertEqual(stdout.getvalue(), "")
        runner.g.click.assert_not_called()

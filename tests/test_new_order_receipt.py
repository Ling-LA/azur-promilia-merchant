import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.engine import Runner, identity, verified
from merchant.facility import Unavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.vision import ROOT, Reader, order_boxes
from merchant.window import normalize_frame


class CommissionMaterialTests(unittest.TestCase):
    def identify(self, title, hint, material, *, index=0, blank=False, conflicting=False):
        needs = [dict(item="", have=0, want=29, center=1462, y=622)]
        if index:
            needs.insert(0, dict(item="软木", have=10, want=11, center=1350, y=622))
        card = dict(slot=1, name=title, reward=160000, tier="高级", state="材料不足", needs=needs)
        state = dict(scene="orders", orders=[card], quota=(1, 15), refresh=5)
        runner = Mock()
        runner.locate_order.return_value = state
        runner.r.read.return_value = state
        runner.facility.scene.return_value = runner.nav.scene.return_value = "details"
        runner.nav.wait.side_effect = [("detail", "details"), ("after", "orders")]
        runner.r.fields.return_value = {"name": material}
        runner.nav.labels.side_effect = [
            [(material, (1200, 512))],
            [("另一物品" if conflicting else material, (1200, 512))],
        ]
        icon = Image.new("RGB", (66, 65), "white")
        if not blank:
            icon.paste("brown", (18, 18, 47, 48))
        runner.r.order_item_picture.return_value = icon
        resolved = Runner.identify_order_material(runner, state, card, hint, index)
        if conflicting or blank:
            self.assertFalse(resolved)
            runner.r.remember_order_item.assert_not_called()
        else:
            self.assertEqual(resolved, material)
            runner.r.remember_order_item.assert_called_once_with(material, icon)
        self.assertEqual(runner.nav.click.call_args_list[0].args, (1462, 622))

    def test_special_title_and_abbreviation_use_the_actual_detail_name(self):
        self.identify("高级皮革工艺品", None, "皮革制品")
        self.identify("首饰盒大量委托", "首饰盒", "雕花首饰盒")

    def test_second_material_is_verified_individually(self):
        self.identify("工坊大采购", None, "皮革制品", index=1)

    def test_unreadable_or_conflicting_detail_does_not_teach_a_new_icon(self):
        self.identify("高级皮革工艺品", None, "皮革制品", blank=True)
        self.identify("首饰盒大量委托", "首饰盒", "雕花首饰盒", conflicting=True)


class SameOrderRefreshReceiptTests(unittest.TestCase):
    def setUp(self):
        card = dict(
            slot=0, name="高级皮革工艺品", reward=160000, tier="高级", reward_up=True,
            state="材料不足", refreshable=True,
            needs=[dict(item="拼色皮革风景画", have=0, want=35)],
        )
        self.payload = dict(
            slot=0, card=card, remaining=5, balance=596328, quota=[3, 15],
            order_card=json.dumps(identity(card), ensure_ascii=False), board_scroll=0,
        )
        self.state = dict(
            scene="orders", refresh=4, balance=596328, quota=(3, 15),
            orders=[copy.deepcopy(card), dict(card, slot=1), dict(card, slot=2)],
        )
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Ledger(Path(tmp))
        self.addCleanup(self.db.db.close)
        self.runner = Runner(Mock(), Mock(), self.db, {}, log=Mock())

    def test_328_records_one_spent_free_use_without_repeating_the_click(self):
        self.db.begin("refresh", self.payload)
        self.runner.r.read.side_effect = [self.state, copy.deepcopy(self.state)]
        self.runner.reconcile()
        self.assertIsNone(self.db.pending())
        detail = self.db.db.execute("SELECT detail FROM actions").fetchone()[0]
        self.assertIn("免费刷新 5 → 4", detail)
        self.assertIn("仍显示「高级皮革工艺品」及相同材料", detail)
        self.assertEqual(self.db.count("refresh"), 1)
        self.assertEqual(self.runner.g.frame.call_count, 2)
        self.runner.g.click.assert_not_called()

    def test_single_counter_change_without_complete_matching_observations_is_insufficient(self):
        card = self.state["orders"][0]
        for field, value in [
            ("refresh", 5), ("refresh", 3), ("refresh", None),
            ("quota", None), ("quota", (4, 15)), ("balance", None), ("balance", 596329),
            ("orders", self.state["orders"][:2]), ("orders", [card, card, card]),
            ("orders", [dict(card, refreshable=False), *self.state["orders"][1:]]),
            ("orders", [dict(card, tier="中级"), *self.state["orders"][1:]]),
            ("orders", [dict(card, needs=[dict(item="拼色皮革风景画", have=1, want=35)]),
                        *self.state["orders"][1:]]),
        ]:
            with self.subTest(field=field, value=value):
                self.assertFalse(verified("refresh", self.payload, dict(self.state, **{field: value})))
        self.assertFalse(verified("refresh", dict(self.payload, order_card=None), self.state))
        self.runner.r.read.return_value = dict(self.state, refresh=3)
        self.assertFalse(self.runner.receipt_matches("refresh", self.db.day, self.payload, self.state))
        self.assertFalse(self.runner.receipt_matches("refresh", "1999-01-01", self.payload, self.state))


class SparseRefreshReplay(unittest.TestCase):
    def test_unknown_title_189_recovers_from_batch_ocr_without_a_title_template(self):
        fixtures = ROOT / "tests/fixtures"
        with Image.open(fixtures / "refresh-189-sparse-board.webp") as image:
            frame = normalize_frame(image)
        with Image.open(fixtures / "refresh-189-title-native.png") as title:
            frame.paste(title, order_boxes(2)["name"][0][:2])
        ocr = OCR()
        self.addCleanup(ocr.close)
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reader = Reader(ocr, order_item_dir=base)
        del reader.order_titles["月麻大批收购"]
        with patch.object(
            reader, "independent_single_title", wraps=reader.independent_single_title
        ) as reread:
            state = reader.read(frame)
        reread.assert_called_once()
        self.assertEqual(
            [(c["slot"], c["name"]) for c in state["orders"]],
            [(1, "精鞣皮革大量供应"), (2, "月麻大批收购")],
        )
        self.assertEqual(
            state["orders"][1]["needs"],
            [dict(item="月麻", have=24, want=67, center=1865, y=622)],
        )

    def test_disagreement_truncated_text_and_material_conflicts_do_not_supply_a_name(
        self,
    ):
        reader = Reader(Mock())
        fixture = ROOT / "tests/fixtures/refresh-189-title-native.png"
        with Image.open(fixture) as title:
            cases = [
                ("", ["月麻大批收购", "汁石大批收购"]),
                ("", ["苔覆上壤大批收购", "，苔覆上壤大批收购", "", ""]),
                ("", ["大批收购", "大批收购", "月麻", "月麻"]),
                ("汁石", ["月麻大批收购", "月麻大批收购"]),
            ]
            for material, words in cases:
                with self.subTest(material=material, words=words):
                    reader.ocr.words.side_effect = [[(w, 0, 0, 40, 20)] for w in words]
                    self.assertIsNone(reader.independent_single_title(title, material))

    def test_receipt_189_reconciles_the_physical_third_slot_without_another_click(self):
        with Image.open(ROOT / "tests/fixtures/refresh-189-sparse-board.webp") as image:
            frame = normalize_frame(image)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            ocr = OCR()
            self.addCleanup(ocr.close)
            reader = Reader(ocr, order_item_dir=base / "icons")
            game = Mock()
            db = Ledger(base)
            try:
                runner = Runner(game, reader, db, {}, log=Mock())
                before = dict(
                    slot=2,
                    name="汁石大批收购",
                    state="材料不足",
                    tier="普通",
                    reward=15000,
                    reward_up=True,
                    needs=[dict(item="汁石", have=192, want=400, center=1865, y=622)],
                )
                payload = dict(
                    slot=2,
                    card=before,
                    quota=[2, 15],
                    balance=254919,
                    remaining=6,
                    board_scroll=0,
                )
                state = reader.read(frame)
                self.assertEqual(
                    (state["quota"], state["refresh"], state["balance"]),
                    ((2, 15), 5, 254919),
                )
                self.assertEqual(
                    [(c["slot"], c["name"]) for c in state["orders"]],
                    [(1, "精鞣皮革大量供应"), (2, "月麻大批收购")],
                )
                right = state["orders"][1]
                self.assertEqual(
                    right["needs"],
                    [dict(item="月麻", have=24, want=67, center=1865, y=622)],
                )
                self.assertTrue(verified("refresh", payload, state))
                moved_card = dict(right, slot=3)
                self.assertFalse(
                    verified(
                        "refresh",
                        payload,
                        dict(state, orders=[state["orders"][0], moved_card]),
                    )
                )
                self.assertFalse(
                    verified(
                        "refresh",
                        payload,
                        dict(state, orders=[state["orders"][0], before]),
                    )
                )
                db.begin("refresh", payload)
                game.frame.return_value = frame
                runner.reconcile()
                self.assertIsNone(db.pending())
                self.assertEqual(db.count("refresh"), 1)
                self.assertGreaterEqual(game.frame.call_count, 2)
                self.assertIn(
                    "汁石大批收购 → 月麻大批收购",
                    db.db.execute("SELECT detail FROM actions").fetchone()[0],
                )
                game.click.assert_not_called()
            finally:
                db.db.close()


class NewOrderReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.reader = Reader(self.ocr, order_item_dir=self.base / "icons")
        self.db = Ledger(self.base)
        self.addCleanup(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, self.db, {}, log=Mock())
        self.frame = self.photo("live-refresh-136")
        self.state = self.reader.read(self.frame)
        self.card = self.state["orders"][1]
        self.p = dict(
            slot=1,
            remaining=2,
            balance=485669,
            quota=[2, 15],
            board_scroll=0,
            card=dict(
                slot=1,
                name="精鞣皮革大量供应",
                reward=25000,
                state="材料不足",
                tier="中级",
                needs=[dict(item="精鞣皮革", have=6, want=73, center=1462, y=622)],
            ),
        )

    def photo(self, name):
        path = ROOT / "data/calibration" / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少实测截图 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_recovery_verifies_actual_new_card_without_click_or_filling_any_material(
        self,
    ):
        self.assertEqual(self.card["name"], "硬木板大量供应")
        self.assertEqual(self.card["needs"][0]["item"], "")
        self.assertEqual(self.state["quota"], (2, 15))
        self.assertEqual(self.state["refresh"], 1)
        self.assertEqual(self.state["balance"], 485669)
        self.db.begin("refresh", self.p)
        self.game.frame.return_value = self.frame
        self.runner.reconcile()
        self.assertIsNone(self.db.pending())
        self.assertEqual(self.db.count("refresh"), 1)
        self.assertGreaterEqual(self.game.frame.call_count, 2)
        self.game.click.assert_not_called()
        self.assertIn(
            "精鞣皮革大量供应 → 硬木板大量供应",
            self.db.db.execute("SELECT detail FROM actions").fetchone()[0],
        )

    def test_special_titles_and_multi_material_commissions_keep_their_actual_materials(
        self,
    ):
        frame = self.photo("orders")
        with patch.object(
            self.reader,
            "independent_single_title",
            side_effect=AssertionError("已核实的标题无需额外OCR"),
        ):
            cards = self.reader.read(frame)["orders"]
        self.assertEqual(
            (cards[0]["name"], [n["item"] for n in cards[0]["needs"]]),
            ("高级镜铁工艺品", ["公正之仪摆件"]),
        )
        self.assertEqual(
            (cards[1]["name"], [n["item"] for n in cards[1]["needs"]]),
            ("烟花工坊大采购", ["闪硝矿", "苍火黄矿"]),
        )

    def test_changed_wallet_quota_or_ambiguous_one_character_title_does_not_pass(self):
        for key, value in [("quota", (1, 15)), ("refresh", 2), ("balance", 485668)]:
            self.assertFalse(
                verified("refresh", self.p, dict(self.state, **{key: value}))
            )
        for title in ["新订单", "精揉皮革大量供应", "精鞣皮革大量供应"]:
            state = copy.deepcopy(self.state)
            state["orders"][1]["name"] = title
            self.assertFalse(verified("refresh", self.p, state))
        state = copy.deepcopy(self.state)
        state["orders"][1]["state"] = "材料数量未识别"
        self.assertFalse(verified("refresh", self.p, state))

    def test_different_second_frame_or_day_is_insufficient(self):
        self.game.frame.return_value = self.frame
        self.runner.r = Mock()
        state = copy.deepcopy(self.state)
        state["orders"][1]["needs"][0]["want"] = 74
        self.runner.r.read.return_value = state
        self.assertFalse(
            self.runner.receipt_matches("refresh", self.db.day, self.p, self.state)
        )
        self.assertFalse(
            self.runner.receipt_matches("refresh", "1999-01-01", self.p, self.state)
        )

    def test_future_single_item_opens_only_its_material_and_learns_only_after_both_reads(
        self,
    ):
        detail = self.photo("hardwood-order-detail")
        self.runner.locate_order = Mock(return_value=self.state)
        self.runner.nav.click = Mock()
        self.runner.nav.wait = Mock(
            side_effect=[(detail, "details"), (self.frame, "orders")]
        )
        self.game.frame.side_effect = [self.frame, detail]
        self.assertTrue(
            self.runner.identify_order_material(self.state, self.card, "硬木板")
        )
        self.assertEqual(
            [c.args for c in self.runner.nav.click.call_args_list],
            [(1462, 622), (2105, 470)],
        )
        restarted = Reader(self.ocr, order_item_dir=self.base / "icons")
        self.assertEqual(
            restarted.read(self.frame)["orders"][1]["needs"][0]["item"], "硬木板"
        )

    def test_conflicting_detail_or_new_icon_never_teaches_the_title_guess(self):
        detail = self.photo("hardwood-order-detail")
        self.runner.locate_order = Mock(return_value=self.state)
        self.runner.nav.click = Mock()
        self.runner.nav.wait = Mock(
            side_effect=[(detail, "details"), (self.frame, "orders")]
        )
        self.game.frame.side_effect = [self.frame, detail]
        self.runner.r = Mock(wraps=self.reader)
        self.runner.r.fields.side_effect = [{"name": "硬木板"}, {"name": "软木板"}]
        self.runner.nav.labels = Mock(return_value=[("软木板", (1400, 510))])
        self.assertFalse(
            self.runner.identify_order_material(self.state, self.card, "硬木板")
        )
        self.assertFalse((self.base / "icons" / "硬木板.png").exists())

    def test_normal_orders_learns_new_material_and_enters_supply_without_second_board_scan(
        self,
    ):
        detail = self.photo("hardwood-order-detail")
        runner = self.runner
        runner.cfg = dict(policy(), auto_refresh=False)
        runner.page = Mock()
        runner.nav.go = Mock()
        active = [self.frame]

        def click(x, y):
            if (x, y) == (1462, 622):
                active[0] = detail
            elif (x, y) == (2105, 470):
                active[0] = self.frame
            else:
                self.fail(f"意外点击 {(x, y)}")

        runner.nav.click = Mock(side_effect=click)
        runner.nav.wait = Mock(
            side_effect=lambda expected: (active[0], next(iter(expected)))
        )
        self.game.frame.side_effect = lambda: active[0]

        def scan():
            current = runner.read()
            runner.board_view = current
            runner.slot_positions = {0: 0, 1: 0}
            return current

        runner.board = Mock(side_effect=scan)
        runner.reopen_order_view = lambda _: runner.read()

        class EnteredHardwood(Exception):
            pass

        def supply(need):
            if need["item"] == "月麻布":
                raise Unavailable("本轮暂缓")
            self.assertEqual(
                (need["item"], need["have"], need["want"]), ("硬木板", 0, 73)
            )
            raise EnteredHardwood

        runner.fulfill_need = supply
        with self.assertRaises(EnteredHardwood):
            runner.orders()
        runner.board.assert_called_once()
        self.assertEqual(runner.nav.click.call_count, 2)

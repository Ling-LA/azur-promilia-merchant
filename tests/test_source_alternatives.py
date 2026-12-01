import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from merchant.facility import (
    Facility,
    NoUsableSource,
    SourceEmpty,
    SourceNotListed,
    Unavailable,
    source_key,
)
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Stopped


class SourceAlternatives(unittest.TestCase):
    item = "完整的兽皮"
    top = "家园-投食点"
    second = "家园·牧场"
    area = "区域采集"

    def menu(self, labels, outcomes):
        fac = self.fac = Facility(Mock(), Mock(), Mock())
        fac.nav = Mock()
        fac.ledger.pending.return_value = None
        self.entries = []
        self.stock = 14
        self.state = "orders"
        self.current = None
        frame = Image.new("RGB", (2560, 1440), "white")
        self.labels = dict(zip((-36, 32, 100, 168), labels))
        arrow = Image.fromarray(fac.refs["source_arrow"].astype("uint8")).resize(
            (49, 50)
        )
        for offset in self.labels:
            frame.paste(arrow, (1885, 762 + offset))

        def label_at(offset):
            key = min(self.labels, key=lambda k: abs(k - offset))
            self.assertLessEqual(abs(key - offset), 3)
            return self.labels[key]

        def click(x, y):
            if (x, y) == (1000, 622):
                self.assertEqual(self.state, "orders")
                self.state = "details"
            elif (x, y) == (2491, 60):
                self.assertEqual(self.state, "gather")
                self.state = "details"
            elif x == 1908:
                self.assertEqual(self.state, "details")
                self.current = label_at(y - 786)
                self.entries.append(self.current)
                self.state = "world" if self.current == self.area else "gather"
            else:
                self.fail((self.state, x, y))

        def collect(frame, item, scene, *, before, parents):
            self.assertEqual(
                (before, item, scene, parents), (self.stock, self.item, "gather", ())
            )
            answer = outcomes[self.current]
            if answer == "not_listed":
                raise SourceNotListed(
                    item, self.current, f"{self.current}完整清单未列出{item}"
                )
            if answer == "empty":
                raise SourceEmpty(f"{self.current}暂无目标产物")
            if isinstance(answer, Exception):
                raise answer
            self.stock += answer

        def station_stock(item, has_area):
            self.state = "details"
            return self.stock

        fac.click = Mock(side_effect=click)
        fac.game.frame.return_value = frame
        fac.scene = Mock(side_effect=lambda frame: self.state)
        fac.reader.fields.side_effect = lambda frame, fields: {
            k: self.item if k == "item" else label_at(k) for k in fields
        }
        fac.nav.wait.side_effect = lambda expected: (frame, self.state)
        fac.take_station_output = Mock(side_effect=collect)
        fac.station_stock = Mock(side_effect=station_stock)
        self.gather = Mock(side_effect=self.pick)

    def pick(self, source):
        if self.state != "world":
            # Field.run opens the confirmed material from the catalogue.
            self.assertIn(self.state, {"gather", "details"})
            self.entries.append(self.area)
        self.assertEqual(
            (source.item, source.target, source.missing),
            (self.item, 40, 40 - self.stock),
        )
        before, self.stock = self.stock, source.target
        return dict(item=self.item, before=before, after=self.stock)

    def supply(self):
        return self.fac.supply_to_target(
            dict(item=self.item, have=self.stock, want=40, center=1000),
            1,
            gather=self.gather,
            check_day=Mock(),
            log=Mock(),
        )

    def test_station_excluded_by_complete_list_then_other_station_supplies_the_full_target(
        self,
    ):
        self.menu(
            [self.top, self.second, self.area],
            {self.top: "not_listed", self.second: 26},
        )
        self.assertEqual(
            self.supply(), dict(item=self.item, before=14, after=40, target=40)
        )
        self.assertEqual(self.entries, [self.top, self.second])
        self.assertEqual(self.fac.preferred_sources[self.item], source_key(self.second))
        # On a subsequent order prefer the station whose stock actually increased.
        self.stock = 14
        self.state = "orders"
        self.supply()
        self.assertEqual(self.entries, [self.top, self.second, self.second])
        self.gather.assert_not_called()
        self.fac.nav.go.assert_not_called()

    def test_two_stations_supply_partial_quantities_then_area_supplies_only_remaining_stock(
        self,
    ):
        self.menu([self.top, self.second, self.area], {self.top: 3, self.second: 10})
        self.assertEqual(
            self.supply(), dict(item=self.item, before=14, after=40, target=40)
        )
        self.assertEqual(self.entries, [self.top, self.second, self.area])
        self.assertEqual(self.gather.call_args.args[0].missing, 13)
        self.fac.nav.go.assert_not_called()

    def test_empty_station_then_proven_negative_then_area(self):
        self.menu(
            [self.top, self.second, self.area],
            {self.top: "empty", self.second: "not_listed"},
        )
        self.assertEqual(self.supply()["after"], 40)
        self.assertEqual(self.entries, [self.top, self.second, self.area])

    def test_every_named_home_must_be_checked_before_confirming_no_usable_source(self):
        self.menu(
            [self.top, "家园·投食点", self.second],
            {self.top: "not_listed", self.second: "not_listed"},
        )
        with self.assertRaises(NoUsableSource) as caught:
            self.supply()
        self.assertEqual(self.entries, [self.top, self.second])
        self.assertIn(self.top, str(caught.exception))
        self.assertIn(self.second, str(caught.exception))
        self.gather.assert_not_called()

    def test_temporarily_empty_source_keeps_the_order_eligible(self):
        self.menu(
            [self.top, self.second], {self.top: "empty", self.second: "not_listed"}
        )
        with self.assertRaisesRegex(Unavailable, "暂无目标产物") as caught:
            self.supply()
        self.assertNotIsInstance(caught.exception, NoUsableSource)
        self.assertEqual(self.entries, [self.top, self.second])

    def test_unknown_status_unreadable_arrow_or_pending_preserves_the_order(self):
        for error in (Unavailable("过渡画面"), Stopped("窗口失焦")):
            with self.subTest(error=error):
                self.menu([self.top, self.second], {self.top: error})
                with self.assertRaises(type(error)) as caught:
                    self.supply()
                self.assertIs(caught.exception, error)
                self.assertEqual(self.entries, [self.top])
        for unreadable in ("", "家园", "神秘来源"):
            with self.subTest(label=unreadable):
                self.menu([self.top, unreadable], {self.top: "not_listed"})
                with self.assertRaises(Unavailable) as caught:
                    self.supply()
                self.assertNotIsInstance(caught.exception, NoUsableSource)
                self.assertEqual(self.entries, [self.top])
        self.menu([self.top, self.second], {self.top: "not_listed"})
        self.fac.ledger.pending.return_value = {"id": 135}
        with self.assertRaises(Stopped):
            self.supply()
        self.assertEqual(self.entries, [self.top])

    def test_area_alone_uses_direct_verified_arrow(self):
        self.menu([self.area], {})
        self.assertEqual(self.supply()["after"], 40)
        self.assertEqual(self.entries, [self.area])
        self.fac.take_station_output.assert_not_called()

    def test_direct_area_keeps_its_fresh_inventory_receipt_when_stock_changed(self):
        self.menu([self.area], {})
        self.gather.side_effect = lambda source: dict(
            item=source.item, before=17, after=source.target
        )
        self.assertEqual(
            self.supply(), dict(item=self.item, before=17, after=40, target=40)
        )

    def test_wrong_station_or_item_cannot_be_used_as_proof(self):
        for other_item, station in (
            ("破损的兽皮", "投食点1/6"),
            (self.item, "矿场1/2"),
        ):
            with self.subTest(item=other_item, station=station):
                self.menu(
                    [self.top],
                    {self.top: SourceNotListed(other_item, station, "另一份清单")},
                )
                with self.assertRaises(Unavailable) as caught:
                    self.supply()
                self.assertNotIsInstance(caught.exception, NoUsableSource)

    def test_cached_workshop_with_unavailable_inputs_checks_product_menu_before_dismissing_order(
        self,
    ):
        for alternative in (True, False):
            with self.subTest(alternative=alternative):
                workshop = "家园-工作室"
                self.menu(
                    [workshop, self.second] if alternative else [workshop],
                    {self.second: 26},
                )
                need = dict(item=self.item, have=14, want=40, center=1000)
                self.fac.current_recipe = Mock(
                    side_effect=NoUsableSource("原料的全部入口已核实")
                )
                self.fac.reader.read.return_value = {"orders": [{"needs": [need]}]}
                self.fac.nav.go.side_effect = lambda where: (
                    setattr(self, "state", "orders") or self.fac.game.frame()
                )
                source = SimpleNamespace(
                    name=self.item,
                    title="工作室",
                    restore=lambda: setattr(self, "state", "production"),
                )

                def supply():
                    return self.fac.supply_to_target(
                        need, 1, source=source, gather=self.gather, log=Mock()
                    )

                if alternative:
                    self.assertEqual(supply()["after"], 40)
                    self.assertEqual(self.entries, [self.second])
                else:
                    with self.assertRaisesRegex(NoUsableSource, "原料的全部入口已核实"):
                        supply()
                    self.assertEqual(self.entries, [])
                self.fac.nav.go.assert_called_once_with("orders")

    def test_live_detail_only_offers_feeding_station_not_monster_drop(self):
        path = ROOT / "data/calibration/station-detail.png"
        if not path.is_file():
            self.skipTest("缺少物品详情实机截图")
        with Image.open(path) as image:
            frame = image.convert("RGB")
        ocr = OCR()
        self.addCleanup(ocr.close)
        fac = Facility(Mock(), Reader(ocr), Mock())
        fac.game.frame.return_value = frame
        state = "details"
        fac.scene = Mock(side_effect=lambda _: state)

        def enter(x, y):
            nonlocal state
            self.assertEqual(x, 1908)
            self.assertLess(abs(y - 750), 4)
            state = "gather"

        fac.click = Mock(side_effect=enter)
        area = set()
        self.assertEqual(
            fac.open_source(0, 0, self.item, stay=True, details=frame, area_items=area),
            self.item,
        )
        self.assertEqual(
            tuple(map(source_key, fac.last_source_detail[3])), ("家园投食点",)
        )
        self.assertFalse(area)
        fac.click.assert_called_once()

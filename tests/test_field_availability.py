import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from merchant.engine import GameDayChanged, Runner
from merchant.facility import Unavailable
from merchant.field import Field, FieldTargetUnavailable, NavigationStall
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCRUnavailable
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.waypoint import MapEscape, NoAlternativeWaypoint
from merchant.window import FocusLost, Stopped, StopRequested


class FieldAvailability(unittest.TestCase):
    def catalogue(self, *, unreadable=False, target_visible=False):
        field = Field(Mock(), Mock(), Mock())
        tab = [477]
        names = {477: "红果", 610: "软木", 746: "石材", 880: "药草", 1015: "矿石"}
        if unreadable:
            names[880] = "?"
        if target_visible:
            names[880] = "月麻"
        field.detail = Mock(return_value={"name": "其他"})
        field.nav.wait.return_value = (object(), "catalog")
        field.nav.labels.side_effect = lambda *_: [(names[tab[0]], (753, 558))]

        def click(x, y):
            if x == 500:
                tab[0] = y

        field.nav.click.side_effect = click
        return field

    def test_absent_from_all_readable_distinct_categories(self):
        with self.assertRaisesRegex(FieldTargetUnavailable, "五个不同分类"):
            self.catalogue().select("月麻")

    def test_unreadable_category_or_failed_selection_is_inconclusive(self):
        for field in (
            self.catalogue(unreadable=True),
            self.catalogue(target_visible=True),
        ):
            with self.assertRaises(Stopped) as error:
                field.select("月麻")
            self.assertNotIsInstance(error.exception, FieldTargetUnavailable)

    @patch("merchant.field.Sprite")
    def test_two_failed_activations_require_a_readable_disabled_toggle(self, _sprite):
        for last, expected in (("追踪", FieldTargetUnavailable), ("", Stopped)):
            with self.subTest(last=last):
                field = Field(Mock(), Mock(), Mock())
                field.select = Mock(
                    side_effect=[
                        (object(), {"name": "月麻", "owned": "2", "toggle": label})
                        for label in ("追踪", "追踪", "追踪", last)
                    ]
                )
                field.confirm_tracking = Mock(return_value=False)
                with self.assertRaises(expected) as error:
                    field.tracking("月麻")
                self.assertIs(type(error.exception), expected)
                self.assertEqual(field.confirm_tracking.call_count, 2)

    def test_no_other_point_defers_only_after_all_map_views_are_identified(self):
        for candidates in ([], [(0.9, 1167, 800)]):
            nav = Mock()
            nav.scene.return_value = "map"
            nav.labels.return_value = []
            escape = MapEscape(nav, Mock())
            escape.finder.find = Mock(return_value=candidates)
            escape.panel = Mock(return_value=None)
            with self.assertRaises(Stopped) as error:
                escape.relocate()
            self.assertEqual(
                isinstance(error.exception, NoAlternativeWaypoint), not candidates
            )
            self.assertEqual(nav.g.scroll.call_count, 3)
            self.assertEqual(nav.go.call_args.args, ("world",))

    @patch("merchant.field.MapEscape")
    def test_unreachable_node_tries_alternate_travel_before_deferring(self, escape):
        field = Field(Mock(), Mock(), Mock())
        field.tracking = Mock(return_value=("材料图标", 10))
        field.approach = Mock(side_effect=NavigationStall("无进展"))
        field.nav.wait.return_value = (object(), "world")
        field.prompt = Mock(return_value=False)
        escape.return_value.relocate.side_effect = NoAlternativeWaypoint(
            "无其他已解锁地点"
        )
        with (
            patch("merchant.map_target.choose_alternative", return_value=False),
            self.assertRaisesRegex(FieldTargetUnavailable, "月麻"),
        ):
            field.run("月麻", pick=True)
        escape.return_value.relocate.assert_called_once_with(
            sprite="材料图标", excluded=set()
        )
        field.db.begin.assert_not_called()


class OrdersWithUnavailableMaterial(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ledger = Ledger(Path(temp.name))
        self.addCleanup(self.ledger.db.close)
        self.runner = Runner(
            Mock(), Mock(), self.ledger, dict(policy(), auto_refresh=False), log=Mock()
        )
        self.runner.nav.go = Mock()
        self.runner.page = Mock()

    def test_order_with_unavailable_material_yields_to_a_second_unfinished_order(self):
        def card(slot, name, reward):
            return dict(
                slot=slot,
                name=name,
                reward=reward,
                tier="高级",
                state="材料不足",
                needs=[dict(item=name, have=0, want=1, center=1058)],
            )

        drum = card(0, "森镜木鼓", 160000)
        cloth = card(1, "月麻布", 25000)
        board = dict(
            scene="orders", quota=(2, 15), refresh=2, balance=100, orders=[drum, cloth]
        )
        self.runner.board = lambda slot=None: copy.deepcopy(board)
        attempts = []

        def supply(need, *args, **kwargs):
            attempts.append(need["item"])
            if need["item"] == "森镜木鼓":
                unavailable = FieldTargetUnavailable("原材料暂无可定位的采集点")
                unavailable.retry_at = 300
                raise unavailable
            cloth.update(state="提交订单")
            cloth["needs"][0]["have"] = 1
            return dict(item="月麻布", before=0, after=1, target=1)

        def transact(kind, payload, xy):
            self.assertEqual((kind, payload["slot"]), ("submit", 1))
            board.update(orders=[drum], quota=(1, 15))

        self.runner.facility.supply_to_target = supply
        self.runner.transact = Mock(side_effect=transact)
        self.assertEqual(self.runner.orders()["orders"], [drum])
        self.assertEqual(attempts, ["森镜木鼓", "月麻布"])
        self.assertEqual(self.runner.field_retry_at, 300)
        self.runner.transact.assert_called_once()

    def test_pending_receipt_day_change_focus_stop_and_unknown_stay_in_control(self):
        need = dict(item="月麻布", have=0, want=1)
        for exc in (
            SceneUnavailable,
            OCRUnavailable,
            FocusLost,
            StopRequested,
            GameDayChanged,
            Stopped,
        ):
            self.runner.facility.supply_to_target = Mock(side_effect=exc("中断"))
            with self.assertRaises(exc) as error:
                self.runner.fulfill_need(need)
            self.assertIs(type(error.exception), exc)
        self.runner.facility.supply_to_target = Mock(
            side_effect=FieldTargetUnavailable("采集点不可用")
        )
        with self.assertRaises(Unavailable):
            self.runner.fulfill_need(need)
        self.runner.check_day = Mock(side_effect=[None, GameDayChanged("换日")])
        with self.assertRaises(GameDayChanged):
            self.runner.fulfill_need(need)
        self.runner.check_day = Mock()
        self.ledger.begin("field_gather", {"item": "月麻", "before": 0})
        with self.assertRaises(FieldTargetUnavailable):
            self.runner.fulfill_need(need)

import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from merchant.facility import Facility, FieldSource, SourceEmpty, Unavailable, WorkshopQueued
from merchant.task_events import record_steps


class WorkshopTarget(unittest.TestCase):
    def setUp(self):
        self.fac = Facility(Mock(), Mock(), Mock())
        self.fac.ledger.pending.return_value = None
        self.fac.nav = Mock()
        self.selected = ""
        self.units = 1
        self.cap = 200
        self.stock = {
            "月麻布": 10,
            "月麻": 10,
            "森镜木鼓": 20,
            "软木板": 0,
            "软木": 999,
        }
        self.recipe = {
            "月麻布": ("月麻", 3),
            "森镜木鼓": ("软木板", 5),
            "软木板": ("软木", 3),
        }
        self.waiting = {}
        self.moves = []
        self.fac.open_source = Mock(side_effect=self.open)
        self.fac.game.frame.side_effect = lambda: self.selected
        self.fac.scene = Mock(return_value="production")
        self.fac.product = Mock(
            side_effect=lambda frame: (
                self.selected,
                self.stock[self.selected],
                self.units,
            )
        )
        self.fac.click = Mock(side_effect=self.max)
        self.fac.ready = Mock(
            side_effect=lambda frame: 0 if self.waiting.get(self.selected) else None
        )
        self.fac.active = Mock(return_value=False)
        self.fac.claim_workshop = Mock(side_effect=self.claim)
        self.fac.materials = Mock(side_effect=self.materials)
        self.fac.select_batches = Mock(side_effect=self.choose)
        self.fac.do = Mock(side_effect=self.action)
        self.fac.back = Mock(side_effect=AssertionError("制作不得回看板"))
        self.gather = Mock(side_effect=self.harvest)
        capture = patch(
            "merchant.recipe_navigation.WorkshopRecipe.capture", side_effect=self.save
        )
        capture.start()
        self.addCleanup(capture.stop)

    def open(self, x, y, expected, *, stay=False, **kwargs):
        self.assertTrue(stay)
        item = expected or self.recipe[self.selected][0]
        if item not in self.recipe:
            raise FieldSource(item)
        self.selected = item
        self.units = 1
        return item

    def save(self, fac, frame, item):
        def restore():
            self.moves.append(("restore", item))
            self.selected = item
            self.units = 1
            return item

        return Mock(restore=Mock(side_effect=restore))

    def max(self, x, y):
        self.assertEqual((x, y), (2215, 1109))
        mat, each = self.recipe[self.selected]
        self.units = min(self.cap, self.stock[mat] // each)

    def choose(self, item, stock, n, current, **kwargs):
        self.assertEqual(
            (item, stock, current),
            (self.selected, self.stock[self.selected], self.units),
        )
        self.units = n
        return item

    def materials(self, frame):
        self.assertEqual(self.units, 1, "原料必须按一份配方读取")
        mat, each = self.recipe[self.selected]
        return [((1732, 482), (self.stock[mat], each))]

    def action(self, kind, payload, xy, verify):
        self.assertEqual(kind, "craft")
        item, n = payload["item"], payload["batches"]
        self.assertEqual(self.units, n)
        mat, each = self.recipe[item]
        self.stock[mat] -= each * n
        self.assertGreaterEqual(self.stock[mat], 0)
        self.waiting[item] = n
        self.moves.append(("craft", item, n))

    def claim(self, item, before, slot, *, diagnose=False):
        self.assertEqual(slot, 0)
        self.stock[item] += self.waiting.pop(item)
        self.moves.append(("claim", item, self.stock[item] - before))

    def harvest(self, source):
        before = self.stock[source.item]
        self.assertEqual(source.target, before + source.missing)
        self.stock[source.item] += source.missing
        self.moves.append(("gather", source.item, source.missing))
        return dict(
            item=source.item,
            before=before,
            after=self.stock[source.item],
            collected=source.missing,
        )

    def supply(self, item, target, **kwargs):
        return self.fac.supply_to_target(
            dict(item=item, have=self.stock[item], want=target, center=1058),
            1,
            gather=self.gather,
            check_day=Mock(),
            log=Mock(),
            **kwargs,
        )

    def test_order_resumes_nested_workshop_from_live_stock_without_duplicate_crafts(self):
        self.fac.order_card = "木鼓委托"
        def slots(frame, item):
            filled = tuple(("ready", name) for name in self.waiting)
            return filled + (("empty", None),) * (4 - len(filled))
        self.fac.order_slots = slots
        for queued in ("软木板", "森镜木鼓"):
            with self.assertRaises(WorkshopQueued) as raised:
                self.supply("森镜木鼓", 29)
            self.assertTrue(raised.exception.started)
            self.assertEqual(raised.exception.item, queued)
            self.assertEqual(self.fac.do.call_args.args[1]["order_card"], "木鼓委托")
            self.selected = ""
        self.assertEqual(self.supply("森镜木鼓", 29)["after"], 29)
        self.assertEqual([action for action in self.moves if action[0] == "craft"], [
            ("craft", "软木板", 45), ("craft", "森镜木鼓", 9),
        ])

    def test_order_leaves_occupied_workshop_and_rechecks_before_sending_craft(self):
        self.fac.order_card = "月麻布委托"
        self.stock["月麻"] = 999
        empty = (("empty", None),) * 4
        occupied = (("occupied", "月麻布"),) + empty[1:]
        full = (("occupied", "软木板"), ("occupied", "硬木板"), ("ready", "轻羽冠"), ("occupied", "软木"))
        for stages in ([occupied], [empty, occupied], [full, full]):
            with self.subTest(stages=stages):
                self.fac.order_slots = Mock(side_effect=stages)
                with self.assertRaises(WorkshopQueued) as raised:
                    self.supply("月麻布", 30)
                self.assertFalse(raised.exception.started)
                self.fac.do.assert_not_called()

    def test_order_defers_when_same_slot_is_unidentified_on_two_reads(self):
        self.fac.order_card = "月麻布委托"
        self.stock["月麻"] = 999
        slots = (("occupied", None),) + (("empty", None),) * 3
        self.fac.order_slots = Mock(side_effect=[slots, slots])
        with self.assertRaisesRegex(WorkshopQueued, "工坊第 1 格货品未能核对，暂缓排产 月麻布") as result:
            self.supply("月麻布", 30)
        self.assertEqual(self.fac.order_slots.call_count, 2)
        self.assertFalse(result.exception.started)
        self.fac.claim_workshop.assert_not_called()
        self.fac.do.assert_not_called()

    def test_distinct_order_can_use_an_empty_slot_in_the_same_workshop(self):
        self.fac.order_card = "月麻布委托"
        self.stock["月麻"] = 999
        slots = (("occupied", "软木板"),) + (("empty", None),) * 3
        self.fac.order_slots = Mock(return_value=slots)
        measured = self.fac.confirmed_materials
        def preview(item, stock, units, frame):
            if units == 1:
                return measured(item, stock, units, frame)
            return frame, [((1732, 482), (999, 3 * units))]
        self.fac.confirmed_materials = preview
        with self.assertRaises(WorkshopQueued) as result:
            self.supply("月麻布", 30)
        self.assertTrue(result.exception.started)
        self.assertEqual(self.fac.do.call_args.args[1]["queue_slot"], 1)
        self.assertEqual(self.fac.do.call_args.args[1]["prior_queue"], slots)

    def test_other_order_reserving_ingredients_cannot_authorize_a_new_slot(self):
        self.fac.order_card = "月麻布委托"
        self.stock["月麻"] = 999
        self.fac.order_slots = Mock(return_value=(("occupied", "软木板"),) + (("empty", None),) * 3)
        measured = self.fac.confirmed_materials
        def changed(item, stock, units, frame):
            if units == 1:
                return measured(item, stock, units, frame)
            return frame, [((1732, 482), (10, 60))]
        self.fac.confirmed_materials = changed
        with self.assertRaisesRegex(WorkshopQueued, "原料已变化"):
            self.supply("月麻布", 30)
        self.fac.do.assert_not_called()

    def test_existing_queue_already_covers_the_entire_shortage(self):
        self.waiting["森镜木鼓"] = 9
        self.assertEqual(
            self.supply("森镜木鼓", 29),
            dict(item="森镜木鼓", before=20, after=29, target=29),
        )
        self.assertEqual(self.moves, [("claim", "森镜木鼓", 9)])
        self.fac.open_source.assert_called_once()
        self.fac.nav.go.assert_not_called()

    def test_gathers_full_deficit_then_makes_all_twenty(self):
        events = StringIO()
        with record_steps(events):
            self.assertEqual(self.supply("月麻布", 30)["after"], 30)
        self.assertIn('"action": "开始制作", "detail": "月麻布 × 20"', events.getvalue())
        self.assertEqual(
            self.moves,
            [
                ("gather", "月麻", 50),
                ("restore", "月麻布"),
                ("craft", "月麻布", 20),
                ("claim", "月麻布", 20),
            ],
        )
        self.fac.nav.go.assert_not_called()

    def test_resumed_flax_plan_checks_changed_unit_cost_against_two_servings(self):
        self.selected = "月麻布"
        self.stock["月麻"] = 49
        self.assertEqual(self.fac.unit_materials("月麻布", 10, "月麻布")[0][1], (49, 3))
        self.stock["月麻"] = 56
        previews = []

        def visible_ratio(frame):
            previews.append(self.units)
            # Simulate the observed misreading on the one-serving preview.
            # The actual alternate preview shows two servings need six.
            return [
                (
                    (1732, 482),
                    (self.stock["月麻"], 5 if self.units == 1 else self.units * 3),
                )
            ]

        self.fac.materials.side_effect = visible_ratio
        self.supply("月麻布", 30)
        self.assertIn(2, previews)
        self.assertEqual(
            [m for m in self.moves if m[0] == "gather"], [("gather", "月麻", 4)]
        )
        self.assertIn(("craft", "月麻布", 20), self.moves)

    def test_actual_different_cost_proven_by_two_servings_is_used(self):
        self.selected = "月麻布"
        self.stock["月麻"] = 56
        self.fac.unit_materials("月麻布", 10, "月麻布")
        self.recipe["月麻布"] = ("月麻", 5)
        self.fac.materials.side_effect = lambda f: [
            ((1732, 482), (self.stock["月麻"], self.units * 5))
        ]
        self.supply("月麻布", 30)
        self.assertIn(("gather", "月麻", 44), self.moves)
        self.assertEqual(self.stock["月麻布"], 30)

    def test_two_inputs_and_one_pick_short_batch_finish_all_twenty_before_leaving(self):
        from merchant.engine import Runner

        self.stock.update(月麻=17, 红果=1)
        coordinates = {(1732, 482): ("月麻", 3), (1960, 482): ("红果", 2)}

        def source(x, y, expected, **kwargs):
            if expected:
                return self.open(x, y, expected, **kwargs)
            raise FieldSource(coordinates[(x, y)][0])

        self.fac.open_source.side_effect = source
        self.fac.materials.side_effect = lambda f: [
            (xy, (self.stock[item], per)) for xy, (item, per) in coordinates.items()
        ]
        runner = SimpleNamespace(
            nav=self.fac.nav,
            db=Mock(),
            log=Mock(),
            cfg={},
            tick=Mock(),
            field_yields={},
            check_day=Mock(),
        )
        history = []

        def picked(item, *, target_stock, **kwargs):
            before = self.stock[item]
            gain = 1 if not history else target_stock - before
            self.stock[item] += gain
            history.append((item, before, self.stock[item], target_stock))
            return dict(
                item=item,
                before=before,
                after=self.stock[item],
                points=gain,
                collected=gain,
            )

        self.gather.side_effect = lambda src: Runner.gather_shortage(runner, src)
        with patch("merchant.engine.Field") as field:
            field.return_value.run.side_effect = picked
            result = self.supply("月麻布", 30)
        self.assertEqual(
            history, [("月麻", 17, 18, 60), ("月麻", 18, 60, 60), ("红果", 1, 40, 40)]
        )
        self.assertEqual(result["after"], 30)
        self.assertIn(("craft", "月麻布", 20), self.moves)
        self.fac.nav.go.assert_not_called()

    def test_game_batch_limit_splits_without_reopening_the_recipe(self):
        self.stock["月麻"] = 100
        self.cap = 7
        self.assertEqual(self.supply("月麻布", 30)["after"], 30)
        self.assertEqual([m[2] for m in self.moves if m[0] == "craft"], [7, 7, 6])
        self.fac.open_source.assert_called_once()
        self.fac.nav.go.assert_not_called()

    def supply_two_wood_recipe(self, incidental_softwood):
        product = "回放制品"
        self.stock.update({product: 0, "硬木": 0, "软木": 0})
        self.recipe[product] = ("硬木", 3)
        slots = {(1732, 482): ("硬木", 3), (1960, 482): ("软木", 2)}
        visits = []
        stocks_read = []

        def source(x, y, expected, **kwargs):
            if expected:
                return self.open(x, y, expected, **kwargs)
            raise FieldSource(slots[(x, y)][0])

        def materials(frame):
            stocks_read.append((self.stock["硬木"], self.stock["软木"]))
            return [(xy, (self.stock[item], per)) for xy, (item, per) in slots.items()]

        def fell(source):
            item = source.item
            before = self.stock[item]
            visits.append((item, before, source.missing, source.target))
            self.stock["硬木"] += 7
            self.stock["软木"] += incidental_softwood if item == "硬木" else 4
            return dict(
                item=item,
                before=before,
                after=self.stock[item],
                collected=self.stock[item] - before,
            )

        def craft(kind, payload, xy, verify):
            self.action(kind, payload, xy, verify)
            self.stock["软木"] -= payload["batches"] * 2
            self.assertGreaterEqual(self.stock["软木"], 0)

        self.fac.materials.side_effect = materials
        self.fac.open_source.side_effect = source
        self.fac.do.side_effect = craft
        self.gather.side_effect = fell
        self.assertEqual(self.supply(product, 2)["after"], 2)
        self.assertIn((7, incidental_softwood), stocks_read)
        self.assertIn(("craft", product, 2), self.moves)
        self.fac.nav.go.assert_not_called()
        return visits

    def test_single_tree_fills_both_recipe_inputs_without_a_second_gather(self):
        self.assertEqual(self.supply_two_wood_recipe(8), [("硬木", 0, 6, 6)])
        self.assertEqual((self.stock["硬木"], self.stock["软木"]), (1, 4))

    def test_recipe_rechecks_partial_tree_byproduct_before_gathering_its_remaining_units(
        self,
    ):
        self.assertEqual(
            self.supply_two_wood_recipe(1),
            [("硬木", 0, 6, 6), ("软木", 1, 3, 4)],
        )
        self.assertEqual((self.stock["硬木"], self.stock["软木"]), (8, 1))

    def test_next_known_workshop_enters_by_recipe_and_uses_all_required_material(self):
        self.stock["月麻"] = 60

        def restore():
            self.selected = "月麻布"
            return self.selected

        source = SimpleNamespace(name="月麻布", restore=Mock(side_effect=restore))
        result = self.supply("月麻布", 30, source=source)
        self.assertEqual(result["after"], 30)
        self.assertEqual(self.moves, [("craft", "月麻布", 20), ("claim", "月麻布", 20)])
        self.fac.open_source.assert_not_called()
        self.fac.nav.go.assert_not_called()

    def test_nested_intermediate_is_completed_before_restoring_parent_recipe(self):
        self.assertEqual(self.supply("森镜木鼓", 29)["after"], 29)
        self.assertEqual(
            self.moves,
            [
                ("craft", "软木板", 45),
                ("claim", "软木板", 45),
                ("restore", "森镜木鼓"),
                ("craft", "森镜木鼓", 9),
                ("claim", "森镜木鼓", 9),
            ],
        )
        self.fac.nav.go.assert_not_called()

    def test_short_field_receipt_is_not_used_for_production(self):
        self.gather.side_effect = lambda source: dict(
            item=source.item, before=10, after=59, collected=49
        )
        with self.assertRaisesRegex(Unavailable, "尚未补足 60"):
            self.supply("月麻布", 30)
        self.fac.do.assert_not_called()

    def station_source(self, available, *, has_area):
        def open_station(x, y, expected, *, stay=False, area_items=None):
            if expected:
                return self.open(x, y, expected, stay=stay)
            self.selected = "月麻"
            labels = ("家园·牧场", "区域采集") if has_area else ("家园·牧场",)
            self.fac.last_source_detail = ("月麻", None, labels[0], labels)
            if has_area:
                area_items.add("月麻")
            return self.selected

        self.fac.open_source.side_effect = open_station
        self.fac.scene.side_effect = lambda _: (
            "ranch" if self.selected == "月麻" else "production"
        )

        def collect(frame, item, scene, *, before=None, parents=()):
            self.assertEqual(before, self.stock[item])
            self.assertEqual(parents, ("月麻布",))
            if not available:
                raise SourceEmpty("暂无产物")
            self.stock[item] += available
            self.moves.append(("station", item, available))

        self.fac.take_station_output = Mock(side_effect=collect)

    def test_empty_station_with_verified_area_source_gathers_the_whole_deficit(self):
        self.station_source(0, has_area=True)
        self.assertEqual(self.supply("月麻布", 30)["after"], 30)
        self.assertIn(("gather", "月麻", 50), self.moves)
        self.fac.nav.go.assert_not_called()
        self.fac.last_product = None
        self.assertIsNone(
            self.fac.next_order_source("月麻"), "另有设施产出的材料不应被锁死在野外路线"
        )

    def test_partial_station_stock_is_remeasured_before_gathering_the_remainder(self):
        self.station_source(12, has_area=True)
        self.assertEqual(self.supply("月麻布", 30)["after"], 30)
        self.assertEqual(
            self.moves[:4],
            [
                ("station", "月麻", 12),
                ("restore", "月麻布"),
                ("gather", "月麻", 38),
                ("restore", "月麻布"),
            ],
        )
        self.fac.nav.go.assert_not_called()

    def test_station_and_drop_without_area_source_do_not_start_field_gathering(self):
        self.station_source(0, has_area=False)
        with self.assertRaisesRegex(Unavailable, "暂无产物"):
            self.supply("月麻布", 30)
        self.fac.do.assert_not_called()
        self.gather.assert_not_called()

    def test_partial_nested_material_uses_second_home_entry_without_leaving_the_recipe(
        self,
    ):
        labels = ("家园-投食点", "家园·牧场")
        self.fac.scene.side_effect = lambda _: (
            "gather" if self.selected == "月麻" else "production"
        )
        visits = []

        def open_station(
            x, y, expected, *, stay=False, area_items=None, excluded=(), details=None
        ):
            if expected == "月麻布":
                return self.open(x, y, expected, stay=stay)
            self.assertEqual(self.selected, "月麻布")
            self.assertEqual((x, y), (1732, 482))
            self.selected = "月麻"
            name = labels[int(bool(excluded))]
            self.fac.last_source_detail = ("月麻", None, name, labels)
            visits.append(name)
            return self.selected

        def collect(frame, item, scene, *, before, parents):
            self.assertEqual(before, self.stock[item])
            self.assertEqual(parents, ("月麻布",))
            self.stock[item] += 12 if len(visits) == 1 else 38

        self.fac.open_source.side_effect = open_station
        self.fac.take_station_output = Mock(side_effect=collect)
        self.assertEqual(self.supply("月麻布", 30)["after"], 30)
        self.assertEqual(visits, list(labels))
        self.assertEqual(self.moves.count(("craft", "月麻布", 20)), 1)
        self.gather.assert_not_called()
        self.fac.nav.go.assert_not_called()

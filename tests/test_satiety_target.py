import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from PIL import Image

from merchant.home import Home, TableUnavailable
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import Reader
from tests.calibration_frames import open_calibration


class SatietyTarget(unittest.TestCase):
    def setUp(self):
        self.home = Home(Mock())
        self.home.nav.wait.return_value = (Mock(), "dining")

    def use_real_reader(self):
        ocr = OCR()
        self.addCleanup(ocr.close)
        self.home.reader = Reader(ocr)
        self.home.ocr = ocr

    def test_real_hub_skips_dining_at_all_client_sizes(self):
        with open_calibration("dispatch-hub-4138.png") as original:
            full = original.convert("RGB")
        self.use_real_reader()
        for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
            frame = full.resize(size).resize(full.size)
            self.home.nav.reset_mock()
            self.home.nav.go.return_value = frame
            self.home.nav.wait.return_value = (frame, "hub")
            result = self.home.maintain({})
            self.assertEqual((result["饱腹值"], result["容量"]), (4138, 24700), size)
            self.assertFalse(result["retry"])
            self.home.nav.go.assert_called_once_with("hub")
            self.home.nav.click.assert_not_called()

    def test_unstable_hub_meter_checks_table_before_feeding(self):
        self.home.hub_amount = Mock(side_effect=[(900, 24700), (990, 24700)] * 2)
        self.home.table_amount = Mock(return_value=(1200, 24700))
        self.home.fill = Mock()
        result = self.home.maintain({})
        self.assertEqual(result["饱腹值"], 1200)
        self.assertEqual(self.home.nav.go.call_args_list, [call("hub"), call("dining")])
        self.assertEqual(self.home.table_amount.call_count, 2)
        self.home.fill.assert_not_called()

    def test_empty_hub_meter_in_both_warning_pulses(self):
        self.use_real_reader()
        with Image.open(Path(__file__).parent / "fixtures/hub-empty-satiety.png") as strip:
            frames = []
            for y in (0, 39, 78):
                frame = Image.new("RGB", (2560, 1440))
                frame.paste(strip.crop((0, y, 248, y + 39)), (1750, 1190))
                frames.append(frame)

        with self.assertRaises(SceneUnavailable):
            self.home.hub_amount(frames[0])  # previous screen, no meter
        for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
            first, second = (f.resize(size).resize(f.size) for f in frames[1:])
            self.home.nav.go.reset_mock()
            self.home.nav.go.return_value = first
            self.home.nav.wait.return_value = (second, "hub")
            self.assertEqual(self.home.hub_food_level(), (0, 28700), size)
            self.home.nav.go.assert_called_once_with("hub")

    def test_real_pantry_is_read_at_all_client_sizes(self):
        with open_calibration("house-table.png") as table:
            self.use_real_reader()
            for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
                self.assertEqual(
                    self.home.pantry(table.resize(size).resize(table.size)),
                    ([(2, 1), (2, 2), (2, 1), (16, 8)], True),
                    size,
                )

    def test_reordered_pantry_is_read_after_serving_a_whole_stack(self):
        self.use_real_reader()
        with Image.open(Path(__file__).parent / "fixtures/dining-after-stack.webp") as strip:
            frame = Image.new("RGB", (2560, 1440))
            frame.paste(strip, (448, 1183))
        self.assertEqual(
            self.home.pantry(frame),
            ([(27, 20), (2, 3), (2, 17), (2, 350), (2, 309), (2, 231), (5, 2)], True),
        )

    def test_trigger_boundary_and_capacity(self):
        self.home.fill = Mock()
        self.home.hub_food_level = Mock(return_value=(1000, 24700))
        self.assertFalse(self.home.maintain({"food_target_satiety": 18000})["retry"])
        self.home.fill.assert_not_called()
        self.home.hub_food_level.return_value = (999, 1300)
        self.home.fill.return_value = (1300, 1300)
        result = self.home.maintain({})
        self.home.fill.assert_called_once_with(1300, expected_capacity=1300)
        self.assertEqual(result["目标"], 1300)

    def test_interrupted_refill_resumes_after_restart_then_clears(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Ledger(folder)
            day = first.day
            self.home.r.run_day = day
            self.home.r.db = first
            self.home.hub_food_level = Mock(return_value=(0, 28700))
            self.home.fill = Mock(side_effect=SceneUnavailable("投食后背包重排"))
            try:
                with self.assertRaises(SceneUnavailable):
                    self.home.maintain({})
                self.assertEqual(first.food_refill_goal(day), (4000, 28700))
            finally:
                first.db.close()
            second = Ledger(folder)
            try:
                resumed = Home(Mock(db=second, run_day=day))
                resumed.hub_food_level = Mock(return_value=(1236, 28700))
                resumed.fill = Mock(return_value=(4000, 28700))
                self.assertEqual(resumed.maintain({})["烹饪状态"], "已补足目标")
                resumed.fill.assert_called_once_with(4000, expected_capacity=28700)
                self.assertIsNone(second.food_refill_goal(day))
                self.assertEqual(resumed.maintain({})["烹饪状态"], "无需补餐")
                self.assertEqual(resumed.fill.call_count, 1)
            finally:
                second.db.close()

    def test_high_meter_only_continues_unchanged_unfinished_goal_on_same_game_day(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Ledger(folder)
            try:
                for change in ("day", "target", "capacity", "met"):
                    with self.subTest(change=change):
                        db.start_food_refill(db.day if change != "day" else "2000-01-01", 4000, 28700, 0)
                        home = Home(Mock(db=db, run_day=db.day))
                        home.hub_food_level = Mock(return_value=(
                            4000 if change == "met" else 1236,
                            29000 if change == "capacity" else 28700,
                        ))
                        home.fill = Mock()
                        cfg = {"food_target_satiety": 5000 if change == "target" else 4000}
                        self.assertEqual(home.maintain(cfg)["烹饪状态"], "无需补餐")
                        home.fill.assert_not_called()
                        self.assertIsNone(db.food_refill_goal(db.day))
            finally:
                db.db.close()

    def test_capacity_change_on_dining_screen_stops_before_click(self):
        self.home.settled_table_amount = Mock(return_value=(1236, 29000))
        with self.assertRaisesRegex(SceneUnavailable, "容量与本次补餐记录不一致"):
            self.home.fill(4000, expected_capacity=28700)
        self.home.nav.click.assert_not_called()

    def test_below_threshold_keeps_filling_to_absolute_target(self):
        self.home.hub_food_level = Mock(return_value=(950, 24700))
        self.home.fill = Mock(side_effect=[(1050, 24700), (2650, 24700), (4010, 24700)])
        self.home.cook = Mock(side_effect=[100, 85])
        result = self.home.maintain({"food_recipe": "惊奇爆谷", "food_batch": 8})
        self.assertEqual(
            (result["已制作"], result["饱腹值"], result["目标"]), (185, 4010, 4000)
        )
        self.assertFalse(result["retry"])
        self.assertEqual(
            self.home.cook.call_args_list,
            [call("惊奇爆谷", deficit=2950), call("惊奇爆谷", deficit=1350)],
        )
        self.home.hub_food_level.assert_called_once()

    def test_feed_only_reports_shortage_without_visiting_kitchen(self):
        self.home.hub_food_level = Mock(return_value=(950, 24700))
        self.home.fill = Mock(return_value=(1200, 24700))
        self.home.cook = Mock()
        result = self.home.maintain({}, cook_if_needed=False)
        self.assertTrue(result["retry"])
        self.assertEqual(result["饱腹值"], 1200)
        self.home.cook.assert_not_called()

    def test_discrete_minimum_uses_available_stacks(self):
        self.assertEqual(self.home.food_plan([(3, 6), (10, 1), (2, 1)], 12), [0, 1, 1])
        self.assertEqual(self.home.food_plan([(7, 2), (12, 2)], 25), [2, 1])
        self.assertEqual(self.home.food_plan([(16, 200)], 2950), [185])
        self.assertEqual(self.home.food_plan([(16, 2), (4, 1)], 500), [2, 1])

    def test_five_real_stacks_finish_without_assuming_single_servings(self):
        self.use_real_reader()
        with Image.open(Path(__file__).parent / "fixtures/dining-five-stacks.webp") as atlas:
            frame = Image.new("RGB", (2560, 1440))
            frame.paste(atlas.crop((0, 0, 1550, 187)), (448, 1183))
            frame.paste(atlas.crop((0, 190, 360, 239)), (1100, 335))
        initial = self.home.pantry(frame)
        self.assertEqual(initial, ([(2, 4), (2, 5), (2, 4), (2, 10), (16, 4)], True))
        self.assertEqual(self.home.table_amount(frame), (3947, 28700))
        self.home.settled_table_amount = Mock(side_effect=[(3947, 28700), (4011, 28700)])
        self.home.read_pantry = Mock(side_effect=[initial, initial, (initial[0][:-1], True)])
        self.assertEqual(self.home.fill(4000), (4011, 28700))
        self.home.nav.click.assert_called_once_with(1296, 1270)
        self.assertFalse(self.home.single_food_click)

    def test_whole_stacks_prefer_exact_then_fewer_servings_and_safe_last_stack(self):
        choose = self.home.whole_food_choice
        self.assertEqual(choose([(5, 2), (8, 2), (25, 1)], 26), 1)
        self.assertEqual(choose([(2, 4), (4, 2)], 8), 1)
        self.assertEqual(choose([(10, 2), (2, 2)], 21), 1)  # Finish with +10 per serving.
        self.assertEqual(choose([(10, 2)], 17), 0)
        self.assertIsNone(choose([(16, 4)], 48))  # One entire serving would be wasted.

    def test_small_whole_stack_can_be_used_while_an_excessive_stack_stays_intact(self):
        both = ([(2, 4), (16, 200)], True)
        large = ([(16, 200)], True)
        self.home.settled_table_amount = Mock(side_effect=[(3947, 28700), (3955, 28700)])
        self.home.read_pantry = Mock(side_effect=[both, both, large, large])
        with self.assertRaises(TableUnavailable) as stopped:
            self.home.fill(4000)
        self.assertEqual(stopped.exception.value, 3955)
        self.home.nav.click.assert_called_once_with(536, 1270)

    def test_unknown_large_stack_is_never_applied_whole(self):
        self.home.settled_table_amount = Mock(return_value=(988, 24700))
        self.home.pantry = Mock(return_value=([(16, 200)], True))
        with self.assertRaisesRegex(TableUnavailable, "整堆超出目标"):
            self.home.fill(4000)
        self.home.nav.click.assert_not_called()

    def test_safe_whole_stack_can_prove_single_serving_and_finish_exactly(self):
        self.home.settled_table_amount = Mock(
            side_effect=[(996, 24700), (998, 24700), (1000, 24700)]
        )
        # Total bag would overshoot. A two-serving card fits on its own.
        initial = ([(2, 2), (16, 100)], True)
        one = ([(2, 1), (16, 100)], True)
        self.home.pantry = Mock(
            side_effect=[initial, initial, one, one, one, ([(16, 100)], True)]
        )
        self.assertEqual(self.home.fill(1000), (1000, 24700))
        self.assertEqual(self.home.nav.click.call_args_list, [call(536, 1270)] * 2)
        self.assertTrue(self.home.single_food_click)

    def test_auto_cook_selects_enough_or_the_real_game_limit(self):
        for available, maximum, needed, expected in (
            (875, 999, 129, 9),
            (40, 40, 3500, 40),
            (300, 100, 3500, 100),
        ):
            with self.subTest(available=available, maximum=maximum, needed=needed):
                home = Home(Mock())
                home.recipe = Mock(return_value=("kitchen", "普通惊奇爆谷", 0))
                home.check_cook_control = Mock()
                home.fac.ready.side_effect = [None, 0]
                home.fac.active.return_value = False
                home.ocr.fields.return_value = {"value": "奇波饱腹值+16"}
                home.fac.materials.return_value = [(100, (available, 1))]
                home.nav.wait.return_value = ("kitchen", "kitchen")
                state = {"selected": 7}

                def click(x, y):
                    if x == 1700:
                        state["selected"] = 1
                    elif x == 2215:
                        state["selected"] = maximum
                    elif x == 2160:
                        state["selected"] += 1
                    elif x == 1755:
                        state["selected"] -= 1

                home.nav.click.side_effect = home.g.click.side_effect = click
                home.kitchen_quantity = Mock(
                    side_effect=lambda *_: ("kitchen", state["selected"])
                )
                home.claim_food = Mock(return_value=("kitchen", expected))
                self.assertEqual(home.cook("惊奇爆谷", deficit=needed), expected)
                self.assertEqual(home.fac.do.call_args.args[1]["count"], expected)

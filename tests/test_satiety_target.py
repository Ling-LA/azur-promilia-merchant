import unittest
from unittest.mock import Mock, call

from merchant.home import Home, TableUnavailable
from merchant.ocr import OCR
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

    def test_real_pantry_is_read_at_all_client_sizes(self):
        with open_calibration("house-table.png") as table:
            self.use_real_reader()
            for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
                self.assertEqual(
                    self.home.pantry(table.resize(size).resize(table.size)),
                    ([(2, 1), (2, 2), (2, 1), (16, 8)], True),
                    size,
                )

    def test_trigger_boundary_and_capacity(self):
        self.home.fill = Mock()
        self.home.hub_food_level = Mock(return_value=(1000, 24700))
        self.assertFalse(self.home.maintain({"food_target_satiety": 18000})["retry"])
        self.home.fill.assert_not_called()
        self.home.hub_food_level.return_value = (999, 1300)
        self.home.fill.return_value = (1300, 1300)
        result = self.home.maintain({})
        self.home.fill.assert_called_once_with(1300)
        self.assertEqual(result["目标"], 1300)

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

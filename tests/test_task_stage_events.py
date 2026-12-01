from io import StringIO
import json
import unittest
from unittest.mock import Mock

from merchant.field import Field
from merchant.home import Home
from merchant.task_events import record_steps


class TaskStageEvents(unittest.TestCase):
    def test_high_satiety_only_reports_inspection_and_no_cooking(self):
        home = Home(Mock())
        home.hub_food_level = Mock(return_value=(3600, 5000))
        output = StringIO()
        with record_steps(output):
            self.assertEqual(home.maintain({})["烹饪状态"], "无需补餐")
        events = [
            json.loads(line.split(" @step ")[1])
            for line in output.getvalue().splitlines()
        ]
        self.assertEqual([event["action"] for event in events], ["读取餐桌饱腹值"])
        home.nav.go.assert_not_called()

    def test_gather_satisfied_at_catalogue_reports_no_travel_or_pick(self):
        field = Field.__new__(Field)
        field.g = Mock()
        field.select = Mock(return_value=(None, {"toggle": "取消追踪", "owned": "12"}))
        output = StringIO()
        with record_steps(output):
            self.assertEqual(field.tracking("月麻", target_stock=10), (None, 12))
        events = [
            json.loads(line.split(" @step ")[1])
            for line in output.getvalue().splitlines()
        ]
        self.assertEqual(
            [(e["action"], e["detail"]) for e in events], [("核对图鉴追踪", "月麻")]
        )

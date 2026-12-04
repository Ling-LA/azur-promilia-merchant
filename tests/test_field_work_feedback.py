import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import Field, Marker
from merchant.window import Stopped


class WorkFeedbackReplay(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), Mock())
        self.f.combat = Mock()
        self.before = Image.new("RGB", (2560, 1440))
        self.after = self.before.copy()
        self.clock = 0.0
        self.enterContext(
            patch("merchant.field.time.monotonic", side_effect=lambda: self.clock)
        )
        self.f.g.sleep.side_effect = lambda seconds: setattr(
            self, "clock", self.clock + seconds
        )
        self.f.g.frame.side_effect = lambda: (
            self.after if self.f.g.hold.called else self.before
        )
        self.f.nav.wait.return_value = (self.after, "world")
        self.f.marker = Mock(
            side_effect=lambda frame, *a: Marker(
                1300,
                810,
                3 if frame is self.before or self.clock < self.switch_time else 20,
            )
        )
        self.switch_time = 1000
        self.f.tracking = Mock(return_value=(object(), 10))
        self.f.approach = Mock(return_value={"prompt": True, "named": True})
        self.f.select = Mock(return_value=(self.after, {"owned": "11"}))
        self.f.db.begin.return_value = 92
        self.f.clear_rejected_picks = Mock()
        self.f.reject_pick = Mock()
        self.f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "材料"]}
        )

    def run_pick(self, work, bars, item="硬木"):
        self.f.pick_prompt = Mock(return_value=(self.before, work))
        with patch(
            "merchant.field.health_bars",
            side_effect=lambda frame: [] if frame is self.before else bars(self.clock),
        ):
            return self.f.run(item, pick=True, points=1, target_stock=12)

    def test_exact_flax_pickup_tracks_next_node_despite_an_unrelated_green_bar(self):
        self.f.first_pick_evidence.return_value["row"] = ["pickup", "月麻"]
        self.switch_time = 1.4
        result = self.run_pick(False, lambda t: [(1350, 600, 21 if t < 1.2 else 8)], "月麻")
        self.assertLess(self.clock, 6)
        self.assertEqual((result["points"], result["collected"]), (1, 1))
        self.assertNotIn("像素后消失", self.f.db.finish.call_args.args[2])

    def test_expected_tool_without_bar_reconciles_after_six_seconds_not_ninety(self):
        result = self.run_pick(True, lambda t: [])
        self.assertGreaterEqual(self.clock, 6)
        self.assertLess(self.clock, 9)
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.finish.assert_called_once()

    def test_static_bar_without_shortening_cannot_lock_expected_work(self):
        self.switch_time = 6.0
        result = self.run_pick(True, lambda t: [(1210, 415, 75)] if t >= 2.0 else [])
        self.assertLess(self.clock, 9)
        self.assertEqual((result["points"], result["collected"]), (1, 1))
        self.assertNotIn("像素后消失", self.f.db.finish.call_args.args[2])

    def test_growing_only_bar_is_not_proof_of_work_shortening(self):
        self.switch_time = 6
        result = self.run_pick(
            True, lambda t: [(1210, 415, 25 if t < 4 else 75)] if t >= 1.8 else []
        )
        self.assertLess(self.clock, 9)
        self.assertEqual((result["points"], result["collected"]), (1, 1))
        self.assertNotIn("像素后消失", self.f.db.finish.call_args.args[2])

    def test_shrinking_bar_finishes_even_after_six_seconds_without_inventing_handoff(
        self,
    ):
        def bars(t):
            if 1.8 <= t < 3.25:
                return [(1210, 415, 76)]
            return [(1210, 415, 42)] if 3.25 <= t <= 11 else []

        result = self.run_pick(True, bars)
        self.assertGreaterEqual(self.clock, 12)
        self.assertLess(self.clock, 16)
        self.assertEqual((result["points"], result["collected"]), (0, 1))
        self.assertIn("76 → 42", self.f.db.finish.call_args.args[2])

    def test_ordinary_f_with_real_delayed_work_waits_for_tree_then_switches(self):
        self.switch_time = 7

        def bars(t):
            if 2.25 <= t < 4.4:
                return [(1210, 415, 83)]
            return [(1210, 415, 26)] if 4.4 <= t < 8 else []

        result = self.run_pick(False, bars)
        self.assertGreaterEqual(self.clock, 9.3)
        self.assertLess(self.clock, 12)
        self.assertEqual((result["points"], result["collected"]), (1, 1))
        self.assertIn("83 → 26", self.f.db.finish.call_args.args[2])
        self.f.g.hold.assert_called_once_with("F", 0.10)

    def test_confirmed_work_still_running_at_timeout_keeps_receipt_pending(self):
        with self.assertRaisesRegex(Stopped, "作业结束状态未核实"):
            self.run_pick(
                True,
                lambda t: [(1210, 415, 80 if t < 3.25 else 35)] if t >= 1.8 else [],
            )
        self.assertGreaterEqual(self.clock, 90)
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.f.db.finish.assert_not_called()
        self.f.select.assert_not_called()

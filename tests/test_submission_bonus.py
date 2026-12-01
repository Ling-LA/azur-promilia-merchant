import unittest
from unittest.mock import Mock, call

from PIL import Image

from merchant.engine import Runner, verified
from merchant.ocr import OCRUnavailable
from merchant.vision import ROOT, Reader
from merchant.window import StopRequested


class SubmissionBonusTests(unittest.TestCase):
    def setUp(self):
        self.card = dict(
            slot=0,
            name="锋锐利喙大批收购",
            reward=15000,
            reward_up=True,
            state="提交订单",
            tier="普通",
            needs=[dict(item="锋锐利喙", have=40, want=40)],
        )
        self.payload = dict(card=self.card, slot=0, balance=211969, quota=(10, 15))
        self.after = dict(
            scene="orders", orders=[self.card], balance=227719, quota=(9, 15)
        )

    def test_identical_up_order_requires_exact_bonus_and_one_consumed_order(self):
        self.assertTrue(verified("submit", self.payload, self.after))
        for balance in (None, 211969, 226969, 227718, 227720):
            self.assertFalse(
                verified("submit", self.payload, dict(self.after, balance=balance))
            )
        for quota in ((10, 15), (8, 15), (9, 16), None):
            self.assertFalse(
                verified("submit", self.payload, dict(self.after, quota=quota))
            )
        for card in (
            dict(self.card, reward_up=False),
            {k: v for k, v in self.card.items() if k != "reward_up"},
        ):
            unmarked = dict(self.payload, card=card)
            self.assertFalse(verified("submit", unmarked, self.after))
            self.assertTrue(
                verified("submit", unmarked, dict(self.after, balance=226969))
            )

    def submit_runner(self, reads):
        runner = Runner.__new__(Runner)
        runner.g, runner.r, runner.facility, runner.log = Mock(), Mock(), Mock(), Mock()
        runner.run_day = "2026-11-30"
        runner.db = Mock(day=runner.run_day)
        runner.db.begin.return_value = 64
        runner.board_scroll = 0
        runner.tick, runner.check_day = Mock(), Mock()
        runner.g.frame.side_effect = reads
        runner.r.read.side_effect = lambda frame, scroll: frame
        runner.r.scene.side_effect = lambda frame: frame["scene"]
        runner.r.board_quota.side_effect = lambda frame: frame["quota"]
        runner.r.balance.side_effect = lambda frame: frame["balance"]
        return runner

    def test_verified_submit_waits_for_both_numbers_without_another_click(self):
        stable = dict(self.after, orders=[])
        for first in (dict(stable, quota=(10, 15)), dict(stable, balance=211969)):
            with self.subTest(first=first):
                runner = self.submit_runner([first, {"scene": "unknown"}, stable])
                runner.transact("submit", self.payload, (1054, 786))
                runner.facility.click.assert_called_once_with(1054, 786)
                runner.facility.dismiss_reward.assert_not_called()
                self.assertEqual(
                    runner.g.sleep.call_args_list, [call(0.25), call(0.25)]
                )
                runner.db.finish.assert_called_once_with(
                    64, "verified", "余额 211969 → 227719，订单余量 10 → 9"
                )

    def test_delayed_quota_timeout_or_ocr_outage_keeps_confirmed_submission(self):
        first = dict(self.after, orders=[], quota=(10, 15))
        for later in ([first] * 4, [OCRUnavailable("读取超时")]):
            with self.subTest(later=later):
                runner = self.submit_runner([first, *later])
                runner.transact("submit", self.payload, (1054, 786))
                runner.facility.click.assert_called_once_with(1054, 786)
                self.assertEqual(runner.g.sleep.call_count, len(later))
                runner.db.finish.assert_called_once_with(
                    64, "verified", "余额 211969 → 227719，订单余量尚未刷新（仍为 10）"
                )

    def test_stop_during_optional_receipt_read_keeps_verified_status(self):
        first = dict(self.after, orders=[], balance=211969)
        runner = self.submit_runner([first])
        runner.g.sleep.side_effect = StopRequested("F8")
        with self.assertRaises(StopRequested):
            runner.transact("submit", self.payload, (1054, 786))
        runner.facility.click.assert_called_once_with(1054, 786)
        runner.db.finish.assert_called_once_with(
            64, "verified", "余额尚未刷新（仍为 211969），订单余量 10 → 9"
        )

    def test_disagreeing_badge_on_a_fresh_board_cannot_authorize_submission(self):
        runner = Runner.__new__(Runner)
        runner.g, runner.log = Mock(), Mock()
        missing = dict(self.after, orders=[dict(self.card, reward_up=False)])
        runner.board = Mock(return_value=missing)
        runner.read = Mock(return_value=missing)
        self.assertEqual(
            runner.confirm_order(self.after, self.card, "submit"), (missing, None)
        )
        runner.g.click.assert_not_called()

    def test_cross_day_needs_saved_badge_and_exact_wallet_gain(self):
        runner = Runner.__new__(Runner)
        runner.db = Mock(day="2026-12-01")
        next_day = dict(self.after, orders=[], quota=(10, 15))
        for balance in (None, 211969, 226969, 227720):
            self.assertFalse(
                runner.receipt_matches(
                    "submit",
                    "2026-11-30",
                    self.payload,
                    dict(next_day, balance=balance),
                )
            )
        self.assertTrue(
            runner.receipt_matches("submit", "2026-11-30", self.payload, next_day)
        )
        self.assertFalse(
            runner.receipt_matches(
                "submit", "2026-11-30", dict(self.payload, balance=None), next_day
            )
        )

    def test_up_stamp_distinct_from_coin_and_numerals_across_resolutions(self):
        path = ROOT / "data/calibration/soak-changed-board.png"
        if not path.exists():
            self.skipTest("缺少本次权益订单实机画面")
        with Image.open(path) as source:
            frame = source.convert("RGB")
        reader = Reader(Mock())
        for size in ((2560, 1440), (1280, 720), (960, 540)):
            with self.subTest(size=size):
                rendered = frame.resize(size, Image.Resampling.LANCZOS).resize(
                    frame.size, Image.Resampling.LANCZOS
                )
                for dx in (0, 404, 807, 1210):
                    self.assertTrue(reader.reward_up(rendered, dx, 0))
                # Both controls come from the same live reward row.
                self.assertFalse(reader.reward_up(rendered, -152, 0))
                self.assertFalse(reader.reward_up(rendered, -102, 0))

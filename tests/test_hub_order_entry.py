import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.navigation import (
    CLOSE_RECEIPT,
    Navigation,
    OrderEntryUnavailable,
    SceneUnavailable,
)
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.window import normalize_frame
from tests.calibration_frames import CalibrationFrames


ORDER_BUTTON = (2054, 1286)


class HubOrderEntryReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        cls.frames = CalibrationFrames(
            "hub",
            "hub_720",
            "dispatch-hub-4138",
            "house-start-empty-small",
            "orders",
            "home_reward",
            transform=normalize_frame,
        )
        cls.frames["unknown"] = Image.new("RGB", (2560, 1440))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.now = 0.0
        self.game.frame.side_effect = self.frame
        self.game.sleep.side_effect = self.sleep
        self.enterContext(
            patch("merchant.navigation.time.monotonic", side_effect=lambda: self.now)
        )

    def frame(self):
        self.reads += 1
        self.assertLess(self.reads, 200, "场景转换超过了回放允许的观测次数")
        return self.frames[self.page]

    def sleep(self, seconds):
        self.now += seconds
        self.assertLess(self.now, 60, "一次本地入口恢复不应进入长时间等待")

    def transitions(self, start, *changes):
        self.page, self.reads = start, 0
        self.reads_before_click = []
        self.game.click.reset_mock()
        remaining = iter(changes)

        def click(x, y):
            step = next(remaining, None)
            self.assertIsNotNone(step, f"{self.page} 出现计划外点击 {(x, y)}")
            point, following = step
            self.assertEqual((x, y), point)
            self.reads_before_click.append(self.reads)
            self.page = following

        self.game.click.side_effect = click

    def test_real_native_and_720_hub_enter_board_and_count_exactly_once(self):
        for hub in ("hub", "hub_720", "dispatch-hub-4138"):
            with self.subTest(hub=hub):
                self.transitions(hub, (ORDER_BUTTON, "orders"))
                before = self.nav.board_entries
                self.assertIs(self.nav.go("orders"), self.frames["orders"])
                self.assertEqual(self.nav.board_entries, before + 1)
                self.game.click.assert_called_once_with(*ORDER_BUTTON)
                self.assertIs(self.nav.go("orders"), self.frames["orders"])
                self.assertEqual(self.nav.board_entries, before + 1)
                self.game.click.assert_called_once()

    def test_missed_first_click_rechecks_visible_hub_and_retries_once(self):
        self.transitions(
            "hub", (ORDER_BUTTON, "dispatch-hub-4138"), (ORDER_BUTTON, "orders")
        )
        result = self.nav.enter_orders_from_hub(self.frames["hub"])
        self.assertIs(result, self.frames["orders"])
        self.assertEqual(self.game.click.call_args_list, [call(*ORDER_BUTTON)] * 2)
        first, second = self.reads_before_click
        self.assertGreaterEqual(second - first, 2)
        self.assertEqual(self.nav.board_entries, 0)

    def test_hub_heading_and_order_label_without_clickable_icon_receive_no_input(self):
        covered = self.frames["hub"].copy()
        covered.paste((50, 50, 50), (2009, 1238, 2101, 1328))
        self.assertTrue(self.nav.matches_scene(covered, "hub", "hub"))
        self.assertEqual(self.nav.scene(covered), "hub")
        self.enterContext(patch.dict(self.frames, covered=covered))
        self.transitions("covered")
        with self.assertRaises(SceneUnavailable) as stopped:
            self.nav.enter_orders_from_hub(covered)
        self.assertNotIsInstance(stopped.exception, OrderEntryUnavailable)
        self.game.click.assert_not_called()

    def test_normalized_1060_by_596_hub_thumbnail_opens_order_board(self):
        self.transitions("house-start-empty-small", (ORDER_BUTTON, "orders"))
        self.assertIs(self.nav.go("orders"), self.frames["orders"])
        self.game.click.assert_called_once_with(*ORDER_BUTTON)
        self.assertEqual(self.nav.board_entries, 1)

    def test_late_home_reward_dismisses_then_reenters_visible_hub(self):
        close = CLOSE_RECEIPT["home_reward"]
        self.transitions(
            "hub_720",
            (ORDER_BUTTON, "home_reward"),
            (close, "hub_720"),
            (ORDER_BUTTON, "orders"),
        )
        self.assertIs(self.nav.go("orders"), self.frames["orders"])
        self.assertEqual(
            self.game.click.call_args_list,
            [call(*ORDER_BUTTON), call(*close), call(*ORDER_BUTTON)],
        )
        self.assertEqual(self.nav.board_entries, 1)

    def test_late_home_reward_over_open_board_needs_no_second_entry_click(self):
        close = CLOSE_RECEIPT["home_reward"]
        self.transitions("hub", (ORDER_BUTTON, "home_reward"), (close, "orders"))
        self.assertIs(self.nav.go("orders"), self.frames["orders"])
        self.assertEqual(
            self.game.click.call_args_list, [call(*ORDER_BUTTON), call(*close)]
        )
        self.assertEqual(self.nav.board_entries, 1)

    def test_unknown_destination_preserves_uncertainty_without_another_click(self):
        self.transitions("hub", (ORDER_BUTTON, "unknown"))
        with self.assertRaises(SceneUnavailable) as stopped:
            self.nav.enter_orders_from_hub(self.frames["hub"])
        self.assertNotIsInstance(stopped.exception, OrderEntryUnavailable)
        self.game.click.assert_called_once_with(*ORDER_BUTTON)
        self.assertEqual(self.nav.board_entries, 0)

    def test_still_on_confirmed_entry_after_two_clicks_has_bounded_failure(self):
        self.transitions(
            "hub_720", (ORDER_BUTTON, "hub_720"), (ORDER_BUTTON, "hub_720")
        )
        with self.assertRaises(OrderEntryUnavailable):
            self.nav.go("orders")
        self.assertEqual(self.game.click.call_args_list, [call(*ORDER_BUTTON)] * 2)
        self.assertGreaterEqual(self.reads - self.reads_before_click[-1], 2)
        self.assertEqual(self.nav.board_entries, 0)

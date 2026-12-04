import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from merchant.background import BackgroundGame
from merchant.engine import Runner
from merchant.market_list import (
    market_first_row_aligned,
    market_last_row_clipped,
    market_position,
    same_market_position,
)
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader, difference, miniature
from merchant.window import normalize_frame


class MarketListReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        with Image.open(ROOT / "tests/fixtures/market-list-top.webp") as image:
            cls.top = normalize_frame(image)
        with Image.open(ROOT / "tests/fixtures/market-list-last.webp") as image:
            cls.bottom = normalize_frame(image)

    def setUp(self):
        self.runner = object.__new__(Runner)
        self.runner.board_scroll = 0
        self.runner.r = self.reader
        self.runner.g = Mock()
        self.scrolls = []
        self.page = self.top
        self.runner.g.frame.side_effect = lambda: self.page

        def wheel(x, y, ticks):
            self.scrolls.append(ticks)
            self.page = self.top if ticks > 0 else self.bottom

        self.runner.g.scroll.side_effect = wheel

    def test_real_card_titles_survive_clipping_and_small_client_scaling(self):
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                frame = normalize_frame(self.top.resize((width, width * 9 // 16)))
                position = market_position(frame)
                self.assertEqual(len(position), 10)
                self.assertTrue(market_first_row_aligned(position))
                self.assertTrue(market_last_row_clipped(position))
                self.assertTrue(same_market_position(position, market_position(frame)))
        self.assertFalse(market_first_row_aligned(market_position(self.bottom)))
        self.assertFalse(market_last_row_clipped(market_position(self.bottom)))

    def test_ignores_animated_art_but_not_a_changed_name_or_row_position(self):
        changed = self.top.copy()
        art = ImageDraw.Draw(changed)
        for x, y, _ in market_position(self.top):
            art.rectangle((x + 260, y + 58, x + 385, y + 115), fill=(50, 127, 200))
        box = (875, 350, 1739, 1130)
        self.assertGreater(
            difference(miniature(self.top.crop(box)), miniature(changed.crop(box))), 1.5
        )
        before = market_position(self.top)
        self.assertTrue(same_market_position(before, market_position(changed)))
        changed.paste(self.top.crop((1328, 358, 1561, 408)), (887, 358))
        self.assertFalse(same_market_position(before, market_position(changed)))
        self.assertFalse(same_market_position(before, market_position(self.bottom)))

    def test_top_probes_an_initial_full_page_and_returns_to_the_same_first_cards(self):
        actual, position = self.runner.top()
        self.assertIs(actual, self.top)
        self.assertTrue(market_first_row_aligned(position))
        self.assertTrue(any(t < 0 for t in self.scrolls))
        self.assertGreater(self.scrolls[-1], 0)
        self.runner.g.click.assert_not_called()

    def test_walks_to_top_then_bottom_with_readable_last_prices(self):
        self.page = self.bottom
        states = list(self.runner.pages())
        self.assertEqual(len(states), 2)
        self.assertTrue(all(s["products"] and s["scene"] == "market" for s in states))
        self.assertEqual(states[-1]["products"][-1]["name"], "空脉叶片")
        self.assertEqual(self.scrolls[:2], [48, 48])
        self.runner.g.click.assert_not_called()

    def test_blocked_wheel_cannot_certify_a_full_top_or_clipped_middle(self):
        self.runner.g.scroll.side_effect = None
        for frame in (self.top, self.bottom):
            with self.subTest(first=market_position(frame)[0][1]):
                self.page = frame
                self.runner.g.scroll.reset_mock()
                with self.assertRaisesRegex(SceneUnavailable, "未移动"):
                    self.runner.top()
                self.assertLessEqual(self.runner.g.scroll.call_count, 3)
                self.runner.g.click.assert_not_called()

    def test_lost_market_scene_never_scrolls(self):
        self.page = Image.new("RGB", self.top.size, "black")
        with self.assertRaises(SceneUnavailable):
            self.runner.top()
        self.runner.g.scroll.assert_not_called()

    def test_background_swipes_only_in_the_card_gutter_and_verifies_both_ends(self):
        game = self.runner.g = Mock(spec=BackgroundGame)
        game.uses_background_touch = True
        game.frame.side_effect = lambda: self.page
        self.page = self.bottom
        moves = []

        def drag(start, end):
            self.assertEqual(start[0], end[0])
            self.assertTrue(1300 < start[0] < 1316)
            self.assertTrue(all(346 < y < 1160 for _, y in (start, end)))
            self.assertTrue(0 < abs(end[1] - start[1]) <= 320)
            moves.append((start, end))
            self.page = self.top if end[1] > start[1] else self.bottom

        game.drag.side_effect = drag
        pages = list(self.runner.pages())
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[-1]["products"][-1]["name"], "空脉叶片")
        self.assertTrue(any(end[1] > start[1] for start, end in moves))
        self.assertTrue(any(end[1] < start[1] for start, end in moves))
        self.assertNotEqual(moves[-1], moves[-2])
        game.scroll.assert_not_called()
        game.click.assert_not_called()

    def test_background_rechecks_market_before_every_gesture(self):
        game = self.runner.g = Mock(spec=BackgroundGame)
        game.uses_background_touch = True
        game.frame.return_value = Image.new("RGB", self.top.size, "black")
        with self.assertRaises(SceneUnavailable):
            self.runner.scroll(-3)
        game.drag.assert_not_called()
        game.scroll.assert_not_called()

    def test_aligned_background_uses_wheel_only_in_verified_market_gutter(self):
        game = self.runner.g
        game.uses_background_touch = game.uses_aligned_pointer = True
        self.runner.scroll(3)
        game.scroll.assert_called_once_with(1308, 760, 3)
        self.runner.scroll(-2, alternate=True)
        game.scroll.assert_called_with(1308, 845, -2)
        game.scroll.reset_mock()
        self.page = Image.new("RGB", self.top.size, "black")
        self.runner.scroll(0)
        with self.assertRaises(SceneUnavailable):
            self.runner.scroll(2)
        game.scroll.assert_not_called()
        game.drag.assert_not_called()

import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from merchant.vision import ROOT, Reader, card_rows, sale_boxes, week_box
from merchant.window import (
    REFERENCE_SIZE,
    Game,
    Stopped,
    check_layout,
    map_pixel,
    normalize_frame,
)


class WindowScaleTests(unittest.TestCase):
    def test_layout_validation(self):
        for size in ((960, 540), (1366, 768), (1920, 1080), (3840, 2160)):
            check_layout(*size, live=True)
        for size in ((800, 450), (1920, 1200), (3440, 1440), (0, 0)):
            with self.subTest(size=size), self.assertRaises(Stopped):
                check_layout(*size, live=True)

    def test_corners_and_recorded_pixels(self):
        for size in ((960, 540), (1366, 768), (1920, 1080), (3840, 2160)):
            width, height = size
            for point in ((0, 0), (width // 2, height // 2), (width - 1, height - 1)):
                with self.subTest(size=size, point=point):
                    recorded = map_pixel(*point, size, REFERENCE_SIZE)
                    x, y = map_pixel(*recorded, REFERENCE_SIZE, size)
                    self.assertTrue(0 <= x < width and 0 <= y < height)
                    self.assertLessEqual(max(abs(x - point[0]), abs(y - point[1])), 1)
            bottom_right = map_pixel(2559, 1439, REFERENCE_SIZE, size)
            self.assertEqual(bottom_right, (width - 1, height - 1))
        with self.assertRaises(ValueError):
            map_pixel(-1, 20, (1920, 1080), REFERENCE_SIZE)

    def test_local_capture_aligns_with_full_frame(self):
        game = Mock()
        rng = np.random.default_rng(10)
        for width, height in ((960, 540), (1366, 768), (3840, 2160)):
            # A synthetic textured patch models an icon on a monitor left of primary.
            source = Image.new("RGB", (width, height))
            source.paste(
                Image.fromarray(rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)),
                (width // 2 - 70, height // 2 - 70),
            )
            game.rect.return_value = (-width, 37, width, height)

            def grab(bbox, all_screens):
                self.assertTrue(all_screens)
                left, top, right, bottom = bbox
                return source.crop((left + width, top - 37, right + width, bottom - 37))

            frame = normalize_frame(source)
            with patch("merchant.window.ImageGrab.grab", side_effect=grab):
                for box in ((1253, 701, 1310, 758), (2559, 1439, 2560, 1440)):
                    actual = np.asarray(Game.region(game, box), dtype=int)
                    expected = np.asarray(frame.crop(box), dtype=int)
                    with self.subTest(size=source.size, box=box):
                        self.assertLessEqual(np.abs(actual - expected).max(), 1)


class BalanceScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(None)

    def sample(self, stem):
        path = ROOT / "data" / "calibration" / f"{stem}.png"
        if not path.exists():
            self.skipTest(f"缺少实机截图 {stem}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_right_aligned_amount_at_multiple_sizes(self):
        for stem, balance in (
            ("orders", 13493),
            ("board-day10", 201469),
            ("sale-done", 15509),
        ):
            source = self.sample(stem)
            for size in (
                (1280, 720),
                (1366, 768),
                (1600, 900),
                (1920, 1080),
                (2560, 1440),
                (3840, 2160),
            ):
                with self.subTest(stem=stem, size=size):
                    frame = normalize_frame(
                        source.resize(size, Image.Resampling.LANCZOS)
                    )
                    self.assertEqual(self.reader.balance(frame), balance)

    def test_partial_leading_digit_gap_or_missing_suffix_rejected(self):
        for box in ((2294, 42, 2308, 61), (2323, 42, 2342, 79), (2343, 42, 2384, 79)):
            frame = self.sample("orders")
            ImageDraw.Draw(frame).rectangle(box, fill=(48, 60, 65))
            self.assertIsNone(self.reader.balance(frame))

    def test_native_720p_wallet(self):
        source = Image.new("RGB", (1280, 720))
        with Image.open(ROOT / "tests" / "fixtures" / "balance-720p.png") as tile:
            source.paste(tile, (1090, 16))
        self.assertEqual(self.reader.balance(normalize_frame(source)), 201469)


class NativeMarketScaleTests(unittest.TestCase):
    def test_native_720p_week_badge_and_refresh_counter(self):
        reader = Reader(None)
        fixtures = ROOT / "tests" / "fixtures"
        with Image.open(fixtures / "market-hud-720p.png") as image:
            market = normalize_frame(image)
        (row,) = card_rows(market)
        self.assertEqual(
            reader.market_count(market, sale_boxes(row)["qty"][0], "qty"), 60
        )
        self.assertEqual(
            reader.market_count(market, week_box(market), "week"), (0, 10000000)
        )
        orders = Image.new("RGB", (1280, 720))
        with Image.open(fixtures / "refresh-720p.png") as image:
            orders.paste(image, (1210, 665))
        self.assertEqual(reader.board_refresh(normalize_frame(orders)), 5)

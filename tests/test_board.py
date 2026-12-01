import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from merchant.engine import Runner
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader, miniature, order_layout


class BoardReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)

    def replay(self, name, scroll=0):
        path = ROOT / "data" / "calibration" / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少实机录屏帧 {name}")
        with Image.open(path) as image:
            return self.reader.read(image.convert("RGB"), board_scroll=scroll)

    def test_four_live_orders_are_read_without_scrolling_on_hub_entry_and_recheck(self):
        path = ROOT / "data/calibration/soak-four-current.png"
        if not path.exists():
            self.skipTest("缺少实机四单同屏截图")
        with Image.open(path) as source:
            four = source.convert("RGB")
        with Image.open(ROOT / "data/calibration/hub.png") as source:
            hub = source.convert("RGB")
        game = Mock()
        game.frame.return_value = hub

        def enter(x, y):
            self.assertEqual((x, y), (2054, 1286))
            game.frame.return_value = four

        game.click.side_effect = enter
        runner = Runner(game, self.reader, Mock(), {}, log=Mock())
        expected = [
            "森镜木鼓大量委托",
            "月麻布大量供应",
            "森镜木鼓大量委托",
            "精鞣皮革大量供应",
        ]
        for reading in range(2):
            board = runner.board()
            self.assertEqual(board["quota"], (4, 15))
            self.assertEqual(
                [(c["slot"], c["name"]) for c in board["orders"]],
                list(enumerate(expected)),
            )
            if reading == 0:
                # A previous visit may have the same commissions in a different order.
                runner.board_view = dict(
                    board,
                    orders=[dict(c, slot=(c["slot"] + 1) % 4) for c in board["orders"]],
                )
        self.assertEqual(runner.slot_positions, dict.fromkeys(range(4), 0))
        game.scroll.assert_not_called()
        self.assertEqual(runner.log.call_count, 2)
        self.assertIn("当前屏已读全 4 张", runner.log.call_args.args[0])

    def test_single_visible_row_at_unknown_scroll_does_not_assume_top(self):
        view = dict(scene="orders", quota=(4, 15), orders=[])
        runner = Runner(Mock(), Mock(), Mock(), {}, log=Mock())
        runner.nav.go = Mock()
        runner.top_board_ids = {("old",): 1}
        runner.board_scroll = 660
        runner._scan_board = Mock(return_value=view)
        self.assertIs(runner.board(), view)
        runner._scan_board.assert_called_once_with(None)
        runner.r.read.assert_not_called()

    def scrolling_replay(self, frames):
        game = Mock()
        frame = None
        index = 0

        def scroll(x, y, direction):
            nonlocal frame, index
            # The recorded views are two wheel notches apart in both directions.
            index = max(0, min(index - round(direction / 2), len(frames) - 1))
            with Image.open(frames[index]) as source:
                frame = source.convert("RGB")

        game.scroll.side_effect = scroll
        game.frame.side_effect = lambda: frame
        runner = Runner(game, self.reader, Mock(), {}, log=Mock())
        runner.nav.go = Mock()
        return runner

    def test_seven_card_quota_and_original_slot_numbers(self):
        frames = sorted((ROOT / "data/calibration/soak-seven-fixed").glob("view-*.png"))
        if len(frames) != 12:
            self.skipTest("缺少实机七单整板采集帧")
        board = self.scrolling_replay(frames).board()
        self.assertEqual(board["quota"], (7, 15))
        self.assertEqual([c["slot"] for c in board["orders"]], [2, 3, 5, 6, 7, 8, 9])

    def test_quota_reads_cream_digits_at_different_client_sizes(self):
        with Image.open(ROOT / "tests/fixtures/board-quota-seven.png") as tile:
            source = Image.new("RGB", (2560, 1440))
            source.paste(tile, (1496, 122))
        for size in ((1280, 720), (1366, 768), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                frame = source.resize(size).resize(source.size)
                self.assertEqual(self.reader.board_quota(frame), (7, 15))
        ImageDraw.Draw(source).rectangle((1680, 124, 1789, 167), fill="black")
        self.assertIsNone(self.reader.board_quota(source))

    def test_second_row_scroll_offsets(self):
        for filename in ("board-lower", "board-end"):
            with self.subTest(filename=filename):
                board = self.replay(filename, 299)
                self.assertEqual(board["scene"], "orders")
                self.assertEqual(board["quota"], (6, 15))
                self.assertEqual(
                    [(c["slot"], c["reward"]) for c in board["orders"]],
                    [(4, 25000), (5, 15000), (6, 15000)],
                )
                first, double, ready = board["orders"]
                self.assertEqual(first["needs"][0]["item"], "月麻布")
                self.assertEqual([n["want"] for n in double["needs"]], [20, 67])
                self.assertEqual(ready["state"], "提交订单")

    def test_two_digit_quota_and_item_counts(self):
        board = self.replay("board-day10", 269)
        self.assertEqual(board["scene"], "orders")
        self.assertEqual(board["quota"], (10, 15))
        self.assertEqual(board["refresh"], 6)
        self.assertEqual(board["balance"], 201469)
        self.assertEqual(board["orders"][2]["needs"][0]["item"], "森镜木鼓")
        cards = [
            (
                card["slot"],
                card["tier"],
                card["reward"],
                [(n["have"], n["want"]) for n in card["needs"]],
            )
            for card in board["orders"]
        ]
        self.assertEqual(
            cards,
            [
                (4, "普通", 15000, [(18, 20), (0, 67)]),
                (5, "普通", 15000, [(40, 40)]),
                (6, "高级", 160000, [(0, 29)]),
                (7, "中级", 25000, [(6, 73)]),
            ],
        )

    def test_refresh_five_and_background_strokes(self):
        self.assertEqual(self.replay("board-refresh5")["refresh"], 5)
        source = ROOT / "data" / "calibration" / "board-refresh5.png"
        with Image.open(source) as im:
            frame = im.convert("RGB")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((2470, 1345, 2480, 1376), fill=(47, 119, 147))
        draw.rectangle((2473, 1362, 2475, 1369), fill="white")
        self.assertEqual(self.reader.board_refresh(frame), 5)
        # A second digit-sized glyph cannot be a verified single counter.
        draw.rectangle((2472, 1351, 2476, 1369), fill="white")
        self.assertIsNone(self.reader.board_refresh(frame))

    def test_touching_three_digit_material_amounts(self):
        with Image.open(ROOT / "tests/fixtures/order-soil-133.png") as crop:
            source = Image.new("RGB", (2560, 1440), "white")
            source.paste(crop, (1289, 562))
        for size in (
            (1280, 720),
            (1366, 768),
            (1600, 900),
            (1920, 1080),
            source.size,
            (3840, 2160),
        ):
            with self.subTest(size=size):
                frame = source.resize(size).resize(source.size)
                self.assertEqual(order_layout(frame, 1), [1462])
                self.assertEqual(
                    self.reader.board_number(
                        frame, (1401, 648, 1523, 696), "ratio", "133/155"
                    ),
                    (133, 133),
                )

    def test_red_fruit_icon_and_quantity_from_second_capture(self):
        with Image.open(ROOT / "tests/fixtures/order-red-fruit-material.png") as sample:
            original = sample.convert("RGB")
        for scale in (1, 0.75, 0.5):
            with self.subTest(scale=scale):
                size = tuple(round(length * scale) for length in original.size)
                tile = original.resize(size).resize(original.size)
                icon = miniature(tile.crop((40, 33, 106, 98)), (26, 26))
                self.assertEqual(self.reader.item(icon), "红果")
                self.assertEqual(
                    self.reader.board_number(tile, (12, 93, 134, 141), "ratio"),
                    (54, 400),
                )

    def test_materials_on_independent_captures(self):
        samples = (
            (
                "order-materials-beak-meat-wood.png",
                (("锋锐利喙", 40), ("兽肉", 80), ("软木", 400)),
            ),
            ("order-material-yellow-gem.png", (("黄玉", 10),)),
        )
        for filename, expected in samples:
            with Image.open(ROOT / "tests/fixtures" / filename) as source:
                sheet = source.convert("RGB")
            for col, (item, amount) in enumerate(expected):
                original = sheet.crop((303 * col, 0, 303 * (col + 1), sheet.height))
                for scale in (1, 0.75, 0.5):
                    with self.subTest(item=item, scale=scale):
                        size = tuple(round(v * scale) for v in original.size)
                        tile = original.resize(size).resize(original.size)
                        self.assertEqual(
                            self.reader.order_title(tile.crop((0, 0, 303, 58))),
                            item + "大批收购",
                        )
                        icon = miniature(tile.crop((126, 137, 192, 202)), (26, 26))
                        self.assertEqual(self.reader.item(icon), item)
                        self.assertEqual(
                            self.reader.board_number(
                                tile, (98, 197, 220, 245), "ratio"
                            ),
                            (amount, amount),
                        )

    def test_full_board_and_single_card_confirmation_at_different_offsets(self):
        folder = ROOT / "data/calibration/soak-board-comparison"
        frames = sorted(folder.glob("full-*.png"))
        if len(frames) != 12 or not (folder / "bottom-final.png").is_file():
            self.skipTest("缺少实机逐卡采集帧")
        runner = self.scrolling_replay(frames)
        board = runner.board()
        self.assertEqual(board["quota"], (10, 15))
        self.assertEqual(len(board["orders"]), 10)
        frames[0] = folder / "slot0-12.png"
        frames[-1] = folder / "bottom-final.png"
        for slot, item, amount in (
            (0, "锋锐利喙", 40),
            (4, "兽肉", 80),
            (8, "软木", 400),
            (9, "黄玉", 10),
        ):
            with self.subTest(slot=slot):
                _, card = runner.confirm_order(board, board["orders"][slot], "submit")
                self.assertIsNotNone(card)
                self.assertEqual(card["name"], item + "大批收购")
                self.assertEqual((card["state"], card["reward"]), ("提交订单", 15000))
                self.assertEqual(len(card["needs"]), 1)
                need = card["needs"][0]
                self.assertEqual(
                    (need["item"], need["have"], need["want"]), (item, amount, amount)
                )
                # A known title must not fill in an obscured, registered material icon.
                cx, cy = need["center"], need["y"]
                ImageDraw.Draw(runner.g.frame()).rectangle(
                    (cx - 33, cy - 34, cx + 32, cy + 30), fill="black"
                )
                obscured = next(c for c in runner.read()["orders"] if c["slot"] == slot)
                self.assertEqual(obscured["needs"][0]["item"], "")

    def test_rewards_with_clipped_coin_after_resizing(self):
        path = ROOT / "data" / "calibration" / "board-day10.png"
        if not path.is_file():
            self.skipTest("缺少实机录屏帧 board-day10")
        with Image.open(path) as image:
            source = image.convert("RGB")
        for size in ((1280, 720), (1366, 768), (1600, 900), (1920, 1080), (3840, 2160)):
            with self.subTest(size=size):
                board = self.reader.read(source.resize(size).resize(source.size), 269)
                self.assertEqual(
                    [c["reward"] for c in board["orders"]],
                    [15000, 15000, 160000, 25000],
                )
                self.assertEqual(
                    [
                        (n["have"], n["want"])
                        for c in board["orders"]
                        for n in c["needs"]
                    ],
                    [(18, 20), (0, 67), (40, 40), (0, 29), (6, 73)],
                )

    def test_native_1080p_reward_excludes_coin_and_up_badge(self):
        source = Image.new("RGB", (1920, 1080))
        with Image.open(
            ROOT / "tests/fixtures/order-reward-15000-native-1080p.png"
        ) as crop:
            source.paste(crop, (740, 516))
        frame = source.resize((2560, 1440))
        self.assertEqual(
            self.reader.board_number(frame, (991, 693, 1157, 750), "reward", "X150000"),
            15000,
        )

    def test_720p_page_heading_required(self):
        for stem, expected in (
            ("cart", "market"),
            ("sale-confirm", "unknown"),
            ("market_settlement", "unknown"),
            ("market_news", "unknown"),
            ("hub", "unknown"),
            ("map", "unknown"),
        ):
            with self.subTest(stem=stem):
                path = ROOT / "data/calibration" / (stem + ".png")
                if not path.is_file():
                    self.skipTest(f"缺少实机录屏帧 {stem}")
                with Image.open(path) as image:
                    frame = (
                        image.convert("RGB").resize((1280, 720)).resize((2560, 1440))
                    )
                self.assertEqual(self.reader.scene(frame), expected)
                if stem == "cart":
                    ImageDraw.Draw(frame).rectangle(
                        (892, 254, 1076, 310), fill=(35, 62, 74)
                    )
                    self.assertEqual(self.reader.scene(frame), "unknown")

    def test_native_720p_and_900p_order_names(self):
        expected = [
            "烟花工坊大采购",
            "苔覆土壤大批收购",
            "森镜木鼓大量委托",
            "月麻布大量供应",
        ]
        with Image.open(
            ROOT / "tests/fixtures/order-titles-native-720p-900p.png"
        ) as sheet:
            width, height = sheet.width // 4, sheet.height // 2
            for row in range(2):
                for col, name in enumerate(expected):
                    with self.subTest(row=row, col=col):
                        box = (
                            col * width,
                            row * height,
                            (col + 1) * width,
                            (row + 1) * height,
                        )
                        self.assertEqual(
                            self.reader.label(sheet, box, "order_name"), name
                        )
            soil = sheet.crop((width, 0, width * 2, height))
            other_prefix = sheet.crop((width * 2, 0, width * 2 + 46, height))
        # Keep seven of the eight printed characters, substituting only the first.
        soil.paste(other_prefix, (0, 0))
        self.assertIsNone(self.reader.order_title(soil))
        ImageDraw.Draw(soil).rectangle((0, 0, 141, height), fill="white")
        self.assertIsNone(self.reader.order_title(soil))

    def test_optional_title_bank_missing_still_permits_ocr(self):
        with patch("merchant.vision.Path.is_file", return_value=False):
            reader = Reader(Mock())
        self.assertFalse(reader.order_titles)
        reader.ocr.fields.return_value = {"title": "未收录委托"}
        blank = Image.new("RGB", (303, 58), "white")
        self.assertEqual(
            reader.fields(blank, {"title": ("order_name", (0, 0, *blank.size), False)}),
            {"title": "未收录委托"},
        )

    def test_refresh_counts_after_resizing_client_capture(self):
        for filename, expected in (("board-refresh5", 5), ("board-day10", 6)):
            path = ROOT / "data" / "calibration" / (filename + ".png")
            if not path.is_file():
                self.skipTest(f"缺少实机录屏帧 {filename}")
            with Image.open(path) as source:
                original = source.convert("RGB")
            for size in (
                (1280, 720),
                (1366, 768),
                (1600, 900),
                (1920, 1080),
                (3840, 2160),
            ):
                with self.subTest(filename=filename, size=size):
                    frame = original.resize(size).resize(original.size)
                    self.assertEqual(self.reader.board_refresh(frame), expected)

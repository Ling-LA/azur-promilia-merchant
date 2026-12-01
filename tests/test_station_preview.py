import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from merchant.facility import Facility
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.station_preview import (
    describe_preview,
    dividers,
    edges,
    more_below,
    shift_down,
)
from merchant.vision import ROOT, Reader


class StationPreviewReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.reader = Reader(cls.ocr)
        cls.images = {}
        for name in (
            "station-source",
            "station-preview-top",
            "station-preview-bottom",
            "station-detail",
        ):
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.exists():
                raise unittest.SkipTest("缺少投食点实机截图")
            with Image.open(path) as image:
                cls.images[name] = image.convert("RGB")

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def replay(self, item, *, initial=None, up=None, down=None, ignore_wheel=False):
        top = up or self.images["station-preview-top"]
        bottom = down or self.images["station-preview-bottom"]
        shown = initial or top
        game = Mock()
        fac = Facility(game, self.reader, Mock())
        fac.nav = Navigation(game, self.reader, fac)

        def scroll(x, y, ticks):
            nonlocal shown
            self.assertTrue(350 < x < 790 and 730 < y < 1205)
            if not ignore_wheel:
                shown = top if ticks > 0 else bottom

        game.scroll.side_effect = scroll
        game.frame.side_effect = lambda: shown
        result = describe_preview(fac, shown, item)
        game.click.assert_not_called()
        game.hold.assert_not_called()
        return result, game

    def test_real_complete_roster_distinguishes_torn_and_complete_pelts(self):
        r, _ = self.replay("完整的兽皮", initial=self.images["station-preview-bottom"])
        self.assertEqual((r.status, r.complete), ("not_listed", True))
        self.assertEqual(
            set(r.names),
            {
                "新鲜的兽肉",
                "新鲜的禽肉",
                "破损的兽皮",
                "普通的恩赞奇波蛋",
                "稀有的恩赞奇波蛋",
                "闪耀的奇波蛋·火",
                "闪耀的奇波蛋·水",
            },
        )
        self.assertEqual(
            shift_down(
                edges(self.images["station-preview-top"]),
                edges(self.images["station-preview-bottom"]),
            ),
            332,
        )
        for top in (self.images["station-source"], self.images["station-preview-top"]):
            r, g = self.replay("破损的兽皮", up=top)
            self.assertEqual(r.status, "available")
            self.assertTrue(all(c.args[2] > 0 for c in g.scroll.call_args_list))

    def test_gray_lock_fire_and_water_are_distinct(self):
        for item, state in (
            ("闪耀的奇波蛋·水", "locked"),
            ("闪耀的奇波蛋·火", "available"),
        ):
            with self.subTest(item=item):
                result, _ = self.replay(item)
                self.assertEqual(result.status, state)
        obscured = self.images["station-preview-bottom"].copy()
        ImageDraw.Draw(obscured).rectangle((364, 1171, 565, 1206), fill=(72, 68, 64))
        self.assertEqual(
            self.replay("闪耀的奇波蛋·水", down=obscured)[0].status, "unknown"
        )

    def test_small_wheel_steps_keep_absolute_rows_across_clipped_edges(self):
        box = (340, 715, 805, 1209)
        top = self.images["station-preview-top"]
        bottom = self.images["station-preview-bottom"]
        width, height = box[2] - box[0], box[3] - box[1]
        sheet = Image.new("RGB", (width, height + 332))
        sheet.paste(top.crop(box), (0, 0))
        sheet.paste(bottom.crop(box), (0, 332))
        pages = []
        for offset in (0, 83, 166, 249, 332):
            frame = top.copy()
            frame.paste(sheet.crop((0, offset, width, offset + height)), box)
            pages.append(frame)
        pos = 2
        game = Mock()
        fac = Facility(game, self.reader, Mock())
        fac.nav = Navigation(game, self.reader, fac)

        def scroll(x, y, ticks):
            nonlocal pos
            pos = 0 if ticks > 0 else min(4, pos + 1)

        game.scroll.side_effect = scroll
        game.frame.side_effect = lambda: pages[pos]
        result = describe_preview(fac, pages[pos], "完整的兽皮")
        self.assertEqual(
            (result.status, result.complete, len(result.names)), ("not_listed", True, 7)
        )
        self.assertIn("普通的恩赞奇波蛋", result.names)
        self.assertNotIn("波蛋", result.names)
        game.click.assert_not_called()

    def test_initial_empty_number_cannot_replace_the_station_that_opened_the_preview(
        self,
    ):
        game = Mock()
        fac = Facility(game, self.reader, Mock())
        top = self.images["station-preview-top"]
        game.frame.return_value = top
        fac.station_name = Mock(side_effect=[None, "投食点2/6"])
        result = describe_preview(fac, top, "完整的兽皮", expected_station="投食点1/6")
        self.assertEqual(
            (result.status, result.complete, result.names), ("unknown", False, ())
        )
        game.frame.assert_called_once()
        game.scroll.assert_not_called()

    def live_scroll(self):
        folder = ROOT / "data/calibration/station-preview-live"
        if not (folder / "left-07.png").is_file():
            self.skipTest("缺少逐帧实机滚动轨迹")
        pages = []
        for i in range(8):
            if i in (0, 4):
                with Image.open(folder / f"full-{i:02}.png") as img:
                    background = img.convert("RGB")
            frame = background.copy()
            with Image.open(folder / f"left-{i:02}.png") as img:
                frame.paste(img, (326, 630))
            pages.append(frame)
        return pages

    def replay_live_identity(self, pages, final_names):
        game = Mock()
        fac = Facility(game, self.reader, Mock())
        station = "投食点1/6"
        pending = iter(final_names)
        events = []
        pos = 0

        def scroll(x, y, ticks):
            nonlocal pos
            self.assertEqual((x, y), (466, 957))
            events.append(("scroll", ticks))
            pos = min(7, pos + 1)

        def observed(frame, scene):
            self.assertIs(frame, pages[pos])
            self.assertEqual(scene, "gather")
            name = next(pending, station) if pos == 7 else station
            events.append(("identity", name))
            return name

        fac.station_name = Mock(side_effect=observed)
        game.scroll.side_effect = scroll
        game.frame.side_effect = lambda: pages[pos]
        out = describe_preview(fac, pages[0], "完整的兽皮")
        game.click.assert_not_called()
        game.hold.assert_not_called()
        return out, events

    def test_live_scroll_trajectory_reads_all_seven_after_a_blank_final_station_number(
        self,
    ):
        pages = self.live_scroll()
        self.assertEqual(
            [more_below(f, max(dividers(f))) for f in pages],
            [True] * 6 + [False, False],
        )
        self.assertEqual(shift_down(edges(pages[0]), edges(pages[-1])), 332)
        self.assertEqual(
            [shift_down(edges(pages[i - 1]), edges(pages[i])) for i in range(3, 7)],
            [96, 90, 90, 62],
        )
        out, events = self.replay_live_identity(pages, [None, None, "投食点1/6"])
        self.assertEqual(
            (out.status, out.complete, len(out.names)), ("not_listed", True, 7)
        )
        self.assertIn("破损的兽皮", out.names)
        begin = events.index(("identity", None))
        self.assertEqual(
            events[begin : begin + 3],
            [("identity", None), ("identity", None), ("identity", "投食点1/6")],
        )

    def test_changed_station_or_three_blank_reads_preserve_unknown_even_with_seven_names(
        self,
    ):
        pages = self.live_scroll()
        for sequence in (["投食点2/6"], [None, "投食点2/6"], [None, None, None]):
            with self.subTest(sequence=sequence):
                out, events = self.replay_live_identity(pages, sequence)
                self.assertEqual(
                    (out.status, out.complete, len(out.names)), ("unknown", False, 7)
                )
                self.assertEqual(
                    events[-len(sequence) :], [("identity", name) for name in sequence]
                )

    def test_ignored_wheel_clipped_unknown_card_and_different_panel_do_not_mean_absent(
        self,
    ):
        self.assertEqual(
            self.replay("完整的兽皮", ignore_wheel=True)[0].status, "unknown"
        )
        obscured = self.images["station-preview-top"].copy()
        ImageDraw.Draw(obscured).rectangle((363, 1034, 568, 1092), fill=(70, 66, 63))
        self.assertEqual(self.replay("完整的兽皮", up=obscured)[0].status, "unknown")
        result, g = self.replay("完整的兽皮", initial=self.images["station-detail"])
        self.assertEqual(result.status, "unknown")
        g.scroll.assert_not_called()

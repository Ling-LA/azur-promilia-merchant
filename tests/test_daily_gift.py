import unittest
from unittest.mock import Mock, call, patch

from PIL import Image, ImageDraw

from merchant.daily_gift import GIFT_BOXES, GIFT_CLOSE, daily_gift_open, daily_gift_page
from merchant.field import Field, HarvestHealth
from merchant.navigation import CLOSE_RECEIPT, Navigation, SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class GiftReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        with Image.open(ROOT / "tests/fixtures/daily-gift-six.webp") as image:
            cls.six = normalize_frame(image)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.when = 0.0
        self.game.sleep.side_effect = self.advance
        self.enterContext(
            patch("merchant.navigation.time.monotonic", side_effect=lambda: self.when)
        )

    def advance(self, seconds):
        self.when += seconds

    def sample(self, file):
        path = ROOT / "data/calibration" / file
        if not path.exists():
            self.skipTest(f"未保存该次回放图 {file}")
        with Image.open(path) as image:
            return normalize_frame(image)

    def test_expanded_close_on_day_six_and_old_close_on_day_five(self):
        for source, day in ((self.six, 5), (self.sample("daily_gift.png"), 4)):
            for width in (2560, 1920, 1280, 1024, 960):
                with self.subTest(day=day + 1, width=width):
                    frame = normalize_frame(source.resize((width, width * 9 // 16)))
                    self.assertEqual(self.nav.scene(frame), "daily_gift")
                    self.assertEqual(daily_gift_page(frame), day)

    def test_an_x_or_title_alone_is_not_a_dismissible_event(self):
        for frame in (self.sample("menu.png"), self.sample("field-check-0329.png")):
            self.assertFalse(daily_gift_open(frame))
        no_close = self.six.copy()
        ImageDraw.Draw(no_close).rectangle(GIFT_BOXES["gift_close"], fill="blue")
        self.game.frame.return_value = no_close
        with self.assertRaises(SceneUnavailable):
            self.nav.wait({"world"}, timeout=0.4)
        self.game.click.assert_not_called()

    def test_wait_from_home_receipt_through_two_gift_pages_and_fades(self):
        reward = self.sample("home_reward.png")
        five = self.sample("daily_gift.png")
        world = self.sample("world.png")
        fade = Image.new("RGB", world.size, "black")
        self.game.frame.side_effect = [
            reward,
            five,
            fade,
            self.six,
            self.six,
            fade,
            world,
        ]
        self.assertEqual(self.nav.wait({"world"}), (world, "world"))
        self.assertEqual(
            self.game.click.call_args_list,
            [call(*CLOSE_RECEIPT["home_reward"]), call(*GIFT_CLOSE), call(*GIFT_CLOSE)],
        )
        self.game.hold.assert_not_called()

    def test_reconcile_can_return_directly_to_the_catalog_under_the_gift(self):
        catalog = self.sample("catalog.png")
        self.game.frame.side_effect = [self.six, catalog, catalog]
        self.assertIs(self.nav.go("catalog"), catalog)
        self.game.click.assert_called_once_with(*GIFT_CLOSE)
        self.game.hold.assert_not_called()

    def test_same_gift_cannot_produce_unbounded_clicks_or_resource_receipt(self):
        self.game.frame.return_value = self.six
        with self.assertRaisesRegex(SceneUnavailable, "仍未消失"):
            self.nav.wait({"world"})
        self.assertEqual(self.game.click.call_args_list, [call(*GIFT_CLOSE)] * 2)
        self.game.hold.assert_not_called()

    def test_covered_seconds_do_not_prove_a_chopping_bar_finished(self):
        world = self.sample("world.png")
        field = Field(self.nav, Mock(), Mock())
        field.combat = Mock()
        health = HarvestHealth([])
        health.depleted([(1210, 415, 80)], 0)
        health.depleted([(1210, 415, 40)], 0.1)
        self.game.frame.side_effect = [self.six] + [world] * 20

        def reveal(expected):
            self.assertEqual(expected, {"world"})
            self.advance(5)
            return world, "world"

        self.nav.wait = Mock(side_effect=reveal)
        with patch("merchant.field.health_bars", return_value=[]) as bars:
            field.wait_for_work("硬木", health, 196)
        self.assertTrue(health.finished)
        self.assertGreaterEqual(self.when, 6.7)
        self.assertGreater(bars.call_count, 1)
        field.db.finish.assert_not_called()
        self.game.hold.assert_not_called()

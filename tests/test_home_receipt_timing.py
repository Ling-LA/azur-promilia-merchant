from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image, ImageEnhance

from merchant.engine import Runner
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import Reader
from merchant.window import Stopped
from tests.calibration_frames import CalibrationFrames


class ReceiptTransitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        cls.images = CalibrationFrames(
            "hub",
            "buildings",
            "soak-buildings-empty",
            "ranch",
            "dining",
            "home_reward",
            "home_level",
            "home-level-38",
            "sale-result",
        )

    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        self.db = Ledger(Path(cleanup.enter_context(tempfile.TemporaryDirectory())))
        cleanup.callback(self.db.db.close)
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, self.db, {}, log=Mock())
        self.nav = self.runner.nav
        self.fac = self.runner.facility
        self.fac.before_action = None
        self.now = 0
        cleanup.enter_context(
            patch("merchant.navigation.time.monotonic", side_effect=lambda: self.now)
        )
        self.game.sleep.side_effect = self.advance

    def advance(self, seconds):
        self.now += seconds

    def sequence(self, *names):
        frames = [self.images[name] for name in names]
        self.game.frame.side_effect = lambda: frames[0]
        self.game.click.side_effect = lambda *point: frames.pop(0)

    def test_late_receipts_covering_destination_are_served_inside_wait(self):
        self.sequence("home_reward", "home_level", "home-level-38", "dining")
        self.assertEqual(self.nav.wait({"dining"})[1], "dining")
        self.assertEqual(
            self.game.click.call_args_list,
            [call(2474, 350), call(1990, 1012), call(1990, 1012)],
        )
        self.assertLess(self.now, 0.2)

    def test_same_upgrade_lingers_for_animation_without_second_click(self):
        level = self.images["home_level"]
        faded = ImageEnhance.Brightness(level).enhance(0.80)

        def frame():
            if self.now < 0.1:
                return level
            return faded if self.now < 0.32 else self.images["hub"]

        self.game.frame.side_effect = frame
        self.assertEqual(self.nav.wait({"hub"})[1], "hub")
        self.game.click.assert_called_once_with(1990, 1012)
        self.assertLess(self.now, 0.4)

    def test_unrecognised_screen_after_upgrade_receives_no_input(self):
        unknown = Image.new("RGB", (2560, 1440))
        self.game.frame.side_effect = [self.images["home_level"]]
        self.game.click.side_effect = lambda *point: setattr(
            self.game.frame, "side_effect", None
        )
        self.game.frame.return_value = unknown
        with self.assertRaisesRegex(SceneUnavailable, "未能识别下一界面"):
            self.nav.wait({"hub"})
        self.game.click.assert_called_once_with(1990, 1012)

    def test_facility_one_click_level_first_requires_disappearing_source_button(self):
        self.sequence(
            "buildings", "home_level", "home-level-38", "soak-buildings-empty"
        )
        self.fac.checked_home.add("farm")
        self.assertEqual(self.fac.collect_home_outputs(), {"buildings": True})
        self.assertEqual(self.db.count("home_claim"), 1)
        self.assertIsNone(self.db.pending())
        self.assertLess(self.now, 0.4)
        self.assertEqual(
            self.game.click.call_args_list,
            [call(126, 1200), call(1990, 1012), call(1990, 1012)],
        )

    def test_station_claim_closes_rewards_but_only_credits_its_source(self):
        for ending in ("ranch", "hub"):
            with self.subTest(ending=ending):
                self.game.click.reset_mock()
                self.sequence(
                    "ranch", "sale-result", "home_reward", "home_level", ending
                )
                verified = []

                def verify(frame):
                    scene = self.nav.scene(frame)
                    verified.append(scene)
                    return scene == "ranch"

                def action():
                    return self.fac.do(
                        "gather",
                        {"item": "羽兽肉", "source": "牧场"},
                        (1860, 1300),
                        verify,
                    )

                if ending == "ranch":
                    action()
                    self.assertEqual(self.db.count("gather"), 1)
                    self.assertIsNone(self.db.pending())
                    self.assertEqual(verified, ["ranch"])
                else:
                    with self.assertRaisesRegex(Stopped, "回执待核对"):
                        action()
                    self.assertEqual(self.db.pending()["kind"], "gather")
                    self.assertEqual(set(verified), {"hub"})
                self.assertEqual(
                    self.game.click.call_args_list,
                    [
                        call(1860, 1300),
                        call(1280, 1200),
                        call(2474, 350),
                        call(1990, 1012),
                    ],
                )

    def test_ranch_button_still_available_after_reward_keeps_original_receipt_open(
        self,
    ):
        self.sequence("ranch", "home_reward", "home_level", "ranch")
        with self.assertRaisesRegex(Stopped, "回执待核对"):
            self.fac.take_station_output(self.images["ranch"], "羽兽肉", "ranch")
        self.assertEqual(self.db.pending()["kind"], "gather")
        self.assertEqual(self.db.count("gather"), 0)
        self.assertEqual(
            self.game.click.call_args_list,
            [call(1860, 1300), call(2474, 350), call(1990, 1012)],
        )

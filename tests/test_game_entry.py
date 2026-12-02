from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant import game_launch, game_login, runtime
from merchant.navigation import SceneUnavailable
from merchant.window import GameNotRunning


class GameEntryTests(unittest.TestCase):
    def test_use_selected_shortcut_even_when_path_has_spaces(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "蓝色星原 快捷方式.lnk"
            path.touch()
            self.assertEqual(game_launch.game_entry(str(path)), path)

    def test_play_requires_the_official_button_not_update_or_purchase(self):
        words = [[ch, x * 24, 320, 21, 20] for x, ch in enumerate("启动游戏")]
        self.assertEqual(game_launch.play_button(words), (46, 330))
        words += [["更新", 95, 320, 40, 20]]
        self.assertIsNone(game_launch.play_button(words))

    def test_running_game_does_not_open_another_process(self):
        factory = Mock()
        with patch.object(game_login, "launch") as launch:
            self.assertEqual(
                game_login.attach_game(factory, {}), (factory.return_value, False)
            )
            launch.assert_not_called()

    def test_missing_game_launches_once_and_attaches_new_window(self):
        game = Mock()
        factory = Mock(side_effect=[GameNotRunning(), game])
        with (
            patch.object(game_login, "game_entry", return_value=Path("game.lnk")),
            patch.object(game_login, "launch") as launch,
            patch.object(game_login, "user32") as win,
        ):
            win.GetAsyncKeyState.return_value = 0
            self.assertEqual(game_login.attach_game(factory, {}), (game, True))
            launch.assert_called_once()

    def test_title_requires_both_cropped_landmarks(self):
        frame = Image.new("RGB", (960, 540))
        refs = game_login._title_templates()
        frame.paste(Image.fromarray(refs["start"]), (447, 435))
        self.assertIsNone(game_login.journey_button(frame))
        frame.paste(Image.fromarray(refs["age"]), (27, 460))
        x, y = game_login.journey_button(frame)
        self.assertAlmostEqual(x, 1280, delta=3)
        self.assertAlmostEqual(y, 1180, delta=4)

    def test_monthly_claim_notice_close_and_payment(self):
        claim = ("领取", (1320, 1010))
        card = [("月卡每日赠礼", (1250, 330)), claim]
        self.assertEqual(
            game_login.login_action(card, "unknown"), ("领取登录奖励", claim[1])
        )
        self.assertIsNone(game_login.login_action([claim], "world"))
        close = (2491, 60)
        self.assertEqual(
            game_login.login_action(
                [*card, ("立即续费", (500, 900))], "unknown", close
            ),
            ("关闭登录弹窗", close),
        )
        self.assertEqual(
            game_login.login_action([("活动公告", (900, 240))], "unknown", close),
            ("关闭登录弹窗", close),
        )
        self.assertEqual(
            game_login.login_action([("验证码", (880, 920)), claim], "unknown")[1], None
        )

    def test_no_duplicate_reward_click_when_popup_disappears(self):
        nav, game = Mock(), Mock()
        game.frame.return_value = Image.new("RGB", (960, 540))
        nav.scene.side_effect = ["unknown", "unknown", "world", "world"]
        nav.item_receipt.return_value = False
        card = [("月卡每日赠礼", (1200, 450)), ("领取", (1300, 950))]
        nav.labels.side_effect = [card, card, [], []]
        with patch.object(
            game_login.time, "monotonic", side_effect=[0, 0.1, 1, 1.1, 3, 3.1, 6, 6.1]
        ):
            game_login._wait_for_entry(game, nav, 300, False)
        game.click.assert_called_once_with(1300, 950)

    def test_no_game_entry_explains_where_to_configure_it(self):
        with (
            patch.object(game_login, "game_entry", return_value=None),
            patch.object(game_login, "launch") as launch,
        ):
            with self.assertRaisesRegex(SceneUnavailable, "选择启动入口"):
                game_login.attach_game(Mock(side_effect=GameNotRunning()), {})
            launch.assert_not_called()

    def test_requirements_change_prepares_environment_again_after_update(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "requirements.txt").write_text("Pillow>=10\n", "utf-8")
            location = root / "data" / "runtime"
            with (
                patch.multiple(
                    runtime,
                    ROOT=root,
                    RUNTIME=location,
                    MARKER=location / "environment.json",
                ),
                patch.object(runtime.subprocess, "Popen") as spawn,
            ):
                runtime.remember_environment()
                (root / "requirements.txt").write_text("Pillow>=11\n", "utf-8")
                self.assertFalse(runtime.ready_for_dashboard(True))
                env = spawn.call_args.kwargs["env"]
                self.assertEqual(env["MERCHANT_UPDATED"], "1")
                self.assertEqual(env["MERCHANT_SETUP_NEEDED"], "1")

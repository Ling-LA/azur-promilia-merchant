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

    def test_default_and_legacy_false_prefer_registered_client_and_keep_shortcut_fallback(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shortcut = root / "游戏 快捷方式.lnk"
            shortcut.touch()
            client = root / "AzurPromilia_Game" / "AzurPromilia.exe"
            client.parent.mkdir()
            cfg = {"game_entry": str(shortcut)}
            with (patch.object(game_launch, "_install_roots", return_value=[root]),
                  patch.object(game_launch, "_shortcut_target", return_value=None)):
                self.assertEqual(game_launch.configured_entry(cfg), shortcut)
                client.touch()
                self.assertEqual(game_launch.configured_entry({}), client)
                cfg["direct_game_launch"] = False
                self.assertEqual(game_launch.configured_entry(cfg), client)
                self.assertEqual(game_launch.official_entry(cfg), shortcut)

    def test_saved_shortcut_targets_install_outside_the_registered_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            link = root / "桌面" / "游戏.lnk"
            link.parent.mkdir()
            link.touch()
            launcher = root / "安装目录" / "1.0" / "launcher.exe"
            launcher.parent.mkdir(parents=True)
            launcher.touch()
            client = launcher.parent.parent / "AzurPromilia_Game" / "AzurPromilia.exe"
            client.parent.mkdir()
            client.touch()
            with (patch.object(game_launch, "_shortcut_target", return_value=launcher),
                  patch.object(game_launch, "_install_roots") as registry):
                for selected in (link, launcher):
                    self.assertEqual(game_launch.configured_entry({"game_entry": str(selected)}), client)
                registry.assert_not_called()

    def test_prefers_manually_selected_client(self):
        with TemporaryDirectory() as folder:
            client = Path(folder) / "AzurPromilia.exe"
            client.touch()
            with patch.object(game_launch, "_install_roots") as registry:
                self.assertEqual(
                    game_launch.configured_entry(
                        {
                            "direct_game_launch": False,
                            "game_client": str(client),
                        }
                    ),
                    client,
                )
                registry.assert_not_called()

    def test_direct_launch_uses_client_directory_and_ignores_open_launcher(self):
        client = Path("C:/游戏 客户端/AzurPromilia.exe")
        with (
            patch.object(game_launch, "game_open", side_effect=[False, False, True]),
            patch.object(
                game_launch.ct.windll.shell32, "IsUserAnAdmin", return_value=False
            ),
            patch.object(game_launch.os, "startfile") as start,
            patch.object(game_launch, "launcher_window") as launcher,
            patch.object(game_launch.time, "sleep"),
        ):
            self.assertEqual(game_launch.launch(client, Mock()), "已检测到游戏窗口")
            start.assert_called_once_with(str(client), cwd=str(client.parent))
            launcher.assert_not_called()

    def test_elevated_direct_launch_passes_client_directory_to_desktop_shell(self):
        client = Path("C:/游戏 客户端/AzurPromilia.exe")
        with (
            patch.object(game_launch, "game_open", side_effect=[False, True]),
            patch.object(
                game_launch.ct.windll.shell32, "IsUserAnAdmin", return_value=True
            ),
            patch.object(game_launch.subprocess, "run") as run,
        ):
            game_launch.launch(client, Mock())
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["MERCHANT_GAME_ENTRY"], str(client))
            self.assertEqual(env["MERCHANT_GAME_DIR"], str(client.parent))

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
            patch.object(
                game_login, "configured_entry", return_value=Path("game.lnk")
            ) as entry,
            patch.object(game_login, "launch") as launch,
            patch.object(game_login, "user32") as win,
        ):
            win.GetAsyncKeyState.return_value = 0
            cfg = {}
            self.assertEqual(game_login.attach_game(factory, cfg), (game, True))
            entry.assert_called_once_with(cfg)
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

    def test_unknown_entry_timeout_preserves_last_frame_in_current_job(self):
        game, nav = Mock(), Mock()
        frame = Image.new("RGB", (960, 540), (5, 6, 7))
        game.frame.return_value = frame
        nav.scene.return_value = "unknown"
        nav.item_receipt.return_value = False
        nav.labels.return_value = []
        with (
            TemporaryDirectory() as folder,
            patch.dict(game_login.os.environ, {"MERCHANT_STOP_FILE": str(Path(folder) / "stop")}),
            patch.object(game_login.time, "monotonic", side_effect=[0, 1, 2]),
        ):
            with self.assertRaisesRegex(SceneUnavailable, r"unknown.*entry-timeout\.png"):
                game_login._wait_for_entry(game, nav, 2, True)
            with Image.open(Path(folder) / "entry-timeout.png") as snapshot:
                self.assertEqual(snapshot.tobytes(), frame.tobytes())
        game.click.assert_not_called()

    def test_no_game_entry_explains_where_to_configure_it(self):
        with (
            patch.object(game_login, "configured_entry", return_value=None),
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

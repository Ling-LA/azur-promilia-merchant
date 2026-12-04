from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageOps

from merchant import game_launch, game_login
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR


class OfficialLauncherTests(unittest.TestCase):
    def test_recorded_button_requires_local_label_and_blue_background(self):
        with Image.open(Path(__file__).parent / "fixtures/launcher-play-button.png") as crop:
            frame = Image.new("RGB", (1280, 772))
            frame.paste(crop, (850, 618))
        ocr = OCR()
        self.addCleanup(ocr.close)
        for size in (frame.size, (1024, 618), (1600, 965)):
            with self.subTest(size=size):
                point = game_launch.launcher_play_point(frame.resize(size), ocr)
                self.assertIsNotNone(point)
                self.assertAlmostEqual(point[0] / size[0], 1028 / 1280, delta=0.005)
                self.assertAlmostEqual(point[1] / size[1], 692 / 772, delta=0.005)
        self.assertIsNone(game_launch.launcher_play_point(ImageOps.grayscale(frame), ocr))

    def test_existing_launcher_is_reused_and_play_is_clicked_once(self):
        elapsed = [0.0]
        def advance(seconds):
            elapsed[0] += seconds
        with (
            patch.object(game_launch, "game_open", side_effect=lambda: elapsed[0] >= 4),
            patch.object(game_launch, "launcher_window", return_value=8),
            patch.object(game_launch, "client_process_running", return_value=False),
            patch.object(game_launch, "play_visible_launcher", return_value=True) as play,
            patch.object(game_launch, "_open_entry") as open_entry,
            patch.object(game_launch.time, "monotonic", side_effect=lambda: elapsed[0]),
            patch.object(game_launch.time, "sleep", side_effect=advance),
        ):
            self.assertEqual(game_launch.launch(None, Mock()), "已检测到游戏窗口")
        open_entry.assert_not_called()
        play.assert_called_once_with(8)

    def test_unacknowledged_message_allows_a_single_foreground_retry_only_without_process(self):
        for process_starts in (True, False):
            with self.subTest(process_starts=process_starts):
                elapsed = [0.0]
                def advance(seconds):
                    elapsed[0] += seconds
                with (
                    patch.object(game_launch, "game_open", side_effect=lambda: elapsed[0] >= 35),
                    patch.object(game_launch, "launcher_window", return_value=8),
                    patch.object(game_launch, "client_process_running", side_effect=lambda: process_starts and elapsed[0] >= 7),
                    patch.object(game_launch, "play_visible_launcher", return_value=True) as play,
                    patch.object(game_launch, "foreground_play", return_value=True) as mouse,
                    patch.object(game_launch.time, "monotonic", side_effect=lambda: elapsed[0]),
                    patch.object(game_launch.time, "sleep", side_effect=advance),
                ):
                    self.assertEqual(game_launch.launch(None, Mock()), "已检测到游戏窗口")
                play.assert_called_once_with(8)
                self.assertEqual(mouse.call_count, int(not process_starts))

    def test_client_setting_resolves_official_install_shortcut(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = root / "AzurPromilia_Game" / "AzurPromilia.exe"
            shortcut = root / "蓝色星原：旅谣.lnk"
            shortcut.touch()
            with (patch.object(game_launch, "game_entry", return_value=None),
                  patch.object(game_launch, "_install_roots", return_value=())):
                self.assertEqual(game_launch.official_entry({"game_entry": str(client)}), shortcut)


class RejectedClientRecovery(unittest.TestCase):
    def setUp(self):
        self.game = Mock(hwnd=91)
        self.point = (1802, 893)
        self.required = game_login.LauncherRequired(self.point)
        self.elapsed = 0.0
        self.old_window = True
        self.release = Mock()
        self.frame_check = self.enterContext(
            patch.object(game_login, "launcher_required_button", return_value=self.point)
        )
        self.enterContext(patch.object(game_login, "Navigation"))
        self.enterContext(patch.object(game_login, "check_launch_stop"))
        win = self.enterContext(patch.object(game_login, "user32"))
        win.FindWindowW.side_effect = lambda *_: 91 if self.old_window else 0
        win.IsWindow.side_effect = lambda _: self.old_window
        self.pid = self.enterContext(patch("merchant.background.window_pid", return_value=52))
        self.enterContext(patch.object(game_login.time, "monotonic", side_effect=lambda: self.elapsed))
        self.enterContext(patch.object(game_login.time, "sleep", side_effect=self.advance))
        self.enterContext(patch.object(game_login, "official_entry", return_value=Path("official.lnk")))
        self.enterContext(patch.object(game_login, "game_open", return_value=True))
        self.launch = self.enterContext(patch.object(game_login, "launch", return_value="新客户端已打开"))

    def advance(self, seconds):
        self.elapsed += seconds

    def recover(self):
        return game_login.recover_with_launcher(self.game, Mock(), self.required, {}, Mock(), release=self.release)

    def test_only_relaunches_after_original_window_exits(self):
        def release():
            self.game.click.assert_called_once_with(*self.point)
            self.old_window = False
        self.release.side_effect = release
        self.assertEqual(self.recover(), "新客户端已打开")
        self.assertEqual(self.launch.call_args.args[0], Path("official.lnk"))
        self.frame_check.assert_called_once()

    def test_original_window_remaining_never_triggers_second_game_launch(self):
        with self.assertRaisesRegex(SceneUnavailable, "仍在运行"):
            self.recover()
        self.game.click.assert_called_once_with(*self.point)
        self.launch.assert_not_called()

    def test_focus_change_or_changed_prompt_aborts_before_confirmation(self):
        self.frame_check.return_value = None
        with self.assertRaisesRegex(SceneUnavailable, "已变化"):
            self.recover()
        self.frame_check.return_value = self.point
        self.game.foreground.side_effect = (True, False)
        with self.assertRaisesRegex(SceneUnavailable, "焦点"):
            self.recover()
        self.game.click.assert_not_called()
        self.launch.assert_not_called()


    def test_new_process_reusing_handle_is_never_clicked(self):
        self.pid.side_effect = (52, 52, 74)
        with self.assertRaisesRegex(SceneUnavailable, "客户端或焦点已切换"):
            self.recover()
        self.game.click.assert_not_called()
        self.launch.assert_not_called()


class PanelLauncherTests(unittest.TestCase):
    def setUp(self):
        self.point = (1802, 893)
        self.enterContext(patch.object(game_login, "launch", return_value="已检测到游戏窗口"))
        self.enterContext(patch.object(game_login, "game_open", return_value=True))
        self.enterContext(patch.object(game_login, "check_launch_stop"))
        self.enterContext(patch.object(game_login.time, "sleep"))
        self.enterContext(patch("merchant.ocr.OCR"))
        self.enterContext(patch("merchant.vision.Reader"))
        self.game = self.enterContext(patch("merchant.window.Game")).return_value
        self.nav = self.enterContext(patch.object(game_login, "Navigation")).return_value
        self.prompt = self.enterContext(patch.object(game_login, "launcher_required_button"))
        self.journey = self.enterContext(patch.object(game_login, "journey_button", return_value=None))
        self.recovery = self.enterContext(patch.object(game_login, "recover_with_launcher"))

    def start(self):
        return game_login.launch_from_panel(Path("AzurPromilia.exe"), {}, Mock())

    def test_normal_title_is_left_to_the_player(self):
        self.prompt.return_value = None
        self.journey.return_value = (1280, 1175)
        self.assertEqual(self.start(), "已确认游戏客户端画面")
        self.game.click.assert_not_called()
        self.recovery.assert_not_called()

    def test_only_double_confirmed_prompt_recovers_and_cannot_loop(self):
        self.prompt.return_value = self.point
        with self.assertRaisesRegex(SceneUnavailable, "已停止重复启动"):
            self.start()
        self.assertEqual(self.prompt.call_count, 4)
        self.recovery.assert_called_once()

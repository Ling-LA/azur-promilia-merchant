import io
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from merchant.background import BackgroundGame, audio_status, other_window_has_focus
from merchant.background_display import GameAudio, prepare_window, restore_game_behind
from merchant.navigation import Navigation, SceneUnavailable
from merchant.task_events import record_steps
from merchant.window import StopRequested, Stopped


def normal_navigation():
    return Mock(**{"item_receipt.return_value": False})


class BackgroundControlTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("merchant.background.user32.IsIconic", return_value=False))
        self.foreground = self.enterContext(
            patch("merchant.background.user32.GetForegroundWindow", return_value=700)
        )
        self.foreground_pid = self.enterContext(patch("merchant.background.window_pid", return_value=71))

    def test_foreground_requires_a_known_different_process(self):
        game = Mock(hwnd=84, pid=42)
        for hwnd, pid, expected in ((84, 42, False), (0, 0, False), (85, 42, False), (85, 0, False), (85, 73, True)):
            with self.subTest(hwnd=hwnd, pid=pid):
                self.foreground.return_value = hwnd
                self.foreground_pid.return_value = pid
                self.assertIs(other_window_has_focus(game), expected)
        game.pid = 0
        self.assertFalse(other_window_has_focus(game))

    def test_switch_between_user_apps_tolerates_a_missing_or_destroyed_foreground(self):
        game = Mock(hwnd=84, pid=42)
        self.foreground.side_effect = [700, 0, 701, 702]
        self.foreground_pid.side_effect = [71, 0, 72]
        with patch("merchant.background.time.sleep") as pause:
            self.assertTrue(other_window_has_focus(game))
            self.assertTrue(other_window_has_focus(game))
        self.assertEqual(pause.call_count, 2)

    def test_game_owned_dialog_cannot_validate_last_receipt(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        self.foreground.side_effect = [700, 85, 700]
        self.foreground_pid.side_effect = [71, 42, 71]
        nav.scene.side_effect = ["world", "map", "world"]
        with self.assertRaisesRegex(Stopped, "已作废"):
            BackgroundGame.verify_world_controls(game, nav)

    def test_reward_or_unsupported_start_sends_no_input(self):
        for scene in ("daily_gift", "home_reward", "home_level", "item_reward", "production", "tracking_transfer"):
            with self.subTest(scene=scene):
                game, nav = Mock(hwnd=84, pid=42), normal_navigation()
                nav.scene.return_value = scene
                with self.assertRaisesRegex(Stopped, "领取或奖励|无消耗"):
                    BackgroundGame.verify_world_controls(game, nav)
                nav.go.assert_not_called()
                nav.press.assert_not_called()
                nav.click.assert_not_called()
                game.hold.assert_not_called()

    def test_reward_arriving_on_board_exit_is_left_for_the_user(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        nav.scene.side_effect = ["orders", "hub"]
        nav.item_receipt.side_effect = [False, True]
        with self.assertRaisesRegex(Stopped, "领取或奖励"):
            BackgroundGame.verify_world_controls(game, nav)
        nav.close_home_panel.assert_called_once_with("orders")
        nav.click.assert_not_called()
        nav.go.assert_not_called()

    def test_other_own_or_class_dc_windows_keep_their_style_focus_and_z_order(self):
        for style in (0x2B, 0x40):
            with (
                self.subTest(class_style=style),
                patch("merchant.background_display.user32") as win,
                patch("merchant.background_display.window_pid", return_value=29),
            ):
                win.IsWindowVisible.return_value = True
                win.IsIconic.return_value = False
                win.GetClassLongW.return_value = style
                win.FindWindowW.return_value = 999
                win.GetForegroundWindow.return_value = 777
                with ExitStack() as cleanup:
                    self.assertEqual(prepare_window(88, 29, cleanup), "visible")
                win.SetWindowLongW.assert_not_called()
                win.SetLayeredWindowAttributes.assert_not_called()
                win.SetWindowPos.assert_not_called()
                win.SetForegroundWindow.assert_not_called()

    def test_preview_restore_addresses_only_the_bound_minimized_game_without_activating(self):
        with (
            patch("merchant.background_display.user32") as win,
            patch("merchant.background_display.window_pid", return_value=29),
        ):
            win.FindWindowW.return_value = 88
            win.IsIconic.return_value = True
            with self.assertRaises(Stopped):
                restore_game_behind(88, 77)
            win.ShowWindowAsync.assert_not_called()
            restore_game_behind(88, 29)
            args = win.ShowWindowAsync.call_args.args
            self.assertEqual((args[0].value, args[1]), (88, 4))
            for placement in win.SetWindowPos.call_args_list:
                target, behind, _, _, _, _, flags = placement.args
                self.assertEqual((target.value, behind.value), (88, 1))
                self.assertTrue(flags & 0x0010)
            win.SetForegroundWindow.assert_not_called()

    def test_foreground_game_is_lowered_once_without_resizing_activation_or_cursor(self):
        with (
            patch("merchant.background_display.user32") as win,
            patch("merchant.background_display.window_pid", return_value=29),
        ):
            win.GetForegroundWindow.return_value = 88
            win.GetClassLongW.return_value = 0x20
            win.GetWindowLongW.return_value = 0
            win.IsIconic.return_value = False
            with ExitStack() as cleanup:
                self.assertEqual(prepare_window(88, 29, cleanup), "visible")
            positioned = win.SetWindowPos.call_args.args
            self.assertEqual([h.value for h in positioned[:2]], [88, 1])
            self.assertEqual(positioned[2:], (0, 0, 0, 0, 0x213))
            self.assertEqual(win.SetWindowPos.call_count, 1)
            win.ShowWindow.assert_not_called()
            win.SetForegroundWindow.assert_not_called()
            win.SetCursorPos.assert_not_called()

    def test_unity_window_verifies_transparency_and_restores_only_owned_bits(self):
        with (
            patch("merchant.background_display.user32") as win,
            patch("merchant.background_display.window_pid", return_value=29),
        ):
            win.IsWindowVisible.return_value = True
            win.IsIconic.return_value = False
            win.GetClassLongW.return_value = 0x2B
            win.FindWindowW.return_value = 88
            style = 8

            def set_style(handle, index, value):
                nonlocal style
                old, style = style, value
                return old

            def get_attributes(handle, color, alpha, flags):
                alpha._obj.value, flags._obj.value = 0, 2
                return True

            win.GetWindowLongW.side_effect = lambda handle, index: style
            win.SetWindowLongW.side_effect = set_style
            win.GetLayeredWindowAttributes.side_effect = get_attributes
            with ExitStack() as cleanup:
                self.assertEqual(prepare_window(88, 29, cleanup), "hidden")
                style |= 0x100
            self.assertEqual([c.args[2] for c in win.SetWindowLongW.call_args_list], [0x80028, 0x108])
            win.SetWindowPos.assert_not_called()

    def test_failed_transparency_readback_rolls_back_before_task_input(self):
        with (
            patch("merchant.background_display.user32") as win,
            patch("merchant.background_display.window_pid", return_value=29),
        ):
            win.IsIconic.return_value = False
            win.GetClassLongW.return_value = 3
            win.GetWindowLongW.side_effect = [0, 0x80020, 0]
            win.GetLayeredWindowAttributes.return_value = False
            with self.assertRaisesRegex(Stopped, "透明度"), ExitStack() as cleanup:
                prepare_window(88, 29, cleanup)
            self.assertEqual([c.args[2] for c in win.SetWindowLongW.call_args_list], [0x80020, 0])

    def test_original_layered_window_recovers_even_if_provider_removed_layer(self):
        for restore_ok in (True, False):
            with (
                self.subTest(restore_ok=restore_ok),
                patch("merchant.background_display.user32") as win,
                patch("merchant.background_display.window_pid", return_value=29),
            ):
                win.IsIconic.return_value = False
                win.GetClassLongW.return_value = 3
                style, original = 0x80000, (0, 184, 2)
                opacity = original

                def set_style(handle, index, value):
                    nonlocal style
                    old, style = style, value
                    return old

                def get_opacity(handle, color, alpha, flags):
                    color._obj.value, alpha._obj.value, flags._obj.value = opacity
                    return bool(style & 0x80000)

                def set_opacity(handle, *values):
                    nonlocal opacity
                    if not style & 0x80000 or (values == original and not restore_ok):
                        return False
                    opacity = values
                    return True

                win.GetWindowLongW.side_effect = lambda handle, index: style
                win.SetWindowLongW.side_effect = set_style
                win.GetLayeredWindowAttributes.side_effect = get_opacity
                win.SetLayeredWindowAttributes.side_effect = set_opacity
                cleanup = ExitStack()
                self.assertEqual(prepare_window(88, 29, cleanup), "hidden")
                style = 0x120  # Controller dropped the layer and added an unrelated bit.
                if restore_ok:
                    cleanup.close()
                    self.assertEqual(opacity, original)
                else:
                    with self.assertRaisesRegex(Stopped, "透明度"):
                        cleanup.close()
                self.assertEqual(style, 0x80100)

    def test_map_transition_reads_fresh_frames_after_black_and_old_surface(self):
        game = Mock(dragging=False, holding_keys=False)
        game.rect.return_value = (0, 0, 32, 18)
        job = game.controller.post_screencap.return_value
        job.done = job.succeeded = True
        job.get.side_effect = [
            np.zeros((18, 32, 3), dtype=np.uint8),
            np.full((9, 16, 3), 80, dtype=np.uint8),
            np.full((18, 32, 3), (40, 80, 160), dtype=np.uint8),
        ]
        result = BackgroundGame.frame(game)
        self.assertEqual(result.getpixel((0, 0)), (160, 80, 40))
        self.assertEqual(game.controller.post_screencap.call_count, 3)
        self.assertEqual(game.sleep.call_count, 2)

    def test_missing_background_frames_never_start_a_bordered_capture(self):
        from maa.define import MaaWin32InputMethodEnum as Input, MaaWin32ScreencapMethodEnum as Capture

        game = Mock(hwnd=84, guardian=None)
        with (
            patch("merchant.background.user32") as win,
            patch("maa.controller.Win32Controller") as controller,
            patch("maa.tasker.Tasker.set_log_dir"),
            patch("merchant.background.alignment.hidden_windowed", return_value=False),
        ):
            win.IsIconic.return_value = False
            game.frame.side_effect = Stopped("无可用图像")
            with self.assertRaisesRegex(Stopped, "无可用图像"):
                BackgroundGame.open_control(game)
        controller.assert_called_once_with(84, Capture.PrintWindow, Input.AnchoredTouch, Input.Null)
        win.SetForegroundWindow.assert_not_called()
        win.SetCursorPos.assert_not_called()

    def test_collected_task_cannot_fall_back_to_an_input_provider_that_raises_the_game(self):
        game = Mock(hwnd=84, guardian=object())
        with (
            patch("merchant.background.alignment.hidden_windowed", return_value=False),
            patch("maa.controller.Win32Controller") as controller,
            patch("maa.tasker.Tasker.set_log_dir"),
            self.assertRaisesRegex(Stopped, "确认收起"),
        ):
            BackgroundGame.open_control(game)
        controller.assert_not_called()

    def test_transparent_framed_window_uses_only_targeted_messages(self):
        from maa.define import MaaWin32InputMethodEnum as Input, MaaWin32ScreencapMethodEnum as Capture

        game = Mock(hwnd=84)
        with (
            patch("merchant.background.alignment.hidden_windowed", return_value=True),
            patch("maa.controller.Win32Controller") as controller,
            patch("maa.tasker.Tasker.set_log_dir"),
        ):
            BackgroundGame.open_control(game)
        controller.assert_called_once_with(84, Capture.PrintWindow, Input.Null, Input.Null)
        self.assertIs(game.uses_aligned_pointer, True)

    def test_blank_frame_during_held_movement_never_extends_that_input(self):
        game = Mock(dragging=False, holding_keys=True)
        job = game.controller.post_screencap.return_value
        job.done = True
        job.succeeded = False
        with self.assertRaisesRegex(Stopped, "可识别的后台画面"):
            BackgroundGame.frame(game)
        game.sleep.assert_not_called()

    def test_persistent_blank_surface_times_out(self):
        game = Mock(dragging=False, holding_keys=False)
        job = game.controller.post_screencap.return_value
        job.done = True
        job.succeeded = False
        with patch("merchant.background.time.monotonic", side_effect=[0, 0, 1, 12, 12]):
            with self.assertRaisesRegex(Stopped, "可识别的后台画面"):
                BackgroundGame.frame(game)
        self.assertEqual(game.controller.post_screencap.call_count, 2)

    def test_world_without_keyboard_response_stops_after_one_key(self):
        game, nav = Mock(), normal_navigation()
        nav.scene.return_value = "world"
        with patch("merchant.background.time.monotonic", side_effect=[0, 8]):
            with self.assertRaisesRegex(Stopped, "未响应后台"):
                BackgroundGame.verify_world_controls(game, nav)
        game.hold.assert_called_once_with("M", 0.12)
        game.click.assert_not_called()

    def test_all_start_scenes_wait_for_another_foreground_before_first_capture(self):
        for scene in ("hub", "world", "production", "unknown"):
            with self.subTest(scene=scene):
                game, nav = Mock(hwnd=84, pid=42), normal_navigation()
                nav.scene.return_value = scene
                self.foreground.return_value = game.hwnd
                with patch("merchant.background.time.monotonic", side_effect=[0, 7]):
                    with self.assertRaisesRegex(Stopped, "未确认其他窗口持有前台"):
                        BackgroundGame.verify_world_controls(game, nav)
                game.frame.assert_not_called()
                game.hold.assert_not_called()
                nav.click.assert_not_called()

    def test_orders_start_is_navigated_and_verified_after_foreground_changes(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        self.foreground.side_effect = [84, 0, 700, 700]
        nav.scene.side_effect = ["orders", "hub", "orders"]
        nav.item_receipt.return_value = False
        nav.hub_order_shortcut.return_value = True
        with patch("merchant.background.time.sleep"):
            BackgroundGame.verify_world_controls(game, nav)
        nav.go.assert_not_called()
        nav.click.assert_called_once()
        nav.close_home_panel.assert_called_once_with("orders")
        self.assertFalse(game.checking_background_input)

    def test_unknown_start_scene_cannot_silently_pass(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        nav.scene.return_value = "unknown"
        with self.assertRaisesRegex(Stopped, "未能识别"):
            BackgroundGame.verify_world_controls(game, nav)
        nav.go.assert_not_called()
        game.hold.assert_not_called()

    def test_action_interrupted_by_game_focus_discards_receipt_even_after_recovery(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        game.foreground.return_value = True
        nav.scene.return_value = "world"
        def hold(key, seconds):
            self.foreground.return_value = 84
            try:
                BackgroundGame.check(game)
            finally:
                self.foreground.return_value = 700

        game.hold.side_effect = hold
        with self.assertRaisesRegex(Stopped, "已作废"):
            BackgroundGame.verify_world_controls(game, nav)
        game.hold.assert_called_once_with("M", 0.12)
        self.assertFalse(game.checking_background_input)

    def test_final_receipt_is_invalidated_if_game_holds_foreground(self):
        game, nav = Mock(hwnd=84, pid=42), normal_navigation()
        self.foreground.side_effect = [700, 84, 84, 700]
        nav.scene.side_effect = ["world", "map", "world"]
        with self.assertRaisesRegex(Stopped, "已作废"):
            BackgroundGame.verify_world_controls(game, nav)
        self.assertEqual([c.args[0] for c in game.hold.call_args_list], ["M", "ESC"])
        self.assertFalse(game.checking_background_input)

    def test_hub_probe_opens_only_the_board_and_confirms_the_returned_shortcut(self):
        game, nav = Mock(), normal_navigation()
        game.frame.side_effect = ["hub", "loading", "board", "returning", "restored"]
        nav.scene.side_effect = ["hub", "unknown", "orders", "hub", "hub"]
        nav.hub_order_shortcut.side_effect = [True, False, True]
        nav.item_receipt.return_value = False
        BackgroundGame.verify_world_controls(game, nav)
        nav.click.assert_called_once_with(2054, 1286)
        nav.close_home_panel.assert_called_once_with("orders")
        self.assertEqual(nav.hub_order_shortcut.call_count, 3)
        game.focus.assert_not_called()

    def test_unresponsive_hub_shortcut_and_board_close_stop_the_probe(self):
        for observed, should_return in ((["hub", "hub"], False), (["hub", "orders", "orders"], True)):
            with self.subTest(scenes=observed):
                game, nav = Mock(), normal_navigation()
                nav.scene.side_effect = observed
                nav.item_receipt.return_value = False
                with patch("merchant.background.time.monotonic", side_effect=[0, 0, 8] if should_return else [0, 8]):
                    with self.assertRaisesRegex(Stopped, "后台输入自检未通过"):
                        BackgroundGame.verify_world_controls(game, nav)
                nav.click.assert_called_once_with(2054, 1286)
                self.assertEqual(nav.close_home_panel.call_count, int(should_return))
                game.focus.assert_not_called()

    def test_missing_or_covered_hub_shortcut_sends_no_probe_input(self):
        for icon, receipt in ((False, False), (True, True)):
            game, nav = Mock(), normal_navigation()
            nav.scene.return_value = "hub"
            nav.hub_order_shortcut.return_value = icon
            nav.item_receipt.return_value = receipt
            with self.subTest(icon=icon, receipt=receipt), self.assertRaisesRegex(Stopped, "看板入口|领取或奖励"):
                BackgroundGame.verify_world_controls(game, nav)
            nav.click.assert_not_called()
            nav.press.assert_not_called()

    def test_background_panel_close_requires_the_same_button_in_two_clear_frames(self):
        for scenes, buttons, receipts, accepted in (
            (["orders", "orders"], [(2491, 60)] * 2, [False, False], True),
            (["orders", "hub"], [(2491, 60)], [False], False),
            (["orders", "orders"], [(2491, 60)], [False, True], False),
            (["orders", "orders"], [(2491, 60), None], [False, False], False),
        ):
            nav = normal_navigation()
            nav.g.uses_background_touch = True
            nav.scene.side_effect = scenes
            nav.item_receipt.side_effect = receipts
            with self.subTest(scenes=scenes, receipts=receipts, buttons=buttons), patch(
                "merchant.navigation.top_right_close_button", side_effect=buttons
            ):
                if accepted:
                    Navigation.close_home_panel(nav, "orders")
                    nav.click.assert_called_once_with(2491, 60)
                else:
                    with self.assertRaises(SceneUnavailable):
                        Navigation.close_home_panel(nav, "orders")
                    nav.click.assert_not_called()
            nav.press.assert_not_called()

    def test_opens_map_then_returns_to_world(self):
        game, nav = Mock(), normal_navigation()
        nav.scene.side_effect = ["world", "map", "world"]
        BackgroundGame.verify_world_controls(game, nav)
        self.assertEqual([c.args[0] for c in game.hold.call_args_list], ["M", "ESC"])

    def test_restored_map_panels_and_loading_do_not_repeat_escape(self):
        for panel in ("map_pin_editor", "map_place_details", "resource_details", "waypoint_details"):
            with self.subTest(panel=panel):
                game, nav = Mock(), normal_navigation()
                nav.scene.side_effect = [
                    "world", "unknown", "unknown", panel,
                    panel, "unknown", "map_overlap", "map", "unknown", "world",
                ]
                with patch("merchant.background.time.monotonic", side_effect=[0, 2, 7, 8, 8, 9, 10, 11, 12]):
                    BackgroundGame.verify_world_controls(game, nav)
                self.assertEqual([c.args[0] for c in game.hold.call_args_list], ["M", "ESC", "ESC", "ESC"])

    def test_unrecognised_transition_is_diagnosed_and_saves_the_last_frame(self):
        game, nav = Mock(), normal_navigation()
        game.frame.return_value = Image.new("RGB", (32, 18))
        nav.scene.side_effect = ["world", "unknown", "unknown"]
        with TemporaryDirectory() as dest, patch("merchant.background.ROOT", Path(dest)):
            with patch("merchant.background.time.monotonic", side_effect=[0, 6, 13]):
                with self.assertRaisesRegex(Stopped, "未能确认地图.*unknown×2"):
                    BackgroundGame.verify_world_controls(game, nav)
            self.assertTrue((Path(dest) / "data/background/last_input_probe.jpg").is_file())
        game.hold.assert_called_once_with("M", 0.12)

    def test_unresponsive_escape_sends_one_escape_on_confirmed_layer(self):
        game, nav = Mock(), normal_navigation()
        nav.scene.side_effect = ["world", "map", "map", "map"]
        with patch("merchant.background.time.monotonic", side_effect=[0, 1, 3, 7]):
            with self.assertRaisesRegex(Stopped, "未能确认离开原地图层.*map×2"):
                BackgroundGame.verify_world_controls(game, nav)
        self.assertEqual([c.args[0] for c in game.hold.call_args_list], ["M", "ESC"])

    def test_each_audio_session_restores_its_own_mute(self):
        from pycaw import pycaw

        audio = GameAudio(42)
        active, muted, other = Mock(), Mock(), Mock()
        for session, pid, key, state in (
            (active, 42, "a", 0),
            (muted, 42, "b", 1),
            (other, 55, "c", 0),
        ):
            session.ProcessId, session.InstanceIdentifier = pid, key
            volume = session.SimpleAudioVolume
            volume.GetMute.return_value = state
            volume.SetMute.side_effect = lambda value, context, v=volume: setattr(v.GetMute, "return_value", value)
        device = Mock()
        device.AudioSessionManager.GetSessionEnumerator.return_value.GetCount.return_value = 3
        with (
            patch.object(pycaw.AudioUtilities, "GetAllDevices", return_value=[device]),
            patch.object(pycaw, "AudioSession", side_effect=[active, muted, other] * 2),
        ):
            self.assertEqual(audio.mute(), 2)
            self.assertEqual(audio.mute(), 2)
            audio.restore()
        self.assertEqual(
            [c.args[0] for c in active.SimpleAudioVolume.SetMute.call_args_list], [1, 0]
        )
        muted.SimpleAudioVolume.SetMute.assert_called_once_with(1, None)
        other.SimpleAudioVolume.SetMute.assert_not_called()
        other.SimpleAudioVolume.GetMute.assert_not_called()

    def test_no_session_then_late_session_and_failed_readback(self):
        from pycaw import pycaw

        audio = GameAudio(42)
        device, session = Mock(), Mock(ProcessId=42, InstanceIdentifier="late")
        listing = device.AudioSessionManager.GetSessionEnumerator.return_value
        listing.GetCount.side_effect = [0, 1, 1]
        volume = session.SimpleAudioVolume
        volume.GetMute.side_effect = [0, 1, 0, 0, 0]
        with (
            patch.object(pycaw.AudioUtilities, "GetAllDevices", return_value=[device]),
            patch.object(pycaw, "AudioSession", return_value=session),
        ):
            self.assertIn("正在监听", audio_status(audio.mute()))
            self.assertIn("已核实 1 个", audio_status(audio.mute()))
            with self.assertRaisesRegex(Stopped, "未能核实"):
                audio.mute()
            audio.restore()
        self.assertEqual([c.args[0] for c in volume.SetMute.call_args_list], [1, 1, 0])

    def test_session_reports_confirmed_and_late_audio_separately_and_preserves_restore_error(self):
        for result, message in [(0, ""), (1, "Windows 未能恢复游戏声音")]:
            with self.subTest(result=result), patch("merchant.background.subprocess.Popen") as launch:
                game = Mock(hwnd=84, pid=42)
                guardian = launch.return_value.__enter__.return_value
                guardian.stdout = io.StringIO("ready visible 0\naudio 1\n" + message)
                guardian.wait.return_value = result
                output = io.StringIO()
                with record_steps(output), redirect_stdout(output), ExitStack() as stack:
                    if result:
                        stack.enter_context(self.assertRaisesRegex(Stopped, message))
                    with BackgroundGame.session(game):
                        game.open_control.assert_called_once()
                self.assertIn("尚未检测到游戏音频会话，正在监听", output.getvalue())
                self.assertIn("已核实 1 个游戏音频会话静音", output.getvalue())
                self.assertLess(output.getvalue().index("正在监听"), output.getvalue().index("已核实"))
                guardian.stdin.close.assert_called_once()

    def test_display_progress_is_visible_in_the_task_log_through_restoration(self):
        game = Mock(hwnd=84, pid=42, controller=None)
        with patch("merchant.background.subprocess.Popen") as launch:
            guardian = launch.return_value.__enter__.return_value
            guardian.stdout = io.StringIO("display 正在切换窗口模式\nready hidden 1\ndisplay 已恢复原全屏\n")
            guardian.wait.return_value = 0
            log = io.StringIO()
            with record_steps(log), BackgroundGame.session(game):
                game.open_control.assert_called_once()
            text = log.getvalue()
            self.assertLess(text.index("正在切换窗口模式"), text.index("游戏画面已隐藏"))
            self.assertLess(text.index("游戏画面已隐藏"), text.index("已恢复原全屏"))

    def test_guardian_exit_without_a_restore_receipt_cannot_report_success(self):
        with patch("merchant.background.subprocess.Popen") as launch:
            guardian = launch.return_value.__enter__.return_value
            guardian.stdout = io.StringIO("ready hidden 1\n")
            guardian.wait.return_value = 2
            with self.assertRaisesRegex(Stopped, "未能核实.*恢复"), BackgroundGame.session(Mock(controller=None)):
                pass


class MinimizedBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.win = self.enterContext(patch("merchant.background.user32"))
        self.enterContext(patch("merchant.window.user32", self.win))
        self.enterContext(patch("merchant.background_display.user32", self.win))
        self.enterContext(patch("merchant.background_display.window_pid", return_value=42))
        self.enterContext(patch("merchant.background.window_pid", side_effect=lambda hwnd: 42 if hwnd == 84 else 71))
        self.win.FindWindowW.return_value = 84
        self.win.GetForegroundWindow.return_value = 700
        self.win.GetAsyncKeyState.return_value = 0
        self.win.IsWindowVisible.return_value = True
        self.win.IsIconic.return_value = False
        self.win.MapVirtualKeyW.return_value = 17
        self.game = BackgroundGame()
        self.game.controller = Mock()

    def tearDown(self):
        self.win.ShowWindow.assert_not_called()
        self.win.SetForegroundWindow.assert_not_called()
        self.win.SetCursorPos.assert_not_called()
        self.win.SetWindowPos.assert_not_called()

    def test_already_minimized_never_prepares_window_or_starts_capture(self):
        self.win.IsIconic.return_value = True
        with ExitStack() as cleanup, self.assertRaisesRegex(Stopped, "还原"):
            prepare_window(84, 42, cleanup)
        with patch("maa.controller.Win32Controller") as controller, self.assertRaisesRegex(Stopped, "还原"):
            self.game.open_control()
        controller.assert_not_called()
        for operation in (self.game.focus, self.game.frame, lambda: self.game.click(25, 25)):
            with self.subTest(operation=operation), self.assertRaisesRegex(StopRequested, "最小化"):
                operation()
        self.game.controller.post_screencap.assert_not_called()
        self.win.PostMessageW.assert_not_called()

    def test_minimizing_while_capture_returns_a_bright_cached_frame_discards_it(self):
        pixels = np.full((18, 32, 3), 90, dtype=np.uint8)
        job = self.game.controller.post_screencap.return_value
        job.done = job.succeeded = True
        self.game.rect = Mock(return_value=(0, 0, 32, 18))

        def minimize_with(result):
            self.win.IsIconic.return_value = True
            return result

        for phase in ("backend", "normalize"):
            with self.subTest(phase=phase), patch("merchant.background.normalize_frame") as normalize:
                self.win.IsIconic.return_value = False
                job.get.side_effect = lambda: minimize_with(pixels) if phase == "backend" else pixels
                normalize.side_effect = minimize_with
                with self.assertRaisesRegex(StopRequested, "最小化"):
                    self.game.frame()
                self.assertEqual(normalize.call_count, int(phase == "normalize"))
        self.assertEqual(self.game.controller.post_screencap.call_count, 2)

    def test_minimizing_after_valid_frame_prevents_the_next_click(self):
        self.game.rect = Mock(return_value=(0, 0, 32, 18))
        job = self.game.controller.post_screencap.return_value
        job.done = job.succeeded = True
        job.get.return_value = np.full((18, 32, 3), 80, dtype=np.uint8)
        self.assertEqual(self.game.frame().getpixel((0, 0)), (80, 80, 80))
        self.game.click(40, 40)
        self.game.controller.post_click.assert_called_once_with(0, 0)
        self.game.controller.post_click.reset_mock()
        self.win.IsIconic.return_value = True
        with self.assertRaisesRegex(StopRequested, "最小化"):
            self.game.click(40, 40)
        self.game.controller.post_click.assert_not_called()
        self.win.PostMessageW.assert_not_called()

    def test_swipe_scales_to_client_and_interrupted_hold_releases_only_its_touch(self):
        self.game.rect = Mock(return_value=(20, 25, 1280, 720))
        self.game.drag((200, 300), (400, 100))
        self.game.controller.post_swipe.assert_called_once_with(100, 150, 200, 50, 480)
        self.game.sleep = Mock(side_effect=StopRequested("停止"))
        with self.assertRaises(StopRequested):
            self.game.drag((200, 300), (400, 100), hold=0.3)
        self.game.controller.post_touch_down.assert_called_once_with(100, 150)
        self.game.controller.post_touch_up.assert_called_once_with()
        self.game.controller.post_touch_move.assert_not_called()
        self.assertFalse(self.game.dragging)
        self.win.PostMessageW.assert_not_called()

    def test_minimizing_after_input_down_only_posts_the_matching_release(self):
        def minimize_on_down(hwnd, msg, key, detail):
            if msg in (0x100, 0x201):
                self.win.IsIconic.return_value = True
            return True

        self.win.PostMessageW.side_effect = minimize_on_down
        for action, expected in ((lambda: self.game.hold(("W", "A"), 1), [0x100, 0x101]),
                                 (self.game.tap_left, [0x201, 0x202])):
            with self.subTest(expected=expected):
                self.win.IsIconic.return_value = False
                self.win.PostMessageW.reset_mock()
                with self.assertRaisesRegex(StopRequested, "最小化"):
                    action()
                self.assertEqual([call.args[1] for call in self.win.PostMessageW.call_args_list], expected)
                self.assertFalse(self.game.dragging or self.game.holding_keys)

    def test_minimizing_after_identifying_returned_hub_invalidates_probe_receipt(self):
        self.game.frame = Mock()
        nav = normal_navigation()
        nav.scene.side_effect = ["hub", "orders", "hub"]

        def recognize_shortcut(frame):
            if nav.hub_order_shortcut.call_count == 2:
                self.win.IsIconic.return_value = True
            return True

        nav.hub_order_shortcut.side_effect = recognize_shortcut
        with self.assertRaisesRegex(StopRequested, "最小化"):
            self.game.verify_world_controls(nav)
        nav.click.assert_called_once()
        nav.close_home_panel.assert_called_once_with("orders")
        self.assertFalse(self.game.checking_background_input)

    def test_passive_stop_poll_remains_available_while_minimized(self):
        self.win.IsIconic.return_value = True
        self.game.check_stop()
        self.win.IsIconic.assert_not_called()
        self.game.guardian = Mock()
        self.game.guardian.poll.return_value = None
        with patch("merchant.strategy.saved_settings", return_value={"background_run": False}):
            with self.assertRaisesRegex(StopRequested, "后台运行已关闭"):
                self.game.check_stop()
        self.win.GetAsyncKeyState.return_value = 0x8000
        with self.assertRaisesRegex(StopRequested, "F8"):
            self.game.check_stop()

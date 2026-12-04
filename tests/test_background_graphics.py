from contextlib import ExitStack
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import win32con as con

from merchant import background_graphics as graphics
from merchant import background_display as display
from merchant.window import Stopped


class NativeGraphicsTests(TestCase):
    def setUp(self):
        self.gui = self.enterContext(patch.object(graphics, "gui"))
        self.enterContext(patch.object(graphics, "bound", return_value=True))
        self.enterContext(
            patch.object(
                graphics,
                "window_geometry",
                return_value=((1280, 720), (80, 80, 1376, 839)),
            )
        )
        self.original = (0, 0, 2560, 1440)
        self.rect = self.original
        self.style = (con.WS_POPUP | con.WS_VISIBLE) & 0xFFFFFFFF
        self.exstyle = con.WS_EX_LAYERED | con.WS_EX_TRANSPARENT
        self.flags = []
        self.gui.IsIconic.return_value = 0
        self.gui.IsWindowVisible.return_value = 1
        self.gui.GetWindowRect.side_effect = lambda h: self.rect
        self.gui.GetWindowPlacement.return_value = (
            0,
            1,
            (-1, -1),
            (-1, -1),
            self.original,
        )
        self.gui.GetWindowLong.side_effect = lambda h, i: (
            self.style if i == con.GWL_STYLE else self.exstyle
        )
        self.gui.SetWindowLong.side_effect = self.update_style
        self.gui.GetClientRect.side_effect = self.client
        self.gui.SetWindowPos.side_effect = self.move
        self.closed = Mock()
        self.closed.is_set.return_value = self.closed.wait.return_value = False

    def update_style(self, hwnd, index, value):
        if index == con.GWL_STYLE:
            self.style = value & 0xFFFFFFFF
        else:
            self.exstyle = value & 0xFFFFFFFF

    def move(self, hwnd, after, left, top, width, height, flags):
        self.flags.append(flags)
        self.rect = (left, top, left + width, top + height)

    def client(self, hwnd):
        width, height = graphics.dimensions(self.rect)
        if self.style & con.WS_CAPTION:
            width -= 16
            height -= 39
        return (0, 0, width, height)

    def test_plain_window_does_not_move_resize_or_modify_game_display(self):
        self.style = con.WS_CAPTION | con.WS_VISIBLE
        with ExitStack() as cleanup:
            self.assertIsNone(
                graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
            )
        self.gui.SetWindowLong.assert_not_called()
        self.gui.SetWindowPos.assert_not_called()

    def test_temporary_geometry_is_verified_and_restored_without_activation(self):
        initial_style, initial_exstyle = self.style, self.exstyle
        with ExitStack() as cleanup:
            check = graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
            self.assertEqual(self.client(88)[2:], (1280, 720))
            check()
            self.style |= con.WS_CLIPCHILDREN
        self.assertEqual(self.rect, self.original)
        self.assertEqual(self.style, initial_style | con.WS_CLIPCHILDREN)
        self.assertEqual(self.exstyle, initial_exstyle)
        self.assertTrue(
            all(f & con.SWP_NOACTIVATE and f & con.SWP_NOZORDER for f in self.flags)
        )
        self.gui.SetForegroundWindow.assert_not_called()
        self.gui.SetCursorPos.assert_not_called()

    def test_fullscreen_snapback_stops_and_rolls_back(self):
        initial_style, initial_exstyle = self.style, self.exstyle

        def game_resets(_):
            self.rect = self.original
            return False

        self.closed.wait.side_effect = game_resets
        with self.assertRaisesRegex(Stopped, "窗口模式"), ExitStack() as cleanup:
            graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
        self.assertEqual(
            (self.rect, self.style, self.exstyle),
            (self.original, initial_style, initial_exstyle),
        )

    def test_cancelled_geometry_retains_original_window(self):
        initial_style = self.style
        self.closed.wait.return_value = True
        with self.assertRaisesRegex(Stopped, "停止"), ExitStack() as cleanup:
            graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
        self.assertEqual((self.rect, self.style), (self.original, initial_style))

    def test_replacement_window_is_never_restored(self):
        with ExitStack() as cleanup:
            graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
            with patch.object(graphics, "bound", return_value=False):
                self.gui.SetWindowPos.reset_mock()
                cleanup.close()
                self.gui.SetWindowPos.assert_not_called()

    def test_user_minimize_during_task_keeps_minimized_normal_geometry(self):
        with ExitStack() as cleanup:
            graphics.temporary_window(88, 12, self.closed, cleanup, Mock())
            self.gui.IsIconic.return_value = 1
            self.gui.SetWindowPos.reset_mock()
        self.gui.SetWindowPos.assert_not_called()
        self.gui.SetWindowPlacement.assert_called_once_with(
            88, (0, con.SW_SHOWMINNOACTIVE, (-1, -1), (-1, -1), self.original)
        )

    def test_closed_before_start_has_no_effect(self):
        closed = Event()
        closed.set()
        with self.assertRaisesRegex(Stopped, "停止"), ExitStack() as cleanup:
            graphics.temporary_window(88, 12, closed, cleanup, Mock())
        self.assertFalse(self.gui.mock_calls)

    def test_idle_presentation_mutes_and_hides_without_attempting_geometry(self):
        with (
            patch.object(display, "window_pid", return_value=12),
            patch.object(display, "user32") as win,
            patch.object(display, "prepare_window", return_value="hidden") as hide,
            patch.object(display, "GameAudio") as audio,
            patch.object(display, "prepare_task_geometry") as geometry,
            ExitStack() as cleanup,
        ):
            win.FindWindowW.return_value = 88
            audio.return_value.mute.return_value = 1
            result = display.prepare_presentation(88, 12, self.closed, cleanup, Mock())
            self.assertEqual(result, ("hidden", audio.return_value, 1))
            hide.assert_called_once_with(88, 12, cleanup, lower=False)
            geometry.assert_not_called()
            cleanup.close()
            audio.return_value.restore.assert_called_once_with()

    def test_guardian_reverses_only_same_window_and_same_size_offset(self):
        original = (100, 20, 1100, 620)
        with (
            patch.object(display, "window_pid", return_value=15),
            patch.object(display, "user32") as win,
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowRect") as rect,
            patch("win32gui.SetWindowPos") as move,
        ):
            win.FindWindowW.return_value = 20
            rect.side_effect = [(-200, -50, 800, 550), original]
            display.restore_input_position(20, 15, original)
            self.assertEqual(move.call_args.args[:6], (20, 0, 100, 20, 0, 0))
            move.reset_mock()
            rect.side_effect = [(0, 0, 701, 500)]
            display.restore_input_position(20, 15, original)
            win.FindWindowW.return_value = 21
            display.restore_input_position(20, 15, original)
            move.assert_not_called()

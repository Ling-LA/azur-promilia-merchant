import unittest
from threading import Event
from unittest.mock import Mock, call, patch

from merchant import background_alignment as alignment
from merchant.background import BackgroundGame
from merchant.background_alignment import hidden_windowed
from merchant.window import StopRequested, Stopped


class WindowAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.game = Mock(hwnd=83)
        self.win = self.enterContext(patch.object(alignment, "user32"))
        self.win.GetLastActivePopup.return_value = self.game.hwnd
        self.hidden = self.enterContext(patch.object(alignment, "hidden_windowed", return_value=True))
        self.cursor = self.enterContext(patch.object(alignment, "cursor_position", return_value=(120, 150)))
        self.rect = (12, 16, 732, 421)
        self.enterContext(patch.object(alignment, "window_rect", side_effect=lambda _: self.rect))
        self.enterContext(patch.object(alignment, "screen_point",
                                      side_effect=lambda _, p: (self.rect[0]+p[0], self.rect[1]+p[1])))
        self.moves = self.enterContext(patch.object(alignment, "place", side_effect=self.move))
        self.focus = Mock(return_value=True)
        self.send = self.enterContext(patch.object(alignment, "send_pointer", wraps=alignment.send_pointer))
        self.now = 0.0
        self.enterContext(patch.object(alignment.time, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(alignment.time, "sleep", side_effect=self.advance))

    def advance(self, seconds):
        self.now += seconds

    def move(self, hwnd, x, y):
        self.assertEqual(hwnd, self.game.hwnd)
        self.rect = x, y, x+720, y+405

    def test_alignment_across_multiple_points_restores_original_geometry(self):
        original = self.rect
        with alignment.aligned_input(self.game, (30, 20), self.focus) as align:
            self.assertEqual(self.rect[:2], (90, 130))
            self.assertEqual(align((45, 80)), (120, 150))
            self.assertEqual(self.rect[:2], (75, 70))
        self.assertEqual(self.rect, original)
        self.win.SetCursorPos.assert_not_called()
        self.win.SetForegroundWindow.assert_not_called()

    def test_user_motion_after_placement_realigns_before_single_dispatch(self):
        original = self.rect
        self.cursor.side_effect = lambda: (130 if self.moves.called else 120, 150)
        dispatch = Mock()
        with alignment.aligned_input(self.game, (30, 20), self.focus) as follow:
            self.assertEqual(self.rect[:2], (90, 130))
            follow()
            self.assertEqual(self.rect[:2], (100, 130))
            dispatch()
        dispatch.assert_called_once_with()
        self.assertEqual([call.args[1:] for call in self.moves.call_args_list],
                         [(90, 130), (100, 130), original[:2]])
        self.assertEqual(self.rect, original)

    def test_pointer_changes_on_every_read_and_input_starts_without_waiting(self):
        original = self.rect
        self.cursor.side_effect = lambda: (self.cursor.call_count, 30)
        with alignment.aligned_input(self.game, (30, 20), self.focus):
            self.assertEqual(self.now, 0)
            self.assertEqual(alignment.screen_point(self.game.hwnd, (30, 20)), (1, 30))
        self.assertGreater(self.moves.call_count, 20)
        self.assertEqual(self.rect, original)
        self.win.SetCursorPos.assert_not_called()
        self.win.ClipCursor.assert_not_called()
        self.win.SetForegroundWindow.assert_not_called()

    def test_clamped_placement_never_dispatches(self):
        self.moves.side_effect = lambda *args: None
        with self.assertRaisesRegex(Stopped, "核实按压目标"):
            with alignment.aligned_input(self.game, (30, 20), self.focus):
                self.fail("Unverified client position cannot receive input")
        self.assertLess(self.now, 0.6)

    def test_slow_successful_placement_accepts_ongoing_fast_motion_during_press(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        self.cursor.side_effect = lambda: (round(3000*self.now), 250)
        def delayed_place(hwnd, x, y):
            self.advance(0.014)
            self.move(hwnd, x, y)
        self.moves.side_effect = delayed_place
        def receive(hwnd, msg, key, point):
            self.assertEqual(point, (30, 20))
            actual = alignment.screen_point(hwnd, point)
            self.assertGreaterEqual(self.cursor()[0] - actual[0], 40)
        self.send.side_effect = receive
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.click(self.game, 30, 20)
        self.assertEqual([c.args[1] for c in self.send.call_args_list],
                         [alignment.MOVE, alignment.LEFT_DOWN, alignment.LEFT_UP])
        self.assertEqual(self.rect, original)

    def test_charged_attack_holds_two_seconds_and_releases_once_at_the_mapped_point(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 1280, 720)
        self.game.uses_aligned_pointer = True
        events = []
        self.send.side_effect = lambda hwnd, msg, key, point: events.append((self.now, msg, point))
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.hold_left_at(self.game, 1250, 784, 2.0)
        self.assertEqual([e[1:] for e in events], [
            (alignment.MOVE, (625, 392)), (alignment.LEFT_DOWN, (625, 392)),
            (alignment.LEFT_UP, (625, 392)),
        ])
        self.assertGreaterEqual(events[2][0] - events[1][0], 2.0)
        self.assertEqual(self.rect, original)
        self.win.SetCursorPos.assert_not_called()
        self.win.SetForegroundWindow.assert_not_called()

    def test_clamped_read_only_wheel_uses_fixed_game_point_once(self):
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        self.moves.side_effect = lambda *args: None
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.scroll(self.game, 30, 20, -3)
        self.send.assert_called_once_with(83, alignment.WHEEL, (-360 & 0xffff) << 16, (42, 36))
        self.assertEqual(self.rect, (12, 16, 732, 421))

    def test_motion_after_click_completion_follows_with_only_the_transparent_window(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        def send(hwnd, msg, key, point):
            if msg == alignment.LEFT_UP:
                self.cursor.side_effect = lambda: (round(300*self.now), 20)
        self.send.side_effect = send
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.click(self.game, 30, 20)
        self.assertEqual(self.send.call_args_list, [
            call(83, alignment.MOVE, 0, (30, 20)), call(83, alignment.LEFT_DOWN, 1, (30, 20)),
            call(83, alignment.LEFT_UP, 0, (30, 20)),
        ])
        self.assertEqual(self.game.controller.mock_calls, [])
        self.assertEqual(self.rect, original)
        self.assertGreater(self.moves.call_count, 3)
        self.win.SetCursorPos.assert_not_called()
        self.win.SetForegroundWindow.assert_not_called()

    def test_uncertain_down_drains_and_releases_once_without_replay(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        self.win.SendMessageTimeoutW.side_effect = [1, 0, 1]
        with patch("merchant.background.other_window_has_focus", self.focus), self.assertRaisesRegex(Stopped, "0201"):
            BackgroundGame.click(self.game, 30, 20)
        self.assertEqual([c.args[1] for c in self.win.SendMessageTimeoutW.call_args_list],
                         [alignment.MOVE, alignment.LEFT_DOWN, alignment.LEFT_UP])
        self.assertEqual(self.game.controller.mock_calls, [])
        self.assertEqual(self.rect, original)

    def test_read_only_wheel_with_moving_cursor_dispatches_once_at_each_current_target(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        self.cursor.side_effect = lambda: (120+round(1000*self.now),150)
        seen = []
        def send(hwnd, msg, key, point):
            self.assertEqual((msg, key), (alignment.WHEEL, (-360 & 0xffff) << 16))
            self.assertEqual(point, self.cursor())
            seen.append((self.now,point))
        self.send.side_effect = send
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.scroll(self.game,30,20,-3)
            BackgroundGame.scroll(self.game,30,20,-3)
        self.assertEqual(len(seen),2)
        self.assertEqual(seen[0][0],0)
        self.assertNotEqual(seen[0][1],seen[1][1])
        self.assertEqual(self.rect, original)
        self.win.SetCursorPos.assert_not_called()

    def test_motion_during_accepted_drag_tracks_every_move_and_releases_once(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        self.cursor.side_effect = lambda: (round(1000*self.now), 25)
        def check_move(hwnd, msg, key, point):
            self.assertEqual(alignment.screen_point(hwnd, point), self.cursor())
        self.send.side_effect = check_move
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.drag(self.game, (30, 20), (45, 80))
        self.assertEqual([(c.args[1], c.args[2]) for c in self.send.call_args_list],
                         [(alignment.MOVE, 0), (alignment.LEFT_DOWN, 1)]
                         + [(alignment.MOVE, 1)] * 8 + [(alignment.LEFT_UP, 0)])
        self.assertEqual(self.game.pointer, (45, 80))
        self.assertGreater(self.moves.call_count, 100)
        self.assertEqual(self.send.call_args, call(83, alignment.LEFT_UP, 0, (45, 80)))
        self.assertEqual(self.game.controller.mock_calls, [])
        self.assertEqual(self.rect, original)

    def test_slow_wheel_receiver_does_not_suspend_position_tracking(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        entered, followed = Event(), Event()
        self.cursor.side_effect = lambda: (220 if entered.is_set() else 120, 150)
        def move(hwnd, x, y):
            self.move(hwnd, x, y)
            if entered.is_set() and (x, y) == (190, 130):
                followed.set()
        def receive(hwnd, msg, key, point):
            entered.set()
            self.assertTrue(followed.wait(1), "wheel delivery blocked the window follower")
        self.moves.side_effect = move
        self.send.side_effect = receive
        with patch("merchant.background.other_window_has_focus", self.focus):
            BackgroundGame.scroll(self.game, 30, 20, -3)
        self.send.assert_called_once_with(self.game.hwnd, alignment.WHEEL, (-360 & 0xffff) << 16, (120, 150))
        self.assertEqual(self.rect, original)

    def test_changed_binding_does_not_move_another_window_back(self):
        with self.assertRaisesRegex(Stopped, "原游戏退出"):
            with alignment.aligned_input(self.game, (30, 20), self.focus):
                self.game.foreground.return_value = False
                self.game.check.side_effect = Stopped("原游戏退出")
        self.assertEqual(self.moves.call_count, 1)

    def test_stop_during_held_drag_releases_once_before_restoring(self):
        original = self.rect
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        def cancel():
            if self.now >= 0.025:
                raise StopRequested("关闭后台")
        def check_release(hwnd, msg, key, point):
            if msg == alignment.LEFT_UP:
                self.assertNotEqual(self.rect, original)
        self.game.check.side_effect = cancel
        self.send.side_effect = check_release
        with patch("merchant.background.other_window_has_focus", self.focus), self.assertRaises(StopRequested):
            BackgroundGame.drag(self.game, (30, 20), (45, 80))
        self.assertEqual([c.args[1] for c in self.send.call_args_list],
                         [alignment.MOVE, alignment.LEFT_DOWN, alignment.LEFT_UP])
        self.assertFalse(self.game.dragging)
        self.assertEqual(self.rect, original)

    def test_recycled_binding_never_receives_release(self):
        self.game.rect.return_value = (12, 16, 2560, 1440)
        self.game.uses_aligned_pointer = True
        def destroy(hwnd, msg, key, point):
            if msg == alignment.LEFT_DOWN:
                self.game.foreground.return_value = False
                self.game.check.side_effect = Stopped("绑定已更换")
        self.send.side_effect = destroy
        with patch("merchant.background.other_window_has_focus", self.focus), self.assertRaisesRegex(Stopped, "绑定已更换"):
            BackgroundGame.click(self.game, 30, 20)
        self.assertEqual([c.args[1] for c in self.send.call_args_list], [alignment.MOVE, alignment.LEFT_DOWN])

    def test_dialog_and_visible_window_abort_before_placement(self):
        for hidden, popup, focused in [(False, 83, True), (True, 84, True), (True, 83, False)]:
            self.hidden.return_value = hidden
            self.win.GetLastActivePopup.return_value = popup
            self.focus.return_value = focused
            with self.subTest(hidden=hidden, popup=popup, focused=focused), self.assertRaises(Stopped):
                with alignment.aligned_input(self.game, (30, 20), self.focus):
                    self.fail("Unsafe window cannot receive input")
            self.moves.assert_not_called()

    def test_release_exception_restores_original_window_before_propagating(self):
        original = self.rect
        with self.assertRaisesRegex(Stopped, "release"):
            with alignment.aligned_input(self.game, (30, 20), self.focus):
                raise Stopped("release")
        self.assertEqual(self.rect, original)

    def test_alpha_and_both_style_bits_are_required_for_windowed_input(self):
        for caption, layer, alpha, result in (
            (0x00C00000, 0x80020, 0, True), (0, 0x80020, 0, False),
            (0x00C00000, 0x80000, 0, False), (0x00C00000, 0x80020, 1, False),
            (0x00C00000, 0x80020, 255, False),
        ):
            with self.subTest(caption=caption, layer=layer, alpha=alpha):
                self.win.GetWindowLongW.side_effect = [caption, layer]
                def attributes(hwnd, color, opacity, flags):
                    opacity._obj.value = alpha
                    flags._obj.value = 2
                    return True
                self.win.GetLayeredWindowAttributes.side_effect = attributes
                self.assertIs(hidden_windowed(self.game.hwnd), result)

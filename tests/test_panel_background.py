from contextlib import ExitStack, contextmanager
import threading
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from merchant import panel_background as panel


class PanelBackgroundTests(unittest.TestCase):
    def test_game_token_access_denied_requests_the_standard_windows_prompt(self):
        denied = panel.pywintypes.error(5, "OpenProcessToken", "Access denied")
        process = Mock()
        with (
            patch.object(panel.ct.windll.shell32, "IsUserAnAdmin", return_value=False),
            patch.object(panel.win32api, "OpenProcess", return_value=process),
            patch.object(panel.win32security, "OpenProcessToken", side_effect=denied),
        ):
            self.assertTrue(panel._needs_elevation(42))
        process.Close.assert_called_once()

    def test_consent_cancellation_exits_the_launch_thread_with_an_actionable_message(self):
        request = panel.Request.__new__(panel.Request)
        request.token, request.done, request.error = "1" * 32, threading.Event(), None
        cancelled = panel.pywintypes.error(1223, "ShellExecuteEx", "Cancelled")
        with (
            patch.object(panel, "_needs_elevation", return_value=True),
            patch.object(panel.pythoncom, "CoInitialize") as initialize,
            patch.object(panel.pythoncom, "CoUninitialize") as uninitialize,
            patch.object(panel.shell, "ShellExecuteEx", side_effect=cancelled) as prompt,
        ):
            request._launch((123, 4), (678, 9))
        self.assertTrue(request.done.is_set())
        self.assertIn("系统授权已取消", request.error)
        self.assertEqual(prompt.call_args.kwargs["hwnd"], 123)
        initialize.assert_called_once()
        uninitialize.assert_called_once()

    def test_local_channel_shares_cancel_and_status_and_requires_live_request(self):
        name = uuid4().hex
        first = panel.Channel(name, create=True)
        second = panel.Channel(name)
        try:
            self.assertIsNone(first.read())
            second.publish("ready", "游戏已收起")
            self.assertEqual(first.read(), panel.Status("ready", "游戏已收起"))
            first.cancel()
            self.assertTrue(second.stopped)
        finally:
            second.close()
            first.close()
        with self.assertRaisesRegex(panel.Stopped, "请求已结束"):
            panel.Channel(name)

    def test_saved_preference_never_starts_a_request_and_wait_is_cancelable(self):
        owner = panel.PanelBackground()
        with (
            patch.object(panel, "_game", return_value=None) as game,
            patch.object(panel, "window_pid", return_value=12),
            patch.object(panel, "Request") as request,
        ):
            self.assertEqual(owner.poll().phase, "off")
            game.assert_not_called()
            owner.enable(777)
            self.assertEqual(owner.poll(task_active=True).phase, "waiting")
            game.assert_not_called()
            self.assertIn("等待游戏启动", owner.poll().message)
            owner.disable()
            self.assertEqual(owner.poll().phase, "off")
            request.assert_not_called()

    def test_late_uac_and_worker_report_cannot_reopen_a_disabled_request(self):
        owner = panel.PanelBackground()
        with (
            patch.object(panel, "_game", return_value=(123, 456)),
            patch.object(panel, "window_pid", return_value=12),
            patch.object(panel.user32, "IsIconic", return_value=False),
            patch.object(panel, "Request") as request,
        ):
            owner.enable(777)
            self.assertEqual(owner.poll().phase, "starting")
            request.assert_called_once_with((777, 12), (123, 456))
            r = request.return_value
            r.done = threading.Event()
            r.error = None
            r.channel.read.return_value = panel.Status("ready", "游戏已收起")
            self.assertEqual(owner.poll().phase, "ready")
            owner.disable()
            r.channel.cancel.assert_called_once()
            self.assertEqual(owner.poll().phase, "stopping")
            r.done.set()
            r.channel.read.return_value = panel.Status("off", "")
            self.assertEqual(owner.poll().phase, "off")
            self.assertIsNone(owner.request)
            r.channel.close.assert_called_once()

    def test_denied_or_failed_child_is_visible_and_not_relaunched(self):
        owner = panel.PanelBackground()
        req = Mock()
        req.done.is_set.return_value = True
        req.channel.read.return_value = None
        req.error = "系统授权已取消"
        owner.wanted = True
        owner.request = req
        self.assertEqual(owner.poll(), panel.Status("error", "系统授权已取消"))
        with patch.object(panel, "Request") as new:
            self.assertFalse(owner.wanted)
            self.assertEqual(owner.poll().phase, "error")
            new.assert_not_called()


class OwnerRestoreTests(unittest.TestCase):
    def test_cancelled_request_and_missing_parent_never_touch_window(self):
        channel = Mock()
        for cancelled, exists in ((True, True), (False, False)):
            with (
                self.subTest(cancelled=cancelled, exists=exists),
                patch.object(panel, "_panel_exists", return_value=exists),
                patch.object(panel, "prepare_presentation") as prepare,
            ):
                channel.stopped = cancelled
                panel.serve(channel, 1, 2, 3, 4)
                prepare.assert_not_called()

    def test_stop_and_unexpected_parent_exit_restore_only_after_borrowers_drained(self):
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect), ExitStack() as stack:
                order = []
                channel = Mock()
                channel.stopped = False
                ready = threading.Event()
                parent = Mock()

                @contextmanager
                def acquire(hwnd, pid, stopped):
                    lease = Mock()
                    lease.ready.side_effect = lambda count: ready.set()
                    lease.drain.side_effect = lambda: order.append("drained")
                    yield lease
                    order.append("ownership released")

                def prepare(hwnd, pid, stopped, undo, announce):
                    order.append("prepared")
                    undo.callback(order.append, "restored")
                    return "hidden", Mock(), 1

                def alive(handle, timeout):
                    if not ready.is_set():
                        return panel.win32event.WAIT_TIMEOUT
                    if not disconnect:
                        channel.stopped = True
                        return panel.win32event.WAIT_TIMEOUT
                    return panel.win32event.WAIT_OBJECT_0

                stack.enter_context(
                    patch.object(panel, "owned_presentation", side_effect=acquire)
                )
                stack.enter_context(
                    patch.object(panel, "prepare_presentation", side_effect=prepare)
                )
                stack.enter_context(
                    patch.object(panel, "_game_tucked", return_value=True)
                )
                stack.enter_context(patch.object(panel, "_game", return_value=(3, 4)))
                stack.enter_context(
                    patch.object(panel, "_panel_exists", return_value=True)
                )
                stack.enter_context(patch.object(panel, "window_pid", return_value=222))
                stack.enter_context(
                    patch.object(panel.user32, "IsIconic", return_value=False)
                )
                stack.enter_context(
                    patch.object(panel.user32, "GetForegroundWindow", return_value=111)
                )
                stack.enter_context(
                    patch.object(panel.win32api, "OpenProcess", return_value=parent)
                )
                stack.enter_context(
                    patch.object(
                        panel.win32event, "WaitForSingleObject", side_effect=alive
                    )
                )
                stack.enter_context(
                    patch("merchant.ui_activity.find_active_job", return_value=None)
                )
                panel.serve(channel, 1, 2, 3, 4)
                self.assertEqual(
                    order, ["prepared", "drained", "restored", "ownership released"]
                )
                parent.Close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

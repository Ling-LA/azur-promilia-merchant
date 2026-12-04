from contextlib import contextmanager, nullcontext, redirect_stdout
import io
from unittest import TestCase
from unittest.mock import Mock, patch

from merchant import background_display as display
from merchant.window import Stopped


class GuardianPresentationTests(TestCase):
    def setUp(self):
        self.enterContext(patch("merchant.background_display.threading.Thread"))
        self.closed = self.enterContext(patch("merchant.background_display.threading.Event")).return_value
        self.closed.is_set.return_value = False
        self.closed.wait.return_value = True
        self.enterContext(patch.dict("os.environ", {"MERCHANT_PANEL_PRESENTATION":"1"}))
        self.console = io.StringIO()
        self.enterContext(redirect_stdout(self.console))

    def test_lost_panel_owner_never_changes_window_or_audio_on_its_own(self):
        with (
            patch("merchant.presentation_lease.borrow_presentation", return_value=nullcontext(None)),
            patch("merchant.presentation_lease.standalone_presentation") as standalone,
            patch.object(display, "prepare_presentation") as presentation,
            patch.object(display, "prepare_task_geometry") as geometry,
            self.assertRaisesRegex(Stopped, "面板后台已关闭"),
        ):
            display.guard(101, 202)
        standalone.assert_not_called()
        presentation.assert_not_called()
        geometry.assert_not_called()
        self.assertNotIn("ready", self.console.getvalue())

    def test_borrowed_window_position_and_geometry_restore_before_releasing_owner(self):
        events = []
        owner = Mock(presentation="hidden", audio_count=2)
        owner.poll.return_value = None
        @contextmanager
        def borrow(*_, **__):
            events.append("borrow")
            try:
                yield owner
            finally:
                events.append("released")
        def geometry(hwnd, pid, closed, cleanup, announce):
            events.append("geometry")
            cleanup.callback(events.append, "geometry restored")
        rect = (5,10,805,610)
        with (
            patch("merchant.presentation_lease.borrow_presentation", side_effect=borrow),
            patch("merchant.presentation_lease.standalone_presentation") as standalone,
            patch.object(display, "prepare_presentation") as presentation,
            patch("merchant.background_graphics.temporary_window", side_effect=geometry),
            patch("win32gui.GetWindowRect", return_value=rect),
            patch.object(display, "restore_input_position", side_effect=lambda *a: events.append(a)),
        ):
            display.guard(101, 202)
        self.assertEqual(events, ["borrow", "geometry", (101,202,rect), "geometry restored", "released"])
        self.assertIn("ready hidden 2", self.console.getvalue())
        standalone.assert_not_called()
        presentation.assert_not_called()

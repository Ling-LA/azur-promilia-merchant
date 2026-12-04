import ctypes as ct
from ctypes import wintypes as wt
from contextlib import ExitStack
import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from merchant import background_preview as preview


class DwmProjectionTests(unittest.TestCase):
    def setUp(self):
        self.projection = preview.DwmProjection(hwnd=12, pid=34)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.state = stack.enter_context(
            patch.object(preview, "_window_state", return_value=None)
        )
        self.owner = stack.enter_context(
            patch.object(preview, "_owner", return_value=os.getpid())
        )
        self.style = stack.enter_context(patch.object(preview.user32, "GetWindowLongW", return_value=0))
        self.opacity = stack.enter_context(patch.object(preview.user32, "GetLayeredWindowAttributes"))
        self.ancestor = stack.enter_context(
            patch.object(
                preview.user32, "GetAncestor", side_effect=lambda hwnd, _: hwnd
            )
        )
        stack.enter_context(
            patch.object(preview, "_client_size", return_value=(1920, 1080))
        )
        self.register = stack.enter_context(
            patch.object(preview.dwm, "DwmRegisterThumbnail", side_effect=self.bind)
        )
        self.update = stack.enter_context(
            patch.object(preview.dwm, "DwmUpdateThumbnailProperties", return_value=0)
        )
        self.unregister = stack.enter_context(
            patch.object(preview.dwm, "DwmUnregisterThumbnail")
        )
        self.addCleanup(self.projection.close)

    @staticmethod
    def bind(destination, source, handle):
        ct.cast(handle, ct.POINTER(wt.HANDLE))[0] = 987
        return 0

    def test_fits_source_in_canvas_and_repositions_without_rebinding(self):
        frame = self.projection.show(78, (10, 15, 650, 415))
        self.assertEqual((frame.state, frame.image), ("live", None))
        payload = ct.cast(
            self.update.call_args.args[1], ct.POINTER(preview._ThumbnailProperties)
        ).contents
        rect = payload.destination
        self.assertEqual(
            (rect.left, rect.top, rect.right, rect.bottom), (10, 35, 650, 395)
        )
        self.assertTrue(payload.client_only)
        self.projection.show(78, (10, 15, 650, 415))
        self.update.assert_called_once()
        self.projection.show(78, (10, 15, 650, 420))
        self.assertEqual(self.update.call_count, 2)
        self.register.assert_called_once()

    def test_minimization_drops_stale_overlay_and_reopening_keeps_original_pid(self):
        self.projection.show(78, (0, 0, 600, 400))
        self.state.return_value = preview.PreviewSample("minimized", "窗口已最小化")
        self.assertEqual(self.projection.show(78, (0, 0, 600, 400)).state, "minimized")
        self.unregister.assert_called_once()
        self.assertEqual(self.projection.binding, (12, 34))
        self.state.return_value = None
        self.assertEqual(self.projection.show(78, (0, 0, 600, 400)).state, "live")
        self.assertEqual(self.register.call_count, 2)
        self.projection.close()
        self.projection.close()
        self.assertEqual(self.projection.show(78, (0, 0, 600, 400)).state, "closed")
        self.assertEqual(self.unregister.call_count, 2)

    def test_same_projection_tracks_game_opacity_and_click_through(self):
        def show():
            return self.projection.show(78, (0, 0, 640, 400)).game_tucked

        def read(handle, color, out_alpha, out_flags):
            self.assertEqual(handle.value, self.projection.binding[0])
            ct.cast(out_alpha, ct.POINTER(wt.BYTE))[0] = alpha
            ct.cast(out_flags, ct.POINTER(wt.DWORD))[0] = flags
            return True

        self.opacity.side_effect = read
        for bits in (0, 0x20, 0x80000):
            self.style.return_value = bits
            self.assertIs(show(), False)
        self.opacity.assert_not_called()
        self.style.return_value = 0x80020
        for alpha, flags, expected in ((255, 2, False), (0, 1, False), (1, 2, False), (0, 3, True)):
            with self.subTest(alpha=alpha, flags=flags):
                self.assertIs(show(), expected)
        self.opacity.side_effect = None
        self.opacity.return_value = False
        self.assertIsNone(show())
        self.style.return_value = 0
        self.assertIs(show(), False)
        self.register.assert_called_once()
        self.update.assert_called_once()

    def test_refuses_foreign_or_child_destination(self):
        self.owner.return_value = os.getpid() + 1
        self.assertEqual(
            self.projection.show(78, (0, 0, 100, 100)).state, "unavailable"
        )
        self.owner.return_value = os.getpid()
        self.ancestor.side_effect = None
        self.ancestor.return_value = 79
        self.assertEqual(
            self.projection.show(78, (0, 0, 100, 100)).state, "unavailable"
        )
        self.register.assert_not_called()

    def test_failed_update_releases_handle_and_next_refresh_retries(self):
        self.update.return_value = -1
        self.assertEqual(
            self.projection.show(78, (0, 0, 600, 400)).state, "unavailable"
        )
        self.unregister.assert_called_once()
        self.update.return_value = 0
        self.assertEqual(self.projection.show(78, (0, 0, 600, 400)).state, "live")
        self.assertEqual(self.register.call_count, 2)


class CaptureTests(unittest.TestCase):
    def test_minimized_and_replaced_window_never_enter_capture(self):
        with (
            patch.object(preview, "_find_game", return_value=12),
            patch.object(preview, "_owner", return_value=34) as owner,
            patch.object(preview.user32, "IsIconic", return_value=True),
            patch.object(preview, "_print_client") as capture,
        ):
            self.assertEqual(preview._capture(12, 34).state, "minimized")
            owner.return_value = 35
            self.assertEqual(preview._capture(12, 34).state, "closed")
            self.assertEqual(preview._capture(13, 34).state, "closed")
            capture.assert_not_called()

    def test_discards_frame_if_window_changes_during_capture(self):
        minimized = preview.PreviewSample("minimized", "游戏已最小化")
        with (
            patch.object(preview, "_window_state", side_effect=[None, minimized]),
            patch.object(preview, "_client_size", return_value=(800, 600)),
            patch.object(
                preview,
                "_print_client",
                return_value=Image.new("RGB", (800, 600), "blue"),
            ),
        ):
            self.assertIs(preview._capture(12, 34), minimized)

    def test_live_image_is_bounded_and_black_or_unavailable_frames_are_explicit(self):
        with (
            patch.object(preview, "_window_state", return_value=None),
            patch.object(preview, "_client_size", return_value=(1600, 1200)),
            patch.object(preview, "_game_tucked", return_value=True) as tucked,
            patch.object(preview, "_print_client") as capture,
        ):
            capture.return_value = Image.new("RGB", (1600, 1200), "blue")
            sample = preview._capture(12, 34)
            self.assertEqual((sample.state, sample.image.size), ("live", (720, 540)))
            self.assertIs(sample.game_tucked, True)
            tucked.assert_called_once_with(12)
            capture.return_value = Image.new("RGB", (1600, 1200))
            sample = preview._capture(12, 34)
            self.assertEqual((sample.state, sample.image), ("unavailable", None))
            capture.side_effect = OSError("capture failed")
            self.assertEqual(preview._capture(12, 34).state, "unavailable")

    def test_blocked_capture_process_is_killed_and_its_pipe_closed(self):
        with (
            patch.object(preview.threading, "Thread"),
            patch.object(preview.multiprocessing, "get_context") as context,
            patch.object(preview.time, "monotonic", side_effect=[10, 16]),
            patch.object(preview, "_window_state", return_value=None),
        ):
            p = preview.BackgroundPreview(hwnd=12, pid=34)
            reader, writer = MagicMock(), MagicMock()
            reader.poll.return_value = False
            ctx = context.return_value
            ctx.Pipe.return_value = reader, writer
            worker = ctx.Process.return_value
            p._watch(12, 34)
            self.assertEqual(p.poll().state, "unavailable")
            self.assertIn("超时", p.poll().detail)
            worker.terminate.assert_called_once()
            worker.join.assert_called_once()
            worker.close.assert_called_once()
            writer.close.assert_called_once()
            reader.__exit__.assert_called_once()
            p.close()
            p.close()
            self.assertEqual(p.poll().state, "closed")

    def test_closed_binding_is_never_replaced_by_another_client(self):
        closed = preview.PreviewSample("closed", "窗口已关闭")
        with (
            patch.object(preview.threading, "Thread"),
            patch.object(preview, "_find_game", return_value=12) as discover,
            patch.object(preview, "_owner", return_value=34),
            patch.object(preview, "_window_state", side_effect=[None, closed]),
        ):
            p = preview.BackgroundPreview()
            self.assertIsNone(p.binding)
            p._stop.wait = Mock()
            with patch.object(p, "_watch") as watch:
                p._run(None, None)
            discover.assert_called_once()
            watch.assert_called_once_with(12, 34)
            self.assertIs(p.poll(), closed)
            self.assertEqual(p.binding, (12, 34))

    def test_unchanged_status_reuses_a_sample_across_ui_refreshes(self):
        with patch.object(preview.threading, "Thread"):
            p = preview.BackgroundPreview(hwnd=12, pid=34)
        self.assertEqual(p.binding, (12, 34))
        p._publish(preview.PreviewSample("minimized", "窗口已最小化"))
        current = p.poll()
        p._publish(preview.PreviewSample("minimized", "窗口已最小化"))
        self.assertIs(p.poll(), current)
        p.close()
        self.assertIs(p.poll(), p.poll())


if __name__ == "__main__":
    unittest.main()

import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from merchant import ui_startup, updater


class StartupWindowTests(unittest.TestCase):
    def setUp(self):
        # These tests create many Tcl interpreters in a single Python process.
        # Finalize previous windows on their owning thread before starting any workers.
        gc.collect()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        (self.directory / "VERSION").write_text("1.0.0", encoding="ascii")
        self.root = tk.Tk()
        self.root.withdraw()
        self.closed = False
        self.root.bind("<Destroy>", self.on_destroy, add="+")
        self.addCleanup(lambda: None if self.closed else self.root.destroy())
        self.ready, self.restart = Mock(), Mock()

    def on_destroy(self, event):
        if event.widget is self.root:
            self.closed = True

    def start(self):
        return ui_startup.Startup(
            self.root, self.directory, self.ready, restart=self.restart
        )

    def pump_until(self, predicate):
        deadline = time.monotonic() + 6
        while not predicate() and time.monotonic() < deadline and not self.closed:
            self.root.update()
            time.sleep(0.008)
        self.assertTrue(predicate(), "启动窗口未进入预期阶段")

    def fake_release(self):
        def digest(data):
            return hashlib.sha256(data).hexdigest()

        contents = {name: b"# release" for name in updater._REQUIRED}
        contents["VERSION"] = b"1.1.0"
        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            for name, data in contents.items():
                z.writestr(name, data)
        raw = archive.getvalue()
        release = updater.Release("1.1.0", len(raw))
        manifest = json.dumps(
            dict(
                version=release.version,
                archive=release.stem + ".zip",
                sha256=digest(raw),
                files={name: digest(data) for name, data in contents.items()},
            )
        ).encode()

        class Chunks(BytesIO):
            def read(self, size=-1):
                return super().read(min(size, (len(raw) + 1) // 2))

        def respond(url):
            if url == release.asset_url("zip"):
                return Chunks(raw)
            self.assertEqual(url, release.asset_url("json"))
            return BytesIO(manifest)

        self.enterContext(patch.object(updater, "check_update", return_value=release))
        self.enterContext(patch.object(updater, "_open", side_effect=respond))

    def block_progress(self, *stages):
        gates = {name: Event() for name in stages}
        notify = updater._notify

        def report(callback, stage, done, total):
            notify(callback, stage, done, total)
            if stage in gates and 0 < done < total:
                if not gates[stage].wait(6):
                    raise TimeoutError("测试未释放更新阶段")

        self.enterContext(patch.object(updater, "_notify", side_effect=report))
        for gate in gates.values():
            self.addCleanup(gate.set)
        return gates

    def test_download_verify_and_install_report_progress_before_restart(self):
        self.fake_release()
        stages = ("下载更新", "校验文件", "安装文件")
        gates = self.block_progress(*stages)
        ui = self.start()
        for stage in stages:
            self.pump_until(
                lambda: (
                    ui.title.get() == stage
                    and 0 < float(ui.bar["value"]) < float(ui.bar["maximum"])
                )
            )
            self.assertIn("%", ui.detail.get())
            self.assertIn("MB" if stage == "下载更新" else "个文件", ui.detail.get())
            self.assertEqual(str(ui.bar["mode"]), "determinate")
            self.assertIn("1.0.0", ui.version_line.get())
            self.assertIn("1.1.0", ui.version_line.get())
            self.assertEqual(updater.current_version(self.directory), "1.0.0")
            self.ready.assert_not_called()
            self.restart.assert_not_called()
            if stage == "安装文件":
                ui.close()
                self.assertFalse(ui.cancelled.is_set())
            gates[stage].set()
        self.pump_until(lambda: self.closed)
        self.restart.assert_called_once_with(self.directory)
        self.assertEqual(updater.current_version(self.directory), "1.1.0")
        self.assertEqual(updater.update_status(self.directory)["status"], "installed")
        self.ready.assert_not_called()

    def test_network_failure_opens_current_dashboard_with_the_reason(self):
        self.enterContext(
            patch.object(updater, "check_update", side_effect=OSError("测试离线"))
        )
        ui = self.start()
        self.pump_until(lambda: self.ready.called)
        self.ready.assert_called_once_with("测试离线")
        self.assertFalse(ui.box.winfo_exists())
        self.assertEqual(updater.current_version(self.directory), "1.0.0")
        self.restart.assert_not_called()

    def test_current_install_opens_once_without_download_or_restart(self):
        check = self.enterContext(patch.object(updater, "check_update", return_value=None))
        prepare = self.enterContext(patch.object(updater, "prepare_update"))
        self.start()
        self.pump_until(lambda: self.ready.called)
        self.ready.assert_called_once_with("")
        check.assert_called_once_with(self.directory)
        prepare.assert_not_called()
        self.restart.assert_not_called()

    def test_partial_install_restores_the_previous_files_before_opening_the_dashboard(self):
        self.fake_release()
        script = self.directory / "merchant_ui.py"
        script.write_bytes(b"# previous")
        replace = updater._copy_atomic
        writes = []

        def locked(source, destination):
            if "backup" not in source.parts:
                writes.append(destination)
                if len(writes) == 2:
                    raise PermissionError("测试文件正在使用")
            return replace(source, destination)

        self.enterContext(patch.object(updater, "_copy_atomic", side_effect=locked))
        self.start()
        self.pump_until(lambda: self.ready.called)
        self.assertIn("测试文件正在使用", self.ready.call_args.args[0])
        self.assertEqual(script.read_bytes(), b"# previous")
        self.assertFalse((self.directory / "merchant/updater.py").exists())
        self.assertEqual(updater.current_version(self.directory), "1.0.0")
        self.assertFalse(ui_startup.recovery_pending(self.directory))
        self.restart.assert_not_called()

    def test_recovery_failure_never_opens_a_mixed_installation(self):
        journal = self.directory / "data/updates/transaction.json"
        journal.parent.mkdir(parents=True)
        journal.write_text("{}", encoding="utf-8")
        self.enterContext(
            patch.object(
                updater, "check_update", side_effect=updater.UpdateError("备份占用")
            )
        )
        ui = self.start()
        self.pump_until(lambda: ui.title.get() == "程序文件尚待恢复")
        self.assertIn("备份占用", ui.detail.get())
        self.assertTrue(journal.is_file())
        self.ready.assert_not_called()
        ui.close()
        self.assertTrue(self.closed)

    def test_cancelling_downloading_cleans_only_its_stage(self):
        self.fake_release()
        gate = self.block_progress("下载更新")["下载更新"]
        base = self.directory / "data/updates"
        sibling = base / "stage-other"
        sibling.mkdir(parents=True)
        ui = self.start()
        self.pump_until(lambda: ui.title.get() == "下载更新" and "%" in ui.detail.get())
        ui.close()
        self.assertFalse(self.closed)
        gate.set()
        self.pump_until(lambda: self.closed)
        self.assertEqual(list(base.glob("stage-*")), [sibling])
        self.assertEqual(updater.current_version(self.directory), "1.0.0")
        self.ready.assert_not_called()
        self.restart.assert_not_called()

    def test_closing_after_download_before_install_discards_ready_stage(self):
        self.fake_release()
        prepared = Event()
        real_prepare = updater.prepare_update

        def stage(*args, **kwargs):
            path = real_prepare(*args, **kwargs)
            prepared.set()
            return path

        self.enterContext(patch.object(updater, "prepare_update", side_effect=stage))
        install = self.enterContext(patch.object(updater, "apply_update"))
        ui = self.start()
        self.root.update_idletasks()
        self.assertTrue(prepared.wait(5))
        ui.close()
        self.pump_until(lambda: self.closed)
        self.assertFalse(list((self.directory / "data/updates").glob("stage-*")))
        install.assert_not_called()
        self.ready.assert_not_called()

    def test_windowless_launcher_skips_network_check_only_on_updated_restart(self):
        launch = Path(ui_startup.__file__).resolve().parents[1] / "启动行商.pyw"
        with (
            patch.object(ui_startup, "ROOT", self.directory),
            patch.object(ui_startup.tk, "Tk", return_value=self.root),
            patch.object(self.root, "mainloop"),
            patch.object(updater, "check_update") as check,
            patch.object(ui_startup, "Startup") as startup,
            patch("merchant.runtime.ready_for_dashboard", return_value=True),
            patch("merchant_ui.Panel") as panel,
        ):
            with patch.object(sys, "argv", [str(launch)]):
                runpy.run_path(str(launch), run_name="__main__")
            startup.assert_called_once()
            panel.assert_not_called()
            with patch.object(sys, "argv", [str(launch), "--updated"]):
                runpy.run_path(str(launch), run_name="__main__")
            startup.assert_called_once()
            check.assert_not_called()
            panel.assert_called_once_with(self.root)
            with patch.object(ui_startup.subprocess, "Popen") as spawn:
                ui_startup.restart_updated(self.directory)
            command = spawn.call_args.args[0]
            self.assertEqual(
                [Path(command[0]).name, *command[1:]],
                ["pythonw.exe", str(self.directory / "启动行商.pyw"), "--updated"],
            )

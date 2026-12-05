"""Regression checks for first launch and update repair on Windows."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from unittest.mock import patch

from merchant import runtime


ROOT = Path(runtime.__file__).resolve().parents[1]


class RuntimeDependencies(unittest.TestCase):
    def test_windows_requirements_install_the_distribution_which_provides_pythoncom(self):
        from pip._vendor.packaging.requirements import Requirement

        requirements = [Requirement(line) for line in (ROOT / "requirements.txt").read_text("utf-8").splitlines()
                        if line.strip() and not line.lstrip().startswith("#")]
        windows = [req for req in requirements if req.name.lower() == "pywin32"]
        self.assertEqual(len(windows), 1)
        self.assertTrue(windows[0].marker.evaluate({"sys_platform": "win32"}))
        self.assertFalse(windows[0].marker.evaluate({"sys_platform": "linux"}))
        self.assertIn("312", windows[0].specifier)

    @unittest.skipUnless(sys.platform == "win32", "Windows dashboard")
    def test_missing_com_or_incomplete_cv2_invalidates_a_matching_environment(self):
        self.assertTrue(runtime.dependencies_ready(), "测试环境应先通过真实原生依赖检查")
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "environment.json"
            marker.write_text(json.dumps({
                "python": str(Path(sys.executable).with_name("pythonw.exe")),
                "requirements": runtime.signature(),
            }), encoding="utf-8")
            Path(directory, "sitecustomize.py").write_text(
                "import os, sys, types\n"
                "missing = os.environ['MERCHANT_TEST_MISSING']\n"
                "if missing == 'cvtColor':\n"
                "    sys.modules['cv2'] = types.ModuleType('cv2')\n"
                "    sys.modules['cv2'].COLOR_RGB2GRAY = 7\n"
                "else:\n"
                "    sys.modules[missing] = None\n", encoding="utf-8")
            real_popen = subprocess.Popen
            repairs = []

            def allow_probe_only(command, **kwargs):
                if isinstance(command, list) and command[-2:] == [runtime.__file__, "--check"]:
                    return real_popen(command, **kwargs)
                env = kwargs["env"]
                repairs.append((env["MERCHANT_SETUP_NEEDED"], env["MERCHANT_UPDATED"]))

            with patch.object(runtime, "MARKER", marker), patch.object(subprocess, "Popen", allow_probe_only):
                for missing in ("pythoncom", "cv2", "cvtColor"):
                    for updated in (False, True):
                        env = {"PYTHONPATH": directory, "MERCHANT_TEST_MISSING": missing}
                        with self.subTest(missing=missing, updated=updated), patch.dict(os.environ, env):
                            repairs.clear()
                            self.assertFalse(runtime.ready_for_dashboard(updated))
                            self.assertEqual(repairs, [("1", str(int(updated)))])

    @unittest.skipUnless(sys.platform == "win32", "Windows interpreter selection")
    def test_alternative_and_free_threaded_interpreters_are_declined(self):
        with patch.object(sys.implementation, "name", "pypy"):
            self.assertFalse(runtime.compatible())
        get_config_var = sysconfig.get_config_var

        def free_threaded(key):
            return 1 if key == "Py_GIL_DISABLED" else get_config_var(key)

        with patch.object(sysconfig, "get_config_var", free_threaded):
            self.assertFalse(runtime.compatible())

    def test_direct_dashboard_reaches_the_same_windowless_launcher_without_site_packages(self):
        # -S recreates a missing-dependencies interpreter. No GUI or installer
        # is allowed to start: stop at the real bootstrap's readiness check.
        probe = """
import runpy, sys
from pathlib import Path
from unittest.mock import patch
from merchant import runtime
root = Path.cwd()
execute = runpy.run_path
visited = []
def observe(path, *args, **kwargs):
    visited.append(Path(path).resolve())
    return execute(path, *args, **kwargs)
sys.argv = [str(root / 'merchant_ui.py'), '--updated']
with patch('runpy.run_path', side_effect=observe), patch.object(runtime, 'ready_for_dashboard', return_value=False) as check:
    try:
        execute(sys.argv[0], run_name='__main__')
    except SystemExit as end:
        if end.code not in (None, 0):
            raise
    check.assert_called_once_with(True)
assert root / '启动行商.pyw' in visited, visited
assert 'merchant.vision' not in sys.modules
"""
        process = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", "-c", probe],
                                 cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)

    @unittest.skipUnless(sys.platform == "win32", "Windows task worker")
    def test_worker_still_enters_its_job_without_running_the_dashboard_installer(self):
        class WorkerReached(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(sys, "argv", [str(ROOT / "merchant_ui.py"), "--worker", directory]), \
                patch.object(runtime, "ready_for_dashboard") as check, \
                patch("merchant.updater.application_session", side_effect=WorkerReached), \
                self.assertRaises(WorkerReached):
            runpy.run_path(sys.argv[0], run_name="__main__")
        check.assert_not_called()

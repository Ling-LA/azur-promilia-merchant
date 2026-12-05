"""Probe and remember the interpreter used by the windowless Windows entry."""

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "data" / "runtime"
MARKER = RUNTIME / "environment.json"


def signature():
    return hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()


def compatible():
    import struct
    import sysconfig
    import tkinter
    import venv  # noqa: F401

    return (
        (3, 10) <= sys.version_info[:2] <= (3, 14)
        and sys.implementation.name == "cpython"
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
        and struct.calcsize("P") == 8
        and tkinter.TkVersion >= 8.6
    )


def dependencies_ready():
    from pip._vendor.packaging.requirements import Requirement

    for line in (ROOT / "requirements.txt").read_text("utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        if req.marker is None or req.marker.evaluate():
            if metadata.version(req.name) not in req.specifier:
                return False
    import cv2
    import numpy  # noqa: F401
    import PIL.Image  # noqa: F401
    from maa.controller import Win32Controller  # noqa: F401
    from pycaw.pycaw import AudioUtilities  # noqa: F401
    import pythoncom  # noqa: F401
    import pywintypes  # noqa: F401
    import win32api  # noqa: F401
    import win32con  # noqa: F401
    import win32event  # noqa: F401
    import win32gui  # noqa: F401
    import win32security  # noqa: F401
    from win32com.shell import shell, shellcon  # noqa: F401

    # A partial OpenCV install can leave an importable directory without its bindings.
    pixel = numpy.zeros((1, 1, 3), dtype=numpy.uint8)
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2GRAY).shape == (1, 1)


def remember_environment():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    temp = RUNTIME / f"environment-{uuid4().hex}.tmp"
    try:
        temp.write_text(
            json.dumps(
                {
                    "requirements": signature(),
                    "python": str(Path(sys.executable).with_name("pythonw.exe")),
                }
            ),
            "utf-8",
        )
        temp.replace(MARKER)
    finally:
        temp.unlink(missing_ok=True)


def ready_for_dashboard(updated):
    try:
        record = json.loads(MARKER.read_text("utf-8"))
        interpreter = Path(record["python"])
        # Only launch this interpreter or the venv created by our installer.
        current = Path(sys.executable).with_name("pythonw.exe")
        managed = RUNTIME / "venv" / "Scripts" / "pythonw.exe"
        if (
            record["requirements"] == signature()
            and interpreter in (current, managed)
            and interpreter.is_file()
        ):
            # Test the exact interpreter before handing it the UI. A stale venv
            # on Windows can retain its launchers after its base Python was removed.
            probe = subprocess.run(
                [str(interpreter.with_name("python.exe")), __file__, "--check"],
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=60,
            )
            if probe.returncode == 0:
                if interpreter == current:
                    return True
                subprocess.Popen(
                    [
                        str(managed),
                        str(ROOT / "启动行商.pyw"),
                        *(["--updated"] if updated else []),
                    ]
                )
                return False
    except (
        OSError,
        subprocess.TimeoutExpired,
        ImportError,
        ValueError,
        TypeError,
        KeyError,
        metadata.PackageNotFoundError,
    ):
        pass
    env = {
        **os.environ,
        "MERCHANT_UPDATED": "1" if updated else "0",
        "MERCHANT_SETUP_NEEDED": "1",
        "MERCHANT_PYTHON": str(Path(sys.executable).with_name("python.exe")),
        "MERCHANT_ENTRY": str(ROOT / "启动行商.cmd"),
    }
    cmd = os.path.join(os.environ["SystemRoot"], "System32", "cmd.exe")
    subprocess.Popen(
        f'"{cmd}" /d /s /c ""%MERCHANT_ENTRY%""',
        env=env,
        cwd=ROOT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return False


def prepare(updated=False):
    """Keep the setup window responsive while Windows and pip install components."""
    import msvcrt
    from queue import Empty, SimpleQueue
    from threading import Thread
    import tkinter as tk
    from tkinter import messagebox, ttk

    RUNTIME.mkdir(parents=True, exist_ok=True)
    window = tk.Tk()
    window.title("家园行商 · 首次启动")
    window.resizable(False, False)
    frame = ttk.Frame(window, padding=20)
    frame.pack()
    status = tk.StringVar(value="正在检查运行环境…")
    ttk.Label(frame, textvariable=status, width=52, wraplength=390).pack(anchor="w")
    bar = ttk.Progressbar(frame, mode="indeterminate", length=390)
    bar.pack(pady=(14, 0))
    bar.start(18)
    events = SimpleQueue()
    log_path = RUNTIME / "setup.log"
    # Keep the lock until all child installers have exited.
    window.protocol(
        "WM_DELETE_WINDOW", lambda: status.set("正在准备环境，结束后将自动打开软件。")
    )

    def install():
        with (RUNTIME / "setup.lock").open("a+b") as lock:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError(
                    "另一个启动窗口正在准备环境，请等待它完成。"
                ) from None
            with log_path.open("w", encoding="utf-8", buffering=1) as log:

                def report(message):
                    print(message, file=log)
                    events.put(("status", message))

                def run(*command, timeout=600):
                    return subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    ).returncode

                python = Path(sys.executable).with_name("python.exe")
                report("正在检查 Python、图像识别和游戏启动组件…")
                if run(python, __file__, "--check"):
                    managed = RUNTIME / "venv" / "Scripts" / "python.exe"
                    if python != managed:
                        report("正在工具目录创建独立的 Python 环境…")
                        if run(python, "-m", "venv", RUNTIME / "venv"):
                            raise RuntimeError("创建 Python 环境失败")
                        python = managed
                    report("正在下载并安装依赖，下载详情已写入 setup.log…")
                    if run(python, "-m", "pip", "--version") and run(
                        python, "-m", "ensurepip", "--upgrade"
                    ):
                        raise RuntimeError("工具的 Python 环境无法修复 pip，请查看安装日志")
                    pip = [
                        python,
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "--only-binary=:all:",
                        "-r",
                        ROOT / "requirements.txt",
                    ]
                    if run(*pip, timeout=1800):
                        raise RuntimeError("依赖下载或安装失败，请检查网络后重试")
                    if run(python, __file__, "--check"):
                        report("正在修复无法加载的依赖…")
                        if run(*pip, "--force-reinstall", timeout=1800) or run(
                            python, __file__, "--check"
                        ):
                            raise RuntimeError("已安装的依赖未通过加载检查")
                report("正在核对 Windows 简体中文 OCR…")
                ps = (
                    Path(os.environ["SystemRoot"])
                    / "System32/WindowsPowerShell/v1.0/powershell.exe"
                )
                probe = [
                    ps,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "RemoteSigned",
                    "-File",
                    ROOT / "merchant" / "winocr.ps1",
                    "-CheckLanguage",
                ]
                if run(*probe):
                    report("正在安装 Windows 简体中文 OCR，请确认系统权限提示…")
                    # The elevated child runs only the fixed Windows capability operation.
                    script = (
                        "$ErrorActionPreference='Stop'; "
                        "$p=Start-Process dism.exe -ArgumentList "
                        "'/Online /Add-Capability /CapabilityName:Language.OCR~~~zh-CN~0.0.1.0' "
                        "-Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode"
                    )
                    if run(ps, "-NoProfile", "-Command", script, timeout=1800) not in (
                        0,
                        3010,
                    ) or run(*probe):
                        raise RuntimeError(
                            "简体中文 OCR 尚未就绪，请检查 Windows 更新或重启后重试"
                        )
                if run(python, __file__, "--remember"):
                    raise RuntimeError("保存运行环境失败")
                report("环境已就绪，正在打开家园行商…")
                subprocess.Popen(
                    [
                        str(python.with_name("pythonw.exe")),
                        str(ROOT / "启动行商.pyw"),
                        *(["--updated"] if updated else []),
                    ],
                    cwd=ROOT,
                )

    def worker():
        try:
            install()
        except Exception as error:
            events.put(("error", str(error)))
        else:
            events.put(("done", ""))

    def poll():
        try:
            while True:
                kind, text = events.get_nowait()
                if kind == "status":
                    status.set(text)
                    continue
                if kind == "error":
                    messagebox.showerror(
                        "环境准备未完成",
                        f"{text}\n\n安装日志：{log_path}",
                        parent=window,
                    )
                window.destroy()
                return
        except Empty:
            window.after(100, poll)

    Thread(target=worker, daemon=True).start()
    window.after(100, poll)
    window.mainloop()


if __name__ == "__main__":
    if sys.argv[1:] == ["--compatible"]:
        sys.exit(0 if compatible() else 1)
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if compatible() and dependencies_ready() else 1)
    if sys.argv[1:] == ["--remember"]:
        remember_environment()
    else:
        sys.exit(2)

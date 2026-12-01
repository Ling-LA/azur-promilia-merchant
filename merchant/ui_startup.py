"""Check for a release once, before creating the task dashboard."""

from contextlib import ExitStack
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import subprocess
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox, ttk

from . import updater

ROOT = Path(__file__).resolve().parents[1]


def recovery_pending(directory):
    return os.path.lexists(Path(directory) / "data" / "updates" / "transaction.json")


def restart_updated(root):
    python = Path(sys.executable).with_name("pythonw.exe")
    subprocess.Popen([str(python), str(root / "启动行商.pyw"), "--updated"], cwd=root)


class Startup:
    def __init__(self, root, directory, ready, *, restart=restart_updated):
        self.root, self.directory, self.ready = root, directory, ready
        self.restart = restart
        self.events = SimpleQueue()
        self.cancelled = Event()
        self.checking = False
        self.installing = False
        self.version = updater.current_version(directory)
        self.title = tk.StringVar(root, "正在检查新版")
        self.detail = tk.StringVar(root, "正在连接 GitHub Releases…")
        self.version_line = tk.StringVar(root, f"当前版本  {self.version}")
        root.title("家园行商 · 软件更新")
        width, height = 424, 190
        x = max(0, (root.winfo_screenwidth() - width) // 2)
        y = max(0, (root.winfo_screenheight() - height) // 2)
        root.geometry(f"{width}x{height}+{x}+{y}")
        root.resizable(False, False)
        self.box = tk.Frame(root, bg="#192F48", padx=25, pady=17)
        self.box.pack(fill="both", expand=True)
        for var, size, color in (
            (self.version_line, 10, "#F3D395"),
            (self.title, 18, "white"),
        ):
            tk.Label(
                self.box,
                textvariable=var,
                anchor="w",
                bg="#192F48",
                fg=color,
                font=("Microsoft YaHei UI", size),
            ).pack(fill="x")
        self.bar = ttk.Progressbar(self.box, mode="indeterminate", length=360)
        self.bar.pack(fill="x", pady=(13, 5))
        tk.Label(
            self.box,
            textvariable=self.detail,
            anchor="nw",
            justify="left",
            wraplength=370,
            bg="#192F48",
            fg="#C8D9E9",
            font=("Microsoft YaHei UI", 10),
        ).pack(fill="x")
        self.bar.start(16)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after_idle(self.begin)

    def begin(self):
        self.checking = True
        Thread(target=self.check, daemon=True).start()
        self.root.after(40, self.poll)

    def progress(self, stage, done, total):
        if self.cancelled.is_set():
            raise InterruptedError("已取消下载")
        self.events.put(("progress", (stage, done, total)))

    def check(self):
        try:
            release = updater.check_update(self.directory)
            if self.cancelled.is_set():
                self.events.put(("cancelled", None))
            elif release is None:
                self.events.put(("current", None))
            else:
                self.events.put(("release", release.version))
                stage = updater.prepare_update(
                    self.directory, release, progress=self.progress
                )
                self.events.put(("prepared", stage))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def install(self, stage):
        try:
            updater.apply_update(self.directory, stage, progress=self.progress)
            self.events.put(("installed", None))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def close(self):
        if self.installing:
            self.detail.set("正在替换程序文件，安装结束后将自动打开管理界面。")
            return
        self.cancelled.set()
        self.bar.stop()
        if self.checking:
            self.title.set("正在取消更新")
            self.detail.set("正在结束下载并清理本次暂存文件…")
        else:
            self.root.destroy()

    def show_progress(self, stage, done, total):
        self.title.set(stage)
        if total <= 0:
            self.detail.set("正在读取更新包…")
            return
        self.bar.stop()
        self.bar.configure(mode="determinate", maximum=total, value=done)
        if "下载" in stage:
            count = f"{done / 1048576:.1f} / {total / 1048576:.1f} MB"
        else:
            count = f"{done} / {total} 个文件"
        self.detail.set(f"{min(100, 100 * done // total)}%    {count}")

    def open_panel(self, notice=""):
        self.bar.stop()
        self.box.destroy()
        self.root.resizable(True, True)
        self.ready(notice)

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind in {"current", "prepared", "cancelled", "error"}:
                self.checking = False
            if self.cancelled.is_set():
                if self.checking:
                    continue
                if kind == "prepared":
                    try:
                        shutil.rmtree(
                            updater._stage(Path(self.directory).resolve(), value)
                        )
                    except (OSError, updater.UpdateError) as exc:
                        self.bar.stop()
                        self.title.set("更新已取消")
                        self.detail.set(f"临时文件未清理：{exc}")
                        return
                self.root.destroy()
                return
            if kind == "current":
                self.open_panel()
                return
            if kind == "release":
                self.version_line.set(f"版本更新   {self.version}   →   {value}")
                self.title.set("正在下载更新")
            elif kind == "progress":
                self.show_progress(*value)
            elif kind == "prepared":
                self.title.set("正在安装新版")
                self.detail.set("下载校验完成，准备替换程序文件。")
                self.installing = True
                Thread(target=self.install, args=(value,), daemon=True).start()
            elif kind == "installed":
                self.title.set("安装完成")
                self.detail.set("正在打开新版家园行商…")
                self.root.after(300, self.finish_install)
                return
            elif kind == "error":
                self.installing = False
                self.bar.stop()
                self.title.set("本次更新未完成")
                self.detail.set(value)
                if recovery_pending(self.directory):
                    self.title.set("程序文件尚待恢复")
                    self.detail.set(f"{value}\n请关闭窗口，重新启动以继续恢复。")
                    return
                self.root.after(1400, lambda reason=value: self.open_panel(reason))
                return
        self.root.after(45, self.poll)

    def finish_install(self):
        self.bar.stop()
        try:
            self.restart(self.directory)
        except OSError as exc:
            messagebox.showerror(
                "新版已安装", f"请重新双击「启动行商.pyw」。\n{exc}", parent=self.root
            )
        self.root.destroy()


def launch_dashboard(*, updated=False):
    root = tk.Tk()
    with ExitStack() as sessions:

        def ready(notice=""):
            try:
                sessions.enter_context(updater.application_session(ROOT))
                if recovery_pending(ROOT):
                    raise updater.UpdateError(
                        "程序文件尚待恢复，请关闭窗口并重新启动。"
                    )
                from merchant_ui import Panel

                panel = Panel(root)
                version = updater.current_version(ROOT)
                panel.release_status.set(
                    f"v{version} · {('更新未完成' if notice else '已就绪')}"
                )
                if notice:
                    panel.release_label.configure(cursor="hand2")
                    panel.release_label.bind(
                        "<Button-1>",
                        lambda _: messagebox.showinfo("启动更新", notice, parent=root),
                    )
            except Exception as exc:
                messagebox.showerror("无法打开管理界面", str(exc), parent=root)
                root.destroy()

        if updated:
            ready()
        else:
            Startup(root, ROOT, ready)
        root.mainloop()

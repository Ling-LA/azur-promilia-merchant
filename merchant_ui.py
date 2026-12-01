"""Native Windows dashboard and elevated task worker."""

import contextlib
import ctypes
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from threading import Thread
import time
import tkinter as tk
from tkinter import messagebox
from uuid import uuid4

from merchant.strategy import policy
from merchant.ui_activity import (
    ActivityState,
    LogTail,
    find_active_job,
    job_is_active,
    worker_presence,
)
from merchant.ui_dashboard import COMMANDS, Dashboard
from merchant.vision import ROOT


SETTINGS = ROOT / "policy.json"


def worker(folder):
    os.environ["MERCHANT_STOP_FILE"] = str(folder / "stop")
    with (
        worker_presence(folder),
        (folder / "log.txt").open("w", encoding="utf-8", buffering=1) as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            from merchant_tool import main

            args = json.loads((folder / "args.json").read_text(encoding="utf-8"))
            main(args)
            print("任务完成")
        except Exception as err:
            print(f"任务停止 · {err}")
            return 1
    return 0


def task_arguments(command, cfg, *, slot, need, count):
    args = [command]
    if command == "produce":
        slot, need, count = int(slot), int(need), int(count)
        if not 1 <= slot <= 16 or not 1 <= need <= 2 or count < 1:
            raise ValueError("订单卡位应为 1–16，材料序号应为 1–2，目标数量至少为 1")
        args += ["--slot", str(slot), "--need", str(need), "--count", str(count)]
    if command in {"gather", "approach"}:
        items = [
            s.strip()
            for s in cfg["gather_targets"].replace("，", ",").split(",")
            if s.strip()
        ]
        if not items:
            raise ValueError("请输入要追踪的材料")
        args.append(items[0])
        if not cfg["gather_flight"]:
            args.append("--walk")
        if command == "gather":
            args += ["--count", str(cfg["gather_nodes"])]
            for item in items[1:]:
                args += ["--next", item]
    if command == "sell" and cfg["sale_only"]:
        args += ["--only", cfg["sale_only"]]
    return args


def spawn_worker(folder, *, elevated):
    argv = [sys.executable, str(Path(__file__).resolve()), "--worker", str(folder)]
    if not elevated or ctypes.windll.shell32.IsUserAnAdmin():
        return subprocess.Popen(argv, creationflags=subprocess.CREATE_NO_WINDOW)
    env = dict(
        os.environ,
        MERCHANT_EXE=argv[0],
        MERCHANT_ARGS=subprocess.list2cmdline(argv[1:]),
    )
    script = (
        "$ErrorActionPreference='Stop'; $p=Start-Process -FilePath $env:MERCHANT_EXE "
        "-ArgumentList $env:MERCHANT_ARGS -Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode"
    )
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-Command", script],
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


class Panel(Dashboard):
    def __init__(self, root, *, jobs_dir=None, discover=True):
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else ROOT / "data/jobs"
        self.proc = self.folder = self.tail = None
        self.started = None
        self.activity = ActivityState()
        self.discovery = discover
        self.lookup = False
        self.responses = SimpleQueue()
        self.next_lookup = 0.0
        self.rescan_after = 0.0
        self.last_jobs_stamp = None
        self.last_elapsed = -1
        self.external_done = False
        self.loading_history = False
        self.stopping = False
        self.timer = None
        super().__init__(root, policy())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>", self.on_destroy, add="+")
        self.timer = root.after(160, self.tick)

    def snapshot(self):
        cfg = policy()
        try:
            cfg.update({key: int(v.get()) for key, v in self.vars.items()})
            cfg["gather_nodes"] = int(self.count.get())
        except ValueError:
            raise ValueError("奖励、次数、数量及收入门槛需填写整数") from None
        cfg.update({k: v.get() for k, v in self.switches.items()})
        cfg["daily_dispatch"] = (
            cfg["daily_labor_dispatch"] or cfg["daily_ranch_dispatch"]
        )
        cfg.update(
            gather_targets=self.targets.get().strip(),
            food_recipe=self.food.get().strip(),
            gather_flight=self.flight.get(),
            sale_only=self.only.get().strip(),
            ui_minimize_on_start=self.minimize.get(),
        )
        if not 1 <= cfg["gather_nodes"] <= 100:
            raise ValueError("采集点数应为 1 到 100")
        return policy(cfg)

    def persist(self, cfg):
        path = SETTINGS.with_suffix(f".{uuid4().hex}.tmp")
        path.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        path.replace(SETTINGS)
        self.status.set("设置已保存")

    def save(self):
        try:
            self.persist(self.snapshot())
        except (ValueError, OSError) as err:
            messagebox.showerror("无法保存设置", str(err), parent=self.root)

    def start(self, command):
        if self.busy:
            return
        try:
            cfg = self.snapshot()
            args = task_arguments(
                command,
                cfg,
                slot=self.slot.get(),
                need=self.need.get(),
                count=self.batch.get(),
            )
            self.persist(cfg)
            folder = self.jobs_dir / uuid4().hex
            folder.mkdir(parents=True)
            (folder / "args.json").write_text(
                json.dumps(args, ensure_ascii=False), encoding="utf-8"
            )
            process = spawn_worker(folder, elevated=command != "pending")
            self.bind_job(folder, args, process)
            if self.minimize.get() and command != "pending":
                self.root.iconify()
        except (ValueError, OSError) as err:
            messagebox.showerror("无法启动任务", str(err), parent=self.root)

    def bind_job(self, folder, args, process=None):
        self.folder, self.proc = folder, process
        self.tail = LogTail(folder / "log.txt", recent=process is None)
        self.loading_history = process is None
        self.activity = ActivityState()
        self.last_elapsed = -1
        elapsed = 0
        if process is None:
            try:
                elapsed = max(0, time.time() - (folder / "args.json").stat().st_mtime)
            except OSError:
                pass
        self.started = time.monotonic() - elapsed
        self.show_elapsed(int(elapsed))
        self.stopping = self.external_done = False
        name = COMMANDS.get(args[0], args[0])
        if args[0] in {"gather", "approach"} and len(args) > 1:
            name += " · " + args[1]
        self.task_name.set(name)
        self.stage.set("正在读取记录" if process is None else "正在启动")
        self.badge.set("运行中")
        self.next_check.set("—")
        self.task_detail.set("")
        self.progress_line.grid_remove()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.refresh_log_placeholder()
        self.log_file.configure(
            state="normal" if (folder / "log.txt").is_file() else "disabled"
        )
        self.set_busy(True)
        self.next_lookup = time.monotonic() + 3

    def open_log(self):
        if self.folder is None:
            return
        try:
            os.startfile(self.folder / "log.txt")
        except OSError as err:
            messagebox.showerror("无法打开日志", str(err), parent=self.root)

    def poll_log(self, *, final=False):
        entries = self.tail.read(final=final)
        if entries:
            self.log_file.configure(state="normal")
            was_at_end = self.log.yview()[1] >= 0.9999
            self.log.configure(state="normal")
            segments = []
            for entry in entries:
                self.activity.feed(entry)
                stamp = (
                    "历史记录"
                    if self.loading_history and entry.observed
                    else entry.time
                )
                group = "attention" if entry.tag in {"warning", "error"} else "routine"
                segments.extend(
                    (
                        stamp + "   ",
                        ("time", group),
                        entry.text + "\n",
                        (entry.tag, group),
                    )
                )
            self.log.insert("end", *segments)
            lines = int(self.log.index("end-1c").split(".")[0])
            if lines > 2200:
                self.log.delete("1.0", f"{lines - 2000 + 1}.0")
            self.log.configure(state="disabled")
            self.refresh_log_placeholder()
            if was_at_end:
                self.follow_latest()
            self.stage.set(self.activity.phase)
            if not self.stopping:
                self.badge.set(
                    "等待中"
                    if self.activity.phase.startswith("等待")
                    and self.activity.phase != "等待运行记录"
                    else "运行中"
                )
            self.next_check.set(self.activity.next_check or "—")
            detail = self.activity.display_detail
            if detail and detail != self.activity.next_check:
                self.task_detail.set(
                    detail if len(detail) <= 110 else detail[:109] + "…"
                )
                self.progress_line.grid()
            else:
                self.task_detail.set("")
                self.progress_line.grid_remove()
        if self.tail.at_eof:
            self.loading_history = False

    def check_worker(self):
        if self.lookup or not self.discovery:
            return
        checking = self.folder if self.busy and self.proc is None else None
        if self.busy and checking is None:
            return
        now = time.monotonic()
        if now < self.next_lookup:
            return
        self.next_lookup = now + (3 if checking else 8)
        if checking is None:
            try:
                stamp = self.jobs_dir.stat().st_mtime_ns
            except OSError:
                stamp = 0
            if self.last_jobs_stamp == stamp and now < self.rescan_after:
                return
            self.last_jobs_stamp = stamp
            self.rescan_after = now + 60
        self.lookup = True

        def probe():
            try:
                result = (
                    job_is_active(checking)
                    if checking
                    else find_active_job(self.jobs_dir)
                )
            except OSError:
                result = None
            self.responses.put((checking, result))

        Thread(target=probe, daemon=True).start()

    def sync_workers(self):
        try:
            checking, result = self.responses.get_nowait()
        except Empty:
            return
        self.lookup = False
        if checking is not None:
            if (
                checking == self.folder
                and self.busy
                and self.proc is None
                and result is False
            ):
                self.external_done = True
        elif result is not None and not self.busy:
            try:
                args = json.loads(
                    (result / "args.json").read_text(encoding="utf-8-sig")
                )
                if (
                    isinstance(args, list)
                    and args
                    and all(isinstance(a, str) for a in args)
                ):
                    self.bind_job(result, args)
            except (OSError, ValueError):
                pass

    def show_elapsed(self, seconds):
        if self.last_elapsed != seconds:
            self.last_elapsed = seconds
            self.elapsed.set(
                f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
            )

    def poll(self):
        self.sync_workers()
        if self.busy:
            code = self.proc.poll() if self.proc is not None else None
            done = code is not None or self.external_done
            try:
                self.poll_log(final=done)
            except OSError as err:
                self.stage.set(f"暂时无法读取日志 · {err.strerror or err}")
            elapsed = max(0, int(time.monotonic() - self.started))
            self.show_elapsed(elapsed)
            if done and self.tail.at_eof:
                stopped = (
                    self.stopping
                    or self.activity.phase == "已停止"
                    or code not in (0, None)
                )
                if stopped:
                    result = "已停止"
                else:
                    result = (
                        "已完成"
                        if code == 0 or self.activity.phase == "已完成"
                        else "已结束"
                    )
                self.stage.set(result)
                self.badge.set(result)
                self.next_check.set("—")
                if self.activity.phase not in {"已停止", "已完成"}:
                    self.task_detail.set(
                        f"工作进程已退出（退出码 {code}）。"
                        if code is not None
                        else "工作进程已结束。"
                    )
                    self.progress_line.grid()
                owned = self.proc is not None
                self.proc = None
                self.set_busy(False)
                if owned and self.minimize.get() and self.root.state() == "iconic":
                    self.root.deiconify()
        self.check_worker()

    def tick(self):
        self.timer = None
        try:
            self.show_date()
            self.poll()
        finally:
            if self.root.winfo_exists():
                self.timer = self.root.after(350 if self.busy else 850, self.tick)

    def cancel(self):
        if self.busy and self.folder and not self.stopping:
            try:
                (self.folder / "stop").touch()
            except OSError as err:
                messagebox.showerror("无法停止任务", str(err), parent=self.root)
                return
            self.stopping = True
            self.badge.set("正在停止")
            self.stop.configure(state="disabled")

    def on_destroy(self, event):
        if event.widget is self.root and self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def close(self):
        if self.proc is not None:
            self.cancel()
        self.root.destroy()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(worker(Path(sys.argv[2])))
    root = tk.Tk()
    Panel(root)
    root.mainloop()

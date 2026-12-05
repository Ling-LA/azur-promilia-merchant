"""Native Windows dashboard and elevated task worker."""

import sys

if __name__ == "__main__" and sys.argv[1:2] != ["--worker"]:
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).with_name("启动行商.pyw")), run_name="__main__")
    raise SystemExit(0)

import contextlib
import ctypes
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from datetime import datetime
import subprocess
from threading import Thread
import time
import tkinter as tk
from tkinter import messagebox
from uuid import uuid4

from merchant.features import BACKGROUND_AVAILABLE, BACKGROUND_DISABLED
from merchant.strategy import policy, saved_settings
from merchant.panel_background import PanelBackground
from merchant.task_events import record_steps, step
from merchant.ui_activity import (
    ActivityState,
    LogTail,
    find_active_job,
    job_is_active,
    worker_presence,
)
from merchant.ui_dashboard import COMMANDS, Dashboard
from merchant.ui_log import LogPresenter
from merchant.ui_materials import split_names
from merchant.vision import ROOT


SETTINGS = ROOT / "policy.json"


@contextlib.contextmanager
def settings_write_lock():
    path = SETTINGS.parent / "data" / "settings.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Closing the descriptor releases the independent settings lock.
        yield


def worker(folder):
    from merchant.updater import application_session

    os.environ["MERCHANT_STOP_FILE"] = str(folder / "stop")
    background_job = (
        (folder / "panel-background").is_file()
        or os.environ.get("MERCHANT_PANEL_PRESENTATION") == "1"
    )
    if BACKGROUND_AVAILABLE and background_job:
        os.environ["MERCHANT_PANEL_PRESENTATION"] = "1"
    else:
        os.environ.pop("MERCHANT_PANEL_PRESENTATION", None)
    with (
        application_session(ROOT),
        worker_presence(folder),
        (folder / "log.txt").open("w", encoding="utf-8", buffering=1) as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
        record_steps(log),
    ):
        try:
            if background_job and not BACKGROUND_AVAILABLE:
                raise ValueError(BACKGROUND_DISABLED)
            args = json.loads((folder / "args.json").read_text(encoding="utf-8"))
            step("启动任务", COMMANDS.get(args[0], args[0]))
            from merchant_tool import main

            try:
                snapshot = (folder / "policy.json").read_text(encoding="utf-8")
            except FileNotFoundError:
                main(args)
            else:
                cfg = json.loads(snapshot)
                if not isinstance(cfg, dict):
                    raise ValueError("任务策略快照应为对象")
                if cfg.get("background_run") and not BACKGROUND_AVAILABLE:
                    raise ValueError(BACKGROUND_DISABLED)
                main(args, cfg=cfg)
            print(f"[{datetime.now():%H:%M:%S}] 任务完成", flush=True)
        except Exception as err:
            print(f"[{datetime.now():%H:%M:%S}] 任务停止 · {err}", flush=True)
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
        items = split_names(cfg["gather_targets"])
        if not items:
            raise ValueError("请先勾选要追踪的材料")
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
    def choose_game_entry(self):
        from merchant.game_launch import choose_entry
        try:
            path = choose_entry(self.root.winfo_id())
        except OSError as error:
            self.status.set(str(error))
            return
        if not path:
            return
        if path.suffix.lower() != ".lnk" and path.name.lower() not in {"azurpromilia.exe", "launcher.exe"}:
            messagebox.showerror("游戏启动入口", "请选择游戏快捷方式、AzurPromilia.exe 或 launcher.exe。", parent=self.root)
            return
        try:
            with settings_write_lock():
                cfg = self.read_settings()
                if path.name.lower() == "azurpromilia.exe":
                    cfg["game_client"] = str(path)
                else:
                    cfg["game_entry"] = str(path)
                    cfg.pop("game_client", None)
                self.persist(cfg)
        except (OSError, ValueError) as error:
            self.status.set(f"启动入口保存失败 · {error}")
            return
        self.status.set(f"启动入口已保存 · {path.name}")
        return path

    def launch_game(self):
        from merchant.game_launch import configured_entry, game_open
        from merchant.game_login import launch_from_panel

        if game_open():
            self.status.set("游戏窗口已打开")
            return
        cfg = self.read_settings()
        entry = configured_entry(cfg)
        if not entry:
            if not self.choose_game_entry():
                return
            cfg = self.read_settings()
            entry = configured_entry(cfg)
            if not entry:
                self.status.set("未找到已保存的游戏启动入口")
                return
        self.launch_button.configure(state="disabled")
        messages = SimpleQueue()

        def run():
            try:
                result = launch_from_panel(entry, cfg, lambda msg: messages.put((False, msg)))
            except Exception as error:
                result = f"启动游戏未完成 · {error}"
            messages.put((True, result))

        def update():
            while not messages.empty():
                done, msg = messages.get_nowait()
                self.status.set(msg)
                if done:
                    self.launch_button.configure(state="normal")
                    return
            self.root.after(150, update)

        Thread(target=run, daemon=True).start()
        update()

    def __init__(self, root, *, jobs_dir=None, discover=True):
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else ROOT / "data/jobs"
        self.proc = self.folder = self.tail = None
        self.minimized_for_task = False
        self.started = None
        self.activity = ActivityState()
        self.presenter = LogPresenter(self.activity)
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
        self.save_timer = None
        self.dirty = set()
        self.syncing_settings = False
        self.background_owner = PanelBackground()
        self.syncing_background = False
        self.resume_in_background = None
        self.active_command = None
        super().__init__(root, self.read_settings())
        self.background_switch.trace_add("write", self.toggle_background)
        root.bind("<FocusIn>", self.on_settings_focus, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>", self.on_destroy, add="+")
        self.timer = root.after(160, self.tick)

    @staticmethod
    def read_settings():
        cfg = policy(saved_settings(SETTINGS))
        return {
            "gather_targets": "月麻",
            "gather_nodes": 1,
            "sale_only": "",
            "food_recipe": "" if cfg["food_auto_select"] else "惊奇爆谷",
            "ui_produce_slot": 1,
            "ui_produce_need": 1,
            "ui_produce_count": 1,
            **cfg,
        }

    def sync_settings(self, cfg):
        self.syncing_settings = True
        try:
            for key, var in self.settings_vars.items():
                if key not in self.dirty:
                    value = (
                        cfg[key] if isinstance(var, tk.BooleanVar) else str(cfg[key])
                    )
                    if var.get() != value:
                        var.set(value)
        finally:
            self.syncing_settings = False
        self.update_options()

    def on_settings_focus(self, event):
        if event.widget is self.root:
            try:
                self.sync_settings(self.read_settings())
            except (ValueError, OSError) as err:
                self.status.set(f"设置读取失败 · {err}")

    def setting_value(self, key):
        value = self.settings_vars[key].get()
        if key in self.vars or key in {
            "gather_nodes",
            "ui_produce_slot",
            "ui_produce_need",
            "ui_produce_count",
        }:
            try:
                value = int(value)
            except ValueError:
                raise ValueError("数量与门槛需填写整数") from None
        if key == "gather_nodes" and not 1 <= value <= 100:
            raise ValueError("采集点数应为 1 到 100")
        if key == "ui_produce_slot" and not 1 <= value <= 16:
            raise ValueError("订单卡位应为 1 到 16")
        if key == "ui_produce_need" and not 1 <= value <= 2:
            raise ValueError("材料序号应为 1 或 2")
        if key == "ui_produce_count" and value < 1:
            raise ValueError("制作数量至少为 1")
        # This entry saves on every edit. Keep spaces while the user types a name.
        if key == "sale_only":
            return value
        return value.strip() if isinstance(value, str) else value

    def updated_settings(self, cfg, keys):
        cfg = dict(cfg)
        cfg.update((key, self.setting_value(key)) for key in keys)
        cfg["daily_dispatch"] = (
            cfg["daily_labor_dispatch"] or cfg["daily_ranch_dispatch"]
        )
        return policy(cfg)

    def persist(self, cfg):
        path = SETTINGS.with_suffix(f".{uuid4().hex}.tmp")
        try:
            path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            path.replace(SETTINGS)
        finally:
            path.unlink(missing_ok=True)

    def cancel_save_timer(self):
        if self.save_timer is not None:
            self.root.after_cancel(self.save_timer)
            self.save_timer = None

    def changed(self, key):
        if self.syncing_settings:
            return
        self.dirty.add(key)
        self.update_options()
        self.cancel_save_timer()
        self.status.set("等待自动保存…")
        if isinstance(self.settings_vars[key], tk.BooleanVar) or key in {
            "gather_targets",
            "food_recipe",
            "sale_only",
        }:
            self.save()
        else:
            self.save_timer = self.root.after(450, self.save)

    def save(self):
        self.cancel_save_timer()
        if not self.dirty:
            return
        try:
            with settings_write_lock():
                cfg = self.read_settings()
                saved = set()
                error = None
                for key in self.settings_vars:
                    if key not in self.dirty or key in saved:
                        continue
                    keys = {key}
                    if key in {"food_auto_select", "food_recipe"}:
                        keys = {"food_auto_select", "food_recipe"} & self.dirty
                    try:
                        cfg = self.updated_settings(cfg, keys)
                    except ValueError as exc:
                        error = exc
                    else:
                        saved.update(keys)
                if saved:
                    self.persist(cfg)
                    self.dirty.difference_update(saved)
            self.sync_settings(cfg)
            self.status.set(f"未保存 · {error}" if self.dirty else "设置已自动保存")
        except (ValueError, OSError) as err:
            self.status.set(f"自动保存失败 · {err}")

    def toggle_background(self, *_):
        if self.syncing_background:
            return
        if not BACKGROUND_AVAILABLE:
            self.show_background(False, "已禁用", BACKGROUND_DISABLED)
            return
        from merchant.window import user32

        if self.background_switch.get():
            if self.background_owner.status.phase == "stopping":
                self.refresh_background()
                return
            if not self.background_run.get():
                self.background_run.set(True)
            if "background_run" in self.dirty:
                self.show_background(False, "开启后台", "后台设置保存失败，请重试。")
                return
            panel_hwnd = user32.GetAncestor(self.root.winfo_id(), 2)
            self.background_owner.enable(panel_hwnd)
        else:
            self.resume_in_background = None
            self.background_owner.disable()
            if self.background_run.get():
                self.background_run.set(False)
        self.refresh_background()

    def show_background(self, enabled, action, message):
        if self.background_switch.get() != enabled:
            self.syncing_background = True
            try:
                self.background_switch.set(enabled)
            finally:
                self.syncing_background = False
        if self.background_action.get() != action:
            self.background_action.set(action)
        if self.background_note.get() != message:
            self.background_note.set(message)

    def refresh_background(self):
        if not BACKGROUND_AVAILABLE:
            return self.background_owner.status
        if self.background_owner.wanted and not self.background_run.get():
            self.resume_in_background = None
            self.background_owner.disable()
        if (self.background_owner.wanted and self.busy and self.proc is not None and not self.stopping
                and self.background_owner.status.phase in {"waiting", "starting"}
                and self.active_command != "pending" and self.folder
                and not (self.folder / "panel-background").exists()):
            # Only hand off a worker launched by this panel. Its normal stop
            # path releases held input. Never replay a finite write.
            self.cancel()
            if not self.stopping:
                self.background_owner.disable()
                self.background_run.set(False)
                self.show_background(False, "开启后台", "当前任务尚未释放输入，请重试。")
                return self.background_owner.status
            if self.active_command in {"scan", "watch"}:
                self.resume_in_background = self.active_command
        was_wanted = self.background_owner.wanted
        status = self.background_owner.poll(task_active=self.busy, external=self.busy and self.proc is None)
        if status.phase == "error":
            self.resume_in_background = None
            if was_wanted and self.background_run.get():
                self.background_run.set(False)
        action = {"waiting":"取消开启", "starting":"取消开启", "ready":"关闭后台", "stopping":"正在恢复"}.get(status.phase, "开启后台")
        self.show_background(self.background_owner.wanted, action, status.message or
                             "开启后立即收起游戏并静音。任务之间保持收起，关闭后台即可恢复。")
        return status

    def start(self, command):
        if self.busy:
            return
        try:
            with settings_write_lock():
                cfg = self.read_settings()
                self.sync_settings(cfg)
                cfg = self.updated_settings(cfg, self.settings_vars)
                args = task_arguments(
                    command,
                    cfg,
                    slot=self.slot.get(),
                    need=self.need.get(),
                    count=self.batch.get(),
                )
                self.persist(cfg)
            self.cancel_save_timer()
            self.dirty.clear()
            self.status.set("设置已自动保存")
            if command != "pending":
                state = self.refresh_background()
                if cfg.get("background_run") and state.phase != "ready":
                    self.select_page("background")
                    if state.phase == "off":
                        self.background_note.set("请先点击「开启后台」。游戏收起后即可启动后台任务。")
                    return
                if state.phase == "stopping":
                    return
            folder = self.jobs_dir / uuid4().hex
            folder.mkdir(parents=True)
            if command != "pending" and cfg.get("background_run"):
                (folder / "panel-background").touch()
            (folder / "args.json").write_text(
                json.dumps(args, ensure_ascii=False), encoding="utf-8"
            )
            (folder / "policy.json").write_text(
                json.dumps(cfg, ensure_ascii=False), encoding="utf-8"
            )
            process = spawn_worker(folder, elevated=command != "pending")
            self.bind_job(folder, args, process)
            if command != "pending" and cfg.get("background_run"):
                self.select_page("background")
            if self.minimize.get() and command != "pending" and not cfg.get("background_run"):
                self.root.iconify()
                self.minimized_for_task = True
        except (ValueError, OSError) as err:
            messagebox.showerror("无法启动任务", str(err), parent=self.root)

    def bind_job(self, folder, args, process=None):
        self.folder, self.proc = folder, process
        self.active_command = args[0]
        self.minimized_soak = args[0] == "minimized-soak"
        self.elapsed_title.set("连续驻留" if self.minimized_soak else "运行时长")
        self.check_title.set("最近采样" if self.minimized_soak else "下次检查")
        self.tail = LogTail(folder / "log.txt", recent=process is None)
        self.loading_history = process is None
        self.activity = ActivityState()
        self.presenter = LogPresenter(self.activity, command=args[0])
        self.last_elapsed = -1
        elapsed = 0
        if process is None and not self.minimized_soak:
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
        if self.minimized_soak:
            self.show_minimized_soak(finished=False)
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
            self.log.configure(state="normal")
            segments = []
            for entry in entries:
                for row in self.presenter.feed(entry):
                    stamp = (
                        "历史记录"
                        if self.loading_history and row.observed
                        else row.time
                    )
                    group = (
                        "attention" if row.tag in {"warning", "error"} else "routine"
                    )
                    detail = f" · {row.detail}" if row.detail else ""
                    segments.extend(
                        (
                            stamp + "   ",
                            ("time", group),
                            f"【{row.state}】",
                            (row.tag, group),
                            f"{row.action}{detail}\n",
                            (row.tag, group),
                        )
                    )
            if segments:
                self.log.insert("end", *segments)
            lines = int(self.log.index("end-1c").split(".")[0])
            if lines > 2200:
                self.log.delete("1.0", f"{lines - 2000 + 1}.0")
            self.log.configure(state="disabled")
            self.refresh_log_placeholder()
            if segments:
                self.follow_latest()
            self.stage.set(self.activity.phase)
            if not self.stopping:
                if self.activity.phase in {"已停止", "已失败", "已完成"}:
                    self.badge.set(self.activity.phase)
                elif self.activity.phase != "等待运行记录" and (
                    self.presenter.state == "等待"
                    or self.activity.phase.startswith("等待")
                ):
                    self.badge.set("等待中")
                else:
                    self.badge.set("运行中")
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

    def show_minimized_soak(self, *, finished):
        try:
            sample = json.loads((self.folder / "status.json").read_text(encoding="utf-8-sig"))
            if not isinstance(sample, dict):
                raise ValueError("invalid status")
            sampled_at = datetime.fromisoformat(sample["updated_at"])
            stale = time.time() - sampled_at.timestamp() > 45
            phase = sample["phase"]
            if not isinstance(phase, str):
                raise ValueError("invalid phase")
            duration = sample["current_s"]
            if type(duration) not in (float, int) or duration < 0 or not math.isfinite(duration):
                raise ValueError("invalid duration")
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            self.last_elapsed = -1
            self.elapsed.set("—")
            self.next_check.set("—")
            self.stage.set("缺少观测记录" if finished else "等待观测记录")
            self.badge.set("已结束" if finished else "等待中")
            if self.stopping and not finished:
                self.badge.set("正在停止")
            self.task_detail.set("尚无可读的窗口、静音及业务观测结果。")
        else:
            self.show_elapsed(int(duration))
            self.next_check.set(sampled_at.strftime("%H:%M:%S"))
            if phase == "completed":
                stage, badge = "驻留观测完成", "已完成"
            elif phase in {"stopped", "failed"}:
                stage = badge = "已停止" if phase == "stopped" else "已失败"
            elif finished:
                stage, badge = "观测进程已结束", "已结束"
            elif self.stopping:
                stage = badge = "正在停止"
            elif stale:
                stage, badge = "等待新采样", "等待中"
            elif phase == "running" and duration > 0:
                stage, badge = "监测最小化窗口", "运行中"
            else:
                stage, badge = "等待驻留条件", "等待中"
            self.stage.set(stage)
            self.badge.set(badge)
            window = "窗口状态未知"
            if isinstance(sample.get("game_minimized"), bool):
                window = "已最小化" if sample["game_minimized"] else "未最小化"
            audio = "静音状态未知"
            if isinstance(sample.get("game_muted"), bool):
                audio = "已静音" if sample["game_muted"] else "未确认静音"
            business = "接单及采集已验证" if sample.get("business_success") is True else "接单及采集尚未验证成功"
            detail = f"采样时游戏{window} · {audio} · {business}"
            if phase in {"stopped", "failed"} and sample.get("reason"):
                detail += f" · {sample['reason']}"
            self.task_detail.set(detail)
        self.progress_line.grid()

    def poll(self):
        self.sync_workers()
        if self.busy:
            code = self.proc.poll() if self.proc is not None else None
            done = code is not None or self.external_done
            try:
                self.poll_log(final=done)
            except OSError as err:
                self.stage.set(f"暂时无法读取日志 · {err.strerror or err}")
            finished = done and self.tail.at_eof
            if self.minimized_soak:
                self.show_minimized_soak(finished=finished)
            else:
                self.show_elapsed(max(0, int(time.monotonic() - self.started)))
            if finished and not self.minimized_soak:
                stopped = (
                    self.stopping
                    or self.activity.phase == "已停止"
                    or code not in (0, None)
                )
                if self.activity.phase == "已失败":
                    result = "已失败"
                elif stopped:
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
                if self.activity.phase not in {"已停止", "已失败", "已完成"}:
                    self.task_detail.set(
                        f"工作进程已退出（退出码 {code}）。"
                        if code is not None
                        else "工作进程已结束。"
                    )
                    self.progress_line.grid()
            if finished:
                owned = self.proc is not None
                if self.resume_in_background and (code == 0 or self.activity.phase != "已停止"):
                    self.resume_in_background = None
                self.proc = None
                self.set_busy(False)
                if owned and self.minimized_for_task and self.minimize.get() and self.root.state() == "iconic":
                    self.root.deiconify()
                self.minimized_for_task = False
        self.check_worker()

    def tick(self):
        self.timer = None
        try:
            self.show_date()
            self.poll()
            state = self.refresh_background()
            if self.resume_in_background and not self.busy and state.phase == "ready":
                command, self.resume_in_background = self.resume_in_background, None
                self.start(command)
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
        if event.widget is self.root:
            self.background_owner.disable()
            self.cancel_save_timer()
            if self.timer is not None:
                self.root.after_cancel(self.timer)
                self.timer = None

    def close(self):
        self.background_owner.disable()
        self.save()
        if self.proc is not None:
            self.cancel()
        self.root.destroy()


def launch_dashboard():
    from merchant.ui_startup import launch_dashboard as launch

    launch(updated=sys.argv[1:] == ["--updated"])


if __name__ == "__main__":
    sys.exit(worker(Path(sys.argv[2])))

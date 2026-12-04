"""Read the local worker's status and logs without connecting to the game."""

import codecs
import ctypes
import json
import os
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


_LOCK = "worker.lock"


@contextmanager
def worker_presence(folder):
    """Hold a job-specific lock until this worker exits (including crashes)."""
    with (Path(folder) / _LOCK).open("a+b") as marker:
        if marker.tell() == 0:
            marker.write(b"1")
            marker.flush()
        marker.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(marker.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _locked(folder):
    try:
        with (folder / _LOCK).open("rb") as marker:
            if os.name == "nt":
                # Reading another handle's locked byte raises ERROR_LOCK_VIOLATION.
                # The CRT maps this and ordinary permission denial to errno 13.
                import msvcrt

                read = ctypes.WinDLL("kernel32", use_last_error=True).ReadFile
                read.argtypes = (
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_ulong,
                    ctypes.POINTER(ctypes.c_ulong),
                    ctypes.c_void_p,
                )
                byte, count = ctypes.c_char(), ctypes.c_ulong()
                ok = read(
                    msvcrt.get_osfhandle(marker.fileno()),
                    ctypes.byref(byte),
                    1,
                    ctypes.byref(count),
                    None,
                )
                if not ok:
                    error = ctypes.get_last_error()
                    if error == 33:
                        return True
                    raise ctypes.WinError(error)
            else:
                import fcntl

                try:
                    fcntl.flock(marker, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
            return False
    except FileNotFoundError:
        return None  # Jobs created before the lock existed.


def _worker_folder(command, jobs):
    """Accept only the exact script and job directory of this installation."""
    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    split.restype = ctypes.POINTER(ctypes.c_wchar_p)
    count = ctypes.c_int()
    argv = split(command, ctypes.byref(count))
    if not argv:
        return None
    try:
        args = argv[: count.value]
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = (ctypes.c_void_p,)
        free.restype = ctypes.c_void_p
        free(argv)
    if len(args) < 4 or args[-2] != "--worker":
        return None
    if not re.fullmatch(r"pythonw?(?:[0-9.]+)?\.exe", Path(args[0]).name, re.I):
        return None
    options = args[1:-3]
    while options:
        if options[0] in {"-u", "-B", "-Xutf8"}:
            options = options[1:]
        elif options[:2] == ["-X", "utf8"]:
            options = options[2:]
        else:
            return None
    script, folder = Path(args[-3]), Path(args[-1])
    if not script.is_absolute() or not folder.is_absolute():
        return None
    if script.resolve() != Path(__file__).resolve().parents[1] / "merchant_ui.py":
        return None
    folder = folder.resolve()
    return (
        folder if folder.parent == jobs and (folder / "args.json").is_file() else None
    )


_legacy_cache = {}


def _legacy_workers(jobs):
    now = time.monotonic()
    sample = _legacy_cache.get(jobs)
    if sample and now - sample[0] < 3:
        return sample[1]
    found = set()
    if os.name == "nt":
        shell = (
            Path(os.environ["SystemRoot"])
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        query = (
            "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
            "$q=\"(Name='python.exe' OR Name='pythonw.exe') AND CommandLine LIKE '%merchant_ui.py%--worker%'\";"
            "$workers=@(Get-CimInstance -ClassName Win32_Process -Filter $q -ErrorAction Stop | "
            "Select-Object -ExpandProperty CommandLine);ConvertTo-Json -Compress -InputObject $workers"
        )
        try:
            result = subprocess.run(
                [str(shell), "-NoProfile", "-NonInteractive", "-Command", query],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=True,
            )
            commands = json.loads(result.stdout)
            if not isinstance(commands, list):
                return None
            for command in commands:
                if isinstance(command, str) and (
                    folder := _worker_folder(command, jobs)
                ):
                    found.add(folder)
        except (ValueError, OSError, subprocess.SubprocessError):
            return None
    _legacy_cache[jobs] = time.monotonic(), found
    return found


def job_is_active(folder):
    folder = Path(folder).resolve()
    if not (folder / "args.json").is_file():
        return False
    active = _locked(folder)
    if active is not None:
        return active
    workers = _legacy_workers(folder.parent)
    return None if workers is None else folder in workers


def find_active_job(jobs_dir):
    jobs = Path(jobs_dir).resolve()
    try:
        folders = [args.parent for args in jobs.glob("*/args.json")]
    except OSError:
        return None
    current, legacy_folders = [], []
    for folder in folders:
        try:
            active = _locked(folder)
        except OSError:
            continue
        if active:
            current.append(folder)
        elif active is None:
            legacy_folders.append(folder)
    if not current and legacy_folders:
        workers = _legacy_workers(jobs)
        if workers:
            current = [folder for folder in legacy_folders if folder in workers]
    dated = []
    for folder in current:
        try:
            dated.append((folder.stat().st_mtime_ns, folder))
        except FileNotFoundError:
            continue
    return max(dated)[1] if dated else None


_STAMP = re.compile(
    r"^\[?(?:(?:\d{4}-)?\d{2}-\d{2}[ T])?((?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)"
    r"(?:[.,]\d+)?(?:Z|[+-]\d{2}:\d{2})?\]?(?:\s+|$)"
)


def _category(text):
    if text.startswith(("任务停止 · 面板后台已关闭", "任务停止 · 后台运行已关闭",
                        "任务停止 · 已停止等待游戏启动")):
        return "warning"
    if text.startswith(("Traceback", "任务停止", "任务失败")):
        return "warning" if "F8" in text else "error"
    if any(
        word in text
        for word in (
            "暂缓",
            "暂停",
            "未能核对",
            "等待游戏回到前台",
            "尚未核实",
            "遇敌",
            "OCR 暂不可用",
        )
    ):
        return "warning"
    if (
        text.startswith(
            (
                "已核对",
                "批末图鉴核实",
                "任务完成",
                "已脱战",
                "左侧新增掉落",
                "脚边采集后左侧新增掉落",
            )
        )
        or "点已采" in text
    ):
        return "success"
    if any(
        word in text
        for word in (
            "图鉴库存",
            "原料目标",
            "水平 ",
            "看板",
            "订单",
            "配方",
            "追踪",
            "派遣",
            "开工",
        )
    ):
        return "progress"
    return "info"


@dataclass(frozen=True)
class LogEntry:
    text: str
    tag: str
    time: str
    observed: bool

    @classmethod
    def parse(cls, line, seen):
        stamp = _STAMP.match(line)
        body = line[stamp.end() :] if stamp else line
        return cls(body, _category(body), stamp[1] if stamp else seen, stamp is None)


class LogTail:
    def __init__(self, log_path, recent=False, *, chunk_size=32768):
        if chunk_size < 1:
            raise ValueError("每次读取字节数必须为正")
        self.path = Path(log_path)
        self.recent = recent
        self.chunk_size = chunk_size
        self.at_eof = False
        self.identity = None
        self.offset = 0
        self.suffix = b""
        self.pending = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.skip_line = False

    def read(self, *, final=False):
        # Only this poll's successful read may tell the panel that final output
        # has been drained. An earlier EOF predates the worker's last writes.
        self.at_eof = False
        try:
            file = self.path.open("rb")
        except FileNotFoundError:
            self.at_eof = True
            return []
        except OSError as exc:
            if getattr(exc, "winerror", None) in (32, 33):
                return []
            raise
        with file:
            stat = os.fstat(file.fileno())
            identity = stat.st_dev, stat.st_ino
            file.seek(max(0, self.offset - len(self.suffix)))
            reset = (
                identity != self.identity
                or stat.st_size < self.offset
                or file.read(len(self.suffix)) != self.suffix
            )
            if reset:
                # On first attaching, bound how much old history enters the UI.
                start = (
                    max(0, stat.st_size - self.chunk_size)
                    if self.recent and self.identity is None
                    else 0
                )
                self.offset = start
                self.identity = identity
                self.decoder.reset()
                self.pending = ""
                self.suffix = b""
                self.skip_line = False
                if start:
                    file.seek(start - 1)
                    self.skip_line = file.read(1) != b"\n"
            file.seek(self.offset)
            raw = file.read(self.chunk_size)
            self.offset += len(raw)
            self.at_eof = self.offset >= stat.st_size
            self.suffix = (self.suffix + raw)[-48:]
        if self.skip_line:
            _, separator, raw = raw.partition(b"\n")
            self.skip_line = not bool(separator)
        flush = final and self.at_eof
        value = self.pending + self.decoder.decode(raw, final=flush)
        lines = value.split("\n")
        self.pending = lines.pop()
        # Bound a damaged or unusually long line without discarding its contents.
        while len(self.pending) > 8192:
            lines.append(self.pending[:8192])
            self.pending = self.pending[8192:]
        if flush and self.pending:
            lines.append(self.pending)
            self.pending = ""
        seen = datetime.now().strftime("%H:%M:%S")
        return [LogEntry.parse(line.rstrip("\r"), seen) for line in lines]


_FIELD_PHASES = {
    "野外采集",
    "接近采集点",
    "采集作业",
    "复核交互选项",
    "核对采集结果",
    "选择采集点",
    "脱离战斗",
    "自动战斗",
    "恢复采集",
}


def _material(text):
    drop = re.search(r"左侧新增掉落「([^」]+) ×\d+」", text)
    if drop:
        return drop[1]
    match = re.search(
        r"(?:批末图鉴核实|恢复采集时两次核对|配方还缺|已更换|改采别处的|原采集目标)\s+([^\s，。]+)",
        text,
    )
    if not match:
        match = re.match(
            r"([^\s，。]+)\s+(?:图鉴库存|第\s|[\d?]+ 米|正在核对|未定位|"
            r"原追踪|追踪变化|原标|同名选项|已核实|仍能定位|下一点交互|已选中相邻同名选项|"
            r"已收到目标掉落|当前点已证实受阻)",
            text,
        )
    if not match:
        match = re.match(r"([^\s，。]+?)来源「", text)
    if not match and "地图叠点" in text:
        match = re.search(r"同名「([^」]+)」", text)
    return match[1] if match else None


@dataclass
class ActivityState:
    phase: str = "等待运行记录"
    progress: str = ""
    next_check: str = ""
    detail: str = ""
    _report_lines: list = field(default_factory=list, init=False, repr=False)

    def _gather_report(self, line):
        # gather_points() prints one top-level object, with five scalar fields.
        # Other reports can be much larger and may contain nested item records.
        if line == "{":
            self._report_lines = [line]
        elif self._report_lines:
            if line == "}":
                lines, self._report_lines = self._report_lines, []
                try:
                    report = json.loads("\n".join([*lines, line]))
                except ValueError:
                    return None
                keys = ("before", "after", "collected", "points")
                if isinstance(report.get("item"), str) and all(
                    type(report.get(key)) is int and report[key] >= 0 for key in keys
                ):
                    return (
                        f"{report['item']} 已采 {report['points']} 点，"
                        f"库存 {report['before']} → {report['after']}，净增 {report['collected']}。"
                    )
            elif (
                len(self._report_lines) <= 5
                and len(line) <= 256
                and re.match(r'^  "(?:item|before|after|collected|points)":', line)
            ):
                self._report_lines.append(line)
            else:
                self._report_lines = []
        return None

    @property
    def display_detail(self):
        if self.progress and self.detail != self.progress:
            return f"{self.detail}  ·  {self.progress}"
        return self.detail

    def feed(self, entry):
        report = self._gather_report(entry.text)
        if report:
            self.phase, self.detail = "采集结果", report
            self.progress = self.next_check = ""
            return
        text = entry.text.strip()
        if not text:
            return
        if match := re.match(r"下次检查 (\d\d-\d\d \d\d:\d\d:\d\d)", text):
            self.next_check = match[1]
            self.progress = ""
            if self.phase not in {"等待重试", "等待游戏前台"}:
                self.phase, self.detail = "等待下次检查", text
            return
        progress = ""
        if text.startswith("任务完成"):
            if self.phase in {"采集结果", "市场出售", "提交订单", "刷新订单"}:
                text = self.detail
            elif self.detail.startswith("批末图鉴核实"):
                text = self.detail
            phase = "已完成"
        elif text.startswith("任务停止"):
            phase = "已停止" if entry.tag == "warning" else "已失败"
        elif text.startswith("驻留任务等待游戏回到前台"):
            phase = "等待游戏前台"
        elif text.startswith('"paused":'):
            phase = "等待重试"
            try:
                reason = json.loads(text.partition(":")[2].strip().rstrip(","))
            except ValueError:
                reason = None
            if isinstance(reason, str):
                text = reason
        elif text.startswith(("本轮暂停", "OCR 暂不可用")):
            phase = "等待重试"
        elif "上一笔操作尚未核实" in text:
            phase = "核对上笔流水"
        elif text.startswith("普通遇敌，开始自动战斗"):
            phase = "自动战斗"
        elif any(
            word in text
            for word in ("采集遇敌", "正在撤离", "向战场边界移动", "开始脱离战场")
        ):
            phase = "脱离战斗"
        elif text.startswith("游戏日 ") and "已结束" in text:
            phase = "切换游戏日"
        elif text.startswith("已核对 submit"):
            text = text.replace("已核对 submit", "订单已提交", 1)
            phase, progress = "提交订单", text
        elif text.startswith("已核对 sell"):
            text = text.replace("已核对 sell", "出售已成交", 1)
            phase, progress = "市场出售", text
        elif match := re.match(r'"sold":\s*(\d+)', text):
            text = f"本轮已售 {match[1]} 组"
            phase, progress = "市场出售", text
        elif ("看板" in text or text.startswith("当前屏已读全")) and (
            "订单" in text or "完整看板" in text
        ):
            phase, progress = "检查订单", text
        elif (
            text.startswith("在工坊补足 ")
            or "尚需制作" in text
            or "工坊队列进行中" in text
        ):
            phase, progress = "工坊制作", text
        elif (
            "图鉴库存 " in text
            or text.startswith(("批末图鉴核实", "恢复采集时两次核对"))
            or "点已采" in text
        ):
            phase, progress = "野外采集", text
        elif "开始按需采集" in text:
            phase, progress = "野外采集", text
        elif any(
            part in text
            for part in (
                "另一条同名",
                "同名选项再次改变",
                "排除刚尝试的选项",
                "已选中相邻同名选项",
            )
        ):
            phase = "复核交互选项"
        elif any(
            part in text
            for part in (
                "原追踪标记持续消失",
                "原追踪点仍在",
                "追踪变化未能核实",
                "未确认自动换点",
                "本次作业未确认换点",
                "左侧新增掉落",
            )
        ):
            phase = "核对采集结果"
        elif (
            re.match(r"\S+ (?:\d+|\?) 米，水平 ", text)
            or "继续跟随世界标记" in text
            or "沿当前世界标记重新接近" in text
            or "已收到目标掉落，继续在大世界" in text
        ):
            phase = "接近采集点"
        elif (
            text.startswith(("地图叠点", "已更换 "))
            or "地图追踪栏" in text
            or "当前点已证实受阻" in text
        ):
            phase = "选择采集点"
        elif text.startswith("已脱战"):
            phase = "恢复采集"
        elif "资源作业进度" in text or "已选中 F" in text:
            phase = "采集作业"
        elif text.startswith("已核对 refresh"):
            text = text.replace("已核对 refresh", "订单已刷新", 1)
            phase, progress = "刷新订单", text
        elif "派遣" in text and ("劳作" in text or "牧场" in text):
            phase = "家园派遣"
        elif '"烹饪状态"' in text:
            phase = "家园补餐"
        else:
            return
        if not progress and phase in _FIELD_PHASES and self.phase in _FIELD_PHASES:
            item = _material(text)
            if not item or item == _material(self.progress):
                progress = self.progress
        self.phase, self.detail = phase, text
        self.progress = progress
        self.next_check = ""

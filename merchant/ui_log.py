"""Present worker output as task steps, including logs from older workers."""

import ast
from dataclasses import dataclass
import json
import re

from .ui_activity import ActivityState, _FIELD_PHASES, _material


_TAGS = {
    "执行中": "progress",
    "成功": "success",
    "跳过": "info",
    "等待": "info",
    "重试": "warning",
    "失败": "error",
    "停止": "warning",
}
_DISTANCE = re.compile(
    r"^(\S+)\s+(\d+|\?)\s*米，水平\s*[+-]?\d+，垂直\s*[+-]?\d+[。.]?$"
)
_WINDOW_PROBE = re.compile(r'wm_null\s+\{\s*"responsive"\s*:\s*(true|false)\s*\}')
_QUOTED = re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' """, re.X)
_ARRAY_START = re.compile(r"""^\[\s*(?:$|[\]"'{\[\d-]|true\b|false\b|null\b)""")
_FRAGMENT = re.compile(r"""^(?:[{}\],"'\[]|(?:true|false|null|-?\d+(?:\.\d+)?),?$)""")
_SOURCES = {
    "building": "建筑篮子",
    "ranch": "牧场篮子",
    "建筑列表": "建筑列表",
    "耕作小屋": "耕作小屋",
}


@dataclass(frozen=True)
class StepLine:
    time: str
    observed: bool
    state: str
    action: str
    detail: str
    tag: str


def _number(report, key):
    value = report.get(key)
    return value if type(value) is int and value >= 0 else None


def _readable(text):
    # Older navigation timeouts included the entire internal scene allowlist.
    return re.sub(
        r"未进入预期界面\s*\[(?:'[a-z_0-9]+',?\s*)+\](?:，当前\s*[a-z_0-9]+)?",
        "尚未识别到目标界面",
        text,
    )


def _summaries(report, command):
    if isinstance(report, list):
        if command == "pending" and not report:
            yield "成功", "核对流水", "暂无待核对的操作。"
        elif report:
            yield "成功", "读取记录", f"共读取 {len(report)} 条记录。"
        return
    if not isinstance(report, dict):
        return
    item = report.get("item")
    before, after, points, collected = (
        _number(report, key) for key in ("before", "after", "points", "collected")
    )
    if isinstance(item, str) and before is not None and after is not None:
        if points is not None and collected is not None:
            yield (
                "成功",
                "采集结果",
                f"{item} 已采 {points} 点，库存 {before} → {after}，净增 {collected}。",
            )
        else:
            yield "成功", "核对库存", f"{item} 库存 {before} → {after}。"
        return
    if command == "gather" and isinstance(item, str) and points is not None:
        detail = f"{item} 累计已核实 {points} 个采集点。"
        batch = report.get("resumed_batch")
        if isinstance(batch, dict) and (gain := _number(batch, "collected")) is not None:
            detail += f"切回游戏后这一批净增 {gain} 件。"
        yield "成功", "采集结果", detail
        return
    quotes, sold = _number(report, "quotes"), _number(report, "sold")
    if quotes is not None or sold is not None:
        parts = []
        if quotes is not None:
            parts.append(f"已读取 {quotes} 条行情")
        candidates = report.get("candidates")
        if isinstance(candidates, list):
            parts.append(
                f"{len(candidates)} 种商品符合出售条件"
                if candidates
                else "没有符合出售条件的商品"
            )
        if sold is not None:
            parts.append(f"已售出 {sold} 组")
        reason = report.get("paused")
        if isinstance(reason, str) and reason:
            parts.append(reason.rstrip("。"))
            state = "重试" if report.get("retry") else "等待"
        elif sold == 0 and candidates == [] and command != "scan":
            state = "跳过"
        else:
            state = "成功"
        yield (
            state,
            "扫描行情" if command == "scan" else "市场出售",
            "，".join(parts) + "。",
        )
        return
    if isinstance(reason := report.get("paused"), str):
        yield "重试" if report.get("retry") else "等待", "等待重试", reason
        return
    if isinstance(status := report.get("烹饪状态"), str):
        parts = [status.rstrip("。")]
        if (made := _number(report, "已制作")) is not None and made:
            parts.append(f"制作 {made} 份")
        level, cap = _number(report, "饱腹值"), _number(report, "容量")
        if level is not None and cap is not None:
            parts.append(f"饱腹值 {level}/{cap}")
        state = (
            "重试"
            if report.get("retry")
            else "跳过"
            if status == "无需补餐"
            else "成功"
        )
        yield state, "家园补餐", "，".join(parts) + "。"
        return
    if command == "pending" and _number(report, "id") is not None:
        detail = f"第 {report['id']} 笔操作仍待核对。"
        if report.get("kind") == "sell":
            payload = report.get("payload")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    payload = None
            if isinstance(payload, dict) and (total := _number(payload, "total")) is not None:
                detail += f"出售{payload.get('name') or '货品'}，应收 {total}。"
                for key, label in (("week", "本周收入"), ("balance", "余额")):
                    before = _number(payload, key)
                    if before is not None:
                        detail += f"{label} {before} → {before + total}。"
        yield "等待", "核对流水", detail
        return
    if type(report.get("prompt")) is bool:
        detail = "已到达交互范围" if report["prompt"] else "已接近采集点"
        if (metres := _number(report, "metres")) is not None:
            detail += f"，目标距离 {metres} 米"
        yield "成功", "接近采集点", detail + "。"
        return
    for key, action in _SOURCES.items():
        if isinstance(result := report.get(key), str):
            yield "跳过" if "无可收取" in result else "成功", action, result
    dispatch = report.get("奇波派遣", report)
    if isinstance(dispatch, dict):
        for key in ("劳作管理", "牧场管理"):
            area = dispatch.get(key)
            if isinstance(area, dict):
                if isinstance(area.get("skipped"), str):
                    yield "跳过", key, area["skipped"]
                    continue
                used, total, assigned = (
                    _number(area, k) for k in ("occupied", "capacity", "assigned")
                )
                if None not in (used, total, assigned):
                    yield (
                        "成功",
                        key,
                        f"本轮派遣 {assigned} 位，当前 {used}/{total} 位。",
                    )


class LogPresenter:
    """Consume each LogTail entry once. Keep one instance per task."""

    def __init__(self, activity=None, *, command=""):
        self.activity = activity if activity is not None else ActivityState()
        self.command = command
        self._parts = []
        self._depth = self._size = 0
        self._walking_item = ""
        self._last_report = ""
        self._window_responsive = None
        self.state = ""

    def _row(self, entry, state, action, detail, tag=None):
        self.state = state
        return StepLine(
            entry.time, entry.observed, state, action, detail, tag or _TAGS[state]
        )

    def _set_activity(self, action, detail):
        self.activity.phase, self.activity.detail = action, detail
        self.activity.progress = self.activity.next_check = ""

    def _report(self, text):
        # Braces in a quoted product name or error message do not close a report.
        shape = _QUOTED.sub("", text)
        self._depth += (
            shape.count("{") + shape.count("[") - shape.count("}") - shape.count("]")
        )
        self._size += len(text) + 1
        if self._size <= 256_000:
            self._parts.append(text)
        if self._depth > 0:
            return None
        body = "\n".join(self._parts) if self._size <= 256_000 else ""
        self._parts.clear()
        self._size = self._depth = 0
        try:
            return json.loads(body)
        except (ValueError, RecursionError):
            try:
                # Some old logs used print(report), including single-quoted values.
                return ast.literal_eval(body)
            except (SyntaxError, ValueError, RecursionError):
                return None

    def _event(self, entry, text):
        try:
            event = json.loads(text)
        except (ValueError, RecursionError):
            return ()
        if not isinstance(event, dict):
            return ()
        action, detail, state = (event.get(k) for k in ("action", "detail", "state"))
        if state == "等待中":
            state = "等待"
        if (
            not isinstance(action, str)
            or not action.strip()
            or not isinstance(detail, str)
        ):
            return ()
        if not isinstance(state, str) or state not in _TAGS:
            return ()
        detail = _readable(detail)
        prior_progress = self.activity.progress
        self._walking_item = self._last_report = ""
        self._set_activity(action, detail)
        if action in _FIELD_PHASES or action == "核对图鉴追踪":
            item = _material(prior_progress)
            if item and item == detail.strip():
                self.activity.progress = prior_progress
        return (self._row(entry, state, action, detail),)

    def feed(self, entry):
        text = entry.text.strip()
        if not text:
            return ()
        if self._depth and not _FRAGMENT.match(text):
            # An exception or a new step can interrupt a partial legacy report.
            self._parts.clear()
            self._size = self._depth = 0
        if text.startswith("@step "):
            return self._event(entry, text[6:])
        if probe := _WINDOW_PROBE.fullmatch(text):
            responsive = probe[1] == "true"
            if responsive and self._window_responsive is True:
                return ()
            if not responsive:
                detail = "本次窗口响应检查超时。"
            elif self._window_responsive is False:
                detail = "游戏窗口已恢复响应。"
            else:
                detail = "游戏窗口响应正常。"
            self._window_responsive = responsive
            action = "窗口响应检查"
            detail += "接单和采集进度请以游戏回执为准。"
            if self.command == "minimized-soak":
                self._set_activity("后台窗口监测", detail)
            return (
                StepLine(entry.time, entry.observed, "监测", action, detail,
                         "info" if responsive else "warning"),
            )
        if self._depth or text.startswith("{") or _ARRAY_START.match(text):
            report = self._report(text)
            if report is None:
                return ()
            rows = []
            for state, action, detail in _summaries(report, self.command):
                detail = _readable(detail)
                self._set_activity("等待重试" if state == "重试" else action, detail)
                self._last_report = detail
                tag = "warning" if state == "等待" else None
                rows.append(self._row(entry, state, action, detail, tag))
            if not rows:
                rows.append(
                    self._row(
                        entry, "执行中", "读取报告", "详细结果已记入原始日志。", "info"
                    )
                )
            return rows
        if self.command == "cook" and text.isascii() and text.isdecimal():
            self._last_report = f"已制作并领取 {text} 份。"
            self._set_activity("制作食物", self._last_report)
            return (self._row(entry, "成功", "制作食物", self._last_report),)
        if _FRAGMENT.match(text) and not text.startswith("["):
            return ()  # Tail attachment can begin halfway through a pretty-printed object.
        self.activity.feed(entry)
        if match := _DISTANCE.fullmatch(text):
            item, metres = match.groups()
            detail = f"正在接近{item}" + (
                f"，距离 {metres} 米。" if metres != "?" else "。"
            )
            self.activity.detail = detail
            if self._walking_item == item:
                return ()
            self._walking_item, self._last_report = item, ""
            return (self._row(entry, "执行中", "接近采集点", detail),)
        self._walking_item = ""
        if text.startswith("任务完成") and self._last_report:
            self.activity.detail = self._last_report
        self._last_report = ""
        if "交互复核末帧" in text and "Marker(" in text:
            text = text.partition("交互复核末帧")[0] + "正在复核交互选项与目标位置。"
        elif text.startswith(("已核对 sell", "已核对 submit", "已核对 refresh")):
            text = self.activity.detail
        readable = _readable(text)
        if text == self.activity.detail:
            self.activity.detail = readable
        text = readable
        action = (
            self.activity.phase if self.activity.phase != "等待运行记录" else "任务记录"
        )
        state = "执行中"
        if text.startswith("任务停止"):
            state = "停止" if self.activity.phase == "已停止" else "失败"
        elif entry.tag == "error":
            state = "失败"
        elif entry.tag == "warning":
            state = "重试" if "重试" in text or "重新" in text else "等待"
        elif text.startswith(("下次检查", "驻留任务等待")):
            state = "等待"
        elif entry.tag == "success":
            state = "成功"
        elif text.startswith("跳过"):
            state = "跳过"
        return (self._row(entry, state, action, text, entry.tag),)

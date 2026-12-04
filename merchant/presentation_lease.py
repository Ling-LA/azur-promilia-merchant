"""Coordinate a panel display owner and task workers on the same game window."""

from contextlib import contextmanager
import errno
import json
import os
import time
from uuid import uuid4

from .vision import ROOT
from .window import Stopped


LEASE_ROOT = ROOT / "data" / "background" / "presentation"


class PresentationBusy(Stopped):
    pass


def presentation_directory(hwnd, pid):
    if any(type(value) is not int or value <= 0 for value in (pid, hwnd)):
        raise ValueError("后台显示需要有效的窗口与进程编号")
    return LEASE_ROOT / f"{pid}-{hwnd}"


def _try_lock(path):
    # Windows permits locking bytes beyond EOF. Never rewrite a byte another
    # process may already have locked. Closing this file releases the OS lock.
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return None
        raise
    return handle


def _held(path):
    lock = _try_lock(path)
    if lock is None:
        return True
    lock.close()
    return False


@contextmanager
def _gate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 5
    while (lock := _try_lock(folder / "gate.lock")) is None:
        if time.monotonic() >= deadline:
            raise PresentationBusy("后台显示状态锁未能及时释放")
        time.sleep(0.01)
    with lock:
        yield


def _read(folder):
    # Read only while the current owner/reservation is alive and under _gate.
    return json.loads((folder / "state.json").read_text(encoding="utf-8"))


def _write(folder, data):
    temp = folder / "state.tmp"
    temp.write_text(json.dumps(data), encoding="utf-8")
    temp.replace(folder / "state.json")


def _has_borrowers(folder):
    for path in folder.glob("borrow-*.lock"):
        if _held(path):
            return True
        path.unlink(missing_ok=True)
    return False


def _claim(folder, role, *, adopt=False):
    if _held(folder / "owner.lock") or _has_borrowers(folder):
        raise PresentationBusy("已有显示控制器或后台任务正在使用此游戏窗口")
    if _held(folder / "reserved.lock"):
        reservation = _read(folder)
        if (not adopt or reservation.get("role") != "reserved"
                or reservation.get("process") not in (os.getpid(), os.getppid())):
            raise PresentationBusy("另一个后台任务正在启动窗口守护")
    lock = _try_lock(folder / ("reserved.lock" if role == "reserved" else "owner.lock"))
    if lock is None:
        raise PresentationBusy("此游戏窗口的显示控制权正被使用")
    state = dict(role=role, generation=uuid4().hex, process=os.getpid(), state="starting", audio_count=0)
    try:
        _write(folder, state)
    except BaseException:
        lock.close()
        raise
    return lock, state


class _Owner:
    def __init__(self, folder, state, stop_event):
        self.folder = folder
        self.state = state
        self.stop_event = stop_event

    def ready(self, audio_count):
        with _gate(self.folder):
            if self.state["state"] != "starting" or self.stop_event.is_set():
                raise Stopped("后台显示已收到停止请求")
            self.state.update(state="ready", audio_count=int(audio_count))
            _write(self.folder, self.state)

    def set_audio(self, count):
        with _gate(self.folder):
            if self.state["state"] == "ready" and self.state["audio_count"] != count:
                self.state["audio_count"] = int(count)
                _write(self.folder, self.state)

    def drain(self):
        while True:
            with _gate(self.folder):
                if self.state["state"] != "stopping":
                    self.state["state"] = "stopping"
                    _write(self.folder, self.state)
                if not _has_borrowers(self.folder):
                    return
            time.sleep(0.05)


@contextmanager
def owned_presentation(hwnd, pid, stop_event):
    folder = presentation_directory(hwnd, pid)
    with _gate(folder):
        lock, state = _claim(folder, "panel")
    with lock:
        owner = _Owner(folder, state, stop_event)
        try:
            yield owner
        finally:
            owner.drain()


@contextmanager
def standalone_presentation(hwnd, pid):
    """Hold throughout the standalone guardian's mutations and all cleanup."""
    folder = presentation_directory(hwnd, pid)
    with _gate(folder):
        lock, _ = _claim(folder, "standalone", adopt=True)
    with lock:
        yield


class _Borrowed:
    presentation = "hidden"

    def __init__(self, folder, state):
        self.folder = folder
        self.generation = state["generation"]

    def _current(self):
        with _gate(self.folder):
            if _held(self.folder / "owner.lock"):
                state = _read(self.folder)
                if (state["generation"] == self.generation and state["role"] == "panel"
                        and state["state"] == "ready"):
                    return state
        return None

    @property
    def audio_count(self):
        state = self._current()
        if state is None:
            raise Stopped("面板后台显示已停止")
        return state["audio_count"]

    def poll(self):
        return None if self._current() else 1


@contextmanager
def borrow_presentation(hwnd, pid, *, check_stop=None):
    """Borrow a ready panel; otherwise reserve startup for the calling worker's guardian."""
    folder = presentation_directory(hwnd, pid)
    lease = None
    borrower_path = None
    preparing = None
    while True:
        if check_stop:
            check_stop()
        with _gate(folder):
            if not _held(folder / "owner.lock"):
                if preparing is not None:
                    raise Stopped("等待期间面板后台显示已结束")
                lock, _ = _claim(folder, "reserved")
                break
            state = _read(folder)
            if (state["role"] != "panel" or state["state"] == "stopping"
                    or preparing is not None and preparing != state["generation"]):
                raise PresentationBusy("后台显示正在恢复或已由另一个任务占用")
            if state["state"] == "ready":
                borrower_path = folder / f"borrow-{uuid4().hex}.lock"
                lock = _try_lock(borrower_path)
                if lock is None:
                    raise PresentationBusy("未能登记后台显示借用")
                lease = _Borrowed(folder, state)
                break
            preparing = state["generation"]
        time.sleep(0.05)
    try:
        yield lease
    finally:
        with _gate(folder):
            lock.close()
            if borrower_path:
                borrower_path.unlink(missing_ok=True)

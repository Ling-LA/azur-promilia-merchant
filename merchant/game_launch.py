"""Start the installed game from a Windows shortcut or its official launcher."""

import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import subprocess
import sys
import time

from .window import user32


def game_open():
    return bool(user32.FindWindowW("UnityWndClass", "AzurPromilia"))


def choose_entry(owner):
    # The default Tk/Windows dialog dereferences .lnk files and loses the
    # shortcut's working directory and arguments. Return the selected file itself.
    class OpenFile(ct.Structure):
        _fields_ = [
            ("size", wt.DWORD),
            ("owner", wt.HWND),
            ("instance", wt.HINSTANCE),
            ("filters", wt.LPCWSTR),
            ("custom", wt.LPWSTR),
            ("custom_size", wt.DWORD),
            ("filter_index", wt.DWORD),
            ("filename", wt.LPWSTR),
            ("capacity", wt.DWORD),
            ("file_title", wt.LPWSTR),
            ("title_size", wt.DWORD),
            ("initial_dir", wt.LPCWSTR),
            ("title", wt.LPCWSTR),
            ("flags", wt.DWORD),
            ("offset", wt.WORD),
            ("extension", wt.WORD),
            ("default_extension", wt.LPCWSTR),
            ("custom_data", wt.LPARAM),
            ("hook", ct.c_void_p),
            ("template", wt.LPCWSTR),
            ("reserved", ct.c_void_p),
            ("reserved_word", wt.DWORD),
            ("flags_ex", wt.DWORD),
        ]

    name = ct.create_unicode_buffer(32768)
    dialog = OpenFile(
        size=ct.sizeof(OpenFile),
        owner=owner,
        filters="游戏快捷方式或程序\0*.lnk;*.exe\0\0",
        filename=ct.cast(name, wt.LPWSTR),
        capacity=len(name),
        title="选择游戏启动入口",
        flags=0x100000 | 0x1000 | 0x800 | 0x8,
    )
    native = ct.windll.comdlg32
    if native.GetOpenFileNameW(ct.byref(dialog)):
        return Path(name.value)
    if code := native.CommDlgExtendedError():
        raise OSError(f"Windows 文件选择器错误 {code}")
    return None


def game_entry(saved=""):
    if saved:
        p = Path(saved)
        if (
            p.is_absolute()
            and p.is_file()
            and (
                p.suffix.lower() == ".lnk"
                or p.name.lower() in {"azurpromilia.exe", "launcher.exe"}
            )
        ):
            return p
    for folder_id in (0x10, 0x19, 0x02, 0x17):
        name = ct.create_unicode_buffer(260)
        if ct.windll.shell32.SHGetFolderPathW(None, folder_id, None, 0, name):
            continue
        folder = Path(name.value)
        for filename in ("蓝色星原：旅谣.lnk", "AzurPromilia.lnk"):
            for p in (folder / filename, folder / "蓝色星原：旅谣" / filename):
                if p.is_file():
                    return p
    return None


def play_button(words):
    lines = []
    for text, x, y, w, h in sorted(words, key=lambda word: word[1]):
        cy = y + h / 2
        for line in lines:
            _, last_x, last_y, last_w, last_h = line[-1]
            if abs(cy - (last_y + last_h / 2)) < min(
                h, last_h
            ) / 2 and x - last_x - last_w < max(h, last_h):
                line.append((text, x, y, w, h))
                break
        else:
            lines.append([(text, x, y, w, h)])
    for line in lines:
        if "".join(word[0].strip() for word in line) in {
            "启动游戏",
            "开始游戏",
            "进入游戏",
        }:
            _, x, y, _, h = line[0]
            return round((x + line[-1][1] + line[-1][3]) / 2), round(y + h / 2)
    return None


def press_play(hwnd):
    from maa.controller import Win32Controller
    from maa.define import (
        MaaWin32InputMethodEnum as Input,
        MaaWin32ScreencapMethodEnum as Capture,
    )
    from PIL import Image
    from .ocr import OCR

    rect = wt.RECT()
    user32.GetClientRect(hwnd, ct.byref(rect))
    if rect.right < 200 or rect.bottom < 160 or user32.IsIconic(hwnd):
        return False
    controller = Win32Controller(
        hwnd, Capture.FramePool, Input.PostMessage, Input.PostMessage
    )
    controller.set_screenshot_use_raw_size(True)
    if not controller.post_connection().wait().succeeded:
        return False
    job = controller.post_screencap().wait()
    pixels = job.get() if job.succeeded else None
    if pixels is None or pixels.shape[:2] != (rect.bottom, rect.right):
        return False
    frame = Image.fromarray(pixels[:, :, ::-1].copy())
    ocr = OCR()
    try:
        words = [
            word
            for word in ocr.words(frame)
            if word[1] > rect.right / 2 and word[2] > rect.bottom * 2 / 3
        ]
        point = play_button(words)
    finally:
        ocr.close()
    if not point or hwnd != launcher_window():
        return False
    # Chromium dispatches mouse events in its render child window.
    screen = wt.POINT(*point)
    user32.ClientToScreen(hwnd, ct.byref(screen))
    target = hwnd
    user32.ChildWindowFromPointEx.argtypes = [wt.HWND, wt.POINT, wt.UINT]
    user32.ChildWindowFromPointEx.restype = wt.HWND
    while True:
        pos = wt.POINT(screen.x, screen.y)
        if not user32.ScreenToClient(target, ct.byref(pos)):
            return False
        child = user32.ChildWindowFromPointEx(target, pos, 7)
        if not child or child == target:
            break
        target = child
    coords = (pos.y << 16) | (pos.x & 0xFFFF)
    ct.set_last_error(0)
    if not user32.PostMessageW(target, 0x0201, 1, coords):
        if ct.get_last_error() == 5:
            raise PermissionError("官方启动器以管理员身份运行")
        return False
    time.sleep(0.08)
    return bool(user32.PostMessageW(target, 0x0202, 0, coords))


def launcher_window():
    return user32.FindWindowW("Chrome_WidgetWin_1", "蓝色星原：旅谣")


def play_visible_launcher(hwnd):
    if user32.IsIconic(hwnd):
        ct.set_last_error(0)
        if not user32.ShowWindowAsync(hwnd, 9) and ct.get_last_error() == 5:
            raise PermissionError("官方启动器以管理员身份运行")
        time.sleep(0.6)
        if user32.IsIconic(hwnd) and ct.get_last_error() == 5:
            raise PermissionError("官方启动器以管理员身份运行")
    return press_play(hwnd)


def play_as_launcher_admin():
    # Elevate only the helper which operates the official launcher's Play button.
    env = {**os.environ, "MERCHANT_PLAY_PYTHON": sys.executable}
    ps = (
        Path(os.environ["SystemRoot"])
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    code = (
        "$ErrorActionPreference='Stop'; $p=Start-Process -FilePath $env:MERCHANT_PLAY_PYTHON "
        "-ArgumentList '-m merchant.game_launch' -Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode"
    )
    return (
        subprocess.run(
            [str(ps), "-NoProfile", "-Command", code],
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            timeout=45,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).returncode
        == 0
    )


def launch(entry, report, *, check_stop=None):
    if game_open():
        return "游戏窗口已打开"
    if ct.windll.shell32.IsUserAnAdmin():
        # Open user-selected shortcuts with the desktop shell's normal privileges.
        ps = (
            Path(os.environ["SystemRoot"])
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        code = (
            "$ErrorActionPreference='Stop'; $shell=New-Object -ComObject Shell.Application; "
            "$hwnd=0; $desktop=$shell.Windows().FindWindowSW(0,0,8,[ref]$hwnd,1); "
            "$desktop.Document.Application.ShellExecute($env:MERCHANT_GAME_ENTRY,'','','open',1)"
        )
        subprocess.run(
            [str(ps), "-NoProfile", "-Command", code],
            check=True,
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ, "MERCHANT_GAME_ENTRY": str(entry)},
        )
    else:
        os.startfile(str(entry))
    report("已打开启动入口，正在等待客户端…")
    pressed = False
    next_read = time.monotonic() + 1
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        if check_stop:
            check_stop()
        if game_open():
            return "已检测到游戏窗口"
        hwnd = launcher_window()
        if hwnd and not pressed and time.monotonic() >= next_read:
            next_read = time.monotonic() + 5
            try:
                pressed = play_visible_launcher(hwnd)
            except PermissionError:
                report("官方启动器需要管理员权限，请确认 Windows 权限提示")
                pressed = play_as_launcher_admin()
                if not pressed:
                    return "请在官方启动器完成启动或更新后再开始任务"
            if pressed:
                report("已点击官方启动器的「启动游戏」")
        time.sleep(1)
    return "尚未检测到游戏窗口，请查看启动入口的更新或登录提示"


if __name__ == "__main__":
    hwnd = launcher_window()
    sys.exit(0 if game_open() or (hwnd and play_visible_launcher(hwnd)) else 1)

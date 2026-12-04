"""Start the installed game client, a Windows shortcut, or its launcher."""

import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import subprocess
import sys
import time
import winreg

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
        filters="游戏客户端、快捷方式或启动器\0*.lnk;*.exe\0\0",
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


def _install_roots():
    uninstall = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(
                    hive, uninstall, 0, winreg.KEY_READ | view
                ) as parent:
                    for index in range(winreg.QueryInfoKey(parent)[0]):
                        name = winreg.EnumKey(parent, index)
                        if not name.lower().startswith("azurpromilia"):
                            continue
                        try:
                            with winreg.OpenKey(parent, name) as key:
                                location, _ = winreg.QueryValueEx(
                                    key, "InstallLocation"
                                )
                            root = Path(os.path.expandvars(location))
                            if root.is_absolute():
                                yield root
                        except (OSError, TypeError):
                            continue
            except OSError:
                continue


def _shortcut_target(link):
    # Read the selected shortcut without invoking it or discarding its arguments on fallback.
    ps = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    code = (
        "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
        "$shell=New-Object -ComObject WScript.Shell;"
        "[Console]::Write($shell.CreateShortcut($env:MERCHANT_LAUNCH_SHORTCUT).TargetPath)"
    )
    try:
        result = subprocess.run(
            [str(ps), "-NoProfile", "-NonInteractive", "-Command", code],
            env={**os.environ, "MERCHANT_LAUNCH_SHORTCUT": str(link)},
            creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True,
            timeout=4, check=True, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    target = Path(result.stdout.strip())
    return target if target.is_absolute() and target.is_file() else None


def _client_from_entry(entry):
    if entry.name.lower() == "azurpromilia.exe":
        return entry
    for root in (entry.parent, entry.parent.parent):
        client = root / "AzurPromilia_Game" / "AzurPromilia.exe"
        if client.is_file():
            return client
    if entry.suffix.lower() == ".lnk":
        target = _shortcut_target(entry)
        if target and target.name.lower() in {"azurpromilia.exe", "launcher.exe"}:
            return _client_from_entry(target)
    return None


def configured_entry(cfg):
    """Prefer the installed client for every entry point; keep its launcher as a fallback."""
    selected = None
    for saved in (cfg.get("game_client"), cfg.get("game_entry")):
        if not saved:
            continue
        path = Path(saved)
        if not path.is_absolute() or not path.is_file():
            continue
        if path.suffix.lower() == ".lnk" or path.name.lower() in {"azurpromilia.exe", "launcher.exe"}:
            if client := _client_from_entry(path):
                return client
            selected = path
    for root in _install_roots():
        for folder in (root / "AzurPromilia_Game", root):
            client = folder / "AzurPromilia.exe"
            if client.is_file():
                return client
    if selected:
        return selected
    entry = official_entry(cfg)
    return (_client_from_entry(entry) or entry) if entry else None


def official_entry(cfg):
    saved = cfg.get("game_entry") or ""
    if Path(saved).name.lower() == "azurpromilia.exe":
        saved = ""
    entry = game_entry(saved)
    if entry:
        return entry
    # The client and the installed launcher's shortcut share an install root.
    client = cfg.get("game_client") or cfg.get("game_entry")
    roots = [Path(client).parent.parent] if client and Path(client).is_absolute() else []
    for root in (*roots, *_install_roots()):
        for name in ("蓝色星原：旅谣.lnk", "AzurPromilia.lnk", "launcher.exe"):
            entry = root / name
            if entry.is_file():
                return entry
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


def launcher_play_point(frame, ocr):
    import numpy as np

    width, height = frame.size
    left, top, right, bottom = (
        round(width * 850 / 1280), round(height * 618 / 772),
        round(width * 1170 / 1280), round(height * 745 / 772),
    )
    point = play_button(ocr.words(frame.crop((left, top, right, bottom))))
    if point is None:
        return None
    x, y = left + point[0], top + point[1]
    dx, dy = max(4, round(width * 0.030)), max(2, round(height * 0.017))
    rgb = np.asarray(frame.crop((x - dx, y - dy, x + dx, y + dy)).convert("RGB")).astype(int)
    red, green, blue = rgb.transpose(2, 0, 1)
    if ((blue > 170) & (green > 100) & (blue - red > 50)).mean() < 0.50:
        return None
    return x, y


def client_process_running():
    # Query only the executable name. Startup can create the process well before its window.
    try:
        result = subprocess.run(
            ["tasklist.exe", "/FI", "IMAGENAME eq AzurPromilia.exe", "/FO", "CSV", "/NH"],
            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return b'"azurpromilia.exe"' in result.stdout.lower() if result.returncode == 0 else None


def foreground_play(hwnd, check_stop=None):
    from PIL import ImageGrab
    from .ocr import OCR
    from .window import Mouse, send

    if hwnd != launcher_window() or not user32.IsWindowEnabled(hwnd) or game_open() or client_process_running() is not False:
        return False
    user32.ShowWindowAsync(hwnd, 9)
    user32.SetForegroundWindow(hwnd)
    for attempt in range(30):
        if check_stop:
            check_stop()
        if user32.GetForegroundWindow() == hwnd:
            break
        if hwnd != launcher_window():
            return False
        if attempt == 12:
            user32.ShowWindowAsync(hwnd, 6)
            time.sleep(0.15)
            user32.ShowWindowAsync(hwnd, 9)
            user32.SetForegroundWindow(hwnd)
        time.sleep(0.1)
    else:
        return False
    rect, origin = wt.RECT(), wt.POINT()
    if not user32.GetClientRect(hwnd, ct.byref(rect)) or not user32.ClientToScreen(hwnd, ct.byref(origin)):
        return False
    box = (origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom)
    if rect.right < 200 or rect.bottom < 160:
        return False
    ocr = OCR()
    try:
        point = launcher_play_point(ImageGrab.grab(bbox=box, all_screens=True), ocr)
    finally:
        ocr.close()
    if not point or hwnd != launcher_window() or game_open() or client_process_running() is not False:
        return False
    screen = wt.POINT(origin.x + point[0], origin.y + point[1])
    user32.WindowFromPoint.argtypes = [wt.POINT]
    user32.WindowFromPoint.restype = wt.HWND
    user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
    user32.GetAncestor.restype = wt.HWND
    def same_button():
        at = wt.POINT(*point)
        return (
            user32.GetForegroundWindow() == hwnd and hwnd == launcher_window() and user32.IsWindowEnabled(hwnd)
            and user32.ClientToScreen(hwnd, ct.byref(at))
            and (at.x, at.y) == (screen.x, screen.y)
            and user32.GetAncestor(user32.WindowFromPoint(screen), 2) == hwnd
        )
    if not same_button() or not user32.SetCursorPos(screen.x, screen.y):
        return False
    actual = wt.POINT()
    if (not same_button() or not user32.GetCursorPos(ct.byref(actual))
            or (screen.x, screen.y) != (actual.x, actual.y)):
        return False
    if check_stop:
        check_stop()
    send(Mouse(0, 0, 0, 2))
    try:
        time.sleep(0.08)
    finally:
        send(Mouse(0, 0, 0, 4))
    return True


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
        point = launcher_play_point(frame, ocr)
    finally:
        ocr.close()
    if not point or hwnd != launcher_window() or not user32.IsWindowEnabled(hwnd):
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


def _open_entry(entry, direct):
    if ct.windll.shell32.IsUserAnAdmin():
        # Open user-selected shortcuts with the desktop shell's normal privileges.
        ps = (
            Path(os.environ["SystemRoot"])
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        code = (
            "$ErrorActionPreference='Stop'; $shell=New-Object -ComObject Shell.Application; "
            "$hwnd=0; $desktop=$shell.Windows().FindWindowSW(0,0,8,[ref]$hwnd,1); "
            "$desktop.Document.Application.ShellExecute($env:MERCHANT_GAME_ENTRY,'',$env:MERCHANT_GAME_DIR,'open',1)"
        )
        subprocess.run(
            [str(ps), "-NoProfile", "-Command", code],
            check=True,
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={
                **os.environ,
                "MERCHANT_GAME_ENTRY": str(entry),
                "MERCHANT_GAME_DIR": str(entry.parent) if direct else "",
            },
        )
    elif direct:
        os.startfile(str(entry), cwd=str(entry.parent))
    else:
        os.startfile(str(entry))


def launch(entry, report, *, check_stop=None):
    if game_open():
        return "游戏窗口已打开"
    direct = entry is not None and entry.name.lower() == "azurpromilia.exe"
    if not direct and launcher_window():
        report("已找到正在运行的官方启动器，正在核对「启动游戏」")
    elif entry is None:
        return "未找到官方启动器窗口或快捷方式，请检查启动入口"
    else:
        _open_entry(entry, direct)
        report(
            "已直接启动客户端，正在等待游戏窗口…"
            if direct
            else "已打开启动入口，正在等待客户端…"
        )
    pressed = False
    pressed_hwnd = None
    foreground_at = None
    next_read = time.monotonic() + 1
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        if check_stop:
            check_stop()
        if game_open():
            return "已检测到游戏窗口"
        hwnd = None if direct else launcher_window()
        if hwnd and not pressed and time.monotonic() >= next_read:
            next_read = time.monotonic() + 5
            running = client_process_running()
            if running is None:
                return "未能核实客户端进程状态，已停止发送启动操作"
            if running:
                pressed = True
                report("已有客户端进程，正在等待游戏窗口")
                continue
            try:
                pressed = play_visible_launcher(hwnd)
            except PermissionError:
                report("官方启动器需要管理员权限，请确认 Windows 权限提示")
                pressed = play_as_launcher_admin()
                if not pressed:
                    return "请在官方启动器完成启动或更新后再开始任务"
            if pressed:
                pressed_hwnd = hwnd
                foreground_at = time.monotonic() + 15
                report("已向官方启动器发送「启动游戏」，等待客户端进程或窗口")
        elif pressed and foreground_at is not None and time.monotonic() >= next_read:
            next_read = time.monotonic() + 2
            running = client_process_running()
            if running is None:
                return "未能核实客户端进程状态，已停止重复启动"
            if running:
                report("已检测到客户端进程，正在等待游戏窗口")
                foreground_at = None
            elif time.monotonic() >= foreground_at:
                foreground_at = None
                if hwnd == pressed_hwnd and foreground_play(hwnd, check_stop):
                    report("已在官方启动器前台重新核实并点击「启动游戏」，等待新窗口")
                else:
                    report("未确认可操作的前台启动按钮，继续等待客户端窗口")
        time.sleep(1)
    if direct:
        return "直接启动后尚未检测到游戏窗口，请打开官方启动器检查游戏更新或登录提示"
    return "尚未检测到游戏窗口，请查看启动入口的更新或登录提示"


if __name__ == "__main__":
    if sys.argv[1:] == ["--official"]:
        from .game_login import check_launch_stop
        print(launch(official_entry({}), print, check_stop=check_launch_stop), flush=True)
        sys.exit(0 if game_open() else 1)
    hwnd = launcher_window()
    sys.exit(0 if game_open() or (hwnd and client_process_running() is False and play_visible_launcher(hwnd)) else 1)

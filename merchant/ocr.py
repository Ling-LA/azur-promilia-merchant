import atexit
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
from threading import Lock, Thread

from PIL import Image, ImageOps


class OCRUnavailable(RuntimeError):
    """The OCR worker failed to return a reply after a fresh start."""


class OCR:
    """Batch small game labels into a single local Windows OCR request."""

    def __init__(self):
        self.lock = Lock()
        self.closed = False
        self._start()
        atexit.register(self.close)

    def _start(self):
        shell = (
            Path(os.environ["SystemRoot"])
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        self.proc = subprocess.Popen(
            [
                str(shell),
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(Path(__file__).with_name("winocr.ps1")),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.responses = Queue()
        self.reader = Thread(
            target=self._read_responses,
            args=(self.proc.stdout, self.responses),
            daemon=True,
        )
        self.reader.start()

    @staticmethod
    def _read_responses(stream, responses):
        try:
            for line in stream:
                responses.put(line)
        except (OSError, UnicodeError):
            pass
        finally:
            responses.put(None)

    def _stop(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self._stop()
                atexit.unregister(self.close)

    def _recognize(self, path):
        self.proc.stdin.write(path + "\n")
        self.proc.stdin.flush()
        try:
            line = self.responses.get(timeout=8)
        except Empty:
            raise TimeoutError("Windows OCR 超时") from None
        if not line:
            raise BrokenPipeError("Windows OCR 进程已退出")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["words"]

    def words(self, image):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as dest:
            path = dest.name
        try:
            image.save(path)
            with self.lock:
                if self.closed:
                    raise RuntimeError("Windows OCR 已关闭")
                for attempt in range(2):
                    try:
                        return self._recognize(path)
                    except (OSError, json.JSONDecodeError) as error:
                        # A delayed reply belongs to this image alone. Each
                        # replacement worker starts with an empty response queue.
                        self._stop()
                        self._start()
                        if attempt:
                            raise OCRUnavailable(
                                f"本机 OCR 重启后仍无有效应答：{error}"
                            ) from error
        finally:
            Path(path).unlink(missing_ok=True)

    def fields(self, frame, fields):
        pages = []
        current = []
        height = 0
        for name, (box, light) in fields.items():
            gray = ImageOps.grayscale(frame.crop(box))
            if light:
                gray = ImageOps.invert(gray)
            gray = ImageOps.autocontrast(gray, cutoff=1)
            factor = min(1.7, 55 / gray.height)
            tile = gray.resize(
                (round(gray.width * factor), round(gray.height * factor)),
                Image.Resampling.LANCZOS,
            )
            if height + tile.height + 36 > 1800:
                pages.append(current)
                height, current = 0, []
            current.append((name, tile, height + 12))
            height += tile.height + 36
        if current:
            pages.append(current)
        found = dict.fromkeys(fields, "")
        for rows in pages:
            w = max(t.width for _, t, _ in rows) + 32
            h = rows[-1][2] + rows[-1][1].height + 12
            sheet = Image.new("L", (w, h), 255)
            for _, tile, y in rows:
                sheet.paste(tile, (16, y))
            words = self.words(sheet)
            for name, tile, y in rows:
                segment = sorted(
                    (x, s)
                    for s, x, top, _, wh in words
                    if y - 3 <= top + wh / 2 <= y + tile.height + 3
                )
                found[name] = "".join(s for _, s in segment).replace(" ", "")
        return found

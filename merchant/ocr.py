import atexit
import json
import math
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
from threading import Lock, Thread

from PIL import Image, ImageOps

from .runtime import windows_ocr_command


# zh-Hans OCR can alternate between scripts for the same in-game glyphs.
# Keep item and recipe names consistent across the board, detail and workshop.
SCRIPT_VARIANTS = str.maketrans({"風": "风", "銅": "铜", "錠": "锭"})


class OCRUnavailable(RuntimeError):
    """The OCR worker failed to return a reply after a fresh start."""


class OCR:
    """Read game labels with Windows OCR or the bundled local model."""

    def __init__(self):
        self.lock = Lock()
        self.closed = False
        self.proc = None
        self.portable = None
        self.native_error = None
        try:
            self._start()
        except OSError as error:
            self.native_error = str(error)
        atexit.register(self.close)

    def _start(self):
        self.proc = subprocess.Popen(
            windows_ocr_command(),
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
        if self.proc is None:
            return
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
        self.proc = None

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self._stop()
                self.portable = None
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
            raise OCRUnavailable(result["error"])
        # WinRT word boxes use deskewed axes. Rotate around the centre of
        # the bitmap used for OCR, including cropped images and label sheets.
        angle = math.radians(result.get("angle") or 0)
        if angle:
            cos, sin = math.cos(angle), math.sin(angle)
            mid_x, mid_y = result["width"] / 2, result["height"] / 2
        for word in result["words"]:
            word[0] = word[0].translate(SCRIPT_VARIANTS)
            if angle:
                x, y, width, height = word[1:]
                dx, dy = x + width / 2 - mid_x, y + height / 2 - mid_y
                cx = mid_x + cos * dx - sin * dy
                cy = mid_y + sin * dx + cos * dy
                box_w = abs(cos) * width + abs(sin) * height
                box_h = abs(sin) * width + abs(cos) * height
                word[1:] = [cx - box_w / 2, cy - box_h / 2, box_w, box_h]
        return result["words"]

    def _windows_words(self, image):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as dest:
            path = dest.name
        try:
            image.save(path)
            try:
                return self._recognize(path)
            except (OSError, json.JSONDecodeError):
                # A delayed reply must not be reused for a different image.
                self._stop()
                self._start()
                return self._recognize(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def words(self, image):
        with self.lock:
            if self.closed:
                raise RuntimeError("OCR 已关闭")
            if self.native_error is None:
                try:
                    return self._windows_words(image)
                except (OSError, ValueError, KeyError, OCRUnavailable) as error:
                    self.native_error = str(error)
                    self._stop()
            try:
                if self.portable is None:
                    from .portable_ocr import PortableOCR

                    self.portable = PortableOCR()
                words = self.portable.words(image)
                for word in words:
                    word[0] = word[0].translate(SCRIPT_VARIANTS)
                return words
            except Exception as error:
                raise OCRUnavailable(
                    f"Windows 中文 OCR 无法使用（{self.native_error}），随包中文 OCR 也未能识别：{error}"
                ) from error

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

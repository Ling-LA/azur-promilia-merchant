"""Local simplified Chinese OCR using the bundled PP-OCRv4 model and Maa CPU runtime."""

from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
from PIL import Image
from maa.controller import CustomController
from maa.define import LoggingLevelEnum
from maa.pipeline import JOCR
from maa.resource import Resource
from maa.tasker import Tasker


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets" / "ppocr-v4-zh.npz"


def model_directory():
    # Maa consumes ONNX files by path. Restore them from the release archive,
    # repairing partial caches and allowing concurrent panel/worker startups.
    directory = ROOT / "data" / "runtime" / MODEL.stem
    directory.mkdir(parents=True, exist_ok=True)
    with np.load(MODEL, allow_pickle=False) as archive:
        for key, filename in (("det", "det.onnx"), ("rec", "rec.onnx"), ("keys", "keys.txt")):
            path = directory / filename
            array = archive[key]
            if array.dtype != np.uint8 or array.ndim != 1 or not array.size:
                raise ValueError(f"随包识别资源损坏：{filename}")
            contents = array.tobytes()
            if path.is_file() and path.read_bytes() == contents:
                continue
            temp = directory / f"{filename}.{uuid4().hex}.tmp"
            try:
                temp.write_bytes(contents)
                temp.replace(path)
            except PermissionError:
                if not path.is_file() or path.read_bytes() != contents:
                    raise
            finally:
                temp.unlink(missing_ok=True)
    return directory


class ImageController(CustomController):
    """Maa requires a connected controller for recognition on a supplied image."""

    def connect(self):
        return True

    def request_uuid(self):
        return "merchant-image-ocr"


class PortableOCR:
    def __init__(self):
        Tasker.set_stdout_level(LoggingLevelEnum.Error)
        resource = Resource()
        if not resource.use_cpu() or not resource.post_ocr_model(model_directory()).wait().succeeded:
            raise RuntimeError("无法载入随包简体中文 OCR 模型")
        controller = ImageController()
        self.tasker = Tasker()
        if not controller.post_connection().wait().succeeded or not self.tasker.bind(resource, controller):
            raise RuntimeError("无法启动随包图片识别引擎")

    def words(self, image):
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        job = self.tasker.post_recognition("OCR", JOCR(), bgr)
        try:
            detail = job.wait().get()
            if not job.succeeded or not detail or not detail.nodes or not detail.nodes[0].recognition:
                raise RuntimeError("随包简体中文 OCR 未能处理本次图片")
            return [[item.text, *item.box] for item in detail.nodes[0].recognition.filtered_results]
        finally:
            self.tasker.clear_cache()


def check():
    engine = PortableOCR()
    with Image.open(ROOT / "assets" / "hub-dispatch-labels.png") as sample:
        words = engine.words(sample)
    text = "".join(word[0] for word in words)
    if "未派驻" not in text or "未放养" not in text:
        raise RuntimeError("随包 OCR 未能识别校验图中的中文")


if __name__ == "__main__":
    if sys.argv[1:] != ["--check"]:
        sys.exit(2)
    try:
        check()
    except Exception as error:
        print(f"随包简体中文 OCR 检查失败：{error}", file=sys.stderr)
        sys.exit(1)

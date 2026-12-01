"""Load optional developer captures without masking invalid images or fixture errors."""

import unittest

from PIL import Image

from merchant.vision import ROOT


def open_calibration(filename):
    path = ROOT / "data" / "calibration" / filename
    try:
        return Image.open(path)
    except FileNotFoundError:
        raise unittest.SkipTest(f"缺少本地实机截图 {filename}") from None


class CalibrationFrames(dict):
    """Cache only the screenshots requested by the current replay."""

    def __init__(self, *names, transform=None):
        super().__init__()
        self.names = names
        self.transform = transform

    def __missing__(self, name):
        if name not in self.names:
            raise KeyError(name)
        with open_calibration(name + ".png") as image:
            frame = image.convert("RGB")
        if self.transform is not None:
            frame = self.transform(frame)
        self[name] = frame
        return frame

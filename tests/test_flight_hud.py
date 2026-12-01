import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from merchant.field import Field
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader
from merchant.window import normalize_frame


# Lossless crops in their native 1024×576 screen positions. Each atlas row
# stores the central mount gauge, bottom-right skills, then ride controls.
HUD_BOXES = ((550, 395, 665, 465), (876, 487, 1024, 576), (878, 306, 1016, 385))
REPLAYS = (
    "timber-frame-120",
    "terrain-frame-037",
    "berry-near",
    "map-transition-frame-108",
    "world-center",
    "combat-encounter",
    "near-field-0615",
)


class FlightHUDReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("fixtures") / "flight-hud-replays.webp"
        with Image.open(path) as image:
            cls.atlas = image.convert("RGB")
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.field = Field(Navigation(Mock(), Reader(cls.ocr)), None)

    def replay(self, name):
        row_y = REPLAYS.index(name) * 90
        frame = Image.new("RGB", (1024, 576), (82, 81, 78))
        x = 0
        for left, top, right, bottom in HUD_BOXES:
            width, height = right - left, bottom - top
            frame.paste(
                self.atlas.crop((x, row_y, x + width, row_y + height)), (left, top)
            )
            x += width
        return normalize_frame(frame)

    def test_native_small_recordings_and_bright_flight(self):
        for name in ("timber-frame-120", "terrain-frame-037", "berry-near"):
            with self.subTest(name=name):
                self.assertTrue(self.field.flying(self.replay(name)))

    def test_ground_combat_walking_and_map_transition(self):
        for name in REPLAYS[3:]:
            with self.subTest(name=name):
                self.assertFalse(self.field.flying(self.replay(name)))

    def test_either_visible_mount_glyph_supports_the_two_height_controls(self):
        for box in (HUD_BOXES[0], HUD_BOXES[1]):
            with self.subTest(box=box):
                frame = self.replay("timber-frame-120")
                frame.paste((82, 81, 78), tuple(round(v * 2.5) for v in box))
                self.assertTrue(self.field.flying(frame))

    def test_height_controls_alone_do_not_prove_flight(self):
        frame = self.replay("timber-frame-120")
        for box in HUD_BOXES[:2]:
            frame.paste((82, 81, 78), tuple(round(v * 2.5) for v in box))
        self.assertFalse(self.field.flying(frame))

    def test_each_height_control_is_required(self):
        for box in ((2205, 784, 2505, 846), (2205, 847, 2505, 901)):
            with self.subTest(box=box):
                frame = self.replay("timber-frame-120")
                frame.paste((82, 81, 78), box)
                self.assertFalse(self.field.flying(frame))

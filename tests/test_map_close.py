import unittest

from PIL import Image, ImageEnhance

from merchant.map_close import map_close_button
from merchant.vision import ROOT


class FreeMapCloseReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Native-resolution crops from field-map-exit-live.png preserve the
        # actual art and positions, independent of local calibration files.
        cls.frame = Image.new("RGB", (2560, 1440))
        with Image.open(ROOT / "tests/fixtures/map-close-controls.webp") as sheet:
            cls.frame.paste(sheet.crop((0, 0, 226, 98)), (76, 12))
            cls.frame.paste(sheet.crop((230, 0, 358, 104)), (2428, 6))
            cls.frame.paste(sheet.crop((362, 0, 650, 104)), (2252, 1320))

    def test_measured_close_on_real_controls_at_supported_client_sizes(self):
        for width in (960, 1024, 1280, 1600, 1920, 2560):
            with self.subTest(width=width):
                frame = self.frame.resize(
                    (width, width * 9 // 16), Image.Resampling.LANCZOS
                )
                self.assertEqual(map_close_button(frame), (2491, 60))

    def test_real_free_map_and_covered_maps(self):
        paths = (
            ("field-map-exit-live.png", (2491, 60)),
            ("field-map-exit-live.jpg", (2491, 60)),
            ("map-pin-editor-live.png", (2491, 60)),
            ("near-target-selected.png", None),  # overlap rows, X still visible
            ("map-overlap-feeding.png", None),
            ("near-target-row.png", None),
            ("map-route-231157/011-waypoint_details.jpg", None),
            ("current-route-check.jpg", None),
        )
        for name, expected in paths:
            path = ROOT / "data/calibration" / name
            if not path.exists():
                self.skipTest("缺少该次完整地图校准图")
            with self.subTest(name=name), Image.open(path) as frame:
                self.assertEqual(map_close_button(frame), expected)

    def test_same_x_on_other_screens(self):
        for name in ("hub", "menu", "kitchen", "orders", "catalog_tracked"):
            path = ROOT / "data/calibration" / f"{name}.png"
            if not path.exists():
                self.skipTest("缺少该次同款关闭按钮的实拍")
            with self.subTest(name=name), Image.open(path) as frame:
                self.assertIsNone(map_close_button(frame))

    def test_all_three_controls_must_be_visible(self):
        for box in ((76, 12, 302, 110), (2428, 6, 2556, 110), (2252, 1320, 2540, 1424)):
            with self.subTest(box=box):
                hidden = self.frame.copy()
                hidden.paste((80, 88, 82), box)
                self.assertIsNone(map_close_button(hidden))
        dim = ImageEnhance.Brightness(self.frame).enhance(0.6)
        self.assertIsNone(map_close_button(dim))

    def test_returned_coordinates_follow_an_observed_small_shift(self):
        box = (2448, 15, 2534, 104)
        shifted = self.frame.copy()
        shifted.paste(self.frame.crop(box), (box[0] + 3, box[1] + 2))
        self.assertEqual(map_close_button(shifted), (2494, 62))


if __name__ == "__main__":
    unittest.main()

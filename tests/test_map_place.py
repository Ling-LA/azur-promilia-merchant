import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from merchant.map_place import map_place_panel
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.waypoint import adventure_map
from merchant.window import normalize_frame


class MapPlaceReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.nav = Navigation(Mock(), Reader(ocr))

    def image(self, name):
        path = ROOT / "data/calibration" / name
        if name == "unknown-map-1016.jpg" or (
            name == "unknown-map-1016.png" and not path.is_file()
        ):
            path = ROOT / "tests/fixtures/map-activity-tower.jpg"
        if not path.is_file():
            self.skipTest(f"缺少地图详情实拍 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_tower_information_at_six_client_sizes_and_native_jpeg(self):
        source = self.image("unknown-map-1016.png")
        for width in (960, 1024, 1280, 1600, 1920, 2560):
            with self.subTest(width=width):
                frame = source.resize(
                    (width, width * 9 // 16), Image.Resampling.LANCZOS
                )
                self.assertTrue(map_place_panel(self.nav, frame))
        native = self.image("unknown-map-1016.jpg")
        self.assertFalse(adventure_map(self.nav, normalize_frame(native)))
        self.assertTrue(map_place_panel(self.nav, native))
        self.assertEqual(self.nav.scene(normalize_frame(native)), "map_place_details")

    def test_shared_panel_geometry_survives_different_title_and_action(self):
        tower = normalize_frame(self.image("unknown-map-1016.png"))
        resource = normalize_frame(self.image("near-target-row.png"))
        waypoint = normalize_frame(
            self.image("map-route-231157/011-waypoint_details.jpg")
        )
        for view in (tower, resource, waypoint):
            self.assertTrue(map_place_panel(self.nav, view))
        # Keep the tower information and replace both live captions with the
        # moon flax title and its tracking control.
        for box in ((1930, 42, 2510, 130), (1970, 1310, 2492, 1361)):
            tower.paste(resource.crop(box), box[:2])
        self.assertTrue(map_place_panel(self.nav, tower))

    def test_free_map_editor_overlap_and_nonmap_pages_are_excluded(self):
        for name in (
            "field-map-exit-live.png",
            "current-route-check.jpg",
            "near-target-selected.png",
            "map-overlap-feeding.png",
            "hardwood-detail.png",
            "orders.png",
            "station-detail.png",
            "catalog_tracked.png",
            "hub.png",
        ):
            with self.subTest(name=name):
                self.assertFalse(map_place_panel(self.nav, self.image(name)))

    def test_missing_title_location_single_control_or_paper_is_unconfirmed(self):
        original = normalize_frame(self.image("unknown-map-1016.png"))
        for box, color in (
            ((2020, 55, 2490, 130), "ivory"),  # missing title
            ((1930, 137, 2525, 200), "ivory"),  # missing location strip
            ((2205, 1295, 2254, 1378), "ivory"),  # split footer
            ((1930, 875, 2525, 1250), "#505857"),  # covered paper
            ((25, 14, 305, 110), "#334755"),  # map identity missing
        ):
            with self.subTest(box=box):
                altered = original.copy()
                ImageDraw.Draw(altered).rectangle(box, fill=color)
                self.assertFalse(map_place_panel(self.nav, altered))

    def test_small_soft_heading_needs_both_zoom_signs(self):
        original = normalize_frame(self.image("unknown-map-1016.jpg"))
        for x in (1005, 1555):
            altered = original.copy()
            ImageDraw.Draw(altered).rectangle((x - 24, 1320, x + 24, 1368), fill="gray")
            self.assertFalse(map_place_panel(self.nav, altered))


if __name__ == "__main__":
    unittest.main()

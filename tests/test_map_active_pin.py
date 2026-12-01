import unittest

from PIL import Image

from merchant.field import Sprite
from merchant.map_active_pin import active_pin_candidates
from merchant.nearby import map_player
from merchant.vision import ROOT
from merchant.window import normalize_frame


class ActiveMapPinReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = ROOT / "tests/fixtures"
        cls.map = Image.new("RGB", (2560, 1440))
        with Image.open(fixtures / "map-hardwood-pulse.webp") as image:
            cls.map.paste(image, (890, 370))
        catalogue = Image.new("RGB", cls.map.size)
        with Image.open(fixtures / "hardwood-portrait.png") as image:
            catalogue.paste(image, (1688, 288))
        cls.wood = Sprite(catalogue)

    def test_only_pulsing_hardwood_is_suggested_at_five_client_sizes(self):
        for width in (1024, 1280, 1600, 1920, 2560):
            with self.subTest(width=width):
                scaled = self.map.resize(
                    (width, width * 9 // 16), Image.Resampling.LANCZOS
                )
                frame = normalize_frame(scaled)
                self.assertEqual(map_player(frame), (1279, 720))
                points = active_pin_candidates(frame, self.wood)
                self.assertEqual([(p.x, p.y) for p in points], [(1181, 488)])
                self.assertAlmostEqual(points[0].distance_px, 251.85, places=1)

    def test_unlit_hardwood_and_player_halo_do_not_suggest_a_pin(self):
        frame = self.map.copy()
        # Substitute a complete group of ordinary hardwood pins from this map.
        frame.paste(self.map.crop((903, 468, 1018, 593)), (1124, 425))
        self.assertEqual(active_pin_candidates(frame, self.wood), [])

    def test_glowing_paper_pin_requires_the_requested_portrait(self):
        # Keep the real ring, pin border and stem, and obscure only its portrait.
        frame = self.map.copy()
        frame.paste((255, 232, 146), (1161, 470, 1201, 504))
        self.assertEqual(active_pin_candidates(frame, self.wood), [])

    def test_real_other_catalogue_portraits_reject_glowing_hardwood(self):
        for filename in ("catalog_tracked.png", "catalog.png"):
            path = ROOT / "data/calibration" / filename
            if not path.exists():
                self.skipTest("缺少月麻或红果图鉴实拍")
            with self.subTest(filename=filename), Image.open(path) as image:
                self.assertEqual(
                    active_pin_candidates(self.map, Sprite(image.convert("RGB"))), []
                )

    def test_full_map_and_editor_overlay(self):
        directory = ROOT / "data/calibration"
        for name, expected in (
            ("map-pin-editor-live.png", [(1181, 488)]),
            ("current-route-check.jpg", []),
            ("near-target-map.png", []),
        ):
            if not (directory / name).exists():
                self.skipTest("缺少该次完整地图校准图")
            with self.subTest(name=name), Image.open(directory / name) as image:
                found = active_pin_candidates(normalize_frame(image), self.wood)
                self.assertEqual([(p.x, p.y) for p in found], expected)


if __name__ == "__main__":
    unittest.main()

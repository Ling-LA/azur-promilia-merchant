from pathlib import Path
import unittest

from PIL import Image, ImageChops, ImageDraw

from merchant.world_motion import world_motion


class TerrainMotionReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).parent / "fixtures"
        with Image.open(fixtures / "enemy-bearings-forest.webp") as sample:
            cls.forest = sample.convert("RGB")
        with Image.open(fixtures / "enemy-bearings-flight.webp") as sample:
            cls.flight = sample.convert("RGB")

    def test_animated_centre_and_shortcuts_leave_background_still(self):
        changed = self.forest.copy()
        draw = ImageDraw.Draw(changed)
        draw.rectangle((360, 160, 880, 585), fill="white")
        draw.rectangle((1000, 2, 1250, 65), fill="black")
        result = world_motion(self.forest, changed)
        self.assertEqual(result.state, "still")
        self.assertLess(result.pixels, 0.1)
        self.assertGreaterEqual(result.regions, 3)

    def test_translation_is_measured_in_reference_pixels(self):
        shifted = ImageChops.offset(self.flight, 12, 6)
        result = world_motion(self.flight, shifted)
        self.assertEqual(result.state, "changed")
        self.assertAlmostEqual(result.pixels, (6**2 + 3**2) ** 0.5, delta=0.3)

    def test_missing_texture_scene_change_or_one_sided_evidence_is_unknown(self):
        flat = Image.new("RGB", self.forest.size, "gray")
        left_only = flat.copy()
        left_only.paste(self.forest.crop((0, 0, 350, 720)))
        for first, second in (
            (flat, flat),
            (self.forest, self.flight),
            (left_only, left_only),
        ):
            with self.subTest():
                self.assertEqual(world_motion(first, second).state, "unknown")

    def test_wood_work_effects_on_real_static_camera(self):
        sequence = (
            Path(__file__).resolve().parents[1]
            / "data/calibration/work-1795921388772626600"
        )
        if not sequence.is_dir():
            self.skipTest("缺少作业时序现场")
        with (
            Image.open(sequence / "01.18.jpg") as first,
            Image.open(sequence / "01.55.jpg") as second,
        ):
            result = world_motion(first, second)
        self.assertEqual(result.state, "still")
        self.assertLess(result.pixels, 0.65)

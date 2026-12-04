from pathlib import Path
import unittest
from unittest.mock import Mock

from PIL import Image

from merchant.arena_vision import active_enemy, arena_evidence, exit_countdown


FIXTURES = Path(__file__).parent / "fixtures"


def sample(name):
    with Image.open(FIXTURES / name) as image:
        return image.convert("RGB")


def place(name, point, background="black"):
    frame = Image.new("RGB", (1280, 720), background)
    frame.paste(sample(name), point)
    return frame


class ArenaReplay(unittest.TestCase):
    def test_sunya_wave_encounter_is_independent_of_map_exploration(self):
        # Actual challenge labels from BV1WYkXBfEQR, with the minimap removed.
        frame = place("sunya-wave-challenge.webp", (8, 160))
        locked = sample("locked-exploration-map.webp")
        explored = (
            sample("enemy-bearings-forest.webp")
            .resize((1280, 720))
            .crop((0, 0, 172, 155))
        )
        for minimap in (Image.new("RGB", locked.size), locked, explored):
            for width in (960, 1280, 2560):
                with self.subTest(width=width, map_colour=minimap.getpixel((42, 73))):
                    frame.paste(minimap, (0, 0))
                    result = arena_evidence(frame.resize((width, width * 9 // 16)))
                    self.assertTrue(result.combat_active)
                    self.assertEqual(result.reason, "苏亚战场凶兽波次")
                    self.assertEqual(result.keys, ())
                    world = Image.new("RGB", (1280, 720))
                    world.paste(minimap, (0, 0))
                    self.assertFalse(arena_evidence(world).reason)

    def test_challenge_title_or_wave_alone_does_not_establish_an_encounter(self):
        for cover in ((0, 160, 172, 195), (0, 195, 172, 231)):
            frame = place("sunya-wave-challenge.webp", (8, 160))
            frame.paste("black", cover)
            self.assertFalse(arena_evidence(frame).reason)
        ocr = Mock()
        ocr.fields.return_value = {"waves": "清除凶兽波次 2/3", "challenge": "挑战目标"}
        blank = Image.new("RGB", (1280, 720))
        self.assertTrue(arena_evidence(blank, ocr).combat_active)
        ocr.fields.return_value = {"waves": "请前往苏亚化区域", "challenge": "挑战目标"}
        self.assertFalse(arena_evidence(blank, ocr).reason)

    def test_real_visible_core_is_right_of_player_before_sunya_battle(self):
        # Frame 06 shows the core in the upper right before the waves begin.
        frame = place("sunya-field-core.webp", (838, 19), (158, 179, 215))
        for width in (960, 1280, 2560):
            evidence = arena_evidence(frame.resize((width, width * 9 // 16)))
            self.assertEqual(evidence.reason, "苏亚核心")
            self.assertEqual(evidence.keys, ("S", "A"))
            self.assertFalse(evidence.combat_active)

    def test_boss_bar_is_fixed_and_needs_both_level_and_hp(self):
        # The small crop is from a different frame to the level-label template.
        frame = place("arena-boss-hud.webp", (370, 45))
        for width in (960, 1280, 1920, 2560):
            evidence = arena_evidence(frame.resize((width, width * 9 // 16)))
            self.assertEqual(evidence.reason, "首领血条")
            self.assertTrue(evidence.combat_active)
        world = place("arena-boss-hud.webp", (370, 150))
        self.assertFalse(arena_evidence(world).reason)
        for missing in ((367, 54, 431, 78), (428, 58, 850, 73)):
            covered = frame.copy()
            covered.paste("black", missing)
            self.assertFalse(arena_evidence(covered).reason)

    def test_real_ordinary_combat_needs_banner_or_combo_and_enemy_hp(self):
        frame = place("active-wild-hud.webp", (274, 204))
        self.assertTrue(active_enemy(frame))
        self.assertFalse(arena_evidence(frame).reason)
        for missing in ((275, 216, 386, 257), (530, 208, 870, 242)):
            covered = frame.copy()
            covered.paste("black", missing)
            self.assertFalse(active_enemy(covered))
        self.assertTrue(active_enemy(sample("enemy-bearings-forest.webp")))
        for name in ("enemy-bearings-field.webp", "enemy-bearings-flight.webp"):
            self.assertFalse(active_enemy(sample(name)))

    def test_sunya_core_sets_outward_bearing_and_requires_its_halo(self):
        # Gameplay tutorial crop on its surrounding sky colour. Translate the
        # landmark to exercise the bearing independently of the camera angle.
        sky = (163, 186, 222)
        for left, keys in ((235, ("S", "D")), (566, ("S",)), (858, ("S", "A"))):
            frame = place("sunya-core.webp", (left, 182), sky)
            evidence = arena_evidence(frame)
            self.assertEqual(evidence.reason, "苏亚核心")
            self.assertEqual(evidence.keys, keys)
            self.assertFalse(evidence.combat_active)
        frame = Image.new("RGB", (1280, 720), sky)
        self.assertFalse(arena_evidence(frame).reason)
        frame.paste((72, 79, 92), (648, 252, 672, 276))
        self.assertFalse(arena_evidence(frame).reason)

    def test_region_names_are_not_enough_to_prove_combat(self):
        frame = Image.new("RGB", (1280, 720))
        ocr = Mock()
        ocr.fields.return_value = {"area": "进入苏亚化区域"}
        evidence = arena_evidence(frame, ocr)
        self.assertTrue(evidence.reason)
        self.assertFalse(evidence.combat_active)
        ocr.fields.return_value = {"area": "第一章", "entry": "进入大世界"}
        self.assertFalse(arena_evidence(frame, ocr).reason)

    def test_exit_countdown_alongside_core_retains_its_bearing(self):
        frame = place("sunya-core.webp", (235, 182), (163, 186, 222))
        ocr = Mock()
        ocr.fields.return_value = {"entry": "即将脱离战斗 3秒", "area": "苏亚化区域"}
        evidence = arena_evidence(frame, ocr)
        self.assertTrue(evidence.combat_active)
        self.assertEqual(evidence.keys, ("S", "D"))

    def test_exit_countdown_is_visible_with_other_encounter_hud(self):
        frame = place("arena-boss-hud.webp", (370, 45))
        frame.paste(sample("sunya-wave-challenge.webp"), (8, 160))
        ocr = Mock()
        ocr.fields.return_value = {"notice": "即将脱离战斗 2秒"}
        self.assertTrue(exit_countdown(frame, ocr))
        ocr.fields.return_value = {"challenge": "离开战斗区域", "notice": "继续挑战"}
        self.assertFalse(exit_countdown(frame, ocr))

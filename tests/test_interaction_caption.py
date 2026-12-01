import base64
import itertools
import json
import unittest
from pathlib import Path

from PIL import Image

from merchant.interaction_caption import PREFIX, caption_signature, same_caption


FIXTURES = Path(__file__).parent / "fixtures"


def hud(crop):
    frame = Image.new("RGB", (2560, 1440), (65, 72, 61))
    with Image.open(FIXTURES / crop) as image:
        frame.paste(image, (1390, 714))
    return frame


class InteractionCaptionReplay(unittest.TestCase):
    def test_real_native_small_tree_matches_selected_and_lower_regular_rows(self):
        desktop = hud("hardwood-paipai-three.png")
        small = Image.new("RGB", (1024, 576))
        # This actual small-client frame has a tree trunk directly behind the text.
        with Image.open(FIXTURES / "interaction-paipai-small.png") as image:
            small.paste(image, (552, 280))
        rows = [
            caption_signature(frame, offset)
            for frame in (desktop, small)
            for offset in (0, 72, 144)
        ]
        for token in rows:
            self.assertTrue(token.startswith(PREFIX))
            self.assertEqual(token, json.loads(json.dumps(token)))
        for a, b in itertools.product(rows, repeat=2):
            self.assertTrue(same_caption(a, b))

    def test_shrubs_and_other_trees_are_distinct_from_selected_felling_row(self):
        mixed = hud("wood-xinye-shrub.webp")
        xinye = caption_signature(mixed)
        self.assertTrue(same_caption(xinye, caption_signature(mixed, 72)))
        self.assertTrue(
            same_caption(xinye, caption_signature(hud("wood-xinye-two.webp"), 72))
        )
        other = [
            caption_signature(mixed, 144),
            caption_signature(hud("hardwood-autumn-axe.png")),
            caption_signature(hud("hardwood-paipai.png")),
            caption_signature(hud("wood-axe-interaction.png")),
            caption_signature(hud("mining-prompt.webp")),
            caption_signature(hud("flax-interaction.png")),
        ]
        for a, b in itertools.combinations([xinye, *other], 2):
            self.assertIsNotNone(a)
            self.assertIsNotNone(b)
            self.assertFalse(same_caption(a, b))

    def test_one_changed_glyph_with_same_prefix_and_suffix(self):
        original = hud("wood-xinye-shrub.webp")
        different = original.copy()
        # Keep both outer characters, the tool icon, paper and selected F row.
        box = (1634, 744, 1658, 773)
        different.paste(hud("hardwood-autumn-axe.png").crop(box), box[:2])
        a, b = caption_signature(original), caption_signature(different)
        self.assertIsNotNone(b)
        self.assertFalse(same_caption(a, b))
        self.assertFalse(same_caption(b, a))

    def test_blank_row_background_and_unreadable_page_have_no_signature(self):
        row = hud("wood-xinye-two.webp")
        row.paste((228, 232, 221), (1603, 737, 1900, 780))
        self.assertIsNone(caption_signature(row))
        self.assertIsNone(caption_signature(Image.new("RGB", (255, 80), "white")))
        for name in ("near-field-0615.jpg", "enemy-bearings-field.webp"):
            with self.subTest(name=name), Image.open(FIXTURES / name) as world:
                for offset in (0, 72, 144):
                    self.assertIsNone(caption_signature(world, offset))

    def test_actual_letters_without_the_resource_action_glyph_are_ignored(self):
        field = hud("hardwood-paipai-three.png")
        field.paste((225, 233, 229), (1528, 730, 1599, 793))
        self.assertIsNone(caption_signature(field))
        self.assertIsNotNone(caption_signature(field, 72))
        # The live map overlap menu puts real material names at the same
        # coordinates, but displays catalogue portraits rather than an F icon.
        path = (
            FIXTURES.parents[1] / "data/calibration/terrain-live-022331/frame-004.jpg"
        )
        if path.is_file():
            with Image.open(path) as menu:
                for offset in (0, 72, 144):
                    self.assertIsNone(caption_signature(menu, offset))

    def test_corrupt_or_constant_serialized_signatures_never_match(self):
        valid = caption_signature(hud("flax-interaction.png"))
        for invalid in (
            None,
            "月麻",
            PREFIX,
            PREFIX + "/" * 50,
            PREFIX + "?" * 216,
            PREFIX + base64.b64encode(bytes(162)).decode("ascii"),
            PREFIX + "A" * 4000,
        ):
            self.assertFalse(same_caption(valid, invalid))
            self.assertFalse(same_caption(invalid, invalid))


if __name__ == "__main__":
    unittest.main()

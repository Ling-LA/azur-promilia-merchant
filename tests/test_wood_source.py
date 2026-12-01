import unittest

from PIL import Image, ImageDraw

from merchant.vision import ROOT
from merchant.window import normalize_frame
from merchant.wood_source import resource_interaction_icon, wood_source_caption


def interaction(name):
    frame = Image.new("RGB", (2560, 1440), (65, 72, 61))
    with Image.open(ROOT / "tests" / "fixtures" / name) as crop:
        frame.paste(crop, (1390, 714))
    return frame


class WoodSourceCaptionTests(unittest.TestCase):
    def test_real_names_and_other_selected_rows_at_six_widths(self):
        for file, expected in (
            ("hardwood-paipai.png", "派派树"),
            ("hardwood-autumn-axe.png", "秋橡树"),
            ("wood-xinye-two.webp", "欣叶树"),
            ("wood-axe-interaction.png", None),  # 悠荡树
            ("flax-interaction.png", None),
        ):
            original = interaction(file)
            for width in (2560, 1920, 1600, 1280, 1024, 960):
                with self.subTest(file=file, width=width):
                    small = original.resize(
                        (width, width * 9 // 16), Image.Resampling.LANCZOS
                    )
                    self.assertEqual(
                        wood_source_caption(normalize_frame(small)), expected
                    )

    def test_only_returns_the_caption_from_the_requested_row(self):
        rows = interaction("hardwood-paipai-three.png")
        for offset in (0, 72, 144):
            self.assertEqual(wood_source_caption(rows, offset), "派派树")
        self.assertIsNone(wood_source_caption(rows, 216))
        flax = interaction("flax-interaction.png")
        rows.paste(flax.crop((1390, 714, 1900, 800)), (1390, 714))
        self.assertIsNone(wood_source_caption(rows))
        self.assertEqual(wood_source_caption(rows, 72), "派派树")

    def test_independent_small_client_recording(self):
        path = ROOT / "data/calibration/latest-hardwood-near.jpg"
        if not path.exists():
            self.skipTest("本机没有该次小窗口原始录像帧")
        with Image.open(path) as image:
            self.assertEqual(image.size, (1024, 576))
            frame = normalize_frame(image)
        for offset in (0, 72, 144):
            self.assertEqual(wood_source_caption(frame, offset), "派派树")

    def test_unknown_glyph_longer_name_and_empty_rows(self):
        autumn = interaction("hardwood-autumn-axe.png")
        # Only the left radical of 橡 is covered. The two surrounding characters
        # and the remaining strokes of the middle character are still present.
        partial = autumn.copy()
        partial.paste((230, 230, 230), (1633, 744, 1645, 772))
        self.assertIsNone(wood_source_caption(partial))
        longer = autumn.copy()
        longer.paste(autumn.crop((1657, 745, 1680, 771)), (1680, 745))
        self.assertIsNone(wood_source_caption(longer))
        self.assertIsNone(wood_source_caption(Image.new("RGB", (2560, 1440), "white")))

    def test_other_tree_products_and_menus(self):
        for file in (
            "fruit-tree.png",  # 红果, with an actual axe icon.
            "wood-ground.png",  # 悠荡树, with an actual axe icon.
            "wood-track.png",  # 香蒲绒, with two 月麻 rows below it.
            "menu.png",
            "current-route-check.jpg",
        ):
            path = ROOT / "data" / "calibration" / file
            if not path.exists():
                continue
            with self.subTest(file=file), Image.open(path) as image:
                frame = normalize_frame(image)
                for offset in (0, 72, 144):
                    self.assertIsNone(wood_source_caption(frame, offset))


class ResourceInteractionIconTests(unittest.TestCase):
    def test_independent_mixed_list_has_two_axes_and_one_shrub(self):
        frame = interaction("wood-xinye-shrub.webp")
        two_rows = interaction("wood-xinye-two.webp")
        for width in (2560, 1920, 1280, 960):
            for source, expected in (
                (frame, (("欣叶树", "axe"), ("欣叶树", "axe"), (None, "pickup"))),
                (two_rows, (("欣叶树", "axe"), ("欣叶树", "axe"), (None, ""))),
            ):
                resized = normalize_frame(source.resize((width, width * 9 // 16)))
                for index, result in enumerate(expected):
                    with self.subTest(width=width, index=index, result=result):
                        dy = 72 * index
                        self.assertEqual(
                            (
                                wood_source_caption(resized, dy),
                                resource_interaction_icon(resized, dy),
                            ),
                            result,
                        )

    def test_pickup_axe_and_mine_rows_at_six_resolutions(self):
        for file, icon in (
            ("hardwood-paipai.png", "pickup"),
            ("flax-interaction.png", "pickup"),
            ("wood-axe-interaction.png", "axe"),
            ("hardwood-autumn-axe.png", "axe"),
            ("mining-prompt.webp", "pickaxe"),
        ):
            frame = interaction(file)
            for width in (960, 1024, 1280, 1600, 1920, 2560):
                with self.subTest(file=file, width=width):
                    resized = normalize_frame(frame.resize((width, width * 9 // 16)))
                    self.assertEqual(resource_interaction_icon(resized), icon)

    def test_other_glyph_on_a_genuine_f_prompt_is_unknown(self):
        original = interaction("wood-xinye-two.webp")
        # Synthetic alternative symbols on the original selected F row. The
        # surrounding coordinates, tree caption and second axe row stay valid.
        for symbol in ("speech", "destination", "blank", "unrelated_f"):
            frame = original.copy()
            draw = ImageDraw.Draw(frame)
            draw.rectangle((1532, 735, 1582, 780), fill=(227, 227, 229))
            blue = (83, 105, 161)
            if symbol == "speech":
                draw.rounded_rectangle((1543, 746, 1574, 767), 5, outline=blue, width=3)
                draw.polygon(((1549, 765), (1547, 775), (1559, 765)), fill=blue)
            elif symbol == "destination":
                draw.polygon(
                    ((1559, 741), (1576, 758), (1559, 777), (1542, 758)),
                    outline=blue,
                    width=4,
                )
            elif symbol == "unrelated_f":
                frame.paste(original.crop((1440, 743, 1474, 775)), (1542, 743))
            with self.subTest(symbol=symbol):
                self.assertEqual(resource_interaction_icon(frame), "")
                self.assertEqual(resource_interaction_icon(frame, 72), "axe")


if __name__ == "__main__":
    unittest.main()

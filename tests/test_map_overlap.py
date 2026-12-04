import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.map_overlap import compressed_waypoint, overlap_rows, sampling_grid
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import Reader, ROOT
from merchant.window import normalize_frame


class MapOverlapReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.nav = Navigation(None, Reader(cls.ocr))
        cls.addClassCleanup(cls.ocr.close)

    def frame(self, path):
        path = ROOT / "data/calibration" / path
        if not path.is_file():
            self.skipTest(f"缺少实拍 {path.name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_original_resolution_overlapping_waypoint_and_resource_have_distinct_actions(
        self,
    ):
        rows = overlap_rows(
            self.frame("map-overlap-feeding.png"), self.nav, item="月麻"
        )
        self.assertEqual(
            [(r.kind, r.label) for r in rows],
            [("waypoint", "帝那图姆·简易节点"), ("resource", "月麻")],
        )
        self.assertLess(abs(rows[0].xy[1] - 755), 5)
        self.assertLess(abs(rows[1].xy[1] - 829), 5)
        self.assertTrue(all(1610 < r.xy[0] < 1750 for r in rows))

    def test_compressed_capture_still_identifies_the_two_different_rows(self):
        rows = overlap_rows(
            self.frame("terrain-live-210318/frame-048.jpg"), self.nav, item="月麻"
        )
        self.assertEqual([r.kind for r in rows], ["waypoint", "resource"])
        self.assertEqual(rows[0].label, "帝那图姆·简易节点")
        self.assertEqual(rows[1].label, "月麻")
        self.assertTrue(all(1610 < r.xy[0] < 1750 for r in rows))

    def test_game_normalized_compressed_frame_has_the_exact_node_title(self):
        source = self.frame("terrain-live-210318/frame-048.jpg")
        rows = overlap_rows(normalize_frame(source), self.nav, item="月麻")
        self.assertEqual(
            [(r.kind, r.label) for r in rows],
            [("waypoint", "帝那图姆·简易节点"), ("resource", "月麻")],
        )

    def test_disagreeing_place_names_on_the_recovered_grid_stay_unresolved(self):
        source = normalize_frame(self.frame("terrain-live-210318/frame-048.jpg"))
        grid = sampling_grid(source, (1601, 737, 1820, 780))
        self.assertIsNotNone(grid)
        nav = Mock()
        nav.r.ocr.words.side_effect = [
            [("帝那图姆·简易节点",)],
            [("帝耶图姆·简易节点",)],
        ]
        self.assertIsNone(compressed_waypoint(nav, grid))

    def test_truncated_node_text_can_only_preview_an_independently_recognized_icon(
        self,
    ):
        # Re-render the two real menu rows from the 01:07 rejection at 960px,
        # where the OCR samples disagree on both the place and its suffix.
        small = Image.new("RGB", (960, 540), (71, 78, 83))
        with Image.open(ROOT / "tests/fixtures/overlap-node-compressed.png") as rows:
            small.paste(rows, (536, 255))
        screen = normalize_frame(small)
        result = overlap_rows(screen, self.nav, item="月麻")
        self.assertEqual(
            [(r.kind, r.label) for r in result],
            [("waypoint_preview", None), ("resource", "月麻")],
        )
        # The blue flax portrait in the lower row must not authorize a node
        # preview even when label OCR is unavailable for both rows.
        with patch("merchant.map_overlap.read_label", return_value=None):
            result = overlap_rows(screen, self.nav, item="月麻")
        self.assertEqual([r.kind for r in result], ["waypoint_preview", "unknown"])

    def test_two_same_resource_rows_and_no_ocr_geometry(self):
        screen = self.frame("near-target-selected.png")
        self.assertEqual(
            [r.label for r in overlap_rows(screen, self.nav)], ["月麻", "月麻"]
        )
        self.assertEqual([r.label for r in overlap_rows(screen)], [None, None])

    def test_menu_can_appear_at_other_screen_positions(self):
        # Reuse the measured row graphics, put them at a different map anchor.
        frame = self.frame("near-target-map.png")
        original = self.frame("map-overlap-feeding.png")
        shifted = frame.copy()
        box = (1465, 693, 2046, 886)
        offset = (-840, 275)
        shifted.paste(original.crop(box), (box[0] + offset[0], box[1] + offset[1]))
        rows = overlap_rows(shifted, self.nav, item="月麻")
        self.assertEqual([r.label for r in rows], ["帝那图姆·简易节点", "月麻"])
        for row, xy in zip(rows, ((1658, 755), (1674, 828))):
            self.assertLess(abs(row.xy[0] - xy[0] - offset[0]), 6)
            self.assertLess(abs(row.xy[1] - xy[1] - offset[1]), 6)

    def test_free_map_and_individual_details_do_not_have_overlap_rows(self):
        for name in ("near-target-map.png", "near-target-row.png", "waypoint-map.png"):
            with self.subTest(name=name):
                self.assertEqual(overlap_rows(self.frame(name)), ())

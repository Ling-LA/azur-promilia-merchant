import unittest
from unittest.mock import Mock

from PIL import Image, ImageChops

from merchant.field import Field, Sprite
from merchant.interaction_siblings import layout, next_sibling
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class SameSiteReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        cls.frames = []
        with Image.open(ROOT / "tests/fixtures/nearby-sibling-actions.webp") as atlas:
            for i in range(3):
                tile = atlas.crop((0, 572 * i, 545, 572 * (i + 1)))
                f = Image.new("RGB", (2560, 1440))
                f.paste(tile.crop((0, 0, 530, 162)), (1390, 714))
                f.paste(tile.crop((0, 162, 227, 390)), (56, 68))
                f.paste(tile.crop((230, 162, 545, 572)), (1110, 550))
                cls.frames.append(f)
        catalog = Image.new("RGB", (2560, 1440))
        with Image.open(ROOT / "tests/fixtures/hardwood-portrait.png") as icon:
            catalog.paste(icon, (1688, 288))
        cls.sprite = Sprite(catalog)

    def setUp(self):
        self.g = Mock()
        self.f = Field(Navigation(self.g, self.reader), Mock(), Mock())
        self.f.combat = Mock()

    def sibling(self, before, after, *, finished):
        row = self.f.resource_row(before)
        reached = dict(
            pick_row=row,
            pick_marker=self.f.marker(before, self.sprite),
            same_rows=layout(self.f, before, row),
        )
        self.f.nav.wait = Mock(return_value=(after, "world"))
        return next_sibling(
            self.f, self.sprite, reached, before, work_finished=finished
        )

    def test_real_completed_tree_promotes_only_remaining_row_after_camera_shift(self):
        before, after = self.frames[:2]
        result, checked = self.sibling(before, after, finished=True)
        self.assertTrue(checked)
        self.assertTrue(result.promoted)
        self.assertEqual(result.row, ("axe", "欣叶树"))
        self.assertEqual(
            (result.marker.x, result.marker.y, result.marker.metres), (1295, 833, 2)
        )
        option, frame, marker = result.restore(self.f, self.sprite)
        self.assertEqual(marker, result.marker)
        self.g.frame.return_value = after
        _, evidence = self.f.pick_guard(
            "硬木",
            self.sprite,
            dict(
                pick_row=option.row,
                pick_marker=marker,
                candidate_marker=option.marker,
                sibling=option,
            ),
            frame,
            option.row,
            None,
            None,
        )
        self.assertEqual(evidence["row"], ["axe", "欣叶树"])
        self.assertEqual(evidence["same_rows"], [0, 0])
        self.g.hold.assert_not_called()
        self.g.wheel.assert_not_called()

    def test_camera_shift_cannot_promote_if_work_is_incomplete_or_player_moved(self):
        before, after = self.frames[:2]
        self.assertEqual(self.sibling(before, after, finished=False), (None, True))
        moved = after.copy()
        box = (56, 68, 283, 296)
        moved.paste(ImageChops.offset(after.crop(box), 14, 2), box[:2])
        self.assertEqual(self.sibling(before, moved, finished=True), (None, True))
        self.g.hold.assert_not_called()

    def test_real_five_metre_pickup_can_promote_without_an_axe_work_bar(self):
        before = self.frames[2]
        row = self.f.resource_row(before)
        self.assertEqual(row, ("pickup", "派派树"))
        self.assertEqual(self.f.marker(before, self.sprite).metres, 5)
        self.assertEqual(layout(self.f, before, row), (0, 1))
        after = before.copy()
        after.paste("black", (1390, 794, 1920, 876))
        # Replay a vanished row and a 62 px camera shift using the same portrait.
        area = (1110, 550, 1300, 754)
        after.paste("black", area)
        after.paste(before.crop(area), (1172, 550))
        option, checked = self.sibling(before, after, finished=False)
        self.assertTrue(checked and option.promoted)
        self.assertTrue(option.still_selected(self.f, after))
        self.g.wheel.assert_not_called()
        self.g.hold.assert_not_called()

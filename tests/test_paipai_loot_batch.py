import unittest
from unittest.mock import Mock, call

from PIL import Image

from merchant.field import Field, Marker, PickupFeedback, Sprite
from merchant.interaction_siblings import layout
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class DirectPickupBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)
        fixtures = ROOT / "tests/fixtures"
        cls.before = Image.new("RGB", (2560, 1440))
        with Image.open(fixtures / "nearby-sibling-actions.webp") as atlas:
            tile = atlas.crop((0, 1144, 545, 1716))
            cls.before.paste(tile.crop((230, 162, 545, 572)), (1110, 550))
            cls.before.paste(tile.crop((0, 0, 530, 162)), (1390, 714))
        cls.after = Image.new("RGB", cls.before.size)
        with Image.open(fixtures / "paipai-after-pick-row.webp") as tile:
            cls.after.paste(tile.crop((0, 0, 530, 162)), (1390, 714))
            cls.after.paste(tile.crop((0, 162, 200, 322)), (1120, 595))
        with Image.open(fixtures / "hardwood-loot-before-after.webp") as toast:
            cls.before.paste(toast.crop((0, 0, 416, 276)), (24, 764))
            cls.after.paste(toast.crop((416, 0, 832, 276)), (24, 764))
        catalog = Image.new("RGB", cls.before.size)
        with Image.open(fixtures / "hardwood-portrait.png") as portrait:
            catalog.paste(portrait, (1688, 288))
        cls.sprite = Sprite(catalog)

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.field = Field(self.nav, Mock(), Mock())
        self.field.db.day = "2026-12-01"
        self.field.db.begin.return_value = 54
        self.field.combat = Mock()
        self.field.flying = Mock(return_value=False)
        self.screen = self.before
        self.stock = 20
        self.nav.wait = Mock(side_effect=lambda *_: (self.screen, "world"))
        self.nav.go = Mock(side_effect=AssertionError("同一批次应留在世界采集"))
        self.game.frame.side_effect = lambda: self.screen
        self.field.tracking = Mock(return_value=(self.sprite, self.stock))
        self.field.select = Mock(
            side_effect=lambda *_: (None, {"owned": str(self.stock)})
        )
        self.use_next_marker = False
        # These two HUD frames are observed. No capture following the second
        # F was supplied. Replay either a distant next marker or a stale HUD.
        self.final = self.after.copy()
        detect = self.field.marker
        self.field.marker = lambda frame, *args: (
            Marker(1470, 771, 31)
            if self.use_next_marker and frame is self.final
            else detect(frame, *args)
        )
        self.game.hold.side_effect = self.pick

    def pick(self, key, duration):
        self.assertEqual((key, duration), ("F", 0.1))
        row = self.field.resource_row(self.screen)
        self.assertEqual(row, ("pickup", "派派树"))
        if self.game.hold.call_count == 1:
            self.assertEqual(layout(self.field, self.screen, row), (0, 1))
            self.screen = self.after
            self.stock += 1
        else:
            self.assertEqual(self.game.hold.call_count, 2)
            self.assertEqual(layout(self.field, self.screen, row), (0, 0))
            self.field.db.record_gather_point.assert_called_once_with(54, 1)
            self.field.select.assert_not_called()
            self.screen = self.final
            self.stock += int(self.use_next_marker)

    def assert_one_batch(self):
        self.assertEqual(self.game.hold.call_count, 2)
        self.field.tracking.assert_called_once()
        self.field.select.assert_called_once_with("硬木")
        self.field.db.begin.assert_called_once()
        self.field.db.finish.assert_called_once()
        self.game.wheel.assert_not_called()
        self.nav.go.assert_not_called()

    def test_first_new_loot_and_second_marker_each_credit_one_without_catalog_between(
        self,
    ):
        self.use_next_marker = True
        result = self.field.gather_points("硬木", 2)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (20, 22, 2)
        )
        self.assertEqual(
            self.field.db.record_gather_point.call_args_list, [call(54, 1), call(54, 2)]
        )
        self.assert_one_batch()

    def test_old_loot_after_second_f_with_same_marker_cannot_credit_a_second_point(
        self,
    ):
        result = self.field.run("硬木", True, points=2, verify_points=True)
        self.assertEqual(
            (result["before"], result["after"], result["points"]), (20, 21, 1)
        )
        self.field.db.record_gather_point.assert_called_once_with(54, 1)
        self.assert_one_batch()

    def test_new_loot_with_inconclusive_tracking_seeks_the_next_row_in_world(self):
        self.screen = self.before.copy()
        self.screen.paste(self.after.crop((1390, 800, 1920, 877)), (1390, 800))
        self.use_next_marker = True
        detect = self.field.next_field_marker

        def feedback(*args, **kwargs):
            observed = detect(*args, **kwargs)
            return PickupFeedback.UNKNOWN if self.game.hold.call_count == 1 else observed

        def pickup(key, duration):
            self.assertEqual((key, duration), ("F", 0.1))
            self.assertEqual(layout(self.field, self.screen, ("pickup", "派派树")), (0, 0))
            self.field.select.assert_not_called()
            self.screen = self.after if self.game.hold.call_count == 1 else self.final
            self.stock += 1

        self.field.next_field_marker = feedback
        self.game.hold.side_effect = pickup
        result = self.field.gather_points("硬木", 2)
        self.assertEqual((result["points"], result["collected"]), (2, 2))
        self.assert_one_batch()

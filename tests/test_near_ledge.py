import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from merchant.field import (
    Field,
    Marker,
    NavigationStall,
    PickupFeedback,
    PickupPromptChanged,
    Sprite,
)
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class NearLedgeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        cls.reader = Reader(cls.ocr)
        fixtures = Path(__file__).parent / "fixtures"
        with Image.open(fixtures / "near-field-0615.jpg") as photo:
            cls.wall = photo.convert("RGB").resize(
                (2560, 1440), Image.Resampling.LANCZOS
            )
        # Use the real hardwood portrait from the item's detail panel in the
        # standard catalogue portrait slot to locate the same HUD sprite.
        catalogue = Image.new("RGB", cls.wall.size)
        with Image.open(fixtures / "hardwood-portrait.png") as portrait:
            catalogue.paste(portrait, (1688, 288))
        cls.sprite = Sprite(catalogue)
        observer = Field(Navigation(Mock(), cls.reader), Mock(), Mock())
        marker = observer.marker(cls.wall, cls.sprite)
        if marker is None or abs(marker.x - 1190) > 10 or abs(marker.y - 340) > 10:
            raise AssertionError(f"实拍水中墙脚未能定位硬木图标：{marker}")
        cls.x, cls.y = marker.x, marker.y
        # The 1024px capture shows 5m. The subsequent input-conditioned frames
        # replay a change of elevation and the observed ordinary Paipai F row.
        box = (cls.x - 55, cls.y - 44, cls.x + 55, cls.y + 78)
        cls.level = cls.wall.copy()
        cls.level.paste(
            cls.wall.crop(
                tuple(v + 120 if i % 2 == 0 else v for i, v in enumerate(box))
            ),
            box[:2],
        )
        cls.level.paste(cls.wall.crop(box), (1280 - 55, 700 - 44))
        cls.high_prompt, cls.level_prompt = cls.wall.copy(), cls.level.copy()
        with Image.open(fixtures / "hardwood-paipai.png") as row:
            for frame in (cls.high_prompt, cls.level_prompt):
                frame.paste(row, (1390, 714))

    def setUp(self):
        self.game = Mock()
        self.nav = Navigation(self.game, self.reader)
        self.field = Field(self.nav, Mock(), Mock())
        self.field.combat = Mock()
        self.field.tracking = Mock(return_value=(self.sprite, 56))
        self.field.select = Mock(
            side_effect=lambda item: (self.frame(), {"owned": str(56 + 2 * self.picks)})
        )
        self.field.next_field_marker = Mock(return_value=PickupFeedback.SAME)
        self.field.marker = Mock(side_effect=self.bearing)
        self.field.flying = Mock(side_effect=lambda _: self.airborne)
        self.field.takeoff = Mock(side_effect=self.takeoff)
        self.field.land = Mock(side_effect=self.land)
        self.nav.wait = Mock(side_effect=self.world)
        self.game.frame.side_effect = self.frame
        self.game.hold.side_effect = self.hold
        self.game.sleep.side_effect = self.elapse
        self.now = 0.0
        self.airborne = self.levelled = self.visible = self.blocked = False
        self.reads = self.picks = 0
        self.events = []
        self.enterContext(
            patch("merchant.field.time.monotonic", side_effect=lambda: self.now)
        )
        save = Image.Image.save

        def save_replay(image, path, *args, **kwargs):
            if (
                isinstance(path, (Path, str))
                and Path(path) == ROOT / "data/last_field_near.png"
            ):
                return
            return save(image, path, *args, **kwargs)

        self.enterContext(patch.object(Image.Image, "save", save_replay))

    def frame(self):
        if self.levelled:
            return self.level_prompt if self.visible else self.level
        return self.high_prompt if self.visible else self.wall

    def bearing(self, frame, *_):
        if frame is self.level or frame is self.level_prompt:
            return Marker(1280, 700, 3 if self.visible else 4)
        return Marker(self.x, self.y, 4 + self.reads % 2)

    def world(self, scenes):
        self.assertIn("world", scenes)
        self.reads += 1
        self.assertLess(self.reads, 65, "同一近点未能在有限画面内完成或换点")
        return self.frame(), "world"

    def elapse(self, seconds):
        self.now += seconds

    def takeoff(self, *, in_place=False):
        self.assertTrue(in_place)
        self.assertFalse(self.airborne)
        self.events.append("起飞")
        self.airborne = True

    def land(self):
        self.assertTrue(self.airborne)
        self.events.append("落地")
        self.airborne = False

    def hold(self, keys, duration, interrupt=None):
        self.elapse(duration)
        self.events.append(keys)
        if keys == "SPACE":
            self.assertTrue(self.airborne)
            if not self.blocked:
                self.levelled = True
        elif keys == "W" and self.levelled:
            self.visible = True
        elif keys == "F":
            self.assertFalse(self.airborne)
            self.assertTrue(self.visible)
            self.assertEqual(
                self.field.resource_row(self.frame()), ("pickup", "派派树")
            )
            self.picks += 1
        return False

    def gather(self):
        result = self.field.run("硬木", pick=True, points=1, target_stock=219)
        self.assertEqual((result["before"], result["after"], self.picks), (56, 58, 1))

    def test_wading_below_wall_rises_once_then_approaches_lands_and_picks(self):
        self.assertFalse(self.field.prompt(self.wall, "硬木", near=True))
        self.gather()
        self.assertEqual(
            self.events[self.events.index("起飞") :],
            ["起飞", "SPACE", "W", "落地", "F"],
        )
        self.field.takeoff.assert_called_once_with(in_place=True)
        self.field.land.assert_called_once()

    def test_obstructed_ledge_changes_to_another_hardwood_before_picking(self):
        self.blocked = True

        def different_node(field, item, sprite, *, reason, history):
            self.assertEqual((item, reason), ("硬木", "地形受阻"))
            self.assertIs(sprite, self.sprite)
            self.assertEqual(self.picks, 0)
            self.assertLessEqual(self.events.count("SPACE"), 2)
            self.assertLess(self.now, 16)
            self.events.append("换点")
            self.levelled = self.visible = True
            return True

        with patch(
            "merchant.map_target.choose_alternative", side_effect=different_node
        ) as alternate:
            self.gather()
        alternate.assert_called_once()
        self.assertEqual(self.events.count("起飞"), 1)
        self.assertLess(self.events.index("换点"), self.events.index("F"))

    def test_near_high_prompt_already_visible_lands_and_picks_immediately(self):
        self.airborne = self.visible = True
        self.gather()
        self.assertEqual(self.events, ["落地", "F"])

    def test_already_airborne_below_wall_keeps_height_until_prompt(self):
        self.airborne = True
        self.gather()
        self.assertEqual(self.events, ["SPACE", "W", "落地", "F"])

    def mounted_flax(self):
        # 6 metres, 411 reference pixels above centre on the real post-pick
        # view. The camera was looking down at the next patch of grass.
        self.airborne = True
        self.field.marker = Mock(
            side_effect=lambda *_: Marker(
                1280 if self.levelled else 1162,
                700 if self.levelled else 309,
                4 if self.visible else 6,
            )
        )
        self.field.prompt = Mock(side_effect=lambda *_args, **_kw: self.visible)
        self.field.select_prompt = Mock(return_value=False)
        self.field.candidate_pick = Mock(
            side_effect=lambda *_: ("pickup", "月麻") if self.visible else None
        )
        self.field.selected_prompt_key = Mock(return_value=False)
        self.field.cross_near_ledge = Mock(
            side_effect=AssertionError("无地形证据就升高")
        )

    def test_high_mounted_flax_flies_towards_badge_once_and_picks_in_air(self):
        self.mounted_flax()

        def advance(key, duration, interrupt):
            self.assertEqual((key, duration), ("W", 0.25))
            self.visible = True
            self.elapse(duration)
            return False

        self.game.hold.side_effect = advance
        reached = self.field.approach("月麻", self.sprite, flight=True, pick=True)
        self.assertTrue(reached["named"])
        self.assertEqual(reached["candidate_marker"].metres, 4)
        self.assertEqual(self.game.hold.call_count, 1)
        self.field.land.assert_not_called()
        self.field.takeoff.assert_not_called()

    def test_one_unsuccessful_stride_continues_same_flax_under_normal_flight(self):
        self.mounted_flax()
        self.game.turn.side_effect = lambda *_: setattr(self, "levelled", True)
        reached = self.field.approach("月麻", self.sprite, flight=True, pick=True)
        self.assertTrue(reached["named"])
        self.assertEqual(self.events, ["W", "W"])
        self.assertEqual(self.game.hold.call_args_list[0].args[:2], ("W", 0.25))
        self.assertEqual(self.game.turn.call_count, 1)
        self.field.land.assert_not_called()

    def test_missing_near_badge_after_short_flight_does_not_claim_terrain_block(self):
        self.mounted_flax()
        initial = self.field.marker.side_effect
        self.field.marker.side_effect = lambda *args: (
            None if self.events else initial(*args)
        )
        with self.assertRaises(PickupPromptChanged):
            self.field.approach("月麻", self.sprite, flight=True, pick=True)
        self.assertEqual(self.events, ["W"])
        self.field.cross_near_ledge.assert_not_called()
        self.field.land.assert_not_called()

    def test_rejected_mount_at_wall_does_not_back_away_or_retry_takeoff(self):
        self.game.hold.side_effect = None
        with self.assertRaises(NavigationStall):
            Field.takeoff(self.field, in_place=True)
        self.assertEqual(
            [c.args for c in self.game.hold.call_args_list], [("SPACE", 0.09)] * 3
        )

    def test_level_marker_keeps_walking_without_a_flight(self):
        self.levelled = True
        self.gather()
        self.assertEqual(self.events, ["W", "F"])

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.combat import CombatEncounter
from merchant.field import Field
from merchant.window import Stopped


class CollectionLanding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(Path(__file__).parent / "fixtures/combat-footing.webp") as poses:
            cls.falling, cls.standing = (
                poses.crop((0, y, 1024, y + 576)).resize((2560, 1440))
                for y in (0, 576)
            )
        cls.mounted = cls.standing.copy()
        cls.hidden = Image.new("RGB", cls.standing.size)

    def setUp(self):
        self.field = Field(Mock(), None)
        self.field.nav = Mock()
        self.field.combat = Mock()
        self.field.flying = lambda frame: frame is self.mounted
        self.clock = 0.0
        self.enterContext(patch("merchant.field.time.monotonic", side_effect=lambda: self.clock))
        self.field.g.sleep.side_effect = self.advance
        self.field.g.hold.side_effect = lambda key, duration, interrupt: self.advance(duration)

    def advance(self, seconds):
        self.clock += seconds

    def world(self, read):
        self.field.nav.wait.side_effect = lambda expected: (read(), "world")

    def test_already_on_foot_waits_for_landing_without_toggling_mount(self):
        self.world(lambda: self.falling if self.clock <= 0.5 else self.standing)
        self.field.land()
        self.assertGreaterEqual(self.clock, 0.5 + 0.85)
        self.field.nav.press.assert_not_called()
        self.field.g.hold.assert_not_called()

    def test_descent_and_one_toggle_then_waits_for_standing_pose(self):
        self.world(lambda: self.mounted if self.clock < 2.0 else (
            self.falling if self.clock < 2.5 else self.standing
        ))
        self.field.land()
        self.field.nav.press.assert_called_once_with("T")
        self.assertGreaterEqual(self.clock, 2.5 + 0.85)
        self.assertTrue(all(c.args == ("CTRL", 0.7, self.field.combat.poll)
                            for c in self.field.g.hold.call_args_list))

    def test_mount_still_visible_or_missing_skill_bar_never_allows_ground_interaction(self):
        for after in (self.mounted, self.hidden):
            with self.subTest(mounted=after is self.mounted):
                self.clock = 0.0
                self.field.nav.press.reset_mock()
                self.world(lambda: after if self.field.nav.press.called else self.mounted)
                with self.assertRaisesRegex(Stopped, "地面站稳"):
                    self.field.land()
                self.field.nav.press.assert_called_once_with("T")

    def test_encounter_during_held_descent_interrupts_before_dismount(self):
        self.world(lambda: self.mounted)
        self.field.combat.poll.side_effect = CombatEncounter()
        self.field.g.hold.side_effect = lambda key, duration, interrupt: interrupt()
        with self.assertRaises(CombatEncounter):
            self.field.land()
        self.field.combat.frame.assert_called_once_with(self.mounted)
        self.field.nav.press.assert_not_called()

from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.combat import CombatEncounter, CombatHUD
from merchant.field import Field, Marker, NavigationStall
from merchant.window import Stopped


class EncounterReplay(unittest.TestCase):
    def setUp(self):
        self.game = Mock()
        self.hud = CombatHUD(self.game, Mock())

    def sample(self, name):
        with Image.open(
            Path(__file__).parent / "fixtures" / f"combat-{name}.png"
        ) as image:
            return image.convert("RGB")

    def world(self, toolbar):
        frame = Image.new("RGB", (2560, 1440))
        frame.paste(self.sample(toolbar), self.hud.box[:2])
        return frame

    def test_combat_world_and_pre_aggro_have_distinct_hud(self):
        for name, expected in (
            ("encounter", "combat"),
            ("toolbar-world", "clear"),
            ("toolbar-flight", "clear"),
        ):
            strip = self.sample(name)
            for factor in (1, 0.75, 0.5, 0.375):
                with self.subTest(name=name, factor=factor):
                    size = tuple(round(value * factor) for value in strip.size)
                    self.assertEqual(
                        self.hud.state(strip.resize(size).resize(strip.size)), expected
                    )
        for colour in ("white", "black"):
            self.assertEqual(
                self.hud.state(Image.new("RGB", strip.size, colour)), "unknown"
            )

    def test_second_frame_rejects_flicker(self):
        battle = self.sample("encounter")
        self.game.region.side_effect = [self.sample("toolbar-world"), battle]
        self.hud.confirm(battle)
        with self.assertRaises(CombatEncounter):
            self.hud.confirm(battle)

    def test_local_overlay_does_not_turn_a_world_toolbar_into_combat(self):
        world = self.sample("toolbar-flight")
        encounter = self.sample("encounter")
        for left in (1782, 1878):
            with self.subTest(left=left):
                still_world = encounter.copy()
                x = left - self.hud.box[0]
                box = (x - 4, 7, x + 41, 49)
                still_world.paste(world.crop(box), box)
                self.assertEqual(self.hud.state(still_world), "unknown")
                self.hud.confirm(still_world)
        # A legacy crop only contains shop/home. It cannot authorize movement.
        self.assertEqual(self.hud.state(self.sample("moving-0")), "unknown")
        self.game.region.assert_not_called()

    def test_overexposed_toolbar_cannot_establish_combat(self):
        strip = self.sample("encounter")
        strip.paste("white", (0, 0, 2320 - self.hud.box[0], strip.height))
        self.assertEqual(self.hud.state(strip), "unknown")

    def test_escape_releases_keys_on_first_clear_and_waits_for_continuous_clear(self):
        active, clear = self.world("encounter"), self.world("toolbar-world")
        clock = [0.0]
        self.game.sleep.side_effect = lambda duration: clock.__setitem__(
            0, clock[0] + duration
        )
        self.game.frame.side_effect = lambda: (
            active if clock[0] < 0.30 or 0.7 <= clock[0] < 1.3 else clear
        )
        released = []

        def hold(keys, seconds, interrupt):
            deadline = clock[0] + seconds
            while clock[0] < deadline:
                self.game.sleep(min(0.065, deadline - clock[0]))
                if interrupt():
                    released.append(clock[0])
                    return True
            return False

        self.game.hold.side_effect = hold
        with patch("merchant.combat.time.monotonic", side_effect=lambda: clock[0]):
            self.hud.retreat()
        self.assertEqual(self.game.hold.call_count, 2)
        self.assertTrue(0.30 <= released[0] <= 0.365)
        self.assertTrue(1.30 <= released[1] <= 1.365)
        self.assertGreaterEqual(clock[0], 2.5)
        self.assertTrue(
            all("S" in entry.args[0] for entry in self.game.hold.call_args_list)
        )

    def test_unknown_screen_during_retreat_stops_all_movement(self):
        self.game.frame.return_value = Image.new("RGB", (2560, 1440))
        tick = iter(range(100))
        with patch("merchant.combat.time.monotonic", side_effect=lambda: next(tick)):
            with self.assertRaisesRegex(Stopped, "无法确认大世界"):
                self.hud.retreat()
        self.game.hold.assert_not_called()

    def test_retreat_stops_at_deadline_without_reversing_toward_encounter(self):
        self.game.frame.return_value = self.world("encounter")
        clock = [0.0]
        self.game.sleep.side_effect = lambda duration: clock.__setitem__(
            0, clock[0] + duration
        )

        def hold(keys, duration, interrupt):
            self.assertNotIn("W", keys)
            self.assertFalse(interrupt())
            self.game.sleep(duration)
            return False

        self.game.hold.side_effect = hold
        with patch("merchant.combat.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(Stopped, "仍未核实脱战"):
                self.hud.retreat()
        self.assertAlmostEqual(clock[0], 48.0)

    def test_visible_enemy_bearings_override_the_flight_toolbar(self):
        hud = self.world("toolbar-flight")
        self.game.frame.return_value = hud
        behind = ((-0.29, 0.96), (0.07, 1.0), (0.5, 0.87))
        with patch("merchant.combat.enemy_directions", side_effect=[behind, behind]):
            with self.assertRaises(CombatEncounter) as seen:
                self.hud.frame(hud)
        self.assertTrue(seen.exception.avoid_target)
        self.assertEqual(self.hud.escape_keys(behind), ("W",))
        self.assertEqual(self.hud.escape_keys(((1.0, 0.0),)), ("A",))
        with patch("merchant.combat.enemy_directions", side_effect=[behind, ()]):
            self.hud.frame(hud)

    def test_retreat_checks_markers_until_the_world_is_continuously_clear(self):
        clock = [0.0]
        self.game.sleep.side_effect = lambda delay: clock.__setitem__(
            0, clock[0] + delay
        )
        self.game.frame.return_value = self.world("toolbar-flight")

        def bearings(_frame):
            if clock[0] < 0.4:
                return ((0.0, 1.0),)
            return ((1.0, 0.0),) if clock[0] < 1.1 else ()

        def move(keys, duration, interrupt):
            end = clock[0] + duration
            while clock[0] < end:
                self.game.sleep(min(0.065, end - clock[0]))
                if interrupt():
                    return True
            return False

        self.game.hold.side_effect = move
        with (
            patch("merchant.combat.time.monotonic", side_effect=lambda: clock[0]),
            patch("merchant.combat.enemy_directions", side_effect=bearings),
        ):
            self.hud.retreat()
        movement = [entry.args[0] for entry in self.game.hold.call_args_list]
        self.assertIn("W", movement[0])
        self.assertIn("A", movement[-1])
        self.assertGreaterEqual(clock[0], 2.3)


class InterruptedGather(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), log=Mock())
        self.f.combat = Mock()
        self.old_observer = self.f.nav.frame_observer

    def interrupted(self):
        exc = CombatEncounter()
        exc.receipt, exc.before = 19, 3
        return exc

    def test_retrack_same_resource_and_do_not_credit_escape(self):
        self.f.collect = Mock(side_effect=[CombatEncounter(), {"collected": 1}])
        self.assertEqual(self.f.run("月麻", True), {"collected": 1})
        self.assertEqual(
            self.f.collect.call_args_list,
            [
                call(
                    "月麻",
                    True,
                    3,
                    True,
                    points=1,
                    checkpoint_at=None,
                    before_pick=None,
                    after_waypoint=False,
                )
            ]
            * 2,
        )
        self.f.combat.retreat.assert_called_once()
        self.assertIs(self.f.nav.frame_observer, self.old_observer)

    def test_work_interrupted_after_pickup_credits_only_inventory_change(self):
        self.f.collect = Mock(side_effect=self.interrupted())
        self.f.select = Mock(return_value=(None, {"owned": "5"}))
        self.assertEqual(self.f.run("软木", True)["collected"], 2)
        self.f.collect.assert_called_once()
        self.f.db.finish.assert_called_once_with(19, "verified", "战斗中断后库存 3 → 5")

    def test_combat_during_wood_work_preserves_the_original_receipt(self):
        frame = Image.new("RGB", (2560, 1440))
        self.f.g.frame.return_value = frame
        self.f.nav.wait.return_value = frame, "world"
        self.f.tracking = Mock(return_value=(None, 3))
        marker = Marker(1280, 720, 2)
        self.f.approach = Mock(
            return_value={"prompt": True, "metres": 2, "candidate_marker": marker}
        )
        self.f.marker = Mock(return_value=marker)
        self.f.prompt_key_offset = Mock(return_value=0)
        self.f.candidate_pick = Mock(return_value=("axe", "软木"))
        self.f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 2], "row": ["axe", "软木"]}
        )
        self.f.prompt = Mock(return_value=True)
        self.f.db.begin.return_value = 19

        def during_work(_):
            if self.f.g.hold.called:
                raise CombatEncounter()

        self.f.combat.frame.side_effect = during_work
        self.f.select = Mock(return_value=(None, {"owned": "5"}))
        self.assertEqual(self.f.run("软木", True)["collected"], 2)
        self.f.g.hold.assert_called_once_with("F", 0.10)
        self.f.combat.retreat.assert_called_once()
        self.f.db.finish.assert_called_once_with(19, "verified", "战斗中断后库存 3 → 5")

    @patch("merchant.field.MapEscape")
    def test_persistent_encounters_relocate_then_defer_after_verified_escape(
        self, waypoint
    ):
        self.f.collect = Mock(side_effect=CombatEncounter())
        with self.assertRaisesRegex(NavigationStall, "已脱战并暂缓"):
            self.f.run("月麻", pick=True)
        self.assertEqual(self.f.combat.retreat.call_count, 3)
        waypoint.return_value.relocate.assert_called_once()
        self.f.db.begin.assert_not_called()

    def test_unchanged_stock_cancels_old_pick_before_retry(self):
        self.f.collect = Mock(side_effect=[self.interrupted(), {"collected": 2}])
        self.f.select = Mock(return_value=(None, {"owned": "3"}))
        self.assertEqual(self.f.run("软木", True)["collected"], 2)
        self.assertEqual(self.f.select.call_count, 3)
        self.f.db.finish.assert_called_once_with(
            19, "cancelled", "脱战后三次核对 软木 库存仍为 3"
        )

    def test_user_stop_during_retreat_preserves_unresolved_pick(self):
        self.f.collect = Mock(side_effect=self.interrupted())
        self.f.combat.retreat.side_effect = Stopped("F8 已停止运行")
        with self.assertRaisesRegex(Stopped, "F8"):
            self.f.run("软木", True)
        self.f.db.finish.assert_not_called()
        self.assertIs(self.f.nav.frame_observer, self.old_observer)

from pathlib import Path
from concurrent.futures import Future
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image, ImageChops

from merchant.combat import CombatEncounter, CombatHUD, _ArenaText, _EscapePath
from merchant.arena_vision import ArenaEvidence, trial_attack_objective
from merchant.world_motion import LandingStability
from merchant.combat_skills import cooldown_skills, on_foot_skills_visible, skill_buttons
from merchant.field import Field, Marker, NavigationStall
from merchant.window import FocusLost, Game, Stopped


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

    def test_only_visible_cooldown_digits_in_the_confirmed_pc_skill_bar_skip_inputs(
        self,
    ):
        with Image.open(
            Path(__file__).parent / "fixtures" / "skill-cooldowns.webp"
        ) as strips:
            for i, expected in enumerate(({"E"}, {"E"}, {"E"}, set())):
                frame = Image.new("RGB", (1280, 720))
                frame.paste(strips.crop((0, i * 95, 205, (i + 1) * 95)), (1055, 615))
                with self.subTest(i=i):
                    self.assertEqual(cooldown_skills(frame), expected)
                    frame.paste("black", (1080, 687, 1245, 705))
                    self.assertEqual(cooldown_skills(frame), set())

    def test_trial_shows_two_skills_and_a_separate_dodge_button(self):
        frame = Image.new("RGB", (1280, 720))
        with Image.open(Path(__file__).parent / "fixtures" / "trial-foot-skills.png") as bar:
            frame.paste(bar, (1055, 615))
        self.assertEqual(skill_buttons(frame), {"E": (2322, 1318), "R": (2452, 1318)})
        frame.paste("black", (1080, 687, 1120, 705))
        self.assertEqual(skill_buttons(frame), {})

    def test_trial_requires_its_exit_objective_attack_instruction_foot_slots_and_enemy(self):
        frame = Image.new("RGB", (1280, 720))
        fixtures = Path(__file__).parent / "fixtures"
        self.game.uses_aligned_pointer = True
        with Image.open(fixtures / "trial-foot-skills.png") as bar:
            frame.paste(bar, (1055, 615))
        with Image.open(fixtures / "trial-combat-labels.png") as labels:
            frame.paste(labels.crop((0, 0, 39, 36)), (19, 17))
            frame.paste(labels.crop((39, 0, 94, 13)), (46, 200))
            self.assertFalse(trial_attack_objective(frame))
            for patch_box, position in [((39, 14, 64, 26), (72, 222)),
                                        ((39, 28, 88, 41), (136, 239))]:
                trial = frame.copy()
                trial.paste(labels.crop(patch_box), position)
                self.assertTrue(trial_attack_objective(trial))
                self.assertEqual(self.hud.observe(trial)[0], "unknown")
                trial.paste("red", (590, 308, 650, 311))
                self.assertEqual(self.hud.observe(trial)[0], "combat")
                trial.paste("black", (17, 15, 60, 55))
                self.assertEqual(self.hud.observe(trial)[0], "unknown")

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
            self.hud.resolve(CombatEncounter(arena=ArenaEvidence("首领战", ("S",))))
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
                self.hud.resolve()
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
                self.hud.resolve(CombatEncounter(arena=ArenaEvidence("首领战", ("S",))))
        self.assertAlmostEqual(clock[0], 90.0)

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

    def test_interrupt_preserves_return_heading_before_the_game_releases_walk_keys(
        self,
    ):
        frame = self.world("encounter")
        self.game.frame.return_value = frame
        self.game.held_walk = ("W", "D")
        with self.assertRaises(CombatEncounter) as seen:
            self.hud.frame(frame)
        self.assertEqual(seen.exception.return_keys, ("S", "A"))

    def test_unexplored_minimap_neither_starts_combat_nor_changes_an_ordinary_encounter(
        self,
    ):
        with Image.open(
            Path(__file__).parent / "fixtures" / "locked-exploration-map.webp"
        ) as image:
            minimap = image.resize((2 * image.width, 2 * image.height))
        world, forced = self.world("toolbar-world"), self.world("encounter")
        for frame in (world, forced):
            frame.paste(minimap, (0, 0))
        self.hud.frame(world)
        self.game.sleep.assert_not_called()
        self.game.frame.return_value = forced
        with self.assertRaises(CombatEncounter) as caught:
            self.hud.frame(forced)
        self.assertFalse(caught.exception.arena.reason)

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
            self.hud.resolve()
        movement = [entry.args[0] for entry in self.game.hold.call_args_list]
        self.assertIn("W", movement[0])
        self.assertIn("A", movement[-1])
        self.assertGreaterEqual(clock[0], 2.3)


class ArenaEscapePathTests(unittest.TestCase):
    def test_direction_sources_and_a_missing_core(self):
        self.assertEqual(_EscapePath(("A",)).choose((), ()), ("A",))
        self.assertEqual(_EscapePath(()).choose((), ()), ("S",))
        path = _EscapePath(("A",))
        self.assertEqual(path.choose((), ((0, 1),)), ("W",))
        self.assertEqual(path.choose(("S", "D"), ()), ("S", "D"))
        self.assertEqual(path.choose((), ((1, 0),)), ("S", "D"))

    def test_only_repeated_stationary_terrain_and_a_negative_countdown_allow_bounded_detours(
        self,
    ):
        frame = Image.new("RGB", (2560, 1440))
        for motion, countdown, expected in (
            ("still", False, [("A",), ("D",), ("S", "A"), ("S", "D")]),
            ("changed", False, []),
            ("unknown", False, [("A",), ("D",), ("S", "A"), ("S", "D")]),
            ("still", True, []),
        ):
            with self.subTest(motion=motion, countdown=countdown):
                path = _EscapePath(())
                path.choose(("S",), ())
                clock = [0.0]
                result = Future()
                result.set_result(countdown)
                text = Mock()
                text.check_exit.return_value = result
                turns = []
                stopped = False
                with (
                    patch(
                        "merchant.combat.time.monotonic", side_effect=lambda: clock[0]
                    ),
                    patch(
                        "merchant.combat.world_motion", return_value=Mock(state=motion)
                    ),
                ):
                    for t in range(25):
                        clock[0] = t
                        try:
                            changed = path.check_stall(frame, text)
                        except Stopped as error:
                            self.assertIn("已停止顶墙", str(error))
                            stopped = True
                            break
                        if changed:
                            turns.append(path.choose(("S",), ()))
                self.assertEqual(turns, expected)
                self.assertEqual(stopped, bool(expected))
                if countdown:
                    self.assertTrue(path.exiting)
                if motion == "changed":
                    text.check_exit.assert_not_called()

    def test_pending_countdown_read_keeps_original_heading_when_a_core_appears(self):
        path = _EscapePath(("D",))
        self.assertEqual(path.choose((), ()), ("D",))
        waiting = Future()
        text = Mock()
        text.check_exit.return_value = waiting
        self.assertEqual(path.choose(("S",), (), Mock(), text), ("D",))
        waiting.set_result(True)
        self.assertEqual(path.choose(("S",), (), Mock(), text), ("D",))
        text.check_exit.assert_called_once()

    def test_exit_countdown_starting_during_a_side_probe_keeps_that_key_held(self):
        frame = Image.new("RGB", (640, 360))
        path = _EscapePath(("S",))
        path.choose((), ())
        results = []
        for value in (False, True):
            result = Future()
            result.set_result(value)
            results.append(result)
        text = Mock()
        text.check_exit.side_effect = results
        turns = []
        with (
            patch("merchant.combat.time.monotonic") as now,
            patch("merchant.combat.world_motion", side_effect=lambda *_: Mock(
                state="changed" if path.probe else "still"
            )),
        ):
            for tick in range(25):
                now.return_value = tick * 0.5
                if path.check_stall(frame, text):
                    turns.append(path.keys)
        self.assertEqual(turns, [("A",)])
        self.assertTrue(path.exiting)
        self.assertEqual(text.check_exit.call_count, 2)

    def test_unreadable_terrain_after_a_stationary_building_never_verifies_a_detour(self):
        frame = Image.new("RGB", (640, 360))
        path = _EscapePath(("S",))
        path.choose((), ())
        checked = Future()
        checked.set_result(False)
        text = Mock()
        text.check_exit.return_value = checked
        with (
            patch("merchant.combat.time.monotonic") as now,
            patch("merchant.combat.world_motion", side_effect=lambda *_: Mock(
                state="unknown" if path.probe else "still"
            )),
            self.assertRaisesRegex(Stopped, "仍未核实"),
        ):
            for tick in range(80):
                now.return_value = tick * 0.5
                path.check_stall(frame, text)
                self.assertNotEqual(path.probe, "outward")

    def test_unknown_initial_terrain_cannot_hold_forever_when_countdown_reader_is_unavailable(self):
        frame = Image.new("RGB", (640, 360))
        busy, hung = Mock(), Mock()
        busy.check_exit.return_value = None
        hung.check_exit.return_value = Future()
        for text in (None, busy, hung):
            path = _EscapePath(("S",))
            path.choose((), ())
            with patch("merchant.combat.time.monotonic") as now, self.assertRaisesRegex(
                Stopped, "倒计时"
            ):
                for tick in range(20):
                    now.return_value = tick
                    self.assertFalse(path.check_stall(frame, text))
            self.assertEqual(path.keys, ("S",))


class EncounterActions(unittest.TestCase):
    def setUp(self):
        self.game = Mock()
        self.hud = CombatHUD(self.game, Mock())
        self.clock = 0.0
        self.game.frame.side_effect = lambda: self.clock
        self.game.sleep.side_effect = self.advance
        self.game.hold.side_effect = self.hold
        self.events = []
        self.game.tap_left.side_effect = lambda: self.events.append(
            ("attack", self.clock)
        )
        self.enterContext(
            patch("merchant.combat.time.monotonic", side_effect=lambda: self.clock)
        )
        self.evidence = self.enterContext(
            patch("merchant.combat.arena_evidence", return_value=ArenaEvidence("", ()))
        )
        self.visible_hp = self.enterContext(
            patch("merchant.combat.visible_enemy_hp", return_value=False)
        )
        self.intro = self.enterContext(
            patch("merchant.combat.battle_intro", return_value=False)
        )
        self.target = self.enterContext(
            patch("merchant.combat.enemy_hp_offset", return_value=None)
        )

    def advance(self, duration):
        self.clock += duration

    def mounted_frames(self):
        fixtures = Path(__file__).parent / "fixtures"
        with Image.open(fixtures / "combat-footing.webp") as poses:
            falling, ground = [poses.crop((0, y, 1024, y + 576)).resize((2560, 1440)) for y in (0, 576)]
        frames = []
        with Image.open(fixtures / "combat-mounted-controls.webp") as atlas:
            for row in (0, 200):
                frame = ground.copy()
                x = 0
                for left, top, right, bottom in (
                    (2250, 790, 2484, 897), (1439, 1033, 1490, 1082), (2100, 1225, 2530, 1425)
                ):
                    width = right - left
                    frame.paste(atlas.crop((x, row, x + width, row + bottom - top)), (left, top))
                    x += width
                frames.append(frame)
        return frames[0], frames[1], falling, ground

    def test_mounted_fight_descends_then_waits_for_ground_skill_bar(self):
        mounted, still_mounted, falling, ground = self.mounted_frames()
        self.hud.is_flying = Field(Mock(), None).flying
        for frame in (mounted, still_mounted):
            self.assertTrue(self.hud.is_flying(frame))
            self.assertFalse(on_foot_skills_visible(frame))
        self.assertTrue(on_foot_skills_visible(falling))
        self.assertTrue(on_foot_skills_visible(ground))
        self.game.frame.side_effect = lambda: mounted if self.clock < 1.2 else (
            still_mounted if self.clock < 2.9 else (falling if self.clock < 3.35 else ground)
        )
        self.hud.observe = lambda frame: ("combat" if self.clock < 7 else "clear", ())
        self.assertEqual(self.hud.resolve(), "fought")
        keys = [key for key, _ in self.events]
        self.assertEqual(keys[:3], ["CTRL", "CTRL", "T"])
        self.assertIn("attack", keys[3:])
        self.assertTrue(all(at >= 3.35 + 0.85 for _, at in self.events[3:]))

    def test_dismount_without_ground_hud_does_not_repeat_toggle_or_attack(self):
        mounted, _, _, _ = self.mounted_frames()
        self.hud.is_flying = Field(Mock(), None).flying
        hidden = Image.new("RGB", mounted.size)
        self.game.frame.side_effect = lambda: mounted if self.clock < 2.9 else hidden
        self.hud.observe = lambda frame: ("combat", ())
        with self.assertRaisesRegex(Stopped, "未确认角色步战技能栏"):
            self.hud.resolve()
        self.assertEqual([key for key, _ in self.events], ["CTRL", "CTRL", "T"])

    def test_first_encounter_with_skills_visible_waits_for_fall_to_end(self):
        _, _, falling, ground = self.mounted_frames()
        self.hud.is_flying = Field(Mock(), None).flying
        self.game.frame.side_effect = lambda: falling if self.clock < 1.2 else ground
        self.hud.observe = lambda frame: ("combat" if self.clock < 5 else "clear", ())
        self.assertEqual(self.hud.resolve(), "fought")
        self.assertTrue(self.events)
        self.assertTrue(all(at >= 1.2 + 0.85 for _, at in self.events))

    def test_descent_with_unreadable_terrain_never_dismounts_or_attacks(self):
        mounted, _, _, _ = self.mounted_frames()
        mounted.paste("gray", (760, 560, 1760, 1200))
        self.hud.is_flying = Field(Mock(), None).flying
        self.game.frame.side_effect = lambda: mounted
        self.hud.observe = lambda frame: ("combat" if self.clock < 5 else "clear", ())
        self.hud.resolve()
        self.assertGreater(len(self.events), 2)
        self.assertEqual({key for key, _ in self.events}, {"CTRL"})

    def test_recorded_landing_stays_ineligible_after_skills_appear(self):
        footing = LandingStability()
        times = (0.207, 0.650, 1.088, 1.526, 1.986, 2.454)
        with Image.open(Path(__file__).parent / "fixtures/combat-landing-terrain.png") as atlas:
            for index, instant in enumerate(times):
                frame = Image.new("L", (640, 360))
                frame.paste(atlas.crop((0, index * 160, 250, (index + 1) * 160)), (190, 140))
                self.assertEqual(footing.settled("on_foot", frame, instant), index == 5, instant)

    def hold(self, keys, duration, interrupt=None):
        self.events.append((keys, self.clock))
        if interrupt is None:
            self.advance(duration)
            return False
        end = self.clock + duration
        while self.clock < end:
            self.advance(min(0.065, end - self.clock))
            if interrupt():
                return True
        return False

    def test_forced_wild_encounter_uses_basic_attacks_and_all_three_skills_until_clear(
        self,
    ):
        self.hud.observe = lambda t: ("combat" if t < 6 else "clear", ())
        self.assertEqual(self.hud.resolve(), "fought")
        actions = [key for key, _ in self.events]
        self.assertIn("attack", actions)
        self.assertEqual(
            [key for key in actions if key != "attack"], ["Q", "E", "R", "Q"]
        )
        self.assertTrue(all(at < 6 for _, at in self.events))

    def test_background_fight_holds_primary_and_requires_a_cooldown_receipt_to_reuse_a_skill(self):
        self.game.uses_aligned_pointer = True
        self.visible_hp.return_value = True
        self.hud.observe = lambda t: ("combat" if t < 14 else "clear", ())
        self.game.hold_left_at.side_effect = lambda x, y, t: self.advance(t)
        self.enterContext(patch("merchant.combat.skill_buttons", return_value={"E": (2322, 1318)}))
        self.enterContext(patch("merchant.combat.cooldown_skills", return_value=set()))
        self.assertEqual(self.hud.resolve(), "fought")
        self.assertGreaterEqual(self.game.hold_left_at.call_count, 2)
        self.assertTrue(all(c == call(1250, 784, 2.0) for c in self.game.hold_left_at.call_args_list))
        self.game.click.assert_called_once_with(2322, 1318)
        self.game.hold.assert_not_called()
        self.game.tap_left.assert_not_called()

    def test_background_rechecks_target_on_the_frame_immediately_before_press(self):
        self.game.uses_aligned_pointer = True
        self.hud.observe = lambda t: ("combat" if t < 5 else "clear", ())
        self.visible_hp.side_effect = lambda _: self.visible_hp.call_count % 2 == 1
        self.enterContext(patch("merchant.combat.skill_buttons", return_value={"E": (2322, 1318)}))
        self.assertEqual(self.hud.resolve(), "fought")
        self.game.hold_left_at.assert_not_called()
        self.game.click.assert_not_called()
        self.game.hold.assert_not_called()

    def test_background_skill_is_reused_only_after_its_visible_cooldown_ends(self):
        self.game.uses_aligned_pointer = True
        self.visible_hp.return_value = True
        self.hud.observe = lambda t: ("combat" if t < 12 else "clear", ())
        self.game.hold_left_at.side_effect = lambda x, y, duration: self.advance(duration)
        used = []
        self.game.click.side_effect = lambda *_: used.append(self.clock)
        self.enterContext(patch("merchant.combat.skill_buttons", return_value={"R": (2452, 1318)}))
        self.enterContext(patch("merchant.combat.cooldown_skills",
                                side_effect=lambda t: {"R"} if used and t - used[-1] < 5 else set()))
        self.assertEqual(self.hud.resolve(), "fought")
        self.assertEqual(len(used), 2)
        self.assertGreaterEqual(used[1] - used[0], 5)
        self.assertEqual(self.game.click.call_args_list, [call(2452, 1318)] * 2)

    def test_boss_intro_precedes_every_attack_and_marker_loss_keeps_key_down(self):
        self.hud.observe = lambda t: ("combat" if t < 5 else "clear", ((1, 0),))
        self.evidence.side_effect = lambda t, *args: (
            ArenaEvidence("首领战", ("D",)) if t < 0.2 else ArenaEvidence("", ())
        )
        self.assertEqual(self.hud.resolve(), "boundary")
        self.assertEqual([key for key, _ in self.events], [("D",)])

    def test_world_terrain_stall_changes_keys_only_when_exit_countdown_is_absent(self):
        with Image.open(
            Path(__file__).parent / "fixtures" / "enemy-bearings-forest.webp"
        ) as image:
            frame = image.convert("RGB")
        self.game.frame.side_effect = None
        self.game.frame.return_value = frame
        self.hud.observe = lambda _: ("combat" if self.clock < 15 else "clear", ())
        self.hud.ocr = object()
        text = Mock()
        text.scan.side_effect = lambda *args, **kwargs: ArenaEvidence()
        for countdown, expected in (
            (True, [("D",)]),
            (False, [("D",), ("S",), ("W",), ("S", "D"), ("W", "D")]),
        ):
            with self.subTest(countdown=countdown):
                self.clock = 0.0
                self.events.clear()
                checked = Future()
                checked.set_result(countdown)
                text.check_exit.return_value = checked
                caught = CombatEncounter(
                    arena=ArenaEvidence("苏亚战场凶兽波次"), return_keys=("D",)
                )
                if countdown:
                    self.assertEqual(self.hud._resolve(caught, text), "boundary")
                else:
                    with self.assertRaisesRegex(Stopped, "已停止顶墙"):
                        self.hud._resolve(caught, text)
                self.assertEqual([keys for keys, _ in self.events], expected)

    def test_late_suya_challenge_interrupts_battle_and_reorients_when_core_is_visible(
        self,
    ):
        self.hud.observe = lambda t: ("combat" if t < 5 else "clear", ())

        def arena(t, *args):
            if 1.5 <= t < 2.5:
                return ArenaEvidence("苏亚化区域", ())
            if 3 <= t < 4:
                return ArenaEvidence("苏亚核心", ("S", "A"))
            return ArenaEvidence("", ())

        self.evidence.side_effect = arena
        self.assertEqual(self.hud.resolve(), "boundary")
        self.assertIn("attack", [key for key, at in self.events if at < 1.5])
        self.assertEqual(
            [key for key, at in self.events if at >= 1.5], [("S",), ("S", "A")]
        )

    def test_warning_turns_into_a_forced_fight_during_held_movement(self):
        def state(t):
            if t < 1:
                return "warning", ((0, 1),)
            return ("combat" if t < 4 else "clear"), ()

        self.hud.observe = state
        self.assertEqual(self.hud.resolve(), "fought")
        self.assertEqual(self.events[0][0], ("W",))
        self.assertTrue(any(key == "attack" and at >= 1 for key, at in self.events))

    def test_disabling_auto_battle_retreats_from_ordinary_forced_encounters(self):
        self.hud.auto_battle = False
        self.hud.observe = lambda t: ("combat" if t < 2 else "clear", ())
        self.assertEqual(self.hud.resolve(), "warning")
        self.assertTrue(self.events)
        self.assertTrue(all(key == ("S",) for key, _ in self.events))

    def test_warning_retreat_checks_sideways_then_outward_displacement_at_a_building(self):
        from tests.calibration_frames import open_calibration

        with open_calibration("terrain-live-111523/frame-120.jpg") as image:
            roof = image.convert("RGB").resize((640, 360))
        frames = [ImageChops.offset(roof, x, 0) for x in range(50)]
        text = Mock()
        text.scan.return_value = ArenaEvidence()
        checked = Future()
        checked.set_result(False)
        text.check_exit.return_value = checked
        self.hud.ocr = object()
        for mounted in (False, True):
            with self.subTest(mounted=mounted):
                self.clock = 0
                self.events.clear()
                self.hud.log.reset_mock()
                self.hud.is_flying = lambda _: mounted
                # Both the outward key and pure climb remain blocked under
                # this roof. Only the side probe starts moving the terrain.
                def frame():
                    side = next((at for keys, at in self.events if keys == ("A",)), None)
                    return roof if side is None else frames[min(49, int((self.clock - side) * 10))]

                def observe(_):
                    escaped = any("绕行后已连续核实" in c.args[0] for c in self.hud.log.call_args_list)
                    return ("clear" if escaped else "warning"), ()

                self.game.frame.side_effect = frame
                self.hud.observe = observe
                self.assertEqual(self.hud._resolve(None, text), "warning")
                keys = [key for key, _ in self.events]
                self.assertEqual(keys[0], ("S",))
                self.assertIn(("A",), keys)
                self.assertIn(("S", "A"), keys)
                self.assertEqual(("SPACE",) in keys, mounted)
                self.assertLess(keys.index(("A",)), keys.index(("S", "A")))

    def test_textureless_wall_and_jittering_enemy_bearings_stop_ordinary_retreat(self):
        frame = Image.new("RGB", (640, 360))
        self.game.frame.side_effect = None
        self.game.frame.return_value = frame
        self.hud.observe = lambda _: (
            "warning", ((0.70, -0.71),) if int(self.clock * 3) % 2 else ((0, -1),)
        )
        text = Mock()
        text.scan.return_value = ArenaEvidence()
        checked = Future()
        checked.set_result(False)
        text.check_exit.return_value = checked
        self.hud.ocr = object()
        with self.assertRaisesRegex(Stopped, "已停止顶墙"):
            self.hud._resolve(None, text)
        self.assertLess(self.clock, 24)
        self.assertGreaterEqual(text.check_exit.call_count, 4)
        self.assertFalse(any("已连续核实向外" in c.args[0] for c in self.hud.log.call_args_list))

    def test_verified_cooldown_skips_to_the_next_skill_and_all_cooling_uses_primary(
        self,
    ):
        self.hud.observe = lambda t: ("combat" if t < 6 else "clear", ())
        with patch("merchant.combat.cooldown_skills", return_value={"E"}):
            self.assertEqual(self.hud.resolve(), "fought")
        self.assertEqual(
            [key for key, _ in self.events if key != "attack"], ["Q", "R", "Q", "R"]
        )
        self.events.clear()
        self.clock = 0.0
        with patch("merchant.combat.cooldown_skills", return_value={"Q", "E", "R"}):
            self.assertEqual(self.hud.resolve(), "fought")
        self.assertTrue(self.events)
        self.assertTrue(all(key == "attack" for key, _ in self.events))

    def test_slow_windows_ocr_yields_the_hold_callback_and_does_not_block_f8(self):
        release, finished = Event(), Event()

        def slow(frame, ocr):
            try:
                release.wait(2)
                return ArenaEvidence()
            finally:
                finished.set()

        self.evidence.side_effect = slow
        reader = _ArenaText(self.game, object())
        try:
            start = perf_counter()
            self.assertIsNone(reader.scan(1, holding=True))
            self.assertLess(perf_counter() - start, 0.5)
            self.game.check.side_effect = Stopped("F8")
            with self.assertRaisesRegex(Stopped, "F8"):
                reader.scan(2)
            self.assertEqual(self.evidence.call_count, 1)
        finally:
            release.set()
            reader.close()
            finished.wait(2)

    def test_fading_battle_banner_can_bridge_to_first_combo_but_passive_hp_times_out(
        self,
    ):
        self.visible_hp.return_value = True
        self.hud.observe = lambda t: ("clear", ())
        self.assertEqual(self.hud.resolve(CombatEncounter(intro_time=0.0)), "fought")
        self.assertTrue(self.events)
        self.assertEqual(len(self.events), 1)
        self.assertTrue(all(at < 3.0 for _, at in self.events))

        self.events.clear()
        self.assertEqual(self.hud.resolve(CombatEncounter()), "clear")
        self.assertEqual(self.events, [])

    def test_restored_world_toolbar_stops_attacks_even_with_another_visible_hp_bar(
        self,
    ):
        self.visible_hp.return_value = True
        self.hud.observe = lambda t: ("combat" if t < 5.7 else "clear", ())
        self.assertEqual(self.hud.resolve(CombatEncounter(intro_time=0.0)), "fought")
        self.assertTrue(all(at < 5.7 for _, at in self.events))
        self.assertLess(self.clock, 7.4)

    def test_visible_exit_countdown_keeps_the_same_key_held_on_a_restored_toolbar(self):
        self.hud.ocr = object()
        self.hud.observe = lambda t: ("combat" if t < 0.8 else "clear", ())

        def evidence(t, ocr=None):
            if 0.8 <= t < 2.8 and ocr is not None:
                return ArenaEvidence("即将脱离战斗", (), combat_active=True)
            return ArenaEvidence()

        self.evidence.side_effect = evidence
        hint = CombatEncounter(
            arena=ArenaEvidence("首领血条", ("D",), combat_active=True)
        )
        self.assertEqual(self.hud.resolve(hint), "boundary")
        self.assertEqual([key for key, _ in self.events], [("D",)])
        self.assertGreaterEqual(self.clock, 4.0)

    def test_stop_during_auto_battle_propagates_without_more_input(self):
        self.hud.observe = lambda t: ("combat", ())
        self.game.tap_left.side_effect = Stopped("F8")
        with self.assertRaisesRegex(Stopped, "F8"):
            self.hud.resolve()
        self.game.tap_left.assert_called_once()
        self.game.hold.assert_not_called()

    def test_entry_animation_waits_for_delayed_boss_health_before_first_attack(self):
        self.intro.side_effect = lambda t: t < 2
        self.hud.observe = lambda t: ("combat" if t < 4 else "clear", ())
        self.evidence.side_effect = lambda t, *args: (
            ArenaEvidence("首领血条", (), True) if t >= 2 else ArenaEvidence()
        )
        self.assertEqual(self.hud.resolve(), "boundary")
        self.assertEqual([key for key, _ in self.events], [("S",)])

    def test_visible_enemy_in_front_overrides_a_second_enemy_behind(self):
        self.target.side_effect = lambda t: -0.75 if t < 1.5 else 0.0
        self.hud.observe = lambda t: ("combat" if t < 4 else "clear", ((1, 1),))
        self.assertEqual(self.hud.resolve(), "fought")
        self.assertLess(self.game.turn.call_args.args[0], 0)
        self.assertIn("W", [key for key, _ in self.events])

    def test_repeated_unconfirmed_result_expires_the_fight(self):
        self.hud.observe = lambda t: ("combat", ())
        with self.assertRaisesRegex(Stopped, "自动战斗超时"):
            self.hud.resolve()
        self.assertLess(self.clock, 91)

    def test_focus_loss_during_primary_attack_releases_button_without_moving_cursor(
        self,
    ):
        game = Mock()
        game.rect.return_value = (0, 0, 2560, 1440)
        game.sleep.side_effect = FocusLost("游戏失去焦点")
        with (
            patch("merchant.window.user32.GetCursorPos", return_value=True),
            patch("merchant.window.send") as send,
            self.assertRaises(FocusLost),
        ):
            Game.tap_left(game)
        self.assertEqual([c.args[0].flags for c in send.call_args_list], [2, 4])
        game.move.assert_not_called()


class InterruptedGather(unittest.TestCase):
    def setUp(self):
        self.f = Field(Mock(), Mock(), log=Mock())
        self.f.combat = Mock()
        self.f.combat.resolve.return_value = "warning"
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
        self.f.combat.resolve.assert_called_once()
        self.assertIs(self.f.nav.frame_observer, self.old_observer)

    @patch("merchant.field.MapEscape")
    def test_cleared_wild_monsters_do_not_blacklist_or_relocate_the_gather_point(
        self, escape
    ):
        self.f.combat.resolve.return_value = "fought"
        self.f.collect = Mock(
            side_effect=[
                CombatEncounter(avoid_target=True),
                CombatEncounter(avoid_target=True),
                {"collected": 1},
            ]
        )
        self.assertEqual(self.f.run("月麻", True), {"collected": 1})
        self.assertNotIn("月麻", self.f.unsafe_items)
        escape.assert_not_called()
        self.assertTrue(
            all(not c.kwargs["after_waypoint"] for c in self.f.collect.call_args_list)
        )

    def test_boundary_even_without_enemy_bearings_reselects_route(self):
        self.f.combat.resolve.return_value = "boundary"
        self.f.collect = Mock(side_effect=[CombatEncounter(), {"collected": 1}])
        self.f.run("月麻", True)
        self.assertIn("月麻", self.f.unsafe_items)
        self.assertTrue(self.f.collect.call_args.kwargs["avoid_hotspot"])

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
        self.f.combat.resolve.assert_called_once()
        self.f.db.finish.assert_called_once_with(19, "verified", "战斗中断后库存 3 → 5")

    @patch("merchant.field.MapEscape")
    def test_persistent_encounters_relocate_then_defer_after_verified_escape(
        self, waypoint
    ):
        self.f.collect = Mock(side_effect=CombatEncounter())
        with self.assertRaisesRegex(NavigationStall, "已脱战并暂缓"):
            self.f.run("月麻", pick=True)
        self.assertEqual(self.f.combat.resolve.call_count, 3)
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
        self.f.combat.resolve.side_effect = Stopped("F8 已停止运行")
        with self.assertRaisesRegex(Stopped, "F8"):
            self.f.run("软木", True)
        self.f.db.finish.assert_not_called()
        self.assertIs(self.f.nav.frame_observer, self.old_observer)

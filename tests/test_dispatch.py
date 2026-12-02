import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from merchant.dispatch import (
    LABOR,
    RANCH,
    Candidate,
    CAPACITY_BOX,
    Dispatch,
    Entry,
    LaborFit,
    assigned_mark,
    capacity,
    first_roster,
    house_glyphs,
    house_number,
    labor_candidates,
    labor_ranking,
    portrait,
    printed_counter,
    ranch_candidates,
    read_labor_fit,
    roster_agrees,
    roster_edges,
    same_portrait,
    scroll_distance,
    RosterMoved,
    visible_bases,
)
from merchant.navigation import Navigation
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader


class DispatchReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = ROOT / "data/calibration"
        cls.ocr = OCR()
        cls.nav = Navigation(None, Reader(cls.ocr))

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def frame(self, name):
        path = self.directory / (name + ".png")
        if not path.exists():
            self.skipTest(f"需要实机样本 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_native_management_only_idle_cards_and_real_capacity(self):
        bases = [b for _, b in visible_bases(0)]
        expected = [
            (row, col)
            for row in (0, 1, 3, 4)
            for col in ((0,) if row == 0 else range(4))
        ]
        for scene, file, read, cap in [
            (
                LABOR,
                "dispatch-work-24",
                lambda f: labor_candidates(self.ocr, f, bases),
                (24, 32),
            ),
            (
                RANCH,
                "dispatch-ranch-18",
                lambda f: ranch_candidates(f, bases),
                (18, 27),
            ),
        ]:
            frame = self.frame(file)
            self.assertEqual(capacity(self.ocr, frame, scene), cap)
            cards = read(frame)
            self.assertEqual([(bases.index(c.base), c.column) for c in cards], expected)
            if scene == LABOR:
                self.assertEqual([c.scores for c in cards[-2:]], [(51, 50), (51, 47)])

    def test_31_capacity_and_recovery_of_actual_scrolled_assignment_123(self):
        frame = self.frame("dispatch-123-after")
        photo = self.frame("dispatch-123-before-portrait")
        self.assertEqual(capacity(self.ocr, frame, LABOR), (31, 32))
        runner = Mock()
        runner.r.ocr = self.ocr
        d = Dispatch(runner)
        payload = dict(
            scene=LABOR,
            house=8,
            row=7,
            column=1,
            before=30,
            capacity=32,
            portrait=base64.b64encode(zlib.compress(photo.tobytes())).decode(),
        )
        d.go_house = Mock()
        d.top = Mock(return_value=frame)
        d.advance = Mock(
            side_effect=[(frame, 134), (frame, 134), (frame, 131), (frame, 128)]
        )
        runner.nav.wait.return_value = (frame, LABOR)
        self.assertTrue(d.recover(123, payload))
        self.assertEqual(d.advance.call_count, 4)
        self.assertEqual(runner.db.finish.call_args.args[:2], (123, "verified"))
        runner.nav.click.assert_not_called()

    def test_counter_recombinations_to_full_for_both_facilities(self):
        # Keep the real panels, dividers and limits. Render the intervening
        # populations with the game's other printed numerals.
        digits = {}
        for d in range(10):
            index = d - 1 if d else 9
            glyph = house_glyphs(self.frame(f"house-houselist-{index}"))[-1]
            mask = Image.fromarray((glyph * 255).astype("uint8"))
            digits[str(d)] = mask.resize(
                (6 if d == 1 else 11, 16), Image.Resampling.LANCZOS
            )
        for scene, origin, counts, total, x, y in (
            (LABOR, "dispatch-123-after", (31, 32), 32, 37, 7),
            (RANCH, "dispatch-ranch-18", range(19, 28), 27, 41, 9),
        ):
            frame = self.frame(origin)
            bx, by, _, _ = CAPACITY_BOX[scene]
            for used in counts:
                new = frame.copy()
                ImageDraw.Draw(new).rectangle(
                    (bx + 8, by + y - 1, bx + x, by + y + 17), fill=(112, 119, 104)
                )
                left = bx + x
                for ch in reversed(str(used)):
                    m = digits[ch]
                    new.paste(
                        (255, 255, 255),
                        (left - m.width, by + y, left, by + y + m.height),
                        m,
                    )
                    left -= m.width + 2
                with self.subTest(scene=scene, used=used):
                    self.assertEqual(capacity(self.ocr, new, scene), (used, total))
                    # At minimum client size the grey slash can disappear
                    # from the fixed binary threshold. Only equal digit pairs
                    # can establish "full" independently of text OCR.
                    small = new.resize((960, 540)).resize(new.size)
                    printed = printed_counter(small.crop(CAPACITY_BOX[scene]))
                    if used == total:
                        self.assertEqual(printed, (used, total))
                    else:
                        self.assertNotEqual(printed, (total, total))

    def test_both_halves_of_a_real_counter_at_four_sizes(self):
        for name, scene, expected in (
            ("dispatch-work-24", LABOR, (24, 32)),
            ("house-post-labor_management", LABOR, (25, 32)),
            ("dispatch-123-after", LABOR, (31, 32)),
            ("dispatch-ranch-18", RANCH, (18, 27)),
        ):
            base = self.frame(name)
            for w in (2560, 1920, 1280, 960):
                with self.subTest(name=name, width=w):
                    frame = base.resize((w, w * 9 // 16)).resize(base.size)
                    self.assertEqual(capacity(self.ocr, frame, scene), expected)
                    bx, by, _, _ = CAPACITY_BOX[scene]
                    # Hide the white number while preserving the entire limit.
                    ImageDraw.Draw(frame).rectangle(
                        (bx + 5, by + 5, bx + 38, by + 24), fill=(112, 119, 104)
                    )
                    self.assertIsNone(printed_counter(frame.crop(CAPACITY_BOX[scene])))

    def test_entry_retries_unreadable_capacity_without_a_dispatch_click(self):
        good = self.frame("dispatch-123-after")
        blank = good.copy()
        ImageDraw.Draw(blank).rectangle(CAPACITY_BOX[LABOR], fill=(112, 119, 104))
        runner = Mock()
        runner.r.ocr = self.ocr
        d = Dispatch(runner)
        d.scan = Mock(return_value=[])
        runner.nav.go.return_value = blank
        runner.nav.wait.side_effect = [(blank, LABOR), (good, LABOR)]
        self.assertEqual(d.fill(LABOR)["occupied"], 31)
        self.assertEqual(runner.nav.wait.call_count, 2)
        runner.nav.click.assert_not_called()
        runner.db.begin.assert_not_called()
        with TemporaryDirectory() as temp, patch("merchant.dispatch.ROOT", Path(temp)):
            (Path(temp) / "data").mkdir()
            runner.nav.wait.side_effect = [(blank, LABOR)] * 3
            with self.assertRaisesRegex(SceneUnavailable, "连续四帧"):
                d.fill(LABOR)
            self.assertTrue((Path(temp) / "data/last_dispatch_capacity.png").is_file())
        runner.nav.click.assert_not_called()

    def test_house_glyphs_do_not_confuse_thirteen_and_fifteen(self):
        for i in range(15):
            with self.subTest(house=i + 1):
                self.assertEqual(
                    house_number(self.frame("house-houselist-" + str(i))), i + 1
                )
        empty = self.frame("house-houselist-9")
        bases = [b for _, b in visible_bases(0)]
        self.assertEqual(ranch_candidates(empty, bases), [])
        self.assertEqual(labor_candidates(self.ocr, empty, bases), [])

    def test_real_scroll_preserves_absolute_row_and_portrait(self):
        before = self.frame("house-house1-top")
        after = self.frame("house-house1-scroll3")
        shift = scroll_distance(roster_edges(before), roster_edges(after))
        self.assertEqual(shift, 134)
        self.assertEqual(scroll_distance(roster_edges(after), roster_edges(after)), 0)
        for row, base in visible_bases(shift):
            if row in (1, 3, 4):
                self.assertTrue(
                    same_portrait(
                        portrait(before, 2, 353 + 195 * row), portrait(after, 2, base)
                    )
                )

    def test_large_windowed_scroll_requires_agreement_across_columns(self):
        import numpy as np
        from PIL import Image

        # The 1.0.2 search ended at 174 pixels regardless of wheel settings.
        base = self.frame("house-house1-top").resize((1280, 720)).resize((2560, 1440))
        old = roster_edges(base)
        new = np.zeros_like(old)
        new[:-280] = old[280:]
        new[:, :125] = 0
        self.assertEqual(scroll_distance(old, new), 280)
        with self.assertRaises(RosterMoved):
            scroll_distance(old, roster_edges(Image.new("RGB", base.size)))

    def test_recovery_reanchors_without_a_second_assignment_click(self):
        frame = self.frame("dispatch-123-after")
        d = Dispatch(Mock())
        d.go_house = Mock()
        d.top = Mock(return_value=frame)
        d.advance = Mock(side_effect=[RosterMoved(), (frame, 134)])
        self.assertIsNotNone(d.show_row(LABOR, 5, 5)[1])
        self.assertEqual(d.top.call_count, 2)
        self.assertEqual([c.args[2] for c in d.advance.call_args_list], [3, 1])
        d.nav.click.assert_not_called()

    def test_already_full_house_resolves_old_action_without_attributing_a_pet(self):
        frame = self.frame("dispatch-123-after")
        runner = Mock()
        d = Dispatch(runner)
        d.show_row = Mock(side_effect=RosterMoved())
        runner.nav.wait.return_value = (frame, LABOR)
        data = portrait(frame, 2, 1133).astype("uint8").tobytes()
        payload = dict(
            scene=LABOR,
            house=5,
            row=7,
            column=2,
            before=26,
            capacity=27,
            portrait=base64.b64encode(zlib.compress(data)).decode(),
        )
        with patch(
            "merchant.dispatch.capacity", side_effect=[(27, 27), (27, 27), (26, 27)]
        ):
            self.assertFalse(d.recover(15, payload))
            runner.db.finish.assert_not_called()
        with patch("merchant.dispatch.capacity", return_value=(27, 27)):
            self.assertEqual(d.recovery_outcome(15, payload), "superseded")
        self.assertEqual(runner.db.finish.call_args.args[:2], (15, "superseded"))
        runner.nav.click.assert_not_called()

    def test_real_labor_description_compares_like_effects(self):
        frame = self.frame("house-hover-labor_management")
        candidate = Candidate(2, 1133, (51, 50))
        fit = read_labor_fit(self.nav, frame, candidate)
        self.assertEqual(fit.name, "浮云")
        self.assertEqual(fit.roles, ("浇水", "照料"))
        self.assertEqual(dict(fit.effects)[("孵化效率", "%")], 120)
        self.assertEqual(dict(fit.effects)[("采集效率", "%")], 19)
        self.assertEqual(dict(fit.effects)[("所有奇波蛋孵化时间", "秒")], 1350)
        from collections import Counter

        other = LaborFit(("照料",), ((("孵化效率", "%"), 240),))
        ranks = labor_ranking([fit, other], Counter())
        self.assertGreater(ranks[0], ranks[1])

    def test_stale_labor_popup_is_not_credited_to_the_next_pet(self):
        frame = self.frame("house-hover-labor_management")
        with self.assertRaises(SceneUnavailable):
            read_labor_fit(self.nav, frame, Candidate(1, 1133, ()))
        from PIL import ImageDraw

        ImageDraw.Draw(frame).rectangle((970, 298, 1186, 474), fill="white")
        with self.assertRaises(SceneUnavailable):
            read_labor_fit(self.nav, frame, Candidate(2, 1133, ()))

    def test_confirmed_real_assignment_never_replays_click_on_recovery(self):
        before = self.frame("house-pre-labor_management")
        after = self.frame("house-post-labor_management")
        self.assertEqual(capacity(self.ocr, before, LABOR), (24, 32))
        self.assertEqual(capacity(self.ocr, after, LABOR), (25, 32))
        self.assertFalse(assigned_mark(before, 526, 1133))
        self.assertTrue(assigned_mark(after, 526, 1133))
        runner = Mock()
        runner.r.ocr = self.ocr
        dispatch = Dispatch(runner)
        photo = portrait(before, 2, 1133).astype("uint8").tobytes()
        payload = dict(
            scene=LABOR,
            house=1,
            row=4,
            column=2,
            before=24,
            capacity=32,
            portrait=base64.b64encode(zlib.compress(photo)).decode(),
        )
        for frame, result in [(after, "verified"), (before, "cancelled")]:
            dispatch.show_row = Mock(return_value=(frame, 1133))
            runner.nav.wait.return_value = (frame, LABOR)
            self.assertTrue(dispatch.recover(44, payload))
            self.assertEqual(runner.db.finish.call_args.args[:2], (44, result))
        runner.nav.click.assert_not_called()

    def test_fill_uses_direct_card_click_and_verifies_both_signals(self):
        before = self.frame("house-pre-labor_management")
        after = self.frame("house-post-labor_management")
        runner = Mock()
        runner.r.ocr = self.ocr
        d = Dispatch(runner)
        candidate = Candidate(2, 1133, (51, 50))
        entry = Entry(
            1, 4, candidate, portrait(before, 2, 1133), LaborFit(("照料",), (), "浮云")
        )
        d.scan = Mock(return_value=[entry])
        d.locate = Mock(return_value=(before, candidate))
        runner.nav.go.return_value = before
        runner.nav.wait.side_effect = [(before, LABOR), (after, LABOR)]
        self.assertEqual(
            d.fill(LABOR), dict(occupied=25, capacity=32, assigned=1, complete=False)
        )
        runner.nav.click.assert_called_once_with(*candidate.point)
        self.assertEqual(runner.db.finish.call_args.args[1], "verified")

    def test_confirmed_rejected_candidate_is_not_retried_or_daily_restart(self):
        before = self.frame("house-pre-labor_management")
        runner = Mock()
        runner.r.ocr = self.ocr
        d = Dispatch(runner)
        candidate = Candidate(2, 1133, (51, 50))
        entry = Entry(
            1, 4, candidate, portrait(before, 2, 1133), LaborFit(("照料",), ())
        )
        other = Entry(1, 4, Candidate(3, 1133, ()), portrait(before, 3, 1133), None)
        d.scan = Mock(return_value=[entry, other])
        d.locate = Mock(side_effect=[(before, candidate), (before, None)])
        d.show_row = Mock(return_value=(before, 1133))
        runner.nav.go.return_value = before
        runner.nav.wait.return_value = (before, LABOR)
        self.assertEqual(d.fill(LABOR)["assigned"], 0)
        self.assertEqual(d.locate.call_count, 2)
        runner.nav.click.assert_called_once_with(*candidate.point)
        self.assertEqual(runner.db.finish.call_args.args[1], "cancelled")

    def test_all_twenty_houses_are_checked_even_with_many_empty_houses(self):
        frame = self.frame("house-houselist-0")
        runner = Mock()
        runner.r.ocr = self.ocr
        d = Dispatch(runner)
        d.go_house = Mock()
        d.top = Mock(return_value=frame)
        d.advance = Mock(return_value=(frame, 0))
        d.change_house = Mock(side_effect=[*range(2, 21), 1])
        runner.nav.wait.return_value = (frame, LABOR)
        with patch("merchant.dispatch.labor_candidates", return_value=[]):
            self.assertEqual(d.scan(LABOR), [])
        self.assertEqual(
            [c.args[1] for c in d.change_house.call_args_list], list(range(1, 21))
        )
        runner.db.begin.assert_not_called()

    def test_first_ranch_roster_tolerates_hover_badges_and_scroll_realignment(self):
        initial = self.frame("dispatch-ranch-18")
        filtered = self.frame("house-ranch-filter")
        hovered = self.frame("house-hover-ranch_management")
        scrolled = self.frame("house-house1-scroll3")
        original = first_roster(initial)
        self.assertTrue(roster_agrees(original, (filtered, hovered)))
        self.assertFalse(roster_agrees(original, (scrolled,)))
        d = Dispatch(Mock())
        d.top = Mock(side_effect=[scrolled, filtered])
        d.nav.wait.side_effect = [(scrolled, RANCH), (hovered, RANCH)]
        self.assertTrue(d.returned_to_first(RANCH, original))
        self.assertEqual(d.top.call_count, 2)

    def test_opening_ranch_scroll_settles_and_live_return_matches_it(self):
        early = self.frame("house-house1-scroll3")
        filtered = self.frame("house-ranch-filter")
        hovered = self.frame("house-hover-ranch_management")
        returned = self.frame("dispatch-ranch-returned1")
        d = Dispatch(Mock())
        d.first_pair = Mock(
            side_effect=[
                (early, early),
                (filtered, hovered),
                (hovered, filtered),
                (returned, returned),
            ]
        )
        frame, original = d.stable_first(RANCH)
        self.assertIs(frame, filtered)
        self.assertTrue(d.returned_to_first(RANCH, original))
        self.assertEqual(d.first_pair.call_count, 4)

    def test_stably_changed_roster_is_rescanned_before_any_assignment(self):
        initial = self.frame("dispatch-ranch-18")
        changed = self.frame("house-houselist-1")
        # Model a genuine roster replacement in house 1 using a different
        # real roster and its independent house-number caption.
        box = (269, 1344, 395, 1383)
        changed.paste(initial.crop(box), box)
        runner = Mock()
        d = Dispatch(runner)
        d.top = Mock(return_value=changed)
        d.nav.wait.return_value = (changed, RANCH)
        self.assertFalse(d.returned_to_first(RANCH, first_roster(initial)))
        self.assertEqual(d.top.call_count, 2)
        d.scan_once = Mock(side_effect=[None, ["new roster"]])
        self.assertEqual(d.scan(RANCH), ["new roster"])
        runner.db.begin.assert_not_called()

    def test_unchanged_house_does_not_look_like_completing_the_cycle(self):
        from merchant.navigation import SceneUnavailable

        runner = Mock()
        d = Dispatch(runner)
        d.house = Mock(return_value=13)
        with self.assertRaises(SceneUnavailable):
            d.change_house(LABOR, 13, 1)
        d.house = Mock(side_effect=[13, 13, 14])
        self.assertEqual(d.change_house(LABOR, 13, 1), 14)

    def test_verified_house_ring_uses_the_shorter_path(self):
        d = Dispatch(Mock())
        d.house = Mock(return_value=2)
        d.last_house = 20
        d.change_house = Mock(side_effect=[1, 20, 19])
        d.go_house(LABOR, 19)
        self.assertEqual(
            [c.args[1:] for c in d.change_house.call_args_list],
            [(2, -1), (1, -1), (20, -1)],
        )
        with self.assertRaises(SceneUnavailable):
            d.go_house(LABOR, 21)

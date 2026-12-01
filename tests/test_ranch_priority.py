import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.dispatch import (
    Candidate,
    Dispatch,
    RANCH,
    ranch_candidates,
    visible_bases,
)
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.ranch_priority import (
    RanchProduct,
    RanchProfile,
    RanchSurvey,
    inspect_ranch_profile,
    order_demand,
    ranch_priorities,
    ranch_rank,
    read_ranch_profile,
)
from merchant.vision import ROOT, Reader
from merchant.window import normalize_frame


class RanchPriorityReplay(unittest.TestCase):
    wolf = Candidate(0, 353, ())

    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.nav = Navigation(Mock(), Reader(ocr))

    def frame(self, name):
        path = ROOT / "data/calibration" / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少牧场实测样本 {name}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def test_actual_hover_reads_own_products_stock_and_primary(self):
        profile = read_ranch_profile(
            self.nav, self.frame("house-hover-ranch_management"), self.wolf
        )
        self.assertEqual(
            profile,
            RanchProfile(
                "乌尔·狼神降临",
                (
                    RanchProduct("兽灵之角", 1092, True),
                    RanchProduct("细密软绒", 1155, False),
                ),
                None,
            ),
        )

    def test_different_species_matches_items_counts_and_primary_at_each_size(self):
        samples = [
            (
                "house-hover-ranch_management",
                self.wolf,
                (
                    RanchProduct("兽灵之角", 1092, True),
                    RanchProduct("细密软绒", 1155, False),
                ),
            ),
            (
                "house-hover-ranch_management-332-491",
                Candidate(1, 548, ()),
                (
                    RanchProduct("锋锐利喙", 594, True),
                    RanchProduct("斑斓飞羽", 660, False),
                ),
            ),
        ]
        for filename, candidate, expected in samples:
            photo = self.frame(filename)
            for width in (2560, 1920, 1600, 1280, 960):
                with self.subTest(filename=filename, width=width):
                    frame = normalize_frame(photo.resize((width, width * 9 // 16)))
                    fit, reason = inspect_ranch_profile(self.nav, frame, candidate)
                    self.assertIsNone(reason)
                    self.assertEqual(fit.products, expected)
                    if candidate.column == 1:
                        self.assertEqual(fit.name, "长尾啾")

    def test_empty_houses_and_old_tooltip_do_not_enter_candidate_count(self):
        bases = [base for _, base in visible_bases(0)]
        for house in range(10, 16):
            self.assertEqual(
                ranch_candidates(self.frame(f"house-houselist-{house - 1}"), bases), []
            )
        frame = self.frame("dispatch-ranch-returned1")
        old = Candidate(1, 743, ())
        self.assertNotIn(old, ranch_candidates(frame, bases))
        self.assertEqual(
            inspect_ranch_profile(self.nav, frame, old), (None, "该格未出现悬停光边")
        )

    def test_a_known_icon_cannot_overrule_a_different_printed_name(self):
        frame = self.frame("house-hover-ranch_management")
        bird = self.frame("house-hover-ranch_management-332-491")
        title = (1230, 492, 1355, 529)
        frame.paste(bird.crop(title), title)
        self.assertEqual(
            inspect_ranch_profile(self.nav, frame, self.wolf),
            (None, "库存同一行的产物名称未能核对"),
        )

    def test_full_ranch_does_not_inherit_previous_facility_failures(self):
        runner = Mock()
        dispatcher = Dispatch(runner)
        dispatcher.scan = Mock()
        dispatcher.unrated = 18
        dispatcher.unrated_reasons = {"旧场所": 18}
        with patch("merchant.dispatch.capacity", return_value=(27, 27)):
            self.assertEqual(
                dispatcher.fill(RANCH),
                dict(occupied=27, capacity=27, assigned=0, complete=True),
            )
        runner.nav.click.assert_not_called()
        dispatcher.scan.assert_not_called()
        runner.g.scroll.assert_not_called()
        self.assertIn("牧场已满员 27/27", runner.log.call_args.args[0])

    def test_overlapping_scroll_views_count_each_failed_slot_once(self):
        runner = Mock()
        dispatcher = Dispatch(runner)
        source = Mock()
        dispatcher.go_house = Mock()
        dispatcher.stable_first = Mock(return_value=(source, {}))
        dispatcher.advance = Mock(side_effect=[(source, 134), (source, 0)])
        dispatcher.change_house = Mock(return_value=1)
        dispatcher.returned_to_first = Mock(return_value=True)

        def candidates(frame, rows):
            return [Candidate(0, base, ()) for base in rows]

        def failed(_, frame, candidates, report, survey):
            for c in candidates:
                report(c, "未核对主产出标记", frame)
            return {}

        with (
            patch("merchant.dispatch.ranch_candidates", candidates),
            patch("merchant.ranch_priority.ranch_priorities", failed),
        ):
            self.assertEqual(dispatcher.scan(RANCH), [])
        self.assertEqual(dispatcher.unrated, 6)
        self.assertEqual(dispatcher.unrated_reasons, {"未核对主产出标记": 6})
        source.save.assert_called_once()
        messages = [
            c.args[0]
            for c in runner.log.call_args_list
            if c.args[0].startswith("牧场未评分")
        ]
        self.assertEqual(len(messages), 6)
        for row, note in enumerate(messages, 1):
            self.assertIn(f"小屋1号第{row}行第1列", note)

    def test_absent_wrong_candidate_caretaker_and_labor_are_rejected(self):
        for name in ("house-ranch-filter", "ranch", "house-hover-labor_management"):
            with self.subTest(name=name):
                self.assertIsNone(
                    read_ranch_profile(self.nav, self.frame(name), self.wolf)
                )
        frame = self.frame("house-hover-ranch_management")
        self.assertIsNone(read_ranch_profile(self.nav, frame, Candidate(1, 353, ())))
        # The correct card is lit, but this tooltip portrait belongs to a
        # different creature. A previous tooltip must not be attributed to it.
        frame.paste(frame.crop((435, 210, 651, 388)), (1075, 208))
        self.assertIsNone(read_ranch_profile(self.nav, frame, self.wolf))

    def test_hover_retries_during_animation_without_clicks_or_board_reads(self):
        shown, blank = (
            self.frame("house-hover-ranch_management"),
            self.frame("house-ranch-filter"),
        )
        runner = Mock(unsolved=[])
        runner.nav = self.nav
        runner.db.today_prices.return_value = {"细密软绒": 800}
        runner.g.frame.side_effect = [blank, shown, shown, shown, shown, shown]
        other = Candidate(1, 353, ())
        rejected = Mock()
        result = ranch_priorities(runner, blank, [self.wolf, other], rejected)
        self.assertEqual(set(result), {self.wolf})
        rejected.assert_called_once_with(other, "该格未出现悬停光边", shown)
        self.assertEqual(
            runner.g.move.call_args_list, [call(*self.wolf.point), call(*other.point)]
        )
        self.assertEqual(runner.db.today_prices.call_count, 1)
        runner.g.click.assert_not_called()
        runner.board.assert_not_called()

    def test_identical_popup_on_two_real_frames_reuses_ocr_but_changed_stock_does_not(
        self,
    ):
        bird = Candidate(1, 548, ())
        same = self.frame("house-hover-ranch_management-332-491")
        still = self.frame("house-start-hover")
        wolf = self.frame("house-hover-ranch_management")
        later = self.frame("dispatch-ranch-returned1")
        survey = RanchSurvey()
        f1, _ = inspect_ranch_profile(self.nav, same, bird, survey)
        _, f2, _ = survey.panel(self.nav, still)
        self.assertEqual(f1, f2)
        self.assertEqual((survey.reads, survey.reused), (1, 1))
        self.assertEqual(
            inspect_ranch_profile(self.nav, still, bird, survey),
            (None, "该格未出现悬停光边"),
        )
        self.assertIsNone(inspect_ranch_profile(self.nav, still, self.wolf, survey)[0])
        before, _ = inspect_ranch_profile(self.nav, wolf, self.wolf, survey)
        for y in (509, 662):
            box = (1550, y - 18, 1705, y + 19)
            wolf.paste(later.crop(box), box)
        after, _ = inspect_ranch_profile(self.nav, wolf, self.wolf, survey)
        self.assertEqual([p.owned for p in before.products], [1092, 1155])
        self.assertEqual([p.owned for p in after.products], [1097, 1165])
        self.assertEqual(survey.reads, 3)

    def test_unchanged_unreadable_detail_is_rechecked_without_repeating_ocr(self):
        wolf = self.frame("house-hover-ranch_management")
        title = (1230, 492, 1355, 529)
        wolf.paste(
            self.frame("house-hover-ranch_management-332-491").crop(title), title
        )
        runner = Mock(unsolved=[])
        runner.nav = self.nav
        runner.db.today_prices.return_value = {}
        runner.g.frame.return_value = wolf
        failed = Mock()
        survey = RanchSurvey()
        self.assertEqual(
            ranch_priorities(runner, wolf, [self.wolf], failed, survey), {}
        )
        self.assertEqual(
            (survey.reads, survey.reused, survey.checked, survey.rated), (1, 3, 1, 0)
        )
        failed.assert_called_once_with(self.wolf, "库存同一行的产物名称未能核对", wolf)
        runner.g.click.assert_not_called()

    def test_lookalike_has_settlement_time_before_its_numbers_are_attributed(self):
        active = self.frame("house-hover-ranch_management")
        idle = self.frame("house-ranch-filter")
        later = self.frame("dispatch-ranch-returned1")
        bird_slot = Candidate(1, 353, ())
        tile = (42, 178, 237, 381)
        dest = (235, 178, 430, 381)
        previous = active.copy()
        previous.paste(idle.crop(tile), dest)
        hovered = previous.copy()
        hovered.paste(active.crop(tile), dest)
        hovered.paste(idle.crop(tile), tile)
        current = hovered.copy()
        for y in (509, 662):
            qty = (1550, y - 18, 1705, y + 19)
            current.paste(later.crop(qty), qty)
        runner = Mock(
            unsolved=[dict(needs=[dict(item="兽灵之角", want=1095, have=1092)])]
        )
        runner.nav = self.nav
        runner.db.today_prices.return_value = {}
        runner.g.frame.side_effect = [hovered, hovered, current]
        survey = RanchSurvey()
        survey.panel(self.nav, previous)
        fits = ranch_priorities(runner, previous, [bird_slot], survey=survey)
        self.assertFalse(fits[bird_slot][0])
        self.assertEqual(
            runner.g.sleep.call_args_list, [call(0.22), call(0.23), call(0.25)]
        )

    def test_distinct_portraits_can_finish_early_and_unlit_idle_card_gets_one_other_hover(
        self,
    ):
        bird = Candidate(1, 548, ())
        blank = self.frame("house-ranch-filter")
        wolf = self.frame("house-hover-ranch_management")
        shown = self.frame("house-hover-ranch_management-332-491")
        runner = Mock(unsolved=[])
        runner.nav = self.nav
        runner.db.today_prices.return_value = {}
        survey = RanchSurvey()
        survey.last_log = 0
        runner.g.frame.side_effect = [wolf, shown]
        self.assertEqual(
            set(ranch_priorities(runner, wolf, [self.wolf, bird], survey=survey)),
            {self.wolf, bird},
        )
        self.assertEqual(runner.g.sleep.call_args_list, [call(0.22), call(0.22)])
        self.assertIn("已查 1 只", runner.log.call_args.args[0])
        runner.g.reset_mock()
        runner.g.frame.side_effect = [blank, blank, shown]
        result = ranch_priorities(runner, blank, [bird], survey=survey)
        self.assertEqual(set(result), {bird})
        x, y = bird.point
        self.assertEqual(runner.g.move.call_args_list, [call(x, y), call(x, y + 18)])
        runner.db.today_prices.assert_called_once()
        runner.g.click.assert_not_called()


class RanchRanking(unittest.TestCase):
    @staticmethod
    def profile(main, owned, *, other="细密软绒", stock=5, bonus=None):
        return RanchProfile(
            "奇波",
            (RanchProduct(main, owned, True), RanchProduct(other, stock, False)),
            bonus,
        )

    def test_two_shared_orders_use_current_stock_and_compete_with_price(self):
        cards = [
            dict(
                needs=[
                    dict(item="兽灵之角", want=8, have=8),
                    dict(item="细密软绒", want=6, have=1),
                ]
            ),
            dict(needs=[dict(item="兽灵之角", want=10, have=10)]),
        ]
        demand = order_demand(cards)
        priced = self.profile("宝石", 2, other="蛋")
        byproduct = self.profile("宝石", 2, stock=1)
        missing = self.profile("兽灵之角", 12)
        enough = self.profile("兽灵之角", 20, other="蛋")
        prices = {"宝石": 9000}

        def rank(profile):
            return ranch_rank(profile, demand, prices)

        self.assertGreater(rank(missing), rank(byproduct))
        self.assertGreater(rank(byproduct), rank(priced))
        self.assertGreater(rank(priced), rank(enough))

    def test_unknown_stock_does_not_create_shortage_or_win_a_low_stock_tie(self):
        known = self.profile("兽灵之角", 20, other="蛋")
        unknown = self.profile("兽灵之角", None, other="蛋")
        demand = order_demand([dict(needs=[dict(item="兽灵之角", have=10, want=10)])])
        self.assertGreater(
            ranch_rank(known, demand, {}), ranch_rank(unknown, demand, {})
        )
        shortage = order_demand([dict(needs=[dict(item="兽灵之角", have=4, want=10)])])
        self.assertGreater(
            ranch_rank(unknown, shortage, {}), ranch_rank(known, shortage, {})
        )

    def test_confirmed_bonus_then_primary_price_then_low_stock(self):
        demand = order_demand([])
        expensive = self.profile("兽灵之角", 123)
        low = self.profile("兽灵之角", 3)
        cheap = self.profile("蛋", 1)
        prices = {"兽灵之角": 400, "蛋": 30}
        self.assertGreater(
            ranch_rank(expensive, demand, prices), ranch_rank(cheap, demand, prices)
        )
        self.assertGreater(
            ranch_rank(low, demand, prices), ranch_rank(expensive, demand, prices)
        )
        self.assertGreater(
            ranch_rank(replace(cheap, bonus=15), demand, prices),
            ranch_rank(expensive, demand, prices),
        )


if __name__ == "__main__":
    unittest.main()

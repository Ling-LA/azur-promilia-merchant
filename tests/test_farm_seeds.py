import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image
import numpy as np

from merchant.farm_seeds import (
    FarmSeeds,
    SeedCard,
    inventory,
    matching_slots,
    priority_state,
    slots,
    stack_selected,
    warehouse_open,
)
from merchant.home import Home
from merchant.navigation import SceneUnavailable
from merchant.strategy import policy


def replay(strip):
    with Image.open(Path(__file__).with_name("fixtures") / "farm-seeds.webp") as atlas:
        f = Image.new("RGB", (2560, 1440))
        f.paste(atlas.crop((0, 0, 205, 85)), (1180, 350))
        f.paste(atlas.crop((210, 0, 494, 74)), (1860, 1008))
        f.paste(atlas.crop((0, 85, 1208, 452)), (674, 547))
        y = 454 + 178 * strip
        f.paste(atlas.crop((0, y, 1792, y + 178)), (360, 1200))
        return f


class FarmSeedTests(unittest.TestCase):
    def test_blank_tail_rewinds_before_reporting_empty_inventory(self):
        seeds = FarmSeeds(Mock())
        page = [SeedCard(1180, 4, np.zeros(1))]
        seeds.settled_page = Mock(side_effect=[[], page])
        seeds.frame = Mock(return_value=replay(0))
        self.assertIs(seeds.readable_page(), page)
        seeds.game.drag.assert_called_once()

    def test_store_full_card_stars_and_occupied_slot_at_two_scales(self):
        for strip, expected in [
            (0, [1, 3, 1, 2, 1, 2, 3, 4]),
            (1, [1, 1, 1, 0, 0, 1, 2, 3]),
        ]:
            frame = replay(strip)
            for width in (2560, 1920, 1280):
                with self.subTest(strip=strip, width=width):
                    f = frame.resize((width, width * 9 // 16)).resize(frame.size)
                    self.assertTrue(warehouse_open(f))
                    self.assertIs(priority_state(f), True)
                    self.assertEqual(slots(f), tuple(range(1, 12)))
                    self.assertEqual([c.stars for c in inventory(f)], expected)

    def test_held_stack_is_not_skipped_as_missing_inventory(self):
        with self.assertRaisesRegex(SceneUnavailable, "拿起"):
            inventory(replay(2))

    def test_held_seed_over_bright_scenery_confirms_drag_and_blocks_scrolling(self):
        with Image.open(Path(__file__).with_name("fixtures") / "seed-held-bright-background.webp") as strip:
            after = Image.new("RGB", (2560, 1440))
            after.paste(strip, (1040, 1200))
        # The adjacent unselected seed has the same card background and footer.
        before = after.copy()
        before.paste(after.crop((1059, 1200, 1219, 1378)), (1268, 1200))
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                size = (width, width * 9 // 16)
                normal, held = (f.resize(size).resize(f.size) for f in (before, after))
                self.assertTrue(stack_selected(normal, held, 1348))
                self.assertFalse(stack_selected(normal, held, 1139))
                self.assertFalse(stack_selected(held, held, 1348))
                with self.assertRaisesRegex(SceneUnavailable, "拿起"):
                    inventory(held)

    def test_waits_for_the_carried_stack_after_drag_without_repeating_input(self):
        seeds = FarmSeeds(Mock())
        before = replay(0)
        seeds.frame = Mock(side_effect=[before, before, replay(2)])
        with patch("merchant.farm_seeds.stack_selected", side_effect=[False, False, True]):
            self.assertEqual(seeds.selected_slots(before, 1180), tuple(range(1, 12)))
        self.assertEqual(seeds.game.sleep.call_count, 2)
        seeds.game.drag.assert_not_called()

    def test_positive_portrait_match_when_game_compacts_a_new_stack(self):
        frame = replay(0)
        card = inventory(frame)[-1]
        portrait = np.asarray(frame.crop((card.x + 1, 1259, card.x + 47, 1302)))
        self.assertEqual(matching_slots(frame, slots(frame), portrait), {0})
        wrong = np.asarray(frame.crop((475 + 1, 1259, 475 + 47, 1302)))
        self.assertFalse(matching_slots(frame, slots(frame), wrong))

    def test_recorded_blue_flower_is_recognized_in_its_new_slot(self):
        frame = replay(0)
        with Image.open(Path(__file__).with_name("fixtures") / "seed-blue-flower-deposit.webp") as atlas:
            portrait = np.asarray(atlas.crop((0, 0, 46, 43)).convert("RGB"))
            frame.paste(atlas.crop((46, 0, 116, 66)), (749, 804))
        empty = set(range(12)) - {0, 6}
        self.assertEqual(matching_slots(frame, empty, portrait), {6})

    def test_search_visits_other_pages_before_using_a_lower_tier(self):
        seeds = FarmSeeds(Mock())

        def page(*ranks):
            return [SeedCard(x, rank, np.full((1,), x)) for x, rank in enumerate(ranks)]

        pages = [page(1, 1), page(2), page(1, 4)]

        def turn(current, direction):
            i = next(i for i, p in enumerate(pages) if p is current)
            return pages[min(max(i + direction, 0), len(pages) - 1)]

        seeds.turn_page = turn
        chosen, direction = seeds.next_stack(pages[1], -1, 4)
        self.assertEqual(chosen.stars, 4)
        pages[2].pop()
        chosen, _ = seeds.next_stack(pages[2], direction, 4)
        self.assertEqual(chosen.stars, 2)

    def test_full_store_and_unknown_preference_send_no_seed_input(self):
        nav = Mock()
        seeds = FarmSeeds(nav)
        seeds.frame = Mock(return_value=replay(0))
        with patch("merchant.farm_seeds.slots", return_value=()):
            self.assertEqual(seeds.fill()["补入星级"], [])
        self.assertEqual(nav.go.call_args_list, [call("seed_store"), call("farm")])
        with patch("merchant.farm_seeds.priority_state", return_value=None):
            with self.assertRaises(SceneUnavailable):
                seeds.fill()
        nav.click.assert_not_called()
        nav.g.drag.assert_not_called()

    def test_empty_bag_and_disabled_then_confirmed_game_preference(self):
        nav = Mock()
        seeds = FarmSeeds(nav)
        seeds.frame = Mock(return_value=replay(0))
        seeds.readable_page = Mock(return_value=[])
        with patch("merchant.farm_seeds.priority_state", side_effect=[False, True]):
            with patch("merchant.farm_seeds.slots", side_effect=[(8, 9), (7, 8, 9)]):
                result = seeds.fill()
        self.assertEqual(result["状态"], "背包种子已用完")
        self.assertEqual(result["剩余空位"], 3)
        nav.click.assert_called_once_with(2103, 1043)
        nav.g.drag.assert_not_called()

    def test_setting_enables_automatic_refill_independently(self):
        self.assertTrue(policy({})["daily_seeds"])
        home = Home(Mock())
        home.fill_seeds = Mock(return_value="已补种")
        cfg = dict(daily_building=False, daily_ranch=False, daily_dispatch=False)
        self.assertEqual(home.collect_daily(dict(cfg, daily_seeds=False)), {})
        self.assertEqual(
            home.collect_daily(dict(cfg, daily_seeds=True)), {"耕作小屋补种": "已补种"}
        )
        home.fill_seeds.assert_called_once_with()

import unittest
from itertools import cycle
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.field import (
    Field,
    HarvestHealth,
    Marker,
    NavigationStall,
    Sprite,
    health_bars,
)
from merchant.navigation import Navigation
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Stopped, normalize_frame


class NavigationReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ROOT / "data/calibration"
        cls.ocr = OCR()
        cls.nav = Navigation(Mock(), Reader(cls.ocr))
        cls.field = Field(cls.nav, None)

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def image(self, name):
        filename = self.base / f"{name}.png"
        if not filename.exists():
            self.skipTest("本机没有该次实机采样")
        with Image.open(filename) as f:
            return f.convert("RGB")

    def test_same_distance_different_directions(self):
        sprite = Sprite(self.image("catalog_tracked"))
        for name, x in [("world-right", 2090), ("world-center", 1300), ("flight", 700)]:
            with self.subTest(name=name):
                f = self.image(name)
                m = self.field.marker(f, sprite)
                self.assertLess(abs(m.x - x), 5)
                self.assertEqual(m.metres, 54 if name == "flight" else 43)
                self.assertEqual(self.field.flying(f), name == "flight")

    def test_catalog_identity_and_stock(self):
        for name, item, quantity, button in [
            ("catalog", "红果", "0", "追踪"),
            ("catalog_tracked", "月麻", "1", "取消追踪"),
        ]:
            state = self.field.detail(self.image(name))
            self.assertEqual(
                (state["name"], state["owned"], state["toggle"]),
                (item, quantity, button),
            )

    def test_pickup_requires_matching_name(self):
        frame = self.image("flax-prompt")
        self.assertTrue(self.field.prompt(frame, "月麻"))
        self.assertFalse(self.field.prompt(frame, "红果"))

    def test_bright_wing_selected_row_matches_only_flax(self):
        frame = self.image("flax-bright-wing")
        self.assertTrue(self.field.prompt(frame, "月麻", near=True))
        self.assertFalse(self.field.prompt(frame, "红果", near=True))

    def test_tree_work_requires_tracked_tree_and_axe(self):
        f = self.image("fruit-tree")
        self.assertFalse(self.field.prompt(f, "软木"))
        self.assertTrue(self.field.prompt(f, "软木", near=True))
        self.assertFalse(
            self.field.prompt(self.image("flax-prompt"), "软木", near=True)
        )

    def test_durability_disappearance_before_first_hit_is_not_completion(self):
        watcher = HarvestHealth([])
        for now, bars in [
            (0, []),
            (1, [(1210, 415, 87)]),
            (3, []),
            (3.1, [(1211, 415, 22)]),
            (4, []),
        ]:
            self.assertFalse(watcher.depleted(bars, now))
        self.assertTrue(watcher.depleted([], 5.1))

    def test_world_records_complete_only_after_last_hit(self):
        runs = sorted(self.base.glob("work-*"))
        if not runs:
            self.skipTest("本机没有连续挥击实机画面")
        for folder in runs[:4]:
            with self.subTest(folder=folder):
                with Image.open(folder / "before.jpg") as im:
                    watcher = HarvestHealth(health_bars(im))
                ended = None
                for frame in sorted(folder.glob("[0-9]*.jpg")):
                    at = float(frame.stem)
                    with Image.open(frame) as im:
                        if watcher.depleted(health_bars(im), at):
                            ended = at
                            break
                self.assertIsNotNone(ended)
                self.assertGreater(ended, 5)
                self.assertLess(ended, 15)
                self.assertLess(watcher.low, watcher.high)

    def test_home_and_world_scenes(self):
        for name in [
            "world",
            "menu",
            "hub",
            "buildings",
            "farm_tab",
            "farm",
            "map",
            "catalog",
        ]:
            self.assertEqual(self.nav.scene(self.image(name)), name)

    def test_native_720p_menu_and_hub_to_board(self):
        menu = normalize_frame(self.image("menu_720"))
        hub = normalize_frame(self.image("hub_720"))
        board = self.image("board-day10")
        game = Mock()
        nav = Navigation(game, self.nav.r)
        game.frame.side_effect = [menu, hub, hub, board, board]
        self.assertIs(nav.go("orders"), board)
        clicks = game.click.call_args_list
        self.assertEqual(len(clicks), 2)
        x, y = clicks[0].args
        self.assertLess(abs(x - 772), 8)
        self.assertLess(abs(y - 1342), 8)
        self.assertEqual(clicks[1], call(2054, 1286))

    def test_market_settlement_from_board_hub_or_open_summary(self):
        receipt = self.image("market_settlement")
        market = self.image("sale-done")
        for start, entry in [
            ("board-day10", (122, 1268)),
            ("hub", (413, 1130)),
            (None, None),
        ]:
            with self.subTest(start=start):
                game = Mock()
                nav = Navigation(game, self.nav.r)
                frames = [receipt, receipt, market, market]
                if entry:
                    frames.insert(0, self.image(start))
                else:
                    frames.pop(0)
                game.frame.side_effect = frames
                self.assertIs(nav.go("market"), market)
                clicks = [call(*entry)] if entry else []
                self.assertEqual(game.click.call_args_list, clicks + [call(2113, 231)])

    def test_market_settlement_requires_close_icon_and_excludes_sale_confirmation(self):
        receipt = self.image("market_settlement")
        receipt.paste((32, 32, 32), (2070, 188, 2157, 276))
        game = Mock()
        nav = Navigation(game, self.nav.r)
        game.frame.return_value = receipt
        with self.assertRaisesRegex(Stopped, "关闭按钮"):
            nav.go("market")
        game.frame.return_value = self.image("sale-confirm")
        with self.assertRaisesRegex(Stopped, "无法识别"):
            nav.go("market")
        game.click.assert_not_called()

    def test_daily_market_news_alone_or_after_settlement(self):
        settlement = self.image("market_settlement")
        news = self.image("market_news")
        market = self.image("sale-done")
        for with_settlement in (True, False):
            with self.subTest(with_settlement=with_settlement):
                game = Mock()
                nav = Navigation(game, self.nav.r)
                frames = [settlement, news] if with_settlement else []
                game.frame.side_effect = frames + [news, market, market]
                self.assertIs(nav.go("market"), market)
                clicks = [call(2113, 231)] if with_settlement else []
                self.assertEqual(game.click.call_args_list, clicks + [call(2418, 246)])

    def test_market_news_missing_close_or_stuck_cannot_repeat_clicks(self):
        news = self.image("market_news")
        game = Mock()
        nav = Navigation(game, self.nav.r)
        game.frame.return_value = news
        with patch("merchant.navigation.time.monotonic", side_effect=[0, 7]):
            with self.assertRaisesRegex(Stopped, "未进入预期界面"):
                nav.go("market")
        game.click.assert_called_once_with(2418, 246)
        game.click.reset_mock()
        news.paste((32, 32, 32), (2377, 204, 2459, 288))
        with self.assertRaisesRegex(Stopped, "关闭按钮"):
            nav.go("market")
        game.click.assert_not_called()

    def test_detours_change_direction(self):
        self.field.log = Mock()
        self.nav.g.hold.reset_mock()
        for attempt in range(1, 5):
            self.field.detour(attempt, True)
        self.assertEqual(
            [c.args[0] for c in self.nav.g.hold.call_args_list],
            [("W", "A"), ("W", "D", "SPACE"), ("W", "A", "SPACE"), ("W", "D", "CTRL")],
        )
        self.assertTrue(all(c.args[1] <= 0.75 for c in self.nav.g.hold.call_args_list))


class FieldRecovery(unittest.TestCase):
    def setUp(self):
        self.field = Field(Mock(), Mock(), Mock())
        self.field.combat.confirm = Mock()
        self.field.nav.wait.return_value = (Mock(), "world")

    def test_roof_oscillation_and_unreadable_ranges_exhaust_detours(self):
        f = self.field
        f.takeoff = Mock()
        f.flying = Mock(return_value=True)
        distances = cycle((73, None, None, 76, None, 73, None, 74))
        f.marker = Mock(side_effect=lambda *args: Marker(1280, 816, next(distances)))
        f.detour = Mock()
        with self.assertRaises(NavigationStall):
            f.approach("月麻", Mock())
        self.assertEqual([c.args[0] for c in f.detour.call_args_list], [1, 2, 3, 4])
        self.assertLess(f.marker.call_count, 100)

    def test_camera_step_exhaustion_is_a_navigation_stall(self):
        self.field.marker = Mock(return_value=Marker(2200, 720, 73))
        with self.assertRaisesRegex(NavigationStall, "步数"):
            self.field.approach("月麻", Mock(), flight=False)

    @patch("merchant.field.MapEscape")
    def test_two_verified_locations_then_retrack(self, escape):
        f = self.field
        f.check_waypoint_target = Mock()
        f.tracking = Mock(side_effect=[("old", 2), ("new", 4), ("latest", 5)])
        f.approach = Mock(
            side_effect=[
                NavigationStall(),
                NavigationStall(),
                {"prompt": False, "metres": 2},
            ]
        )
        travel = escape.return_value.relocate
        travel.side_effect = ["甲", "乙"]
        self.assertEqual(f.run("月麻")["before"], 5)
        self.assertEqual(
            travel.call_args_list,
            [call(sprite="old", excluded=set()), call(sprite="new", excluded={"甲"})],
        )
        self.assertEqual(
            f.approach.call_args_list,
            [call("月麻", s, 3, True, False) for s in ("old", "new", "latest")],
        )
        self.assertEqual(f.tracking.call_args_list, [call("月麻")] * 3)
        self.assertEqual(
            f.check_waypoint_target.call_args_list,
            [call("月麻", "new"), call("月麻", "latest")],
        )

    @patch("merchant.field.MapEscape")
    def test_no_third_teleport_on_same_node(self, escape):
        f = self.field
        f.check_waypoint_target = Mock()
        f.tracking = Mock(return_value=("sprite", 2))
        f.approach = Mock(side_effect=NavigationStall("受阻"))
        f.prompt = Mock(return_value=False)
        escape.return_value.relocate.side_effect = ["甲", "乙"]
        with (
            patch("merchant.map_target.choose_alternative", return_value=False),
            self.assertRaisesRegex(NavigationStall, "两个"),
        ):
            f.run("月麻", pick=True)
        self.assertEqual(escape.return_value.relocate.call_count, 2)
        f.db.begin.assert_not_called()

    @patch("merchant.field.MapEscape")
    def test_ambiguous_pickup_manual_stop_and_focus_loss_propagate(self, escape):
        f = self.field
        f.tracking = Mock(return_value=("sprite", 2))
        for message in ("F8 已停止运行", "游戏窗口已失去焦点", "拾取选项不清"):
            f.approach = Mock(side_effect=Stopped(message))
            with self.assertRaisesRegex(Stopped, message):
                f.run("月麻", pick=True)
        escape.assert_not_called()
        f.db.begin.assert_not_called()

    @patch("merchant.field.MapEscape")
    def test_flickering_prompt_reconfirmed_before_one_pickup(self, escape):
        f = self.field
        f.tracking = Mock(return_value=("sprite", 2))
        marker = Marker(1280, 720, 3)
        f.marker = Mock(return_value=marker)
        f.approach = Mock(
            return_value={"prompt": True, "metres": 3, "candidate_marker": marker}
        )
        f.candidate_pick = Mock(return_value=("pickup", "月麻"))
        f.prompt_key_offset = Mock(return_value=0)
        f.select_prompt = Mock(return_value=False)
        f.first_pick_evidence = Mock(
            return_value={"marker": [1280, 720, 3], "row": ["pickup", "月麻"]}
        )
        f.prompt = Mock(side_effect=[False, False, True])
        f.nav.landmark.return_value = False
        f.select = Mock(return_value=(None, {"owned": "3"}))
        self.assertEqual(f.run("月麻", pick=True)["collected"], 1)
        f.g.hold.assert_called_once_with("F", 0.10)
        f.g.turn.assert_not_called()
        escape.assert_not_called()

    @patch("merchant.field.MapEscape")
    def test_unconfirmed_prompt_stays_put(self, escape):
        f = self.field
        f.tracking = Mock(return_value=("sprite", 2))
        f.approach = Mock(
            return_value={
                "prompt": True,
                "metres": 3,
                "candidate_marker": Marker(1280, 720, 3),
            }
        )
        f.prompt = Mock(return_value=False)
        f.select_prompt = Mock(return_value=False)
        f.marker = Mock(return_value=None)
        with self.assertRaisesRegex(Stopped, "保持原位"):
            f.run("月麻", pick=True)
        f.g.hold.assert_not_called()
        f.db.begin.assert_not_called()
        escape.assert_not_called()

    @patch("merchant.field.Sprite")
    def test_tracking_waits_for_catalog_sync_without_cancelling(self, sprite):
        f = self.field
        f.select = Mock(
            side_effect=[
                (Mock(), {"toggle": t, "owned": "3"}) for t in ("追踪", "取消追踪")
            ]
        )
        f.r.ocr.fields.return_value = {"target": "月麻追踪中"}
        self.assertEqual(f.tracking("月麻"), (sprite.return_value, 3))
        f.nav.click.assert_not_called()

    @patch("merchant.field.Sprite")
    def test_after_transfer_reread_before_retry_and_cap_at_one(self, sprite):
        f = self.field
        f.nav.wait.side_effect = [
            (Mock(), "tracking_transfer"),
            (Mock(), "catalog"),
        ] * 2
        f.r.ocr.fields.return_value = {"target": ""}
        inactive = (Mock(), {"toggle": "追踪", "owned": "3"})
        active = (Mock(), {"toggle": "取消追踪", "owned": "3"})
        for confirmation, clicks in [(active, 1), (inactive, 2)]:
            with self.subTest(clicks=clicks):
                f.nav.click.reset_mock()
                f.nav.wait.side_effect = [
                    (Mock(), "tracking_transfer"),
                    (Mock(), "catalog"),
                ] * 2
                f.select = Mock(
                    side_effect=[
                        inactive,
                        inactive,
                        inactive,
                        confirmation,
                        inactive,
                        inactive,
                    ]
                )
                if clicks == 1:
                    self.assertEqual(f.tracking("月麻"), (sprite.return_value, 3))
                else:
                    with self.assertRaisesRegex(Stopped, "没有确认"):
                        f.tracking("月麻")
                self.assertEqual(
                    f.nav.click.call_args_list.count(call(1870, 1126)), clicks
                )

import tempfile
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.engine import Runner
from merchant.facility import Unavailable
from merchant.home import Home
from merchant.navigation import SceneUnavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import ROOT, Reader
from merchant.window import Stopped


class HomeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.reader = Reader(cls.ocr)

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()

    def setUp(self):
        self.game = Mock()
        self.runner = Runner(self.game, self.reader, Mock(), {}, log=Mock())
        self.home = Home(self.runner)

    def replay(self, names):
        frames = []
        for name in names:
            path = ROOT / "data/calibration" / (name + ".png")
            if not path.exists():
                self.skipTest(f"缺少实机回放 {name}")
            with Image.open(path) as frame:
                frames.append(frame.convert("RGB"))
        self.game.frame.side_effect = lambda: frames[0]
        self.game.click.side_effect = lambda *xy: frames.pop(0)
        return frames

    def test_building_and_ranch_click_only_their_own_basket(self):
        for source, point in [("building", (508, 976)), ("ranch", (2218, 1166))]:
            with self.subTest(source=source):
                self.game.click.reset_mock()
                self.replay(
                    ["hub", "home_reward", "home_level", "home-level-38", "hub"]
                )
                self.assertEqual(self.home.baskets([source]), {source: "已收取"})
                self.assertEqual(
                    self.game.click.call_args_list,
                    [call(*point), call(2474, 350), call(1990, 1012), call(1990, 1012)],
                )

    def test_daily_building_and_farm_outputs_use_real_buttons_in_one_trip(self):
        building, farm, reward = self.replay(["buildings", "farm", "home_reward"])
        self.game.frame.side_effect = [reward, building, reward, farm]
        self.game.click.side_effect = None
        self.runner.nav.go = Mock(
            side_effect={"buildings": building, "farm": farm}.__getitem__
        )
        self.home.baskets = Mock(return_value={"building": "无可收取产出"})
        with tempfile.TemporaryDirectory() as folder:
            db = Ledger(folder)
            try:
                self.home.fac.ledger = db
                self.home.fac.before_action = Mock()
                report = self.home.collect_daily(
                    {"daily_building": True, "daily_ranch": False}
                )
                self.assertEqual(
                    report,
                    {
                        "building": "无可收取产出",
                        "建筑列表": "已收取",
                        "耕作小屋": "已收取",
                    },
                )
                self.assertEqual(db.count("home_claim"), 2)
                self.assertIsNone(db.pending())
                self.assertEqual(self.home.fac.collect_home_outputs(), {})
                self.assertEqual(
                    self.runner.nav.go.call_args_list, [call("buildings"), call("farm")]
                )
                self.assertEqual(
                    self.game.click.call_args_list,
                    [
                        call(126, 1200),
                        call(2474, 350),
                        call(1850, 1302),
                        call(2474, 350),
                    ],
                )
            finally:
                db.db.close()

    def test_disabled_building_outputs_do_not_visit_cottage(self):
        self.home.baskets = Mock(return_value={"ranch": "已收取"})
        self.home.fac.collect_home_outputs = Mock()
        self.assertEqual(
            self.home.collect_daily({"daily_building": False, "daily_ranch": True}),
            {"ranch": "已收取"},
        )
        self.home.baskets.assert_called_once_with(["ranch"])
        self.home.fac.collect_home_outputs.assert_not_called()

    def test_single_step_home_check_keeps_its_original_board_return(self):
        self.home.fac.collect_home_outputs = Mock(
            side_effect=[{"buildings": True}, {"farm": False}]
        )
        self.home.fac.nav.go = Mock()
        self.assertEqual(self.home.fac.supply({}, 0), "home_claim")
        self.assertEqual(self.home.fac.supply({}, 0), "home_checked")
        self.assertEqual(
            self.home.fac.collect_home_outputs.call_args_list,
            [call(stop_after_claim=True)] * 2,
        )
        self.assertEqual(self.home.fac.nav.go.call_args_list, [call("orders")] * 2)

    def test_empty_facility_screens_send_no_collection_input(self):
        samples = {
            scene: ROOT / f"data/calibration/soak-{scene}-empty.png"
            for scene in ("buildings", "farm")
        }
        available = {scene: path for scene, path in samples.items() if path.is_file()}
        if not available:
            self.skipTest("缺少实际无产出的建筑或耕作小屋截图")
        for scene, path in available.items():
            with self.subTest(scene=scene), Image.open(path) as source:
                frame = source.convert("RGB")
                self.assertEqual(self.runner.nav.scene(frame), scene)
                self.runner.nav.go = Mock(return_value=frame)
                self.home.fac.ledger.pending.return_value = None
                self.home.fac.checked_home = set(samples) - {scene}
                self.assertEqual(self.home.fac.collect_home_outputs(), {scene: False})
                self.game.click.assert_not_called()
                self.home.fac.ledger.begin.assert_not_called()

    def test_unverified_building_claim_halts_farm_and_cannot_be_clicked_again(self):
        building = self.replay(["buildings"])[0]
        self.game.click.side_effect = None
        self.runner.nav.go = Mock(return_value=building)
        self.home.fac.before_action = Mock()
        self.home.fac.dismiss_reward = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as folder:
            db = Ledger(folder)
            try:
                self.home.fac.ledger = db
                with (
                    patch("merchant.facility.time.monotonic", side_effect=[0, 0, 8]),
                    self.assertRaisesRegex(Stopped, "回执待核对"),
                ):
                    self.home.fac.collect_home_outputs()
                self.assertEqual(db.pending()["kind"], "home_claim")
                self.assertEqual(db.count("home_claim"), 0)
                with self.assertRaisesRegex(Stopped, "待核对"):
                    self.home.fac.collect_home_outputs()
                self.game.click.assert_called_once_with(126, 1200)
                self.runner.nav.go.assert_called_once_with("buildings")
            finally:
                db.db.close()

    def test_all_recipes_tab_selected_before_reading_recipe(self):
        self.replay(["kitchen", "kitchen_all"])
        _, name, before = self.home.recipe("玉米煎饼")
        self.assertEqual((name, before), ("普通玉米煎饼", 0))
        self.game.click.assert_called_once_with(938, 250)

    def test_delayed_ranch_receipt_while_entering_dining(self):
        for underlying in (["hub", "dining"], ["dining"]):
            with self.subTest(underlying=underlying):
                self.game.click.reset_mock()
                self.replay(["hub", "soak-ranch-dining", *underlying])
                table = self.home.nav.go("dining")
                self.assertEqual(self.home.table_amount(table), (1881, 20700))
                clicks = [call(1884, 1283), call(2474, 350)]
                if underlying[0] == "hub":
                    clicks.append(call(1884, 1283))
                self.assertEqual(self.game.click.call_args_list, clicks)

    def test_table_numbers_and_existing_food(self):
        frames = self.replay(["dining", "dining-next"])
        self.assertEqual(self.home.table_amount(frames[0]), (1881, 20700))
        self.assertEqual(self.home.fill(4000), (1881, 20700))
        self.game.click.assert_not_called()

    def test_table_amount_reads_actual_glyphs_independently_of_line_ocr(self):
        table = self.replay(["dining"])[0]
        with patch.object(
            self.ocr, "words", side_effect=AssertionError("不应依赖整行 OCR")
        ):
            for size in ((2560, 1440), (1920, 1080), (1280, 720), (960, 540)):
                with self.subTest(size=size):
                    frame = table.resize(size).resize(table.size)
                    self.assertEqual(self.home.table_amount(frame), (1881, 20700))

    def test_table_rechecks_first_digit_jumps_and_accepts_confirmed_consumption(self):
        for readings, expected in (
            ([3721, 5721, 5721, 3731, 5731, 5731], 5731),
            ([3593, 5593, 3593, 3593, 5721, 3721, 3721], 3721),
            ([5721, 5721, 5720, 5720, 5720], 5720),
        ):
            with self.subTest(readings=readings):
                self.home.nav = Mock()
                self.home.nav.wait.return_value = (Mock(), "dining")
                self.home.table_amount = Mock(
                    side_effect=[(v, 24700) for v in readings]
                )
                self.home.pantry = Mock(
                    side_effect=[([(2, 5)], True)] * 2 + [([], True)] * 2
                )
                self.assertEqual(self.home.fill(10000), (expected, 24700))
                self.home.nav.click.assert_called_once_with(2177, 1280)
                self.assertEqual(self.home.table_amount.call_count, len(readings))

    def test_unstable_table_or_changed_capacity_never_clicks_again_or_starts_cooking(
        self,
    ):
        for after in (
            [(3731, 24700), (5731, 24700)] * 2 + [(3731, 24700)],
            [(3731, 20700)] * 5,
            [SceneUnavailable("数字未读清")] * 5,
        ):
            with self.subTest(after=after):
                self.home.nav = Mock()
                self.home.nav.wait.return_value = (Mock(), "dining")
                self.home.table_amount = Mock(side_effect=[(5721, 24700)] * 2 + after)
                self.home.hub_food_level = Mock(return_value=(900, 24700))
                self.home.pantry = Mock(return_value=([(2, 5)], True))
                self.home.cook = Mock()
                with self.assertRaisesRegex(SceneUnavailable, "连续读数未稳定"):
                    self.home.maintain({"food_target_satiety": 10000})
                self.home.nav.click.assert_called_once_with(2177, 1280)
                self.home.cook.assert_not_called()

    def test_other_claimed_food_still_refills_table_without_requested_recipe_yield(
        self,
    ):
        self.home.hub_food_level = Mock(return_value=(100, 20700))
        self.home.fill = Mock(side_effect=[(100, 20700), (120, 20700)])

        def other_food(*args, **kwargs):
            self.home.food_claims += 1
            return 0

        self.home.cook = Mock(side_effect=other_food)
        self.assertEqual(
            self.home.maintain({"food_target_satiety": 120})["饱腹值"], 120
        )
        self.assertEqual(self.home.fill.call_count, 2)

    def test_daily_work_does_not_wait_for_someone_elses_food(self):
        self.home.hub_food_level = Mock(return_value=(100, 20700))
        self.home.fill = Mock(return_value=(100, 20700))
        self.home.recipe = Mock(return_value=(Mock(), "普通玉米煎饼", 0))
        self.home.fac = Mock()
        self.home.fac.ready.return_value = None
        self.home.fac.active.return_value = True
        result = self.home.maintain({"food_recipe": "玉米煎饼"})
        self.assertIn("已有进行中的队列", result["烹饪状态"])
        self.assertEqual(result["已制作"], 0)
        self.home.fill.assert_called_once()
        self.home.fac.do.assert_not_called()
        self.home.fac.materials.assert_not_called()

    def test_daily_shortage_allows_continuation_but_unverified_action_stops(self):
        self.home.hub_food_level = Mock(return_value=(100, 20700))
        self.home.fill = Mock(return_value=(100, 20700))
        self.home.cook = Mock(side_effect=Unavailable("没有可用的食谱"))
        self.assertEqual(self.home.maintain({})["烹饪状态"], "没有可用的食谱")
        self.home.fill.assert_called_once()
        self.home.cook.side_effect = Stopped("回执待核对")
        with self.assertRaisesRegex(Stopped, "回执待核对"):
            self.home.maintain({})

    def test_finished_batch_claimed_even_when_ingredients_are_now_empty(self):
        self.home.recipe = Mock(return_value=("ready", "普通玉米煎饼", 0))
        self.home.fac = Mock()
        self.home.fac.ready.side_effect = [0, None]
        self.home.claim_food = Mock(return_value=("claimed", 2))
        self.assertEqual(self.home.cook("玉米煎饼", 2, 200), 2)
        self.home.fac.materials.assert_not_called()

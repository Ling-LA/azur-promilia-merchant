import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from merchant.dispatch import LABOR, RANCH, hub_vacancies
from merchant.home import Home
from merchant.ocr import OCR
from merchant.vision import ROOT


class HubVacancyReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr = OCR()
        cls.addClassCleanup(cls.ocr.close)
        with Image.open(ROOT / "tests/fixtures/hub-dispatch-vacancies.png") as source:
            cls.notices = source.convert("RGB")

    def replay(self, rows, width=2560):
        frame = Image.new("RGB", (2560, 1440))
        for position, row in enumerate(rows):
            tile = self.notices.crop((0, row * 81, self.notices.width, row * 81 + 78))
            frame.paste(tile, (54, 144 + 81 * position))
        return frame.resize((width, width * 9 // 16)).resize(frame.size)

    def test_two_reported_vacancies_at_four_resolutions(self):
        for width in (960, 1280, 1920, 2560):
            with self.subTest(width=width):
                counts = hub_vacancies(self.replay([0, 1, 2], width), self.ocr)
                self.assertEqual(counts, {LABOR: 1, RANCH: 2})

    def test_names_follow_reordered_or_missing_rows_and_ignore_untilled_land(self):
        for rows, expected in (
            ([2, 1, 0], {RANCH: 2, LABOR: 1}),
            ([0], {LABOR: 1}), ([2], {RANCH: 2}), ([1], {}), ([], {}),
            ([2, 2, 0], {LABOR: 1}),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(hub_vacancies(self.replay(rows), self.ocr), expected)

    def test_zero_and_uncertain_digits(self):
        for numbers, expected in ((["0", "0"], {LABOR: 0}), (["1", "0"], {}), (["?", "?"], {})):
            ocr = Mock()
            ocr.words.side_effect = [[("未派驻：" + n, 0, 0, 60, 22)] for n in numbers]
            with self.subTest(numbers=numbers):
                self.assertEqual(hub_vacancies(self.replay([0]), ocr), expected)


class HubVacancyRoutingTests(unittest.TestCase):
    def run_dispatch(self, readings, *, labor=True, ranch=True):
        home = Home(Mock())
        home.nav.scene.return_value = "hub"
        home.nav.item_receipt.return_value = False
        with (
            patch("merchant.dispatch.hub_vacancies", side_effect=readings),
            patch("merchant.dispatch.Dispatch") as dispatch,
        ):
            result = home.dispatch(labor=labor, ranch=ranch)
        return result, dispatch.return_value.fill.call_args_list

    def test_independent_enabled_vacancies_and_fresh_hub_after_labor(self):
        both = {LABOR: 1, RANCH: 2}
        result, visits = self.run_dispatch([both, both, {RANCH: 2}, {RANCH: 2}])
        self.assertEqual(visits, [call(LABOR), call(RANCH)])
        self.assertEqual(set(result), {"劳作管理", "牧场管理"})
        _, visits = self.run_dispatch([both, both], labor=False)
        self.assertEqual(visits, [call(RANCH)])
        _, visits = self.run_dispatch([both, both], ranch=False)
        self.assertEqual(visits, [call(LABOR)])
        _, visits = self.run_dispatch([both, both, {}])
        self.assertEqual(visits, [call(LABOR)])

    def test_zero_missing_or_unstable_count_does_not_enter_its_management_page(self):
        for reads, expected in (
            ([{}], []),
            ([{LABOR: 0, RANCH: 2}] * 2, [call(RANCH)]),
            ([{LABOR: 1}, {LABOR: 2}], []),
            ([{RANCH: 1}, {}], []),
        ):
            with self.subTest(reads=reads):
                self.assertEqual(self.run_dispatch(reads)[1], expected)

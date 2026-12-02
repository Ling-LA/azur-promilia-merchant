import unittest
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from merchant.field import Field
from merchant.gather_catalogue import (
    CATALOGUE_MATERIALS,
    MATERIAL_GROUPS,
    catalogue_names,
)
from merchant.pickup_drops import DropObserver
from merchant.ui_materials import material_choices
from merchant.window import Stopped


class GatherCatalogue(unittest.TestCase):
    def test_resource_prompt_and_toast_use_exact_verified_aliases(self):
        field = Field(Mock(), None)
        field.prompt_key_offset = Mock(return_value=0)
        field.row_rejected = Mock(return_value=False)
        field.nav.labels.return_value = []
        for caption, expected in (
            ("鹰咬豆", True),
            ("普通鹰咬豆", True),
            ("鹰咬豆种子", False),
            ("优质鹰咬豆", False),
        ):
            with self.subTest(caption=caption):
                field.r.ocr.fields.return_value = {"item": caption}
                self.assertEqual(field.prompt(None, "普通鹰咬豆"), expected)
                self.assertEqual(
                    bool(
                        DropObserver("普通鹰咬豆", None).pattern.fullmatch(
                            caption + "×3"
                        )
                    ),
                    expected,
                )
        for caption, near, expected in (
            ("派派树", True, True),
            ("派派树", False, False),
            ("秋橡树", True, False),
        ):
            field.r.ocr.fields.return_value = {"item": caption}
            self.assertEqual(field.prompt(None, "普通派派", near=near), expected)
        self.assertIsNone(DropObserver("普通派派", None).pattern.fullmatch("派派树×1"))

    def test_offline_targets_cover_the_five_tracking_tabs(self):
        self.assertEqual(
            {group: len(names) for group, names in MATERIAL_GROUPS.items()},
            {"浆果": 9, "药材": 9, "花卉": 4, "食材": 11, "建材": 15},
        )
        self.assertEqual(len(set(CATALOGUE_MATERIALS)), 48)
        self.assertIn("风铜矿", CATALOGUE_MATERIALS)
        self.assertIn("雾荧蕈", CATALOGUE_MATERIALS)
        self.assertTrue(
            {"普通派派种子", "卓越金麦", "硬木板"}.isdisjoint(CATALOGUE_MATERIALS)
        )

    def field(self, target_tab, last_row, detail=None):
        nav = Mock()
        field = Field(nav, Mock(), Mock())
        tab, page, selected = 477, 0, "红果"
        tabs = []
        first = {
            1015: "月麻",
            477: "红果",
            610: "空之莲",
            746: "金露花",
            880: "普通金麦",
        }

        def labels(_frame, box):
            if box[0] == 651:
                return [(first[tab], (710, 410))]
            if tab == target_tab and page == 2:
                return [(last_row, (1175, 410))]
            return [(("赤化汁石", "苦阳果", "桃荔子")[page], (1175, 410))]

        def click(x, y):
            nonlocal tab, page, selected
            if x == 500:
                tabs.append(y)
                tab, page, selected = y, 0, first[y]
            elif (x, y) == (1175, 410):
                selected = detail or last_row

        def scroll(_x, _y, wheel):
            nonlocal page
            page = 0 if wheel > 0 else min(2, page + 1)

        nav.labels.side_effect = labels
        nav.click.side_effect = click
        nav.g.scroll.side_effect = scroll
        nav.wait.return_value = (object(), "catalog")
        field.detail = lambda _: {"name": selected}
        return field, tabs

    def test_known_target_first_visits_its_tab_and_reads_later_pages(self):
        for item, tab in (
            ("晶幽莓", 477),
            ("薰影草", 610),
            ("飞燕花", 746),
            ("普通派派", 880),
            ("风铜矿", 1015),
        ):
            with self.subTest(item=item):
                field, tabs = self.field(tab, item)
                self.assertEqual(field.select(item)[1]["name"], item)
                self.assertEqual(tabs, [tab])

    def test_known_map_alias_in_verified_history_is_not_a_second_option(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "history.sqlite"
            db = sqlite3.connect(path)
            try:
                db.execute("CREATE TABLE actions (kind, status, payload)")
                db.execute(
                    "INSERT INTO actions VALUES ('field_gather', 'verified', ?)",
                    ('{"item":"星结之辉"}',),
                )
                db.commit()
            finally:
                db.close()
            self.assertEqual(material_choices(path), CATALOGUE_MATERIALS)

    def test_alias_must_match_an_entire_card_and_the_opened_detail(self):
        field, _ = self.field(880, "鹰咬豆", detail="普通鹰咬豆")
        self.assertEqual(field.select("普通鹰咬豆")[1]["name"], "普通鹰咬豆")
        self.assertIn("星结之辉", catalogue_names("细碎的星结之辉"))
        field, _ = self.field(880, "鹰咬豆", detail="普通鹰咬豆种子")
        with self.assertRaisesRegex(Stopped, "未能完整核实"):
            field.select("普通鹰咬豆")

    def test_unknown_custom_target_still_checks_every_category(self):
        field, tabs = self.field(880, "自定义新目标")
        self.assertEqual(field.select("自定义新目标")[1]["name"], "自定义新目标")
        self.assertEqual(tabs, [1015, 477, 610, 746, 880])

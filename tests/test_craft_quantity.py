import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.facility import Facility, Unavailable
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.vision import ROOT, Reader
from merchant.window import FocusLost, Game


class CraftQuantityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ocr = OCR()
        cls.addClassCleanup(ocr.close)
        cls.reader = Reader(ocr)

    def test_actual_three_is_read_from_glyphs_at_multiple_scales(self):
        facility = Facility(Mock(), self.reader, Mock())
        with Image.open(ROOT / "tests/fixtures/craft-quantity-three.png") as crop:
            source = Image.new("RGB", (2560, 1440), "white")
            source.paste(crop, (1889, 1074))
        for size in ((1280, 720), (1366, 768), (1600, 900), (1920, 1080), source.size):
            with self.subTest(size=size):
                self.assertEqual(
                    facility.batch_units(source.resize(size).resize(source.size)), 3
                )
        self.assertIsNone(facility.batch_units(Image.new("RGB", source.size, "white")))

    def test_workshop_landscape_title_includes_final_glyph(self):
        fac = Facility(Mock(), self.reader, Mock())
        frame = Image.new("RGB", (2560, 1440), "white")
        with Image.open(ROOT / "tests/fixtures/workshop-landscape-title.png") as crop:
            frame.paste(crop, (1640, 255))
        for width in (2560, 1920, 1280, 960):
            with self.subTest(width=width):
                actual = frame.resize((width, width * 9 // 16)).resize(frame.size)
                self.assertEqual(fac.product(actual)[:2], ("拼色皮革风景画", 0))

    def test_busy_softwood_queue_reads_two_minutes_five_seconds(self):
        fac = Facility(None, self.reader, None)
        frame = Image.new("RGB", (2560, 1440), "white")
        with Image.open(ROOT / "tests/fixtures/workshop-queue-125.webp") as crop:
            frame.paste(crop, (245, 714))
        self.assertIsNone(fac.ready(frame))
        self.assertTrue(fac.active(frame))
        self.assertEqual(fac.queue_seconds(frame), 125)
        frame.paste("white", (425, 800, 568, 840))
        self.assertIsNone(fac.queue_seconds(frame))

    def test_second_slot_requires_new_target_icon_and_preserves_existing_stack(self):
        fac = Facility(Mock(), self.reader, None)
        frame = Image.new("RGB", (2560, 1440), "white")
        with Image.open(ROOT / "tests/fixtures/workshop-queue-125.webp") as crop:
            frame.paste(crop, (245, 714))
        item = "森镜木鼓"
        before = fac.order_slots(frame, item)
        self.assertEqual(before, (("occupied", "软木板"),) + (("empty", None),) * 3)
        fac.scene = Mock(return_value="production")
        fac.product = Mock(return_value=(item, 0, 29))
        self.assertFalse(fac.new_queue_slot(frame, before, 1, item, 29))
        with Image.open(ROOT / "tests/fixtures/workshop-queue-drum.webp") as other:
            frame.paste(other, (249, 845))
        self.assertEqual(fac.order_slots(frame, item)[1], ("occupied", item))
        self.assertTrue(fac.new_queue_slot(frame, before, 1, item, 29))
        with patch.object(fac, "values", return_value={0: "2/9", 1: "2/9"}):
            self.assertFalse(fac.new_queue_slot(frame, before, 1, item, 29))
        with TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory))
            metadata = dict(item=item, batches=29, stock_before=0, order_card="木鼓订单",
                            queue_slot=1, prior_queue=before)
            ledger.begin("craft", metadata)
            ledger.db.close()
            ledger = Ledger(Path(directory))
            try:
                fac.ledger = ledger
                fac.queue_icons.ledger = ledger
                del fac.queue_icons.refs[item]
                fac.game.frame.return_value = frame
                pending = ledger.pending()
                with patch.object(fac, "values", return_value={0: "10/29", 1: "10/29"}):
                    payload = json.loads(pending["payload"])
                    self.assertFalse(fac.recover_queued_craft(pending["id"], payload, "2000-01-01"))
                    self.assertTrue(fac.recover_queued_craft(pending["id"], payload, pending["day"]))
                self.assertIsNone(ledger.pending())
                self.assertEqual(ledger.count("craft"), 1)
                self.assertIn(item, dict(ledger.workshop_icons()))
                fac.game.click.assert_not_called()
            finally:
                ledger.db.close()
        frame.paste("black", (312, 780, 356, 820))
        self.assertFalse(fac.new_queue_slot(frame, before, 1, item, 29))

    def test_multi_digit_selection_requires_the_entire_centred_number(self):
        facility = Facility(Mock(), self.reader, Mock())
        with Image.open(ROOT / "tests/fixtures/craft-quantity-three.png") as crop:
            three = crop.crop((61, 25, 75, 46))
        frame = Image.new("RGB", (2560, 1440), (229, 228, 226))
        frame.paste(three, (1941, 1099))
        frame.paste(three, (1959, 1099))
        self.assertEqual(facility.batch_units(frame), 33)
        frame.paste((229, 228, 226), (1941, 1099, 1955, 1120))
        self.assertIsNone(facility.batch_units(frame))

    def test_actual_workshop_product_stock_and_units(self):
        facility = Facility(Mock(), self.reader, Mock())
        for filename, expected in (
            ("soak-craft-three-leather", ("精鞣皮革", 6, 3)),
            ("batch-two", ("公正之仪摆件", 1, 2)),
            ("drum-recipe-0", ("森镜木鼓", 0, 1)),
        ):
            path = ROOT / "data/calibration" / (filename + ".png")
            if not path.is_file():
                self.skipTest("缺少真实工坊校准帧")
            with Image.open(path) as image:
                source = image.convert("RGB")
            for size in ((1280, 720), (1920, 1080), source.size):
                with self.subTest(filename=filename, size=size):
                    self.assertEqual(
                        facility.product(source.resize(size).resize(source.size)),
                        expected,
                    )

    def run_workshop(self, *, focus=True, accepted=None, transient=False):
        game, ledger = Mock(), Mock()
        facility = Facility(game, self.reader, ledger)
        name = "精鞣皮革"
        need = dict(item=name, have=6, want=9)
        quantity = 1
        active = False
        logs = []
        facility.enter_need = Mock(return_value=name)
        facility.scene = Mock(return_value="production")
        facility.ready = Mock(return_value=None)
        facility.active = lambda frame: active
        facility.materials = Mock(return_value=[((1732, 482), (3, 1))])
        facility.back = Mock()
        facility.quantity_has_focus = Mock(return_value=focus)

        def product(frame):
            nonlocal transient
            seen = quantity
            if transient and quantity != 1:
                seen = 3
                transient = False
            logs.append(("read", seen))
            return name, 6, seen

        def click(x, y):
            nonlocal quantity, active
            if (x, y) == (2096, 1205):
                self.assertEqual(logs[-2:], [("read", 3), ("read", 3)])
                self.assertEqual(quantity, 3)
                active = True
            elif (x, y) not in {(1956, 1109), (1956, 1050)}:
                self.fail(f"Unexpected button {(x, y)}")
            logs.append(("click", (x, y)))

        def edit(value=None):
            nonlocal quantity
            if value is not None:
                self.assertTrue(focus)
                quantity = value if accepted is None else accepted
            logs.append(("edit", value))

        facility.product = product
        game.click.side_effect = click
        game.edit_quantity.side_effect = edit
        if not focus or accepted not in (None, 3):
            with self.assertRaises(Unavailable):
                facility.supply(need, 0)
            ledger.begin.assert_not_called()
        else:
            self.assertEqual(facility.supply(need, 0), "craft")
            ledger.begin.assert_called_once_with(
                "craft", dict(item=name, batches=3, stock_before=6)
            )
        return [value for event, value in logs if event != "read"]

    def test_sets_absolute_quantity_and_verifies_before_production(self):
        self.assertEqual(
            self.run_workshop(),
            [(1956, 1109), None, 3, (1956, 1050), (2096, 1205)],
        )

    def test_game_clamps_quantity_and_transient_read_does_not_start_production(self):
        self.assertEqual(
            self.run_workshop(accepted=2, transient=True),
            [(1956, 1109), None, 3, (1956, 1050)],
        )

    def test_missing_editor_focus_never_types_digits_or_starts_crafting(self):
        self.assertEqual(self.run_workshop(focus=False), [(1956, 1109), None])

    def test_quantity_focus_is_local_to_digits(self):
        resting = Image.new("RGB", (2560, 1440), (221, 221, 221))
        caret = resting.copy()
        caret.paste("black", (1972, 1098, 1974, 1121))
        self.assertTrue(Facility.quantity_has_focus(resting, caret, 23))
        selected = resting.copy()
        selected.paste("#5378A3", (1939, 1096, 1972, 1123))
        self.assertTrue(Facility.quantity_has_focus(resting, selected, 23))
        unrelated = resting.copy()
        unrelated.paste("white", (1780, 1082, 2115, 1137))
        self.assertFalse(Facility.quantity_has_focus(resting, unrelated, 23))
        self.assertFalse(Facility.quantity_has_focus(resting, resting, 23))

    def test_focus_loss_between_digits_cannot_type_into_another_window(self):
        game = Game.__new__(Game)
        game.hwnd = 12345
        game.check_stop = Mock()
        game.foreground = Mock(side_effect=[True, False])
        with patch("merchant.window.user32.SendMessageTimeoutW", return_value=1) as send_to_game:
            with patch("merchant.window.send") as system_input:
                with self.assertRaises(FocusLost):
                    game.edit_quantity(29)
        system_input.assert_not_called()
        self.assertEqual(send_to_game.call_count, 1)
        hwnd, message, char = send_to_game.call_args.args[:3]
        self.assertEqual((hwnd.value, message, char.value), (12345, 0x0102, ord("2")))

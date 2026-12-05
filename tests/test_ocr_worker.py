import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.ocr import OCR, OCRUnavailable


LABELS = Path(__file__).resolve().parents[1] / "assets" / "hub-dispatch-labels.png"


class OCRWorkerTests(unittest.TestCase):
    def test_ingot_script_variants_match_across_board_and_workshop(self):
        worker = Mock()
        words = [["風銅錠大量供应", 1, 2, 3, 4], ["青銅錠", 5, 6, 7, 8]]
        worker.responses.get.return_value = json.dumps({"words": words})
        self.assertEqual(OCR._recognize(worker, "frame.png"), [
            ["风铜锭大量供应", 1, 2, 3, 4], ["青铜锭", 5, 6, 7, 8],
        ])

    def test_recovers_from_a_terminated_local_worker(self):
        worker = OCR()
        self.addCleanup(worker.close)
        first = worker.proc
        first.kill()
        first.wait(timeout=5)
        self.assertEqual(worker.words(Image.new("L", (90, 40), 255)), [])
        self.assertIsNot(worker.proc, first)

    def test_two_timeouts_discard_both_queues_and_keep_using_the_bundled_engine(self):
        worker = OCR()
        self.addCleanup(worker.close)
        initial_queue = worker.responses
        queues = []

        def timeout(_):
            queues.append(worker.responses)
            raise TimeoutError("无应答")

        with patch.object(worker, "_recognize", side_effect=timeout), Image.open(LABELS) as image:
            words = worker.words(image)
            self.assertEqual(worker.words(image), words)
        self.assertIs(initial_queue, queues[0])
        self.assertIsNot(queues[0], queues[1])
        self.assertEqual(len(queues), 2)
        self.assertIsNone(worker.proc)
        self.assertIn("未派驻", words[0][0])
        self.assertIn("未放养", words[1][0])
        self.assertLess(words[0][2] + words[0][4], words[1][2])
        self.assertEqual(worker.words(Image.new("L", (90, 40), 255)), [])

    def test_ocr_fields_still_read_game_labels_when_powershell_cannot_start(self):
        with patch.object(OCR, "_start", side_effect=FileNotFoundError("PowerShell")):
            reader = OCR()
        self.addCleanup(reader.close)
        with Image.open(LABELS) as image:
            fields = reader.fields(image, {
                "dispatch": ((0, 0, image.width, 34), False),
                "pasture": ((0, 35, image.width, image.height), False),
            })
        self.assertIn("未派驻", fields["dispatch"])
        self.assertIn("未放养", fields["pasture"])

    def test_double_failure_identifies_both_unavailable_engines(self):
        with patch.object(OCR, "_start", side_effect=OSError("PowerShell 不可用")):
            reader = OCR()
        self.addCleanup(reader.close)
        with patch("merchant.portable_ocr.PortableOCR", side_effect=FileNotFoundError("缺少模型")):
            with self.assertRaisesRegex(OCRUnavailable, "PowerShell 不可用.*缺少模型"):
                reader.words(Image.new("L", (90, 40), 255))

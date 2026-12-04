import json
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from merchant.ocr import OCR, OCRUnavailable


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

    def test_failed_retry_discards_both_response_queues(self):
        worker = OCR()
        self.addCleanup(worker.close)
        initial_queue = worker.responses
        queues = []

        def timeout(_):
            queues.append(worker.responses)
            raise TimeoutError("无应答")

        with patch.object(worker, "_recognize", side_effect=timeout):
            with self.assertRaises(OCRUnavailable):
                worker.words(Image.new("L", (90, 40), 255))
        self.assertIs(initial_queue, queues[0])
        self.assertIsNot(queues[0], queues[1])
        self.assertIsNot(queues[1], worker.responses)
        self.assertEqual(worker.words(Image.new("L", (90, 40), 255)), [])

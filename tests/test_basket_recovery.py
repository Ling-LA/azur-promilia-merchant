import tempfile
import unittest
from unittest.mock import Mock

from merchant.home import Home
from merchant.store import Ledger
from merchant.window import PointerMissed


class BasketRecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runner = Mock()
        self.db = Ledger(folder.name)
        self.addCleanup(self.db.db.close)
        self.runner.db = self.db
        self.home = Home(self.runner)
        self.nav = self.runner.nav
        self.nav.go.return_value = "hub"
        self.nav.wait.return_value = ("hub", "hub")
        self.nav.scene.return_value = "home_reward"
        self.nav.close_home_receipts.return_value = ("hub", "hub")

    def test_missed_pointer_cancels_before_any_click(self):
        self.nav.landmark.return_value = True
        self.runner.g.click.side_effect = PointerMissed("鼠标未到")
        with self.assertRaises(PointerMissed):
            self.home.baskets(["building"])
        self.assertIsNone(self.db.pending())
        self.assertEqual(
            self.db.db.execute("select status from actions").fetchone()[0], "cancelled"
        )

    def test_old_basket_visible_collects_once_on_original_receipt(self):
        number = self.db.begin("hub_collect", {"source": "building"})
        self.nav.landmark.return_value = True
        self.home.baskets(["building"], pending=number)
        self.runner.g.click.assert_called_once_with(508, 976)
        self.assertEqual(self.db.count("hub_collect"), 1)

    def test_basket_already_gone_is_confirmed_without_reclick(self):
        number = self.db.begin("hub_collect", {"source": "ranch"})
        self.nav.landmark.return_value = False
        self.home.baskets(["ranch"], pending=number)
        self.runner.g.click.assert_not_called()
        self.assertEqual(self.db.count("hub_collect"), 1)

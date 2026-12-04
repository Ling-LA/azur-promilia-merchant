import json
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from merchant import presentation_lease as lease


CHILD = """
from pathlib import Path
import sys, threading
from merchant import presentation_lease as lease
lease.LEASE_ROOT = Path(sys.argv[1])
role = sys.argv[2]
if role == "panel":
    ctx = lease.owned_presentation(123,456,threading.Event())
elif role in ("borrow", "reserved"):
    ctx = lease.borrow_presentation(123,456)
else:
    ctx = lease.standalone_presentation(123,456)
with ctx as participant:
    if role == "panel":
        participant.ready(3)
    if role == "borrow" and participant is None:
        raise RuntimeError("missing owner")
    if role == "reserved" and participant is not None:
        raise RuntimeError("expected fallback reservation")
    print("ready",flush=True)
    sys.stdin.readline()
"""


class PresentationLeaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(lease, "LEASE_ROOT", self.root))
        self.event = threading.Event()
        self.binding = (123, 456)

    def child(self, role):
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", CHILD, str(self.root), role],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        def close():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)
        self.addCleanup(close)
        if proc.stdout.readline().strip() != "ready":
            self.fail(proc.stderr.read())
        return proc

    def test_audio_updates_and_draining_stop_new_and_current_borrowers(self):
        stopped = threading.Event()
        with lease.owned_presentation(*self.binding, self.event) as owner:
            owner.ready(1)
            with lease.borrow_presentation(*self.binding) as borrowed:
                self.assertEqual(borrowed.presentation, "hidden")
                self.assertEqual(borrowed.audio_count, 1)
                self.assertIsNone(borrowed.poll())
                owner.set_audio(2)
                self.assertEqual(borrowed.audio_count, 2)
                def drain():
                    owner.drain()
                    stopped.set()
                thread = threading.Thread(target=drain)
                thread.start()
                deadline = time.monotonic()+2
                while borrowed.poll() is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual(borrowed.poll(), 1)
                self.assertFalse(stopped.is_set())
                with self.assertRaises(lease.PresentationBusy), lease.borrow_presentation(*self.binding):
                    pass
            thread.join(timeout=2)
            self.assertTrue(stopped.is_set())

    def test_standalone_child_adopts_live_reservation_and_keeps_its_own_lock(self):
        with lease.borrow_presentation(*self.binding) as borrowed:
            self.assertIsNone(borrowed)
            with self.assertRaises(lease.PresentationBusy), lease.owned_presentation(*self.binding, self.event):
                pass
            proc = self.child("standalone")
        with self.assertRaises(lease.PresentationBusy), lease.owned_presentation(*self.binding, self.event):
            pass
        proc.stdin.write("\n")
        proc.stdin.flush()
        self.assertEqual(proc.wait(timeout=3), 0)
        with lease.owned_presentation(*self.binding, self.event) as owner:
            owner.ready(0)

    def test_dead_owner_invalidates_old_lease_and_does_not_orphan_its_lock(self):
        proc = self.child("panel")
        with lease.borrow_presentation(*self.binding) as borrowed:
            self.assertEqual(borrowed.audio_count, 3)
            proc.kill()
            proc.wait(timeout=3)
            self.assertEqual(borrowed.poll(), 1)
            with self.assertRaises(lease.PresentationBusy), lease.standalone_presentation(*self.binding):
                pass
        with lease.standalone_presentation(*self.binding):
            pass

    def test_dead_borrower_does_not_block_owner_drain(self):
        with lease.owned_presentation(*self.binding,self.event) as owner:
            owner.ready(0)
            proc = self.child("borrow")
            proc.kill()
            proc.wait(timeout=3)
            owner.drain()
        folder = lease.presentation_directory(*self.binding)
        self.assertFalse(list(folder.glob("borrow-*.lock")))

    def test_foreign_reservation_cannot_be_adopted_and_abrupt_exit_unlocks_it(self):
        reserver = self.child("reserved")
        with self.assertRaises(lease.PresentationBusy), lease.standalone_presentation(*self.binding):
            pass
        reserver.kill()
        reserver.wait(timeout=3)
        with lease.standalone_presentation(*self.binding):
            pass

    def test_preparing_panel_that_closes_never_silently_becomes_standalone(self):
        with ExitStack() as entered:
            entered.enter_context(lease.owned_presentation(*self.binding, self.event))
            count = 0
            def cancel_owner():
                nonlocal count
                count += 1
                if count == 2:
                    entered.close()
            with self.assertRaisesRegex(lease.Stopped, "已结束"), lease.borrow_presentation(*self.binding, check_stop=cancel_owner):
                self.fail("A stopped panel cannot start a different guardian")

    def test_wait_for_preparing_owner_remains_cancellable(self):
        checks = []
        def check():
            checks.append(True)
            if len(checks) == 2:
                raise RuntimeError("cancelled")
        with lease.owned_presentation(*self.binding,self.event):
            with self.assertRaisesRegex(RuntimeError,"cancelled"), lease.borrow_presentation(*self.binding,check_stop=check):
                self.fail("Startup has no ready owner yet")

    def test_different_binding_is_independent_and_stale_pid_metadata_has_no_authority(self):
        folder = lease.presentation_directory(*self.binding)
        folder.mkdir(parents=True)
        (folder/"state.json").write_text(json.dumps({"role":"panel","process":666}),encoding="utf-8")
        with lease.standalone_presentation(*self.binding), lease.borrow_presentation(123,457) as borrowed:
            self.assertIsNone(borrowed)
            with self.assertRaises(lease.PresentationBusy), lease.borrow_presentation(*self.binding):
                pass

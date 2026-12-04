from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import statistics

from .vision import ROOT


GAME_ZONE = timezone(timedelta(hours=8))
HOME_INTERVAL = timedelta(minutes=30)
HOME_RETRY = timedelta(minutes=10)


def next_game_reset(now, reset_hour):
    """Return the next server-day boundary in the game's timezone."""
    now = now.astimezone(GAME_ZONE)
    boundary = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
    return boundary if now < boundary else boundary + timedelta(days=1)


class Ledger:
    def __init__(self, base=None, reset_hour=0):
        self.base = Path(base) if base else ROOT / "data"
        self.base.mkdir(exist_ok=True, parents=True)
        self.reset_hour = reset_hour
        self.db = sqlite3.connect(self.base / "merchant.sqlite", timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS workshop_icons(
                item TEXT PRIMARY KEY, icon BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS quotes(
                day TEXT, name TEXT, price INTEGER, qty INTEGER, rise INTEGER,
                PRIMARY KEY(day,name));
            CREATE TABLE IF NOT EXISTS actions(
                id INTEGER PRIMARY KEY, day TEXT, time TEXT, kind TEXT, status TEXT,
                payload TEXT, detail TEXT DEFAULT '');
            CREATE TABLE IF NOT EXISTS home_maintenance(
                day TEXT NOT NULL, stage TEXT NOT NULL, completed_at TEXT, due_at TEXT NOT NULL,
                PRIMARY KEY(day,stage));
            CREATE TABLE IF NOT EXISTS food_refill(
                day TEXT PRIMARY KEY, configured_target INTEGER NOT NULL,
                capacity INTEGER NOT NULL, trigger_value INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS unavailable_order_sources(
                day TEXT NOT NULL, card TEXT NOT NULL, slot INTEGER NOT NULL, item TEXT NOT NULL,
                have INTEGER NOT NULL, want INTEGER NOT NULL,
                PRIMARY KEY(day,card,slot,item));
        """)

    @property
    def day(self):
        return self.day_at(datetime.now(GAME_ZONE))

    def day_at(self, now):
        return (
            (now.astimezone(GAME_ZONE) - timedelta(hours=self.reset_hour))
            .date()
            .isoformat()
        )

    def home_checks(self, day):
        # Older databases have individual receipts but no maintenance clock.
        # A verified operation defers only its own stage. A cook submission
        # may still need collecting, so give it the shorter revisit interval.
        with self.db:
            for stage, kinds in (
                ("collect", ("hub_collect", "home_claim")),
                ("food", ("cook", "food_claim", "feed")),
            ):
                if self.db.execute(
                    "SELECT 1 FROM home_maintenance WHERE day=? AND stage=?",
                    (day, stage),
                ).fetchone():
                    continue
                choices = ",".join("?" for _ in kinds)
                receipt = self.db.execute(
                    f"SELECT kind,time FROM actions WHERE day=? AND status='verified' "
                    f"AND kind IN ({choices}) ORDER BY id DESC LIMIT 1",
                    (day, *kinds),
                ).fetchone()
                if receipt:
                    checked = datetime.fromisoformat(receipt["time"])
                    interval = (
                        HOME_RETRY if receipt["kind"] == "cook" else HOME_INTERVAL
                    )
                    self.db.execute(
                        "INSERT OR IGNORE INTO home_maintenance(day,stage,due_at) VALUES(?,?,?)",
                        (day, stage, (checked + interval).isoformat()),
                    )
        return {
            row["stage"]: datetime.fromisoformat(row["due_at"])
            for row in self.db.execute(
                "SELECT stage,due_at FROM home_maintenance WHERE day=?", (day,)
            )
        }

    def record_home_check(self, day, stage, now, *, complete):
        due = now + (HOME_INTERVAL if complete else HOME_RETRY)
        with self.db:
            self.db.execute(
                "INSERT INTO home_maintenance(day,stage,completed_at,due_at) VALUES(?,?,?,?) "
                "ON CONFLICT(day,stage) DO UPDATE SET "
                "completed_at=COALESCE(excluded.completed_at,home_maintenance.completed_at),"
                "due_at=excluded.due_at",
                (day, stage, now.isoformat() if complete else None, due.isoformat()),
            )
        return due

    def food_refill_goal(self, day):
        row = self.db.execute(
            "SELECT configured_target,capacity FROM food_refill WHERE day=?", (day,)
        ).fetchone()
        return tuple(row) if row else None

    def start_food_refill(self, day, configured_target, capacity, value):
        if not 0 <= value < min(1000, capacity, configured_target):
            raise ValueError("补餐记录需要低于触发门槛和目标的饱腹值")
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO food_refill(day,configured_target,capacity,trigger_value) "
                "VALUES(?,?,?,?)", (day, configured_target, capacity, value),
            )

    def clear_food_refill(self, day):
        with self.db:
            self.db.execute("DELETE FROM food_refill WHERE day=?", (day,))

    def unclaimed_food_batch(self, day, selected, before):
        row = self.db.execute(
            "SELECT kind,payload FROM actions WHERE day=? AND status='verified' "
            "AND kind IN ('cook','food_claim') ORDER BY id DESC LIMIT 1", (day,),
        ).fetchone()
        if row is None or row["kind"] != "cook":
            return None
        batch = json.loads(row["payload"])
        count = batch.get("count")
        if (batch.get("item"), batch.get("before")) == (selected, before) and type(count) is int and count > 0:
            return count
        return None

    @contextmanager
    def exclusive(self):
        import msvcrt

        with (self.base / "control.lock").open("a+b") as lock:
            if os.fstat(lock.fileno()).st_size == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("已有一个行商任务正在控制游戏") from None
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

    def prices(self, products, day=None):
        day = day or self.day
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO quotes VALUES(?,?,?,?,?)",
                [
                    (day, p["name"], p["price"], p["qty"], p["rise"])
                    for p in products
                    if p["name"] and p["price"] and p["qty"] is not None
                ],
            )

    def median(self, name, window, day=None):
        day = day or self.day
        values = [
            row[0]
            for row in self.db.execute(
                "SELECT price FROM quotes WHERE name=? AND day < ? AND day >= date(?,?) ORDER BY day",
                (name, day, day, f"-{window} days"),
            )
        ]
        return statistics.median(values) if values else None

    def pending(self):
        return self.db.execute(
            "SELECT * FROM actions WHERE status='pending' ORDER BY id LIMIT 1"
        ).fetchone()

    def last_action_id(self):
        return self.db.execute("SELECT COALESCE(MAX(id), 0) FROM actions").fetchone()[0]

    def verified_gather_points_since(self, item, number):
        rows = self.db.execute(
            "SELECT payload FROM actions WHERE id>? AND kind='field_gather' AND status='verified'",
            (number,),
        )
        total = 0
        for row in rows:
            payload = json.loads(row["payload"])
            if payload.get("item") == item:
                total += payload.get("confirmed_points", 0)
        return total

    def begin(self, kind, payload):
        with self.db:
            if self.pending():
                raise RuntimeError("有待核对的上次操作")
            now = datetime.now(GAME_ZONE)
            cur = self.db.execute(
                "INSERT INTO actions(day,time,kind,status,payload) VALUES(?,?,?,'pending',?)",
                (
                    self.day_at(now),
                    now.isoformat(timespec="seconds"),
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
        return cur.lastrowid

    def record_gather_point(self, number, confirmed):
        """Persist the cumulative count for this receipt before the next input."""
        if type(number) is not int or number < 1:
            raise ValueError("采集流水编号应为正整数")
        if type(confirmed) is not int or confirmed < 0:
            raise ValueError("已确认采集点数应为非负整数")
        with self.db:
            # Reserve the writer before reading so concurrent or stale reports
            # cannot overwrite a newer count or alter a receipt already closed.
            if not self.db.in_transaction:
                self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT payload FROM actions WHERE id=? AND kind='field_gather' AND status='pending'",
                (number,),
            ).fetchone()
            if row is None:
                raise ValueError("没有对应的待核对采集流水")
            payload = json.loads(row["payload"])
            planned = payload.get("points")
            previous = payload.get("confirmed_points", 0)
            if (
                type(planned) is not int
                or planned < 1
                or type(previous) is not int
                or not 0 <= previous <= planned
                or confirmed > planned
            ):
                raise ValueError("已确认点数与本笔采集计划不符")
            if confirmed > previous or "confirmed_points" not in payload:
                payload["confirmed_points"] = confirmed
                self.db.execute(
                    "UPDATE actions SET payload=? WHERE id=?",
                    (json.dumps(payload, ensure_ascii=False), number),
                )

    def finish(self, num, status, detail):
        with self.db:
            cursor = self.db.execute(
                "UPDATE actions SET status=?,detail=? WHERE id=? AND status='pending'",
                (status, detail, num),
            )
            if cursor.rowcount != 1:
                raise ValueError("没有对应的待核对操作")

    def count(self, kind):
        return self.db.execute(
            "SELECT COUNT(*) FROM actions WHERE day=? AND kind=? AND status='verified'",
            (self.day, kind),
        ).fetchone()[0]

    def workshop_claim_target(self, number, day, item, slot):
        """Find the verified batch for a legacy claim without a recorded count."""
        row = self.db.execute(
            "SELECT kind,payload FROM actions WHERE day=? AND id<? AND status='verified' "
            "AND kind IN ('claim','craft') AND json_extract(payload,'$.item')=? "
            "ORDER BY id DESC LIMIT 1", (day, number, item),
        ).fetchone()
        if row is None or row["kind"] != "craft":
            return None
        batch = json.loads(row["payload"])
        start, count = batch.get("stock_before"), batch.get("batches")
        if batch.get("queue_slot") == slot and type(start) is int and start >= 0 and type(count) is int and count > 0:
            return start + count
        return None

    def workshop_order_cards(self, day):
        """Protect today's queued orders from refresh until they leave the board."""
        cards = set()
        rows = self.db.execute(
            "SELECT kind,json_extract(payload,'$.order_card') AS card FROM actions "
            "WHERE day=? AND status='verified' AND kind IN ('craft','submit','refresh') "
            "AND json_extract(payload,'$.order_card') IS NOT NULL ORDER BY id", (day,),
        )
        for kind, card in rows:
            if kind == "craft":
                cards.add(card)
            else:
                cards.discard(card)
        return cards

    def workshop_icons(self):
        return self.db.execute("SELECT item,icon FROM workshop_icons")

    def learn_workshop_icon(self, item, icon):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO workshop_icons VALUES(?,?)", (item, icon))

    def remember_unavailable_order_source(self, day, card, slot, need):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO unavailable_order_sources VALUES(?,?,?,?,?,?)",
                (day, card, slot, need["item"], need["have"], need["want"]),
            )

    def unavailable_order_sources(self, day):
        return [
            tuple(row)
            for row in self.db.execute(
                "SELECT card,slot,item,have,want FROM unavailable_order_sources WHERE day=?",
                (day,),
            )
        ]

    def last_order_refresh(self, day):
        row = self.db.execute(
            "SELECT payload FROM actions WHERE day=? AND kind='refresh' AND status='verified' ORDER BY id DESC LIMIT 1",
            (day,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def refresh_remaining(self):
        rows = self.db.execute(
            "SELECT payload FROM actions WHERE day=? AND kind='refresh' AND status='verified'",
            (self.day,),
        )
        readings = (json.loads(row[0]).get("remaining") for row in rows)
        return min((max(0, v - 1) for v in readings if type(v) is int), default=None)

    def today_prices(self):
        return dict(
            self.db.execute(
                "SELECT name,price FROM quotes WHERE day=? AND price>0", (self.day,)
            )
        )

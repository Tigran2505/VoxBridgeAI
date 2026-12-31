"""Fixed Telegram Stars quotes and durable, single-use payment transitions."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
import time

from dotenv import dotenv_values

TTL = 20 * 60
MAX_QUEUE = 5
DEFAULT_STARS_PER_HOUR = 550
HOUR_MS = 3_600_000
ORDER_ID = re.compile(r"[0-9a-f]{32}")
REFERENCE = "vox1_"


@dataclass(frozen=True)
class Shop:
    enabled: bool = False
    support: str = ""
    stars_per_hour: int = DEFAULT_STARS_PER_HOUR
    owner_control: bool = False

    def __post_init__(self):
        if type(self.stars_per_hour) is not int or self.stars_per_hour < 1:
            raise ValueError("STARS_PER_HOUR must be a positive integer")
        if (self.enabled or self.support) and not re.fullmatch("[A-Za-z][A-Za-z0-9_]{4,31}", self.support):
            raise ValueError("Set SUPPORT_USERNAME before enabling sales")
        if self.price(10_800_000) > 10000:
            raise ValueError("Price exceeds the store limit")

    def price(self, duration_ms):
        if type(duration_ms) is not int or not 0 < duration_ms <= 10_800_000:
            raise ValueError("Invalid duration")
        # Round up once for the whole order, even when delivered in many parts.
        return (duration_ms * self.stars_per_hour + HOUR_MS - 1) // HOUR_MS

    @classmethod
    def load(cls):
        env = dotenv_values(Path(__file__).with_name(".env.shop"), interpolate=False)
        env.update(os.environ)
        # An explicit 0 remains a hard stop, even when this bot was previously opened in chat.
        mode = env.get("SALES_ENABLED", "owner")
        return cls(env.get("SALES_ENABLED") == "1", (env.get("SUPPORT_USERNAME") or "").lstrip("@"),
                   int(env.get("STARS_PER_HOUR") or DEFAULT_STARS_PER_HOUR), mode == "owner")


class Book:
    """One SQLite ledger per bot. No provider credentials, online URLs or media in SQLite."""
    def __init__(self, path):
        self.path = path
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS orders(
                id TEXT PRIMARY KEY, uid INTEGER NOT NULL, ext TEXT NOT NULL, ms INTEGER NOT NULL,
                stars INTEGER NOT NULL, model TEXT NOT NULL, lang TEXT, state TEXT NOT NULL, expires INTEGER NOT NULL,
                charge TEXT UNIQUE, created INTEGER NOT NULL)""")
            columns = {r[1] for r in db.execute("PRAGMA table_info(orders)")}
            if "checkpointed" not in columns:
                db.execute("ALTER TABLE orders ADD COLUMN checkpointed INTEGER NOT NULL DEFAULT 0")
            if "restarts" not in columns:
                db.execute("ALTER TABLE orders ADD COLUMN restarts INTEGER NOT NULL DEFAULT 0")
            if "notice" not in columns:
                db.execute("ALTER TABLE orders ADD COLUMN notice INTEGER")
            db.execute("""CREATE TABLE IF NOT EXISTS payments(
                charge TEXT PRIMARY KEY, uid INTEGER NOT NULL, oid TEXT NOT NULL, stars INTEGER NOT NULL,
                state TEXT NOT NULL, created INTEGER NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS queue ON orders(state, created)")
            db.execute("CREATE INDEX IF NOT EXISTS customer ON orders(uid, created)")
            # Prior USD-based storefront approvals do not authorize a new Stars rate.
            # Existing order quotes and captured payments keep their original amount.
            db.execute("""CREATE TABLE IF NOT EXISTS sales_approval(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), owner INTEGER NOT NULL,
                stars_per_hour INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS tickets(
                code TEXT PRIMARY KEY, uid INTEGER NOT NULL, created INTEGER NOT NULL)""")

    def sales_open(self, owner, shop):
        if not shop.owner_control:
            return shop.enabled
        with self.transaction() as db:
            row = db.execute("SELECT * FROM sales_approval WHERE singleton=1").fetchone()
            return bool(row and owner > 0 and row["owner"] == owner and
                        row["stars_per_hour"] == shop.stars_per_hour)

    def set_sales(self, owner, shop, enabled):
        if not shop.owner_control or owner <= 0:
            raise ValueError("Sales managed by server")
        with self.transaction() as db:
            db.execute("DELETE FROM sales_approval WHERE singleton=1")
            if enabled:
                db.execute("INSERT INTO sales_approval VALUES (1,?,?)", (owner, shop.stars_per_hour))

    def new_ticket(self, code, uid):
        # Only the reply route is stored. Never copy support messages into the ledger.
        now = int(time.time())
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM tickets WHERE uid=? AND created>?", (uid, now-120)).fetchone():
                return False
            db.execute("INSERT INTO tickets VALUES (?,?,?)", (code, uid, now))
            return True

    def ticket_user(self, code):
        with self.transaction() as db:
            row = db.execute("SELECT uid FROM tickets WHERE code=? AND created>?",
                             (code, int(time.time()) - 7*86400)).fetchone()
            return row["uid"] if row else None

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    def get(self, oid):
        with self.transaction() as db:
            return db.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()

    def pending(self, uid):
        with self.transaction() as db:
            return db.execute("""SELECT * FROM orders WHERE uid=? AND state IN
                ('choose','quoted','invoice','checkout','paid','running') ORDER BY created DESC LIMIT 1""",
                              (uid,)).fetchone()

    def last_payment(self, uid):
        with self.transaction() as db:
            return db.execute("SELECT oid,stars,state FROM payments WHERE uid=? ORDER BY rowid DESC LIMIT 1",
                              (uid,)).fetchone()

    def totals(self):
        with self.transaction() as db:
            return {r["state"]: (r["n"], r["amount"]) for r in db.execute(
                "SELECT state,COUNT(*) AS n,SUM(stars) AS amount FROM payments GROUP BY state")}

    def create(self, oid, uid, ext, ms, stars, model):
        if not ORDER_ID.fullmatch(oid) or ext not in (".mp4", ".mp3", ".m4a") or not 0 <= stars <= 10000:
            raise ValueError("Invalid order")
        now = int(time.time())
        with self.transaction() as db:
            db.execute("""INSERT INTO orders(id,uid,ext,ms,stars,model,state,expires,created)
                          VALUES (?,?,?,?,?,?,'choose',?,?)""", (oid, uid, ext, ms, stars, model, now+TTL, now))

    def change(self, oid, uid, old, new, *, language=None):
        with self.transaction() as db:
            return db.execute("""UPDATE orders SET state=?, lang=COALESCE(?,lang)
                WHERE id=? AND uid=? AND state=? AND expires>?""",
                (new, language, oid, uid, old, int(time.time()))).rowcount == 1

    def checkout(self, oid, uid, currency, amount):
        if currency != "XTR" or amount < 1:
            return False
        now = int(time.time())
        with self.transaction() as db:
            if db.execute("SELECT COUNT(*) FROM orders WHERE state IN ('paid','running','checkout')").fetchone()[0] >= MAX_QUEUE:
                return False
            return db.execute("""UPDATE orders SET state='checkout',expires=? WHERE id=? AND uid=?
                AND state='invoice' AND expires>? AND stars=? AND lang IS NOT NULL""",
                (now+TTL, oid, uid, now, amount)).rowcount == 1

    def capture(self, oid, uid, currency, amount, charge):
        """Only a successful_payment update calls this. A second charge must be returned."""
        if currency != "XTR" or not charge:
            return "ignore"
        now = int(time.time())
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM payments WHERE charge=?", (charge,)).fetchone():
                return "duplicate"
            updated = db.execute("""UPDATE orders SET charge=?,state='paid' WHERE id=? AND uid=?
                AND stars=? AND stars>0 AND state='checkout' AND expires>?""",
                (charge, oid, uid, amount, now)).rowcount
            state = "paid" if updated else "refund"
            db.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)", (charge, uid, oid, amount, state, now))
            return state

    def next(self):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM orders WHERE state='paid' ORDER BY created, rowid LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE orders SET state='running' WHERE id=?", (row["id"],))
            return row

    def position(self, oid):
        with self.transaction() as db:
            return db.execute("""SELECT COUNT(*) FROM orders q JOIN orders current ON current.id=?
                WHERE q.state='running' OR (q.state='paid' AND
                (q.created, q.rowid) <= (current.created, current.rowid))""", (oid,)).fetchone()[0]

    def finish(self, row, delivered):
        with self.transaction() as db:
            result = "done" if delivered else "failed"
            if db.execute("UPDATE orders SET state=? WHERE id=? AND state='running'",
                          (result, row["id"])).rowcount and row["charge"]:
                db.execute("UPDATE payments SET state=? WHERE charge=? AND state='paid'",
                           ("done" if delivered else "refund", row["charge"]))

    def mark_started(self, oid):
        with self.transaction() as db:
            return db.execute("""UPDATE orders SET checkpointed=1
                                WHERE id=? AND state='running' AND checkpointed=0""", (oid,)).rowcount == 1

    def remember_notice(self, oid, message_id):
        with self.transaction() as db:
            db.execute("UPDATE orders SET notice=? WHERE id=?", (message_id, oid))

    def recover(self):
        # Only resume jobs protected by an on-disk, per-request journal.
        # Old unjournalled jobs and repeated crash loops go to refunds.
        with self.transaction() as db:
            db.execute("""UPDATE orders SET state='paid', restarts=restarts+1
                          WHERE state='running' AND checkpointed=1 AND restarts<3""")
            db.execute("""UPDATE payments SET state='refund' WHERE state='paid' AND charge IN
                          (SELECT charge FROM orders WHERE state='running')""")
            db.execute("UPDATE orders SET state='failed' WHERE state='running'")

    def expire(self):
        with self.transaction() as db:
            db.execute("DELETE FROM tickets WHERE created<=?", (int(time.time()) - 7*86400,))
            rows = db.execute("""SELECT id FROM orders WHERE state IN
                ('choose','quoted','invoice','checkout') AND expires<=?""", (int(time.time()),)).fetchall()
            db.executemany("UPDATE orders SET state='expired' WHERE id=?", rows)
            return [r["id"] for r in rows]

    def refunds(self):
        with self.transaction() as db:
            return db.execute("SELECT * FROM payments WHERE state='refund' ORDER BY created").fetchall()

    def refunded(self, charge):
        with self.transaction() as db:
            db.execute("UPDATE payments SET state='refunded' WHERE charge=?", (charge,))
            db.execute("UPDATE orders SET state='refunded' WHERE charge=?", (charge,))

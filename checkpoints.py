"""Per-order scratch journal. Only the exclusive shop worker writes it."""
from contextlib import closing, contextmanager
from hashlib import sha256
import sqlite3

from media import MediaError


class Uncertain(MediaError):
    """There may already be a charge or delivery. Never replay this operation."""


class Rejected(MediaError):
    """The connection was not established or the service explicitly rate-limited us."""


class Journal:
    def __init__(self, path, identity, *, resume=False):
        self.path = path
        if resume != path.is_file() or path.is_symlink():
            raise Uncertain("Պատվերի պահված տվյալները հասանելի չեն։")
        with self.transaction() as db:
            if not resume:
                db.execute("CREATE TABLE job (identity TEXT NOT NULL)")
                db.execute("INSERT INTO job VALUES (?)", (identity,))
                db.execute("""CREATE TABLE steps (
                    name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result BLOB)""")
            if db.execute("SELECT identity FROM job").fetchone() != (identity,):
                raise Uncertain("Պատվերի տվյալները փոխվել են։")
            if db.execute("SELECT 1 FROM steps WHERE result IS NULL LIMIT 1").fetchone():
                raise Uncertain("Նախորդ հարցման արդյունքն անհայտ է։ Կրկնակի հարցում չեմ ուղարկի։")

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db

    async def once(self, name, payload, send):
        digest = sha256(payload).hexdigest()
        with self.transaction() as db:
            old = db.execute("SELECT fingerprint,result FROM steps WHERE name=?", (name,)).fetchone()
            if old:
                if old[0] != digest or old[1] is None:
                    raise Uncertain("Չեմ կարող անվտանգ կրկնել հարցումը։")
                return old[1]
            # Persist intent BEFORE sending. A crash in the gap is ambiguous.
            db.execute("INSERT INTO steps VALUES (?,?,NULL)", (name, digest))
        try:
            value = await send()
        except Rejected:
            with self.transaction() as db:
                db.execute("DELETE FROM steps WHERE name=?", (name,))
            raise
        with self.transaction() as db:
            if db.execute("UPDATE steps SET result=? WHERE name=? AND result IS NULL",
                          (value, name)).rowcount != 1:
                raise Uncertain("Չհաջողվեց պահել արդյունքը։")
        return value

    def get(self, name):
        with self.transaction() as db:
            row = db.execute("SELECT result FROM steps WHERE name=?", (name,)).fetchone()
            return row[0] if row else None

    def publish(self, name, result):
        """Replace child results with their parent atomically, bounding disk usage."""
        with self.transaction() as db:
            db.execute("INSERT INTO steps VALUES (?, '', ?)", (name, result))
            db.execute("DELETE FROM steps WHERE name GLOB ?", (name + "/*",))


async def once(journal, name, payload, send):
    if journal is None:
        return await send()
    return await journal.once(name, payload, send)

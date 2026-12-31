"""Host-local process ownership and polling liveness. No Bot API or secrets."""
import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time

MAX_AGE = 150
RESTART_AFTER = 300
# The health file is local to the container, never part of a transfer/backup.
PULSE = Path("/tmp/voxbridge-poll")


@contextmanager
def exclusive(folder):
    """Take the lock before startup recovery can touch another worker's paid jobs."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / ".instance").open("a+b") as file:
        if os.name == "nt":
            import msvcrt
            if not file.tell():
                file.write(b"1")
                file.flush()
            file.seek(0)
            lock = lambda: msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock()
        except OSError as exc:
            raise SystemExit("VoxBridge is already running or its data folder cannot be locked.") from exc
        yield  # Closing the descriptor also releases the lock after a crash.


def healthy(path=PULSE):
    try:
        # Read the file first. A concurrent touch or Windows timestamp
        # rounding can put a fresh pulse a fraction of a second ahead.
        stamp = path.stat().st_mtime
        return -1 <= time.time() - stamp <= MAX_AGE
    except OSError:
        return False


class Monitor:
    def __init__(self, path=None):
        self.path = path
        self.last_success = time.monotonic()
        self.last_touch = None
        if path is not None:
            path.unlink(missing_ok=True)

    def poll_ok(self):
        now = self.last_success = time.monotonic()
        if self.path and (self.last_touch is None or now - self.last_touch >= 30):
            self.path.touch()
            self.last_touch = now

    def stalled(self, store):
        return (not store.loading and not store.queue.busy and
                time.monotonic() - self.last_success >= RESTART_AFTER)

    async def supervise(self, dispatcher, store):
        while True:
            await asyncio.sleep(30)
            if self.stalled(store):
                print("Telegram polling stalled while idle. Stopping for container restart.")
                await dispatcher.stop_polling()
                return


if __name__ == "__main__":
    sys.exit(0 if healthy() else 1)

"""ElevenLabs Dubbing API. Create once. Only status requests are retried."""
import asyncio
import contextlib
import re
import sqlite3
from decimal import Decimal, ROUND_UP
from pathlib import Path

import aiohttp
from yarl import URL

from media import LANGS

ENDPOINT = "https://api.elevenlabs.io/v1/dubbing/project"
# USD per input minute per target. Estimates only, check the provider's price list.
# The project endpoint has no watermark switch. Budget for the higher v1 rate.
MODELS = {"v1": ("dubbing_v1", Decimal("0.50")), "v2.5": ("dubbing_v2.5", Decimal("2.20"))}


class DubbingError(Exception):
    pass


def quote(seconds: float, model: str) -> Decimal:
    return (Decimal(str(seconds)) * MODELS[model][1] / 60).quantize(Decimal("0.01"), rounding=ROUND_UP)


def remaining(db: Path, daily_limit: int | None) -> int | float:
    if daily_limit is None:
        return float("inf")
    if not db.exists():
        return daily_limit
    with contextlib.closing(sqlite3.connect(db)) as con:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='usage'").fetchone()
        if not exists:
            return daily_limit
        row = con.execute("SELECT attempts FROM usage WHERE day=date('now')").fetchone()
        return max(0, daily_limit - (row[0] if row else 0))


def grant_economy_trial(db: Path, utc_day: str):
    """Local operator action only. Retrying the grant cannot restore a used trial."""
    with contextlib.closing(sqlite3.connect(db)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("SELECT date('now')").fetchone()[0] != utc_day:
            raise ValueError("The UTC day changed")
        con.execute("CREATE TABLE IF NOT EXISTS economy_trial "
                    "(day TEXT PRIMARY KEY, used INTEGER NOT NULL CHECK (used IN (0,1)))")
        con.execute("INSERT OR IGNORE INTO economy_trial(day,used) VALUES (?,0)", (utc_day,))


def _has_trial(con):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='economy_trial'").fetchone()


def economy_trial(db: Path) -> bool:
    if not db.exists():
        return False
    with contextlib.closing(sqlite3.connect(db)) as con:
        return bool(_has_trial(con) and con.execute(
            "SELECT 1 FROM economy_trial WHERE day=date('now') AND used=0").fetchone())


def reserve(db: Path, daily_limit: int | None, *, economy=False):
    """Count attempts before sending. No media, user IDs, keys or URLs in this DB."""
    if daily_limit is None:
        return
    with contextlib.closing(sqlite3.connect(db)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        if economy and daily_limit > 0 and _has_trial(con):
            if con.execute("UPDATE economy_trial SET used=1 WHERE day=date('now') AND used=0").rowcount:
                return
        con.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, attempts INTEGER NOT NULL)")
        con.execute("INSERT OR IGNORE INTO usage VALUES (date('now'),0)")
        changed = con.execute("UPDATE usage SET attempts=attempts+1 WHERE day=date('now') AND attempts<?",
                              (daily_limit,)).rowcount
        if changed != 1:
            raise DubbingError("Այսօրվա փորձերի սահմանաչափը լրացել է։ Այն թարմանում է 00:00 UTC-ին։")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", value):
        raise DubbingError("Ծառայությունը չվերադարձրեց նախագծի կամ լեզվի համարը։")
    return value


async def read_status(client, uri, headers):
    async with client.get(uri, headers=headers, allow_redirects=False) as response:
        if response.status in (429, 500, 502, 503, 504):
            return {}
        if response.status != 200:
            raise DubbingError(f"Չստացվեց ստուգել աշխատանքը (HTTP {response.status})։")
        return await response.json()


async def fetch(client, link: str, destination: Path, *, video=False):
    # Signed URL. Preserve its query bytes. Never forward xi-api-key to storage.
    if not isinstance(link, str):
        raise DubbingError("Արդյունքի հղումը բացակայում է։")
    url = URL(link, encoded=True)
    if url.scheme != "https" or not url.host or url.user is not None:
        raise DubbingError("Արդյունքի հղումը սխալ է։")
    async with client.get(url, allow_redirects=False) as response:
        if response.status != 200:
            raise DubbingError("Չստացվեց ներբեռնել պատրաստի ֆայլը։")
        with destination.open("xb") as out:
            async for chunk in response.content.iter_chunked(65536):
                if out.tell() + len(chunk) > (128_000_000 if video else 64_000_000):
                    raise DubbingError("Արդյունքը չափազանց մեծ է։")
                out.write(chunk)
    with destination.open("rb") as source:
        header = source.read(12)
        if video and header[4:8] != b"ftyp":
            raise DubbingError("Ստացված տեսանյութը MP4 չէ։")
        if not video and header[:4] != b"fLaC":
            raise DubbingError("Ստացված ձայնի ձևաչափն անսպասելի էր։")


async def submit(client, key: str, wav: Path, lang: str, model: str) -> Path:
    if not key or lang not in LANGS or model not in MODELS:
        raise DubbingError("Ստուգիր լեզուն, մոդելը և բանալին։")
    headers = {"xi-api-key": key}
    with wav.open("rb") as source:
        data = aiohttp.FormData()
        data.add_field("file", source, filename="clip.wav", content_type="audio/wav")
        data.add_field("model_id", MODELS[model][0])
        data.add_field("target_language", lang)
        async with client.post(ENDPOINT, headers=headers, data=data, allow_redirects=False) as response:
            if not 200 <= response.status < 300:
                raise DubbingError(f"ElevenLabs-ը մերժեց հարցումը (HTTP {response.status})։")
            project = await response.json()
    project_id = identifier(project.get("project_id"))
    languages = project.get("language_ids") or []
    language_id = identifier(languages[0] if languages else None)
    uri = f"{ENDPOINT}/{project_id}/language/{language_id}"
    for attempt in range(120):
        if attempt:
            await asyncio.sleep(5)
        status = await read_status(client, uri, headers)
        if status.get("status") in ("failed", "rejected", "canceled", "cancelled"):
            raise DubbingError("ElevenLabs-ը չկարողացավ ավարտել կրկնօրինակումը։")
        if status.get("status") == "completed":
            output = wav.with_name("dub.flac")
            await fetch(client, (status.get("outputs") or {}).get("lossless_audio"), output)
            return output
    raise DubbingError("Սպասելու ժամանակն ավարտվեց։")


async def dub(key, wav, lang, model):
    async with asyncio.timeout(660):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90),
                                         cookie_jar=aiohttp.DummyCookieJar()) as client:
            return await submit(client, key, wav, lang, model)

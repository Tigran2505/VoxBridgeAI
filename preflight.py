"""Offline launch checks and optional read-only service checks. Never starts polling."""
import argparse
import asyncio
import os
from pathlib import Path
import platform
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import time

import aiohttp
from availability import fish_funded
import gemini
import eco_config
import eco_model
import economy
import longform
import operations
from media import ffmpeg
from orders import Shop


def check_settings():
    from aiogram.utils.token import validate_token
    from bot import load_settings

    token, cfg = load_settings()
    validate_token(token)
    keys = eco_config.load()
    shop = Shop.load()
    if not cfg.allowed(cfg.owner) or not keys.ready:
        raise ValueError("owner, PAID_ENABLED or provider keys")
    if shop.enabled and keys.model != eco_config.PAID:
        raise ValueError("manual sales require paid Fish")
    print("Settings format OK.")
    print(f"Quote for 60 minutes: {shop.price(3600000)} Stars.")


async def check_gemini(key):
    if not key:
        raise ValueError("Missing Gemini key")
    failed = False
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12), trust_env=False) as session:
        for endpoint in gemini.MODELS:
            model = endpoint.removesuffix(":generateContent")
            name = model.split("/")[-1]
            try:
                async with session.get(model, headers={"x-goog-api-key": key}, allow_redirects=False) as response:
                    ok = response.status == 200 and "generateContent" in (await response.json()).get(
                        "supportedGenerationMethods", [])
                    print(f"{name} lookup " + ("OK." if ok else f"failed (HTTP {response.status})."))
                    failed |= not ok
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                print(f"{name} lookup failed ({type(exc).__name__}).")
                failed = True
    if failed:
        raise RuntimeError("Gemini unavailable")


async def check_services():
    """No getUpdates, uploads, generation or payments. Never print API errors or identities."""
    from aiogram import Bot
    from bot import load_settings

    token, cfg = load_settings()
    keys = eco_config.load()
    async with Bot(token) as api:
        await api.get_me(request_timeout=12)
        if (await api.get_webhook_info(request_timeout=12)).url:
            raise RuntimeError("webhook active")
        await api.get_my_star_balance(request_timeout=12)
        chat = await api.get_chat(cfg.owner, request_timeout=12)
        if chat.id != cfg.owner or chat.type != "private":
            raise RuntimeError("owner chat")
    print("Telegram OK. Private owner chat and Stars accessible, no webhook.")
    await check_gemini(keys.gemini)
    funded = await fish_funded(keys.fish)
    if not funded:
        print("Fish API credit empty." if funded is False else "Fish API credit unavailable. Check billing:read.")
        raise RuntimeError("paid sales unavailable")
    print("Fish API credit positive. This does not guarantee TTS access or sufficient funds.")


def check_storage(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(folder).free < 6_000_000_000:
        raise RuntimeError("storage")
    with TemporaryDirectory(dir=folder) as tmp, operations.exclusive(Path(tmp)):
        db = sqlite3.connect(Path(tmp) / "test.db")
        try:
            with db:
                db.execute("CREATE TABLE probe(n INTEGER)")
                db.execute("INSERT INTO probe VALUES(1)")
        finally:
            db.close()
    print(f"Data volume OK. {shutil.disk_usage(folder).free/1e9:.1f} GB free.")


def benchmark(folder):
    # This measures local work only. Tones cannot measure dubbing quality or API speed.
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        src, wav, out = (root / name for name in ("source.mp4", "voice.wav", "out.mp4"))
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=12",
               "-f", "lavfi", "-i", "sine=frequency=340:duration=12",
               "-c:v", "libx264", "-threads", 2, "-preset", "ultrafast",
               "-ac", 2, "-c:a", "aac", src)
        start = time.monotonic()
        ms = longform.probe(src)
        if ms != 12000 or not longform.cut(src, wav, 0, ms):
            raise RuntimeError("input")
        before = time.monotonic()
        speech, bed = economy.separate(wav)
        if speech.shape != bed.shape or speech.shape != (12 * economy.RATE, 2):
            raise RuntimeError("separator output")
        split = time.monotonic()
        longform.encode_part(src, wav, out, 0, ms)
        done = time.monotonic()
        if abs(longform.probe(out) - ms) > 100:
            raise RuntimeError("output")
        print(f"12s synthetic 720p. Input {before-start:.2f}s, CPU separation {split-before:.2f}s, "
              f"output {done-split:.2f}s. Total local {done-start:.2f}s. No AI API time included.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", action="store_true", help="validate local settings format")
    parser.add_argument("--benchmark", action="store_true", help="process synthetic 12s media offline")
    parser.add_argument("--services", action="store_true", help="read-only Telegram, Gemini and Fish checks")
    parser.add_argument("--gemini", action="store_true", help="read-only lookups for the configured Gemini models")
    args = parser.parse_args()
    folder = Path(os.environ.get("VOX_DATA_DIR") or Path(__file__).resolve().parent)
    stage = "runtime"
    try:
        print(f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs.")
        stage = "FFmpeg and UVR model"
        ffmpeg("-version")
        if not eco_model.installed():
            raise RuntimeError("model")
        stage = "storage (writable, at least 6 GB free)"
        check_storage(folder)
        if args.settings or args.services:
            stage = "settings (token, owner, PAID_ENABLED, API keys and pricing)"
            check_settings()
        if args.services:
            stage = "service access (Telegram, Gemini or Fish for sales)"
            asyncio.run(check_services())
        elif args.gemini:
            stage = "Gemini model access"
            asyncio.run(check_gemini(eco_config.load().gemini))
        if args.benchmark:
            stage = "local media benchmark"
            benchmark(folder)
    except (Exception, SystemExit) as exc:
        print(f"FAILED: {stage} ({type(exc).__name__}).")
        return 1
    print("Checks passed. No bot started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

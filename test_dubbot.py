import hashlib
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import imageio_ffmpeg
from aiogram import Bot, Dispatcher
from aiogram.types import Update
import setup_bot

from bot import Job, Queue, Settings, parse_file, process, handlers
from dubbing import DubbingError, ENDPOINT, quote, reserve, submit
from media import MAX_BYTES, MediaError, extract, ffmpeg, render


class Tests(unittest.TestCase):
    def test_settings(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(setup_bot, "ENV", Path(folder) / ".env"), \
             patch.object(setup_bot.eco_config, "FILE", Path(folder) / ".env.economy"):
            token = "123:" + "x" * 32
            setup_bot.save(token, "", "", False, "1")
            self.assertIn("PAID_ENABLED=0", setup_bot.ENV.read_text())
            with self.assertRaises(ValueError):
                setup_bot.save(token, "7", "", True, "1")
            self.assertIn("PAID_ENABLED=0", setup_bot.ENV.read_text())
            setup_bot.eco_config.save(setup_bot.eco_config.Keys("fake-google-local", "fake-fish-local"))
            setup_bot.save(token, "7", "", True, "1")
            self.assertIn("PAID_ENABLED=1", setup_bot.ENV.read_text())

    def test_no_charge_by_default_and_no_duplicate(self):
        self.assertFalse(Settings().can_pay(7))
        q = Queue()
        cfg = Settings(7, "fake", True)
        job = Job(7, "file", ".mp4", 8, time.monotonic()+10)
        token = q.issue(job)
        self.assertIsNone(q.claim(token, 7, cfg))
        job.lang, job.model = "ru", "v1"
        self.assertIsNone(q.claim(token, 8, cfg))
        self.assertIsNone(q.claim(token, 7, Settings(7, "fake", False)))
        self.assertEqual(q.claim(token, 7, cfg), job)
        q.busy = False
        self.assertIsNone(q.claim(token, 7, cfg))
        self.assertIsNone(q.find(q.issue(Job(7, "file", ".mp4", 5, 0)), 7))
        self.assertTrue(handlers(cfg))

    def test_prices(self):
        self.assertEqual(str(quote(60, "v1")), "0.50")
        self.assertEqual(str(quote(60, "v2.5")), "2.20")
        self.assertEqual(str(quote(10, "v1")), "0.09")

    def test_input_limits(self):
        v = SimpleNamespace(mime_type="video/mp4", duration=61, file_size=120, file_id="123")
        msg = SimpleNamespace(from_user=SimpleNamespace(id=1), video=v)
        with self.assertRaises(MediaError):
            parse_file(msg)
        v.duration, v.file_size = 10, MAX_BYTES + 1
        with self.assertRaises(MediaError):
            parse_file(msg)
        v.file_size = 100
        self.assertEqual(parse_file(msg).suffix, ".mp4")

    def test_persistent_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "quota.db"
            reserve(db, 1)
            with self.assertRaises(DubbingError):
                reserve(db, 1)

    def test_real_media(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            src = folder / "example.mp4"
            track = folder / "other.flac"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=2",
                   "-f", "lavfi", "-i", "sine=frequency=350:duration=2", "-c:v", "libx264", "-c:a", "aac", src)
            ffmpeg("-f", "lavfi", "-i", "sine=frequency=700:duration=2", track)
            wav, duration = extract(src)
            self.assertAlmostEqual(duration, 2, delta=.05)
            self.assertTrue(wav.is_file())
            out = render(src, track, "ru")
            info = ffmpeg("-i", out, "-map", "0", "-f", "null", "-").split("Stream mapping:")[0]
            audio = [line for line in info.splitlines() if "Audio: " in line]
            self.assertEqual(len(audio), 2)
            self.assertIn("rus", audio[0])
            self.assertIn("default", audio[0])
            self.assertIn("Original", info)
            def digest(p):
                content = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                         "-i", str(p), "-map", "0:v:0", "-c:v", "copy", "-f", "h264", "pipe:1"])
                return hashlib.sha256(content).hexdigest()
            self.assertEqual(digest(src), digest(out))
            mp3 = render(folder / "input.m4a", track, "it")
            self.assertIn("Audio: mp3", ffmpeg("-i", mp3, "-f", "null", "-"))

    def test_hides_long_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "long.mp3"
            ffmpeg("-f", "lavfi", "-i", "sine=duration=62", "-b:a", "48k", src)
            with self.assertRaises(MediaError):
                extract(src)


class Response:
    def __init__(self, data, status=200):
        self.data = data
        self.status = status
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return self.data

    async def iter_chunked(self, size):
        yield self.data


class FakeApi:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def post(self, url, **kw):
        self.calls.append(("post", str(url), kw))
        return Response({"project_id": "pr", "language_ids": ["ru1"]}, 402 if self.fail else 201)

    def get(self, url, **kw):
        self.calls.append(("get", str(url), kw))
        if len(self.calls) == 2:
            return Response({"status": "completed", "outputs": {"lossless_audio": "https://example.org/a?x=a%2Fb"}})
        return Response(b"fLaCtest")


class Flow(unittest.IsolatedAsyncioTestCase):
    async def test_real_telegram_dispatch_without_network(self):
        for paid in (False, True):
            dp = Dispatcher()
            dp.include_router(handlers(Settings(7, "fake", paid)))
            user = {"id": 7, "is_bot": False, "first_name": "Test"}
            msg = {"message_id": 77, "date": 1730000000, "chat": {"id": 7, "type": "private"}, "from": user}
            clip = {"file_id": "f", "file_unique_id": "a", "width": 480, "height": 320,
                    "file_size": 5000, "duration": 15, "mime_type": "video/mp4"}
            async with Bot("123:fake") as bot:
                with patch.object(bot.session, "make_request", new_callable=AsyncMock) as network, \
                     patch("bot.process", new_callable=AsyncMock) as work:
                    await dp.feed_update(bot, Update(update_id=1, message={**msg, "video": clip}))
                    keyboard = network.await_args.args[1].reply_markup.inline_keyboard
                    token = keyboard[0][0].callback_data.split(":")[0]
                    for i, act in enumerate(("ru", "v1", "pay", "pay"), 2):
                        callback = {"id": str(i), "from": user, "message": msg, "chat_instance": "1",
                                    "data": f"{token}:{act}"}
                        await dp.feed_update(bot, Update(update_id=i, callback_query=callback))
                        if act == "v1":
                            preview = network.await_args.args[1]
                            self.assertIn("$0.13", preview.text)
                            self.assertEqual(preview.reply_markup is not None, paid)
                            work.assert_not_awaited()
                    self.assertEqual(work.await_count, int(paid))

    async def test_mock_api(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.wav"
            src.write_bytes(b"test")
            api = FakeApi()
            result = await submit(api, "fake", src, "ru", "v1")
            self.assertEqual(result.read_bytes(), b"fLaCtest")
            self.assertEqual(api.calls[0][1], ENDPOINT)
            self.assertEqual(api.calls[1][1], ENDPOINT + "/pr/language/ru1")
            self.assertEqual(api.calls[2][1], "https://example.org/a?x=a%2Fb")
            self.assertNotIn("headers", api.calls[2][2])
            self.assertEqual(api.calls[0][2]["headers"], {"xi-api-key": "fake"})
            api = FakeApi(True)
            with self.assertRaises(DubbingError):
                await submit(api, "fake", src, "ru", "v1")
            self.assertEqual(len(api.calls), 1)

    async def test_longer_than_approved(self):
        status, bot = AsyncMock(), AsyncMock()
        cfg = Settings(3, "fake", True)
        job = Job(3, "file", ".mp4", 3, 50, "ru", "v1")
        with patch("bot.extract", return_value=(None, 8)), patch("bot.dub") as provider:
            await process(bot, status, job, cfg, None)
            provider.assert_not_called()
            self.assertIn("իրական".casefold(), status.edit_text.await_args.args[0].casefold())


if __name__ == "__main__":
    unittest.main()

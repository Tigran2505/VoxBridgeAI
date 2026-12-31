"""Offline host, queue and media regression tests."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiogram.exceptions import TelegramRetryAfter
from aiogram.methods import SendDocument

import availability
import bot
import eco_config
import longform
from media import ffmpeg
import operations
from orders import Book, Shop
from storefront import Store


class Host(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_second_instance_cannot_run_recovery(self):
        with operations.exclusive(self.path):
            with self.assertRaises(SystemExit), operations.exclusive(self.path):
                self.fail("Duplicate instance entered recovery")
            with operations.exclusive(self.path / "different"):
                pass
        with operations.exclusive(self.path):
            pass

    def test_health_requires_recent_successful_poll(self):
        path = self.path / "pulse"
        path.touch()
        monitor = operations.Monitor(path)
        self.assertFalse(operations.healthy(path))
        monitor.poll_ok()
        self.assertTrue(operations.healthy(path))
        now = time.time()
        with patch("operations.time.time", return_value=now):
            os.utime(path, (now+.01, now+.01))
            self.assertTrue(operations.healthy(path))
            os.utime(path, (now+10, now+10))
            self.assertFalse(operations.healthy(path))
        past = time.time() - operations.MAX_AGE - 1
        os.utime(path, (past, past))
        self.assertFalse(operations.healthy(path))
        store = SimpleNamespace(loading=False, queue=bot.Queue())
        self.assertFalse(monitor.stalled(store))
        monitor.last_success -= operations.RESTART_AFTER + 1
        self.assertTrue(monitor.stalled(store))
        store.queue.busy = True
        self.assertFalse(monitor.stalled(store))
        store.queue.busy, store.loading = False, True
        self.assertFalse(monitor.stalled(store))

    def test_position_follows_queue_even_with_same_timestamp(self):
        book = Book(self.path / "db")
        with patch("orders.time.time",return_value=1_000_000):
            for n in (1, 2, 3):
                oid = str(n) * 32
                book.create(oid, n, ".mp4", 1000, 1, eco_config.PAID)
                book.change(oid,n,"choose","quoted",language="ru")
                book.change(oid,n,"quoted","invoice")
                self.assertTrue(book.checkout(oid,n,"XTR",1))
                book.capture(oid,n,"XTR",1,str(n))
            self.assertEqual(book.position("3"*32),3)
            first = book.next()
            self.assertEqual(book.position("2"*32),2)
            book.finish(first, True)
            self.assertEqual(book.position("2"*32),1)

    def test_whole_video_preserves_frames_but_partial_clip_reencodes(self):
        src, wav = self.path / "input.mp4", self.path / "speech.wav"
        ffmpeg("-f","lavfi","-i","testsrc2=size=256x144:rate=24:duration=2",
               "-f","lavfi","-i","sine=duration=2","-c:v","libx264","-c:a","aac",src)
        self.assertTrue(longform.cut(src,wav,0,2000))
        whole, part = self.path / "whole.mp4", self.path / "part.mp4"
        with patch.object(longform,"ffmpeg", wraps=ffmpeg) as run:
            longform.encode_part(src,wav,whole,0,2000)
            self.assertNotIn("libx264",run.call_args.args)
            longform.encode_part(src,wav,part,0,1000)
            self.assertIn("libx264",run.call_args.args)
        for video in (src,whole):
            ffmpeg("-i",video,"-map","0:v:0","-c:v","copy","-f","h264",video.with_suffix(".h264"))
        self.assertEqual(src.with_suffix(".h264").read_bytes(),whole.with_suffix(".h264").read_bytes())
        self.assertEqual(longform.probe(part),1000)


class Delivery(unittest.IsolatedAsyncioTestCase):
    async def test_credit_api_read_only_and_fail_closed(self):
        from test_economy import FakeReply
        with patch("aiohttp.ClientSession.get") as get, patch("aiohttp.ClientSession.post") as post:
            for data, status, result in ((b'{"available_credit":"0.50"}',200,True),
                                         (b'{"available_credit":"0"}',200,False),
                                         (b'{"available_credit":"NaN"}',200,None),
                                         (b'{}',200,None),(b'{}',403,None)):
                get.return_value = FakeReply(data,status)
                self.assertIs(await availability.fish_funded("dummy"),result)
            self.assertFalse(get.call_args.kwargs["allow_redirects"])
            self.assertEqual(get.call_args.args[0],"https://api.fish.audio/wallet/self/api-credit")
            post.assert_not_called()

    async def test_digital_silence_never_calls_providers(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"in.mp4"
            ffmpeg("-f","lavfi","-i","color=size=128x96:duration=1",
                   "-f","lavfi","-i","anullsrc=d=1","-c:v","libx264","-c:a","aac",src)
            with patch("economy.plan_audio") as plan, patch("economy.generate") as generate, \
                    patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**10)):
                with self.assertRaisesRegex(longform.MediaError,"խոսք"):
                    await longform.render_order(src,1000,"ru",None,AsyncMock())
                plan.assert_not_awaited()
                generate.assert_not_awaited()

    async def test_wait_for_explicit_telegram_rate_limit_without_second_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root,Shop(True,"ExampleSupport"),bot.Settings(9,enabled=True),None,bot.Queue())
            api, oid = AsyncMock(), "1"*32
            b = store.book
            b.create(oid,7,".mp4",1000,1,eco_config.PAID)
            b.change(oid,7,"choose","quoted",language="ru")
            b.change(oid,7,"quoted","invoice")
            b.checkout(oid,7,"XTR",1)
            b.capture(oid,7,"XTR",1,"test")
            store.folder(oid).mkdir()
            (store.folder(oid)/"source.mp4").write_bytes(b"input")
            limited = TelegramRetryAfter(method=SendDocument(chat_id=7,document="x"),
                                         message="slow down",retry_after=2)
            api.send_document.side_effect=[limited,True]
            with patch.object(store,"ready",return_value=True), \
                    patch.object(store,"keys",return_value=SimpleNamespace(model=eco_config.PAID)), \
                    patch("longform.render_order",return_value=[root/"sample.mp4"]) as render, \
                    patch("storefront.asyncio.sleep",new_callable=AsyncMock) as sleep:
                await store.process(b.next(),api)
                sleep.assert_awaited_once_with(3)
                self.assertEqual(api.send_document.await_count,2)
                render.assert_awaited_once()
                api.refund_star_payment.assert_not_awaited()
                self.assertEqual(b.get(oid)["state"],"done")
                self.assertEqual(store.progress,{})

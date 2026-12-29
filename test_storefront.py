"""Customer checkout, offline Telegram dispatch and long-file media checks."""
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import msgpack
import numpy as np
from unittest.mock import AsyncMock, patch

from aiogram import Bot, Dispatcher
from aiogram.types import Update

import bot
import eco_config
import economy
import longform
import orders
from media import ffmpeg, MediaError
from storefront import Store

OID = "a" * 32
KEYS = eco_config.Keys("test-google-key", "test-fish-key", eco_config.PAID)


class Ledger(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db"
        self.book = orders.Book(self.path)
        self.book.create(OID, 7, ".mp4", 3_600_000, 231, KEYS.model)
        self.assertTrue(self.book.change(OID, 7, "choose", "quoted", language="ru"))
        self.assertTrue(self.book.change(OID, 7, "quoted", "invoice"))

    def test_price(self):
        shop = orders.Shop()
        self.assertFalse(shop.enabled)
        self.assertEqual([shop.price(x) for x in (1000, 3_600_000, 10_800_000)], [1,231,693])
        self.assertEqual(orders.Shop(hourly_cost=Decimal("2.6")).price(3_600_000), 400)
        for bad in (0, -1, 10_800_001):
            with self.assertRaises(ValueError):
                shop.price(bad)
        with self.assertRaises(ValueError):
            orders.Shop(enabled=True)

    def test_atomic_checkout_and_duplicate_charges(self):
        b = self.book
        for uid, cur, qty in ((8,"XTR",231), (7,"USD",231), (7,"XTR",1)):
            self.assertFalse(b.checkout(OID, uid, cur, qty))
        self.assertTrue(b.checkout(OID,7,"XTR",231))
        self.assertFalse(b.checkout(OID,7,"XTR",231))
        self.assertIsNone(b.next())
        self.assertEqual(b.capture(OID,7,"XTR",231,"first"),"paid")
        self.assertEqual(b.capture(OID,7,"XTR",231,"first"),"duplicate")
        self.assertEqual(b.capture(OID,7,"XTR",231,"extra"),"refund")
        row = b.next()
        self.assertEqual(row["charge"],"first")
        self.assertIsNone(b.next())
        b.finish(row,True)
        self.assertEqual(b.get(OID)["state"],"done")
        self.assertEqual([r["charge"] for r in b.refunds()],["extra"])
        self.assertEqual(b.totals(), {"done": (1,231), "refund": (1,231)})

    def test_expired_or_unexpected_never_starts(self):
        for uid, qty, charge in ((8,231,"wrong-user"), (7,1,"wrong-amount"), (7,231,"early")):
            self.assertEqual(self.book.capture(OID,uid,"XTR",qty,charge),"refund")
        with patch("orders.time.time",return_value=self.book.get(OID)["expires"]):
            self.assertFalse(self.book.checkout(OID,7,"XTR",231))
            self.assertEqual(self.book.expire(),[OID])
            self.assertEqual(self.book.capture(OID,7,"XTR",231,"late"),"refund")
        self.assertIsNone(self.book.next())
        self.assertEqual(len(self.book.refunds()),4)

    def test_recovery_no_repeat_after_crash(self):
        self.book.checkout(OID,7,"XTR",231)
        self.book.capture(OID,7,"XTR",231,"charge")
        recovered = orders.Book(self.path)
        recovered.recover()
        self.assertEqual(recovered.next()["uid"],7)
        recovered.recover()
        self.assertIsNone(recovered.next())
        self.assertEqual(recovered.refunds()[0]["charge"], "charge")
        recovered.refunded("charge")
        self.assertFalse(recovered.refunds())


class Checkout(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root, orders.Shop(True, "ExampleSupport"), bot.Settings(9,enabled=True),
                           self.root/"usage.db", bot.Queue())
        for mock in (patch("eco_config.load",return_value=KEYS),patch("eco_model.MODEL",Path(__file__)),
                     patch("eco_model.installed", return_value=True),
                     patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**11))):
            mock.start()
            self.addCleanup(mock.stop)

    def paid(self):
        folder = self.store.folder(OID)
        folder.mkdir()
        (folder/"source.mp4").write_bytes(b"stub")
        b = self.store.book
        b.create(OID,7,".mp4",3_600_000,231,KEYS.model)
        b.change(OID,7,"choose","quoted",language="ru")
        b.change(OID,7,"quoted","invoice")
        b.checkout(OID,7,"XTR",231)
        b.capture(OID,7,"XTR",231,"charge")
        return b.next()

    async def test_failed_processing_refund_persists_and_retries(self):
        api = AsyncMock()
        api.refund_star_payment.side_effect = [TimeoutError(), True]
        with patch.object(longform,"render_order",side_effect=MediaError("bad input")):
            await self.store.process(self.paid(),api)
        self.assertEqual(len(self.store.book.refunds()),1)
        await self.store.refund_pending(api)
        await self.store.refund_pending(api)
        self.assertEqual(api.refund_star_payment.await_count,2)
        self.assertEqual(self.store.book.get(OID)["state"],"refunded")
        self.assertFalse(self.store.folder(OID).exists())

    async def test_delivery_failure_no_repeat(self):
        api = AsyncMock()
        api.send_document.side_effect = [True, TimeoutError()]
        api.refund_star_payment.return_value = True
        with patch.object(longform, "render_order", return_value=[Path("a"),Path("b")]) as render:
            await self.store.process(self.paid(),api)
        api.refund_star_payment.assert_awaited_once_with(user_id=7,telegram_payment_charge_id="charge")
        render.assert_awaited_once()
        self.assertIsNone(self.store.book.next())

    async def test_no_auto_upgrade_owner_or_trial(self):
        row = self.paid()
        with patch("eco_config.load",return_value=eco_config.Keys(KEYS.gemini,KEYS.fish)):
            self.assertFalse(self.store.available())
            self.assertFalse(self.store.ready(row))
        self.assertFalse(Store(self.root,orders.Shop(),self.store.cfg,None,bot.Queue()).available())

    async def test_real_router_payment_and_delivery(self):
        dp = Dispatcher()
        dp.include_router(self.store.router())
        dp.include_router(bot.handlers(self.store.cfg, self.store.queue))
        user = {"id":7,"is_bot":False,"first_name":"Test"}
        msg = {"message_id":5,"date":1730000000,"chat":{"id":7,"type":"private"},"from":user}
        network = AsyncMock()
        async def respond(client, method, **kw):
            return bot.Message.model_validate(msg).as_(client)
        network.side_effect = respond

        async def receive(api, item, link, folder):
            src = folder/"source.mp4"
            src.write_bytes(b"test")
            return src

        async with Bot("123:fake") as api:
            api.session.make_request = network
            async def send(**data):
                await dp.feed_update(api,Update(update_id=1,**data))
            async def click(data,uid=7):
                await send(callback_query={"id":"1","from":dict(user,id=uid),"message":msg,
                                           "chat_instance":"c","data":data})
            with patch.object(longform,"receive",side_effect=receive), \
                 patch.object(longform,"probe",return_value=3_600_000), \
                 patch.object(longform,"render_order",return_value=[Path("result.mp4")]) as render:
                await send(message={**msg,"text":"https://example.org/a.mp4"})
                row = self.store.book.pending(7)
                oid = row["id"]
                cb = f"vb|{oid}|"
                await click(cb+"ru",uid=8)
                self.assertEqual(self.store.book.get(oid)["state"],"choose")
                await click(cb+"ru")
                self.assertIn("231",network.await_args.args[1].text)
                self.assertIn("/terms",network.await_args.args[1].text)
                await click(cb+"confirm")
                await click(cb+"confirm")
                invoices=[c.args[1] for c in network.await_args_list if c.args[1].__api_method__=="sendInvoice"]
                self.assertEqual(len(invoices),1)
                bill=invoices[0]
                self.assertEqual((bill.currency,bill.prices[0].amount),("XTR",231))
                common=dict(currency="XTR",total_amount=231,invoice_payload=bill.payload)
                await send(pre_checkout_query={"id":"pc","from":user,**common})
                self.assertTrue(network.await_args.args[1].ok)
                self.assertIsNone(self.store.book.next())
                render.assert_not_awaited()
                payment=dict(**common,telegram_payment_charge_id="abc",provider_payment_charge_id="")
                update = Update(update_id=8,message={**msg,"successful_payment":payment})
                self.store.journal([update])
                self.assertEqual(self.store.book.get(oid)["state"], "paid")
                for _ in range(2):
                    await send(message={**msg,"successful_payment":payment})
                await self.store.process(self.store.book.next(),api)
                render.assert_awaited_once()
                self.assertEqual(self.store.book.get(oid)["state"],"done")
                self.assertIsNone(self.store.book.next())
                self.assertFalse(self.store.folder(oid).exists())

    async def test_cancel_cannot_be_paid_or_revived(self):
        book = self.store.book
        book.create(OID,7,".mp4",3_600_000,231,KEYS.model)
        self.assertFalse(book.change(OID,8,"choose","cancelled"))
        self.assertTrue(book.change(OID,7,"choose","cancelled"))
        self.assertFalse(book.change(OID,7,"choose","quoted",language="ru"))
        self.assertFalse(book.checkout(OID,7,"XTR",231))
        self.assertEqual(book.capture(OID,7,"XTR",231,"late"),"refund")
        self.assertEqual(book.last_payment(7)["state"], "refund")
        self.assertIsNone(book.last_payment(8))

    async def test_no_narrator_cross_talk(self):
        lines = (economy.Line(1,0,900,"One","Один","neutral"),
                 economy.Line(2,300,1100,"Two","Два","neutral"))
        speech = np.zeros((2*economy.RATE,2))
        with self.assertRaises(MediaError):
            economy.references(lines, speech)
        voices = economy.references(lines, speech, allow_narrator=True)
        for line in lines:
            data = msgpack.unpackb(economy.fish_body(SimpleNamespace(references=voices),line))
            self.assertNotIn("references",data)
            self.assertEqual(data["text"],line.translation)

    async def test_owner_still_has_short_tools(self):
        dp = Dispatcher()
        dp.include_router(self.store.router())
        dp.include_router(bot.handlers(self.store.cfg,self.store.queue))
        async with Bot("123:fake") as api:
            api.session.make_request=AsyncMock()
            msg={"message_id":1,"date":1730000000,"chat":{"id":9,"type":"private"},
                 "from":{"id":9,"is_bot":False,"first_name":"Owner"},"text":"/start"}
            await dp.feed_update(api,Update(update_id=1,message=msg))
            self.assertIn("/economy",api.session.make_request.await_args.args[1].text)
            await dp.feed_update(api,Update(update_id=2,message={**msg,"text":"/sales"}))
            self.assertIn("Առաքված",api.session.make_request.await_args.args[1].text)
            other = dict(msg,chat={"id":7,"type":"private"},text="/sales")
            other["from"] = dict(msg["from"],id=7)
            await dp.feed_update(api,Update(update_id=3,message=other))
            self.assertNotIn("Առաքված",api.session.make_request.await_args.args[1].text)


class LongMedia(unittest.IsolatedAsyncioTestCase):
    def test_3h_exact_segments(self):
        parts = list(longform.spans(10_800_000,300_000))
        self.assertEqual(len(parts),36)
        self.assertEqual(sum(len(list(longform.spans(t,60000))) for _,t in parts),180)
        self.assertEqual(sum(parts[-1]),10_800_000)
        with self.assertRaises(MediaError):
            list(longform.spans(10_800_001,60000))
        self.assertEqual(list(longform.spans(60_001,60000)),[(0,30000),(30000,30001)])

    async def test_parts_and_silence(self):
        with TemporaryDirectory() as tmp, patch.object(longform,"VIDEO_PART_MS",4000), \
                patch.object(longform,"ANALYSIS_MS",2000), \
                patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**11)):
            src=Path(tmp)/"source.mp4"
            ffmpeg("-f","lavfi","-i","testsrc2=s=192x108:r=20:d=8",
                   "-f","lavfi","-i","sine=duration=8","-c:v","libx264","-c:a","aac",src)
            self.assertEqual(longform.probe(src),8000)
            progress=AsyncMock()
            async def fake_voice(path, plan, keys, **kwargs):
                self.assertTrue(kwargs["pcm_only"])
                return path
            fake = SimpleNamespace(lines=[1])
            with patch.object(economy,"plan_audio",side_effect=[fake,economy.NoSpeech(),fake,fake]), \
                 patch.object(economy,"generate",side_effect=fake_voice) as call:
                files=await longform.render_order(src,8000,"ru",KEYS,progress)
            self.assertEqual([longform.probe(f) for f in files],[4000,4000])
            self.assertEqual(call.await_count,3)
            progress.assert_awaited_with(8000,8000)

    async def test_cloud_upload_and_ssrf_limits(self):
        message=SimpleNamespace(video=SimpleNamespace(mime_type="video/mp4",file_size=20_000_000,duration=200))
        api=SimpleNamespace(session=SimpleNamespace(api=SimpleNamespace(is_local=False)),download=AsyncMock())
        with self.assertRaises(MediaError):
            await longform.receive(api,message,None,Path("unused"))
        api.download.assert_not_called()
        with self.assertRaises(MediaError):
            await longform.fetch_link("https://127.0.0.1/movie.mp4",Path("unused"))

    async def test_mixed_audio_duration_and_no_speech(self):
        with TemporaryDirectory() as temp:
            src=Path(temp)/"source.mp3"
            ffmpeg("-f","lavfi","-i","sine=duration=2",src)
            ms=longform.probe(src)
            with patch.object(economy,"plan_audio",side_effect=economy.NoSpeech()), \
                 patch.object(economy,"generate") as voice, \
                 patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**11)):
                with self.assertRaisesRegex(MediaError,"խոսք"):
                    await longform.render_order(src,ms,"ru",KEYS,AsyncMock())
            voice.assert_not_awaited()

"""Customer checkout, offline Telegram dispatch and long-file media checks."""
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
        self.book.create(OID, 7, ".mp4", 3_600_000, 550, KEYS.model)
        self.assertTrue(self.book.change(OID, 7, "choose", "quoted", language="ru"))
        self.assertTrue(self.book.change(OID, 7, "quoted", "invoice"))

    def test_price(self):
        shop = orders.Shop()
        self.assertFalse(shop.enabled)
        for ms, stars in [(1, 1), (1000, 1), (60_000, 10), (900_000, 138), (1_800_000, 275),
                          (2_700_000, 413), (3_600_000, 550), (3_600_001, 551), (5_400_000, 825),
                          (7_200_000, 1100), (9_000_000, 1375), (10_800_000, 1650)]:
            with self.subTest(ms=ms):
                self.assertEqual(shop.price(ms), stars)
        self.assertEqual(orders.Shop(stars_per_hour=400).price(3_600_000), 400)
        for bad in (0, -1, 3334, 1.5, True):
            with self.assertRaises(ValueError):
                orders.Shop(stars_per_hour=bad)
        for bad in (0, -1, 10_800_001):
            with self.assertRaises(ValueError):
                shop.price(bad)
        with self.assertRaises(ValueError):
            orders.Shop(enabled=True)

    def test_legacy_settings_and_quotes(self):
        with patch("orders.dotenv_values", return_value={"COST_PER_HOUR_USD":"1.50",
                                                        "REWARD_USD_PER_STAR":"0.013"}), \
                patch.dict("os.environ", clear=True):
            self.assertEqual(orders.Shop.load().price(3_600_000), 550)
            with patch.dict("os.environ", {"STARS_PER_HOUR":"600"}):
                self.assertEqual(orders.Shop.load().price(5_400_000), 900)
        old = "b" * 32
        self.book.create(old, 8, ".mp4", 3_600_000, 231, KEYS.model)
        self.book.change(old, 8, "choose", "quoted", language="ru")
        self.book.change(old, 8, "quoted", "invoice")
        self.assertFalse(self.book.checkout(old, 8, "XTR", 550))
        self.assertTrue(self.book.checkout(old, 8, "XTR", 231))
        self.assertEqual(self.book.capture(old, 8, "XTR", 231, "original"), "paid")

    def test_atomic_checkout_and_duplicate_charges(self):
        b = self.book
        for uid, cur, qty in ((8,"XTR",550), (7,"USD",550), (7,"XTR",1)):
            self.assertFalse(b.checkout(OID, uid, cur, qty))
        self.assertTrue(b.checkout(OID,7,"XTR",550))
        self.assertFalse(b.checkout(OID,7,"XTR",550))
        self.assertIsNone(b.next())
        self.assertEqual(b.capture(OID,7,"XTR",550,"first"),"paid")
        self.assertEqual(b.capture(OID,7,"XTR",550,"first"),"duplicate")
        self.assertEqual(b.capture(OID,7,"XTR",550,"extra"),"refund")
        row = b.next()
        self.assertEqual(row["charge"],"first")
        self.assertIsNone(b.next())
        b.finish(row,True)
        self.assertEqual(b.get(OID)["state"],"done")
        self.assertEqual([r["charge"] for r in b.refunds()],["extra"])
        self.assertEqual(b.totals(), {"done": (1,550), "refund": (1,550)})

    def test_expired_or_unexpected_never_starts(self):
        for uid, qty, charge in ((8,550,"wrong-user"), (7,1,"wrong-amount"), (7,550,"early")):
            self.assertEqual(self.book.capture(OID,uid,"XTR",qty,charge),"refund")
        with patch("orders.time.time",return_value=self.book.get(OID)["expires"]):
            self.assertFalse(self.book.checkout(OID,7,"XTR",550))
            self.assertEqual(self.book.expire(),[OID])
            self.assertEqual(self.book.capture(OID,7,"XTR",550,"late"),"refund")
        self.assertIsNone(self.book.next())
        self.assertEqual(len(self.book.refunds()),4)

    def test_recovery_no_repeat_after_crash(self):
        self.book.checkout(OID,7,"XTR",550)
        self.book.capture(OID,7,"XTR",550,"charge")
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
        for mock in (patch("availability.fish_funded",return_value=True),
                     patch("eco_config.load",return_value=KEYS),patch("eco_model.MODEL",Path(__file__)),
                     patch("eco_model.installed", return_value=True),
                     patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**11))):
            mock.start()
            self.addCleanup(mock.stop)

    def paid(self):
        folder = self.store.folder(OID)
        folder.mkdir()
        (folder/"source.mp4").write_bytes(b"stub")
        b = self.store.book
        b.create(OID,7,".mp4",3_600_000,550,KEYS.model)
        b.change(OID,7,"choose","quoted",language="ru")
        b.change(OID,7,"quoted","invoice")
        b.checkout(OID,7,"XTR",550)
        b.capture(OID,7,"XTR",550,"charge")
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

    async def test_insufficient_credit_blocks_invoice_and_checkout(self):
        folder = self.store.folder(OID)
        folder.mkdir()
        (folder/"source.mp4").write_bytes(b"test")
        book = self.store.book
        book.create(OID,7,".mp4",3_600_000,550,KEYS.model)
        book.change(OID,7,"choose","quoted",language="ru")
        dp = Dispatcher()
        dp.include_router(self.store.router())
        user = {"id":7,"is_bot":False,"first_name":"Buyer"}
        msg = {"message_id":3,"date":1730000000,"chat":{"id":7,"type":"private"},"from":user}
        async with Bot("123:fake") as api:
            api.session.make_request = AsyncMock(return_value=True)
            with patch("availability.fish_funded",return_value=False):
                await dp.feed_update(api,Update(update_id=2,callback_query={
                    "id":"test","from":user,"message":msg,"chat_instance":"a","data":f"vb|{OID}|confirm"}))
            self.assertEqual(book.get(OID)["state"],"cancelled")
            self.assertNotIn("sendInvoice",[c.args[1].__api_method__ for c in api.session.make_request.await_args_list])
        oid="f"*32
        self.store.folder(oid).mkdir()
        (self.store.folder(oid)/"source.mp4").write_bytes(b"test")
        book.create(oid,7,".mp4",3_600_000,550,KEYS.model)
        book.change(oid,7,"choose","quoted",language="ru")
        book.change(oid,7,"quoted","invoice")
        query=SimpleNamespace(invoice_payload=orders.REFERENCE+oid,from_user=SimpleNamespace(id=7),
                              currency="XTR",total_amount=550,answer=AsyncMock())
        with patch("availability.fish_funded",side_effect=[True,None,False,True]):
            self.assertTrue(await self.store.accepting(fresh=True))
            for expected in (False,False,True):
                await self.store.checkout(query)
                self.assertEqual(query.answer.await_args.kwargs["ok"],expected)
        self.assertIsNone(book.next())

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
                self.assertEqual(self.store.book.get(oid)["state"], "invoice")
                await click(cb+"ru")
                await click(cb+"confirm")
                await click(cb+"confirm")
                invoices=[c.args[1] for c in network.await_args_list if c.args[1].__api_method__=="sendInvoice"]
                self.assertEqual(len(invoices),1)
                bill=invoices[0]
                self.assertEqual((bill.currency,bill.prices[0].amount),("XTR",550))
                self.assertIn("/terms", bill.description)
                self.assertNotIn("Gemini", bill.description)
                self.assertNotIn("Fish", bill.description)
                common=dict(currency="XTR",total_amount=550,invoice_payload=bill.payload)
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

    async def test_start_language_first_one_invoice_one_notice_then_video(self):
        dp = Dispatcher()
        dp.include_router(self.store.router())
        user = {"id":7, "is_bot":False, "first_name":"Viewer"}
        msg = {"message_id":1, "date":1730000000, "chat":{"id":7,"type":"private"}, "from":user}
        async with Bot("123:fake") as api:
            api.session.make_request = AsyncMock(return_value=bot.Message.model_validate(msg).as_(api))
            async def send(**fields):
                await dp.feed_update(api, Update(update_id=1, **fields))
            def calls():
                return [c.args[1] for c in api.session.make_request.await_args_list]

            async def receive(api, item, link, folder):
                src = folder/"source.mp4"
                src.write_bytes(b"sample")
                return src

            await send(message={**msg, "text":"/start"})
            buttons = calls()[-1].reply_markup.inline_keyboard
            select = next(x for row in buttons for x in row if x.callback_data == "vb_lang|ru")
            await send(callback_query={"id":"5", "from":user, "message":msg,
                                       "chat_instance":"a", "data":select.callback_data})
            with patch("longform.receive", side_effect=receive), patch("longform.probe", return_value=3600000):
                await send(message={**msg, "text":"https://example.org/sample.mp4"})
            invoices = [m for m in calls() if m.__api_method__ == "sendInvoice"]
            self.assertEqual(len(invoices), 1)
            bill = invoices[0]
            self.assertEqual(bill.prices[0].amount, 550)
            self.assertEqual(self.store.book.pending(7)["lang"], "ru")
            self.assertIsNone(self.store.book.next())
            common = dict(currency="XTR", total_amount=550, invoice_payload=bill.payload)
            await send(pre_checkout_query={"id":"10", "from":user, **common})
            self.assertTrue(calls()[-1].ok)
            payment = dict(**common, telegram_payment_charge_id="paid", provider_payment_charge_id="")
            for _ in range(2):
                await send(message={**msg, "message_id":3, "successful_payment":payment})
            with patch("longform.render_order", return_value=[Path("result.mp4")]) as render:
                await self.store.process(self.store.book.next(), api)
                render.assert_awaited_once()
            texts = [getattr(m, "text", None) or getattr(m, "description", "") or "" for m in calls()]
            self.assertFalse(any("Gemini" in text or "Fish" in text for text in texts))
            self.assertEqual(sum("Խնդրում եմ սպասեք" in text for text in texts), 1)
            self.assertEqual(sum(m.__api_method__ == "sendDocument" for m in calls()), 1)
            self.assertIn("100%", texts[-1])
            self.assertEqual(self.store.book.totals(), {"done": (1,550)})

    async def test_cancel_cannot_be_paid_or_revived(self):
        book = self.store.book
        book.create(OID,7,".mp4",3_600_000,550,KEYS.model)
        self.assertFalse(book.change(OID,8,"choose","cancelled"))
        self.assertTrue(book.change(OID,7,"choose","cancelled"))
        self.assertFalse(book.change(OID,7,"choose","quoted",language="ru"))
        self.assertFalse(book.checkout(OID,7,"XTR",550))
        self.assertEqual(book.capture(OID,7,"XTR",550,"late"),"refund")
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


class Merchant(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shop = orders.Shop(owner_control=True)
        self.cfg = bot.Settings(9,enabled=True)
        self.store = self.instance()
        self.dp = Dispatcher()
        self.dp.include_router(self.store.router())
        self.api = Bot("123:fake")
        self.addAsyncCleanup(self.api.session.close)
        self.network = AsyncMock(return_value=True)
        self.api.session.make_request = self.network
        self.api.me = AsyncMock(return_value=SimpleNamespace(id=123, username="ExampleBot"))
        self.api.get_my_star_balance = AsyncMock(return_value=SimpleNamespace(amount=1300,nanostar_amount=500000000))
        trial = eco_config.Keys(KEYS.gemini,KEYS.fish)
        for mock in (patch("availability.fish_funded",return_value=True),
                     patch("eco_config.load",return_value=trial),patch("eco_model.MODEL",Path(__file__)),
                     patch("eco_model.installed",return_value=True),
                     patch("shutil.disk_usage",return_value=SimpleNamespace(free=10**11))):
            mock.start()
            self.addCleanup(mock.stop)

    def instance(self):
        return Store(self.root,self.shop,self.cfg,None,bot.Queue())

    def message(self,uid,text):
        return {"message_id":1,"date":1730000000,"chat":{"id":uid,"type":"private"},
                "from":{"id":uid,"is_bot":False,"first_name":"Test"},"text":text}

    async def send(self,text,uid=9):
        await self.dp.feed_update(self.api,Update(update_id=1,message=self.message(uid,text)))
        return self.network.await_args.args[1]

    async def click(self,button,uid=9):
        msg=self.message(9,"sales")
        user=self.message(uid,"")["from"]
        await self.dp.feed_update(self.api,Update(update_id=2,callback_query={
            "id":"test","from":user,"message":msg,"chat_instance":"a","data":button.callback_data}))
        return self.network.await_args.args[1]

    async def review(self):
        dashboard = await self.send("/sales")
        open_button = dashboard.reply_markup.inline_keyboard[0][0]
        review = await self.click(open_button)
        self.assertIn("550",review.text)
        self.assertIn("Fish S3 Pro",review.text)
        return review.reply_markup.inline_keyboard[0][0]

    async def test_only_owner_can_enable_for_this_bot_and_pause(self):
        self.assertFalse(self.store.available())
        confirm = await self.review()
        self.assertFalse(self.store.selling)
        await self.click(confirm,uid=7)
        self.assertFalse(self.store.selling)
        self.api.get_my_star_balance.assert_not_awaited()
        await self.click(confirm)
        self.assertTrue(self.store.available())
        self.assertTrue(self.instance().available())
        self.assertEqual(self.store.keys(False).model,eco_config.PAID)
        self.assertEqual(self.store.keys(True).model,eco_config.FREE)
        self.assertFalse(self.store.book.sales_open(8,self.shop))
        self.assertFalse(self.store.book.sales_open(9,orders.Shop(owner_control=True,stars_per_hour=600)))
        self.assertFalse(self.store.book.sales_open(9,orders.Shop()))
        dashboard = await self.send("/sales")
        await self.click(dashboard.reply_markup.inline_keyboard[0][0])
        self.assertFalse(self.instance().available())
        await self.click(confirm)
        self.assertFalse(self.store.available())
        with self.assertRaises(ValueError):
            self.store.book.set_sales(9,orders.Shop(),True)

    async def test_stale_confirmation_and_telegram_failure(self):
        confirm = await self.review()
        await self.send("/sales")
        await self.click(confirm)
        self.assertFalse(self.store.selling)
        self.api.get_my_star_balance.side_effect=TimeoutError()
        await self.click(await self.review())
        self.assertFalse(self.instance().available())

    async def test_manual_sales_lock_and_reopening(self):
        self.store.set_sales(True)
        with patch("orders.dotenv_values",return_value={}), patch.dict("os.environ",clear=True):
            self.assertEqual(orders.Shop.load(),self.shop)
        with patch("orders.dotenv_values",return_value={"SALES_ENABLED":"0"}), patch.dict("os.environ",clear=True):
            locked = orders.Shop.load()
        self.assertFalse(self.store.book.sales_open(9,locked))
        self.assertFalse(locked.owner_control)

    async def test_paused_store_rejects_checkout_and_refunds_waiting_orders(self):
        self.store.set_sales(True)
        b = self.store.book
        folder = self.store.folder(OID)
        folder.mkdir()
        (folder/"source.mp4").write_bytes(b"stub")
        b.create(OID,7,".mp4",3_600_000,550,KEYS.model)
        b.change(OID,7,"choose","quoted",language="ru")
        b.change(OID,7,"quoted","invoice")
        self.store.set_sales(False)
        query=SimpleNamespace(invoice_payload=orders.REFERENCE+OID,from_user=SimpleNamespace(id=7),
                              currency="XTR",total_amount=550,answer=AsyncMock())
        await self.store.checkout(query)
        self.assertFalse(query.answer.await_args.kwargs["ok"])
        self.store.set_sales(True)
        await self.store.checkout(query)
        self.assertTrue(query.answer.await_args.kwargs["ok"])
        self.assertEqual(b.capture(OID,7,"XTR",550,"charge"),"paid")
        self.store.set_sales(False)
        api=AsyncMock()
        api.refund_star_payment.return_value=True
        with patch.object(longform,"render_order") as render:
            await self.store.process(b.next(),api)
            render.assert_not_awaited()
        api.refund_star_payment.assert_awaited_once()
        self.assertEqual(b.get(OID)["state"],"refunded")

    async def test_balance_is_private_and_not_withdrawable_estimate(self):
        for cmd in ("/balance","/withdraw","/sales"):
            reply = await self.send(cmd,7)
            self.assertIsNone(reply.reply_markup)
            self.assertNotIn("1300",reply.text)
        self.api.get_my_star_balance.assert_not_awaited()
        self.api.me.assert_not_awaited()
        self.store.book.capture("",7,"XTR",55,"extra")
        r = await self.send("/withdraw")
        self.assertIn("1300.5",r.text)
        self.assertIn("55",r.text)
        self.assertIn("Fragment",r.text)
        self.assertIn("21",r.text)
        self.assertTrue(r.protect_content)
        self.assertEqual(r.reply_markup.inline_keyboard[0][0].url,"https://t.me/ExampleBot?profile")
        self.api.get_my_star_balance.side_effect=TimeoutError()
        r = await self.send("/balance")
        self.assertNotIn("1300",r.text)
        self.assertIn("Balance",r.text)
        self.assertEqual({call.args[1].__api_method__ for call in self.network.await_args_list},{"sendMessage"})

    async def test_payment_support_private_replies_rate_limit_and_expiry(self):
        await self.send("/paysupport",7)
        self.assertEqual(self.network.await_count,1)
        await self.send("/paysupport where is my file?",7)
        request = self.network.await_args_list[-2].args[1]
        self.assertEqual(request.chat_id,9)
        self.assertTrue(request.protect_content)
        self.assertIn("where is my file?",request.text)
        code = request.text.split("/reply ")[1].split()[0]
        self.assertEqual(self.instance().book.ticket_user(code),7)
        await self.send("/paysupport repeat",7)
        self.assertEqual(self.network.await_count,4)
        await self.send(f"/reply {code} spoofed",8)
        self.assertEqual(self.network.await_count,5)
        await self.send(f"/reply {code} ready")
        answer = self.network.await_args_list[-2].args[1]
        self.assertEqual(answer.chat_id,7)
        self.assertIn("ready",answer.text)
        with patch("orders.time.time",return_value=10**10):
            self.assertIsNone(self.store.book.ticket_user(code))
            self.store.cleanup()
        self.assertIsNone(self.store.book.ticket_user(code))

    async def test_persisted_paid_order_never_upgrades_owner(self):
        self.store.set_sales(True)
        self.store = self.instance()
        b = self.store.book
        folder = self.store.folder(OID)
        folder.mkdir()
        (folder/"source.mp4").write_bytes(b"stub")
        b.create(OID,7,".mp4",3_600_000,550,KEYS.model)
        b.change(OID,7,"choose","quoted",language="ru")
        b.change(OID,7,"quoted","invoice")
        self.assertTrue(self.store.ready(b.get(OID)))
        self.assertTrue(b.checkout(OID,7,"XTR",550))
        self.assertIsNone(b.next())
        self.assertEqual(b.capture(OID,7,"XTR",550,"successful"),"paid")
        with patch.object(longform,"render_order",return_value=[Path("result.mp4")]) as render:
            await self.store.process(b.next(),AsyncMock())
            self.assertEqual(render.await_args.args[3].model,eco_config.PAID)
        self.assertEqual(b.get(OID)["state"],"done")
        self.assertEqual(self.store.keys(True).model,eco_config.FREE)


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

    async def test_telegram_local_large_file_timeout_and_size_guards(self):
        item = SimpleNamespace(mime_type="video/mp4", file_size=longform.MAX_SOURCE, duration=162, file_id="abc")
        message = SimpleNamespace(video=item)
        api = SimpleNamespace(session=SimpleNamespace(api=SimpleNamespace(is_local=True)), get_file=AsyncMock())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            source = folder / "telegram.mp4"
            source.write_bytes(b"media")
            api.get_file.return_value = SimpleNamespace(file_path=str(source))
            # Simulate full-size files at the boundary without allocating gigabytes.
            real_stat = Path.stat
            def stat(path, *args, **kwargs):
                info = real_stat(path, *args, **kwargs)
                if path in (source, folder/"source.mp4"):
                    return SimpleNamespace(st_size=longform.MAX_SOURCE, st_mode=info.st_mode)
                return info
            with patch.dict("os.environ", LOCAL_BOT_ROOT=str(folder)), patch.object(Path, "stat", stat):
                got = await longform.receive(api, message, None, folder)
                self.assertEqual(got.read_bytes(), b"media")
                api.get_file.assert_awaited_once_with("abc", request_timeout=1800)
                item.file_size += 1
                with self.assertRaises(MediaError):
                    await longform.receive(api, message, None, folder)
                api.get_file.assert_awaited_once()
            item.file_size = 5
            with patch.dict("os.environ", LOCAL_BOT_ROOT=str(folder/"different")):
                with self.assertRaises(MediaError):
                    await longform.receive(api, message, None, folder)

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

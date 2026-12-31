"""Private chat storefront. Only verified Telegram receipts release customer work."""
import asyncio
import contextlib
import logging
import math
import secrets
import shutil
import time
from dataclasses import replace

from aiogram import Bot, F, Router
from aiogram.dispatcher.event.bases import SkipHandler
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import Command
from aiogram.types import (CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup,
                           LabeledPrice, Message, PreCheckoutQuery)

from availability import CreditCheck
from checkpoints import Journal
import eco_config
import eco_model
import longform
import merchant
import video_links
from dubbing import DubbingError, reserve
from media import LANGS, MAX_BYTES, MAX_SECONDS, MediaError
from orders import Book, ORDER_ID, REFERENCE

log = logging.getLogger(__name__)
EXPIRED = "Պատվերը փակ է։ Նորից ուղարկիր ֆայլը։"
BUSY = "Այժմ տեղ չկա։ Փորձիր ավելի ուշ։"
OFF = "Վճարովի պատվերները դեռ փակ են։"
TERMS = ("Օգտագործիր միայն թույլատրված նյութ և խոսողների համաձայնությամբ ձայներ։ "
         "Խոսքը մշակվում է Gemini-ով, ձայնի նմուշներն ու տեքստը՝ Fish Audio-ով։ "
         "Կարճ կամ միաժամանակյա խոսքի համար կարող է կիրառվել սովորական AI ձայն։\n"
         "Գինը վերջնական է՝ մեկ պատվերի համար։ Մշակումը սկսվում է վճարումից հետո։ "
         "Չառաքվելու դեպքում վերադարձնում ենք ամբողջ գումարը Stars-ով։ "
         "Մեծ ֆայլերը կստանաս մասերով։ Ժամանակավոր ֆայլերը հեռացնում ենք պատվերի ավարտին։ "
         "Պահում ենք պատվերի, օգտատիրոջ և վճարման տվյալները հաշվառման համար։\n"
         "Վճարման հարցերով գրիր /paysupport։ Telegram-ը չի սպասարկում այս պատվերը։")


def menu(oid, options=(), width=1):
    buttons = [InlineKeyboardButton(text=label, callback_data=f"vb|{oid}|{action}") for label, action in options]
    rows = [buttons[n:n+width] for n in range(0, len(buttons), width)]
    rows.append([InlineKeyboardButton(text="Չեղարկել", callback_data=f"vb|{oid}|cancel")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def duration(ms):
    minutes, seconds = divmod(math.ceil(ms / 1000), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}"


def invoice_id(payload):
    oid = payload.removeprefix(REFERENCE)
    return oid if payload.startswith(REFERENCE) and ORDER_ID.fullmatch(oid) else ""


def wait_text(percent, dots):
    return f"Խնդրում եմ սպասեք{'.' * dots} {percent}%"


class Progress:
    def __init__(self):
        self.percent = 0
        self.phase = ""
        self.start = None
        self.base = 0
        self.eta = None

    def update(self, done, total, phase):
        fraction = done / total
        if self.start is None:
            self.start, self.base = time.monotonic(), fraction
        self.percent = max(self.percent, min(94, int(fraction * 94)))
        self.phase = phase
        elapsed = time.monotonic() - self.start
        if elapsed >= 10 and fraction > self.base:
            self.eta = max(1, math.ceil(elapsed * (1-fraction) / (fraction-self.base) / 60))

    def description(self):
        remaining = f"մոտ {self.eta} րոպե" if self.eta else "Հաշվարկում եմ ժամանակը"
        return f"{self.phase} · {self.percent}% · {remaining}"

    async def animate(self, bot, uid, message_id):
        dots = 1
        while True:
            await asyncio.sleep(3)
            dots = dots % 3 + 1
            try:
                await bot.edit_message_text(wait_text(self.percent, dots), chat_id=uid,
                                            message_id=message_id, request_timeout=8)
            except TelegramRetryAfter as exc:
                await asyncio.sleep(max(1, exc.retry_after + 1))
            except TelegramBadRequest:
                return
            except Exception:
                await asyncio.sleep(5)


class Store:
    def __init__(self, root, shop, cfg, usage, queue):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root, self.shop, self.cfg = root, shop, cfg
        self.usage, self.queue = usage, queue
        self.book = Book(root / "orders.sqlite3")
        self.selling = self.book.sales_open(cfg.owner, shop)
        self.loading = False
        self.cooldown = {}
        self.recorded = {}
        self.progress = {}
        self.languages = {}
        self.notice_lock = asyncio.Lock()
        self.credit = CreditCheck()
        self.wake = asyncio.Event()
        self.refund_lock = asyncio.Lock()

    def keys(self, owner):
        keys = eco_config.load()
        # The owner can keep testing with their trial model. Only released, paid
        # orders use the production selection from the sales confirmation.
        if not owner and self.shop.owner_control and self.selling and keys.ready:
            return replace(keys, model=eco_config.PAID)
        return keys

    def available(self, owner=False):
        keys = self.keys(owner)
        return (self.cfg.allowed(self.cfg.owner) and keys.ready and eco_model.MODEL.is_file()
                and (owner or (self.selling and keys.model == eco_config.PAID)))

    def set_sales(self, enabled):
        self.book.set_sales(self.cfg.owner, self.shop, enabled)
        self.selling = enabled

    async def accepting(self, *, fresh=False):
        if not self.available():
            return False
        keys = self.keys(False)
        funded = await self.credit.check(keys, fresh=fresh)
        return bool(funded and self.available() and self.keys(False).version() == keys.version())

    def folder(self, oid):
        if not ORDER_ID.fullmatch(oid):
            raise ValueError("Invalid order")
        path = self.root / oid
        if path.is_symlink() or path.resolve().parent != self.root.resolve():
            raise ValueError("Invalid path")
        return path

    def discard(self, oid):
        path = self.folder(oid)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

    def ready(self, row):
        return (row and row["lang"] in LANGS and row["ext"] in longform.TYPES.values()
                and row["model"] == self.keys(row["stars"] == 0).model
                and (self.folder(row["id"]) / ("source"+row["ext"])).is_file()
                and self.available(row["stars"] == 0 and row["uid"] == self.cfg.owner))

    def cleanup(self, startup=False):
        if startup:
            self.book.recover()
        for oid in self.book.expire():
            self.discard(oid)
        if startup:
            for path in self.root.iterdir():
                if not ORDER_ID.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
                    continue
                row = self.book.get(path.name)
                if not row or row["state"] in {"failed","done","expired","cancelled","refunded"}:
                    self.discard(path.name)

    async def prepare(self, message, bot, link, *, attachment=None):
        uid = message.from_user.id
        owner = uid == self.cfg.owner
        if not self.available(owner) or (not owner and not await self.accepting()):
            item = message.video or message.audio
            seconds = getattr(item, "duration", 0) or 0
            if not owner and 0 < seconds <= 10800:
                await message.answer(f"Օրինակային գին՝ {self.shop.price(seconds*1000)} ⭐։ {OFF}")
                return
            await message.answer("Կարգավորիր Economy-ն։" if owner else OFF)
            return
        self.cleanup()
        if self.book.pending(uid):
            await self.status(message)
            return
        if self.loading or self.cooldown.get(uid, 0) > time.monotonic():
            await message.answer("Մի փոքր սպասիր ու կրկին փորձիր։")
            return
        if (sum(1 for p in self.root.iterdir() if ORDER_ID.fullmatch(p.name)) >= 8
                or shutil.disk_usage(self.root).free < 6_000_000_000):
            await message.answer(BUSY)
            return
        self.loading = True
        self.cooldown = {k: v for k, v in self.cooldown.items() if v > time.monotonic()}
        self.cooldown[uid] = time.monotonic() + 20
        oid = secrets.token_hex(16)
        keep = False
        status = None
        try:
            status = await message.answer("Ներբեռնում ու ստուգում եմ ֆայլը…")
            folder = self.folder(oid)
            folder.mkdir(mode=0o700)
            if not await asyncio.to_thread(eco_model.installed):
                raise MediaError("Ձայնավորումը ժամանակավորապես անհասանելի է։")
            async with asyncio.timeout(2700):
                src = await longform.receive(bot, attachment or message, link, folder)
                ms = await asyncio.to_thread(longform.probe, src)
            price = 0 if owner else self.shop.price(ms)
            if not self.available(owner):
                raise MediaError(OFF)
            self.book.create(oid, uid, src.suffix, ms, price, self.keys(owner).model)
            keep = True
            language = self.languages.get(uid)
            if (not owner and language and language[1] > time.monotonic()
                    and self.book.change(oid, uid, "choose", "quoted", language=language[0])):
                await self.invoice(bot, status, self.book.get(oid))
            else:
                await status.edit_text(f"{duration(ms)} · Ընտրիր լեզուն",
                                       reply_markup=menu(oid, [(v[0], k) for k,v in LANGS.items()], 2))
        except Exception as exc:
            log.warning("Order input: %s", type(exc).__name__)
            if status:
                note = str(exc) if isinstance(exc, MediaError) else longform.BAD_LINK if link else longform.BAD_FILE
                await status.edit_text(note)
        finally:
            if not keep:
                self.discard(oid)
            self.loading = False

    async def status(self, msg):
        self.cleanup()
        row = self.book.pending(msg.from_user.id)
        if not row:
            receipt = self.book.last_payment(msg.from_user.id)
            if not receipt:
                await msg.answer("Ակտիվ պատվեր չկա։")
                return
            note = {"refund":"Վերադարձն ընթացքի մեջ է։ /paysupport", "refunded":"Գումարը վերադարձվել է։",
                    "done":"Առաքված է։", "paid":"Վճարված է։"}[receipt["state"]]
            await msg.answer(f"#{receipt['oid'][:8]} · {receipt['stars']} ⭐ · {note}")
            return
        state = row["state"]
        label = {"choose":"Ընտրիր լեզուն", "quoted":"Սպասում եմ հաստատմանը", "invoice":"Սպասում եմ վճարմանը",
                 "checkout":"Ստուգում եմ վճարումը", "paid":"Հերթում է", "running":"Մշակվում է"}[state]
        if state == "paid":
            label += f" · հերթում քո տեղը՝ {self.book.position(row['id'])}"
        elif state == "running":
            label = self.progress.get(row["id"], label)
        buttons = None
        if state == "choose":
            buttons = menu(row["id"], [(v[0], k) for k, v in LANGS.items()], 2)
        elif state == "quoted":
            buttons = menu(row["id"], [("Բացել վճարումը" if row["stars"] else "Ձայնավորել", "confirm")])
        elif state == "invoice":
            buttons = menu(row["id"])
        await msg.answer(f"#{row['id'][:8]} · {label}", reply_markup=buttons)

    async def select(self, cb, bot):
        uid, msg = cb.from_user.id, cb.message
        fields = cb.data.split("|")
        if len(fields) != 3 or not isinstance(msg, Message) or msg.chat.id != uid:
            return await cb.answer(EXPIRED)
        _, oid, action = fields
        row = self.book.get(oid)
        if not row or row["uid"] != uid or row["expires"] <= time.time():
            return await cb.answer(EXPIRED)
        state = row["state"]
        if action == "cancel" and state in ("choose","quoted","invoice"):
            if self.book.change(oid, uid, state, "cancelled"):
                self.discard(oid)
                await cb.answer()
                await msg.edit_text("Չեղարկված է։")
                return
        if action in LANGS and self.book.change(oid, uid, "choose", "quoted", language=action):
            await cb.answer()
            ms = row["ms"]
            length = longform.VIDEO_PART_MS if row["ext"] == ".mp4" else longform.AUDIO_PART_MS
            count = math.ceil(ms / length)
            summary = f"{LANGS[action][0]} · {duration(ms)} · {count} ֆայլ"
            if row["stars"]:
                await self.invoice(bot, msg, self.book.get(oid))
                return
            calls = sum(math.ceil(part / longform.ANALYSIS_MS) for _, part in longform.spans(ms, length))
            cap = calls * .06 if row["model"] == eco_config.PAID else 0
            text = (f"{summary}\nFish Audio · մինչև ${cap:.2f}\n"
                    "Հաստատում ես նյութի և ձայների օգտագործման իրավունքը։")
            await msg.edit_text(text, reply_markup=menu(oid, [("Ձայնավորել", "confirm")]))
            return
        if action != "confirm" or state != "quoted" or not self.ready(row):
            return await cb.answer(EXPIRED)
        if row["stars"] == 0:
            if uid != self.cfg.owner or not self.cfg.allowed(uid) or not self.book.change(oid, uid, "quoted", "paid"):
                return await cb.answer(EXPIRED)
            self.wake.set()
            await cb.answer()
            await msg.edit_text("Ընդունված է։ /status")
            return
        await cb.answer()
        await self.invoice(bot, msg, row)

    async def invoice(self, bot, msg, row):
        oid, uid = row["id"], row["uid"]
        if not row["stars"] or not self.ready(row) or not await self.accepting(fresh=True):
            if self.book.change(oid, uid, "quoted", "cancelled"):
                self.discard(oid)
                await msg.edit_text(OFF)
            return
        if not self.book.change(oid, uid, "quoted", "invoice"):
            return
        try:
            await bot.send_invoice(chat_id=uid, title="VoxBridge · AI ձայնավորում",
                                   description=(f"{duration(row['ms'])} · {LANGS[row['lang']][0]}\n"
                                                "Վճարելով ընդունում ես /terms պայմանները և հաստատում, որ "
                                                "ունես նյութի ու ձայների օգտագործման թույլտվություն։"),
                                   payload=REFERENCE+oid, provider_token="", currency="XTR",
                                   prices=[LabeledPrice(label="Ձայնավորում", amount=row["stars"])],
                                   start_parameter="order_"+oid, protect_content=True)
        except Exception:
            if self.book.change(oid, uid, "invoice", "quoted"):
                await msg.edit_text("Հաշիվը չստեղծվեց։ Փորձիր կրկին։",
                                    reply_markup=menu(oid, [("Բացել վճարումը", "confirm")]))
            return
        with contextlib.suppress(Exception):
            await msg.delete()

    async def checkout(self, query):
        oid = invoice_id(query.invoice_payload)
        ok = False
        if oid:
            row = self.book.get(oid)
            if (row and row["state"] == "invoice" and row["uid"] == query.from_user.id
                    and row["stars"] == query.total_amount > 0 and query.currency == "XTR"
                    and self.ready(row) and shutil.disk_usage(self.root).free >= 3_000_000_000
                    and await self.accepting(fresh=True)):
                ok = self.book.checkout(oid, query.from_user.id, query.currency, query.total_amount)
        await query.answer(ok=bool(ok), error_message=None if ok else "Պատվերը հասանելի չէ։ Գումար չի գանձվել։")

    def capture(self, message):
        p = message.successful_payment
        oid = invoice_id(p.invoice_payload)
        return self.book.capture(oid, message.from_user.id, p.currency, p.total_amount,
                                 p.telegram_payment_charge_id)

    def journal(self, updates):
        # Record receipts before polling can acknowledge the batch with the next offset.
        for update in updates:
            msg = update.message
            if msg and msg.chat.type == ChatType.PRIVATE and msg.successful_payment:
                state = self.capture(msg)
                if state in ("paid", "refund"):
                    self.recorded[(msg.chat.id, msg.message_id)] = state

    async def payment(self, message, bot):
        state = self.recorded.pop((message.chat.id, message.message_id), None) or self.capture(message)
        if state == "paid":
            self.wake.set()
            oid = invoice_id(message.successful_payment.invoice_payload)
            await self.notice(bot, oid)
        elif state == "refund":
            await self.refund_pending(bot)

    async def refund_pending(self, bot):
        async with self.refund_lock:
            for payment in self.book.refunds():
                try:
                    ok = await bot.refund_star_payment(user_id=payment["uid"],
                        telegram_payment_charge_id=payment["charge"])
                except TelegramBadRequest as exc:
                    ok = "CHARGE_ALREADY_REFUNDED" in exc.message.upper()
                except Exception as exc:
                    log.warning("Refund pending: %s", type(exc).__name__)
                    continue
                if ok:
                    self.book.refunded(payment["charge"])
                    with contextlib.suppress(Exception):
                        await bot.send_message(payment["uid"], f"Վերադարձվեց {payment['stars']} ⭐։")

    async def notice(self, bot, oid):
        # A receipt may be handled by the polling journal before the message handler.
        async with self.notice_lock:
            row = self.book.get(oid)
            if not row or row["state"] not in ("paid", "running"):
                return None
            if row["notice"]:
                return row["notice"]
            try:
                msg = await bot.send_message(row["uid"], wait_text(0, 1))
                if type(msg.message_id) is int:
                    self.book.remember_notice(oid, msg.message_id)
                    return msg.message_id
            except Exception as exc:
                log.warning("Progress notice: %s", type(exc).__name__)

    async def process(self, row, bot):
        uid, oid = row["uid"], row["id"]
        label = "#" + oid[:8]
        delivered = False
        notice = None
        animator = None
        meter = Progress()
        reason = None
        try:
            if not self.ready(row):
                raise MediaError("Պատվերի ֆայլը կամ ծառայությունը հասանելի չէ։")
            keys = self.keys(row["stars"] == 0)
            if keys.model != row["model"]:
                raise MediaError("Մոդելը փոխվել է։ Նորից հաստատիր գինը։")
            if row["stars"]:
                if keys.model != eco_config.PAID or not row["charge"]:
                    raise MediaError(OFF)
            else:
                if uid != self.cfg.owner or not self.cfg.allowed(uid):
                    raise MediaError(OFF)
                if not row["checkpointed"]:
                    reserve(self.usage, self.cfg.limit, economy=True)
            src = self.folder(oid) / ("source"+row["ext"])
            stat = src.stat()
            identity = "|".join(map(str, ("v1", oid, row["lang"], row["ms"], keys.model,
                                          stat.st_size, stat.st_mtime_ns, longform.ANALYSIS_MS,
                                          longform.VIDEO_PART_MS, longform.AUDIO_PART_MS)))
            journal = Journal(src.parent / "steps.sqlite3", identity, resume=bool(row["checkpointed"]))
            if not row["checkpointed"] and not self.book.mark_started(oid):
                raise MediaError(EXPIRED)
            notice = await self.notice(bot, oid)
            if notice:
                animator = asyncio.create_task(meter.animate(bot, uid, notice))

            async def progress(done, total, phase="Մշակում եմ"):
                meter.update(done, total, phase)
                self.progress[oid] = meter.description()

            outputs = await longform.render_order(src, row["ms"], row["lang"], keys, progress,
                                                  journal=journal, stage=progress)
            if not outputs:
                raise MediaError("Արդյունքը դատարկ է։")
            for n, path in enumerate(outputs, 1):
                meter.percent = 95 + 5 * (n-1) // len(outputs)
                self.progress[oid] = f"Ուղարկում եմ · {n}/{len(outputs)} · {meter.percent}%"
                caption = f"{LANGS[row['lang']][0]} · {n}/{len(outputs)}" if len(outputs) > 1 else None

                async def deliver():
                    for attempt in range(3):
                        try:
                            await bot.send_document(uid, FSInputFile(path), request_timeout=1800, caption=caption)
                            return b"sent"
                        except TelegramRetryAfter as exc:
                            if attempt == 2 or not 0 <= exc.retry_after <= 120:
                                raise
                            await asyncio.sleep(exc.retry_after + 1)

                await journal.once(f"send-{n}", path.name.encode(), deliver)
            delivered = True
        except Exception as exc:
            log.warning("Order %s failed: %s", label, type(exc).__name__)
            reason = str(exc) if isinstance(exc, (MediaError, DubbingError)) else "Մշակումը չավարտվեց։"
            if row["stars"]:
                reason = "Չհաջողվեց ավարտել։ Սկսում եմ վերադարձը։ /paysupport"
        finally:
            # Cancellation is a restart, not a terminal failure. Keep the paid
            # receipt and its journal together until startup recovery.
            self.progress.pop(oid, None)
            if animator is not None:
                animator.cancel()
                await asyncio.gather(animator, return_exceptions=True)
        self.book.finish(row, delivered)
        self.discard(oid)
        text = "Պատրաստ է · 100% ✅" if delivered else f"{label} · {reason}"
        try:
            if notice:
                await bot.edit_message_text(text, chat_id=uid, message_id=notice)
            elif not delivered:
                await bot.send_message(uid, text)
        except Exception:
            pass
        if row["stars"] and not delivered:
            await self.refund_pending(bot)

    async def worker(self, bot):
        while True:
            self.wake.clear()
            try:
                self.cleanup()
                if not self.queue.busy:
                    row = self.book.next()
                    if row:
                        self.queue.busy = True
                        try:
                            await self.process(row, bot)
                        finally:
                            self.queue.busy = False
                        continue
            except Exception as exc:
                log.error("Order worker: %s", type(exc).__name__)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), 10)

    async def maintenance(self, bot):
        while True:
            try:
                self.cleanup()
                await self.refund_pending(bot)
            except Exception as exc:
                log.error("Order maintenance: %s", type(exc).__name__)
            await asyncio.sleep(120)

    def router(self):
        r = Router(name="voxbridge-orders")
        r.message.filter(F.chat.type == ChatType.PRIVATE)

        @r.pre_checkout_query()
        async def precheckout(query: PreCheckoutQuery):
            await self.checkout(query)

        @r.message(F.successful_payment)
        async def received(msg: Message, bot: Bot):
            await self.payment(msg, bot)

        @r.message(F.refunded_payment)
        async def refunded(msg: Message):
            self.book.refunded(msg.refunded_payment.telegram_payment_charge_id)

        @r.callback_query(F.data.startswith("vb_lang|"))
        async def language(cb: CallbackQuery):
            uid = cb.from_user.id
            code = cb.data.removeprefix("vb_lang|")
            if (code not in LANGS or not isinstance(cb.message, Message)
                    or cb.message.chat.id != uid or uid == self.cfg.owner):
                return await cb.answer(EXPIRED)
            now = time.monotonic()
            self.languages = {k: v for k, v in self.languages.items() if v[1] > now}
            self.languages[uid] = (code, now + 3600)
            await cb.answer()
            await cb.message.edit_text(f"{LANGS[code][0]} · Ուղարկիր տեսանյութը կամ հղումը։")

        @r.callback_query(F.data.startswith("vb|"))
        async def click(cb: CallbackQuery, bot: Bot):
            await self.select(cb, bot)

        @r.message(Command("terms"))
        async def terms(msg: Message):
            await msg.answer(TERMS)

        merchant.register(r, self)

        @r.message(Command("status"))
        async def status(msg: Message):
            await self.status(msg)

        @r.message(Command("price"))
        async def price(msg: Message):
            text = f"1 ժամ՝ {self.shop.price(3_600_000)} ⭐։ Վերջնական գինը կտեսնես վճարումից առաջ։"
            await msg.answer(text if await self.accepting() else f"Օրինակ՝ 1 ժամ ≈ {self.shop.price(3_600_000)} ⭐։ {OFF}")

        @r.message()
        async def intake(msg: Message, bot: Bot):
            uid = msg.from_user.id
            text = (msg.text or msg.caption or "").strip()
            command = (text.split(maxsplit=1) or [""])[0].split("@")[0].lower()
            explicit = command == "/dub"
            owner = uid == self.cfg.owner
            item = msg.video or msg.audio or msg.document
            long_file = item and ((getattr(item, "duration", 0) or 0) > MAX_SECONDS
                                  or (item.file_size or 0) > MAX_BYTES)
            if owner and not explicit and not long_file:
                raise SkipHandler()
            if command == "/start" and not owner:
                self.cleanup()
                if self.book.pending(uid):
                    await self.status(msg)
                    return
                self.languages.pop(uid, None)
                buttons = [InlineKeyboardButton(text=v[0], callback_data="vb_lang|" + k)
                           for k, v in LANGS.items()]
                await msg.answer("Ո՞ր լեզվով ես ուզում լսել։", reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[buttons[n:n+2] for n in range(0, len(buttons), 2)]))
                return
            if command == "/id":
                await msg.answer(str(uid))
                return
            if command in ("/start", "/help") or (not text and not item):
                if not self.available(owner) or (not owner and not await self.accepting()):
                    await msg.answer(f"VoxBridge · {OFF}\nԳնի օրինակ՝ /price · Քո ID-ն՝ /id")
                    return
                limit = "2 ԳԲ" if bot.session.api.is_local else "19 ՄԲ"
                await msg.answer(f"Ուղարկիր MP4, MP3 կամ M4A՝ մինչև {limit} և 3 ժամ։\n"
                                 "Կարող ես նաև ուղարկել MP4 հղում։\n/price · /terms · /status")
                return
            try:
                link = None if item else video_links.shared_link(text)
                if explicit and not item and not link and msg.reply_to_message:
                    original = msg.reply_to_message
                    if original.chat.id == uid and (original.video or original.audio or original.document):
                        await self.prepare(msg, bot, None, attachment=original)
                        return
                if not item and not link:
                    await msg.answer("Ուղարկիր ֆայլ կամ տեսանյութի հղում։ /help")
                    return
                await self.prepare(msg, bot, link)
            except MediaError as exc:
                await msg.answer(str(exc))

        return r

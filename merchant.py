"""Owner controls and private payment support. No wallet credentials or transfers."""
import asyncio
from decimal import Decimal
import re
import secrets
import shutil
import time

from aiogram import Bot, F
from aiogram.filters import Command, CommandObject
from aiogram.types import (CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup,
                           LinkPreviewOptions, Message)

import eco_model

NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
PRIVATE = "Քո պատվերը՝ /status"
EXPIRED = "Նորից գրիր /sales։"
HELP = ("Գրիր /paysupport և հարցդ նույն հաղորդագրությամբ։ Այն կստանա բոտի պատասխանատուն։ "
        "Քարտի տվյալներ, գաղտնաբառ կամ կոդ մի ուղարկիր։")


def owner_chat(store, msg):
    return (store.cfg.owner > 0 and msg.from_user is not None
            and msg.from_user.id == msg.chat.id == store.cfg.owner)


async def balance_text(bot, book, withdraw):
    try:
        value = await bot.get_my_star_balance(request_timeout=10)
        amount = Decimal(value.amount) + Decimal(value.nanostar_amount or 0) / 1_000_000_000
        total = f"Բոտի ընդհանուր մնացորդը՝ {amount:f} ⭐"
    except Exception:
        total = "Մնացորդը չստացվեց։ Ստուգիր Telegram-ում։"
    totals = book.totals()
    reserve = sum(totals.get(s, (0, 0))[1] for s in ("paid", "refund"))
    lines = [total]
    if reserve:
        lines.append(f"Ընթացիկ պատվերների և վերադարձների համար պահիր {reserve} ⭐։")
    if withdraw:
        lines += ["Պրոֆիլ → Edit → Balance → Withdraw։",
                  "Հասանելի գումարը ցույց է տալիս Telegram-ը։ Սպասումը՝ մինչև 21 օր։",
                  "Միայն բոտի տերն է հաստատում դուրսբերումը Fragment-ում՝ իր TON դրամապանակին։ "
                  "Քարտին փոխանցելու համար դրամապանակում ստուգիր վաճառքի հասանելիությունն ու վճարները։"]
    else:
        lines.append("Դուրսբերման հասանելի մասը՝ Telegram-ի Balance բաժնում։ /withdraw")
    return "\n".join(lines)


def register(router, store):
    # One short-lived challenge at a time. Old messages cannot reopen a closed shop.
    challenge = None

    def button(label, action):
        nonlocal challenge
        nonce = secrets.token_hex(10)
        challenge = (nonce, action, time.monotonic() + 180)
        return InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=label, callback_data="shop|" + nonce)]])

    @router.message(Command("balance", "withdraw"))
    async def balance(msg: Message, bot: Bot, command: CommandObject):
        if not owner_chat(store, msg):
            await msg.answer(PRIVATE)
            return
        text = await balance_text(bot, store.book, command.command.lower() == "withdraw")
        markup = None
        try:
            me = await bot.me()
            if me.id == bot.id and re.fullmatch(r"[A-Za-z0-9_]{5,32}", me.username or ""):
                markup = InlineKeyboardMarkup(inline_keyboard=[[
                    InlineKeyboardButton(text="Բացել բոտի պրոֆիլը", url=f"https://t.me/{me.username}?profile")]])
        except Exception:
            pass
        await msg.answer(text, reply_markup=markup, protect_content=True)

    @router.message(Command("sales"))
    async def sales(msg: Message):
        if not owner_chat(store, msg):
            await msg.answer(PRIVATE)
            return
        totals = store.book.totals()
        count, stars = totals.get("done", (0, 0))
        pending, returns = totals.get("refund", (0, 0))
        state = "բաց" if await store.accepting(fresh=True) else "փակ"
        text = (f"Վաճառք՝ {state}\nԱռաքված՝ {count} · {stars} ⭐\n"
                f"Սպասող վերադարձներ՝ {pending} · {returns} ⭐\n/balance · /withdraw")
        markup = None
        if store.shop.owner_control:
            if store.selling:
                markup = button("Կասեցնել վաճառքը", "close")
            else:
                markup = button("Բացել վաճառքը", "review")
        else:
            text += "\nԿառավարումը՝ SALES_ENABLED կարգավորմամբ։"
        if not store.available(True):
            text += "\nՍտուգիր PAID_ENABLED-ը, Economy-ի բանալիները և UVR-ը։"
        elif store.selling and state == "փակ":
            text += ("\nFish API-ի մնացորդը սպառված է։ Լիցքավորելուց հետո գրիր /sales։"
                     if store.credit.last is False else
                     "\nՍտուգիր Fish API-ի մնացորդը, բանալին և billing:read թույլտվությունը։")
        await msg.answer(text, reply_markup=markup, protect_content=True)

    @router.callback_query(F.data.startswith("shop|"))
    async def switch(cb: CallbackQuery, bot: Bot):
        nonlocal challenge
        msg = cb.message
        if (not store.shop.owner_control or not isinstance(msg, Message)
                or cb.from_user.id != store.cfg.owner or msg.chat.id != store.cfg.owner
                or not challenge or cb.data != "shop|" + challenge[0] or challenge[2] <= time.monotonic()):
            return await cb.answer(EXPIRED)
        action = challenge[1]
        current = challenge
        challenge = None
        if action == "close":
            store.set_sales(False)
            await cb.answer()
            await msg.edit_text("Վաճառքը փակ է։ Հերթում մնացած չսկսված վճարումները կվերադարձվեն։ /sales")
            return
        if action == "review":
            await cb.answer()
            text = (f"1 ժամ՝ {store.shop.price(3_600_000)} ⭐։ Գումարը մուտք կգործի այս բոտի հաշվին։\n"
                    "Վճարված պատվերների համար կօգտագործվեն քո Gemini-ն ու վճարովի Fish S3 Pro-ն։ "
                    "Ծախսը կարող է գերազանցել գինը։ Չառաքված պատվերը վերադարձվում է։\n"
                    "Վճարման հարցերը՝ /paysupport։")
            await msg.edit_text(text, reply_markup=button("Հաստատել և միացնել վաճառքը", "open"))
            return
        # Keep a distinct, non-clickable marker until the asynchronous checks finish.
        pending = (current[0], "checking", 0)
        challenge = pending
        await cb.answer()
        try:
            if (not store.available(True) or not await asyncio.to_thread(eco_model.installed)
                    or shutil.disk_usage(store.root).free < 6_000_000_000):
                await msg.edit_text("Ստուգիր PAID_ENABLED-ը, Economy-ն, UVR-ը և 6 ԳԲ ազատ տարածքը։ /sales")
                return
            await bot.get_my_star_balance(request_timeout=10)
        except Exception:
            await msg.edit_text("Չհաջողվեց ստուգել վաճառքի կարգավորումները։ /sales")
            return
        if challenge is not pending or time.monotonic() >= current[2]:
            return
        challenge = None
        store.set_sales(True)
        if await store.accepting(fresh=True):
            await msg.edit_text("Վաճառքը բաց է։ /sales · /balance")
        else:
            await msg.edit_text("Միացումը պահվեց։ Վճարումներն առայժմ փակ են։ Ստուգիր /sales։")

    @router.message(Command("support", "paysupport"))
    async def support(msg: Message, bot: Bot, command: CommandObject):
        if store.shop.support:
            await msg.answer(f"Ուղարկիր պատվերի համարը @{store.shop.support}-ին։")
            return
        if store.cfg.owner <= 0:
            await msg.answer("Աջակցությունը դեռ կարգավորված չէ։")
            return
        if owner_chat(store, msg):
            await msg.answer("Հաճախորդին պատասխանելու համար գրիր /reply կոդ պատասխան։")
            return
        text = (command.args or "").strip()
        if not text or len(text) > 800:
            await msg.answer(f"{HELP}\nՄինչև 800 նիշ։")
            return
        code = secrets.token_hex(6)
        if not store.book.new_ticket(code, msg.from_user.id):
            await msg.answer("Կրկին փորձիր 2 րոպեից։")
            return
        receipt = store.book.last_payment(msg.from_user.id)
        ref = f" · #{receipt['oid'][:8]}" if receipt and receipt["oid"] else ""
        try:
            await bot.send_message(store.cfg.owner, f"Աջակցություն{ref}\n{text}\n\n/reply {code} պատասխան",
                                   link_preview_options=NO_PREVIEW, protect_content=True)
        except Exception:
            await msg.answer("Չստացվեց ուղարկել։ Կրկին փորձիր 2 րոպեից։")
            return
        await msg.answer("Հարցդ ուղարկվեց։ Պատասխանը կստանաս այստեղ։")

    @router.message(Command("reply"))
    async def reply(msg: Message, bot: Bot, command: CommandObject):
        if not owner_chat(store, msg):
            await msg.answer(PRIVATE)
            return
        parts = (command.args or "").split(maxsplit=1)
        uid = store.book.ticket_user(parts[0]) if len(parts) == 2 else None
        if not uid or not parts[1].strip() or len(parts[1]) > 2000:
            await msg.answer("Ստուգիր կոդը և պատասխանը։ Կոդը գործում է 7 օր։")
            return
        try:
            await bot.send_message(uid, "VoxBridge · Աջակցություն\n" + parts[1],
                                   link_preview_options=NO_PREVIEW, protect_content=True)
        except Exception:
            await msg.answer("Պատասխանը չուղարկվեց։")
            return
        await msg.answer("Ուղարկված է։")

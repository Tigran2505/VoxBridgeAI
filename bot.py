"""VoxBridge Telegram storefront and owner tools. Run with Python 3.11+."""
import asyncio
from dataclasses import dataclass
import math
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.methods import GetUpdates
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message
from dotenv import dotenv_values

import lipsync
import eco_config
import eco_model
import operations
import video_links
from orders import Shop
from storefront import Store
from dubbing import DubbingError, MODELS, dub, quote, reserve, remaining, economy_trial
from media import LANGS, MAX_BYTES, MAX_SECONDS, SHORT_SECONDS, MediaError, extract, render

ROOT = Path(__file__).resolve().parent
DATABASE = Path(os.environ.get("VOX_DATA_DIR") or ROOT) / "usage.sqlite3"


def upload_timeout(seconds):
    if seconds <= SHORT_SECONDS:
        return int(os.environ.get("TELEGRAM_UPLOAD_TIMEOUT", "1800"))
    return int(os.environ.get("TELEGRAM_LONG_UPLOAD_TIMEOUT", "3600"))


def validate_timeouts():
    short, long = upload_timeout(SHORT_SECONDS), upload_timeout(SHORT_SECONDS + 1)
    if short <= 0 or long < short:
        raise ValueError("Invalid Telegram upload timeouts")


DELIVERY_UNCONFIRMED = ("Ֆայլը պատրաստ է, բայց Telegram-ով առաքումը չի հաստատվել։ "
                        "Ստուգիր զրույցը։ Կրկին մշակելը կարող է նոր ծախս առաջացնել։")
SYNC_HELP = "Պատասխանիր MP4-ին /sync հրամանով։ Մինչև 60 վրկ։"
RULES = ("Ուղարկիր MP4, MP3, M4A կամ հղում։\n"
         "Մինչև 3 ժամ՝ /dub և MP4 հղում կամ պատասխան ֆայլին։")
RECHECK = ("\n\nՍտուգիր ElevenLabs-ի նախագծերն ու ծախսը, նախքան նորից ուղարկելը։ "
           "Հարցումը կարող է արդեն վճարված լինել։")
MIME = {"video/mp4": ".mp4", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/mpeg": ".mp3"}
LINK_ALTERNATIVES = {
    "file": ("📎 Ուղարկել ֆայլ", "Սեղմիր 📎 → File / Файл ու ընտրիր MP4-ը։ "
             "Երկար ֆայլից մինչև 120 վրկ և 19 ՄԲ հատված ստանալու համար համակարգչում բացիր DubBot → CLIP.cmd։"),
    "other": ("🔗 Փորձել այլ հղում", "Պարզապես ուղարկիր մեկ այլ հանրային հղում։ "
              "Եթե հնարավոր է, ընտրիր հենց հոլովակի էջը կամ ֆայլի ներբեռնման հղումը։"),
    "audio": ("🎧 Ուղարկել միայն ձայնը", "Կարող ես 📎-ով ուղարկել MP3 կամ M4A ֆայլ՝ մինչև 120 վրկ ու 19 ՄԲ։ "
              "Կստանաս թարգմանված MP3։"),
}


async def link_failure(status, reason):
    rows = [[InlineKeyboardButton(text=label, callback_data="alternative_"+key)]
            for key, (label, _) in LINK_ALTERNATIVES.items()]
    await status.edit_text("Չկարողացա ներբեռնել։\n" + reason,
                           reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))


@dataclass(frozen=True)
class Settings:
    owner: int = 0
    key: str = ""
    enabled: bool = False
    limit: int | None = 1

    def allowed(self, uid):
        return self.enabled and self.owner == uid and uid > 0 and (self.limit is None or self.limit > 0)

    def can_pay(self, uid):
        return self.allowed(uid) and bool(self.key)


@dataclass
class Job:
    uid: int
    file_id: str
    suffix: str
    seconds: int
    expires: float
    lang: str = ""
    model: str = ""
    sync_duration: float = 0
    reviewing: bool = False
    clip: video_links.Clip | None = None
    settings_version: str = ""
    plan: object | None = None


class Queue:
    def __init__(self):
        self.jobs = {}
        self.busy = False

    def issue(self, job):
        self.jobs = {k: v for k, v in self.jobs.items() if v.expires > time.monotonic() and v.uid != job.uid}
        if len(self.jobs) >= 128:
            self.jobs.pop(next(iter(self.jobs)))
        token = secrets.token_hex(8)
        self.jobs[token] = job
        if job.clip is not None:
            # Keep only the inspected bytes for this quote. Never redownload a changed link.
            asyncio.get_running_loop().call_later(max(0, job.expires - time.monotonic()),
                                                  self.jobs.pop, token, None)
        return token

    def find(self, token, uid):
        job = self.jobs.get(token)
        if job and job.uid == uid and time.monotonic() < job.expires:
            return job
        return None

    def claim(self, token, uid, cfg):
        job = self.find(token, uid)
        if (self.busy or not job or job.reviewing or not cfg.can_pay(uid)
                or job.lang not in LANGS or job.model not in MODELS):
            return None
        self.busy = True
        return self.jobs.pop(token)

    def claim_sync(self, token, uid, cfg, action):
        job = self.find(token, uid)
        if (self.busy or not job or not cfg.can_pay(uid) or not job.reviewing or job.lang
                or job.suffix != ".mp4" or not 0 < job.sync_duration <= lipsync.MAX_SECONDS
                or action not in ("first5", "whole")
                or (action == "first5" and job.sync_duration <= lipsync.SAMPLE)):
            return None
        self.busy = True
        return self.jobs.pop(token)


def keyboard(token, items, columns=1):
    buttons = [InlineKeyboardButton(text=label, callback_data=f"{token}:{op}") for label, op in items]
    rows = [buttons[i:i+columns] for i in range(0, len(buttons), columns)]
    rows.append([InlineKeyboardButton(text="Չեղարկել", callback_data=f"{token}:cancel")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def parse_file(message, *, owner=None):
    item = message.video or message.audio or message.document
    if not item or item.mime_type not in MIME:
        raise MediaError(RULES)
    if not item.file_size or item.file_size > MAX_BYTES:
        raise MediaError("Ֆայլը շատ մեծ է կամ չափը չի նշվել։ Ուղարկիր մինչև 19 ՄԲ։")
    # A document with no duration must get a quote ceiling before the language menu.
    duration = getattr(item, "duration", None) or 0
    if not 0 <= duration <= MAX_SECONDS:
        raise MediaError("Այս տարբերակով կարող ես փորձել մինչև 120 վայրկյան։")
    return Job(owner if owner is not None else message.from_user.id, item.file_id,
               MIME[item.mime_type], duration, time.monotonic()+600)


async def materialize(bot, job, src):
    if job.clip is not None:
        await asyncio.to_thread(src.write_bytes, job.clip.data)
    else:
        await bot.download(job.file_id, destination=src, timeout=90)


async def upload_result(bot: Bot, message: Message, path: Path, caption: str, *, seconds: float, preview=False):
    file = FSInputFile(path)
    if preview:
        request = message.answer_video(file, caption=caption, supports_streaming=True)
    elif path.suffix == ".mp4":
        request = message.answer_document(file, caption=caption)
    else:
        request = message.answer_audio(file, caption=caption)
    # Pass the transport timeout to Bot.__call__, outside the Telegram method fields.
    timeout = upload_timeout(seconds)
    print(f"Telegram upload {request.__api_method__} timeout={timeout}s")
    try:
        await bot(request, request_timeout=timeout)
    except Exception as error:
        print("Telegram upload unconfirmed", type(error).__name__)
        raise
    print("Telegram upload confirmed")


async def review_sync(bot, status, job, token, queue, cfg):
    """Inspect locally. No provider access or quota reservation until explicit approval."""
    if job.suffix != ".mp4" or not cfg.can_pay(job.uid) or job.lang:
        await status.edit_text("Lipsync-ի համար պետք է սեփականատիրոջ MP4 ֆայլ։")
        return
    if queue.busy:
        await status.edit_text("Մեկ այլ ֆայլ է մշակվում։ Սպասիր ավարտին ու նորից գրիր /sync։")
        return
    queue.busy = True
    try:
        await status.edit_text("Տեղում ստուգում եմ MP4-ը և հաշվում գինը։ ElevenLabs-ին ոչինչ չի ուղարկվել։")
        with TemporaryDirectory(prefix="vox-check-") as tmp:
            src = Path(tmp) / "dub.mp4"
            await materialize(bot, job, src)
            seconds = await asyncio.to_thread(lipsync.inspect_video, src)
        whole = lipsync.price(seconds)
        sample = lipsync.price(lipsync.SAMPLE)
        total = f"Ամբողջը՝ {seconds:g} վրկ · ≈ $"+str(whole)
        options = []
        if seconds > lipsync.SAMPLE:
            total += f"\nԱռաջին 5 վրկ · ≈ $"+str(sample)
            options.append((f"Հաստատում եմ · 5 վրկ · ≈ $"+str(sample), "first5"))
        options.append((f"Հաստատում եմ · ամբողջը · ≈ $"+str(whole), "whole"))
        info = ("👄 Lipsync · առանց նոր թարգմանության\n" + total +
                "\nԳինը մոտավոր է՝ մինչև 1080p, $3.30/րոպե։ Վերջնական ծախսը կախված է հաշվի սակագնից։\n\n")
        if not remaining(DATABASE, cfg.limit):
            queue.jobs.pop(token, None)
            await status.edit_text(info + "Օրական փորձերն ավարտվել են։ Նորից պատասխանիր ֆայլին /sync-ով "
                                   "00:00 UTC-ից հետո։ Այս ստուգումը կրեդիտ չծախսեց։")
            return
        if queue.find(token, job.uid) is not job:
            await status.edit_text("Հարցումը փոխվել կամ ավարտվել է։ Նորից գրիր /sync։")
            return
        job.sync_duration = seconds
        await status.edit_text(info + "ElevenLabs-ը կստանա պատկերը և ձայնը։ "
                               "Հաստատիր ծախսը և փոփոխման թույլտվությունը։",
                               reply_markup=keyboard(token, options))
    except (MediaError, TelegramAPIError, OSError, TimeoutError) as error:
        queue.jobs.pop(token, None)
        note = str(error) if isinstance(error, MediaError) else "Չստացվեց ստանալ MP4-ը։ Նորից ուղարկիր ֆայլը։"
        await status.edit_text(note + "\nElevenLabs-ին ոչինչ չի ուղարկվել։")
    finally:
        queue.busy = False


async def process_sync(bot, status, job, action, cfg):
    sent = False
    out = None
    delivered = False
    seconds = lipsync.SAMPLE if action == "first5" else job.sync_duration
    try:
        if not cfg.can_pay(job.uid) or not job.reviewing or not 0 < seconds <= job.sync_duration:
            raise DubbingError("Մշակումը փակ է։")
        await status.edit_text("Պատրաստում եմ պատկերը և առաջին ձայնուղին…")
        with TemporaryDirectory(prefix="vox-sync-") as tmp:
            src = Path(tmp) / "dub.mp4"
            await materialize(bot, job, src)
            staged = await asyncio.to_thread(lipsync.prepare, src, seconds)
            await status.edit_text("👄 Հարմարեցնում եմ շուրթերի շարժումը։ Սա կարող է մի քանի րոպե տևել։")
            reserve(DATABASE, cfg.limit)
            sent = True
            video = await lipsync.sync(cfg.key, staged)
            out = await asyncio.to_thread(lipsync.restore_audio, src, video, seconds)
            await upload_result(bot, status, out, f"👄 VoxBridge · AI Lipsync · {seconds:g} վրկ\n"
                                "Շուրթերի շարժումը փոփոխված է։ Պահված է ուղարկածդ ձայնը։", seconds=seconds)
            delivered = True
            preview = await asyncio.to_thread(lipsync.comparison, staged, out)
            await upload_result(bot, status, preview,
                                "Ձախում՝ մինչև փոփոխությունը։ Աջում՝ AI Lipsync-ից հետո։", seconds=lipsync.SAMPLE, preview=True)
        note = "Պատրաստ է։ Համեմատության համար լրացուցիչ կրեդիտ չծախսվեց։"
    except Exception as error:
        print("Lipsync:", type(error).__name__)
        if delivered:
            note = "Շտկված MP4-ն ուղարկված է։ Համեմատության հոլովակը չստացվեց։"
        elif out is not None:
            note = DELIVERY_UNCONFIRMED
        else:
            note = str(error) if isinstance(error, (MediaError, DubbingError)) else "Lipsync-ը չավարտվեց։"
            note += ("\nՍտուգիր ծախսը նորից փորձելուց առաջ։" if sent else
                     "\nElevenLabs-ին ոչինչ չի ուղարկվել։")
    try:
        await status.edit_text(note)
    except TelegramAPIError:
        pass


async def process(bot, status, job, cfg, database):
    sent = False
    uploading = False
    try:
        await status.edit_text("Ստուգում եմ ֆայլն ու առանձնացնում ձայնը…")
        with TemporaryDirectory(prefix="dubbot-") as tmp:
            src = Path(tmp) / ("source" + job.suffix)
            await materialize(bot, job, src)
            wav, seconds = await asyncio.to_thread(extract, src)
            if quote(seconds, job.model) > quote(job.seconds, job.model):
                raise MediaError("Իրական տևողությունը մեծացնում է հաշվարկված գինը։ Ուղարկիր որպես ֆայլ։")
            if not cfg.can_pay(job.uid):
                raise DubbingError("Վճարովի մշակումը փակ է։")
            await status.edit_text("Ձայնը պատրաստ է։ Սկսում եմ կրկնօրինակումը։ Սա կարող է մի քանի րոպե տևել։")
            reserve(database, cfg.limit)
            sent = True
            track = await dub(cfg.key, wav, job.lang, job.model)
            out = await asyncio.to_thread(render, src, track, job.lang)
            label = f"AI կրկնօրինակում · {LANGS[job.lang][0]} · {job.model}"
            if out.suffix == ".mp4":
                label += "\nԲնօրինակ ձայնը նույնպես կա։ VLC → Audio → Audio Track։"
                if seconds <= lipsync.MAX_SECONDS:
                    label += "\n👄 Շուրթերի շարժումը շտկելու համար պատասխանիր այս ֆայլին /sync հրամանով։"
            uploading = True
            await upload_result(bot, status, out, label, seconds=seconds)
            uploading = False
        note = "Պատրաստ է։ Նոր փորձի համար ուղարկիր հաջորդ ֆայլը։"
    except (DubbingError, MediaError) as error:
        note = str(error) + (RECHECK if sent else "\nElevenLabs-ին հարցում չի ուղարկվել։")
    except Exception as error:
        # Avoid exposing tokens, signed URLs, chat content or upstream bodies.
        print("Job error:", type(error).__name__)
        note = DELIVERY_UNCONFIRMED if uploading else (
            "Չստացվեց ավարտել։" + (RECHECK if sent else "\nElevenLabs-ին հարցում չի ուղարկվել։"))
    try:
        await status.edit_text(note)
    except TelegramAPIError:
        pass


ECO_HELP = "Gemini + Fish Audio · կարճ հոլովակ՝ մինչև 2 րոպե։ Երկար նյութի համար՝ /dub։"


def economy_status():
    keys = eco_config.load()
    if not keys.ready or not eco_model.installed():
        return "Ստուգիր Economy-ի կարգավորումները և UVR մոդելը։ Բանալիները Telegram մի՛ ուղարկիր։"
    return "Պատրաստ է · " + keys.model + "։ Մնացած փորձերը՝ /limit։"


async def economy_flow(bot, msg, selected, action, cfg, queue):
    import economy
    keys = eco_config.load()
    requested = False
    uploading = False
    analyzing = action == "analyze"
    try:
        if not keys.ready or keys.version() != selected.settings_version:
            raise MediaError("Կարգավորումները փոխվել են։ Նորից ուղարկիր հոլովակը։")
        if not cfg.allowed(selected.uid):
            raise MediaError("Economy-ն փակ է։")
        with TemporaryDirectory(prefix="vox-eco-") as tmp:
            src = Path(tmp) / ("source" + selected.suffix)
            if analyzing:
                print(f"Economy: preparing clip, up to {selected.seconds}s")
                await msg.edit_text("Առանձնացնում եմ խոսքն ու ֆոնը համակարգչում։ Սա կարող է մի քանի րոպե տևել։")
                await materialize(bot, selected, src)
                wav, seconds = await asyncio.to_thread(extract, src)
                if math.ceil(seconds) > selected.seconds:
                    raise MediaError("Ֆայլն ավելի երկար է, քան նշված էր։ Որպես File ուղարկիր։")

                async def reserve_analysis():
                    nonlocal requested
                    await msg.edit_text("Gemini-ով որոշում եմ խոսողներին, խոսքի ժամանակներն ու թարգմանությունը։")
                    reserve(DATABASE, cfg.limit, economy=True)
                    requested = True
                    print("Economy: separation complete, requesting Gemini translation")

                plan = await economy.plan_audio(wav, selected.lang, keys, reserve_analysis)
                selected.plan = plan
                selected.seconds = math.ceil(seconds)
                print(f"Economy: translation ready, {len(plan.lines)} lines, {selected.seconds}s")
                if keys.model != eco_config.FREE:
                    if selected.clip is None:
                        selected.clip = video_links.Clip(await asyncio.to_thread(src.read_bytes), seconds, "Telegram")
                    selected.expires = time.monotonic() + 600
                    token = queue.issue(selected)
                    await msg.edit_text(plan.preview() + "\nԿոճակները գործում են 10 րոպե։",
                                        reply_markup=keyboard(token, [(f"Հաստատում եմ Fish · ≈ {plan.cost} USD", "speak")]))
                    return
            else:
                await materialize(bot, selected, src)
            await msg.edit_text(f"Fish Audio · ձայնավորում եմ {len(selected.plan.lines)} տող։")
            analyzing = False
            requested = True
            out = await economy.generate(src, selected.plan, keys)
            label = f"🎙 Economy · AI ձայնավորում · {LANGS[selected.lang][0]} · {len(selected.plan.references)} խոսող"
            if selected.suffix == ".mp4":
                label += "\nԵրկրորդ ձայնուղին բնօրինակն է։"
                if cfg.can_pay(selected.uid) and selected.seconds <= lipsync.MAX_SECONDS:
                    label += " Շուրթերի համար /sync-ն առանձին վճարովի է։"
            uploading = True
            await upload_result(bot, msg, out, label, seconds=selected.seconds)
            uploading = False
        note = "Պատրաստ է։ Հաջորդ հոլովակի համար ուղարկիր նոր ֆայլ կամ հղում։"
    except Exception as error:
        print("Economy:", type(error).__name__)
        note = str(error) if isinstance(error, (DubbingError, MediaError)) else "Economy-ի մշակումը չավարտվեց։"
        if uploading:
            note = DELIVERY_UNCONFIRMED
        elif requested:
            note += ("\nՍտուգիր Gemini-ի օգտագործումը։ Fish-ին խոսք չի ուղարկվել։" if analyzing else
                     "\nՍտուգիր Fish-ի ծախսը։ Անորոշ արդյունքով հարցումը չի կրկնվում։")
        else:
            note += "\nԱյս քայլից արտաքին ծառայության հարցում չի ուղարկվել։"
    try:
        await msg.edit_text(note)
    except TelegramAPIError:
        pass


def handlers(cfg, queue=None):
    router, queue = Router(), queue or Queue()
    router.message.filter(F.chat.type == ChatType.PRIVATE)

    @router.message(Command("id"))
    async def identify(message: Message):
        await message.answer(f"Քո Telegram ID-ն՝ {message.from_user.id}")

    @router.message(Command("start", "help"))
    async def start(message: Message):
        extra = "/economy · /limit · /sales · /balance" if cfg.allowed(message.from_user.id) else "Միայն գնի հաշվարկ · /id"
        if cfg.can_pay(message.from_user.id):
            extra += " · /sync"
        limit = "2 ԳԲ" if message.bot and message.bot.session.api.is_local else "19 ՄԲ"
        await message.answer(f"🎧 VoxBridge AI\n{RULES}\nTelegram-ով՝ մինչև {limit}։\n{extra}")

    @router.message(Command("economy"))
    async def economy_help(message: Message):
        if cfg.allowed(message.from_user.id):
            await message.answer(ECO_HELP + "\n\n" + economy_status())
        else:
            await message.answer("Economy-ն հասանելի է միայն բոտի սեփականատիրոջը։")

    @router.message(Command("limit"))
    async def allowance(message: Message):
        if cfg.allowed(message.from_user.id):
            if cfg.limit is None:
                await message.answer("Քեզ համար օրական սահման չկա։ Ծառայությունների սահմանները գործում են։")
                return
            extra = "\n🟢 Միայն Economy-ի համար կա 1 հավելյալ փորձ։" if economy_trial(DATABASE) else ""
            await message.answer(f"Ընդհանուր օրական փորձեր՝ {remaining(DATABASE, cfg.limit)}/{cfg.limit}։"
                                 + extra + "\nՍահմանը թարմանում է 00:00 UTC-ին։")
        else:
            await message.answer("Միայն գնի հաշվարկ։")

    @router.message(Command("sync"))
    async def sync_reply(message: Message, bot: Bot):
        uid = message.from_user.id
        if not cfg.can_pay(uid):
            await message.answer("Lipsync-ը հասանելի է միայն միացված վճարովի ռեժիմի սեփականատիրոջը։")
            return
        original = message if message.video or message.document else message.reply_to_message
        if not original or original.chat.id != uid:
            await message.answer(SYNC_HELP)
            return
        try:
            job = parse_file(original, owner=uid)
            if job.suffix != ".mp4":
                raise MediaError("Շուրթերի համար պետք է MP4 տեսանյութ՝ ձայնով։")
        except MediaError as err:
            await message.answer(str(err))
            return
        job.reviewing = True
        token = queue.issue(job)
        status = await message.answer("👄 Ստուգում եմ հոլովակը…")
        await review_sync(bot, status, job, token, queue, cfg)

    def language_menu(job):
        token = queue.issue(job)
        menu = keyboard(token, [(v[0], k) for k, v in LANGS.items()], 2)
        if job.suffix == ".mp4" and job.seconds <= lipsync.MAX_SECONDS and cfg.can_pay(job.uid):
            menu.inline_keyboard.insert(-1, [InlineKeyboardButton(
                text="👄 Հարմարեցնել շուրթերը · պահել այս ձայնը", callback_data=f"{token}:sync")])
        return menu

    @router.message(F.text)
    async def receive_link(message: Message):
        text = message.text.strip()
        command, *args = text.split(maxsplit=1) or [""]
        explicit = command.split("@", 1)[0].lower() == "/link"
        if explicit:
            text = args[0].strip() if args else ""
        try:
            text = video_links.shared_link(text)
        except MediaError as err:
            await message.answer(str(err))
            return
        if not text:
            await message.answer(video_links.HELP if explicit else RULES + "\n\n" + video_links.HELP)
            return
        uid = message.from_user.id
        if not cfg.allowed(uid):
            await message.answer("Հղումներով ներբեռնումը հասանելի է միայն բոտի սեփականատիրոջը։")
            return
        if queue.busy:
            await message.answer("Այժմ մեկ հոլովակ է մշակվում։ Սպասիր ավարտին ու նորից ուղարկիր հղումը։")
            return
        queue.busy = True
        try:
            status = await message.answer("🔗 Փնտրում եմ հոլովակը։ Եթե այն հասանելի է, կներբեռնեմ ու կստուգեմ։ Կրեդիտ չի ծախսվում։")
            try:
                clip = await video_links.import_clip(text)
            except MediaError as err:
                await link_failure(status, str(err))
                return
            except Exception as err:
                print("Link import:", type(err).__name__)
                await link_failure(status, "Այս հղումից հոլովակ ստանալ չհաջողվեց։")
                return
            job = Job(uid, "", ".mp4", math.ceil(clip.seconds), time.monotonic()+600, clip=clip)
            note = f"{clip.seconds:.1f} վրկ · Ընտրիր լեզուն։"
            if cfg.limit is not None and economy_trial(DATABASE):
                note += "\n🟢 Economy-ի համար կա 1 հավելյալ փորձ։"
            elif not remaining(DATABASE, cfg.limit):
                note += "\nԱյսօրվա փորձերն ավարտվել են։ Գինը կարող ես տեսնել հիմա։ Նոր փորձ՝ 00:00 UTC-ից հետո։"
            await status.edit_text(note, reply_markup=language_menu(job))
        finally:
            queue.busy = False

    @router.callback_query(F.data.startswith("alternative_"))
    async def explain_alternative(callback: CallbackQuery):
        choice = LINK_ALTERNATIVES.get(callback.data.removeprefix("alternative_"))
        if choice and isinstance(callback.message, Message) and callback.message.chat.id == callback.from_user.id:
            await callback.answer(choice[1], show_alert=True)
        else:
            await callback.answer()

    @router.message()
    async def receive(message: Message):
        if queue.busy and cfg.allowed(message.from_user.id):
            await message.answer("Սպասիր ընթացիկ մշակման ավարտին։")
            return
        try:
            job = parse_file(message)
        except MediaError as err:
            await message.answer(str(err))
            return
        if cfg.allowed(job.uid):
            print("Telegram: owner file received, waiting for selection")
        if not job.seconds:
            token = queue.issue(job)
            await message.answer("Ֆայլի տևողությունը նշված չէ։ Ընտրիր միջակայքը գնի հաշվարկի համար։",
                                 reply_markup=keyboard(token, [(f"Մինչև {SHORT_SECONDS} վրկ", "short"),
                                                               (f"Մեկ րոպեից ավելի՝ մինչև {MAX_SECONDS} վրկ", "long")]))
            return
        await message.answer("Ո՞ր լեզվով լսենք։", reply_markup=language_menu(job))

    @router.callback_query(F.data.contains(":"))
    async def choose(callback: CallbackQuery, bot: Bot):
        uid, msg = callback.from_user.id, callback.message
        token, action = callback.data.split(":", 1)
        job = queue.find(token, uid)
        if not job or not isinstance(msg, Message) or msg.chat.id != uid:
            await callback.answer("Կոճակն այլևս ակտիվ չէ։ Նորից ուղարկիր ֆայլը։", show_alert=True)
            return
        if action == "cancel":
            queue.jobs.pop(token, None)
            await callback.answer()
            await msg.edit_text("Ձայնավորումը չեղարկված է։ Gemini-ի փորձն արդեն օգտագործվել է։"
                                if job.plan else "Չեղարկված է։ Արտաքին ձայնավորում չի կատարվել։")
        elif action in ("short", "long") and not job.seconds and not job.reviewing:
            job.seconds = SHORT_SECONDS if action == "short" else MAX_SECONDS
            menu = language_menu(job)
            await callback.answer()
            await msg.edit_text("Ո՞ր լեզվով լսենք։", reply_markup=menu)
        elif action == "sync" and not job.reviewing and not job.lang and job.suffix == ".mp4" and cfg.can_pay(uid):
            job.reviewing = True
            await callback.answer()
            await review_sync(bot, msg, job, token, queue, cfg)
        elif action in ("first5", "whole"):
            selected = queue.claim_sync(token, uid, cfg, action)
            if not selected:
                await callback.answer("Հարցումը փակ է կամ մշակումն ընթացքի մեջ է։", show_alert=True)
                return
            try:
                await callback.answer()
                await process_sync(bot, msg, selected, action, cfg)
            finally:
                queue.busy = False
        elif action in LANGS and job.seconds and not job.lang and not job.reviewing:
            job.lang = action
            await callback.answer()
            choices = []
            info = [f"{LANGS[action][0]} · հաշվարկը՝ {job.seconds} վրկ-ի համար։"]
            if cfg.allowed(uid):
                keys = eco_config.load()
                if keys.ready and eco_model.installed():
                    if remaining(DATABASE, cfg.limit) or economy_trial(DATABASE):
                        job.settings_version = keys.version()
                        info.append("Ընտրիր ձայնավորման եղանակը։")
                        if keys.model == eco_config.FREE:
                            info.append("Fish Free · թույլատրում ես խոսքի փոխանցումն ու ձայների նմանակումը։")
                            choices.append(("🟢 Economy · Ձայնավորել", "econ"))
                        else:
                            info.append("Fish S3 Pro · թարգմանությունից հետո առանձին կհաստատես գինը։")
                            choices.append(("🟢 Economy · Թարգմանել", "econ"))
                    else:
                        info.append("Բոտի օրական փորձերն ավարտվել են։ Սահմանը ստուգիր /limit հրամանով։")
                elif not cfg.can_pay(uid):
                    info.append("Ստուգիր Economy-ի բանալիներն ու տեղային մոդելը։")
            if cfg.can_pay(uid) or not cfg.allowed(uid):
                choices.extend((f"ElevenLabs {m} · ≈ ${quote(job.seconds, m)}", m) for m in MODELS)
            await msg.edit_text("\n".join(info), reply_markup=keyboard(token, choices))
        elif action in ("econ", "speak"):
            starting = action == "econ"
            if (queue.busy or not cfg.allowed(uid) or not job.lang or not job.settings_version
                    or (starting and (job.model or job.plan is not None))
                    or (not starting and (job.model != "econ" or job.plan is None))):
                await callback.answer("Հարցումը փակ է կամ ընթացքի մեջ է։", show_alert=True)
                return
            queue.busy = True
            queue.jobs.pop(token, None)
            job.model = "econ"
            try:
                await callback.answer()
                if starting and not (remaining(DATABASE, cfg.limit) or economy_trial(DATABASE)):
                    await msg.edit_text("Այսօրվա փորձերն ավարտվել են։")
                    return
                await economy_flow(bot, msg, job, "analyze" if starting else "speak", cfg, queue)
            finally:
                queue.busy = False
        elif action in MODELS and job.lang and not job.model:
            job.model = action
            price = quote(job.seconds, action)
            await callback.answer()
            summary = (f"{LANGS[job.lang][0]} · {action} · մոտ ${price}\n"
                       "Սա գնահատական է։ Վերջնական գինը կախված է ElevenLabs-ի քո սակագնից։\n\n")
            if not cfg.can_pay(uid):
                queue.jobs.pop(token, None)
                await msg.edit_text(summary + "Սա միայն հաշվարկ է։ Ֆայլը չի ներբեռնվել բոտի կողմից։ "
                                    "ElevenLabs-ին ոչինչ չի ուղարկվել։")
                return
            if job.clip is not None and not remaining(DATABASE, cfg.limit):
                queue.jobs.pop(token, None)
                await msg.edit_text(summary + "Այսօրվա փորձերն ավարտվել են։ Նորից ուղարկիր հղումը "
                                    "00:00 UTC-ից հետո։ ElevenLabs-ին ոչինչ չի ուղարկվել։")
                return
            await msg.edit_text(summary + "ElevenLabs-ին կուղարկվի ձայնը։ Նախագիծը կարող է պահպանվել այնտեղ։ "
                                "Վճարը կարող է գանձվել ստեղծման պահին՝ մինչև արդյունքը ստանալը։ "
                                "Հաստատելով նշում ես, որ ունես նյութի և խոսողների ձայների օգտագործման թույլտվությունը։",
                                reply_markup=keyboard(token, [(f"Հաստատում եմ · ≈ ${price}", "pay")]))
        elif action == "pay":
            selected = queue.claim(token, uid, cfg)
            if not selected:
                await callback.answer("Հարցումը փակ է կամ մեկ այլ ֆայլ է մշակվում։", show_alert=True)
                return
            try:
                await callback.answer()
                await process(bot, msg, selected, cfg, DATABASE)
            finally:
                queue.busy = False
        else:
            await callback.answer("Կոճակն այլևս ակտիվ չէ։")

    return router


def cinema_router(cfg, queue, root, *, enabled=False, recovered=None):
    """An optional private preview, independent of Stars orders and the paid shop."""
    import cinema
    import checkpoints
    import longform
    from economy import InvalidClock

    router = Router()
    owner = (F.chat.type == ChatType.PRIVATE) & (F.from_user.id == cfg.owner)
    pending = None
    timeout = None
    directory = None

    def clear():
        nonlocal pending, timeout, directory
        pending = None
        if timeout:
            timeout.cancel()
            timeout = None
        if directory:
            directory.cleanup()
            directory = None

    def offer(step, item, label):
        nonlocal pending, timeout
        token = "cinema_" + secrets.token_hex(8)
        pending = (token, step, item)
        timeout = asyncio.get_running_loop().call_later(600, clear)
        return keyboard(token, [(label, step)])

    @router.message(owner, Command("resume"), lambda _: recovered is not None)
    async def recover(message: Message):
        nonlocal recovered, directory
        if queue.busy or pending or not cfg.can_pay(cfg.owner):
            return
        directory, scene = recovered
        recovered = None
        menu = offer("voice", scene, "Հաստատում եմ · Ձայնավորել")
        await message.answer("Պահված թարգմանություն · ստանդարտ ձայներով\n" + scene.preview(), reply_markup=menu)

    @router.message(owner, Command("cinema", "normal"))
    @router.message(owner, lambda _: enabled, Command("start", "help", "dub"))
    async def enter(message: Message, bot: Bot):
        nonlocal enabled
        if queue.busy:
            await message.answer("Մեկ այլ ֆայլ է մշակվում։")
            return
        if message.text.split()[0].split("@")[0].lower() == "/normal":
            clear()
            enabled = False
            await message.answer("Սովորական ռեժիմ։ /start")
            return
        if not cfg.can_pay(cfg.owner) or not eco_config.load().gemini:
            await message.answer("Ստուգիր սեփականատիրոջ և Cinema-ի բանալիների կարգավորումները։")
            return
        enabled = True
        limit = "2 ԳԲ" if bot.session.api.is_local else "19 ՄԲ"
        await message.answer(f"🎬 Հայերեն · Cinema\nՈւղարկիր MP4՝ մինչև {limit} և 3 ժամ։ "
                             "Կարող ես ուղարկել նաև MP4-ի ուղիղ HTTPS հղում՝ մինչև 2 ԳԲ։\n"
                             "Նախ կտեսնես հայերեն տեքստը։ Սովորական ռեժիմ՝ /normal")

    @router.message(owner, lambda _: enabled, F.video | F.document | F.text.startswith("https://"))
    async def receive(message: Message, bot: Bot):
        if queue.busy or not cfg.can_pay(cfg.owner):
            await message.answer("Փորձն այս պահին հասանելի չէ։")
            return
        try:
            link = (message.text or "").strip()
            if link:
                video_id, url = video_links.parse_link(link)
                if not video_id and not url.path.lower().endswith(".mp4"):
                    raise MediaError("Ուղարկիր MP4-ի ուղիղ HTTPS հղում։")
            elif longform.attachment(message, bot.session.api.is_local)[1] != ".mp4":
                raise MediaError("Ուղարկիր MP4 տեսանյութ։")
        except MediaError as exc:
            await message.answer(str(exc))
            return
        if pending and pending[1] != "analyze":
            await message.answer("Նախ ավարտիր կամ չեղարկիր նախորդ տեսանյութը։")
            return
        clear()
        menu = offer("analyze", (message, link), "Ունեմ թույլտվություն · Թարգմանել")
        await message.answer("Gemini-ին կուղարկվի ձայնը։ Հաստատիր, որ ունես նյութի օգտագործման ու "
                             "ձայների նմանակման թույլտվություն։ Ձայնավորումը կհաստատես առանձին։",
                             reply_markup=menu)

    @router.callback_query(F.data.startswith("cinema_"))
    async def confirm(callback: CallbackQuery, bot: Bot):
        nonlocal pending, timeout, directory
        msg = callback.message
        uid = callback.from_user.id
        token, _, action = callback.data.partition(":")
        if (not msg or msg.chat.type != ChatType.PRIVATE or msg.chat.id != uid or not cfg.can_pay(uid)
                or queue.busy or not pending or pending[0] != token or action not in (pending[1], "cancel")):
            await callback.answer("Կոճակն այլևս ակտիվ չէ։")
            return
        item = pending[2]
        pending = None
        timeout.cancel()
        timeout = None
        queue.busy = True

        async def stage(fraction, label):
            try:
                await msg.edit_text(f"⏳ {label}… {round(100*fraction)}%")
            except TelegramAPIError:
                pass

        async def deliver(files):
            await stage(.97, "Ուղարկում եմ տեսանյութը")
            paths, start = files
            for index in range(start, len(paths)):
                label = "🎬 Հայերեն · Cinema · AI ձայնավորում · ElevenLabs"
                if len(paths) > 1:
                    label += f" · {index+1}/{len(paths)}"
                try:
                    await upload_result(bot, msg, paths[index], label, seconds=10800, preview=True)
                except Exception:
                    menu = offer("deliver", (paths, index), "Կրկին ուղարկել պատրաստի ֆայլը")
                    await msg.edit_text(DELIVERY_UNCONFIRMED, reply_markup=menu)
                    return
            await msg.edit_text("Պատրաստ է · 100%")

        try:
            await callback.answer()
            if action == "cancel":
                await msg.edit_text("Չեղարկված է։")
            elif action == "deliver":
                await deliver(item)
            elif action in ("analyze", "review", "reclock"):
                key = eco_config.load().gemini
                if not key or not remaining(DATABASE, cfg.limit):
                    raise MediaError("Ստուգիր Gemini-ի բանալին ու փորձերի սահմանը։")
                if action == "analyze":
                    await stage(.01, "Ստանում եմ տեսանյութը")
                    directory = TemporaryDirectory(dir=root, prefix="cinema-")
                    original, link = item
                    src = await longform.receive(bot, original, link, Path(directory.name))
                    sections = []
                else:
                    src, sections = item
                try:
                    scene = await cinema.prepare(src, key, stage, sections=sections)
                except InvalidClock as exc:
                    menu = offer("reclock", (src, sections), "Նորից ճանաչել միայն այս հատվածը")
                    await msg.edit_text(str(exc) + " Նախորդ հատվածները պահված են 10 րոպե։ "
                                        "Այս հատվածի նոր ճանաչումը կարող է կրեդիտ ծախսել։", reply_markup=menu)
                    return
                except checkpoints.Rejected as exc:
                    menu = offer("review", (src, sections), "Շարունակել նույն տեղից")
                    await msg.edit_text(str(exc) + " Արդյունքները կպահեմ 10 րոպե։", reply_markup=menu)
                    return
                if isinstance(scene, cinema.Movie):
                    scene.local = bot.session.api.is_local
                menu = offer("voice", scene, "Հաստատում եմ · Ձայնավորել")
                await msg.edit_text(scene.preview(), reply_markup=menu)
            else:
                if action == "voice":
                    reserve(DATABASE, cfg.limit)
                path = await cinema.render(item, cfg.key, stage)
                await deliver((path if isinstance(path, list) else [path], 0))
        except cinema.RetakeNeeded as exc:
            menu = offer("resume", item, "Հաստատում եմ · Միայն կարճ տողերը")
            await msg.edit_text(str(exc), reply_markup=menu)
        except checkpoints.Rejected as exc:
            if action in ("voice", "resume"):
                menu = offer("resume", item, "Շարունակել ձայնավորումը")
                await msg.edit_text(str(exc) + " Պատրաստի տողերը նորից չեմ պատվիրի։", reply_markup=menu)
            else:
                await msg.edit_text(str(exc))
        except (MediaError, DubbingError) as exc:
            await msg.edit_text(str(exc))
        except Exception as exc:
            print("Cinema error", type(exc).__name__)
            await msg.edit_text("Չհաջողվեց ավարտել։ Ստուգիր կրեդիտները նոր փորձից առաջ։")
        finally:
            queue.busy = False
            if pending is None:
                clear()

    @router.shutdown()
    async def cleanup():
        clear()

    return router


def load_settings():
    validate_timeouts()
    env = dotenv_values(ROOT / ".env", interpolate=False)
    env.update(os.environ)
    token = (env.get("TELEGRAM_TOKEN") or "").strip()
    limit = (env.get("DAILY_LIMIT") or "1").strip().lower()
    cfg = Settings(int(env.get("OWNER_ID") or 0), (env.get("ELEVENLABS_API_KEY") or "").strip(),
                   env.get("PAID_ENABLED") == "1", None if limit == "unlimited" else int(limit))
    if not token:
        raise SystemExit("Missing TELEGRAM_TOKEN")
    keys = eco_config.load()
    if cfg.enabled and not (cfg.allowed(cfg.owner) and (cfg.key or keys.ready)):
        raise SystemExit("Check OWNER_ID, DAILY_LIMIT and the selected provider keys")
    if cfg.enabled and keys.ready and not eco_model.installed() and not cfg.key:
        raise SystemExit("Install the verified Economy model before enabling Economy")
    return token, cfg


def bot_session():
    # Local Bot API --local returns absolute paths. It must share the same filesystem.
    base = os.environ.get("LOCAL_BOT_API", "").rstrip("/")
    if not base:
        return None
    url = urlsplit(base)
    if url.hostname != "127.0.0.1" or not url.port or base != f"http://127.0.0.1:{url.port}":
        raise ValueError("LOCAL_BOT_API must be a loopback HTTP server with a port")
    return AiohttpSession(api=TelegramAPIServer.from_base(base, is_local=True))


async def main():
    token, cfg = load_settings()
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    dp = Dispatcher()
    queue = Queue()
    shop = Shop.load()
    async with Bot(token=token, session=bot_session()) as bot:
        root = DATABASE.parent / "shop-data" / str(bot.id)
        with operations.exclusive(root):
            await serve(bot, cfg, shop, dp, queue, root)


async def serve(bot, cfg, shop, dp, queue, root):
    supervised = os.environ.get("VOX_SUPERVISED") == "1"
    monitor = operations.Monitor(operations.PULSE if supervised else None)
    me = await bot.get_me()
    if (await bot.get_webhook_info()).url:
        raise SystemExit("Telegram webhook active. Cannot use polling.")
    store = Store(root, shop, cfg, DATABASE, queue)
    store.cleanup(startup=True)
    if cfg.can_pay(cfg.owner):
        dp.include_router(cinema_router(cfg, queue, root, enabled="--cinema" in sys.argv))
    dp.include_router(store.router())
    dp.include_router(handlers(cfg, queue))
    last_poll = None

    @bot.session.middleware()
    async def polling_status(make_request, bot, method):
        nonlocal last_poll
        result = await make_request(bot, method)
        if isinstance(method, GetUpdates):
            if result:
                store.journal(result)
            monitor.poll_ok()
        now = time.monotonic()
        if isinstance(method, GetUpdates) and (last_poll is None or now - last_poll >= 60):
            print("Telegram: polling OK")
            last_poll = now
        return result

    print(f"@{me.username} ·", "Հաստատմամբ վճարովի փորձ" if cfg.enabled else "Միայն գնի հաշվարկ")
    print("Դադարեցնելու համար՝ Ctrl+C")
    print("Stars sales:", "enabled" if await store.accepting() else "closed (check /sales)")
    workers = [asyncio.create_task(store.worker(bot)), asyncio.create_task(store.maintenance(bot))]
    if supervised:
        workers.append(asyncio.create_task(monitor.supervise(dp, store)))
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types(), close_bot_session=False)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print("Չստացվեց մեկնարկել։ Ստուգիր .env-ը և կապը Telegram-ի հետ։", type(error).__name__)
        sys.exit(1)

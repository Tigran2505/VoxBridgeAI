"""Offline provider contracts, real DSP and Telegram callbacks. No API credentials."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch
import wave

from aiogram import Bot, Dispatcher
from aiogram.methods import SendDocument
from aiogram.types import Message, Update
import msgpack
import numpy as np

import bot
import dubbing
import sqlite3
from datetime import datetime, timezone
import eco_config
import economy as ec
import gemini
from media import MediaError, ffmpeg

KEYS = eco_config.Keys('fake-test-google', 'fake-test-fish')
ROWS = [
    dict(speaker=1, start_ms=0, end_ms=2100, original="A test line.", translation="Первая фраза.", tone="happy"),
    dict(speaker=2, start_ms=2400, end_ms=4500, original="A reply.", translation="Ответ.", tone="neutral")
]


def signal(seconds, hz=380):
    t = np.arange(int(seconds * ec.RATE)) / ec.RATE
    y = (.16 * np.sin(t * 2*np.pi*hz)).astype("float32")
    return np.stack([y, y], axis=1)


def plan(keys=KEYS):
    lines = ec.parse_lines(ROWS, 5000)
    speech = np.vstack([signal(2.3), signal(2.7, 220)])
    return ec.Plan(lines, 'ru', ec.references(lines, speech), signal(5, 115)*.05, keys.model, keys.version())


class FakeReply:
    def __init__(self, payload, status=200):
        self.payload, self.status, self.content = payload, status, self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def iter_chunked(self, n):
        for start in range(0, len(self.payload), n):
            yield self.payload[start:start+n]


def speech_reply(rows):
    parts = [{"audioTranscription": {"speakerLabel": f"spk:{r['speaker']}",
              "text": r["original"], "words": [{"word": r["original"],
                  "startOffset": f"{float(r['start_ms']) / 1000}s", "endOffset": f"{r['end_ms'] / 1000}s"}]}}
             for r in rows]
    return FakeReply(json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": parts}}]}).encode())


def draft_reply(rows):
    payload = [{"id": i, "translation": r["translation"], "tone": r["tone"], "review": False}
               for i, r in enumerate(rows)]
    return FakeReply(json.dumps({"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": json.dumps(payload)}]}}]}).encode())


class API(unittest.IsolatedAsyncioTestCase):
    async def test_22_second_clip_repairs_gemini_boundaries_without_retry(self):
        rows = [dict(ROWS[1], start_ms="18400", end_ms=22230),
                dict(ROWS[0], start_ms=4080.0, end_ms=9200),
                dict(ROWS[0], start_ms=400, end_ms=4100, translation="Начало.")]
        ordered = sorted(rows, key=lambda r: float(r["start_ms"]))
        with patch("aiohttp.ClientSession.post", side_effect=[speech_reply(ordered), draft_reply(ordered)]) as post:
            async with ec.client() as client:
                lines = await ec.analyze(client, KEYS.gemini, b"wav", "ru", 22000)
        self.assertEqual([c.args[0] for c in post.call_args_list], [gemini.TRANSCRIBE, gemini.TRANSLATE])
        config = post.call_args_list[0].kwargs["json"]["generationConfig"]
        self.assertEqual(config["audioTranscriptionConfig"], {
            "diarization": True, "wordTimestamp": True, "mode": "VERBATIM"})
        self.assertEqual([(x.start, x.end) for x in lines],
                         [(400, 4090), (4090, 9200), (18400, 22000)])
        self.assertEqual([x.translation for x in lines], ["Начало.", ROWS[0]["translation"], ROWS[1]["translation"]])
        self.assertEqual(set(ec.references(lines, signal(22))), {1, 2})

    async def test_api_contract_and_roles(self):
        p = plan()
        self.assertEqual(p.cost, 0)
        self.assertNotEqual(p.references[1]["audio"], p.references[2]["audio"])
        with patch("aiohttp.ClientSession.post") as post:
            post.side_effect = [speech_reply(ROWS), draft_reply(ROWS)]
            async with ec.client() as client:
                result = await ec.analyze(client, KEYS.gemini, b"wav", "ru", 5000)
                self.assertEqual(result, p.lines)
                args = post.call_args
                self.assertEqual(args.args[0], gemini.TRANSLATE)
                post.side_effect = None
                self.assertEqual(args.kwargs['headers'], {'x-goog-api-key':KEYS.gemini})
                self.assertFalse(args.kwargs['allow_redirects'])
                self.assertIn('Russian',args.kwargs['json']['contents'][0]['parts'][0]['text'])
                post.return_value = FakeReply(ec.mono_wav(signal(1)[:, 0]))
                for line in p.lines:
                    await ec.say(client, KEYS, p, line)
                    call = post.call_args
                    self.assertEqual(call.args[0],ec.FISH)
                    self.assertFalse(call.kwargs["allow_redirects"])
                    self.assertEqual(call.kwargs["headers"]["model"],eco_config.FREE)
                    body = msgpack.unpackb(call.kwargs["data"])
                    self.assertEqual(body["references"],[p.references[line.speaker]])
                    self.assertEqual(body["text"],line.spoken)
                post.return_value = FakeReply(b"unexpected secret",429)
                with patch("economy.asyncio.sleep", new_callable=AsyncMock), self.assertRaises(MediaError) as exc:
                    await ec.say(client, KEYS, p, p.lines[0])
                self.assertNotIn("secret",str(exc.exception))
                self.assertEqual(post.call_count,7)

    async def test_never_upgrade_free(self):
        paid = eco_config.Keys(KEYS.gemini, KEYS.fish, eco_config.PAID)
        self.assertGreater(plan(paid).cost, 0)
        self.assertNotIn(KEYS.fish,repr(KEYS))
        with patch.object(ec, "say") as say, self.assertRaises(MediaError):
            await ec.generate(Path("unused.mp4"),plan(),paid)
        say.assert_not_called()

    async def test_render_video_timing(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src=folder/"src.mp4"
            ffmpeg("-f","lavfi","-i","testsrc2=s=144x96:r=18:d=5","-f","lavfi","-i","sine=duration=5",
                   "-c:v","libx264","-c:a","aac",src)
            p=plan()
            replies = [ec.mono_wav(signal(2.6)[:,0]), ec.mono_wav(signal(1.7,510)[:,0])]
            with patch.object(ec,"say",side_effect=replies) as say:
                out = await ec.generate(src,p,KEYS)
            self.assertEqual(say.await_count,2)
            result=ec.read_pcm(folder/"mix.wav")
            self.assertEqual(len(result),5*ec.RATE)
            bed = ec.duck_background(p)
            self.assertFalse(bed[:ec.RATE].any())
            voices=result-ec.mix_dialogue(bed,np.zeros_like(bed))
            for line in p.lines:
                a,b=line.bounds
                self.assertGreater(float(np.std(voices[a:b])), .06)
            # Leave room for the short stereo reflection after the first line.
            self.assertLess(float(np.abs(voices[int(2.14*ec.RATE):int(2.4*ec.RATE)]).max()),.001)
            info=ffmpeg("-i",out,"-map","0","-f","null","-").split("Stream mapping:")[0]
            self.assertEqual(info.count("Audio:"),1)
            self.assertNotIn("Original",info)
            self.assertIn("rus",info)


class Guardrails(unittest.TestCase):
    def test_short_turns_only_borrow_available_silence(self):
        rows = [dict(ROWS[0], start_ms=500, end_ms=640),
                dict(ROWS[1], start_ms=700, end_ms=3100),
                dict(ROWS[0], start_ms=4800, end_ms=5000)]
        lines = ec.parse_lines(rows, 5000)
        self.assertEqual([(x.start, x.end) for x in lines], [(450, 700), (700, 3100), (4750, 5000)])
        with self.assertRaises(MediaError):
            ec.parse_lines([dict(rows[0], start_ms=0, end_ms=120), dict(rows[1], start_ms=121)], 5000)

    def test_invalid_gemini_clocks_do_not_turn_into_paid_work(self):
        for edit in (dict(start_ms=True), dict(end_ms=float("nan")), dict(start_ms="0:11"),
                     dict(start_ms=2450, end_ms=2100), dict(end_ms=22), dict(end_ms=5501),
                     dict(start_ms=0, end_ms=0), dict(start_ms=5000, end_ms=5300)):
            with self.subTest(edit=edit), self.assertRaises(MediaError) as caught:
                ec.parse_lines([dict(ROWS[0], **edit)], 5000)
            self.assertIn("տող 1", str(caught.exception))
            self.assertNotIn(ROWS[0]["original"], str(caught.exception))
        with self.assertRaisesRegex(MediaError, "տող 2"):
            ec.parse_lines([ROWS[0], dict(ROWS[1], speaker=1, start_ms=1600)], 5000)
        # True simultaneous speech across different speakers must be preserved.
        cross = ec.parse_lines([ROWS[0], dict(ROWS[1], start_ms=2020)], 5000)
        self.assertEqual((cross[0].end, cross[1].start), (2100, 2020))

    def test_scoped_one_time_trial(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "usage.db"
            day = datetime.now(timezone.utc).date().isoformat()
            dubbing.reserve(db, 1)
            self.assertFalse(dubbing.economy_trial(db))
            dubbing.grant_economy_trial(db, day)
            self.assertTrue(dubbing.economy_trial(db))
            self.assertEqual(dubbing.remaining(db, 1), 0)
            with self.assertRaises(dubbing.DubbingError):
                dubbing.reserve(db, 1)
            dubbing.reserve(db, 1, economy=True)
            dubbing.grant_economy_trial(db, day)
            self.assertFalse(dubbing.economy_trial(db))
            with self.assertRaises(dubbing.DubbingError):
                dubbing.reserve(db, 1, economy=True)
            with sqlite3.connect(db) as con:
                con.execute("UPDATE economy_trial SET used=0,day=date('now','-1 day')")
                con.execute("UPDATE usage SET day=date('now','-1 day')")
            con.close()
            self.assertFalse(dubbing.economy_trial(db))
            self.assertEqual(dubbing.remaining(db, 1), 1)

    def test_config(self):
        with TemporaryDirectory() as t, patch.object(eco_config,"FILE",Path(t)/".env.economy"):
            self.assertFalse(eco_config.load().ready)
            eco_config.save(KEYS)
            self.assertEqual(eco_config.load(),KEYS)
            with self.assertRaises(ValueError):
                eco_config.save(eco_config.Keys("wrong\nFISH_MODEL=s3-pro","test"))
            self.assertEqual(eco_config.load(),KEYS)

    def test_bad_timeline_and_overlaps(self):
        for edit in [dict(speaker=-1),dict(speaker=True),dict(start_ms=-1),dict(end_ms=6555),
                     dict(translation="<tag>"),dict(translation=""),dict(tone="system")]:
            with self.assertRaises(MediaError):
                ec.parse_lines([dict(ROWS[0],**edit)],5000)
        with self.assertRaises(MediaError):
            ec.parse_lines(ROWS*2,5000)
        lines=ec.parse_lines([ROWS[0],dict(ROWS[1],start_ms=1500)],5000)
        with self.assertRaises(MediaError):
            ec.references(lines,signal(5))
        with self.assertRaises(MediaError):
            ec.parse_lines([dict(ROWS[0],start_ms=i*1000,end_ms=i*1000+900,translation='ա'*450)
                            for i in range(6)], 6000)


class Telegram(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_timeline_stops_before_fish_even_in_free_mode(self):
        job = bot.Job(7, "file", ".mp4", 22, 0, lang="ru", model="econ",
                      settings_version=KEYS.version())
        msg = AsyncMock()
        rows = [dict(ROWS[0], end_ms=90000)]
        with patch.object(eco_config, "load", return_value=KEYS), \
             patch.object(bot, "materialize"), patch.object(bot, "reserve") as reserve, \
             patch.object(bot, "extract", return_value=(Path("sample.wav"), 22)), \
             patch.object(ec, "separate", return_value=(signal(22), np.zeros((22*ec.RATE,2),np.float32))), \
             patch("aiohttp.ClientSession.post", return_value=speech_reply(rows)) as post, \
             patch.object(ec, "generate") as render:
            await bot.economy_flow(None, msg, job, "analyze", bot.Settings(7, enabled=True), bot.Queue())
        reserve.assert_called_once()
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], gemini.TRANSCRIBE)
        render.assert_not_called()
        notice = msg.edit_text.await_args.args[0]
        self.assertIn("Gemini · տող 1", notice)
        self.assertIn("Fish-ին խոսք չի ուղարկվել", notice)
        self.assertNotIn(ROWS[0]["translation"], notice)

    async def test_delivery_timeout_does_not_report_fish_failure_or_retry(self):
        selected = bot.Job(7, "file", ".mp4", 5, 0, lang="ru", model="econ",
                           settings_version=KEYS.version(), plan=plan())
        async with Bot("123:fake") as api:
            msg = Message.model_validate({"message_id": 5, "date": 1730000000,
                                          "chat": {"id": 7, "type": "private"}}).as_(api)
            async def respond(client, method, **kwargs):
                if isinstance(method, SendDocument):
                    raise TimeoutError()
                return msg

            with patch.object(api.session, "make_request", side_effect=respond) as network, \
                    patch.object(eco_config, "load", return_value=KEYS), \
                    patch.object(bot, "materialize"), patch.object(ec, "generate", return_value=Path("out.mp4")) as generate:
                await bot.economy_flow(api, msg, selected, "speak", bot.Settings(7, enabled=True), bot.Queue())
            generate.assert_awaited_once()
            self.assertEqual(sum(isinstance(c.args[1], SendDocument) for c in network.await_args_list), 1)
            note = network.await_args.args[1].text
            self.assertIn("Telegram", note)
            self.assertNotIn("Fish", note)

    async def test_paid_fish_requires_price_confirmation(self):
        await self._approval_flow(eco_config.Keys(KEYS.gemini, KEYS.fish, eco_config.PAID))

    async def test_free_fish_one_confirmation_and_long_timeout(self):
        await self._approval_flow(KEYS)

    async def _approval_flow(self, keys):
        free = keys.model == eco_config.FREE
        duration = 75 if free else 5
        dp=Dispatcher()
        dp.include_router(bot.handlers(bot.Settings(7, "" if free else "fake", True, 1)))
        msg={"message_id":5,"date":1730000000,"chat":{"id":7,"type":"private"},
             "from":{"id":7,"first_name":"Test","is_bot":False},
             "video":{"file_id":"abc","file_unique_id":"def","duration":duration,"mime_type":"video/mp4",
                      "file_size":7000,"width":144,"height":96}}
        async def prepare(wav,lang,keys,callback):
            await callback()
            return plan(keys)
        async def get_file(bot,job,src):
            src.write_bytes(b"video")
        with TemporaryDirectory() as t, patch.object(bot,"DATABASE",Path(t)/"usage.db"), \
             patch.object(eco_config,"load",return_value=keys), patch.object(bot.eco_model,"installed",return_value=True), \
             patch.object(bot,"extract",return_value=(Path(t)/"audio.wav",duration)), \
             patch.object(bot,"materialize",side_effect=get_file), patch.object(ec,"plan_audio",side_effect=prepare) as review, \
             patch.object(ec,"generate",return_value=Path(t)/"out.mp4") as produce, \
             patch.object(bot,"dub") as old:
            async with Bot("123:fake") as api:
                network=AsyncMock()
                api.session.make_request=network
                network.return_value=Message.model_validate(msg).as_(api)
                await dp.feed_update(api,Update(update_id=1,message=msg))
                def button(action):
                    return next(b.callback_data for row in network.await_args.args[1].reply_markup.inline_keyboard
                                for b in row if b.callback_data.endswith(":"+action))
                async def click(value,uid=7):
                    data={"id":"10","message":msg,"chat_instance":"test",
                          "from":dict(msg["from"],id=uid),"data":value}
                    await dp.feed_update(api,Update(update_id=8,callback_query=data))
                await click(button("ru"))
                approve=button("econ")
                choices = [b.callback_data.split(":")[1] for row in network.await_args.args[1].reply_markup.inline_keyboard for b in row]
                self.assertEqual("v1" in choices, not free)
                self.assertNotIn("analyze", choices)
                self.assertNotIn("Gemini", network.await_args.args[1].text)
                await click(approve,8)
                review.assert_not_called()
                await click(approve)
                self.assertEqual(bot.remaining(bot.DATABASE,1),0)
                if free:
                    produce.assert_awaited_once()
                    await click(approve)
                else:
                    confirm=button("speak")
                    self.assertNotEqual(confirm.split(":")[0],approve.split(":")[0])
                    produce.assert_not_called()
                    await click(approve)
                    await click(confirm)
                    await click(confirm)
                review.assert_awaited_once()
                produce.assert_awaited_once()
                old.assert_not_called()
                uploads = [c for c in network.await_args_list if isinstance(c.args[1], SendDocument)]
                self.assertEqual(len(uploads), 1)
                self.assertEqual(uploads[0].kwargs["timeout"], 3600 if free else 1800)
                self.assertNotIn("request_timeout", uploads[0].args[1].model_extra or {})

"""Offline tests of billing boundaries, model contracts and interruption recovery."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import bot
import economy
import gemini
import longform
import orders
from checkpoints import Journal, Uncertain
from media import MediaError, ffmpeg
from storefront import Store, Progress, wait_text
from test_economy import ROWS, FakeReply, draft_reply, signal, speech_reply
from test_storefront import KEYS, OID


def reply(data):
    return FakeReply(json.dumps({"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": json.dumps(data)}]}}]}).encode())


class Translation(IsolatedAsyncioTestCase):
    async def test_selective_helium_review_preserves_clock_actors_and_easy_text(self):
        rows = [dict(item, tone="neutral", translation="Բարև։") for item in ROWS]
        draft = [dict(id=i, tone="neutral", translation="Բարև։", review=i == 1) for i in range(2)]
        full = [dict(item, register="low", actor=i+1, voice_family="masculine",
                     delivery="plain", short="Հա։") for i, item in enumerate(draft)]
        fixed = dict(full[1], translation="Եկա՜ր։", voice_family="feminine", register="high",
                     start_ms=0, end_ms=99, delivery="raised", short="")
        responses = [speech_reply(rows), reply(draft), reply(full), reply([fixed])]
        with TemporaryDirectory() as tmp, patch("aiohttp.ClientSession.post", side_effect=responses) as post:
            async with economy.client() as session:
                for resumed in (False, True):
                    ledger = Journal(Path(tmp)/"movie.db", "movie", resume=resumed)
                    lines = await economy.analyze(session, "key", b"wav", "hy", 5000, journal=ledger,
                                                  cinema=True, stage=AsyncMock())
                    self.assertEqual([line.translation for line in lines], ["Բարև։", "Եկա՜ր։"])
                    self.assertEqual([line.start for line in lines], [0, 2400])
                    self.assertEqual([line.speaker for line in lines], [1, 2])
                    self.assertEqual(lines[1].voice_family, "feminine")
                    self.assertEqual(lines[1].compact, "")
        self.assertEqual([p.args[0] for p in post.call_args_list], list(gemini.MODELS))
        prompt = post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
        targets = json.loads(prompt.splitlines()[-1])
        self.assertEqual([x["id"] for x in targets], [1])
        self.assertEqual(targets[0]["before"]["translation"], "Բարև։")
        schema = post.call_args.kwargs["json"]["generationConfig"]["responseSchema"]
        self.assertEqual((schema["minItems"], schema["maxItems"]), (1, 1))

    def test_only_problematic_turns_are_selected(self):
        rows = [dict(id=i, speaker=1, start_ms=2000*i, end_ms=2000*i+1700, slot_ms=1700,
                     original="Okay.") for i in range(9)]
        primary = {i: dict(translation="Լավ։", tone="neutral", voice_family="masculine")
                   for i in range(len(rows))}
        self.assertFalse(gemini.difficult_turns(rows, primary, set(), cinema=True))
        rows[2]["repeat_of"] = 1
        rows[5].update(start_ms=9400, speaker=2, slot_ms=2200)
        rows[7].update(slot_ms=350)
        primary[7]["translation"] = "Հիմա գնանք այստեղից։"
        self.assertEqual(gemini.difficult_turns(rows, primary, {0}, cinema=True), {0, 1, 2, 4, 5, 7})

    async def test_helium_refusal_is_cached_and_timeout_is_not_replayed(self):
        for status, expected in ((503, 3), (429, 1)):
            with TemporaryDirectory() as tmp, patch("aiohttp.ClientSession.post", return_value=FakeReply(b"", status)) as post, \
                    patch("economy.asyncio.sleep", new_callable=AsyncMock):
                async with economy.client() as session:
                    for resumed in (False, True):
                        ledger = Journal(Path(tmp)/"movie.db", "movie", resume=resumed)
                        result = await economy.request(session, gemini.HELIUM, "Gemini", 1000,
                                                       journal=ledger, step="review", json={})
                        self.assertIsNone(result)
                self.assertEqual(post.call_count, expected)
        with patch("aiohttp.ClientSession.post", side_effect=TimeoutError) as post:
            async with economy.client() as session:
                with self.assertRaises(Uncertain):
                    await economy.request(session, gemini.HELIUM, "Gemini", 1000, json={})
            post.assert_called_once()

    async def test_helium_never_relabels_actor_or_overwrites_unreviewed_cast(self):
        rows = [dict(row, id=i, speaker=1, slot_ms=2100) for i, row in enumerate(ROWS)]
        primary = {i: dict(translation="Հա։", tone="neutral", speaker=1, register="low",
                           voice_family="masculine") for i in range(2)}
        correction = dict(id=1, translation="Այո։", tone="warm", register="high",
                          actor=1, voice_family="feminine", delivery="plain")
        async def run(items):
            return await gemini.refine_armenian(AsyncMock(return_value=reply(items).payload), rows, primary,
                                                b"wav", {1}, cinema=True, context=())
        result = await run([correction])
        self.assertEqual((result[1]["voice_family"], result[1]["register"]), ("masculine", "low"))
        self.assertEqual(result[1]["translation"], "Այո։")
        self.assertEqual(await run([]), primary)
        for broken in ([correction, correction], [dict(correction, actor=2)],
                       [dict(correction, id=0)], [dict(correction, translation="Wrong")]):
            with self.assertRaises(MediaError):
                await run(broken)

    async def test_gemini_503_only_retries_failed_stage_and_checkpoints_once(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"trial.db"
            responses = [speech_reply(ROWS), FakeReply(b"", 503), FakeReply(b"", 503), draft_reply(ROWS)]
            with patch("aiohttp.ClientSession.post", side_effect=responses) as post, \
                    patch("economy.asyncio.sleep", new_callable=AsyncMock) as sleep:
                async with economy.client() as client:
                    for resumed in (False, True):
                        journal = Journal(path, "trial", resume=resumed)
                        await economy.analyze(client, KEYS.gemini, b"wav", "ru", 5000, journal=journal)
            self.assertEqual([p.args[0] for p in post.call_args_list],
                             [gemini.TRANSCRIBE] + [gemini.TRANSLATE]*3)
            self.assertEqual([s.args[0] for s in sleep.await_args_list], [3, 12])

    async def test_gemini_503_stops_and_fish_503_never_replays(self):
        for url, provider, attempts in [(gemini.REVIEW, "Gemini", 3), (economy.FISH, "Fish Audio", 1)]:
            with patch("aiohttp.ClientSession.post", return_value=FakeReply(b"", 503)) as post, \
                    patch("economy.asyncio.sleep", new_callable=AsyncMock):
                async with economy.client() as client:
                    with self.assertRaisesRegex(MediaError, "503"):
                        await economy.request(client, url, provider, 10, json={})
                self.assertEqual(post.call_count, attempts)

    async def test_review_only_difficult_ids_never_changes_clock_or_speaker(self):
        draft = [dict(id=i, translation=r["translation"], tone=r["tone"], review=bool(i))
                 for i, r in enumerate(ROWS)]
        review = [dict(id=1, translation="Конечно.", tone="happy", start_ms=1, speaker=1)]
        with patch("aiohttp.ClientSession.post", side_effect=[
                speech_reply(ROWS), reply(draft), reply(review)]) as post:
            async with economy.client() as client:
                lines = await economy.analyze(client, KEYS.gemini, b"wav", "ru", 5000)
        self.assertEqual(tuple(c.args[0] for c in post.call_args_list),
                         (gemini.TRANSCRIBE, gemini.TRANSLATE, gemini.REVIEW))
        prompt = post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
        self.assertNotIn(ROWS[0]["original"], prompt)
        self.assertEqual(lines[0].translation, ROWS[0]["translation"])
        self.assertEqual(lines[1], economy.Line(2, 2400, 4500, "A reply.", "Конечно.", "happy"))

    async def test_reviewer_may_not_invent_or_drop_a_turn(self):
        with patch("aiohttp.ClientSession.post", side_effect=[speech_reply(ROWS), reply([]), reply([])]):
            async with economy.client() as client:
                with self.assertRaises(MediaError):
                    await economy.analyze(client, KEYS.gemini, b"wav", "ru", 5000)

    async def test_word_grouping_and_multi_speaker_limit(self):
        rows = [dict(ROWS[0], speaker=i % 8, start_ms=i*900, end_ms=i*900+800) for i in range(40)]
        with patch("aiohttp.ClientSession.post", side_effect=[speech_reply(rows), draft_reply(rows)]):
            async with economy.client() as client:
                lines = await economy.analyze(client, KEYS.gemini, b"wav", "ru", 36000)
        self.assertEqual(len(lines), 40)
        self.assertEqual(len({x.speaker for x in lines}), 8)
        raw = json.loads(speech_reply(ROWS).payload)
        first = raw["candidates"][0]["content"]["parts"][0]["audioTranscription"]
        first["words"] = [dict(word="Hello", startOffset="0s", endOffset="0.51s"),
                          dict(word="there", startOffset="0.520s", endOffset="1.050s"),
                          dict(word="Bye", startOffset="1.90s", endOffset="2.250s")]
        turns = gemini.turns(json.dumps(raw), 5000)
        self.assertEqual([t["original"] for t in turns], ["Hello there", "Bye", "A reply."])
        self.assertEqual(turns[0]["end_ms"], 1050)

    async def test_ambiguous_timeout_is_never_retried_across_restart(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"order.db"
            j = Journal(path, "order")
            with patch("aiohttp.ClientSession.post", side_effect=TimeoutError()) as post:
                async with economy.client() as client:
                    for _ in range(2):
                        with self.assertRaises(Uncertain):
                            await economy.analyze(client, KEYS.gemini, b"wav", "ru", 5000, journal=j)
            post.assert_called_once()
            with self.assertRaises(Uncertain):
                Journal(path, "order", resume=True)

    async def test_restart_with_unchanged_transcript_reuses_it_and_429_only_retries_refusal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"order.db"
            journal = Journal(path, "order")
            with patch("aiohttp.ClientSession.post", side_effect=[
                    speech_reply(ROWS), FakeReply(b"", 429), draft_reply(ROWS)]) as post, \
                    patch("economy.asyncio.sleep", new_callable=AsyncMock) as delay:
                async with economy.client() as client:
                    lines = await economy.analyze(client, KEYS.gemini, b"one", "ru", 5000, journal=journal)
                    resumed = Journal(path, "order", resume=True)
                    self.assertEqual(lines, await economy.analyze(
                        client, KEYS.gemini, b"one", "ru", 5000, journal=resumed))
                    with self.assertRaises(Uncertain):
                        await economy.analyze(client, KEYS.gemini, b"different", "ru", 5000, journal=resumed)
            self.assertEqual([c.args[0] for c in post.call_args_list],
                             [gemini.TRANSCRIBE, gemini.TRANSLATE, gemini.TRANSLATE])
            delay.assert_awaited_once()


class Recovery(IsolatedAsyncioTestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.store = self.instance()
        self.api = AsyncMock()
        self.api.send_message.return_value.message_id = 123
        self.src = self.store.folder(OID)/"source.mp4"
        self.src.parent.mkdir()
        for p in (patch("shutil.disk_usage", return_value=SimpleNamespace(free=10**11)),
                  patch("eco_config.load", return_value=KEYS),
                  patch("eco_model.MODEL", Path(__file__))):
            p.start()
            self.addCleanup(p.stop)

    def instance(self):
        return Store(self.root, orders.Shop(True, "ExampleSupport"), bot.Settings(9, enabled=True),
                     self.root/"usage.db", bot.Queue())

    def paid(self, ms):
        b = self.store.book
        b.create(OID, 7, ".mp4", ms, 12, KEYS.model)
        b.change(OID, 7, "choose", "quoted", language="ru")
        b.change(OID, 7, "quoted", "invoice")
        b.checkout(OID, 7, "XTR", 12)
        b.capture(OID, 7, "XTR", 12, "one-receipt")
        return b.next()

    @patch.dict("os.environ", FISH_CONCURRENCY="1")
    async def test_kill_after_first_fish_line_resume_real_ffmpeg_without_any_rebill(self):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=144x96:r=18:d=5", "-f", "lavfi", "-i",
               "sine=duration=5", "-c:v", "libx264", "-c:a", "aac", self.src)
        replies = [speech_reply(ROWS), draft_reply(ROWS), FakeReply(economy.mono_wav(signal(2)[:,0])),
                   FakeReply(economy.mono_wav(signal(2, 550)[:,0]))]
        with patch("aiohttp.ClientSession.post", side_effect=replies) as post, \
                patch("economy.separate", return_value=(signal(5), signal(5, 190)*.01)) as separate:
            with patch("economy.fit", side_effect=asyncio.CancelledError()), self.assertRaises(asyncio.CancelledError):
                await self.store.process(self.paid(5000), self.api)
            self.assertEqual(self.store.book.get(OID)["state"], "running")
            self.assertEqual(post.call_count, 3)
            recovered = self.instance()
            recovered.cleanup(startup=True)
            await recovered.process(recovered.book.next(), self.api)
        separate.assert_called_once()
        self.assertEqual([c.args[0] for c in post.call_args_list],
                         [gemini.TRANSCRIBE, gemini.TRANSLATE, economy.FISH, economy.FISH])
        self.assertEqual(recovered.book.totals(), {"done": (1, 12)})
        self.api.refund_star_payment.assert_not_awaited()
        self.api.send_document.assert_awaited_once()
        self.assertFalse(self.src.parent.exists())
        self.assertIn("100%", self.api.edit_message_text.await_args.args[0])

    async def test_previous_part_and_minute_reused_after_local_encode_failure(self):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=144x96:r=18:d=4", "-f", "lavfi", "-i",
               "sine=duration=4", "-c:v", "libx264", "-c:a", "aac", self.src)
        encode = longform.encode_part
        offsets = []

        def flaky(*args):
            offsets.append(args[3])
            if len(offsets) == 2:
                raise MediaError("temporary encoder error")
            encode(*args)

        async def voice(path, *args, **kwargs):
            return path

        with patch.object(longform, "VIDEO_PART_MS", 2000), patch.object(longform, "ANALYSIS_MS", 1000), \
                patch("economy.plan_audio", new_callable=AsyncMock) as plan, \
                patch("economy.generate", side_effect=voice) as speak, \
                patch("longform.encode_part", side_effect=flaky):
            await self.store.process(self.paid(4000), self.api)
        self.assertEqual(offsets, [0, 2000, 2000])
        self.assertEqual((plan.await_count, speak.await_count), (4, 4))
        self.assertEqual(self.api.send_document.await_count, 2)
        self.assertEqual(self.store.book.totals(), {"done": (1, 12)})

    async def test_uncertain_work_stops_and_refunds_only_once(self):
        self.src.write_bytes(b"file")

        async def interrupt(*args, journal, **kw):
            await journal.once("fish", b"line", AsyncMock(side_effect=asyncio.CancelledError()))

        with patch("longform.render_order", side_effect=interrupt) as render:
            with self.assertRaises(asyncio.CancelledError):
                await self.store.process(self.paid(5000), self.api)
            recovered = self.instance()
            recovered.cleanup(startup=True)
            await recovered.process(recovered.book.next(), self.api)
            await recovered.refund_pending(self.api)
        render.assert_awaited_once()
        self.api.refund_star_payment.assert_awaited_once()
        self.assertEqual(recovered.book.totals(), {"refunded": (1, 12)})

    async def test_crash_between_uploads_skips_confirmed_telegram_delivery(self):
        self.src.write_bytes(b"sample")
        original = Journal.once
        async def before_second(journal, name, payload, send):
            if name == "send-2":
                raise asyncio.CancelledError
            return await original(journal, name, payload, send)

        files = [Path("part1.mp4"), Path("part2.mp4")]
        with patch("longform.render_order", return_value=files):
            with patch.object(Journal, "once", before_second), self.assertRaises(asyncio.CancelledError):
                await self.store.process(self.paid(10000), self.api)
            self.api.send_document.assert_awaited_once()
            recovered = self.instance()
            recovered.cleanup(startup=True)
            await recovered.process(recovered.book.next(), self.api)
        self.assertEqual([call.args[1].path for call in self.api.send_document.await_args_list], files)
        self.assertEqual(recovered.book.totals(), {"done": (1,12)})

    async def test_missing_journal_never_restarts_billable_work(self):
        self.src.write_bytes(b"sample")
        self.paid(10000)
        self.store.book.mark_started(OID)
        recovered = self.instance()
        recovered.cleanup(startup=True)
        with patch("longform.render_order") as render:
            await recovered.process(recovered.book.next(), self.api)
        render.assert_not_awaited()
        self.api.refund_star_payment.assert_awaited_once()
        self.assertEqual(recovered.book.totals(), {"refunded": (1,12)})

    async def test_progress_monotone_and_dots_animate_in_place(self):
        meter = Progress()
        meter.update(27, 100, "Թարգմանում եմ")
        meter.update(20, 100, "Թարգմանում եմ")
        self.assertEqual(meter.percent, 25)
        with patch("storefront.asyncio.sleep", side_effect=[None, None, None, asyncio.CancelledError()]):
            with self.assertRaises(asyncio.CancelledError):
                await meter.animate(self.api, 7, 111)
        edits = self.api.edit_message_text.await_args_list
        self.assertEqual([c.args[0] for c in edits], [wait_text(25, i) for i in (2,3,1)])
        self.assertTrue(all(c.kwargs["message_id"] == 111 for c in edits))
        self.assertEqual(wait_text(25, 3), "Խնդրում եմ սպասեք... 25%")

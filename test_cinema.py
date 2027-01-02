"""Offline coverage for the private Cinema path. No customer, API or model needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiogram import Bot, Dispatcher
from aiogram.types import Message, Update
import numpy as np

import bot
import checkpoints
import cinema
import cinema_voice
import longform
import economy
import gemini
from media import MediaError
from stems import RATE
from test_economy import ROWS, KEYS, FakeReply, draft_reply, speech_reply, signal


class DialogueCuts(unittest.TestCase):
    def test_early_cuts_recover_final_syllable_and_pause_inside_first_turn(self):
        block = RATE // 100
        track = np.zeros(372*block, dtype="f")
        track[4*block:75*block] = .12
        track[102*block:150*block] = .13
        track[177*block:259*block] = .23
        track[285*block:344*block] = .31
        spans = [(0, RATE), (RATE, 2*RATE), (2*RATE, 3*RATE)]
        cuts = cinema.dialogue_cuts(track, spans)
        self.assertEqual(cuts[-1][1], len(track))
        self.assertTrue(all(first[1] == second[0] for first, second in zip(cuts, cuts[1:])))
        self.assertEqual([np.count_nonzero(track[a:b]) for a, b in cuts],
                         [119*block, 82*block, 59*block])

    def test_early_cuts_do_not_absorb_unassigned_gaps_or_remote_tail(self):
        block = RATE // 100
        spans = [(0, RATE), (RATE, 2*RATE)]
        track = np.zeros(270*block, dtype="f")
        track[:112*block] = .2
        track[143*block:192*block] = .3
        track[230*block:] = .4
        self.assertEqual(cinema.dialogue_cuts(track, spans), spans)
        track[192*block:] = .3
        gap = [(0, RATE), (RATE+block, 2*RATE)]
        self.assertEqual(cinema.dialogue_cuts(track, gap), gap)

    def test_next_syllable_stays_with_its_speaker_across_multiple_cuts(self):
        block = RATE // 100
        track = np.zeros(300*block, dtype="f")
        track[:60*block] = .1
        track[94*block:155*block] = .2
        track[187*block:] = .3
        spans = [(0, RATE), (RATE, 2*RATE), (2*RATE, 3*RATE)]
        cuts = cinema.dialogue_cuts(track, spans)
        np.testing.assert_allclose([track[a:b].max() for a, b in cuts], [.1, .2, .3])
        self.assertEqual([np.count_nonzero(track[a:b]) for a, b in cuts],
                         [60*block, 61*block, 113*block])
        self.assertEqual(cuts[0][1], cuts[1][0])
        self.assertEqual(cuts[1][1], cuts[2][0])

    def test_keep_ambiguous_cuts_and_explicit_gaps(self):
        block = RATE // 100
        spans = [(0, RATE), (RATE, 2*RATE)]
        for a, b in [(0, 95), (46, 77), (80, 86), (65, 103), (0, 0)]:
            track = np.full(2*RATE, .1, dtype="f")
            track[a*block:b*block] = 0
            self.assertEqual(cinema.dialogue_cuts(track, spans), spans)
        track[53*block:91*block] = 0
        gap = [(0, RATE), (RATE+block, 2*RATE)]
        self.assertEqual(cinema.dialogue_cuts(track, gap), gap)
        track[RATE:RATE+6*block] = 0
        self.assertEqual(cinema.dialogue_cuts(track, spans), spans)


class Cinema(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_reply_has_separate_emotion_and_delivery(self):
        rows = [dict(r, speaker=1, original="Why?", translation="Ինչո՞ւ։", tone="angry")
                for r in ROWS]
        data = json.loads(draft_reply(rows).payload)
        part = data["candidates"][0]["content"]["parts"][0]
        reviewed = [dict(item, register="low", actor=1, voice_family="masculine", delivery=style)
                    for item, style in zip(json.loads(part["text"]), ("soft", "building"))]
        part["text"] = json.dumps(reviewed)
        context = (dict(original="I quit.", translation="Գնում եմ։"),)
        with patch.object(economy, "request", side_effect=[speech_reply(rows).payload,
                          draft_reply(rows).payload, json.dumps(data).encode(),
                          json.dumps(data).encode()]) as post:
            lines = await economy.analyze(None, "key", b"audio", "hy", 5000, cinema=True, context=context)
        self.assertEqual([entry.args[1] for entry in post.await_args_list], list(gemini.MODELS))
        for call in post.await_args_list[1:]:
            prompt = call.kwargs["json"]["contents"][0]["parts"][0]["text"]
            self.assertIn("Գնում եմ։", prompt)
            self.assertEqual(json.loads(prompt.splitlines()[-1])[1]["repeat_of"], 0)
        self.assertEqual(json.loads(prompt.splitlines()[-1])[0]["draft_tone"], "angry")
        first, second = cinema.inputs_for(lines)
        self.assertEqual(first["voice_id"], second["voice_id"])
        self.assertEqual(first["text"], "[angry, softly] Ինչո՞ւ։")
        self.assertEqual(second["text"], "[angry, growing intensity] Ինչո՞ւ։")
        self.assertIn("whispering", economy.replace(lines[0], delivery="whispered", tone="sad").spoken)
        self.assertIn("joyful", economy.replace(lines[0], tone="happy").spoken)
        reviewed[0]["delivery"] = "plain] [inject"
        part["text"] = json.dumps(reviewed)
        self.assertFalse(gemini.drafts(json.dumps(data), {0, 1}, cinema=True))

    def test_prior_context_ends_after_silence_and_excludes_actor_ids(self):
        lines = economy.parse_lines(ROWS, 5000)
        scene = cinema.Scene(Path("x"), economy.Plan(lines, "hy", {}, None, "", ""), [], None)
        parts = [(0, 16000, scene)]
        self.assertEqual(cinema.previous_dialogue(parts),
                         (dict(original=lines[-1].original, translation=lines[-1].translation),))
        self.assertFalse(cinema.previous_dialogue(parts + [(16000, 20000, Path("silence.wav"))]))
        self.assertFalse(cinema.previous_dialogue([]))

    def test_ordinary_reference_wins_over_a_shout_when_long_enough(self):
        lines = economy.parse_lines([dict(ROWS[0], tone="angry", delivery="raised"),
                                     dict(ROWS[1], speaker=1)], 5000)
        speech = signal(5, 130)
        speech[:RATE*2] = signal(2, 240)*2
        ref = cinema_voice.references(lines, speech, np.zeros_like(speech))[1]
        self.assertAlmostEqual(cinema_voice.pitch_hz(ref), 130, delta=3)
        self.assertLess(len(ref), 2.2*RATE)

    def test_separator_residue_keeps_approved_base_voice_and_discloses_it(self):
        lines = economy.parse_lines([dict(ROWS[0], register="low")], 5000)
        take = signal(1, 160)[:, 0]
        residue = signal(1, 3800)[:, 0]
        self.assertTrue(cinema_voice.weak_reference(residue))
        self.assertFalse(cinema_voice.weak_reference(take))
        converter = object.__new__(cinema_voice.Converter)
        converter.encode = Mock(side_effect=AssertionError("invalid reference reached encoder"))
        result = converter.transfer(lines, {1: residue}, [take])
        self.assertIs(result[0], take)
        plan = economy.Plan(lines, "hy", {1: residue}, None, "test", "")
        scene = cinema.Scene(Path("x"), plan, cinema.inputs_for(lines), None, weak_speakers=(1,))
        self.assertIn("հիմնական ձայնը", scene.preview())
        movie = cinema.Movie(Path("x"), 5000, [(0, 5000, scene)])
        self.assertIn("հիմնական ձայնը", movie.preview())

    def test_actor_dynamics_exclude_overlap_and_keep_quiet_endings(self):
        lines = economy.parse_lines([ROWS[0], dict(ROWS[1], speaker=1)], 5000)
        speech = signal(5, 130)
        speech[:round(2.1*RATE)] *= .3
        soft, loud = cinema_voice.performances(lines, speech)
        self.assertLess(soft.relative_db, 0)
        self.assertGreater(loud.relative_db, 0)
        self.assertAlmostEqual(loud.hz, 130, delta=3)
        before = signal(1)
        after = before.copy()
        cinema_voice.apply_delivery(after, economy.replace(lines[1], delivery="building"), loud)
        self.assertGreater(after[-RATE//4:].std(), after[:RATE//4].std())
        self.assertGreater(after[:RATE//4].std(), before.std()*.7)
        overlap = economy.replace(lines[0], speaker=2)
        self.assertFalse(any(p.hz for p in cinema_voice.performances((overlap, lines[0]), speech)))
        self.assertEqual(cinema_voice.pitch_hz(np.zeros(RATE, "f")), 0.)
        whispered = economy.replace(lines[0], delivery="whispered")
        self.assertEqual(cinema_voice.performances([whispered], speech)[0].hz, 0.)

    def test_voice_colour_retains_one_pitch_and_final_consonants(self):
        t = np.arange(RATE, dtype="f") / RATE

        def wave(hz):
            return np.sin(2*np.pi*hz*t)

        take = .2*wave(145) + .05*wave(1450) + .02*wave(9200)
        target = .2*wave(187) + .18*wave(1496)
        result = cinema_voice.transfer_colour(take, target)
        self.assertEqual(result.shape, take.shape)
        self.assertTrue(np.isfinite(result).all())

        def gain(data, hz):
            return abs(np.dot(data, wave(hz)))

        self.assertLess(gain(result, 187), gain(result, 145)*.05)
        self.assertGreater(gain(result, 1450), gain(take, 1450)*1.2)
        self.assertAlmostEqual(gain(result, 9200)/gain(take, 9200), 1, delta=.03)
        np.testing.assert_allclose(cinema_voice.transfer_colour(take, take), take, atol=.001)
        target[-RATE//4:] = 0
        with self.assertRaises(MediaError):
            cinema_voice.transfer_colour(take, target)

    def test_pitch_guard_keeps_valid_audio_on_unsupported_filter_or_octave_error(self):
        take = signal(1, 130)[:, 0]
        with patch.object(cinema_voice.subprocess, "check_output", side_effect=OSError) as cmd:
            for hz in (0, 130, 260):
                self.assertIs(cinema_voice.tune_pitch(take, hz), take)
            cmd.assert_not_called()
            self.assertIs(cinema_voice.tune_pitch(take, 160), take)
            cmd.assert_called_once()

    def test_cast_by_timbre_not_shouted_pitch_and_keep_voice_on_retake(self):
        first = economy.Line(1, 0, 1000, "A", "Հիմա։", "urgent", "high", "Բա։", "masculine")
        second = economy.replace(first, speaker=2, start=1000, end=2000, register="mid_high")
        third = economy.replace(first, speaker=3, start=2000, end=3000)
        fourth = economy.replace(first, speaker=4, start=3000, end=4000,
                                 voice_family="feminine", register="low")
        lines = (first, second, third, fourth)
        with patch.dict(cinema.os.environ, CINEMA_STANDARD_VOICES="1"):
            ids = [item["voice_id"] for item in cinema.inputs_for(lines)]
            pool = cinema.STANDARD_VOICES
            self.assertEqual(len(set(ids)), 4)
            self.assertTrue(set(ids[:3]) <= set(pool["low"]+pool["mid_low"]))
            self.assertIn(ids[-1], pool["mid_high"])
            with self.assertRaises(MediaError):
                cinema.inputs_for([first, economy.replace(fourth, speaker=1)])
            plan = economy.Plan(lines, "hy", {}, signal(4), "test", "")
            chosen = cinema.inputs_for(lines, locked={1: pool["low"][1]})
            scene = cinema.Scene(Path("x"), plan, chosen, None, {0: signal(1)})
            with self.assertRaises(cinema.RetakeNeeded):
                scene.shorten([0])
            self.assertEqual(scene.inputs[0]["voice_id"], pool["low"][1])

    async def test_review_can_split_mistaken_speaker_without_moving_words(self):
        rows = [dict(row, speaker=1, translation="Լսո՞ւմ ես։", tone="neutral") for row in ROWS]
        raw = json.loads(draft_reply(rows).payload)
        part = raw["candidates"][0]["content"]["parts"][0]
        entries = [dict(item, actor=i+1, register="high", voice_family="masculine")
                   for i, item in enumerate(json.loads(part["text"]))]
        part["text"] = json.dumps(entries)
        with patch.object(economy, "request", side_effect=[speech_reply(rows).payload,
                          draft_reply(rows).payload, json.dumps(raw).encode()]) as post:
            result = await economy.analyze(None, "key", b"sound", "hy", 5000, cinema=True)
        self.assertEqual(post.await_count, 3)
        self.assertEqual([x.speaker for x in result], [1, 2])
        self.assertEqual([x.start for x in result], [0, 2400])
        self.assertEqual([x.voice_family for x in result], ["masculine"]*2)
        entries[0]["actor"] = True
        part["text"] = json.dumps(entries)
        self.assertFalse(gemini.drafts(json.dumps(raw), {0, 1}, cinema=True))

    def test_cross_scene_match_follows_acoustics_not_local_speaker_number(self):
        lines = economy.parse_lines([dict(row, register="low") for row in ROWS], 5000)
        with TemporaryDirectory() as tmp, patch.object(cinema_voice, "Encoder") as encoder:
            sections = []
            for n in range(3):
                refs = {i: signal(1)[:, 0] for i in (1, 2)}
                plan = economy.Plan(lines, "hy", refs, signal(1), "test", "")
                scene = cinema.Scene(Path(tmp)/f"{n}.wav", plan, cinema.inputs_for(lines), None)
                cinema.offload(scene)
                sections.append((n, 1, scene))
            a, b, c = np.eye(3)
            encoder.return_value.encode.side_effect = [a, b, b+.01*c, a+.01*c, a+b, c]
            cinema.cast_movie(sections)
            first, second, ambiguous = [s for _, _, s in sections]
            self.assertEqual(first.inputs[1]["voice_id"], second.inputs[0]["voice_id"])
            self.assertIs(first.targets[2], second.targets[1])
            self.assertIs(first.targets[1], second.targets[2])
            np.testing.assert_array_equal(ambiguous.targets[1], a+b)

    def test_clear_long_pair_uses_better_reference_but_competing_voices_stay_distinct(self):
        a, b, c = np.eye(3)
        better = a*.73 + b*.68
        lines = economy.parse_lines([dict(row, register="low") for row in ROWS], 5000)
        with TemporaryDirectory() as tmp, patch.object(cinema_voice, "Encoder") as encoder:
            parts = []
            for i, count in enumerate((1, 1, 2)):
                refs = {k+1: signal(i+2)[:, 0] for k in range(count)}
                plan = economy.Plan(lines[:count], "hy", refs, signal(1), "test", "")
                scene = cinema.Scene(Path(tmp)/f"{i}.wav", plan, cinema.inputs_for(plan.lines), None)
                cinema.offload(scene)
                parts.append((i, 1, scene))
            encoder.return_value.encode.side_effect = [a, better, a+.1*b, a+.1*c]
            cinema.cast_movie(parts)
            first, second, competing = [s for _, _, s in parts]
            self.assertIs(first.targets[1], better)
            self.assertIs(second.targets[1], better)
            for target in competing.targets.values():
                self.assertIsNot(target, better)
            self.assertIsNone(first.plan.bed)

    async def test_collapsed_countdown_fails_before_translation_and_synthesis(self):
        rows = [dict(ROWS[0], original="Eight, seven, six, five, four, three", start_ms=100, end_ms=350)]
        with patch.object(economy, "request", return_value=speech_reply(rows).payload) as post:
            with self.assertRaises(economy.InvalidClock):
                await economy.analyze(None, "key", b"sound", "hy", 5000, cinema=True)
            post.assert_awaited_once()

    def test_pause_cannot_cover_reply_or_double_book_a_gap(self):
        lines = economy.parse_lines([dict(ROWS[0], start_ms=0, end_ms=500),
                                     dict(ROWS[1], start_ms=700, end_ms=1200),
                                     dict(ROWS[0], start_ms=1200, end_ms=1900)], 2000)
        plan = economy.Plan(lines, "hy", {}, signal(2), "test", "")
        with TemporaryDirectory() as tmp:
            with self.assertRaises(economy.TightSlot):
                cinema.preview_fit(plan, 0, signal(1.2), Path(tmp))
            with self.assertRaises(economy.TightSlot):
                cinema.preview_fit(plan, 1, signal(.8), Path(tmp), occupied=round(.69*RATE))

    def test_silence_and_bleed_cannot_qualify_as_reference(self):
        lines = economy.parse_lines(ROWS, 5000)
        speech = signal(5)
        bed = np.zeros_like(speech)
        speech[round(.25*RATE):2*RATE] = 0
        with self.assertRaises(MediaError):
            cinema_voice.references(lines, speech, bed)
        speech = signal(5)
        other = economy.replace(lines[1], start=700, end=1400)
        a, b = other.bounds
        speech[a:b] = signal(1, 200)[:b-a]
        # The other speaker must have a separate clean turn to clone from.
        with self.assertRaises(MediaError):
            cinema_voice.references((lines[0], other), speech, bed)
        speech[slice(*lines[1].bounds)] = signal(2.1, 200)
        ref = cinema_voice.references((lines[0], other, lines[1]), speech, bed)[1]
        self.assertTrue(1.2*RATE < len(ref) < 1.4*RATE)

    def test_missing_internal_syllable_cannot_pass_on_global_level(self):
        take = signal(3)[:, 0]
        clone = take * .6
        cinema_voice.check_coverage(take, clone)
        clone[RATE:RATE+RATE//4] = 0
        with self.assertRaises(MediaError):
            cinema_voice.check_coverage(take, clone)
        take = take.copy()
        take[RATE:RATE+RATE//4] = 0
        cinema_voice.check_coverage(take, clone)

    def test_local_repair_keeps_good_take_and_never_reorders_or_rebills(self):
        converter = object.__new__(cinema_voice.Converter)
        lines = [economy.Line(1, 0, 1000, "A", "Հա։", "neutral")]*2
        takes = [signal(1, f)[:, 0] for f in (100, 200)]
        calls = []

        def render(group, target, strength):
            calls.append(group)
            yield group[0]
            if len(group) > 1:
                raise MediaError(cinema_voice.BAD_TAKE)

        converter.group = render
        with patch.object(cinema, "dialogue") as paid:
            result = converter.transfer(lines, {1: takes[0]}, takes, {1: np.ones(4)})
        self.assertEqual([len(group) for group in calls], [2, 1])
        self.assertIs(calls[1][0], takes[1])
        self.assertIs(result[0], takes[0])
        self.assertIs(result[1], takes[1])
        paid.assert_not_called()

    def test_only_small_trailing_mp3_padding_can_be_clamped(self):
        items = [dict(voice_id="actor")]
        last = dict(voice_id="actor", dialogue_input_index=0, start_time_seconds=27.2, end_time_seconds=28.56)
        frames = round(RATE * 28.48)
        self.assertEqual(cinema.slices([last], items, frames), [(round(RATE*27.2), frames)])
        with self.assertRaises(MediaError):
            cinema.slices([dict(last, end_time_seconds=28.65)], items, frames)

    def test_preview_borrows_pause_without_trimming_the_recording(self):
        lines = economy.parse_lines([dict(ROWS[0], start_ms=400, end_ms=700),
                                     dict(ROWS[1], start_ms=1800, end_ms=2700)], 3000)
        plan = economy.Plan(lines, "hy", {}, signal(3), "test", "")
        pcm = signal(.75)
        with TemporaryDirectory() as tmp:
            start, fitted = cinema.preview_fit(plan, 0, pcm, Path(tmp))
        self.assertEqual(start, lines[0].bounds[0])
        self.assertLess(start+len(fitted), lines[1].bounds[0])
        self.assertGreater(len(fitted), .70*RATE)

    async def test_standard_voices_and_plan_refusal(self):
        lines = economy.parse_lines([dict(row, register="mid_high") for row in ROWS], 5000)
        with patch.dict(cinema.os.environ, CINEMA_STANDARD_VOICES="1"):
            group = cinema.inputs_for(lines)
            self.assertEqual(group[0]["voice_id"], cinema.STANDARD_VOICES["mid_high"][0])
        reply = FakeReply(b'{"detail":{"code":"paid_plan_required","message":"secret"}}', 402)
        with patch("aiohttp.ClientSession.post", return_value=reply) as send:
            async with economy.client() as session:
                with self.assertRaisesRegex(checkpoints.Rejected, "վճարովի պլան") as err:
                    await economy.post(session, cinema.ENDPOINT, "ElevenLabs", 100, json={})
                self.assertNotIn("secret", str(err.exception))
                send.assert_called_once()

    async def test_owner_recovered_preview_needs_separate_confirmation(self):
        owner = dict(id=7, first_name="Test", is_bot=False)
        dp = Dispatcher()
        with TemporaryDirectory() as tmp, patch.object(cinema, "render") as render:
            restored = TemporaryDirectory(dir=tmp)
            scene = Mock(preview=lambda: "Preview")
            dp.include_router(bot.cinema_router(bot.Settings(7, "test", True, None), bot.Queue(), Path(tmp),
                                                 enabled=True, recovered=(restored, scene)))
            async with Bot("123:fake") as api:
                api.session.make_request = AsyncMock()
                for i, uid in enumerate((9, 7, 7)):
                    msg = {"message_id": i+1, "date": 1730000000, "chat": {"id": uid, "type": "private"},
                           "from": dict(owner, id=uid), "text": "/resume"}
                    await dp.feed_update(api, Update(update_id=i, message=msg))
                api.session.make_request.assert_awaited_once()
                reply = api.session.make_request.await_args.args[1]
                self.assertEqual(reply.chat_id, 7)
                self.assertIn("Preview", reply.text)
                render.assert_not_called()
                await dp.emit_shutdown()

    def test_clipped_last_word_stays_with_its_speaker(self):
        def cue(speaker, start, end, text):
            return dict(speaker=speaker, start_ms=start, end_ms=end, original=text)
        rows = [cue(1, 500, 1100, "Wait"), cue(1, 1170, 1210, "up"),
                cue(2, 1430, 2130, "Why?"), cue(1, 2950, 3040, "Hey")]
        fixed = economy.cinema_rows(rows, 3000, None)
        self.assertEqual(fixed, [cue(1, 500, 1210, "Wait up"), rows[2], cue(1, 2750, 3000, "Hey")])
        self.assertEqual(rows[0]["original"], "Wait")
        locked = [rows[0], cue(2, 1100, 1140, "Ah"), cue(1, 1140, 2200, "Yes")]
        self.assertEqual(economy.cinema_rows(locked, 3000, None), locked)
        padded = np.pad(signal(1), ((0, RATE*16), (0, 0)))
        fixed = economy.cinema_rows([cue(1, 0, 17000, "Hey")], 17000, padded)
        self.assertTrue(1000 <= fixed[0]["end_ms"] < 1100)

    async def test_invalid_clock_stops_before_translation_and_requires_new_confirmation(self):
        rows = [dict(ROWS[0], start_ms=0, end_ms=40), dict(ROWS[1], start_ms=40)]
        with TemporaryDirectory() as tmp, patch("aiohttp.ClientSession.post", return_value=speech_reply(rows)) as post, \
                patch.object(economy, "separate", return_value=(signal(5), signal(5))):
            wav = Path(tmp)/"audio.wav"
            with self.assertRaises(economy.InvalidClock):
                await cinema.prepare_scene(wav, wav, "key", AsyncMock())
            self.assertTrue(wav.with_name("requests.invalid").is_file())
            post.assert_called_once()

    async def test_prefetch_is_local_and_reuses_stems(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/"source.mp4"
            def separate(wav):
                for name in ("dialogue.wav", "background.wav"):
                    cinema.save_pcm(wav.with_name(name), signal(1))
            with patch.object(longform, "cut", side_effect=lambda src, wav, *_: wav.write_bytes(b"x")), \
                    patch.object(economy, "separate", side_effect=separate) as split, \
                    patch.object(economy, "analyze", side_effect=economy.InvalidClock) as analyze:
                cinema.prefetch(src, 1000, 1000)
                analyze.assert_not_called()
                wav = src.parent/"section-1000"/"audio.wav"
                with self.assertRaises(economy.InvalidClock):
                    await cinema.prepare_scene(wav, wav, "test", AsyncMock())
                split.assert_called_once()
                analyze.assert_awaited_once()

    async def test_review_503_uses_same_prompt_on_backup_and_reuses_both_steps(self):
        rows = [dict(row, translation="Հասկացա։", tone="neutral") for row in ROWS]
        data = json.loads(draft_reply(rows).payload)
        part = data["candidates"][0]["content"]["parts"][0]
        part["text"] = json.dumps([dict(item, register="low", translation="Հասկացա քեզ։")
                                   for item in json.loads(part["text"])])
        replies = [speech_reply(rows), draft_reply(rows), FakeReply(b"", 503),
                   FakeReply(json.dumps(data).encode())]
        with TemporaryDirectory() as tmp, patch("aiohttp.ClientSession.post", side_effect=replies) as send:
            async with economy.client() as session:
                for resume in (False, True):
                    journal = checkpoints.Journal(Path(tmp)/"requests.db", "one", resume=resume)
                    lines = await economy.analyze(session, "test", b"audio", "hy", 5000,
                                                  journal=journal, cinema=True)
                    self.assertEqual(lines[0].translation, "Հասկացա քեզ։")
        self.assertEqual([call.args[0] for call in send.call_args_list],
                         [gemini.TRANSCRIBE, gemini.TRANSLATE, gemini.REVIEW, gemini.TRANSLATE])
        self.assertEqual(send.call_args_list[2].kwargs["json"], send.call_args_list[3].kwargs["json"])

    async def test_uncertain_review_never_switches_provider(self):
        with patch("aiohttp.ClientSession.post", side_effect=TimeoutError) as send:
            async with economy.client() as session:
                with self.assertRaises(checkpoints.Uncertain):
                    await economy.request(session, gemini.REVIEW, "Gemini", 1000,
                                          json={}, cinema_review=True)
            send.assert_called_once()

    async def test_movie_resumes_failed_section_without_recutting(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/"source.mp4"
            sections = []
            first, second = Mock(spec=cinema.Scene), Mock(spec=cinema.Scene)
            with patch.object(longform, "cut", side_effect=lambda src, wav, *_: wav.write_bytes(b"x")) as cut, \
                    patch.object(cinema, "offload"), patch.object(cinema, "cast_movie") as cast, \
                    patch.object(cinema, "prepare_scene", side_effect=[first, checkpoints.Rejected(), second]):
                with self.assertRaises(checkpoints.Rejected):
                    await cinema.prepare_movie(src, "key", 92000, AsyncMock(), sections=sections)
                cast.assert_not_called()
                result = await cinema.prepare_movie(src, "key", 92000, AsyncMock(), sections=sections)
                cast.assert_called_once_with(result.sections)
                self.assertEqual([part[2] for part in result.sections], [first, second])
                self.assertEqual(cut.call_count, 2)

    async def test_local_telegram_two_gb_boundary_and_cloud_limit(self):
        item = Mock(mime_type="video/mp4", file_size=2_000_000_000, duration=10800)
        message = Mock(video=item)
        self.assertEqual(longform.attachment(message, True), (item, ".mp4"))
        with self.assertRaisesRegex(MediaError, "19"):
            longform.attachment(message, False)
        item.file_size += 1
        with self.assertRaisesRegex(MediaError, "2 ԳԲ"):
            longform.attachment(message, True)
        item.file_size = 5000
        item.duration = 10801
        with self.assertRaisesRegex(MediaError, "3 ժամ"):
            longform.attachment(message, True)

    async def test_long_movie_keeps_rendered_audio_when_another_section_needs_approval(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "source.mp4"
            src.write_bytes(b"fixture")
            lines = economy.parse_lines([dict(row, register="low") for row in ROWS], 5000)
            def prepare(path, wav, key, stage, *, context):
                plan = economy.Plan(lines, "hy", {1: signal(1), 2: signal(1)}, signal(1), "test", "")
                return cinema.Scene(path, plan, cinema.inputs_for(lines), None)
            progress = AsyncMock()
            with patch.object(cinema_voice, "verify"), patch.object(longform, "probe", return_value=121000), \
                    patch.object(longform, "cut", side_effect=lambda src, wav, *_: wav.write_bytes(b"x")), \
                    patch.object(cinema, "prepare_scene", side_effect=prepare) as analyze:
                movie = await cinema.prepare(src, "test", progress)
            self.assertIsInstance(movie, cinema.Movie)
            self.assertEqual(analyze.await_count, 3)
            self.assertTrue(all(part.plan.bed is None for _, _, part in movie.sections))
            self.assertLess(len(movie.preview()), 4096)
            a, b, c = [folder/name for name in ("a.wav", "b.wav", "c.wav")]
            with patch.object(cinema, "render", side_effect=[a, cinema.RetakeNeeded(), b, c]) as dub, \
                    patch.object(cinema, "assemble", return_value=[src]):
                with self.assertRaises(cinema.RetakeNeeded):
                    await cinema.render_movie(movie, "test", progress)
                self.assertEqual(movie.sections[0][2], a)
                self.assertEqual(await cinema.render_movie(movie, "test", progress), [src])
                self.assertEqual(dub.await_count, 4)
                self.assertEqual([x[2] for x in movie.sections], [a, b, c])

    async def test_complete_scene_is_reviewed_and_each_actor_keeps_one_voice(self):
        rows = [dict(ROWS[0], translation="Դու եկա՞ր։"), dict(ROWS[1], translation="Ո՞ւր ես։")]
        draft = draft_reply(rows).payload
        data = json.loads(draft)
        part = data["candidates"][0]["content"]["parts"][0]
        reviewed = [dict(item, register="low") for item in json.loads(part["text"])]
        reviewed[0].update(translation="Եկա՜ր։", tone="relieved", short="Վերջապես դու եկար։")
        reviewed[1].update(short="Ո՞ւր։")
        part["text"] = json.dumps(reviewed)
        full = json.dumps(data).encode()
        part["text"] = json.dumps(reviewed[:1])
        with patch.object(economy, "request", side_effect=[speech_reply(rows).payload, draft,
                                                         full, json.dumps(data).encode()]) as call:
            lines = await economy.analyze(None, "test", b"sound", "hy", 5000, cinema=True)
        self.assertEqual([x.args[1] for x in call.await_args_list], list(gemini.MODELS))
        prompt = call.await_args_list[2].kwargs["json"]["contents"][0]["parts"][0]["text"]
        self.assertIn("film scene", prompt)
        self.assertIn("Ո՞ւր ես։", prompt)
        self.assertEqual([x.compact for x in lines], ["", "Ո՞ւր։"])
        extra = economy.replace(lines[0], register="high", end=600)
        inputs = cinema.inputs_for([*lines, extra])
        self.assertEqual(inputs[0]["text"], "[relieved] Եկա՜ր։")
        self.assertNotEqual(inputs[0]["voice_id"], inputs[1]["voice_id"])
        self.assertEqual(inputs[0]["voice_id"], inputs[2]["voice_id"])
        self.assertFalse(gemini.drafts(draft, {0, 1}, cinema=True))

    async def test_only_long_line_is_replaced_after_new_approval(self):
        lines = economy.parse_lines([dict(row, translation="Որտե՞ղ ես դու։", short="Ո՞ւր ես։",
                                          register="low") for row in ROWS], 5000)
        plan = economy.Plan(lines, "hy", {1: "one", 2: "two"}, signal(5), "test", "", ((), ()))
        with TemporaryDirectory() as tmp:
            scene = cinema.Scene(Path(tmp)/"test.mp4", plan, cinema.inputs_for(lines), None)
            scene.voices = {0: signal(1)[:, 0], 1: signal(4)[:, 0]}
            first = scene.voices[0]
            with self.assertRaises(cinema.RetakeNeeded):
                cinema.mix(scene)
            self.assertEqual(list(scene.voices), [0])
            self.assertEqual(scene.plan.lines[1].translation, "Ո՞ւր ես։")
            with patch.object(cinema, "dialogue", new_callable=AsyncMock) as send, \
                    patch.object(cinema, "decode", return_value=[first]), \
                    patch.object(cinema_voice, "Converter") as converter, \
                    patch.object(economy, "finish_mix", return_value="video"):
                converter.return_value.transfer.return_value = [first]
                self.assertEqual(await cinema.render(scene, "test", AsyncMock()), "video")
                send.assert_awaited_once()
                self.assertEqual(send.await_args.args[2], [scene.inputs[1]])
                self.assertIs(scene.voices[0], first)
                with self.assertRaises(economy.TightSlot):
                    scene.shorten([1])

    def test_refuses_mixed_or_insufficient_voice_samples(self):
        lines = economy.parse_lines(ROWS, 5000)
        speech, bed = signal(5), signal(5, 150)
        self.assertEqual(set(cinema_voice.references(lines, speech, bed)), {1, 2})
        with self.assertRaises(MediaError):
            cinema_voice.references([lines[0], economy.replace(lines[0], speaker=2)], speech, bed)
        with self.assertRaises(MediaError):
            cinema_voice.references(lines, speech*0, bed)

    def test_timing_and_request_limits(self):
        items = [dict(text="ա"*400, voice_id=voice) for voice in ("one", "two")]
        groups = list(cinema.batches(items*12))
        self.assertEqual([item for g in groups for item in g], items*12)
        self.assertTrue(all(sum(len(x["text"]) for x in g) <= 1800 for g in groups))
        a, b = [dict(voice_id=item["voice_id"], dialogue_input_index=i,
                     start_time_seconds=i, end_time_seconds=i+1) for i, item in enumerate(items)]
        self.assertEqual(cinema.slices([a, b], items, RATE*2), [(0, RATE), (RATE, RATE*2)])
        for bad in [[b], [b, a], [a, a], [a, dict(b, start_time_seconds=.7)],
                    [a, dict(b, end_time_seconds=float("nan"))], [a, dict(b, voice_id="one")]]:
            with self.assertRaises(MediaError):
                cinema.slices(bad, items, 2*RATE)

    async def test_402_pauses_and_reuses_paid_groups_after_manual_retry(self):
        with TemporaryDirectory() as tmp, patch("aiohttp.ClientSession.post", side_effect=[
                FakeReply(b"one"), FakeReply(b"", 402), FakeReply(b"two")]) as post:
            journal = checkpoints.Journal(Path(tmp)/"test.sqlite3", "test")
            group = [{"voice_id": "test", "text": "Հա։"}]
            async with economy.client() as session:
                await cinema.dialogue(session, "test", group, journal)
                with self.assertRaisesRegex(checkpoints.Rejected, "402"):
                    await cinema.dialogue(session, "test", group*2, journal)
                self.assertEqual(post.call_count, 2)
                self.assertEqual(await cinema.dialogue(session, "test", group, journal), b"one")
                self.assertEqual(await cinema.dialogue(session, "test", group*2, journal), b"two")
                self.assertEqual(post.call_count, 3)

    async def test_completed_dialogue_cached_and_uncertain_call_never_retried(self):
        with TemporaryDirectory() as tmp, patch.object(economy, "post") as post:
            journal = checkpoints.Journal(Path(tmp)/"test.sqlite3", "test")
            post.side_effect = [b"audio", checkpoints.Uncertain("timeout")]
            group = [{"voice_id": "test", "text": "Հա։"}]
            for _ in range(2):
                self.assertEqual(await cinema.dialogue(None, "test", group, journal), b"audio")
            self.assertEqual(post.await_args.kwargs["json"], dict(inputs=group, language_code="hy",
                                                                   model_id="eleven_v4"))
            for _ in range(2):
                with self.assertRaises(checkpoints.Uncertain):
                    await cinema.dialogue(None, "test", group*2, journal)
            self.assertEqual(post.await_count, 2)

    async def test_owner_only_separate_approval_replay_and_delivery(self):
        dp = Dispatcher()
        queue = bot.Queue()
        owner = {"id": 7, "first_name": "Test", "is_bot": False}
        msg = {"message_id": 1, "date": 1730000000, "chat": {"id": 7, "type": "private"}, "from": owner}
        video = dict(msg, video=dict(file_id="f", file_unique_id="g", mime_type="video/mp4",
                                     file_size=9000, duration=30, width=144, height=96))
        with TemporaryDirectory() as tmp, patch.object(bot.eco_config, "load", return_value=KEYS), \
                patch("longform.receive", new_callable=AsyncMock) as receive, \
                patch.object(cinema, "prepare", new_callable=AsyncMock) as prepare, \
                patch.object(cinema, "render", new_callable=AsyncMock) as render, \
                patch.object(bot, "upload_result", new_callable=AsyncMock) as upload:
            dp.include_router(bot.cinema_router(bot.Settings(7, "test", True, None), queue, Path(tmp)))
            prepare.side_effect = [checkpoints.Rejected("503"), Mock(preview=lambda: "Հայերեն")]
            render.side_effect = [checkpoints.Rejected("limit"), Path(tmp)/"dub.mp4"]
            upload.side_effect = [TimeoutError, None]
            async with Bot("123:fake") as api:
                network = AsyncMock(return_value=Message.model_validate(msg).as_(api))
                api.session.make_request = network

                def button():
                    return network.await_args.args[1].reply_markup.inline_keyboard[0][0].callback_data

                async def click(value, uid=7):
                    data = {"id": "10", "message": msg, "chat_instance": "test",
                            "from": dict(owner, id=uid), "data": value}
                    await dp.feed_update(api, Update(update_id=4, callback_query=data))

                await dp.feed_update(api, Update(update_id=1, message=dict(msg, text="/cinema")))
                self.assertIn("Cinema", network.await_args.args[1].text)
                await dp.feed_update(api, Update(update_id=2, message=dict(video, **{"from": dict(owner, id=9)})))
                self.assertEqual(network.await_count, 1)
                await dp.feed_update(api, Update(update_id=3, message=video))
                token = button()
                await click(token, 9)
                prepare.assert_not_awaited()
                await click(token)
                prepare.assert_awaited_once()
                resume = button()
                await click(token)
                prepare.assert_awaited_once()
                await click(resume)
                receive.assert_awaited_once()
                self.assertIs(prepare.await_args_list[0].kwargs["sections"], prepare.await_args.kwargs["sections"])
                render.assert_not_awaited()
                consent = button()
                await click(consent)
                retry = button()
                await click(consent)
                render.assert_awaited_once()
                await click(retry)
                await click(button())
                self.assertEqual(render.await_count, 2)
                self.assertEqual(upload.await_count, 2)
                self.assertFalse(queue.busy)
                self.assertEqual(list(Path(tmp).iterdir()), [])
                await dp.emit_shutdown()

"""Offline checks for overlapping work, dialogue placement and translation QA."""
import asyncio
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch
import wave
from types import SimpleNamespace

import numpy as np

import checkpoints
import economy as ec
import gemini
import longform
import stems
import soundtrack
from media import MediaError
from test_economy import KEYS, ROWS, draft_reply, plan, signal, speech_reply


class Parallel(unittest.IsolatedAsyncioTestCase):
    @patch.dict("os.environ", FISH_CONCURRENCY="3")
    async def test_three_lines_in_flight_original_slots_monotone_progress(self):
        p = plan()
        p = ec.replace(p, lines=tuple(ec.replace(p.lines[0], start=i*1000, end=i*1000+800)
                                      for i in range(5)))
        in_flight = peak = 0
        gate = asyncio.Event()
        ticks = []

        async def say(client, keys, plan, line, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            if in_flight == 3:
                gate.set()
            await asyncio.wait_for(gate.wait(), 2)
            await asyncio.sleep((5-line.start//1000)*.002)
            in_flight -= 1
            return line.start//1000+1

        async def stage(n, _):
            ticks.append(n)

        with patch.object(ec, "say", side_effect=say), \
                patch.object(ec, "fit", side_effect=lambda value,*args: np.full((100,2), value)), \
                patch.object(ec, "mix_voice", side_effect=lambda src,p,mix: mix):
            mix = await ec.generate(Path("x.wav"), p, KEYS, pcm_only=True, stage=stage)
        self.assertEqual(peak, 3)
        self.assertEqual(list(mix[::ec.RATE, 0]), [1,2,3,4,5])
        self.assertEqual(ticks, sorted(ticks))
        self.assertAlmostEqual(ticks[-1], .94)

    @patch.dict("os.environ", FISH_CONCURRENCY="3")
    async def test_refusal_does_not_replay_successful_sibling(self):
        calls = []
        async def send(client, endpoint, provider, cap, **kwargs):
            calls.append(kwargs["data"])
            if len(calls)==1:
                raise checkpoints.Rejected("429")
            return b"RIFFxxxxWAVE"
        with TemporaryDirectory() as tmp, patch.object(ec, "post", side_effect=send), \
                patch.object(ec, "fit", return_value=signal(.2)), patch.object(ec, "mix_voice"):
            j = checkpoints.Journal(Path(tmp)/"db", "test")
            p = plan()
            with patch("economy.asyncio.sleep", new_callable=AsyncMock):
                await ec.generate(Path(tmp)/"x.wav",p,KEYS,pcm_only=True,journal=j)
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls.count(calls[0]), 2)
            self.assertIsNotNone(j.get("/fish-1"))

    @patch.dict("os.environ", FISH_CONCURRENCY="2")
    async def test_uncertain_call_stops_next_group_and_drains_sibling(self):
        p = plan()
        p = ec.replace(p, lines=p.lines+p.lines)
        finished = []
        async def say(*args, step, **kwargs):
            if step.endswith("-0"):
                raise checkpoints.Uncertain("unknown")
            await asyncio.sleep(.02)
            finished.append(step)
            return b"x"
        with patch.object(ec, "say", side_effect=say) as call, patch.object(ec, "fit", return_value=signal(.2)):
            with self.assertRaises(checkpoints.Uncertain):
                await ec.generate(Path("x.wav"),p,KEYS)
        self.assertEqual(call.await_count, 2)
        self.assertEqual(finished, ["/fish-1"])

    @patch.dict("os.environ", VOX_PREFETCH="1")
    async def test_prefetch_is_local_and_reused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j = checkpoints.Journal(root/"db", "audio")
            tracks = (signal(1),signal(1,230))
            async def render(*args, **kwargs):
                for _ in range(100):
                    if j.get("part-1/1000/tracks") is not None:
                        return "done"
                    await asyncio.sleep(.02)
                self.fail("No overlap")
            with patch.object(longform,"cut",return_value=True), \
                    patch.object(ec,"separate",return_value=tracks) as sep, \
                    patch.object(ec,"generate",side_effect=render), patch.object(ec,"request") as external:
                result = await longform.dub_section(root/"src.mp4",root/"audio.wav",None,KEYS,j,
                                                    "part-1/0",None,0,(1000,1000),"part-1")
                self.assertEqual(result, "done")
                restored=ec.separated_tracks(root/"test", j, "part-1/1000")
                np.testing.assert_array_equal(restored[0], tracks[0])
                sep.assert_called_once()
                external.assert_not_called()


class Dialogue(unittest.IsolatedAsyncioTestCase):
    async def test_armenian_review_hears_both_sides_even_when_drafts_are_easy(self):
        simple = [dict(ROWS[0], translation="Բարև։", tone="whisper"),
                  dict(ROWS[1], translation="Ո՞վ է։", tone="neutral")]
        call = AsyncMock(side_effect=[draft_reply(simple).payload, draft_reply(simple).payload,
                                      draft_reply(simple[:1]).payload])
        lines = ec.parse_lines(simple, 5000)
        result = await gemini.translate(call, lines, "Armenian", b"wav", timing=[1400, 1400])
        self.assertEqual([c.args[0] for c in call.await_args_list],
                         [gemini.TRANSLATE, gemini.REVIEW, gemini.HELIUM])
        brief = json.loads(call.await_args_list[1].args[1]["contents"][0]["parts"][0]["text"].splitlines()[-1])
        self.assertEqual([row["speaker"] for row in brief], [1, 2])
        self.assertEqual(brief[0]["draft_beats"], 2)
        self.assertEqual(gemini.speech_beats("Ուզո՞ւմ ես։"), 3)
        self.assertLess(brief[0]["target_beats"], brief[1]["target_beats"])
        self.assertEqual(ec.parse_lines(result, 5000), lines)
        for broken in ("OK", "Yes", "123"):
            self.assertTrue(gemini.wrong_script(broken))
        with self.assertRaises(MediaError):
            await gemini.translate(AsyncMock(side_effect=[draft_reply(simple).payload,
                                   draft_reply(simple[:1]).payload]), lines, "Armenian", b"wav")

    def test_join_only_unfinished_uninterrupted_phrases(self):
        a = ec.Line(1, 100, 1100, "I think", "", "neutral")
        b = ec.replace(a, start=1200, end=2400, original="we can.")
        self.assertEqual(ec.join_fragments((a,b)), (ec.replace(a, end=2400, original="I think we can."),))
        for pair in ((a,ec.replace(b,speaker=2)), (ec.replace(a, original="OK."),b),
                     (a,ec.replace(b,start=1460)), (a,ec.replace(b,end=8000)),
                     (a,b,ec.replace(b,speaker=2,start=1800))):
            self.assertEqual(ec.join_fragments(pair), pair)

    def test_spare_time_stops_before_reply_or_new_vocal(self):
        p = plan()
        self.assertEqual(ec.extra_room(p,0), round(.16*ec.RATE))
        start = p.lines[0].bounds[1]+round(.1*ec.RATE)
        self.assertEqual(ec.extra_room(ec.replace(p, vocals=((start,start+100),)),0), round(.04*ec.RATE))
        crowded = ec.replace(p, lines=(p.lines[0], ec.replace(p.lines[1], start=1950)))
        self.assertEqual(ec.extra_room(crowded,0),0)

    def test_armenian_limits_retiming_and_keeps_entrance(self):
        rate = ec.RATE
        with TemporaryDirectory() as tmp:
            def take(index, seconds, tail=0):
                raw = ec.mono_wav(signal(seconds)[:,0])
                return ec.fit(raw,Path(tmp),index,2*rate,((rate,2*rate),),2,"neutral",tail)
            for i, seconds in enumerate((.51,1.10)):
                y = take(i,seconds,round(.14*rate))
                self.assertFalse(y[:rate].any())
                self.assertAlmostEqual(len(y)/rate,1+seconds,places=3)
            self.assertLessEqual(len(take(2,1.21)),2*rate)
            with self.assertRaises(MediaError):
                take(3,1.85)

    def test_tighten_silence_without_touching_words(self):
        a,b = signal(.5),signal(.5,240)
        raw = np.concatenate([a, np.zeros_like(a), b])
        y = soundtrack.trim_long_pauses(raw, ec.RATE//4)
        self.assertEqual(len(y),len(raw)-ec.RATE//4)
        np.testing.assert_array_equal(y[:len(a)],a)
        np.testing.assert_array_equal(y[-len(b):],b)
        very_long = soundtrack.trim_long_pauses(raw, ec.RATE*2)
        self.assertGreaterEqual(len(very_long)-len(a)-len(b),round(.16*ec.RATE))
        self.assertIs(soundtrack.trim_long_pauses(a,1000),a)

    def test_whisper_stays_quieter_and_pause_does_not_raise_gain(self):
        quiet, normal = signal(.6), signal(.6)
        with_pause = np.concatenate((normal,np.zeros_like(normal)))
        for x, tone in ((quiet,"whisper"),(normal,"neutral"),(with_pause,"neutral")):
            soundtrack.balance_take(x, tone)
        self.assertLess(np.max(quiet), .8*np.max(normal))
        np.testing.assert_allclose(normal, with_pause[:len(normal)], atol=1e-6)

    def test_separation_bounds_peak_batch_and_crossfades_without_drift(self):
        def process(sample_rate, samples):
            self.assertTrue(4*sample_rate <= samples.shape[1] <= 256000)
            return SimpleNamespace(sample_rate=sample_rate,
                                   stems=[SimpleNamespace(data=samples*.6), None])
        worker = SimpleNamespace(process=process)
        for seconds in (.1, 5.81, 12):
            original = signal(seconds)
            voice, music = stems.split_tracks(worker, original)
            np.testing.assert_allclose(voice, original*.6, atol=1e-6)
            np.testing.assert_allclose(voice+music, original, atol=1e-6)

    def test_music_survives_where_dialogue_leaks_into_bed(self):
        score = signal(2, 220)
        voice = signal(2, 880)
        backing = score + voice*.35
        result = soundtrack.clean_bed(backing, voice, [(0,len(voice))])
        self.assertEqual(result.shape, backing.shape)
        self.assertTrue(np.isfinite(result).all())
        def projection(reference):
            return abs(float(np.sum(result*reference)/np.sum(reference**2)))
        self.assertGreater(projection(score), .35)
        self.assertLess(projection(voice), .02)

    def test_short_word_never_split_over_an_internal_pause(self):
        voice = signal(1)
        voice[19000:25000] = 0
        spans = ((0,ec.RATE//2),(2*ec.RATE,3*ec.RATE))
        with TemporaryDirectory() as tmp:
            result = ec.fit(ec.mono_wav(voice[:,0]), Path(tmp), 1, 3*ec.RATE, spans, words=1)
            self.assertFalse(result[:2*ec.RATE].any())
            self.assertGreater(ec.active_span(result)[1], 2.8*ec.RATE)

    def test_keep_consonants_together_despite_brief_quiet_dip(self):
        voice = signal(2)
        voice[ec.RATE-600:ec.RATE+600] = 0
        self.assertEqual(len(ec.place_pause(voice, ((0,ec.RATE),(3*ec.RATE,4*ec.RATE)),
                                             2*ec.RATE)),len(voice))

    def test_mix_keeps_sample_count_bounds_peaks_and_restores_score(self):
        score = np.full((ec.RATE*2+17,2), .15, np.float32)
        voice = np.zeros_like(score)
        voice[ec.RATE] = 2
        mixed = soundtrack.mix_dialogue(score, voice)
        self.assertEqual(mixed.shape, score.shape)
        self.assertLessEqual(np.max(np.abs(mixed)),.921)
        self.assertGreater(mixed[-1,0], mixed[ec.RATE-100,0])
        self.assertGreater(mixed[ec.RATE+round(.021*ec.RATE),0],mixed[ec.RATE-1,0])
        self.assertAlmostEqual(float(mixed[0,0]),float(mixed[-1,0]))

    @patch.dict("os.environ", VOX_BACKGROUND="music")
    async def test_recognizer_hears_original_but_reference_does_not(self):
        speech = signal(5)
        bed = signal(5, 190)
        stub = AsyncMock(return_value=plan().lines)
        with patch.object(ec, "separate", return_value=(speech,bed)), \
                patch.object(ec, "analyze", stub):
            p = await ec.plan_audio(Path("sample.wav"),"hy",KEYS,AsyncMock(),allow_narrator=True)
        self.assertTrue(p.separated)
        self.assertEqual(stub.await_args.args[2], ec.mono_wav(speech.mean(1)*.7+bed.mean(1)*.42))
        self.assertEqual(p.references, ec.references(p.lines, speech, bed=bed))
        self.assertIs(ec.duck_background(p), p.bed)

    def test_short_word_not_centered_in_seven_seconds_of_silence(self):
        audio = signal(7.48)
        audio[ec.RATE//2:] = 0
        windows = ec.speech_windows(audio)
        self.assertEqual(len(windows), 1)
        with TemporaryDirectory() as tmp:
            out = ec.fit(ec.mono_wav(signal(.46)[:, 0]), Path(tmp), 0, len(audio), windows)
        start, end = ec.active_span(out)
        self.assertLess(start, .04*ec.RATE)
        self.assertTrue(.4*ec.RATE < end < .7*ec.RATE)

    def test_dense_reply_keeps_last_syllable_inside_slot(self):
        with TemporaryDirectory() as tmp:
            for i, seconds in enumerate((1.95, 2.15)):
                raw = ec.mono_wav(signal(seconds)[:, 0])
                out = ec.fit(raw, Path(tmp), i, ec.RATE)
                self.assertLessEqual(len(out), ec.RATE)
                self.assertGreater(ec.active_span(out)[1], .9*ec.RATE)

    def test_original_pause_at_a_quiet_boundary(self):
        audio = signal(4)
        audio[ec.RATE:3*ec.RATE] = 0
        windows = ec.speech_windows(audio)
        self.assertEqual(len(windows), 2)
        synth = signal(2)
        synth[ec.RATE-3100:ec.RATE+3100] = 0
        placed = ec.place_pause(synth, windows, 2*ec.RATE)
        self.assertTrue(3.7*ec.RATE < len(placed) <= len(audio))
        self.assertFalse(placed[ec.RATE*2].any())
        self.assertTrue(placed[-100:].any())
        self.assertFalse(ec.speech_windows(np.zeros_like(audio)))

    async def test_mandatory_armenian_review_short_audio_unchanged_clock(self):
        line = ec.Line(1, 8000, 10000, "How are you?", "", "neutral")
        call = AsyncMock(side_effect=[draft_reply([dict(ROWS[0],translation="How are you?")]).payload,
                                      draft_reply([dict(ROWS[0],translation="Ո՞նց ես։", tone="neutral")]).payload])
        result = await gemini.translate(call, [line], "Armenian", ec.mono_wav(signal(16)[:,0]))
        self.assertEqual([x.args[0] for x in call.await_args_list], [gemini.TRANSLATE,gemini.REVIEW])
        parts = call.await_args.args[1]["contents"][0]["parts"]
        self.assertIn("Eastern Armenian",parts[0]["text"])
        self.assertEqual(json.loads(parts[0]["text"].splitlines()[-1])[0]["start_ms"],1500)
        with wave.open(io.BytesIO(base64.b64decode(parts[1]["inlineData"]["data"]))) as wav:
            self.assertEqual(wav.getnframes(), 5*ec.RATE)
        self.assertEqual(result[0]["start_ms"],8000)
        self.assertEqual(result[0]["translation"],"Ո՞նց ես։")
        draft=draft_reply([dict(ROWS[0],translation="How are you?")]).payload
        with self.assertRaises(MediaError):
            await gemini.translate(AsyncMock(return_value=draft),[line],"Armenian",b"wav")

    def test_pauses_and_quiet_edges_do_not_start_early(self):
        obj=json.loads(speech_reply(ROWS[:1]).payload)
        obj["candidates"][0]["content"]["parts"][0]["audioTranscription"]["words"]=[
            dict(word="First",startOffset="0s",endOffset="1s"),
            dict(word="Next",startOffset="1.5s",endOffset="2.5s")]
        self.assertEqual(len(gemini.turns(json.dumps(obj),3000)),2)
        speech=signal(2)
        speech[:ec.RATE//4]=0
        speech[-ec.RATE//4:]=0
        line=ec.Line(1,0,2000,"Hello","Բարև","neutral")
        fixed,=ec.align_lines([line],speech)
        self.assertTrue(190<=fixed.start<=255 and 1745<=fixed.end<=1810)

    def test_speech_edges_suppressed_music_restored(self):
        p=plan()
        p=ec.replace(p,lines=(ec.replace(p.lines[0],start=1000,end=3000),))
        bed=ec.duck_background(p)
        for i in (0,1,2,3,4):
            n=i*ec.RATE
            gain=np.linalg.norm(bed[n:n+300])/np.linalg.norm(p.bed[n:n+300])
            self.assertAlmostEqual(gain,0 if 1<=i<=3 else .87,places=3)

    def test_quiet_words_outside_transcript_are_muted_with_margins(self):
        speech = signal(4)*.025
        speech[:2*ec.RATE] = 0
        speech[3*ec.RATE:] = 0
        p = ec.replace(plan(), lines=(), vocals=ec.vocal_intervals(speech))
        clean = ec.duck_background(p)
        self.assertFalse(clean[round(1.9*ec.RATE):round(3.15*ec.RATE)].any())
        np.testing.assert_allclose(clean[:ec.RATE], p.bed[:ec.RATE]*.87)
        np.testing.assert_allclose(clean[-ec.RATE:], p.bed[-ec.RATE:]*.87)

    @patch.dict("os.environ", VOX_BACKGROUND="mute")
    async def test_low_average_volume_cannot_restore_original_audio(self):
        speech = signal(3)*.03
        speech[ec.RATE//10:] = 0
        with TemporaryDirectory() as tmp, patch.object(ec,"separate",return_value=(speech,signal(3,110))), \
                patch.object(ec,"analyze",side_effect=ec.NoSpeech()) as recognize:
            wav=Path(tmp)/"voice.wav"
            ec.save_pcm(wav,signal(3))
            with self.assertRaises(ec.NoSpeech):
                await ec.plan_audio(wav,"hy",KEYS,AsyncMock(),allow_narrator=True)
            audio = ec.read_pcm(wav)
            recognize.assert_awaited_once()
            self.assertFalse(audio[:ec.RATE//10].any())
            self.assertTrue(audio[-ec.RATE:].any())

    def test_clean_sample_precedes_noisy_longer_line(self):
        p=plan()
        lines=(p.lines[0],ec.replace(p.lines[1],speaker=1,end=4900))
        bed=np.zeros_like(p.bed)
        bed[ec.RATE*2:]=1
        ref=ec.references(lines,signal(5),bed=bed)[1]
        self.assertTrue(ref["text"].startswith(lines[0].original))

    @patch.dict("os.environ", VOX_BACKGROUND="mute")
    async def test_unrecognized_vocals_never_restore_full_english_track(self):
        with TemporaryDirectory() as tmp, patch.object(ec,"separate",return_value=(signal(3),signal(3,110))), \
                patch.object(ec,"analyze",side_effect=ec.NoSpeech()):
            wav=Path(tmp)/"voice.wav"
            ec.save_pcm(wav,signal(3))
            with self.assertRaises(ec.NoSpeech):
                await ec.plan_audio(wav,"hy",KEYS,AsyncMock(),allow_narrator=True)
            self.assertFalse(ec.read_pcm(wav).any())

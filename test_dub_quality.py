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

import numpy as np

import checkpoints
import economy as ec
import gemini
import longform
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
        synth[ec.RATE-2000:ec.RATE+2000] = 0
        placed = ec.place_pause(synth, windows, 2*ec.RATE)
        self.assertTrue(3.7*ec.RATE < len(placed) <= len(audio))
        self.assertFalse(placed[ec.RATE*2].any())
        self.assertTrue(placed[-100:].any())
        self.assertFalse(ec.speech_windows(np.zeros_like(audio)))

    async def test_mandatory_armenian_review_short_audio_unchanged_clock(self):
        line = ec.Line(1, 8000, 10000, "How are you?", "", "neutral")
        call = AsyncMock(side_effect=[draft_reply([dict(ROWS[0],translation="How are you?")]).payload,
                                      draft_reply([dict(ROWS[0],translation="Ո՞նց ես։")]).payload])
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

    async def test_low_average_volume_cannot_restore_original_audio(self):
        speech = signal(3)*.03
        speech[ec.RATE//10:] = 0
        with TemporaryDirectory() as tmp, patch.object(ec,"separate",return_value=(speech,signal(3,110))):
            wav=Path(tmp)/"voice.wav"
            ec.save_pcm(wav,signal(3))
            with self.assertRaises(ec.NoSpeech):
                await ec.plan_audio(wav,"hy",KEYS,AsyncMock(),allow_narrator=True)
            audio = ec.read_pcm(wav)
            self.assertFalse(audio[:ec.RATE//10].any())
            self.assertTrue(audio[-ec.RATE:].any())

    def test_clean_sample_precedes_noisy_longer_line(self):
        p=plan()
        lines=(p.lines[0],ec.replace(p.lines[1],speaker=1,end=4900))
        bed=np.zeros_like(p.bed)
        bed[ec.RATE*2:]=1
        ref=ec.references(lines,signal(5),bed=bed)[1]
        self.assertTrue(ref["text"].startswith(lines[0].original))

    async def test_unrecognized_vocals_never_restore_full_english_track(self):
        with TemporaryDirectory() as tmp, patch.object(ec,"separate",return_value=(signal(3),signal(3,110))), \
                patch.object(ec,"analyze",side_effect=ec.NoSpeech()):
            wav=Path(tmp)/"voice.wav"
            ec.save_pcm(wav,signal(3))
            with self.assertRaises(ec.NoSpeech):
                await ec.plan_audio(wav,"hy",KEYS,AsyncMock(),allow_narrator=True)
            self.assertFalse(ec.read_pcm(wav).any())

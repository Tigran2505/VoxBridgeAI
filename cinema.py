"""Private English-to-Armenian preview. No Fish requests or storefront billing."""
import asyncio
import base64
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import checkpoints
import cinema_voice
import economy
from media import MediaError, extract, ffmpeg
from stems import RATE, read_pcm

ENDPOINT = "https://api.elevenlabs.io/v1/text-to-dialogue/with-timestamps"
MODEL = "eleven_v4"
# Default performance voices only. Each local target is derived from that speaker's own track.
VOICES = {
    "low": ("8dEUmyPMdDdK91vboYih", "6WwXjDDEMyNmFG95zycZ"),
    "mid_low": ("gOupLcAkjEnguROwi4oS", "7QN34D2r3hCNwbOYIeK0"),
    "mid_high": ("OZ0L6eISlOejga3XjDFt", "QtY3JBOUKEB5xzrRfOKc"),
    "high": ("g7LVvkPWALzPxOQbF6OE", "WQP7cQUF5aAS6Axh5yaa"),
}
BAD_DIALOGUE = "ElevenLabs-ի ձայնը կամ տողերի ժամանակները թերի են։ Նոր հարցում չեմ ուղարկի։"


def inputs_for(lines):
    votes = defaultdict(Counter)
    for line in lines:
        votes[line.speaker][line.register] += line.end-line.start
    chosen = {}
    count = Counter()
    for speaker, registers in votes.items():
        pitch = registers.most_common(1)[0][0]
        if pitch not in VOICES:
            raise MediaError("Չհաջողվեց որոշել խոսողի ձայնը։")
        pool = VOICES[pitch]
        chosen[speaker] = pool[count[pitch] % len(pool)]
        count[pitch] += 1
    return [{"voice_id": chosen[line.speaker], "text": line.spoken} for line in lines]


def batches(inputs):
    group, size = [], 0
    for item in inputs:
        length = len(item["text"])
        if group and (size + length > 1800 or len(group) >= 20):
            yield group
            group, size = [], 0
        group.append(item)
        size += length
    if group:
        yield group


def slices(segments, inputs, frames):
    """Reject missing, repeated, crossed or wrongly attributed cues before local conversion."""
    if not isinstance(segments, list) or len(segments) != len(inputs):
        raise MediaError(BAD_DIALOGUE)
    spans = []
    for i, (segment, item) in enumerate(zip(segments, inputs)):
        if not isinstance(segment, dict) or segment.get("voice_id") != item["voice_id"]:
            raise MediaError(BAD_DIALOGUE)
        idx = segment.get("dialogue_input_index")
        times = [segment.get(k+"_time_seconds") for k in ("start", "end")]
        if (type(idx) is not int or idx != i or
                not all(type(t) in (float, int) and 0 <= t <= 300 and math.isfinite(t) for t in times)):
            raise MediaError(BAD_DIALOGUE)
        a, b = (round(t*RATE) for t in times)
        if ((spans and a < spans[-1][1]) or b > frames+RATE*.05
                or not RATE*.09 <= min(b, frames)-a <= RATE*25):
            raise MediaError(BAD_DIALOGUE)
        spans.append((a, min(b, frames)))
    return spans


def decode(data, inputs, folder):
    try:
        body = json.loads(data)
        raw = base64.b64decode(body["audio_base64"], validate=True)
        segments = body["voice_segments"]
    except (ValueError, KeyError, TypeError) as exc:
        raise MediaError(BAD_DIALOGUE) from exc
    with TemporaryDirectory(dir=folder) as tmp:
        mp3, wav = Path(tmp)/"take.mp3", Path(tmp)/"take.wav"
        mp3.write_bytes(raw)
        ffmpeg("-protocol_whitelist", "file", "-f", "mp3", "-i", mp3, "-t", 300, "-vn",
               "-ar", RATE, "-ac", 2, "-c:a", "pcm_s16le", wav)
        track = read_pcm(wav).mean(axis=1)
    result = []
    for a, b in slices(segments, inputs, len(track)):
        take = track[a:b]
        start, stop = economy.active_span(take)
        if stop-start < RATE*.08:
            raise MediaError(BAD_DIALOGUE)
        result.append(take[max(0, start-1200):stop+1500].copy())
    return result


async def dialogue(session, key, inputs, journal):
    body = {"model_id": MODEL, "language_code": "hy", "inputs": inputs}
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()

    async def send():
        # A timeout may already cost credits. Only a definitive refusal permits a manual retry.
        try:
            return await economy.post(session, ENDPOINT, "ElevenLabs", 12_000_000,
                                      headers={"xi-api-key": key}, json=body)
        except checkpoints.Uncertain as exc:
            if str(exc).startswith(("ElevenLabs · HTTP 401 ", "ElevenLabs · HTTP 403 ")):
                raise checkpoints.Rejected("ElevenLabs-ում ստուգիր Text to Speech → Access և հաշիվդ։") from exc
            raise

    return await journal.once("dialogue/" + sha256(payload).hexdigest(), payload, send)


class RetakeNeeded(MediaError):
    """Wait for explicit confirmation before synthesizing a compact alternative."""


@dataclass
class Scene:
    src: Path
    plan: economy.Plan
    inputs: list
    journal: checkpoints.Journal
    voices: dict = field(default_factory=dict, repr=False)

    def shorten(self, indices):
        lines = list(self.plan.lines)
        for i in indices:
            if not lines[i].compact:
                raise economy.TightSlot(f"Տող {i+1}․ բնական արագությամբ չի տեղավորվում։ "
                                        "Նոր պատվեր չեմ ուղարկել։")
        for i in indices:
            lines[i] = replace(lines[i], translation=lines[i].compact, compact="")
            self.voices.pop(i)
        self.plan = replace(self.plan, lines=tuple(lines))
        self.inputs = inputs_for(lines)
        text = "\n".join(f"{i+1} · {lines[i].translation}" for i in indices)
        size = sum(len(self.inputs[i]["text"]) for i in indices)
        raise RetakeNeeded(f"Խոսքը երկար է։ Միայն այս տողերի համար կա կարճ տարբերակ։\n"
                           f"{text}\n\nEleven v4 · ևս {size} նիշ։ Մյուս ձայները պահված են։")

    def preview(self):
        script = "\n".join(f"{x.speaker} · {x.translation}" for x in self.plan.lines)
        total = sum(len(item["text"]) for item in self.inputs)
        return (f"{script}\n\n🎙 Eleven v4 · {total} նիշ · {len(list(batches(self.inputs)))} հարցում։ "
                "Կծախսվեն քո ElevenLabs-ի կրեդիտները։ Կուղարկվի միայն հայերեն տեքստը՝ ձայնի նշումներով։ "
                "Ձայնի նմանակումը կկատարվի այս համակարգչում։")


async def prepare(src, gemini_key, stage):
    await asyncio.to_thread(cinema_voice.verify)
    wav, _ = await asyncio.to_thread(extract, src)
    await stage(.05, "Առանձնացնում եմ խոսքը")
    speech, bed = await asyncio.to_thread(economy.separate, wav)
    audio = economy.mono_wav(speech.mean(axis=1)*.7 + bed.mean(axis=1)*.42)
    path = src.with_name("requests.sqlite3")
    journal = checkpoints.Journal(path, "cinema-v1")
    async with economy.client() as session:
        lines = await economy.analyze(session, gemini_key, audio, "hy", round(len(speech)*1000/RATE),
                                      stage=stage, journal=journal, speech=speech, cinema=True)
    lines = economy.align_lines(lines, speech)
    refs = cinema_voice.references(lines, speech, bed)
    windows = tuple(economy.speech_windows(speech[slice(*line.bounds)]) for line in lines)
    vocals = economy.vocal_intervals(speech)
    await stage(.4, "Մաքրում եմ ֆոնային ձայնը")
    backing = await asyncio.to_thread(economy.prepare_bed, bed, speech, lines, vocals)
    plan = economy.Plan(lines, "hy", refs, backing, MODEL, "cinema-v1", windows, vocals, True)
    return Scene(src, plan, inputs_for(lines), journal)


def mix(scene):
    plan = scene.plan
    track = np.zeros_like(plan.bed)
    long_lines = []
    with TemporaryDirectory(dir=scene.src.parent) as tmp:
        for i, line in enumerate(plan.lines):
            a, b = line.bounds
            pcm = np.repeat(scene.voices[i][:, None], 2, axis=1)
            try:
                fitted = economy.fit_pcm(pcm, Path(tmp), i, b-a, plan.windows[i],
                                         len(line.translation.split()), line.tone,
                                         economy.extra_room(plan, i),
                                         max_tempo=1.13 if line.compact else 1.2)
            except economy.TightSlot:
                long_lines.append(i)
                continue
            if a+len(fitted) > len(track) or not np.isfinite(fitted).all():
                raise MediaError(cinema_voice.BAD_TAKE)
            track[a:a+len(fitted)] += fitted
    if long_lines:
        scene.shorten(long_lines)
    return economy.finish_mix(scene.src, plan, track)


async def render(scene, key, stage):
    indices = [i for i in range(len(scene.inputs)) if i not in scene.voices]
    takes = []
    async with economy.client() as session:
        for group in batches([scene.inputs[i] for i in indices]):
            await stage(.5 + .18*len(takes)/len(indices), "Ձայնավորում եմ հայերեն")
            data = await dialogue(session, key, group, scene.journal)
            takes.extend(await asyncio.to_thread(decode, data, group, scene.src.parent))
    await stage(.7, "Հարմարեցնում եմ խոսողների ձայները")

    def convert():
        lines = [scene.plan.lines[i] for i in indices]
        refs = {x.speaker: scene.plan.references[x.speaker] for x in lines}
        return cinema_voice.Converter().transfer(lines, refs, takes)

    voices = await asyncio.to_thread(convert)
    scene.voices.update(zip(indices, voices, strict=True))
    await stage(.89, "Համաժամացնում եմ խոսքը")
    return await asyncio.to_thread(mix, scene)

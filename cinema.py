"""Private English-to-Armenian preview. No Fish requests or storefront billing."""
import asyncio
import base64
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import math
import os
import shutil
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import checkpoints
import cinema_voice
import economy
import longform
from media import MAX_BYTES, MAX_SECONDS, MediaError, extract, ffmpeg, source_args
from stems import RATE, read_pcm, save_pcm

ENDPOINT = "https://api.elevenlabs.io/v1/text-to-dialogue/with-timestamps"
MODEL = "eleven_v4"
# Default performance voices only. Each local target is derived from that speaker's own track.
VOICES = {
    "low": ("8dEUmyPMdDdK91vboYih", "6WwXjDDEMyNmFG95zycZ"),
    "mid_low": ("gOupLcAkjEnguROwi4oS", "7QN34D2r3hCNwbOYIeK0"),
    "mid_high": ("OZ0L6eISlOejga3XjDFt", "QtY3JBOUKEB5xzrRfOKc"),
    "high": ("g7LVvkPWALzPxOQbF6OE", "WQP7cQUF5aAS6Axh5yaa"),
}
STANDARD_VOICES = {
    "low": ("nPczCjzI2devNBz1zQrb", "pNInz6obpgDQGcFmaJgB"),
    "mid_low": ("CwhRBWXzGAHq8TQ4Fs17", "JBFqnCBsd6RMkjVDRZzb"),
    "mid_high": ("pFZP5JQG7iQjIQuC4Bku", "EXAVITQu4vr4xnSDxMaL"),
    "high": ("FGY2WhTYpPnrIDTdsKH5", "cgSgspJ2msm6clMCkdW9"),
}
BAD_DIALOGUE = "ElevenLabs-ի ձայնը կամ տողերի ժամանակները թերի են։ Նոր հարցում չեմ ուղարկի։"


def voice_choices(lines):
    """Rank compatible voices by timbre first, then pitch within that family."""
    pool_by_pitch = STANDARD_VOICES if os.getenv("CINEMA_STANDARD_VOICES") == "1" else VOICES
    votes = defaultdict(Counter)
    families = defaultdict(Counter)
    for line in lines:
        weight = min(line.end-line.start, 3000)
        votes[line.speaker][line.register] += weight
        if line.voice_family != "uncertain":
            families[line.speaker][line.voice_family] += weight
    choices = {}
    for speaker, registers in votes.items():
        pitch = registers.most_common(1)[0][0]
        if pitch not in VOICES:
            raise MediaError("Չհաջողվեց որոշել խոսողի ձայնը։")
        if len(families[speaker]) > 1:
            raise MediaError(f"Խոսող {speaker}․ տարբեր տեմբրեր են նշված։ Ձայնավորում չեմ պատվիրել։")
        lower = ("low", "mid_low")
        upper = ("mid_high", "high")
        pair = lower if pitch in lower else upper
        if families[speaker]:
            pair = lower if "masculine" in families[speaker] else upper
        first = 0 if pitch in lower else 1
        if pitch in pair:
            first = pair.index(pitch)
        choices[speaker] = pool_by_pitch[pair[first]] + pool_by_pitch[pair[1-first]]
    return choices


def inputs_for(lines, *, locked=None):
    chosen = dict(locked or {})
    count = Counter(chosen.values())
    for speaker, pool in voice_choices(lines).items():
        if speaker not in chosen:
            chosen[speaker] = min(pool, key=lambda voice: count[voice])
            count[chosen[speaker]] += 1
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
        # The last reported cue can include encoder padding past the decoded
        # MP3. Bound this tolerance to the final cue and retain every sample.
        tolerance = round(RATE*.1) if i == len(inputs)-1 else 0
        if ((spans and a < spans[-1][1]) or b > frames+tolerance
                or not RATE*.09 <= min(b, frames)-a <= RATE*25):
            raise MediaError(BAD_DIALOGUE)
        spans.append((a, min(b, frames)))
    return spans


def early_cuts(track, spans):
    """Recover lagging dialogue timestamps only when the decoded tail contains speech."""
    cuts = list(spans)
    block = RATE // 100
    if not cuts:
        return cuts
    extra = len(track) - cuts[-1][1]
    if not 10*block <= extra <= 120*block or any(a[1] != b[0] for a, b in zip(cuts, cuts[1:])):
        return cuts
    # Don't attach an unrelated trailing sound after a long silence.
    head, stop = economy.active_span(track[cuts[-1][1]:])
    if not stop or head > 8*block:
        return cuts
    cuts[-1] = (cuts[-1][0], len(track))
    # Walk backwards so that the following turn already has a safe right edge.
    for i in range(len(cuts)-1, 0, -1):
        left, cut = cuts[i-1]
        right = cuts[i][1]
        stop = min(cut+extra+35*block, right-9*block)
        count = (stop-cut)//block
        if count < 16 or cut-left < 9*block:
            continue
        # Only cross a quiet boundary if the next internal timestamp has
        # also drifted. A dramatic pause may occur in the middle of a line.
        before = track[cut-6*block:cut].reshape(-1, block)
        if (np.max(np.mean(before**2, axis=1)) < .003**2
                and (i == len(cuts)-1 or right-spans[i][1] < 20*block)):
            continue
        frames = track[cut:cut+count*block].reshape(-1, block)
        silent = np.mean(frames**2, axis=1) < .0007**2
        # Only move forward to a real pause, never into a following word.
        starts = np.flatnonzero(np.convolve(silent.astype(int), np.ones(15), "valid") == 15)
        if not len(starts):
            continue
        split = cut + (int(starts[0])+7)*block
        if split-cut > extra+25*block or not economy.active_span(track[split:right])[1]:
            continue
        cuts[i-1], cuts[i] = (left, split), (split, right)
    return cuts


def dialogue_cuts(track, spans):
    """Keep the next speaker's onset intact when a reported cut lands inside it."""
    cuts = early_cuts(track, spans)
    block = RATE // 100
    for i in range(1, len(cuts)):
        left, cut = cuts[i-1]
        start, right = cuts[i]
        # Only adjust adjoining, validated intervals. Never absorb an unassigned gap.
        if start != cut or right-cut < 5*block or cut-left < 24*block:
            continue
        count = min(32, (cut-left)//block)
        frames = track[cut-count*block:cut+5*block].reshape(-1, block)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        if rms[count-1] < .001 or np.count_nonzero(rms[count:] > .001) < 4:
            continue
        # Require a sustained pause followed by continuous sound across the
        # cut. Do not treat a consonant closure or a quiet ending as a pause.
        silent = rms[:count] < .0007
        ends = np.flatnonzero(silent)
        if not len(ends):
            continue
        onset = int(ends[-1])+1
        if count-onset > 16 or onset < 10 or not silent[onset-10:onset].all():
            continue
        split = cut-(count-onset+4)*block
        if split-left < 9*block or not economy.active_span(track[left:split])[1]:
            continue
        cuts[i-1], cuts[i] = (left, split), (split, right)
    return cuts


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
    for a, b in dialogue_cuts(track, slices(segments, inputs, len(track))):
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
            if str(exc).startswith("ElevenLabs · HTTP 402 "):
                # A payment refusal is safe to offer for manual retry. Never
                # apply the automatic Gemini retry loop to a paid voice call.
                raise checkpoints.Rejected(
                    "ElevenLabs · HTTP 402 · Ստուգիր բանալու կրեդիտների սահմանը և հաշվի մնացորդը։ "
                    "10 րոպեի ընթացքում կարող ես շարունակել նույն տեղից։") from exc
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
    targets: dict = field(default_factory=dict, repr=False)
    performances: tuple = field(default=(), repr=False)
    weak_speakers: tuple = ()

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
        for i in indices:
            self.inputs[i] = dict(self.inputs[i], text=lines[i].spoken)
        text = "\n".join(f"{i+1} · {lines[i].translation}" for i in indices)
        size = sum(len(self.inputs[i]["text"]) for i in indices)
        raise RetakeNeeded(f"Խոսքը երկար է։ Միայն այս տողերի համար կա կարճ տարբերակ։\n"
                           f"{text}\n\nEleven v4 · ևս {size} նիշ։ Մյուս ձայները պահված են։")

    def preview(self):
        script = "\n".join(f"{x.speaker} · {x.translation}" for x in self.plan.lines)[:3000]
        total = sum(len(item["text"]) for item in self.inputs)
        notice = ""
        if self.weak_speakers:
            ids = ", ".join(map(str, self.weak_speakers))
            notice = f"\nԹույլ նմուշով խոսողների համար կօգտագործեմ հիմնական ձայնը՝ {ids}։"
        return (f"{script}\n\n🎙 Eleven v4 · {total} նիշ · {len(list(batches(self.inputs)))} հարցում։ "
                "Կծախսվեն քո ElevenLabs-ի կրեդիտները։ Կուղարկվի միայն հայերեն տեքստը՝ ձայնի նշումներով։ "
                f"Ձայնի նմանակումը կկատարի բոտը։{notice}")


async def prepare(src, gemini_key, stage, *, sections=None):
    await asyncio.to_thread(cinema_voice.verify)
    duration = await asyncio.to_thread(longform.probe, src)
    if src.stat().st_size > MAX_BYTES or duration > MAX_SECONDS*1000:
        return await prepare_movie(src, gemini_key, duration, stage, sections=sections)
    wav = src.with_name("speech.wav")
    if not wav.is_file():
        wav, _ = await asyncio.to_thread(extract, src)
    return await prepare_scene(src, wav, gemini_key, stage)


async def prepare_scene(src, wav, gemini_key, stage, *, context=()):
    await stage(.05, "Առանձնացնում եմ խոսքը")
    path = src.with_name("requests.sqlite3")
    resume = path.is_file()
    if (wav.with_name("dialogue.wav").is_file() and wav.with_name("background.wav").is_file()):
        speech = await asyncio.to_thread(read_pcm, wav.with_name("dialogue.wav"))
        bed = await asyncio.to_thread(read_pcm, wav.with_name("background.wav"))
    else:
        speech, bed = await asyncio.to_thread(economy.separate, wav)
    audio = economy.mono_wav(speech.mean(axis=1)*.7 + bed.mean(axis=1)*.42)
    journal = checkpoints.Journal(path, "cinema-v1", resume=resume)
    async with economy.client() as session:
        try:
            lines = await economy.analyze(session, gemini_key, audio, "hy", round(len(speech)*1000/RATE),
                                          stage=stage, journal=journal, speech=speech, cinema=True,
                                          context=context)
        except economy.InvalidClock:
            # The caller will explicitly ask before requesting a replacement.
            # The failed transcript never reached translation or synthesis.
            path.replace(path.with_suffix(".invalid"))
            raise
        except economy.NoSpeech:
            if src == wav:
                clean = await asyncio.to_thread(economy.prepare_bed, bed, speech, (),
                                                economy.vocal_intervals(speech))
                await asyncio.to_thread(save_pcm, wav, clean)
            raise
    lines = economy.align_lines(lines, speech)
    inputs = inputs_for(lines)
    refs = await asyncio.to_thread(cinema_voice.references, lines, speech, bed)
    windows = tuple(economy.speech_windows(speech[slice(*line.bounds)]) for line in lines)
    vocals = economy.vocal_intervals(speech)
    await stage(.4, "Մաքրում եմ ֆոնային ձայնը")
    backing = await asyncio.to_thread(economy.prepare_bed, bed, speech, lines, vocals)
    plan = economy.Plan(lines, "hy", refs, backing, MODEL, "cinema-v1", windows, vocals, True)
    performances = await asyncio.to_thread(cinema_voice.performances, lines, speech)
    weak = tuple(k for k, ref in refs.items() if cinema_voice.weak_reference(ref))
    return Scene(src, plan, inputs, journal, performances=performances, weak_speakers=weak)


def preview_fit(plan, i, pcm, folder, *, occupied=0):
    """Borrow nearby pauses for a full spoken line without clipping its last word."""
    line = plan.lines[i]
    a, b = line.bounds
    # Only borrow empty space. A preceding cue may already have used this pause.
    earlier = [x.bounds[1] for x in plan.lines[:i]]
    later = [x.bounds[0] for x in plan.lines[i+1:]]
    left = max(0, a-round(.25*RATE), min(a, max([occupied, *earlier])))
    right = min(len(plan.bed), b+round(.9*RATE), max(b, min(later, default=len(plan.bed))))
    need = min(len(pcm), max(b-a, round(len(pcm)/1.15)))
    start = max(left, min(a, right-need))
    room = right-start
    audio = economy.fit_pcm(pcm, folder, i, room, (), len(line.translation.split()), line.tone,
                            max_tempo=1.22)
    return start, audio


def mix(scene):
    plan = scene.plan
    track = np.zeros_like(plan.bed)
    long_lines = []
    occupied = 0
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
                if os.getenv("CINEMA_PREVIEW_FIT") != "1":
                    long_lines.append(i)
                    continue
                try:
                    a, fitted = preview_fit(plan, i, pcm, Path(tmp), occupied=occupied)
                except economy.TightSlot:
                    long_lines.append(i)
                    continue
            if a+len(fitted) > len(track) or not np.isfinite(fitted).all():
                raise MediaError(cinema_voice.BAD_TAKE)
            if scene.performances:
                cinema_voice.apply_delivery(fitted, line, scene.performances[i])
            track[a:a+len(fitted)] += fitted
            occupied = max(occupied, a+len(fitted))
    if long_lines:
        scene.shorten(long_lines)
    if scene.src.suffix == ".wav":
        return economy.mix_voice(scene.src, plan, track)
    return economy.finish_mix(scene.src, plan, track)


async def render(scene, key, stage):
    if isinstance(scene, Movie):
        return await render_movie(scene, key, stage)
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
        voices = cinema_voice.Converter().transfer(lines, refs, takes, scene.targets)
        if scene.performances:
            voices = [cinema_voice.tune_pitch(v, scene.performances[i].hz)
                      for i, v in zip(indices, voices, strict=True)]
        return voices

    voices = await asyncio.to_thread(convert)
    scene.voices.update(zip(indices, voices, strict=True))
    await stage(.89, "Համաժամացնում եմ խոսքը")
    return await asyncio.to_thread(mix, scene)


@dataclass
class Movie:
    src: Path
    duration: int
    sections: list = field(default_factory=list)
    local: bool = False

    def preview(self):
        scenes = [s for _, _, s in self.sections if isinstance(s, Scene)]
        total = sum(len(i["text"]) for s in scenes for i in s.inputs)
        calls = sum(len(list(batches(s.inputs))) for s in scenes)
        text = "\n".join(x.translation for s in scenes for x in s.plan.lines)
        sample = text if len(text) <= 2700 else text[:2650] + "…\n(հատված)"
        notice = ("\nՈրոշ խոսողների նմուշները թույլ են։ Նրանց համար կօգտագործեմ հիմնական ձայնը։"
                  if any(s.weak_speakers for s in scenes) else "")
        return (f"{sample}{notice}\n\n🎙 Eleven v4 · {total} նիշ · {calls} հարցում։ "
                "Հաստատելով՝ թույլ ես տալիս ամբողջ տեսանյութի հայերեն տողերն ուղարկել "
                "ElevenLabs և ծախսել քո կրեդիտները։")


def offload(scene):
    """Store the large arrays separately. The in-memory review keeps only dialogue and timing."""
    plan = scene.plan
    np.savez(scene.src.with_suffix(".npz"), bed=plan.bed,
             **{str(k): v for k, v in plan.references.items()})
    scene.plan = replace(plan, bed=None, references={})


def restore(scene):
    with np.load(scene.src.with_suffix(".npz"), allow_pickle=False) as arrays:
        refs = {int(k): arrays[k] for k in arrays.files if k != "bed"}
        scene.plan = replace(scene.plan, bed=arrays["bed"], references=refs)


@dataclass
class _Actor:
    vector: np.ndarray
    voice: str
    target: np.ndarray
    samples: int
    appearances: list


def cast_movie(sections):
    """Only link a returning voice on a clear, compatible acoustic match.

    Speaker numbers are local to each section. Keep just one vector per actor
    in this job, and never match two speakers in one scene to the same actor.
    """
    scenes = [item for _, _, item in sections if isinstance(item, Scene)]
    if len(scenes) < 2:
        return
    bank = []
    encoder = None
    for scene in scenes:
        choices = voice_choices(scene.plan.lines)
        scene.targets.clear()
        lengths = {}
        with np.load(scene.src.with_suffix(".npz"), allow_pickle=False) as arrays:
            for speaker in choices:
                ref = arrays[str(speaker)]
                if speaker in scene.weak_speakers or len(ref) < RATE or cinema_voice.weak_reference(ref):
                    continue
                if encoder is None:
                    encoder = cinema_voice.Encoder()
                scene.targets[speaker] = encoder.encode(ref)
                lengths[speaker] = len(ref)
        vectors, matches = {}, []
        for speaker, target in scene.targets.items():
            vector = target.flatten()
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm < 1e-6:
                raise MediaError(cinema_voice.BAD_TAKE)
            vectors[speaker] = vector = vector/norm
        for speaker, vector in vectors.items():
            scores = sorted(((float(vector @ actor.vector), j) for j, actor in enumerate(bank)
                             if actor.voice in choices[speaker]), reverse=True)
            if not scores or (len(scores) > 1 and scores[0][0]-scores[1][0] < .08):
                continue
            score, j = scores[0]
            actor = bank[j]
            # Check both directions. Even a good match is ambiguous when two
            # actors in this clip sound equally close to the returning voice.
            runner_up = max((float(v @ actor.vector) for k, v in vectors.items()
                             if k != speaker and actor.voice in choices[k]), default=-1.)
            long_pair = min(lengths[speaker], actor.samples) >= 2*RATE
            threshold = .70 if long_pair and actor.voice in choices[speaker][:2] else .75
            if score >= threshold and score-runner_up >= .06:
                matches.append((score, speaker, j))
        locked, used = {}, set()
        for _, speaker, j in sorted(matches, reverse=True):
            actor = bank[j]
            if j not in used and actor.voice not in locked.values():
                used.add(j)
                locked[speaker] = actor.voice
                actor.appearances.append((scene, speaker))
                if lengths[speaker] > actor.samples:
                    actor.target, actor.samples = scene.targets[speaker], lengths[speaker]
        scene.inputs = inputs_for(scene.plan.lines, locked=locked)
        chosen = {x.speaker: item["voice_id"] for x, item in zip(scene.plan.lines, scene.inputs)}
        for speaker, vector in vectors.items():
            if speaker not in locked:
                bank.append(_Actor(vector, chosen[speaker], scene.targets[speaker], lengths[speaker],
                                   [(scene, speaker)]))
    # Use the longest clean reference across matches, including earlier scenes.
    # Keep the first fingerprint for matching to avoid drift via a chain of actors.
    for actor in bank:
        for scene, speaker in actor.appearances:
            scene.targets[speaker] = actor.target


def prefetch(src, offset, length):
    """Only local audio work, never a speculative provider request."""
    target = src.parent / f"section-{offset}"
    if target.exists() or shutil.disk_usage(src.parent).free < 1_500_000_000:
        return
    with TemporaryDirectory(dir=src.parent) as temp:
        wav = Path(temp)/"audio.wav"
        if not longform.cut(src, wav, offset, length):
            return
        economy.separate(wav)
        target.mkdir()
        for name in ("dialogue.wav", "background.wav", "audio.wav"):
            (wav.parent/name).replace(target/name)


def previous_dialogue(sections):
    """Only the immediate preceding clip of this movie can supply dialogue."""
    if not sections:
        return ()
    _, duration, previous = sections[-1]
    if not isinstance(previous, Scene) or not getattr(previous, "plan", None):
        return ()
    return tuple(dict(original=line.original, translation=line.translation)
                 for line in previous.plan.lines[-4:] if duration-line.end <= 12000)


async def prepare_movie(src, gemini_key, duration, stage, *, sections=None):
    movie = Movie(src, duration, sections if sections is not None else [])
    spans = list(longform.spans(duration, longform.ANALYSIS_MS))
    enabled = os.getenv("VOX_PREFETCH", os.getenv("VOX_SUPERVISED", "0")) == "1"
    for index, (offset, length) in enumerate(spans):
        if index < len(movie.sections):
            continue
        if shutil.disk_usage(src.parent).free < 1_000_000_000:
            raise MediaError("Սերվերի սկավառակի վրա տեղը բավարար չէ։")
        folder = src.parent / f"section-{offset}"
        folder.mkdir(exist_ok=True)
        wav = folder / "audio.wav"
        ahead = None

        async def phase(progress, label):
            nonlocal ahead
            if enabled and ahead is None and progress >= .12 and index + 1 < len(spans):
                ahead = asyncio.create_task(asyncio.to_thread(prefetch, src, *spans[index+1]))
            await stage(.03 + .41*(offset+length*progress/.4)/duration, label)

        item = wav
        if wav.is_file() or await asyncio.to_thread(longform.cut, src, wav, offset, length):
            try:
                item = await prepare_scene(wav, wav, gemini_key, phase,
                                           context=previous_dialogue(movie.sections))
            except economy.NoSpeech:
                pass
            else:
                await asyncio.to_thread(offload, item)
                wav.unlink()
            finally:
                if ahead is not None:
                    drain = asyncio.gather(ahead, return_exceptions=True)
                    try:
                        await asyncio.shield(drain)
                    except asyncio.CancelledError:
                        await drain
                        raise
            for name in ("background.wav", "dialogue.wav"):
                (folder / name).unlink(missing_ok=True)
        movie.sections.append((offset, length, item))
    if not any(isinstance(s, Scene) for _, _, s in movie.sections):
        raise economy.NoSpeech("Հստակ խոսք չգտա։")
    await asyncio.to_thread(cast_movie, movie.sections)
    return movie


def assemble(movie):
    """Keep the video bitstream when a single local upload fits. Bound cloud deliveries."""
    folder = movie.src.parent
    if movie.local:
        out = folder / "Cinema-hy.mp4"
        with TemporaryDirectory(dir=folder) as tmp:
            audio = Path(tmp) / "audio.wav"
            with wave.open(str(audio), "wb") as fp:
                fp.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                for start, size, wav in movie.sections:
                    longform.append_pcm(fp, wav, start, size)
            ffmpeg(*source_args(movie.src), "-f", "wav", "-i", audio, "-map", "0:V:0", "-map", "1:a:0",
                   "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy", "-c:a", "aac",
                   "-b:a", "128k", "-t", movie.duration/1000, "-movflags", "+faststart", out, timeout=2400)
        if 100 < out.stat().st_size <= longform.MAX_SOURCE:
            return [out]
        out.unlink()
    outputs = []
    for i in range(0, len(movie.sections), 5):
        group = movie.sections[i:i+5]
        dest = folder / f"Cinema-hy-{len(outputs)+1:02d}.mp4"
        with TemporaryDirectory(dir=folder) as tmp:
            audio = Path(tmp) / "audio.wav"
            with wave.open(str(audio), "wb") as fp:
                fp.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                for start, size, wav in group:
                    longform.append_pcm(fp, wav, start, size)
            longform.encode_part(movie.src, audio, dest, group[0][0], sum(x[1] for x in group))
        outputs.append(dest)
    return outputs


async def render_movie(movie, key, stage):
    for index, (offset, length, item) in enumerate(movie.sections):
        if not isinstance(item, Scene):
            continue

        async def phase(progress, label):
            await stage(.46 + .46*(offset + length*(progress-.5)/.4)/movie.duration, label)

        await asyncio.to_thread(restore, item)
        try:
            wav = await render(item, key, phase)
        finally:
            item.plan = replace(item.plan, bed=None, references={})
        # Subsequent approvals and retries skip every completed section.
        movie.sections[index] = (offset, length, wav)
        item.voices.clear()
        item.src.with_suffix(".npz").unlink()
    await stage(.94, "Միացնում եմ հատվածները")
    return await asyncio.to_thread(assemble, movie)

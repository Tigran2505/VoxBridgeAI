"""Timed Gemini translation and Fish voice rendering for an approved clip."""
import asyncio
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_UP
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

import aiohttp
import msgpack
import numpy as np

import checkpoints
import gemini
import eco_config
import eco_model
from media import MAX_SECONDS, SHORT_SECONDS, MediaError, ffmpeg, render
from stems import RATE, read_pcm, save_pcm

FISH = "https://api.fish.audio/v1/tts"
MAX_TEXT = 4000
MAX_LINES = gemini.MAX_LINES
LANG = {"ru":"Russian", "en":"English", "it":"Italian", "hy":"Armenian", "es":"Spanish", "tr":"Turkish"}
TONES = gemini.TONES
MIN_TURN_MS = 250
MAX_TURN_MS = 16_000
MAX_OVERLAP_MS = 150
END_TOLERANCE_MS = 500
NO_SAMPLE = "Առանձին ձայնի նմուշը շատ կարճ է։ Ընտրիր հատված, որտեղ ամեն մեկը մի քանի վայրկյան առանձին է խոսում։"


@dataclass(frozen=True)
class Line:
    speaker: int
    start: int
    end: int
    original: str
    translation: str
    tone: str

    @property
    def spoken(self):
        return ("" if self.tone == "neutral" else f"[{self.tone}] ") + self.translation

    @property
    def bounds(self):
        return round(self.start * RATE / 1000), round(self.end * RATE / 1000)


@dataclass(frozen=True)
class Plan:
    lines: tuple[Line, ...]
    language: str
    references: dict = field(repr=False)
    bed: np.ndarray = field(repr=False)
    model: str
    version: str = field(repr=False)

    @property
    def byte_count(self):
        return sum(len(x.spoken.encode()) for x in self.lines)

    @property
    def cost(self):
        if self.model == eco_config.FREE:
            return Decimal(0)
        return (Decimal(self.byte_count)*15/1000000).quantize(Decimal(".0001"), rounding=ROUND_UP)

    def preview(self):
        sample = "\n".join(f"{x.start/1000:g}–{x.end/1000:g} վրկ · #{x.speaker}  {x.translation[:110]}"
                           for x in self.lines[:5])
        return (f"🎙 {len(self.references)} խոսող · {len(self.lines)} արտահայտություն\n{sample}\n\n"
                f"Fish Audio · {self.model} · {self.byte_count} բայթ · ≈ {self.cost} USD\n"
                "Գինը վերաբերում է միայն Fish-ին։\n"
                "Հաստատելով թույլ ես տալիս Fish Audio-ին ուղարկել խոսողների ձայնի նմուշները, "
                "դրանց բառերն ու թարգմանությունը՝ ձայները նմանակելու համար։ Մեկ փորձն արդեն հաշվվել է։")


def timing_error(index, reason):
    # Never include the transcript or a raw model response in a user-facing message.
    return MediaError(f"Gemini · տող {index} · {reason} Փորձիր ավելի կարճ հատված։")


def milliseconds(value, index):
    """Accept numeric milliseconds, never guess seconds or a different timebase."""
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,3})?", value.strip()):
        value = float(value)
    if type(value) not in (int, float) or not 0 <= value <= MAX_SECONDS * 1000 + END_TOLERANCE_MS:
        raise timing_error(index, "Ժամանակը նշված չէ վավեր միլիվայրկյաններով։")
    return round(value)


def normalize_timeline(rows, duration_ms):
    """Repair small boundary errors locally; never drop a turn or merge two voices."""
    rows.sort(key=lambda pair: pair[1].start)
    previous = {}
    for pos, (index, line) in enumerate(rows):
        prior = previous.get(line.speaker)
        if prior is not None:
            old_index, old = rows[prior]
            overlap = old.end - line.start
            if overlap > 0:
                if (overlap > MAX_OVERLAP_MS or line.start == old.start or line.end <= old.end
                        or line.end - old.start < 2 * MIN_TURN_MS):
                    raise timing_error(index, "Նույն խոսողի տողերը չափազանց շատ են համընկնում։")
                # Move only within their shared interval, even if one turn is short.
                earliest, latest = old.start + MIN_TURN_MS, line.end - MIN_TURN_MS
                midpoint = line.start + overlap // 2
                boundary = min(old.end, max(line.start, min(latest, max(earliest, midpoint))))
                rows[prior] = old_index, replace(old, end=boundary)
                rows[pos] = index, replace(line, start=boundary)
        previous[line.speaker] = pos

    # A short interjection can borrow at most 150 ms of unassigned silence.
    for pos, (index, line) in enumerate(rows):
        missing = MIN_TURN_MS - (line.end - line.start)
        if missing <= 0:
            continue
        others = [other for i, other in rows if i != index]
        left = max((other.end for other in others if other.start < line.end), default=0)
        right = min((other.start for other in others if other.end > line.start), default=duration_ms)
        extra = min(missing, max(0, right - line.end))
        start = line.start - (missing - extra)
        if start < left:
            raise timing_error(index, "Արտահայտությունը չափազանց կարճ է ձայնավորելու համար։")
        rows[pos] = index, replace(line, start=start, end=line.end + extra)
    return tuple(sorted((line for _, line in rows), key=lambda line: line.start))


class NoSpeech(MediaError):
    """An explicitly empty turn list is valid in part of a longer recording."""


def parse_lines(data, duration_ms):
    if not isinstance(data, list):
        raise MediaError("Gemini-ի պատասխանի ձևաչափը սխալ է։")
    if not data:
        raise NoSpeech("Հստակ խոսք չգտա։ Ընտրիր խոսակցությամբ տեսանյութ։")
    if len(data) > MAX_LINES:
        raise MediaError("Չափից շատ երկխոսություն կա։ Ուղարկիր ավելի կարճ հատված։")
    rows = []
    for index, row in enumerate(data, 1):
        if not isinstance(row, dict):
            raise timing_error(index, "Տողի կառուցվածքը սխալ է։")
        sp = row.get("speaker")
        if type(sp) is not int or not 1 <= sp <= gemini.MAX_SPEAKERS:
            raise timing_error(index, "Խոսողի համարը պետք է լինի 1-ից 8։")
        a, b = (milliseconds(row.get(k), index) for k in ("start_ms", "end_ms"))
        if a >= duration_ms or b > duration_ms + END_TOLERANCE_MS:
            raise timing_error(index, "Նշված ժամանակը հոլովակի սահմաններից դուրս է։")
        b = min(b, duration_ms)
        if not 100 <= b - a <= MAX_TURN_MS:
            raise timing_error(index, "Տողի սկիզբը կամ տևողությունը սխալ է։")
        src, dst, tone = (row.get(k) for k in ("original", "translation", "tone"))
        if (not all(isinstance(x, str) and 0 < len(x) <= 480 and any(c.isalnum() for c in x)
                    for x in (src, dst)) or tone not in TONES or any(c in dst for c in "<>[]|")):
            raise MediaError("Թարգմանված տողերը ստուգումը չանցան։ Fish-ին ոչինչ չի ուղարկվել։")
        rows.append((index, Line(sp, a, b, src.strip(), dst.strip(), tone)))
    lines = normalize_timeline(rows, duration_ms)
    if sum(len(x.spoken.encode()) for x in lines) > MAX_TEXT:
        raise MediaError("Տեքստը գերազանցեց Economy-ի ծախսի սահմանը։ Ուղարկիր կարճ հատված։")
    return lines


async def request(client, endpoint, provider, cap, *, journal=None, step="", **options):
    async def send():
        return await post(client, endpoint, provider, cap, **options)

    payload = (options["data"] if "data" in options else
               json.dumps(options["json"], separators=(",", ":")).encode())
    for attempt in range(3):
        try:
            return await checkpoints.once(journal, step, payload, send)
        except checkpoints.Rejected:
            if attempt == 2:
                raise
            await asyncio.sleep((3, 12)[attempt])


async def post(client, endpoint, provider, cap, **options):
    try:
        async with client.post(endpoint, allow_redirects=False, **options) as response:
            if response.status == 503 and provider == "Gemini" and endpoint in gemini.MODELS:
                # Only retry an explicit Gemini refusal. Timeouts and Fish writes stay ambiguous.
                raise checkpoints.Rejected("Gemini · HTTP 503 · Ծառայությունը ժամանակավորապես անհասանելի է։ "
                                           "Փորձիր մի փոքր ուշ։")
            if response.status == 429:
                raise checkpoints.Rejected(f"{provider} · Հարցումների սահմանը լրացել է։")
            if response.status != 200:
                note = {400: "Ստուգիր մոդելը և ձևաչափը։", 401: "Ստուգիր բանալին։",
                        402: "Ստուգիր մնացորդը։", 403: "Ստուգիր հասանելիությունն ու բանալին։"
                        }.get(response.status, "Հարցումը չհաջողվեց։")
                raise checkpoints.Uncertain(f"{provider} · HTTP {response.status} · {note}")
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(data) + len(chunk) > cap:
                    raise checkpoints.Uncertain(f"{provider} · պատասխանը չափից մեծ է։")
                data.extend(chunk)
            return bytes(data)
    except aiohttp.ClientConnectorError as err:
        raise checkpoints.Rejected(f"{provider} · Չհաջողվեց կապ հաստատել։") from err
    except (TimeoutError, aiohttp.ClientError) as err:
        raise checkpoints.Uncertain(f"{provider} · կապի սխալ։ Ստուգիր հաշիվը նոր հարցումից առաջ։") from err


async def analyze(client, key, audio, language, duration_ms, *, journal=None, prefix="", stage=None):
    async def call(url, body):
        if stage:
            fraction, label = {gemini.TRANSCRIBE: (.12, "Ճանաչում եմ խոսքը"),
                               gemini.TRANSLATE: (.24, "Թարգմանում եմ"),
                               gemini.REVIEW: (.32, "Ստուգում եմ թարգմանությունը")}[url]
            await stage(fraction, label)
        return await request(client, url, "Gemini", 1_000_000, headers={"x-goog-api-key": key},
                             journal=journal, step=prefix + "/" + url.split("/")[-1], json=body)

    raw = await call(gemini.TRANSCRIBE, gemini.transcription(audio))
    rows = gemini.turns(raw, duration_ms)
    # Validate the clock before spending anything on translation. Temporary
    # placeholders never enter a provider payload or Fish's actual text budget.
    clock = parse_lines([dict(row, translation="x", tone="neutral") for row in rows], duration_ms)
    translated = await gemini.translate(call, clock, LANG[language], audio)
    return parse_lines(translated, duration_ms)


def fish_body(plan, line):
    payload = {"text": line.spoken, "format": "wav", "sample_rate": RATE, "normalize": False}
    reference = plan.references[line.speaker]
    if reference is not None:
        payload["references"] = [reference]
    return msgpack.packb(payload, use_bin_type=True)


async def say(client, keys, plan, line, *, journal=None, step=""):
    raw = await request(client, FISH, "Fish Audio", 9000000,
                        headers={"Authorization": "Bearer " + keys.fish,
                                 "Content-Type": "application/msgpack", "model": plan.model},
                        data=fish_body(plan, line), journal=journal, step=step)
    if not raw.startswith(b"RIFF") or raw[8:12] != b"WAVE":
        raise MediaError("Fish Audio-ն WAV ձայն չվերադարձրեց։")
    return raw


def mono_wav(samples):
    f = io.BytesIO()
    with wave.open(f, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return f.getvalue()


def references(lines, speech, *, allow_narrator=False):
    """Exclude overlapping turns so the reference belongs to just one speaker."""
    voices = {}
    for speaker in sorted({line.speaker for line in lines}):
        clean = [x for x in lines if x.speaker == speaker and not any(
            y.speaker != speaker and x.start < y.end and y.start < x.end for y in lines)]
        samples, words, n = [], [], 0
        for line in sorted(clean, key=lambda x: x.start - x.end):
            a, b = line.bounds
            audio = speech[a:b].mean(axis=1)
            if len(audio) < RATE * .4 or np.mean(audio**2) < .000001:
                continue
            if n and n + len(audio) > 16 * RATE:
                continue
            samples.extend([audio, np.zeros(RATE // 10, dtype=np.float32)])
            words.append(line.original)
            n += len(audio)
            if n >= 10 * RATE:
                break
        if n < 2 * RATE:
            if allow_narrator:
                # Never substitute another speaker's sample or clone overlapping speech.
                voices[speaker] = None
                continue
            raise MediaError(NO_SAMPLE)
        mono = np.concatenate(samples)
        mono *= min(8, .90 / max(.001, float(np.max(np.abs(mono)))))
        voices[speaker] = {"audio": mono_wav(mono), "text": " ".join(words)}
    return voices


def separate(wav):
    if not eco_model.installed():
        raise MediaError("Բացիր ECONOMY.cmd և տեղադրիր ֆոնի առանձնացման մոդելը։")
    try:
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("stems.py")), str(wav)],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=900, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return read_pcm(wav.with_name("dialogue.wav")), read_pcm(wav.with_name("background.wav"))
    except (subprocess.SubprocessError, OSError, wave.Error) as err:
        raise MediaError("Խոսքը ֆոնից բաժանել չստացվեց։ Փորձիր ավելի կարճ հատված։") from err


def client():
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300, sock_connect=15),
                                 trust_env=False, cookie_jar=aiohttp.DummyCookieJar())


def separated_tracks(wav, journal, prefix):
    if journal is None:
        return separate(wav)
    name = prefix + "/tracks"
    saved = journal.get(name)
    if saved is not None:
        # Restore the exact float32 samples, including the Fish reference audio.
        # Re-running the separator can produce slightly different samples.
        speech, bed = np.frombuffer(saved, dtype="<f4").reshape(2, -1, 2)
        return speech, bed
    speech, bed = separate(wav)
    journal.publish(name, speech.astype("<f4", copy=False).tobytes() + bed.astype("<f4", copy=False).tobytes())
    return speech, bed


async def plan_audio(wav, language, keys, before_request, *, allow_narrator=False, journal=None, prefix="", stage=None):
    speech, bed = await asyncio.to_thread(separated_tracks, wav, journal, prefix)
    if np.mean(speech**2) < .000001:
        raise NoSpeech("Խոսքը չափազանց թույլ է։ Փորձիր ավելի հստակ ձայնով հատված։")
    audio = mono_wav(speech.mean(axis=1))
    async with client() as session:
        await before_request()
        lines = await analyze(session, keys.gemini, audio, language, round(len(speech)*1000/RATE),
                              journal=journal, prefix=prefix, stage=stage)
    refs = references(lines, speech, allow_narrator=allow_narrator)
    return Plan(lines, language, refs, bed, keys.model, keys.version())


def fit(raw, folder, index, samples, spare=0):
    """Trim quiet edges, change tempo without changing pitch, then fade edges."""
    source = folder / f"voice-{index}.wav"
    decoded = folder / f"decoded-{index}.wav"
    source.write_bytes(raw)
    ffmpeg("-protocol_whitelist", "file", "-f", "wav", "-i", source,
           "-map", "0:a:0", "-t", 36, "-ar", RATE, "-ac", 2, "-c:a", "pcm_s16le", decoded)
    voice = read_pcm(decoded)
    active = np.flatnonzero(np.abs(voice).max(axis=1) > .005)
    if not len(active):
        raise MediaError("Ձայնային տողը դատարկ էր։")
    voice = voice[max(0, active[0]-500):active[-1]+1200]
    # Use a little unoccupied time before accelerating a short translation.
    samples += min(spare, max(0, len(voice) - samples))
    factor = len(voice)/samples
    if factor > 1.85:
        raise MediaError("Թարգմանությունն այս հատվածի համար չափազանց երկար է։")
    if factor > 1 or factor < .95:
        clean = folder / f"clean-{index}.wav"
        adjusted = folder / f"fit-{index}.wav"
        save_pcm(clean, voice)
        ffmpeg("-protocol_whitelist", "file", "-f", "wav", "-i", clean,
               "-af", f"atempo={max(.86, factor*1.015):.6f}", "-c:a", "pcm_s16le", adjusted)
        voice = read_pcm(adjusted)
    if len(voice) > samples + RATE * .05:
        raise MediaError("Ձայնը չտեղավորվեց նախատեսված ժամանակում։")
    voice = voice[:samples]
    voice *= min(8, .115 / max(.001, float(np.sqrt(np.mean(voice**2)))))
    ramp = np.linspace(0, 1, min(300, len(voice)//2), dtype=np.float32)[:, None]
    if len(ramp):
        voice[:len(ramp)] *= ramp
        voice[-len(ramp):] *= ramp[::-1]
    return voice


def duck_background(plan):
    # Soften separation bleed under dialogue, with continuous attack and release.
    # Overlaps share the same gain reduction rather than ducking twice.
    gain = np.full(len(plan.bed), .87, dtype=np.float32)
    for line in plan.lines:
        a, b = line.bounds
        b = min(b, len(gain))
        n = min(int(RATE * .08), (b-a)//2)
        envelope = np.full(b-a, .45, dtype=np.float32)
        envelope[:n] = np.linspace(.87, .45, n)
        envelope[-n:] = envelope[:n][::-1]
        np.minimum(gain[a:b], envelope, out=gain[a:b])
    return plan.bed * gain[:, None]


def mix_voice(src, plan, tracks):
    mix = duck_background(plan) + tracks
    mix *= .94 / max(.94, float(np.max(np.abs(mix))))
    output = src.with_name("mix.wav")
    save_pcm(output, mix)
    return output


def finish_mix(src, plan, tracks):
    output = mix_voice(src, plan, tracks)
    flac = src.with_name("mix.flac")
    ffmpeg("-i", output, "-c:a", "flac", flac)
    return render(src, flac, plan.language)


async def generate(src, plan, keys, *, pcm_only=False, journal=None, prefix="", stage=None):
    if not keys.ready or keys.version() != plan.version or keys.model != plan.model:
        raise MediaError("Կարգավորումները փոխվել են։ Նորից ստուգիր գինը։")
    tracks = np.zeros_like(plan.bed)
    async with client() as session:
        # Fish renders lines sequentially. This budget is separate from Telegram delivery.
        async with asyncio.timeout(1800 if len(plan.bed) <= SHORT_SECONDS * RATE else 3600):
            for i, line in enumerate(plan.lines):
                if stage:
                    await stage(.38 + .56 * i / len(plan.lines), "Ձայնավորում եմ")
                raw = await say(session, keys, plan, line, journal=journal, step=f"{prefix}/fish-{i}")
                start, end = line.bounds
                end = min(end, len(tracks))
                next_start = plan.lines[i+1].bounds[0] if i+1 < len(plan.lines) else len(tracks)
                spare = max(0, min(next_start-end, len(tracks)-end, RATE//2)) if pcm_only else 0
                if spare and any(prev.bounds[1] > end for prev in plan.lines[:i]):
                    spare = 0
                voice = await asyncio.to_thread(fit, raw, src.parent, i, end-start, spare)
                tracks[start:start+len(voice)] += voice
                print(f"Fish Audio: segment {i + 1}/{len(plan.lines)} ready")
    return await asyncio.to_thread(mix_voice if pcm_only else finish_mix, src, plan, tracks)

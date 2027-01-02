"""Timed Gemini translation and Fish voice rendering for an approved clip."""
import asyncio
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_UP
import io
import json
import os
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
from soundtrack import balance_take, clean_bed, mix_dialogue, trim_long_pauses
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
    register: str = ""
    compact: str = ""
    voice_family: str = "uncertain"
    delivery: str = ""

    @property
    def spoken(self):
        if self.delivery:
            # Only combine reviewed, enumerated instructions. Never put free-form
            # model directions into a speech request.
            if self.delivery not in gemini.DELIVERIES or self.tone not in TONES:
                raise MediaError("Ձայնի ցուցումը սխալ է։")
            emotion = {"neutral": "", "whisper": "", "happy": "joyful",
                       "teasing": "playful", "restrained": "restrained"}.get(self.tone, self.tone)
            style = {"plain": "", "soft": "softly", "whispered": "whispering",
                     "raised": "raised voice", "building": "growing intensity",
                     "fading": "trailing off", "dry": "deadpan"}[self.delivery]
            if self.tone == "whisper":
                style = "whispering"
            tag = ", ".join(x for x in (emotion, style) if x)
            return (f"[{tag}] " if tag else "") + self.translation
        delivery = {"serious": "serious, understated", "warm": "warmly, conversational",
                    "teasing": "gently teasing", "whisper": "soft whisper"}.get(self.tone, self.tone)
        return ("" if self.tone == "neutral" else f"[{delivery}] ") + self.translation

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
    windows: tuple = field(default=(), repr=False)
    vocals: tuple = field(default=(), repr=False)
    separated: bool = False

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


class InvalidClock(MediaError):
    """A completed transcription failed validation before any translation request."""


def cinema_rows(rows, duration_ms, speech):
    """Repair clipped word cues before applying the strict, shared timeline checks."""
    rows = [dict(row, end_ms=min(duration_ms, row["end_ms"])) for row in rows]
    i = 0
    while i < len(rows):
        row = rows[i]
        a, b = row["start_ms"], row["end_ms"]
        if b-a > MAX_TURN_MS and speech is not None:
            # A single final word can include the entire silent tail of the clip.
            first, last = active_span(speech[round(a*RATE/1000):round(b*RATE/1000)])
            if first < last:
                row["end_ms"] = b = min(b, a + round(last*1000/RATE) + 20)
                row["start_ms"] = a = max(a, a + round(first*1000/RATE) - 20)
        if 0 < b-a < MIN_TURN_MS:
            # Never merge across a reply or transfer words to another speaker.
            choices = []
            for j in (i-1, i):
                if not 0 <= j < len(rows)-1:
                    continue
                left, right = rows[j:j+2]
                gap = right["start_ms"] - left["end_ms"]
                if (left["speaker"] == right["speaker"] and 0 <= gap <= 350
                        and right["end_ms"]-left["start_ms"] <= MAX_TURN_MS
                        and len(left["original"])+len(right["original"]) < 480):
                    choices.append((gap, j))
            if choices:
                _, i = min(choices)
                left, right = rows[i:i+2]
                left["original"] += " " + right["original"]
                left["end_ms"] = right["end_ms"]
                del rows[i+1]
                continue
            # Only extend into unused time. Retain all the words and their order.
            before = max((r["end_ms"] for r in rows[:i]), default=0)
            after = rows[i+1]["start_ms"] if i+1 < len(rows) else duration_ms
            end = min(after, a + MIN_TURN_MS)
            if end >= b and end-MIN_TURN_MS >= before:
                row.update(start_ms=end-MIN_TURN_MS, end_ms=end)
        i += 1
    for index, row in enumerate(rows, 1):
        # A collapsed clock (e.g. six countdown numbers in 250 ms) cannot
        # be fixed by speeding up or talking over the next character.
        words = len(re.findall(r"\w+", row["original"]))
        if words >= 3 and (words-1)*115 > row["end_ms"] - row["start_ms"]:
            raise timing_error(index, "Մի քանի բառի համար չափազանց քիչ ժամանակ է նշված։")
    return rows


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
        rows.append((index, Line(sp, a, b, src.strip(), dst.strip(), tone,
                                 row.get("register", ""), row.get("short", ""),
                                 row.get("voice_family", "uncertain"), row.get("delivery", ""))))
    lines = normalize_timeline(rows, duration_ms)
    if sum(len(x.spoken.encode()) for x in lines) > MAX_TEXT:
        raise MediaError("Տեքստը գերազանցեց Economy-ի ծախսի սահմանը։ Ուղարկիր կարճ հատված։")
    return lines


class GeminiUnavailable(checkpoints.Rejected):
    """Only an explicit HTTP 503 can switch reviewers."""


async def request(client, endpoint, provider, cap, *, journal=None, step="", cinema_review=False, **options):
    async def send():
        nonlocal endpoint
        if endpoint == gemini.HELIUM:
            # Cache the decision as well as successful reviews. On resume we must
            # never change the script after an ElevenLabs request has been made.
            for attempt in range(3):
                try:
                    return await post(client, endpoint, provider, cap, **options)
                except GeminiUnavailable:
                    if attempt < 2:
                        await asyncio.sleep((3, 12)[attempt])
                except checkpoints.Rejected:
                    break
            return b"primary-review-only"
        try:
            return await post(client, endpoint, provider, cap, **options)
        except GeminiUnavailable:
            if not cinema_review or endpoint != gemini.REVIEW:
                raise
            # One review checkpoint, distinct from the draft. Keep the exact
            # review audio, prompt and schema even when the primary is down.
            endpoint = gemini.TRANSLATE
            return await post(client, endpoint, provider, cap, **options)

    payload = (options["data"] if "data" in options else
               json.dumps(options["json"], separators=(",", ":")).encode())
    for attempt in range(3):
        try:
            data = await checkpoints.once(journal, step, payload, send)
            if endpoint == gemini.HELIUM and data == b"primary-review-only":
                return None
            return data
        except checkpoints.Rejected:
            if attempt == 2:
                raise
            await asyncio.sleep((3, 12)[attempt])


async def post(client, endpoint, provider, cap, **options):
    try:
        async with client.post(endpoint, allow_redirects=False, **options) as response:
            if response.status == 503 and provider == "Gemini" and endpoint in gemini.MODELS:
                # Only retry an explicit Gemini refusal. Timeouts and Fish writes stay ambiguous.
                raise GeminiUnavailable("Gemini · HTTP 503 · Ծառայությունը ժամանակավորապես անհասանելի է։ "
                                        "Փորձիր մի փոքր ուշ։")
            if response.status == 429:
                raise checkpoints.Rejected(f"{provider} · Հարցումների սահմանը լրացել է։")
            if response.status == 402 and provider == "ElevenLabs":
                error = bytearray()
                async for chunk in response.content.iter_chunked(4096):
                    if len(error)+len(chunk) > 4096:
                        break
                    error.extend(chunk)
                try:
                    reason = json.loads(error)["detail"]["code"]
                except (TypeError, KeyError, ValueError, RecursionError):
                    reason = None
                if reason == "paid_plan_required":
                    raise checkpoints.Rejected(
                        "ElevenLabs · HTTP 402 · Այս տարբերակի համար վճարովի պլան է պահանջվում։")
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


def join_fragments(lines):
    """Join a single unfinished phrase split across adjacent transcription parts."""
    result = []
    for line in lines:
        prev = result[-1] if result else None
        if (prev and line.speaker == prev.speaker and 0 <= line.start-prev.end <= 160
                and line.end-prev.start <= 6500 and len(prev.original)+len(line.original) < 480
                and not prev.original.endswith((".", "!", "?", "։", "…", "。", "։»", "—"))
                and not any(other.speaker != line.speaker and other.start < line.end
                            and other.end > prev.start for other in lines)):
            result[-1] = replace(prev, end=line.end, original=prev.original + " " + line.original)
        else:
            result.append(line)
    return tuple(result)


async def analyze(client, key, audio, language, duration_ms, *, journal=None, prefix="", stage=None,
                  speech=None, cinema=False, context=()):
    async def call(url, body):
        if stage:
            fraction, label = {gemini.TRANSCRIBE: (.12, "Ճանաչում եմ խոսքը"),
                               gemini.TRANSLATE: (.24, "Թարգմանում եմ"),
                               gemini.REVIEW: (.32, "Ստուգում եմ թարգմանությունը"),
                               gemini.HELIUM: (.36, "Ճշտում եմ բարդ հատվածները")}[url]
            await stage(fraction, label)
        return await request(client, url, "Gemini", 1_000_000, headers={"x-goog-api-key": key},
                             cinema_review=cinema and url == gemini.REVIEW,
                             journal=journal, step=prefix + "/" + url.split("/")[-1], json=body)

    raw = await call(gemini.TRANSCRIBE, gemini.transcription(audio))
    try:
        rows = gemini.turns(raw, duration_ms)
        if cinema:
            rows = cinema_rows(rows, duration_ms, speech)
        # Validate the clock before spending anything on translation.
        clock = parse_lines([dict(row, translation="x", tone="neutral") for row in rows], duration_ms)
    except NoSpeech:
        raise
    except MediaError as exc:
        if cinema:
            raise InvalidClock(str(exc)) from exc
        raise
    if language == "hy":
        clock = join_fragments(clock)
    timing = None
    if speech is not None:
        timing = []
        for line in clock:
            windows = speech_windows(speech[slice(*line.bounds)])
            length = line.end-line.start
            heard = round(1000*sum(b-a for a,b in windows)/RATE)
            # A separator may lose a whisper. Never infer an impossibly short
            # utterance from a weak stem or let a long trailing pause inflate it.
            estimate = max(heard, min(length, len(line.original.split())*260), 350)
            timing.append(min(length, estimate) if heard else length)
    translated = await gemini.translate(call, clock, LANG[language], audio, timing=timing,
                                        cinema=cinema, context=context)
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


def active_span(samples):
    """Locate sustained sound in 10 ms windows, ignoring isolated clicks."""
    block = RATE // 100
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    levels = np.sqrt(np.add.reduceat(mono**2, np.arange(0, len(mono), block))/block)
    if len(levels) < 3:
        return 0, 0
    threshold = max(.0007, float(np.percentile(levels, 90)) * .055)
    audible = np.flatnonzero(np.convolve((levels >= threshold).astype(int),
                                         [1, 1, 1], mode="same") >= 2)
    if not len(audible):
        return 0, 0
    return max(0, int(audible[0]-1)*block), min(len(samples), int(audible[-1]+2)*block)


def align_lines(lines, speech):
    """Tighten recognizer padding inside each slot without moving a word into another slot."""
    aligned = []
    for line in lines:
        start, end = line.bounds
        first, last = active_span(speech[start:end])
        a = line.start + round(first * 1000 / RATE)
        b = line.start + round(last * 1000 / RATE)
        if b-a >= max(MIN_TURN_MS, (line.end-line.start)*.55):
            # Ignore tiny offsets and retain a small margin for quiet consonants.
            a = min(line.start+320, a-20) if a-line.start >= 60 else line.start
            b = max(line.end-320, b+20) if line.end-b >= 60 else line.end
            line = replace(line, start=a, end=b)
        aligned.append(line)
    return tuple(aligned)


def references(lines, speech, *, allow_narrator=False, bed=None):
    """Exclude overlapping turns so the reference belongs to just one speaker."""
    voices = {}
    for speaker in sorted({line.speaker for line in lines}):
        clean = [x for x in lines if x.speaker == speaker and not any(
            y.speaker != speaker and x.start < y.end and y.start < x.end for y in lines)]
        samples, words, n = [], [], 0
        candidates = []
        for line in clean:
            a, b = line.bounds
            raw = speech[a:b].mean(axis=1)
            left, right = active_span(raw)
            audio = raw[left:right]
            spans = speech_windows(speech[a:b])
            if spans:
                # Do not teach the synthesizer the silence after a short reply.
                audio = raw[spans[0][0]:spans[-1][1]]
                if len(spans) == 2:
                    (p,q), (r,s) = spans
                    audio = np.concatenate((raw[p:q], np.zeros(RATE//6, np.float32), raw[r:s]))
            if len(audio) < RATE * .4 or np.mean(audio**2) < .000001:
                continue
            rms = float(np.sqrt(np.mean(audio**2)))
            noise = float(np.sqrt(np.mean(bed[a+left:a+right]**2))) if bed is not None else 0
            # Prefer fluent, isolated speech over a long line buried in music.
            quality = min(len(audio)/RATE, 5) * rms / (rms + .007 + noise)
            candidates.append((quality, line, audio, rms))
        for _, line, audio, rms in sorted(candidates, key=lambda x: -x[0]):
            if n and n + len(audio) > 16 * RATE:
                continue
            audio = audio * min(6, .13/rms)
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
    vocals = vocal_intervals(speech)
    if np.mean(speech**2) < .000001 and (not allow_narrator or np.mean(bed**2) < .000001):
        if allow_narrator:
            save_pcm(wav, mute_dialogue(bed, vocals))
        raise NoSpeech("Խոսքը չափազանց թույլ է։ Փորձիր ավելի հստակ ձայնով հատված։")
    # Keep the full source available to the recognizer even when the separator
    # assigns an entire sentence to music. Never use that blend as a voice sample.
    audio = mono_wav(speech.mean(axis=1)*.7 + bed.mean(axis=1)*.42)
    async with client() as session:
        await before_request()
        try:
            lines = await analyze(session, keys.gemini, audio, language, round(len(speech)*1000/RATE),
                                  journal=journal, prefix=prefix, stage=stage, speech=speech)
        except NoSpeech:
            # A non-silent vocal stem with no recognized words must not leak
            # the unmodified English mix into the finished film.
            if allow_narrator:
                backing = await asyncio.to_thread(prepare_bed, bed, speech, (), vocals)
                save_pcm(wav, backing)
            raise
    lines = align_lines(lines, speech)
    refs = references(lines, speech, allow_narrator=allow_narrator, bed=bed)
    windows = tuple(speech_windows(speech[slice(*line.bounds)]) for line in lines)
    backing = await asyncio.to_thread(prepare_bed, bed, speech, lines, vocals)
    return Plan(lines, language, refs, backing, keys.model, keys.version(), windows, vocals, True)


def speech_windows(audio):
    """Find speech on either side of the largest pause within one recognizer turn."""
    block = RATE // 50
    if len(audio) < 4*block:
        return ()
    mono = audio.mean(axis=1)
    rms = np.sqrt(np.add.reduceat(mono**2, np.arange(0, len(mono), block))/block)
    gate = max(.002, float(np.percentile(rms, 98)) * .08)
    active = np.flatnonzero(np.convolve((rms >= gate).astype(int), [1]*5, mode="same") >= 3)
    runs = [run for run in np.split(active, np.flatnonzero(np.diff(active) > 28)+1)
            if len(run) >= 4]
    if not runs:
        return ()
    start = max(0, int(runs[0][0]-2)*block)
    end = min(len(audio), int(runs[-1][-1]+4)*block)
    if len(runs) == 1:
        return ((start, end),)
    left, right = max(zip(runs, runs[1:]), key=lambda pair: pair[1][0]-pair[0][-1])
    return ((start, int(left[-1]+4)*block), (int(right[0]-2)*block, end))


def place_pause(voice, windows, room):
    """Split at a quiet syllable boundary, or leave continuous speech intact."""
    if len(windows) != 2 or room < RATE*.12 or len(voice) < RATE*.4:
        return voice
    (a, b), (c, d) = windows
    block = RATE // 100
    strength = np.add.reduceat(voice.mean(axis=1)**2, np.arange(0, len(voice), block))
    target = len(strength)*(b-a)/(b-a+d-c)
    offsets = np.arange(len(strength))
    choices = offsets[(np.abs(offsets-target) <= .18*len(strength)) &
                      (offsets >= 7) & (offsets < len(strength)-7)]
    if not len(choices):
        return voice
    pos = min(choices, key=lambda i: strength[i] + strength.mean()*abs(i-target)/len(strength))
    if (strength[pos] > strength.mean()*.035 or
            np.max(strength[pos-4:pos+5]) > strength.mean()*.055):
        return voice
    cut = int(pos)*block + block//2
    gap = min(room, c-b, c-a-cut)
    if gap <= 0:
        return voice
    fade = np.linspace(0, 1, block//2, dtype=np.float32)[:, None]
    voice[cut-len(fade):cut] *= fade[::-1]
    voice[cut:cut+len(fade)] *= fade
    return np.concatenate((voice[:cut], np.zeros((gap, 2), dtype=voice.dtype), voice[cut:]))


def extra_room(plan, index):
    """Use at most 160 ms after a line, leaving a gap before any reply."""
    line = plan.lines[index]
    end = line.bounds[1]
    limit = min(len(plan.bed), end + round(.16*RATE))
    for other in plan.lines:
        if other.end > line.end or (other is not line and other.end == line.end):
            limit = min(limit, other.bounds[0]-round(.06*RATE))
    for start, _ in plan.vocals:
        if start >= end:
            limit = min(limit, start-round(.06*RATE))
    return max(0, limit-end)


def fit(raw, folder, index, samples, windows=(), words=2, armenian_tone=None, tail=0):
    """Trim quiet edges, change tempo without changing pitch, then fade edges."""
    source = folder / f"voice-{index}.wav"
    decoded = folder / f"decoded-{index}.wav"
    source.write_bytes(raw)
    ffmpeg("-protocol_whitelist", "file", "-f", "wav", "-i", source,
           "-map", "0:a:0", "-t", 36, "-ar", RATE, "-ac", 2, "-c:a", "pcm_s16le", decoded)
    voice = read_pcm(decoded)
    return fit_pcm(voice, folder, index, samples, windows, words, armenian_tone, tail)


class TightSlot(MediaError):
    """No safe fit at the requested pace."""


def fit_pcm(voice, folder, index, samples, windows=(), words=2, armenian_tone=None, tail=0,
            *, max_tempo=1.35):
    first, last = active_span(voice)
    if last <= first:
        raise MediaError("Ձայնային տողը դատարկ էր։")
    voice = voice[first:last]
    # Word timestamps sometimes include several seconds of the following silence.
    # Use that space only when necessary, and never shift a reply to its middle.
    if not windows:
        windows = ((0, samples),)
    if words < 2 and len(windows) > 1:
        # A short translation can be a single word even when the source has two
        # phrases. Keep it intact on the most prominent speech interval.
        windows = (max(windows, key=lambda ab: ab[1]-ab[0]),)
    target = sum(b-a for a,b in windows)
    if armenian_tone is not None:
        # Keep the actor's onset. Use only a little trailing space even when
        # the recognizer includes a long silence. Never stretch a short reply.
        delay = windows[0][0]
        available = min(samples+tail, windows[-1][1]+round(.16*RATE))-delay
        if available <= 0:
            raise MediaError("Խոսքի համար ժամանակ չի մնացել։")
        if len(windows) == 1:
            voice = trim_long_pauses(voice, len(voice)-available)
        factor = max(1., len(voice)/available)
        if factor > max_tempo:
            raise TightSlot(f"Տող {index+1}․ հայերեն խոսքը պետք է ավելի կարճ ձևակերպել։")
    else:
        delay = min(windows[0][0], max(0, samples-round(len(voice)/1.65)))
        available = samples-delay
        factor = max(len(voice)/available, min(1.65, len(voice)/target))
    if factor > 2.4:
        raise MediaError("Թարգմանությունն այս հատվածի համար չափազանց երկար է։")
    if factor > 1 or factor < .98:
        clean = folder / f"clean-{index}.wav"
        adjusted = folder / f"fit-{index}.wav"
        save_pcm(clean, voice)
        tempo = min(max_tempo, factor*1.005) if armenian_tone is not None else max(.81, factor*1.005)
        filters = (f"atempo={tempo:.6f}" if tempo <= 2 else
                   f"atempo={tempo**.5:.6f},atempo={tempo**.5:.6f}")
        ffmpeg("-protocol_whitelist", "file", "-f", "wav", "-i", clean,
               "-af", filters, "-c:a", "pcm_s16le", adjusted)
        voice = read_pcm(adjusted)
    if len(voice) > available + RATE * .05:
        raise TightSlot("Ձայնը չտեղավորվեց նախատեսված ժամանակում։")
    if len(voice) > available:
        # Compensate for atempo's frame rounding without cutting the final consonant.
        positions = np.linspace(0, len(voice)-1, available)
        voice = np.column_stack([np.interp(positions, np.arange(len(voice)), ch)
                                 for ch in voice.T]).astype(np.float32)
    if not len(voice) or np.max(np.abs(voice)) < .0007:
        raise MediaError("Ձայնի հարմարեցումից հետո տողը դատարկ էր։")
    if armenian_tone is not None:
        balance_take(voice, armenian_tone)
    else:
        voice *= min(8, .115 / max(.001, float(np.sqrt(np.mean(voice**2)))))
    ramp = np.linspace(0, 1, min(300, len(voice)//2), dtype=np.float32)[:, None]
    if len(ramp):
        voice[:len(ramp)] *= ramp
        voice[-len(ramp):] *= ramp[::-1]
    voice = place_pause(voice, windows, available-len(voice))
    return np.pad(voice, ((delay, 0), (0, 0))) if delay else voice


def vocal_intervals(speech):
    """Catch quiet untranscribed words and breaths on the isolated vocal stem."""
    block = RATE // 50
    if not len(speech):
        return ()
    power = np.add.reduceat(np.mean(speech**2, axis=1), np.arange(0, len(speech), block))
    active = np.flatnonzero(power > block*.0015**2)
    groups = np.split(active, np.flatnonzero(np.diff(active) > 15)+1)
    return tuple((int(g[0])*block, min(len(speech), int(g[-1]+1)*block))
                 for g in groups if len(g) >= 2)


def mute_dialogue(bed, intervals):
    """Cut the original mix completely under speech. Fade only in the gaps."""
    gain = np.full(len(bed), .87, dtype=np.float32)
    ramp = round(.075*RATE)
    for a, b in intervals:
        left = max(0, a-round(.12*RATE))
        right = min(len(gain), b+round(.18*RATE))
        gain[left:right] = 0
        before = gain[max(0, left-ramp):left]
        after = gain[right:right+ramp]
        np.minimum(before, np.linspace(.87, 0, len(before)), out=before)
        np.minimum(after, np.linspace(0, .87, len(after)), out=after)
    return bed * gain[:, None]


def prepare_bed(bed, speech, lines, vocals):
    if os.getenv("VOX_BACKGROUND", "music").lower() == "mute":
        return mute_dialogue(bed, vocals + tuple(line.bounds for line in lines))
    return clean_bed(bed, speech, tuple(line.bounds for line in lines) + vocals)


def duck_background(plan):
    if plan.separated:
        return plan.bed
    return mute_dialogue(plan.bed, plan.vocals + tuple(line.bounds for line in plan.lines))


def mix_voice(src, plan, tracks):
    mix = mix_dialogue(duck_background(plan), tracks)
    output = src.with_name("mix.wav")
    save_pcm(output, mix)
    return output


def finish_mix(src, plan, tracks):
    output = mix_voice(src, plan, tracks)
    flac = src.with_name("mix.flac")
    ffmpeg("-i", output, "-c:a", "flac", flac)
    return render(src, flac, plan.language, keep_original=False)


def fish_parallelism():
    """The bot has one order worker. Keep simultaneous requests bounded."""
    try:
        return min(4, max(1, int(os.getenv("FISH_CONCURRENCY", "3"))))
    except ValueError:
        return 3


async def generate(src, plan, keys, *, pcm_only=False, journal=None, prefix="", stage=None):
    if not keys.ready or keys.version() != plan.version or keys.model != plan.model:
        raise MediaError("Կարգավորումները փոխվել են։ Նորից ստուգիր գինը։")
    tracks = np.zeros_like(plan.bed)
    async with client() as session:
        # Keep the original line IDs, even when responses arrive out of order.
        # Drain each small group before raising an error. A sibling might already
        # have been billed and needs to finish writing its own checkpoint.
        width = fish_parallelism()
        done = 0

        async def render_line(i):
            nonlocal done
            line = plan.lines[i]
            raw = await say(session, keys, plan, line, journal=journal, step=f"{prefix}/fish-{i}")
            start, end = line.bounds
            end = min(end, len(tracks))
            windows = plan.windows[i] if plan.windows else ()
            options = (line.tone, extra_room(plan, i)) if plan.language == "hy" else ()
            voice = await asyncio.to_thread(fit, raw, src.parent, i, end-start, windows,
                                            len(line.translation.split()), *options)
            done += 1
            if stage:
                await stage(.38 + .56 * done / len(plan.lines), "Ձայնավորում եմ")
            print(f"Fish Audio: segment {done}/{len(plan.lines)} ready")
            return start, voice

        async with asyncio.timeout(1800 if len(plan.bed) <= SHORT_SECONDS * RATE else 3600):
            if stage:
                await stage(.38, "Ձայնավորում եմ")
            for base in range(0, len(plan.lines), width):
                jobs = (render_line(i) for i in range(base, min(base+width, len(plan.lines))))
                results = await asyncio.gather(*jobs, return_exceptions=True)
                errors = [x for x in results if isinstance(x, BaseException)]
                if errors:
                    raise next((e for e in errors if isinstance(e, (checkpoints.Uncertain,
                                                                   asyncio.CancelledError))), errors[0])
                for start, voice in results:
                    tracks[start:start+len(voice)] += voice
    return await asyncio.to_thread(mix_voice if pcm_only else finish_mix, src, plan, tracks)

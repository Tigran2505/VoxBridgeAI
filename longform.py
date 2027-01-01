"""Disk-backed media for the customer workflow. Keep only one minute of PCM in memory."""
import asyncio
from hashlib import file_digest
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import wave

import aiohttp
import numpy as np

import checkpoints
import economy
import video_links as links
from media import MAX_BYTES, MediaError, ffmpeg, source_args
from stems import RATE

MAX_DURATION_MS = 3 * 3600 * 1000
MAX_SOURCE = 2_000_000_000
MAX_DELIVERY = 49_000_000
ANALYSIS_MS = 60_000
VIDEO_PART_MS = 300_000
AUDIO_PART_MS = 1_800_000
TYPES = {"video/mp4": ".mp4", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/mpeg": ".mp3"}
TOO_LONG = "Առավելագույն տևողությունը 3 ժամ է։"
TOO_BIG = "Ֆայլը մեծ է։ Ուղարկիր մինչև 2 ԳԲ MP4-ի ուղիղ HTTPS հղում։"
CLOUD_LIMIT = "Այս պահին Telegram-ով կարող եմ վերցնել մինչև 19 ՄԲ։ Մինչև 2 ԳԲ MP4-ի համար ուղարկիր ուղիղ HTTPS հղում։"
BAD_FILE = "Ուղարկիր ձայնով MP4, MP3 կամ M4A ֆայլ։"
BAD_LINK = "Ներբեռնումը չստացվեց։ Փորձիր MP4-ի ուղիղ HTTPS հղում։"


def spans(total_ms, limit_ms):
    """Distribute the remainder across chunks instead of leaving a tiny last chunk."""
    if not 0 < total_ms <= MAX_DURATION_MS or limit_ms < 1:
        raise MediaError(TOO_LONG)
    count = math.ceil(total_ms / limit_ms)
    for i in range(count):
        a, b = total_ms * i // count, total_ms * (i + 1) // count
        yield a, b - a


def probe(src):
    """Check the local container and decode the audio clock before quoting a fixed price."""
    if not 0 < src.stat().st_size <= MAX_SOURCE:
        raise MediaError(TOO_BIG)
    header = ffmpeg(*source_args(src), "-map", "0:a:0", "-t", "0.1", "-f", "null", "-")
    duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)", header)
    if not duration:
        raise MediaError(BAD_FILE)
    hours, minutes, seconds = map(float, duration.groups())
    ms = round(1000 * (hours * 3600 + minutes * 60 + seconds))
    if ms > MAX_DURATION_MS:
        raise MediaError(TOO_LONG)
    if ms < 500:
        raise MediaError(BAD_FILE)
    if src.suffix == ".mp4":
        video = re.search(r"Video: (?:h264|hevc|mpeg4)\b[^\n]*?, ([1-9]\d*)x([1-9]\d*)\b", header)
        if not video or max(map(int, video.groups())) > 4096:
            raise MediaError("Ընտրիր մինչև 4K H.264 կամ HEVC տեսանյութ։")
    scan = ffmpeg("-loglevel", "error", "-progress", "pipe:2", "-stats_period", "10", "-xerror",
                  *source_args(src), "-map", "0:a:0", "-vn", "-ar", 8000, "-ac", 1,
                  "-t", 10801, "-f", "null", "-", timeout=900)
    times = re.findall(r"(?m)^out_time_us=(\d+)", scan)
    if not times or abs(int(times[-1])/1000 - ms) > 1200:
        raise MediaError("Ձայնի և ֆայլի տևողությունները չեն համընկնում։")
    if int(times[-1]) > MAX_DURATION_MS * 1000 + 50000:
        raise MediaError(TOO_LONG)
    return ms


async def fetch_link(text, folder):
    video_id, url = links.parse_link(text)
    src = folder / "source.mp4"
    if video_id:
        info = await asyncio.to_thread(links.youtube_metadata, video_id, seconds_limit=10800)
        sources = links.select_sources(info, byte_limit=MAX_SOURCE)
    elif url.path.lower().endswith(".mp4"):
        sources = [(links.public_url(str(url)), None)]
    else:
        # Preserve the short web-page / embedded-player path and its existing limits.
        clip = await links.import_clip(text)
        await asyncio.to_thread(src.write_bytes, clip.data)
        return src
    parts = [folder / "video.mp4", folder / "audio.m4a"] if len(sources) == 2 else [src]
    budget = MAX_SOURCE
    connector = aiohttp.TCPConnector(resolver=links.PublicResolver(), use_dns_cache=False, force_close=True)
    async with aiohttp.ClientSession(connector=connector, trust_env=False, auto_decompress=False,
                                     cookie_jar=aiohttp.DummyCookieJar(),
                                     timeout=aiohttp.ClientTimeout(total=1800, sock_connect=12, sock_read=45)) as client:
        for (addr, agent), path in zip(sources, parts, strict=True):
            try:
                budget -= await links.fetch_part(client, addr, path, budget,
                                                 youtube=bool(video_id), user_agent=agent)
            except MediaError as err:
                if str(err) == links.LIMIT:
                    raise MediaError(TOO_BIG) from err
                raise
    if len(parts) == 2:
        await asyncio.to_thread(ffmpeg, *source_args(parts[0]), *source_args(parts[1]),
                                "-map", "0:V:0", "-map", "1:a:0", "-c", "copy",
                                "-map_metadata", "-1", "-map_chapters", "-1",
                                "-fs", MAX_SOURCE + 1, src, timeout=900)
        for part in parts:
            part.unlink()
    return src


def attachment(message, local):
    item = message.video or message.audio or message.document
    suffix = TYPES.get(item.mime_type) if item else None
    if item and not suffix and item.mime_type in (None, "application/octet-stream"):
        extension = Path(getattr(item, "file_name", "") or "").suffix.lower()
        if extension in TYPES.values():
            suffix = extension
    if not suffix or not item.file_size:
        raise MediaError(BAD_FILE)
    if getattr(item, "duration", 0) and item.duration > 10800:
        raise MediaError(TOO_LONG)
    if not 0 < item.file_size <= MAX_SOURCE:
        raise MediaError("Ընտրիր մինչև 2 ԳԲ ֆայլ։")
    if not local and item.file_size > MAX_BYTES:
        raise MediaError(CLOUD_LIMIT)
    return item, suffix


async def receive(bot, message, link, folder):
    if link:
        return await fetch_link(link, folder)
    local = bot.session.api.is_local
    item, suffix = attachment(message, local)
    src = folder / ("source" + suffix)
    if local:
        # In local mode getFile itself waits for the download. Bot.download's
        # timeout only applies to the subsequent file transfer.
        file = await bot.get_file(item.file_id, request_timeout=1800)
        path = Path(file.file_path or "")
        root = os.environ.get("LOCAL_BOT_ROOT")
        if (not path.is_absolute() or path.is_symlink() or not path.is_file()
                or (root and not path.resolve().is_relative_to(Path(root).resolve()))
                or path.stat().st_size != item.file_size):
            raise MediaError("Telegram-ի ֆայլը հասանելի չէ։ Նորից ուղարկիր այն։")
        await asyncio.to_thread(shutil.copyfile, path, src)
    else:
        await bot.download(item.file_id, destination=src, timeout=1800)
    if src.stat().st_size != item.file_size:
        raise MediaError("Ներբեռնումը կիսատ է։ Նորից ուղարկիր ֆայլը։")
    return src


def cut(src, wav, start_ms, length_ms):
    ffmpeg("-ss", start_ms / 1000, *source_args(src), "-map", "0:a:0", "-vn",
           "-t", length_ms / 1000, "-ar", RATE, "-ac", 2, "-c:a", "pcm_s16le", wav)
    with wave.open(str(wav), "rb") as audio:
        if abs(audio.getnframes() - round(length_ms * RATE / 1000)) > RATE * .1:
            raise MediaError("Ձայնուղու հատվածը թերի է։")
        # Only digital silence can skip separation. Preserve quiet dialogue and music.
        while block := audio.readframes(RATE):
            if np.frombuffer(block, dtype="<i2").any():
                return True
        return False


def append_pcm(out, wav, start_ms, length_ms):
    # Absolute endpoints prevent sample-rounding drift after hours of audio.
    frames = round((start_ms+length_ms)*RATE/1000) - round(start_ms*RATE/1000)
    with wave.open(str(wav), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 2, 2):
            raise MediaError("Ձայնի ձևաչափը սխալ է։")
        pcm = audio.readframes(frames)
    if len(pcm) < (frames - RATE * .1)*4:
        raise MediaError("Ձայնուղին թերի է։")
    out.writeframesraw(pcm.ljust(frames * 4, b"\0"))


def copy_whole_video(src, audio_args, dest, length):
    """Keep the original H.264 frames only if the entire clip fits a single delivery."""
    if src.stat().st_size + length * 16 + 500_000 > MAX_DELIVERY:
        return False
    try:
        report = ffmpeg(*source_args(src), "-map", "0:V:0", "-frames:v", 1,
                        "-c:v", "copy", "-f", "null", "-").partition("Stream mapping:")[0]
        size = re.search(r"Video: h264\b[^\n]*?\byuv420p\b[^\n]*?, (\d+)x(\d+)\b", report)
        duration = re.search(r"Duration: (\d+):(\d+):([\d.]+), start: ([-\d.]+)", report)
        if (not size or not duration or int(size[1]) > 1280 or int(size[2]) > 720
                or "rotation of" in report or abs(float(duration[4])) > .05):
            return False
        ms = round(1000 * (int(duration[1])*3600 + int(duration[2])*60 + float(duration[3])))
        if ms != length:
            return False
        with TemporaryDirectory(dir=dest.parent) as tmp:
            out = Path(tmp) / "mux.mp4"
            ffmpeg(*source_args(src), *audio_args, "-map", "0:V:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-t", length / 1000,
                   "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart",
                   out, timeout=300)
            if not 100 < out.stat().st_size <= MAX_DELIVERY:
                return False
            out.replace(dest)
            return True
    except (MediaError, OSError, ValueError):
        return False


def encode_part(src, wav, dest, offset, length):
    args = ["-protocol_whitelist", "file", "-f", "wav", "-i", wav]
    if dest.suffix == ".mp4":
        if offset == 0 and copy_whole_video(src, args, dest, length):
            return
        args = ["-ss", offset / 1000, *source_args(src), *args, "-map", "0:V:0", "-map", "1:a:0",
                "-vf", "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-preset", "veryfast", "-threads", 2, "-pix_fmt", "yuv420p",
                "-crf", 21, "-maxrate", "950k", "-bufsize", "1900k", "-c:a", "aac", "-movflags", "+faststart"]
    else:
        args += ["-map", "0:a:0", "-c:a", "libmp3lame"]
    ffmpeg(*args, "-t", length / 1000, "-map_metadata", "-1", "-map_chapters", "-1",
           "-b:a", "128k", dest, timeout=2400)
    if not 100 < dest.stat().st_size <= MAX_DELIVERY:
        raise MediaError("Չստացվեց պատրաստել ուղարկվող ֆայլը։")


def part_digest(path):
    with path.open("rb") as audio:
        return file_digest(audio, "sha256").digest()


async def render_order(src, duration_ms, language, keys, progress, *, journal=None, stage=None):
    """Retry local media errors once. Remote outcomes are persisted before use."""
    for attempt in range(2):
        try:
            return await render_parts(src, duration_ms, language, keys, progress, journal, stage)
        except (checkpoints.Uncertain, economy.NoSpeech):
            raise
        except checkpoints.Rejected:
            # Only explicit refusals and failed connections are safe here.
            if journal is None or attempt:
                raise
            await asyncio.sleep(60)
        except (OSError, MediaError):
            if journal is None or attempt:
                raise
            await asyncio.sleep(1)


def prepare_tracks(src, offset, next_span, part, journal):
    """Only local work. Never pre-submit audio to Gemini or Fish."""
    start, length = next_span
    prefix = f"{part}/{start}"
    if journal.get(prefix) is not None or journal.get(prefix+"/tracks") is not None:
        return
    with TemporaryDirectory(dir=src.parent) as temp:
        wav = Path(temp)/"voice.wav"
        if cut(src, wav, offset+start, length):
            economy.separated_tracks(wav, journal, prefix)


async def dub_section(src, wav, plan, keys, journal, prefix, phase, offset, next_span, part):
    # A single speculative CPU job per order, only on the server by default.
    # The journal preserves exact samples and the next section still validates
    # the source. A failed prefetch falls back to the ordinary sequential path.
    ahead = None
    enabled = os.getenv("VOX_PREFETCH", os.getenv("VOX_SUPERVISED", "0")) == "1"
    if journal is not None and next_span and enabled:
        ahead = asyncio.create_task(asyncio.to_thread(
            prepare_tracks, src, offset, next_span, part, journal))
    try:
        return await economy.generate(wav, plan, keys, pcm_only=True, journal=journal,
                                      prefix=prefix, stage=phase)
    finally:
        if ahead is not None:
            # Finish the file writer before retrying or discarding this order.
            drain = asyncio.gather(ahead, return_exceptions=True)
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError:
                await drain
                raise


async def render_parts(src, duration_ms, language, keys, progress, journal, stage):
    video = src.suffix == ".mp4"
    pieces = list(spans(duration_ms, VIDEO_PART_MS if video else AUDIO_PART_MS))
    outputs = []
    spoken = False

    async def approved():
        # Authorization and payment were checked once for the order.
        return None

    for index, (offset, length) in enumerate(pieces, 1):
        part = f"part-{index}"
        dest = src.parent / (f"VoxBridge-{language}-{index:02d}" + (".mp4" if video else ".mp3"))
        saved = journal.get(part) if journal else None
        if saved is not None:
            if not dest.is_file() or saved[1:] != await asyncio.to_thread(part_digest, dest):
                raise checkpoints.Uncertain("Պահված ֆայլը վնասված է։")
            spoken |= bool(saved[0])
            outputs.append(dest)
            await progress(offset + length, duration_ms)
            continue
        if shutil.disk_usage(src.parent).free < 1_000_000_000:
            raise MediaError("Սերվերում բավարար տեղ չկա։")
        part_spoken = False
        with TemporaryDirectory(dir=src.parent) as tmp:
            audio = Path(tmp) / "track.wav"
            with wave.open(str(audio), "wb") as track:
                track.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                sections = list(spans(length, ANALYSIS_MS))
                for section_index, (start, size) in enumerate(sections):
                    prefix = f"{part}/{start}"
                    at = offset + start

                    async def phase(fraction, label):
                        if stage:
                            await stage(at + round(size * fraction), duration_ms, label)

                    with TemporaryDirectory(dir=tmp) as directory:
                        wav = Path(directory) / "voice.wav"
                        result = wav
                        cached = await asyncio.to_thread(journal.get, prefix) if journal else None
                        if cached is not None:
                            part_spoken |= bool(cached[0])
                            await asyncio.to_thread(wav.write_bytes, cached[1:])
                        else:
                            await phase(0, "Առանձնացնում եմ խոսքը")
                            dubbed = False
                            if await asyncio.to_thread(cut, src, wav, at, size):
                                try:
                                    plan = await economy.plan_audio(
                                        wav, language, keys, approved, allow_narrator=True,
                                        journal=journal, prefix=prefix, stage=phase)
                                except economy.NoSpeech:
                                    pass
                                else:
                                    following = sections[section_index+1] if section_index+1 < len(sections) else None
                                    result = await dub_section(src, wav, plan, keys, journal, prefix,
                                                               phase, offset, following, part)
                                    dubbed = part_spoken = True
                                    del plan
                            if journal:
                                data = await asyncio.to_thread(result.read_bytes)
                                await asyncio.to_thread(journal.publish, prefix, bytes([dubbed]) + data)
                                del data
                        await asyncio.to_thread(append_pcm, track, result, at, size)
                    await progress(at + size, duration_ms)
            if stage:
                await stage(offset + length, duration_ms, "Պատրաստում եմ ֆայլը")
            # Never treat a partial ffmpeg output as a committed part.
            working = Path(tmp) / dest.name
            await asyncio.to_thread(encode_part, src, audio, working, offset, length)
            working.replace(dest)
            if journal:
                digest = await asyncio.to_thread(part_digest, dest)
                await asyncio.to_thread(journal.publish, part, bytes([part_spoken]) + digest)
        spoken |= part_spoken
        outputs.append(dest)
    if not spoken:
        raise economy.NoSpeech("Հստակ խոսք չգտա։")
    return outputs

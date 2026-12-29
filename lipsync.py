"""Optional video-only correction of an existing dub. No voice generation here."""
import asyncio
from decimal import Decimal, ROUND_UP
from pathlib import Path
import re

import aiohttp

from dubbing import DubbingError, fetch, identifier, read_status
from media import MAX_BYTES, MediaError, ffmpeg, source_args

ENDPOINT = "https://api.elevenlabs.io/v1/lipsync"
MODEL = "eleven_lipsync_v1"
RATE = Decimal("3.30")  # USD/minute, up to 1080p. Check https://elevenlabs.io/pricing/api
SAMPLE = 5
MAX_SECONDS = 60  # Lip sync has a separate limit from dubbing.
FIT = ("scale=w='min(iw,if(gt(iw,ih),1920,1080))':h='min(ih,if(gt(iw,ih),1080,1920))'"
       ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
ACCESS = ("ElevenLabs-ում բացիր API keys → VoxBridgeAI → Edit → Lipsync → Write → Save Changes։ "
          "Dubbing-ի թույլտվությունը թող միացված։")


def price(seconds):
    return (Decimal(str(seconds)) * RATE / 60).quantize(Decimal("0.01"), rounding=ROUND_UP)


def inspect_video(src: Path, *, input_file=True):
    if input_file and not 0 < src.stat().st_size <= MAX_BYTES:
        raise MediaError("Ընտրիր մինչև 19 ՄԲ չափի MP4։")
    tracks = ["-map", "0:a:0"] if input_file else []
    info = ffmpeg(*source_args(src), "-map", "0:V:0", *tracks, "-t", 1, "-c", "copy",
                  "-f", "null", "-").partition("Stream mapping:")[0]
    match = re.search(r"^\s*Duration: (\d+):(\d+):(\d+\.\d+)", info, re.MULTILINE)
    if not match:
        raise MediaError("Չստացվեց որոշել տեսանյութի տևողությունը։")
    h, m, s = map(float, match.groups())
    seconds = h * 3600 + m * 60 + s
    if not 0.5 <= seconds <= MAX_SECONDS + (0 if input_file else 0.25):
        raise MediaError("Ընտրիր 0.5–60 վրկ տևողությամբ MP4։")
    return seconds


def prepare(src: Path, seconds: float) -> Path:
    """Upload only the first audio stream with visible video, stripping metadata and other tracks."""
    actual = inspect_video(src)
    if seconds > actual + 0.01 or seconds > MAX_SECONDS:
        raise MediaError("Տևողությունը փոխվել է։ Նորից ընտրիր տեսանյութը։")
    stage = src.with_name("clip.mp4")
    ffmpeg(*source_args(src), "-map", "0:V:0", "-map", "0:a:0",
           "-map_metadata", "-1", "-map_chapters", "-1", "-t", seconds,
           "-vf", FIT, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
           "-maxrate", "9M", "-bufsize", "12M", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-ac", 2, "-b:a", "192k", "-movflags", "+faststart", stage)
    duration = inspect_video(stage, input_file=False)
    if abs(duration - seconds) > 0.2 or price(duration) > price(seconds) or stage.stat().st_size > 96_000_000:
        raise MediaError("Հատվածը չի համապատասխանում հաստատված տևողությանը կամ չափին։")
    return stage


def restore_audio(src: Path, synced: Path, seconds: float) -> Path:
    """Keep the returned image and the exact, locally held dub and optional second audio stream."""
    if abs(inspect_video(synced, input_file=False) - seconds) > 0.25:
        raise MediaError("Ստացված տեսանյութի տևողությունը տարբերվում է։")
    out = src.with_name("VoxBridge-Lipsync.mp4")
    common = [*source_args(synced), *source_args(src), "-map", "0:V:0", "-map", "1:a:0",
              "-map", "1:a:1?", "-map_metadata", "-1", "-map_chapters", "-1", "-t", seconds,
              "-disposition:a:0", "default", "-disposition:a:1", "0",
              "-metadata:s:a:0", "handler_name=AI Dub", "-metadata:s:a:1", "handler_name=Original",
              "-movflags", "+faststart"]
    if synced.stat().st_size <= 43_000_000:
        ffmpeg(*common, "-c", "copy", out)
        if 100 < out.stat().st_size <= 49_000_000:
            return out
    small = src.with_name("VoxBridge-Lipsync-compact.mp4")
    ffmpeg(*common, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", "4800k",
           "-bufsize", "6500k", "-pix_fmt", "yuv420p", "-c:a", "copy", small)
    if not 100 < small.stat().st_size <= 49_000_000:
        raise MediaError("Արդյունքը գերազանցում է բոտի ուղարկման սահմանը։")
    return small


def comparison(before: Path, after: Path) -> Path:
    """Five-second, side-by-side review made on this PC. No second API call."""
    output = before.with_name("Before-After.mp4")
    filters = ("[0:v:0]setpts=PTS-STARTPTS,scale=480:-2,setsar=1[left];"
               "[1:v:0]setpts=PTS-STARTPTS,scale=480:-2,setsar=1[right];"
               "[left][right]hstack=inputs=2:shortest=1[out]")
    ffmpeg(*source_args(before), *source_args(after), "-filter_complex", filters, "-map", "[out]",
           "-map", "0:a:0", "-t", SAMPLE, "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", "19", "-c:a", "copy", "-movflags", "+faststart", output)
    return output


async def submit(client, key: str, stage: Path) -> Path:
    """Exactly one POST. The MP4 already contains the right speech."""
    headers = {"xi-api-key": key}
    with stage.open("rb") as stream:
        data = aiohttp.FormData()
        data.add_field("video_file", stream, filename="clip.mp4", content_type="video/mp4")
        data.add_field("model_id", MODEL)
        async with client.post(ENDPOINT, headers=headers, data=data, allow_redirects=False) as response:
            if response.status in (401, 403):
                raise DubbingError("Lipsync մուտքը մերժվեց։ " + ACCESS)
            if response.status == 402:
                raise DubbingError("Ստուգիր ElevenLabs-ի սակագինն ու հասանելի կրեդիտները։")
            if not 200 <= response.status < 300:
                raise DubbingError(f"Lipsync հարցումը մերժվեց (HTTP {response.status})։")
            task = await response.json()
    uri = ENDPOINT + "/" + identifier(task.get("lipsync_id"))
    for _ in range(90):
        state = task.get("status")
        if state == "completed":
            out = stage.with_name("synced.mp4")
            await fetch(client, (task.get("outputs") or {}).get("synced_video"), out, video=True)
            return out
        if state in ("failed", "rejected", "cancelled", "canceled"):
            raise DubbingError("Lipsync-ը չավարտվեց։ Ստուգիր նյութը, սակագինն ու մնացած կրեդիտները։")
        await asyncio.sleep(10)
        task = await read_status(client, uri, headers)
    raise DubbingError("Lipsync-ի սպասման ժամանակը լրացավ։")


async def sync(key: str, stage: Path) -> Path:
    async with asyncio.timeout(960):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180),
                                         cookie_jar=aiohttp.DummyCookieJar()) as client:
            return await submit(client, key, stage)

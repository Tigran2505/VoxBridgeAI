"""Local media path. FFmpeg is provided by the imageio-ffmpeg wheel."""
import re
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg

MAX_BYTES = 19_000_000
SHORT_SECONDS = 60
MAX_SECONDS = 120
LANGS = {
    "ru": ("🇷🇺 Русский", "rus"), "hy": ("🇦🇲 Հայերեն", "hye"),
    "en": ("🇬🇧 English", "eng"), "it": ("🇮🇹 Italiano", "ita"),
    "tr": ("🇹🇷 Türkçe", "tur"), "es": ("🇪🇸 Español", "spa"),
}


class MediaError(Exception):
    pass


def ffmpeg(*args, timeout=90):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-n", "-hide_banner",
               "-nostats", "-loglevel", "info", *map(str, args)]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=timeout,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaError("FFmpeg-ը չկարողացավ մշակել ֆայլը։") from exc
    if result.returncode:
        raise MediaError("Չստացվեց կարդալ ձայնը կամ տեսանյութը։ Ստուգիր ֆայլի ձևաչափը։")
    return result.stderr.decode("utf-8", "replace")


def source_args(src: Path):
    fmt = {".mp4": "mov", ".m4a": "mov", ".mp3": "mp3"}[src.suffix]
    return ["-protocol_whitelist", "file", "-f", fmt, "-i", src]


def extract(src: Path) -> tuple[Path, float]:
    if not 0 < src.stat().st_size <= MAX_BYTES:
        raise MediaError("Ֆայլը պետք է լինի մինչև 19 ՄԲ։")
    wav = src.with_name("speech.wav")
    report = ffmpeg(*source_args(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
                    "-t", MAX_SECONDS + 1, "-ac", 2, "-ar", 44100, "-c:a", "pcm_s16le", wav)
    duration_seconds = None
    if src.suffix == ".mp4":
        header = report.partition("Stream mapping:")[0]
        duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)", header)
        if not duration or not re.search(r"Video: (h264|hevc|mpeg4)\b", header):
            raise MediaError("Ընտրիր սովորական MP4՝ H.264, HEVC կամ MPEG-4 պատկերով։")
        h, m, s = map(float, duration.groups())
        duration_seconds = 3600*h + 60*m + s
        if duration_seconds > MAX_SECONDS:
            raise MediaError(f"Տեսանյութը {MAX_SECONDS} վայրկյանից երկար է։")
    # A decoded AAC frame can include padding beyond the end of an MP4. Remove
    # only that tail from the WAV so an exact-length clip still fits the duration cap.
    trimmed = None
    with wave.open(str(wav), "rb") as data:
        rate = data.getframerate()
        seconds = data.getnframes() / rate
        if duration_seconds is not None and 0 < seconds - duration_seconds <= 0.05:
            frames = round(duration_seconds * rate)
            params, trimmed = data.getparams(), data.readframes(frames)
            seconds = frames / rate
    if not 0.5 <= seconds <= MAX_SECONDS:
        raise MediaError(f"Ուղարկիր 0.5–{MAX_SECONDS} վայրկյան տևողությամբ ֆայլ։")
    if trimmed is not None:
        with wave.open(str(wav), "wb") as target:
            target.setparams(params)
            target.writeframes(trimmed)
    return wav, seconds


def render(src: Path, dub: Path, target: str, *, keep_original=True) -> Path:
    """Keep the original video bitstream, make the dub the first/default audio."""
    if target not in LANGS:
        raise MediaError("Անհայտ լեզու։")
    audio = ["-protocol_whitelist", "file", "-f", "flac", "-i", dub]
    if src.suffix != ".mp4":
        out = src.with_name(f"DubBot-{target}.mp3")
        ffmpeg(*audio, "-map", "0:a:0", "-t", MAX_SECONDS + 2, "-map_metadata", "-1",
               "-c:a", "libmp3lame", "-q:a", 2, out)
    else:
        out = src.with_name(f"DubBot-{target}.mp4")
        original = ["-map", "0:a:0"] if keep_original else []
        labels = ["-metadata:s:a:1", "title=Original", "-metadata:s:a:1", "handler_name=Original",
                  "-disposition:a:1", "0"] if keep_original else []
        ffmpeg(*source_args(src), *audio, "-map", "0:v:0", "-map", "1:a:0", *original,
               "-map_metadata", "-1", "-map_chapters", "-1", "-t", MAX_SECONDS + 2,
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
               "-metadata:s:a:0", f"language={LANGS[target][1]}",
               "-metadata:s:a:0", "title=AI Dub", "-metadata:s:a:0", "handler_name=AI Dub",
               "-disposition:a:0", "default", *labels, "-movflags", "+faststart", out)
    if not 100 < out.stat().st_size <= 49_000_000:
        raise MediaError("Արդյունքը դատարկ է կամ չափազանց մեծ։")
    return out

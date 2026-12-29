"""Public links, with a dedicated path for YouTube and Shorts."""
import asyncio
from dataclasses import dataclass, field
from ipaddress import ip_address, ip_network
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

import aiohttp
from aiohttp.resolver import ThreadedResolver
from yarl import URL

from media import MAX_BYTES, MAX_SECONDS, MediaError, extract, ffmpeg, source_args

HELP = ("🔗 Ուղարկիր հանրային տեսանյութի կամ այն պարունակող էջի մեկ հղում։ "
        "Կփորձեմ գտնել հոլովակը նաև էջի ներսում։ Կարող ես հղումը գրել /link հրամանից հետո։\n"
        f"Հանրային տեսանյութ՝ մինչև {MAX_SECONDS} վրկ և 19 ՄԲ։ Օգտագործիր միայն այն նյութերը, "
        "որոնք իրավունք ունես ներբեռնելու ու մշակելու։ Գաղտնի հղումներ մի՛ ուղարկիր։")
LIMIT = "Հոլովակը 19 ՄԲ-ից մեծ է։ Ուղարկիր փոքրացված MP4։"
LENGTH = f"Տեսանյութը չափազանց երկար է։ Ուղարկիր մինչև {MAX_SECONDS} վրկ և 19 ՄԲ հատված։"
NO_VIDEO = "Հղումը ներբեռնվող MP4 չի վերադարձրել։ Ուղարկիր տեսանյութը որպես ֆայլ։"
YT_ERROR = ("YouTube-ից բաց հասանելի MP4 չստացվեց։ Եթե պահանջվում է մուտք, կամ տեսանյութը "
            "սահմանափակ է, ուղարկիր քո MP4 ֆայլը։")
UNSAFE = "Ընտրիր հանրային կայքի հղում՝ առանց օգտանվան ու գաղտնաբառի։"
YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
            "youtu.be", "www.youtu.be", "www.youtube-nocookie.com"}
HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]*")
BLOCKED = tuple(map(ip_network, ("168.63.129.16/32", "64:ff9b::/96", "64:ff9b:1::/48",
                                 "2001::/32", "2002::/16", "::ffff:0:0/96")))


@dataclass(frozen=True)
class Clip:
    data: bytes = field(repr=False)
    seconds: float
    source: str


def public_url(text: str, *, google_video=False, allow_http=False) -> URL:
    # Preserve signed paths/queries. Reject numeric IP literals before aiohttp's DNS fast path.
    if not text or len(text) > 8192 or re.search(r"[\s\\\x00-\x1f\x7f]", text):
        raise MediaError(UNSAFE)
    try:
        url = URL(text, encoded=text.isascii()).with_fragment(None)
        host = (url.raw_host or "").lower()
        port = 80 if allow_http and not google_video and url.scheme == "http" else 443
        if (url.scheme != ("http" if port == 80 else "https") or url.port != port or url.raw_user is not None
                or url.raw_password is not None or not HOST.fullmatch(host)
                or host.endswith((".localhost", ".local", ".internal", ".home.arpa"))):
            raise MediaError(UNSAFE)
        if google_video and not host.endswith(".googlevideo.com"):
            raise MediaError(YT_ERROR)
        return url
    except (ValueError, UnicodeError, TypeError) as err:
        raise MediaError(UNSAFE) from err


def parse_link(text: str):
    text = text.strip()
    if text.lower().startswith(("youtube.com/", "www.youtube.com/", "youtu.be/", "m.youtube.com/")):
        text = "https://" + text
    url = public_url(text, allow_http=True)
    host = url.raw_host.lower()
    if host not in YT_HOSTS:
        return None, url
    path = url.path.strip("/").split("/")
    if host in ("youtu.be", "www.youtu.be") and len(path) == 1:
        video_id = path[0]
    elif path == ["watch"]:
        video_id = url.query.get("v", "")
    elif len(path) == 2 and path[0] in ("shorts", "embed", "v"):
        video_id = path[1]
    else:
        video_id = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise MediaError("Ուղարկիր մեկ տեսանյութի հղում։ Ալիքներն ու ամբողջ երգացանկերը չեն մշակվում։")
    # Never pass arbitrary user URLs or flags to the site extractor.
    return video_id, URL("https://www.youtube.com/watch?v=" + video_id)


def shared_link(text: str):
    """Accept one link even when a mobile Share action adds a caption."""
    urls = re.findall(r'(?i)(?<![\w])https?://[^\s<>"«»]+', text)
    if len(urls) > 1:
        raise MediaError("Ուղարկիր մեկ հղում։ Այդպես պարզ կլինի՝ որ հոլովակն ես ընտրել։")
    if urls:
        url = urls[0].rstrip(".,!?։՝»")
        if url.endswith(")") and url.count("(") < url.count(")"):
            url = url[:-1]
        return url
    plain = text.strip()
    if re.fullmatch(r"(?i)(?:[\w-]+\.)+[a-z]{2,63}(?:/[^\s]*)?", plain):
        return "https://" + plain
    return None


def global_address(value):
    addr = ip_address(value)
    return (addr.is_global and not addr.is_multicast and not addr.is_reserved
            and not addr.is_loopback and not addr.is_link_local and not addr.is_unspecified
            and not any(addr in block for block in BLOCKED))


class PublicResolver(ThreadedResolver):
    """Only pass checked DNS answers directly to the connection layer."""
    async def resolve(self, host, port=0, family=socket.AF_INET):
        records = await super().resolve(host, port, family)
        if not records or any(not global_address(row["host"]) for row in records):
            raise MediaError(UNSAFE)
        return records


def youtube_metadata(video_id, *, seconds_limit=MAX_SECONDS):
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise MediaError(YT_ERROR)
    # Metadata only, no user config, browser credentials, playlists, or downloaded plugins.
    args = [sys.executable, "-I", "-B", "-m", "yt_dlp", "--ignore-config", "--no-plugin-dirs",
            "--no-playlist", "--no-cache-dir", "--no-warnings", "--no-geo-bypass",
            "--socket-timeout", "12", "--retries", "1", "--extractor-retries", "1",
            "--skip-download", "--dump-single-json", "--no-remote-components"]
    if shutil.which("node"):
        args.extend(["--js-runtimes", "node"])
    try:
        result = subprocess.run([*args, "--", "https://www.youtube.com/watch?v=" + video_id],
                                capture_output=True, stdin=subprocess.DEVNULL, timeout=80,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise MediaError(YT_ERROR)
        info = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as err:
        raise MediaError(YT_ERROR) from err
    if info.get("id") != video_id or info.get("is_live") or info.get("_type") in ("playlist", "multi_video"):
        raise MediaError(YT_ERROR)
    if float(info.get("duration") or 0) > seconds_limit:
        raise MediaError(LENGTH if seconds_limit == MAX_SECONDS else "Առավելագույնը 3 ժամ է։")
    return info


def select_sources(info, *, byte_limit=MAX_BYTES):
    """Pick an MP4 with sound or MP4 + M4A, in descending quality within the budget."""
    formats = [f for f in info.get("formats", []) if f.get("protocol") == "https"
               and f.get("url") and not f.get("has_drm") and not f.get("fragments")]
    audio = [f for f in formats if f.get("ext") == "m4a" and f.get("vcodec") == "none"
             and f.get("acodec") not in ("none", None)]
    candidates = []
    for f in formats:
        if f.get("ext") != "mp4" or not str(f.get("vcodec")).startswith(("avc1", "h264")):
            continue
        if max(f.get("width") or 0, f.get("height") or 0) > 1920:
            continue
        if f.get("acodec") not in (None, "none"):
            candidates.append((f,))
        else:
            candidates.extend((f, a) for a in audio)

    def rank(parts):
        v = parts[0]
        return ((v.get("width") or 0) * (v.get("height") or 0), -len(parts), parts[-1].get("abr") or 0)

    for parts in sorted(candidates, key=rank, reverse=True):
        size = sum(p.get("filesize") or p.get("filesize_approx") or 0 for p in parts)
        if size > byte_limit:
            continue
        return [(public_url(p["url"], google_video=True), (p.get("http_headers") or {}).get("User-Agent"))
                for p in parts]
    if candidates and byte_limit > MAX_BYTES:
        raise MediaError("Ֆայլը չափազանց մեծ է։ Փորձիր ավելի ցածր որակ։")
    raise MediaError(LIMIT if candidates else YT_ERROR)


async def fetch_part(client, url, dest, budget, *, youtube=False, user_agent=None):
    """Manual redirects. Never forward authentication or store an oversized response."""
    headers = {"Accept-Encoding": "identity"}
    if user_agent and re.fullmatch(r"[ -~]{1,512}", user_agent):
        headers["User-Agent"] = user_agent
    for _ in range(5):
        url = public_url(str(url), google_video=youtube)
        async with client.get(url, headers=headers, allow_redirects=False) as response:
            if response.status in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    raise MediaError(NO_VIDEO)
                url = url.join(URL(location, encoded=True))
                continue
            if response.status != 200:
                raise MediaError(YT_ERROR if youtube else NO_VIDEO)
            if response.content_length and response.content_length > budget:
                raise MediaError(LIMIT)
            if response.content_type.startswith("text/"):
                raise MediaError(NO_VIDEO)
            with dest.open("xb") as out:
                async for chunk in response.content.iter_chunked(65536):
                    if out.tell() + len(chunk) > budget:
                        raise MediaError(LIMIT)
                    out.write(chunk)
            with dest.open("rb") as inp:
                if inp.read(12)[4:8] != b"ftyp":
                    raise MediaError(NO_VIDEO)
            return dest.stat().st_size
    raise MediaError("Հղումը շատ վերահղումներ ունի։ Ուղարկիր MP4 ֆայլը։")


def inspect_parts(folder, two_tracks, source):
    src = folder / "clip.mp4"
    if two_tracks:
        ffmpeg(*source_args(folder/"video.mp4"), *source_args(folder/"audio.m4a"),
               "-map", "0:V:0", "-map", "1:a:0", "-c", "copy", "-map_metadata", "-1",
               "-map_chapters", "-1", "-movflags", "+faststart", "-fs", MAX_BYTES + 1, src)
    _, seconds = extract(src)
    return Clip(src.read_bytes(), seconds, source)


async def import_clip(text: str) -> Clip:
    try:
        video_id, url = parse_link(text)
        if not video_id:
            from web_video import import_page
            return await import_page(url)
        sources = select_sources(await asyncio.to_thread(youtube_metadata, video_id))
        with TemporaryDirectory(prefix="vox-link-") as tmp:
            folder = Path(tmp)
            paths = ["video.mp4", "audio.m4a"] if len(sources) == 2 else ["clip.mp4"]
            budget = MAX_BYTES
            connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False, force_close=True)
            async with aiohttp.ClientSession(
                connector=connector, timeout=aiohttp.ClientTimeout(total=60, sock_connect=12, sock_read=20),
                cookie_jar=aiohttp.DummyCookieJar(), trust_env=False, auto_decompress=False,
            ) as client:
                async with asyncio.timeout(90):
                    for (part, ua), path in zip(sources, paths, strict=True):
                        budget -= await fetch_part(client, part, folder/path, budget,
                                                   youtube=bool(video_id), user_agent=ua)
            return await asyncio.to_thread(inspect_parts, folder, len(sources)==2, "YouTube" if video_id else "MP4")
    except MediaError:
        raise
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError) as exc:
        raise MediaError("Չստացվեց ներբեռնել հոլովակը։ Ստուգիր հղումը կամ ուղարկիր MP4 ֆայլը։") from exc

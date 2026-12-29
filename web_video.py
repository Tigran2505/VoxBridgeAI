"""Find short videos on public pages. No remote URLs are ever passed to FFmpeg."""
import asyncio
from collections import deque
import io
import json
from html.parser import HTMLParser
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event

import aiohttp
from yarl import URL

from media import MAX_BYTES, MAX_SECONDS, MediaError, ffmpeg, extract, source_args
from video_links import (Clip, LENGTH, LIMIT, UNSAFE, PublicResolver, YT_HOSTS, import_clip,
                         public_url)

NO_CLIP = "Էջում ներբեռնվող և ձայն ունեցող տեսանյութ չգտա։"
CLOSED = "Կայքը մերժեց ներբեռնումը կամ մուտք է պահանջում։"
CHALLENGE = "Կայքը պահանջում է Cloudflare-ի ստուգում։ Բոտը չի կարող այն անցնել։"
PROTECTED = "Պաշտպանված տեսանյութերը և ուղիղ եթերները հասանելի չեն։"
TIMEOUT = "Կայքը ժամանակին չպատասխանեց։"
PAGE_LIMIT = 2_500_000
EXTRACTOR_TIMEOUT = 90  # Includes cold imports on slow disks, inside import_page's 130 s cap.
USER_AGENT = "Mozilla/5.0 (compatible; VoxBridgeAI/1.0)"


def checked(addr, base=None):
    if not isinstance(addr, str) or re.search(r"[\s\\\x00-\x1f\x7f]", addr):
        raise MediaError(UNSAFE)
    try:
        if base:
            addr = str(base.join(URL(addr, encoded=addr.isascii())))
        return public_url(addr, allow_http=True)
    except (ValueError, UnicodeError) as e:
        raise MediaError(UNSAFE) from e


def check_duration(value):
    """Check advertised seconds and schema.org time durations before fetching a movie."""
    text = str(value).strip().upper()
    if re.fullmatch(r"\d{1,10}(?:\.\d+)?", text):
        seconds = float(text)
    else:
        match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", text)
        if not match:
            return
        h, m, s = (float(n or 0) for n in match.groups())
        seconds = h * 3600 + m * 60 + s
    if seconds > MAX_SECONDS:
        raise MediaError(LENGTH)


class Sources(HTMLParser):
    """Prefer actual video sources to social preview metadata and embedded players."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.files, self.players = [], []
        self.in_video = self.in_json = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "video":
            self.in_video = True
        if tag == "script":
            self.in_json = a.get("type") == "application/ld+json"
        if tag == "video" or (tag == "source" and self.in_video):
            self.files.append(a.get("src") or a.get("data-src"))
        if tag == "meta":
            name = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if name in ("og:video:duration", "video:duration", "duration"):
                check_duration(a.get("content"))
            if name in ("og:video", "og:video:url", "og:video:secure_url", "twitter:player:stream"):
                self.files.append(a.get("content"))
            if name == "twitter:player":
                self.players.append(a.get("content"))
        if tag in ("iframe", "embed"):
            self.players.append(a.get("data-src") or a.get("src"))
        if tag == "a" and re.search(r"\.(mp4|mov|webm|m3u8)(?:[?#]|$)", a.get("href") or "", re.I):
            self.files.append(a.get("href"))

    def handle_endtag(self, tag):
        if tag == "video":
            self.in_video = False
        if tag == "script":
            self.in_json = False

    def handle_data(self, data):
        if not self.in_json:
            return
        try:
            stack = [json.loads(data)]
        except (ValueError, RecursionError):
            return
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if item.get("@type") == "VideoObject":
                    check_duration(item.get("duration"))
                    self.files.append(item.get("contentUrl"))
                    self.players.append(item.get("embedUrl"))
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)

    def urls(self, base):
        seen = {base}
        for value in self.files + self.players:
            if not value:
                continue
            try:
                url = checked(value, base)
            except MediaError:
                continue
            if url not in seen:
                seen.add(url)
                yield url
            if len(seen) >= 7:
                return


class Web:
    """Every request, including extractor metadata and redirects, uses the same public resolver."""
    def __init__(self, client):
        self.client = client
        self.left = 3 * MAX_BYTES
        self.requests_left = 90

    async def get(self, addr, *, limit=MAX_BYTES, method="GET", headers=None, data=None, metadata=False):
        url = checked(str(addr))
        if method not in ("GET", "HEAD", "POST") or (data and (not isinstance(data, bytes) or len(data)>65536)):
            raise MediaError(UNSAFE)
        safe = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        for k, v in (headers or {}).items():
            if k.lower() in ("user-agent", "accept", "accept-language", "content-type") and isinstance(v,str):
                if re.fullmatch(r"[ -~]{1,600}",v):
                    safe[k] = v
        for _ in range(6):
            self.requests_left -= 1
            if self.requests_left < 0 or self.left <= 0:
                raise MediaError(LIMIT)
            async with self.client.request(method, url, data=data, headers=safe, allow_redirects=False) as r:
                if r.status in (301,302,303,307,308):
                    next_url = checked(r.headers.get("Location"), url)
                    if method == "POST":
                        if r.status in (307,308) and next_url.origin() != url.origin():
                            raise MediaError(UNSAFE)
                        if r.status in (301,302,303):
                            method, data = "GET", None
                    url = next_url
                    continue
                if not metadata and r.headers.get("cf-mitigated") == "challenge":
                    raise MediaError(CHALLENGE)
                if not metadata and r.status in (401,403,429,451):
                    raise MediaError(CLOSED)
                if not metadata and r.status not in (200,206):
                    raise MediaError("Հղումը չի բացվում կամ ժամկետն անցել է։")
                if r.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
                    raise MediaError(NO_CLIP)
                cap = min(limit, self.left)
                if r.content_type == "text/html":
                    cap = min(cap, PAGE_LIMIT)
                if method != "HEAD" and r.content_length and r.content_length > cap:
                    raise MediaError(LIMIT)
                raw = bytearray()
                async for chunk in r.content.iter_chunked(65536):
                    self.left -= len(chunk)
                    if len(raw)+len(chunk) > cap:
                        raise MediaError(LIMIT)
                    raw.extend(chunk)
                return url, bytes(raw), r.status, dict(r.headers)
        raise MediaError("Կայքը չափազանց շատ վերահղումներ է անում։")


async def site_formats(web, url):
    """Keep cold yt-dlp initialization off Telegram's event loop."""
    stopped = Event()
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(EXTRACTOR_TIMEOUT):
            return await asyncio.to_thread(_lookup_formats, web, url, loop, stopped)
    except TimeoutError as exc:
        raise MediaError(TIMEOUT) from exc
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(NO_CLIP) from exc
    finally:
        stopped.set()


def _lookup_formats(web, url, loop, stopped):
    """Run the extractor in a worker. Only Web.get may access a remote page."""
    from yt_dlp import YoutubeDL
    from yt_dlp.networking import Request, Response
    from yt_dlp.networking.exceptions import HTTPError, RequestError
    if stopped.is_set():
        raise MediaError(TIMEOUT)
    timed_out = False

    class Reader(YoutubeDL):
        def urlopen(self, req):
            nonlocal timed_out
            if stopped.is_set():
                raise RequestError("Closed")
            if isinstance(req, str):
                req = Request(req)
            if not isinstance(req, Request):
                raise RequestError("Invalid URL request")
            job = asyncio.run_coroutine_threadsafe(web.get(
                req.url, limit=PAGE_LIMIT, headers=req.headers, method=req.method,
                data=req.data, metadata=True), loop)
            try:
                target, raw, status, hdr = job.result(timeout=15)
            except Exception as error:
                timed_out |= isinstance(error, TimeoutError)
                job.cancel()
                raise RequestError("Public stream not available") from error
            result = Response(io.BytesIO(raw),str(target),hdr,status=status)
            if status >= 400:
                raise HTTPError(result)
            return result

    class Silent:
        def debug(self,*args,**kwargs):
            pass
        info = warning = error = debug

    options = dict(quiet=True, no_warnings=True, noprogress=True, noplaylist=True,
                   playlistend=1, extract_flat=False, cachedir=False, geo_bypass=False,
                   proxy="", enable_file_urls=False, skip_download=True, js_runtimes={},
                   remote_components=[], retries=0, extractor_retries=0, socket_timeout=12,
                   logger=Silent())
    try:
        with Reader(options) as reader:
            info = reader.extract_info(str(url), download=False)
    except Exception as exc:
        if timed_out:
            raise MediaError(TIMEOUT) from exc
        raise
    if not info or info.get("_type") in ("playlist","multi_video") or info.get("is_live"):
        raise MediaError(NO_CLIP)
    if float(info.get("duration") or 0) > MAX_SECONDS:
        raise MediaError(LENGTH)
    return info.get("formats") or [info]


def choices(formats):
    allowed = [f for f in formats if f.get("url") and not f.get("has_drm")
               and f.get("protocol") in ("https","http","m3u8_native","m3u8",None)]
    audio = [f for f in allowed if f.get("vcodec") == "none" and f.get("ext") == "m4a"]
    groups = []
    for stream in allowed:
        if stream.get("vcodec") == "none" or stream.get("ext") in ("mp3","m4a","mhtml"):
            continue
        if stream.get("acodec") == "none":
            if audio and stream.get("ext") == "mp4":
                groups.append((stream,audio[-1]))
        else:
            groups.append((stream,))
    groups.sort(key=lambda g: (len(g)==1, g[0].get("ext")=="mp4", g[0].get("height") or 0),reverse=True)
    too_big = False
    for group in groups:
        if sum(f.get("filesize") or 0 for f in group) > MAX_BYTES:
            too_big = True
            continue
        yield group
    if too_big:
        raise MediaError(LIMIT)


async def vod(web, url, manifest, depth=0):
    """Accept bounded, clear, finite HLS. Fetch each part ourselves; no remote FFmpeg inputs."""
    lines = [s.strip() for s in manifest.decode("utf-8-sig",errors="replace").splitlines() if s.strip()]
    if any(line.startswith(("#EXT-X-KEY:", "#EXT-X-SESSION-KEY:", "#EXT-X-BYTERANGE:")) for line in lines):
        raise MediaError(PROTECTED)
    variants = []
    for n,line in enumerate(lines[:-1]):
        if line.startswith("#EXT-X-STREAM-INF:") and not lines[n+1].startswith("#") and "AUDIO=" not in line:
            rate = re.search(r"BANDWIDTH=(\d+)",line)
            variants.append((int(rate.group(1)) if rate else 0,lines[n+1]))
    if variants and depth == 0:
        _, path = min(variants,key=lambda pair:abs(1500000-pair[0]))
        target, sub, *_ = await web.get(checked(path,url),limit=PAGE_LIMIT)
        return await vod(web,target,sub,1)
    if "#EXT-X-ENDLIST" not in lines:
        raise MediaError(PROTECTED)
    secs=sum(float(line.split(":",1)[1].split(",",1)[0]) for line in lines if line.startswith("#EXTINF:"))
    if secs>MAX_SECONDS:
        raise MediaError(LENGTH)
    files=[]
    for line in lines:
        if line.startswith("#EXT-X-MAP:"):
            init=re.search(r'URI="([^"]+)"',line)
            if not init or "BYTERANGE" in line:
                raise MediaError(NO_CLIP)
            files.append(init.group(1))
        elif not line.startswith("#"):
            files.append(line)
    if not 0 < secs <= MAX_SECONDS or not 1 <= len(files) <= 65:
        raise MediaError(NO_CLIP)
    data = bytearray()
    for path in files:
        _, piece, *_ = await web.get(checked(path,url),limit=MAX_BYTES-len(data))
        data.extend(piece)
    return bytes(data)


def normalize(raw, sound, label):
    """Validate audio and duration locally; convert supported streams without silently clipping."""
    if len(raw)+len(sound)>MAX_BYTES:
        raise MediaError(LIMIT)
    with TemporaryDirectory(prefix="vox-web-") as tmp:
        folder=Path(tmp)
        src=folder/"clip.mp4"
        if raw[4:8] == b"ftyp" and not sound:
            src.write_bytes(raw)
        else:
            if raw[:4] == b"\x1aE\xdf\xa3":
                fmt="matroska"
            elif raw[:1] == b"G" and raw[188:189] == b"G":
                fmt="mpegts"
            elif raw[4:8] in (b"ftyp",b"moov",b"mdat",b"wide"):
                fmt="mov"
            else:
                raise MediaError(NO_CLIP)
            part=folder/"video.bin"
            part.write_bytes(raw)
            other=[]
            if sound:
                audio=folder/"sound.m4a"
                audio.write_bytes(sound)
                other=source_args(audio)
            ffmpeg("-protocol_whitelist","file","-f",fmt,"-i",part,*other,
                   "-map","0:V:0","-map","1:a:0" if sound else "0:a:0",
                   "-map_metadata","-1","-map_chapters","-1","-t",MAX_SECONDS+1,
                   "-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p",
                   "-c:a","aac","-movflags","+faststart","-fs",MAX_BYTES+1,src)
        _, seconds=extract(src)
        return Clip(src.read_bytes(), seconds, label)


async def resolve_page(web, addr):
    """Bound discovery to one video, one level of players, and a few alternatives."""
    url, raw, *_ = await web.get(addr)
    if url.raw_host.lower() in YT_HOSTS:
        return await import_clip(str(url))

    async def decode(link, data, sound=b""):
        if data.lstrip().startswith(b"#EXTM3U"):
            data=await vod(web,link,data)
        return await asyncio.to_thread(normalize,data,sound,link.raw_host)

    if raw[4:8] in (b"ftyp",b"moov",b"mdat",b"wide") or raw.startswith((b"\x1aE\xdf\xa3",b"#EXTM3U")):
        return await decode(url,raw)

    def discover(page, data):
        parser = Sources()
        parser.feed(data[:PAGE_LIMIT].decode("utf-8-sig",errors="replace"))
        parser.close()
        return list(parser.urls(page))

    pending = deque((link, 0) for link in discover(url, raw))
    seen = {url}
    error = NO_CLIP
    while pending and len(seen) < 10:
        candidate, depth = pending.popleft()
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            if candidate.raw_host.lower() in YT_HOSTS:
                return await import_clip(str(candidate))
            target, body, *_=await web.get(candidate)
            if target.raw_host.lower() in YT_HOSTS:
                return await import_clip(str(target))
            if body.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<"):
                if depth == 0:
                    children = discover(target, body)
                    pending.extendleft((child, 1) for child in reversed(children))
                continue
            return await decode(target,body)
        except MediaError as exc:
            if str(exc) in (LENGTH, PROTECTED, CHALLENGE):
                raise
            if str(exc) in (LIMIT, CLOSED):
                error=str(exc)
        except (aiohttp.ClientError,OSError,TimeoutError,ValueError):
            continue
    try:
        formats = await site_formats(web, url)
        for index,group in enumerate(choices(formats)):
            if index>=4:
                break
            try:
                video=group[0]
                target, data, *_=await web.get(checked(video["url"]),headers=video.get("http_headers"))
                sound=b""
                if len(group)==2:
                    _,sound,*_=await web.get(checked(group[1]["url"]),limit=MAX_BYTES-len(data),
                                               headers=group[1].get("http_headers"))
                return await decode(target,data,sound)
            except MediaError as exc:
                if str(exc) in (LENGTH, PROTECTED, CHALLENGE):
                    raise
                if str(exc) in (LIMIT, CLOSED):
                    error=str(exc)
            except (aiohttp.ClientError,OSError,TimeoutError,ValueError):
                continue
    except MediaError as exc:
        if error == NO_CLIP or str(exc) in (LENGTH, PROTECTED, CHALLENGE):
            error=str(exc)
    raise MediaError(error)


async def import_page(url):
    connector=aiohttp.TCPConnector(resolver=PublicResolver(),force_close=True,use_dns_cache=False)
    try:
        async with aiohttp.ClientSession(connector=connector,trust_env=False,auto_decompress=False,
                cookie_jar=aiohttp.DummyCookieJar(),
                timeout=aiohttp.ClientTimeout(total=35,sock_connect=10,sock_read=15)) as client:
            async with asyncio.timeout(130):
                return await resolve_page(Web(client),url)
    except TimeoutError as exc:
        raise MediaError(TIMEOUT) from exc

"""Offline tests for public pages, redirects, media alternatives and failure UX."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch
from aiogram import Bot, Dispatcher
from aiogram.types import Message, Update
from yarl import URL

import bot
import clip_tool
import video_links as links
import web_video as web
from media import MediaError, ffmpeg
from test_video_links import MockResponse, SAMPLE


class Client:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def request(self, method, url, **kw):
        self.calls.append((method,str(url),kw))
        if str(url) not in self.routes:
            raise AssertionError("Unplanned request: "+str(url))
        item=self.routes[str(url)]
        if isinstance(item,MockResponse):
            return item
        return MockResponse(body=item)


BASE = "https://example.org/article"


class LocalCut(TestCase):
    def test_times(self):
        for value, expected in (("00:12:30", 750), ("750", 750), ("1:02:03", 3723), ("0:05", 5)):
            self.assertEqual(clip_tool.parse_start(value), expected)
        for bad in ("-1", "12:66", "0:60:00", "bad", ""):
            with self.assertRaises(MediaError):
                clip_tool.parse_start(bad)

    def test_extract_minute_without_overwrite(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "Երկար ֆայլ.mkv"
            out = Path(tmp) / "clip.mp4"
            ffmpeg("-f", "lavfi", "-i", "color=s=120x160:r=15:d=66",
                   "-f", "lavfi", "-i", "sine=duration=66", "-c:v", "libx264", "-c:a", "aac", src)
            original = src.read_bytes()
            self.assertAlmostEqual(clip_tool.make_clip(src, out, 4, 60), 60, delta=.04)
            self.assertLessEqual(out.stat().st_size, web.MAX_BYTES)
            output = out.read_bytes()
            with self.assertRaises(MediaError):
                clip_tool.make_clip(src, out, 0, 15)
            self.assertEqual(out.read_bytes(), output)
            self.assertEqual(src.read_bytes(), original)
            long = Path(tmp) / "long.mp4"
            self.assertAlmostEqual(clip_tool.make_clip(src, long, 0, 65), 65, delta=.04)
            for start, seconds in ((0, 121), (65, 30)):
                bad = Path(tmp) / "bad.mp4"
                with self.assertRaises(MediaError):
                    clip_tool.make_clip(src, bad, start, seconds)
                self.assertFalse(bad.exists())


class Extract(TestCase):
    def test_visible_link_or_bare_domain(self):
        self.assertEqual(links.shared_link("Watch here "+BASE+" 🙂"),BASE)
        self.assertEqual(links.shared_link("hey ("+BASE+")"),BASE)
        self.assertEqual(links.shared_link("vimeo.com/123"),"https://vimeo.com/123")
        self.assertIsNone(links.shared_link("hello there"))
        with self.assertRaises(MediaError):
            links.shared_link(BASE+" "+BASE)

    def test_candidates(self):
        parser=web.Sources()
        parser.feed('''<video><source src="/v.mp4?x=2&amp;a=4"></video>
                    <meta property="og:video" content="https://127.0.0.1/bad">
                    <script type="application/ld+json">{"@type":"VideoObject","contentUrl":"short.mp4"}</script>
                    <iframe src="//www.youtube.com/embed/DTi8wZ1a1TA"></iframe>''')
        self.assertEqual([str(s) for s in parser.urls(URL(BASE))],
                ["https://example.org/v.mp4?x=2&a=4","https://example.org/short.mp4",
                 "https://www.youtube.com/embed/DTi8wZ1a1TA"])

    def test_no_protected_formats(self):
        items=[{"url":BASE,"protocol":"https","has_drm":True},
               {"url":BASE,"protocol":"rtmp"},{"url":BASE,"vcodec":"none"}]
        self.assertEqual(list(web.choices(items)),[])

    def test_local_webm(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"v.webm"
            ffmpeg("-f","lavfi","-i","testsrc2=size=160x120:d=1:r=15",
                   "-f","lavfi","-i","sine=duration=1","-c:v","libvpx-vp9","-c:a","libopus",path)
            clip=web.normalize(path.read_bytes(),b"","Test")
            self.assertEqual(clip.data[4:8],b"ftyp")
            self.assertAlmostEqual(clip.seconds,1,delta=.1)


class WebFlow(IsolatedAsyncioTestCase):
    async def test_lazy_player_and_relative_source(self):
        client=Client({
            BASE:b'<iframe src="about:blank" data-src="/embed/player"></iframe>',
            'https://example.org/embed/player':b'<html><video src="../actual.mp4"></video></html>',
            'https://example.org/actual.mp4':SAMPLE})
        with patch.object(web, "normalize", return_value="clip") as convert:
            self.assertEqual(await web.resolve_page(web.Web(client), URL(BASE)), "clip")
            self.assertEqual(convert.call_args.args[0], SAMPLE)
        self.assertEqual(len(client.calls), 3)

    async def test_self_referencing_player_stops(self):
        client=Client({BASE:b'<iframe src="/play"></iframe>',
                       "https://example.org/play":b'<iframe src="/article"></iframe>'})
        with patch.object(web, "site_formats", return_value=[]), self.assertRaises(MediaError):
            await web.resolve_page(web.Web(client), URL(BASE))
        self.assertEqual(len(client.calls), 2)

    async def test_reject_movie_before_downloading_or_selecting_a_trailer(self):
        for metadata in (b'<meta property="video:duration" content="5400">',
                         b'<meta itemprop="duration" content="PT2M0.5S">',
                         b'<script type="application/ld+json">'
                         b'{"@type":"VideoObject","duration":"PT2H15M"}</script>'):
            client=Client({BASE:metadata+b'<video src="/trailer.mp4"></video>'})
            with self.assertRaises(MediaError) as err:
                await web.resolve_page(web.Web(client), URL(BASE))
            self.assertEqual(str(err.exception), links.LENGTH)
            self.assertEqual(len(client.calls), 1)
        web.check_duration("PT2M")
        web.check_duration("60")

    async def test_challenge_message_without_retry(self):
        response=MockResponse(403)
        response.headers["cf-mitigated"]="challenge"
        client=Client({BASE:response})
        with self.assertRaises(MediaError) as err:
            await web.resolve_page(web.Web(client), URL(BASE))
        self.assertEqual(str(err.exception), web.CHALLENGE)
        self.assertEqual(len(client.calls), 1)

    async def test_bad_then_good_video(self):
        routes = {BASE:b'<video><source src="/bad"><source src="good.mp4"></video>',
                  'https://example.org/bad':MockResponse(404),
                  'https://example.org/good.mp4':SAMPLE}
        client=Client(routes)
        with patch.object(web,"normalize",return_value="ok") as local:
            self.assertEqual(await web.resolve_page(web.Web(client),URL(BASE)),"ok")
            self.assertEqual(local.call_args.args[0],SAMPLE)
            self.assertEqual(len(client.calls),3)

    async def test_extractor_timeout_stops_worker_without_retry(self):
        started = asyncio.Event()
        state = []

        def slow_lookup(web_client, url, loop, stopped):
            state.append(stopped)
            loop.call_soon_threadsafe(started.set)
            stopped.wait(3)
            return []

        with patch.object(web, "_lookup_formats", side_effect=slow_lookup) as lookup:
            task = asyncio.create_task(web.site_formats(web.Web(Client({})), URL(BASE)))
            await asyncio.wait_for(started.wait(), 3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            lookup.assert_called_once()
            self.assertTrue(state[0].is_set())
        with patch.object(web, "_lookup_formats", side_effect=TimeoutError):
            with self.assertRaises(MediaError) as caught:
                await web.site_formats(web.Web(Client({})), URL(BASE))
            self.assertEqual(str(caught.exception), web.TIMEOUT)

    async def test_page_extractor(self):
        # The real yt-dlp generic extractor runs here with only in-memory responses.
        routes = {BASE:b'<!DOCTYPE html><html><head><title>test page</title></head>'
                        b'<body><video src="https://example.org/sample.mp4" controls></video></body></html>',
                  'https://example.org/sample.mp4':SAMPLE}
        r=MockResponse(body=routes[BASE])
        r.headers={"Content-Type":"text/html; charset=utf-8"}
        routes[BASE]=r
        client=Client(routes)
        formats=await web.site_formats(web.Web(client),URL(BASE))
        self.assertTrue(any("sample.mp4" in f.get('url','') for f in formats))
        self.assertTrue(client.calls)

    async def test_redirects_and_limits(self):
        for target in ["http://127.0.0.1/a","https://[::1]/x","file:///C:/y","http://169.254.169.254/z"]:
            c=Client({BASE:MockResponse(302, target)})
            with self.assertRaises(MediaError):
                await web.Web(c).get(BASE)
            self.assertEqual(len(c.calls),1)
        for code in [403,404,429]:
            with self.assertRaises(MediaError):
                await web.Web(Client({BASE:MockResponse(code)})).get(BASE)
        with self.assertRaises(MediaError):
            await web.Web(Client({BASE:SAMPLE})).get(BASE,limit=10)

    async def test_clear_hls_only(self):
        data=b'#EXTM3U\n#EXTINF:2,\nx.ts\n#EXTINF:2,\ny.ts\n#EXT-X-ENDLIST'
        client=Client({'https://example.org/x.ts':b"a",'https://example.org/y.ts':b"b"})
        self.assertEqual(await web.vod(web.Web(client), URL(BASE), data), b"ab")
        for bad in (data.replace(b"#EXT-X-ENDLIST",b""), data.replace(b"2,",b"121,"),
                    b'#EXT-X-KEY:METHOD=AES-128\n'+data, data.replace(b"x.ts",b"http://localhost/x")):
            with self.assertRaises(MediaError):
                await web.vod(web.Web(client),URL(BASE),bad)
        self.assertEqual(len(client.calls),2)

    async def test_missing_video_message_and_action(self):
        dp=Dispatcher()
        dp.include_router(bot.handlers(bot.Settings(7,"fake",True,1)))
        msg={"message_id":5,"date":1730000000,"chat":{"id":7,"type":"private"},
             "from":{"id":7,"first_name":"Test","is_bot":False},"text":"Watch this "+BASE}
        async with Bot("123:fake") as api:
            with patch.object(api.session,"make_request",new_callable=AsyncMock) as network, \
                 patch.object(links,"import_clip",side_effect=MediaError(web.NO_CLIP)) as read, \
                 patch.object(bot,"reserve") as quota, patch.object(bot,"dub") as paid:
                network.return_value=Message.model_validate(msg).as_(api)
                await dp.feed_update(api,Update(update_id=1,message=msg))
                read.assert_awaited_once_with(BASE)
                error=network.await_args.args[1]
                self.assertIn("Չկարողացա",error.text)
                self.assertIn(web.NO_CLIP,error.text)
                for n,row in enumerate(error.reply_markup.inline_keyboard,2):
                    click={"id":str(n),"from":msg["from"],"message":msg,"chat_instance":"c",
                           "data":row[0].callback_data}
                    await dp.feed_update(api,Update(update_id=n,callback_query=click))
                    reply=network.await_args.args[1]
                    self.assertTrue(reply.show_alert)
                    self.assertLessEqual(len(reply.text),200)
                self.assertEqual(n,4)
                quota.assert_not_called()
                paid.assert_not_called()

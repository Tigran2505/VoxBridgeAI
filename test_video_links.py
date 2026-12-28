"""No keys, external requests, or live Telegram messages."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

from aiogram import Bot, Dispatcher
from aiogram.types import Message, Update
from yarl import URL

import bot
from dubbing import reserve
from media import MediaError, ffmpeg
import video_links as links

ID = "BaW_jenozKc"
SHORT = "https://youtube.com/shorts/" + ID + "?feature=share"
SAMPLE = b"\0\0\0\x18ftypmp42" + b"x"*60


class Parsing(TestCase):
    def test_links(self):
        for url in (SHORT, "https://www.youtube.com/watch?v="+ID+"&list=something",
                    "youtu.be/"+ID+"?t=4s","https://m.youtube.com/watch?v="+ID,
                    "https://www.youtube.com/embed/"+ID):
            v, link=links.parse_link(url)
            self.assertEqual(v, ID)
            self.assertEqual(str(link), "https://www.youtube.com/watch?v="+ID)
        self.assertEqual(str(links.parse_link("https://example.org/a?x=%2B%2F")[1]),
                         "https://example.org/a?x=%2B%2F")

    def test_rejected_links(self):
        self.assertEqual(links.parse_link("http://example.org/a")[1].scheme, "http")
        for url in ("http://127.0.0.1/a", "file:///C:/x", "https://127.0.0.1/x",
                    "https://[::1]/x", "https://localhost/x", "https://host.local/x",
                    "https://user@example.org/a", "https://example.org:8443/a",
                    "https://youtube.com/playlist?list=1", "https://youtu.be/short",
                    SHORT+" 2", "https://example.org\\@other.com/x"):
            with self.subTest(url=url), self.assertRaises(MediaError):
                links.parse_link(url)
        for address in ["127.0.0.1","169.254.169.254","10.2.3.4","192.168.1.2",
                        "100.64.0.1","::1","fd00::1","::ffff:127.0.0.1","224.1.1.1","168.63.129.16"]:
            self.assertFalse(links.global_address(address))
        self.assertTrue(links.global_address("8.8.8.8"))

    def test_adaptive_video(self):
        video=dict(ext="mp4",protocol="https",vcodec="avc1",acodec="none",height=720,width=1280,
                   url="https://r1.googlevideo.com/x",filesize=10000)
        audio=dict(ext="m4a",protocol="https",vcodec="none",acodec="mp4a",
                   url="https://r2.googlevideo.com/x",filesize=1000)
        joint=dict(video, acodec="mp4a",height=360,width=640)
        self.assertEqual(len(links.select_sources({"formats":[audio,video,joint]})),2)
        self.assertEqual(len(links.select_sources({"formats":[dict(video,filesize=22_000_000),joint,audio]})),1)
        for f in (dict(joint,has_drm=True),dict(joint,url="https://example.org/file"),video):
            with self.assertRaises(MediaError):
                links.select_sources({"formats":[f]})

    def test_real_ffmpeg_tracks(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ffmpeg("-f","lavfi","-i","testsrc2=s=120x160:r=15:d=1","-c:v","libx264",folder/"video.mp4")
            ffmpeg("-f","lavfi","-i","sine=duration=1","-c:a","aac",folder/"audio.m4a")
            result=links.inspect_parts(folder,True,"YouTube")
            self.assertAlmostEqual(result.seconds,1,delta=.04)
            self.assertEqual(result.data[4:8],b'ftyp')
            self.assertEqual(result.data,(folder/"clip.mp4").read_bytes())


class MockResponse:
    def __init__(self,status=200,location="",body=SAMPLE):
        self.status=status
        self.headers={"Location":location}
        self.content_length=None
        self.content_type="video/mp4"
        self.content=self
        self.body=body

    async def __aenter__(self):
        return self

    async def __aexit__(self,*args):
        pass

    async def iter_chunked(self,size):
        yield self.body[:5]
        yield self.body[5:]


class Flow(IsolatedAsyncioTestCase):
    async def test_no_private_redirect_or_unbounded_body(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"clip.mp4"
            url = URL("https://example.org/file")
            client=SimpleNamespace(get=lambda *a,**kw:MockResponse(302,"https://127.0.0.1/x"))
            with self.assertRaises(MediaError):
                await links.fetch_part(client,url,p,200)
            self.assertFalse(p.exists())
            client.get=lambda *a,**kw:MockResponse()
            with self.assertRaises(MediaError):
                await links.fetch_part(client,url,p,30)
            self.assertLessEqual(p.stat().st_size,30)
            seq=iter([MockResponse(302,"/direct"),MockResponse()])
            client.get=lambda *a,**kw:next(seq)
            self.assertEqual(await links.fetch_part(client,url,p.with_name("new.mp4"),200),len(SAMPLE))
            with patch.object(links.ThreadedResolver, "resolve", new_callable=AsyncMock,
                              return_value=[{"host":"8.8.8.8"},{"host":"192.168.1.9"}]):
                with self.assertRaises(MediaError):
                    await links.PublicResolver().resolve("example.org",443)

    async def test_owner_only_confirm_single_fetch(self):
        dp=Dispatcher()
        dp.include_router(bot.handlers(bot.Settings(7,"fake",True,1)))
        def msg(uid):
            return {"message_id":1,"date":1753000000,"chat":{"id":uid,"type":"private"},
                    "from":{"id":uid,"is_bot":False,"first_name":"Test"},"text":SHORT}
        clip=links.Clip(SAMPLE,8.08,"YouTube")
        with TemporaryDirectory() as tmp, patch.object(bot,"DATABASE",Path(tmp)/"usage.db"):
            async with Bot("123:fake") as api:
                with patch.object(api.session,"make_request",new_callable=AsyncMock) as client, \
                     patch.object(links,"import_clip",new_callable=AsyncMock,return_value=clip) as fetch, \
                     patch.object(bot,"process",new_callable=AsyncMock) as process:
                    client.return_value=Message.model_validate(msg(7)).as_(api)
                    await dp.feed_update(api,Update(update_id=1,message=msg(8)))
                    fetch.assert_not_called()
                    await dp.feed_update(api,Update(update_id=2,message=msg(7)))
                    menu=client.await_args.args[1].reply_markup
                    token=menu.inline_keyboard[0][0].callback_data.split(":")[0]
                    for i,action in enumerate(["ru","v1","pay","pay"],3):
                        cb={"id":str(i),"from":msg(7)["from"],"message":msg(7),"chat_instance":"c",
                            "data":f"{token}:{action}"}
                        await dp.feed_update(api,Update(update_id=i,callback_query=cb))
                        if action=="v1":
                            process.assert_not_awaited()
                            self.assertIn("$0.08",client.await_args.args[1].text)
                    process.assert_awaited_once()
                    job=process.await_args.args[2]
                    download=AsyncMock()
                    target=Path(tmp)/"play.mp4"
                    await bot.materialize(download,job,target)
                    self.assertEqual(target.read_bytes(),SAMPLE)
                    download.download.assert_not_called()
                    fetch.assert_awaited_once()
                    reserve(bot.DATABASE,1)
                    await dp.feed_update(api,Update(update_id=20,message={**msg(7),"text":"/link "+SHORT}))
                    self.assertIn("00:00 UTC",client.await_args.args[1].text)
                    process.assert_awaited_once()

    async def test_expiration(self):
        import time
        q=bot.Queue()
        key=q.issue(bot.Job(7,"",".mp4",1,time.monotonic()+.01,clip=links.Clip(SAMPLE,1,"MP4")))
        await asyncio.sleep(.08)
        self.assertNotIn(key,q.jobs)

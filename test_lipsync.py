"""Local-only tests. No .env, no live Telegram or ElevenLabs calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
import subprocess
import time

from aiogram import Bot, Dispatcher
from aiogram.types import Update
import imageio_ffmpeg

import bot
import lipsync as lip
from dubbing import DubbingError, remaining, reserve
from media import ffmpeg, source_args, MediaError
from test_dubbot import Response


def soundtrack(path, index):
    return subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i",
        str(path), "-map", f"0:a:{index}", "-c:a", "copy", "-f", "adts", "pipe:1"])


class Files(TestCase):
    def test_vertical_video_and_real_tracks(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            src = base / "dub.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=180x320:r=25:duration=6",
                   "-f", "lavfi", "-i", "sine=frequency=400:duration=6",
                   "-f", "lavfi", "-i", "sine=frequency=700:duration=6",
                   "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-c:a", "aac", src)
            self.assertEqual(lip.inspect_video(src), 6)
            with TemporaryDirectory() as sub:
                sample_src = Path(sub) / "dub.mp4"
                sample_src.write_bytes(src.read_bytes())
                sample = lip.prepare(sample_src, 5)
                self.assertAlmostEqual(lip.inspect_video(sample), 5, delta=.05)
                with self.assertRaises(MediaError):
                    lip.restore_audio(sample_src, sample, 6)
            stage = lip.prepare(src, 6)
            info = ffmpeg(*source_args(stage), "-f", "null", "-").split("Stream mapping:")[0]
            self.assertEqual(info.count("Audio: "), 1)
            fake = base / "replacement.mp4"
            ffmpeg("-f", "lavfi", "-i", "color=c=yellow:s=180x320:r=25:duration=6", "-c:v", "libx264", fake)
            finished = lip.restore_audio(src, fake, 6)
            for i in (0,1):
                self.assertEqual(soundtrack(src, i), soundtrack(finished, i))
            compare = lip.comparison(stage, finished)
            self.assertAlmostEqual(lip.inspect_video(compare), 5, delta=.05)
            meta = ffmpeg(*source_args(compare), "-t", .1, "-f", "null", "-")
            self.assertIn("960x", meta)

    def test_quota_and_costs(self):
        self.assertEqual(str(lip.price(5)), "0.28")
        self.assertEqual(str(lip.price(10)), "0.55")
        self.assertEqual(str(lip.price(60)), "3.30")
        with TemporaryDirectory() as f:
            db = Path(f)/"usage.db"
            self.assertEqual(remaining(db,1),1)
            self.assertFalse(db.exists())
            reserve(db,1)
            self.assertEqual(remaining(db,1),0)
            with self.assertRaises(DubbingError):
                reserve(db,1)

    def test_scope_and_once(self):
        q=bot.Queue()
        active=bot.Settings(7,'fake',True,1)
        job=bot.Job(7,'file','.mp4',60,time.monotonic()+40)
        k=q.issue(job)
        self.assertIsNone(q.claim_sync(k,7,active,'whole'))
        job.reviewing=True
        job.sync_duration=4
        self.assertIsNone(q.claim_sync(k,7,active,'first5'))
        self.assertIsNone(q.claim_sync(k,8,active,'whole'))
        self.assertIsNone(q.claim_sync(k,7,bot.Settings(7,'fake',False),'whole'))
        self.assertIs(q.claim_sync(k,7,active,'whole'),job)
        q.busy=False
        self.assertIsNone(q.claim_sync(k,7,active,'whole'))


class Api:
    def __init__(self, status):
        self.status=status
        self.calls=[]

    def post(self, url, **kw):
        self.calls.append((str(url),kw))
        return Response({"lipsync_id":"test-1","status":"queued"},self.status)

    def get(self, url, **kw):
        self.calls.append((str(url),kw))
        if len(self.calls)==2:
            return Response({"status":"completed","outputs":{"synced_video":"https://example.org/s?sig=1%2B"}})
        return Response(b"\0\0\0\x18ftypisom")


class Flow(IsolatedAsyncioTestCase):
    async def test_provider_does_not_forward_key(self):
        with TemporaryDirectory() as folder, patch("lipsync.asyncio.sleep",new_callable=AsyncMock):
            stage=Path(folder)/"clip.mp4"
            stage.write_bytes(b'local')
            api=Api(202)
            output=await lip.submit(api,'fake',stage)
            self.assertTrue(output.is_file())
            self.assertEqual([u for u,_ in api.calls],
                [lip.ENDPOINT,lip.ENDPOINT+'/test-1','https://example.org/s?sig=1%2B'])
            self.assertNotIn('headers',api.calls[-1][1])
            self.assertFalse(api.calls[0][1]['allow_redirects'])
            self.assertEqual([field[0]['name'] for field in api.calls[0][1]['data']._fields],
                             ['video_file','model_id'])
            for code in (403, 502):
                api=Api(code)
                with self.assertRaises(DubbingError):
                    await lip.submit(api,'fake',stage)
                self.assertEqual(len(api.calls),1)

    async def test_reply_preview_and_confirm(self):
        owner={"id":7,"first_name":"A","is_bot":False}
        src={"message_id":2,"date":1730000000,"chat":{"id":7,"type":"private"},
             "from":{"id":123,"first_name":"B","is_bot":True},
             "document":{"file_id":"abc","file_unique_id":"d","mime_type":"video/mp4","file_size":1000}}
        reply={"message_id":3,"date":1730000000,"chat":src["chat"],"from":owner,"text":"/sync","reply_to_message":src}
        with TemporaryDirectory() as folder, patch.object(bot,"DATABASE",Path(folder)/"stats.db"):
            dp=Dispatcher()
            dp.include_router(bot.handlers(bot.Settings(7,"fake",True,1)))
            async with Bot("123:fake") as client:
                with patch.object(client.session,"make_request",new_callable=AsyncMock) as network, \
                     patch.object(client,"download",new_callable=AsyncMock), \
                     patch.object(lip,"inspect_video",return_value=12.4), \
                     patch.object(bot,"process_sync",new_callable=AsyncMock) as work, \
                     patch.object(lip,"sync",new_callable=AsyncMock) as paid:
                    from aiogram.types import Message
                    sent=Message.model_validate(src).as_(client)
                    network.return_value=sent
                    await dp.feed_update(client,Update(update_id=1,message=reply))
                    quote=network.await_args.args[1]
                    self.assertIn("12.4",quote.text)
                    self.assertIn("$0.28",quote.text)
                    self.assertIn("$0.69",quote.text)
                    self.assertIn("ElevenLabs",quote.text)
                    work.assert_not_awaited()
                    self.assertFalse(bot.DATABASE.exists())
                    button=quote.reply_markup.inline_keyboard[0][0].callback_data
                    for i in (2,3):
                        click={"id":str(i),"from":owner,"message":src,"chat_instance":"c","data":button}
                        await dp.feed_update(client,Update(update_id=i,callback_query=click))
                    work.assert_awaited_once()
                    self.assertEqual(work.await_args.args[2].uid,7)
                    self.assertEqual(work.await_args.args[3],"first5")
                    reserve(bot.DATABASE,1)
                    await dp.feed_update(client,Update(update_id=4,message=reply))
                    limited=network.await_args.args[1]
                    self.assertIn("00:00 UTC",limited.text)
                    self.assertIsNone(limited.reply_markup)
                    paid.assert_not_awaited()

    async def test_no_charge_if_local_failure_or_quota(self):
        cfg=bot.Settings(7,"fake",True,1)
        job=bot.Job(7,"file",".mp4",60,time.monotonic()+100,reviewing=True,sync_duration=8)
        with TemporaryDirectory() as folder, patch.object(bot,"DATABASE",Path(folder)/"db"), \
                patch.object(lip,'sync',new_callable=AsyncMock) as remote:
            with patch.object(lip,"prepare",side_effect=MediaError("stop")):
                await bot.process_sync(AsyncMock(),AsyncMock(),job,"first5",cfg)
            self.assertFalse(bot.DATABASE.exists())
            reserve(bot.DATABASE,1)
            with patch.object(lip,"prepare",return_value="file"):
                await bot.process_sync(AsyncMock(),AsyncMock(),job,"first5",cfg)
            remote.assert_not_awaited()

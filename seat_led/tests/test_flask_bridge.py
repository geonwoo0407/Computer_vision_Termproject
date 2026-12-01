import argparse
import asyncio
import logging
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from werkzeug.serving import WSGIRequestHandler, make_server

from seat_led.jetson_led import LOG, run


ROOT = Path(__file__).resolve().parents[2]


class LogHistory(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []
        self.changed = asyncio.Event()

    def emit(self, record):
        self.messages.append(record.getMessage())
        self.changed.set()

    async def wait(self, text, start=0):
        async def search():
            while True:
                self.changed.clear()
                for index, message in enumerate(self.messages[start:], start):
                    if text in message:
                        return index + 1
                await self.changed.wait()
        return await asyncio.wait_for(search(), 8)

    def sent(self, start=0):
        return [line for line in self.messages[start:] if line.startswith("SEND_DRY_RUN ")]


class QuietHandler(WSGIRequestHandler):
    def log(self, kind, message, *args):
        pass


class FlaskBridgeTests(IsolatedAsyncioTestCase):
    async def test_flask_and_existing_multiview_demo(self):
        with tempfile.TemporaryDirectory(prefix="seat-led-test-") as temp:
            password = secrets.token_urlsafe()
            env = {"SEAT_DATABASE": str(Path(temp) / "seats.db"),
                   "SEAT_ADMIN_PASSWORD": password, "SESSION_COOKIE_SECURE": "false"}
            with patch.dict(os.environ, env):
                from app import create_app
                app = create_app()
            server = make_server("127.0.0.1", 0, app, threaded=True, request_handler=QuietHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            history = LogHistory()
            original_level = LOG.level
            LOG.setLevel(logging.INFO)
            LOG.addHandler(history)
            watch = asyncio.create_task(run(argparse.Namespace(
                command="watch", config=ROOT / "seat_led/config.example.json",
                app_url=base, dry_run=True,
            )))
            try:
                async with httpx.AsyncClient(base_url=base, timeout=5, trust_env=False) as client:
                    await self.exercise_app(client, history, password)
                    await self.exercise_vision(base, history, env)
            finally:
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
                LOG.removeHandler(history)
                LOG.setLevel(original_level)
                await asyncio.to_thread(server.shutdown)
                server.server_close()
                thread.join(timeout=3)

    async def action(self, client, action, *, expected=200, auth=None, **values):
        response = await client.post("/api/action", json={"action": action, **values}, auth=auth)
        self.assertEqual(response.status_code, expected, response.text[:300])

    async def exercise_app(self, client, history, password):
        admin = ("admin", password)

        async def detect(seat, occupied, belongings=False):
            await self.action(client, "detect", auth=admin, source="camera", seat_id=seat,
                              occupied=occupied, belongings=belongings)

        response = await client.post("/api/student/register", json={
            "student_number": "24123456", "name": "LED test", "password": "temporary-test-password",
        })
        self.assertEqual(response.status_code, 200)
        await self.action(client, "mode", auth=admin, mode="camera")
        cursor = await history.wait("SEND_DRY_RUN seat=8 occupied=false reserved=false desired=OFF")
        self.assertIn("SEND_DRY_RUN seat=7 occupied=false reserved=false desired=OFF",
                      "\n".join(history.sent()))

        await detect(7, True)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=true reserved=false desired=ON", cursor)
        await self.action(client, "reserve", seat_id=7, expected=409)
        await self.action(client, "reserve", seat_id=7, confirm_occupied=True)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=true reserved=true desired=OFF", cursor)
        await self.action(client, "return", seat_id=7)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=true reserved=false desired=ON", cursor)
        await detect(7, False)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=false reserved=false desired=OFF", cursor)
        await self.action(client, "reserve", seat_id=7)
        await history.wait("STATE seat=7 occupied=false reserved=true desired=OFF", cursor)
        await detect(7, True)
        cursor = await history.wait("STATE seat=7 occupied=true reserved=true desired=OFF", cursor)
        commands = history.sent()
        self.assertEqual(len(commands), 6)
        self.assertTrue(all("seat=7" in line for line in commands[2:]))

        await self.action(client, "return", seat_id=7)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=true reserved=false desired=ON", cursor)
        await detect(7, False, belongings=True)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=false reserved=false desired=OFF", cursor)
        await self.action(client, "reserve", seat_id=7, expected=409)
        await self.action(client, "reserve", seat_id=7, confirm_occupied=True)
        cursor = await history.wait("STATE seat=7 occupied=false reserved=true desired=OFF", cursor)
        seat = (await client.get("/api/seats")).json()["seats"][6]
        self.assertTrue(seat["away"] and seat["belongings"])
        await self.action(client, "return", seat_id=7)
        cursor = await history.wait("STATE seat=7 occupied=false reserved=false desired=OFF", cursor)

        start = cursor
        await detect(7, True)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=true reserved=false desired=ON", cursor)
        await detect(8, True)
        cursor = await history.wait("SEND_DRY_RUN seat=8 occupied=true reserved=false desired=ON", cursor)
        await detect(7, False)
        cursor = await history.wait("SEND_DRY_RUN seat=7 occupied=false reserved=false desired=OFF", cursor)
        self.assertEqual([line.split(" ring=")[-1] for line in history.sent(start)], ["1", "2", "1"])
        await detect(8, False)
        await history.wait("SEND_DRY_RUN seat=8 occupied=false reserved=false desired=OFF", cursor)

    async def exercise_vision(self, base, history, env):
        start = len(history.messages)
        process = await asyncio.create_subprocess_exec(
            sys.executable, "multiview.py", "demo", "--seat", "7", "--app-url", base,
            cwd=ROOT / "computer_vision_term", env=dict(os.environ, **env),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), 55)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        self.assertEqual(process.returncode, 0, output.decode(errors="replace"))
        await history.wait("SEND_DRY_RUN seat=7 occupied=false reserved=false desired=OFF", start)
        commands = history.sent(start)
        self.assertEqual(len(commands), 2)
        self.assertIn("seat=7 occupied=true reserved=false desired=ON", commands[0])
        self.assertIn("seat=7 occupied=false reserved=false desired=OFF", commands[1])

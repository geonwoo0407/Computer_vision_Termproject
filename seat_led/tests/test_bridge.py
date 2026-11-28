import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx

from seat_led.ble_transport import BleFailure, BleLink, COMMAND_UUID, STATUS_UUID
from seat_led.jetson_led import (
    Device, DeviceWorker, SeatMapping, SeatState, follow, hold_ring, load_config, read_snapshots, run_ring_test,
)


class FakeTransport:
    def __init__(self):
        self.connections = []
        self.commands = []
        self.rings = {}
        self.fail = False

    @asynccontextmanager
    async def connect(self, device, on_disconnect):
        link = FakeLink(self, device, on_disconnect)
        self.connections.append(link)
        yield link


class FakeLink:
    simulated = True
    connected = True

    def __init__(self, transport, device, on_disconnect):
        self.transport = transport
        self.device = device
        self.on_disconnect = on_disconnect

    async def send(self, ring, on):
        if self.transport.fail:
            self.transport.fail = False
            raise BleFailure("write", "mock write failed")
        key = (self.device.address, ring)
        self.transport.rings[key] = on
        self.transport.commands.append((key, on))

    def drop(self):
        self.connected = False
        self.on_disconnect()


class DeviceWorkerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.transport = FakeTransport()
        self.device = Device("a", "02:00:00:00:00:01")
        self.worker = self.start_worker(self.device, {7: 1, 8: 2})

    def start_worker(self, device, rings):
        mappings = {seat: SeatMapping(seat, device.name, ring) for seat, ring in rings.items()}
        worker = DeviceWorker(device, mappings, self.transport, retry_seconds=0.01)
        task = asyncio.create_task(worker.run())
        self.addAsyncCleanup(self.stop, task)
        return worker

    async def stop(self, task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def wait_commands(self, count):
        async def wait():
            while len(self.transport.commands) < count:
                await asyncio.sleep(0.005)
        await asyncio.wait_for(wait(), 2)

    async def test_independent_rings_and_no_duplicate_commands(self):
        empty = SeatState(False, False)
        person = SeatState(True, False)
        for count, states in [
            (2, {7: empty, 8: empty}),
            (3, {7: person, 8: empty}),
            (4, {7: person, 8: person}),
            (5, {7: empty, 8: person}),
        ]:
            self.worker.update(states)
            await self.wait_commands(count)
        self.worker.update({7: SeatState(True, True), 8: person})
        self.worker.update({7: SeatState(True, True), 8: person})
        await asyncio.sleep(0.03)
        self.assertEqual(len(self.transport.commands), 5)
        self.assertFalse(self.transport.rings[self.device.address, 1])
        self.assertTrue(self.transport.rings[self.device.address, 2])

    async def test_failure_reconnect_and_latest_app_snapshot(self):
        self.transport.fail = True
        self.worker.update({7: SeatState(True, False), 8: SeatState(False, False)})
        await self.wait_commands(2)
        self.assertEqual(len(self.transport.connections), 2)

        self.worker.stream_lost()
        self.transport.connections[-1].drop()
        await asyncio.sleep(0.03)
        self.assertEqual(len(self.transport.commands), 2)

        self.worker.update({7: SeatState(True, True), 8: SeatState(True, False)})
        await self.wait_commands(4)
        self.assertEqual(len(self.transport.connections), 3)
        self.assertEqual(self.transport.commands[-2:],
                         [((self.device.address, 1), False), ((self.device.address, 2), True)])

    async def test_same_ring_number_on_two_devices(self):
        other = Device("b", "02:00:00:00:00:02")
        worker = self.start_worker(other, {9: 1})
        self.worker.update({7: SeatState(True, False), 8: SeatState(False, False)})
        worker.update({9: SeatState(True, True)})
        await self.wait_commands(3)
        self.assertTrue(self.transport.rings[self.device.address, 1])
        self.assertFalse(self.transport.rings[other.address, 1])

    async def test_sse_heartbeat_and_unmapped_rows(self):
        async def events():
            def snapshot(state):
                return json.dumps({"seats": [
                    {"id": 7, "occupied": state, "reserved": False, "warning": True},
                    {"id": 99, "occupied": True, "reserved": False},
                ]})
            for line in ("event: heartbeat", "data: " + snapshot(True), "",
                         "data: " + snapshot(False), "", "data: " + snapshot(True)):
                yield line

        snapshots = [state async for state in read_snapshots(events(), {7})]
        self.assertEqual(snapshots, [{7: SeatState(False, False)}])

    async def test_http_reconnect_reads_fresh_snapshot(self):
        requests = 0

        # Keep each stream open briefly so the worker can apply its snapshot.
        class PausingStream(httpx.AsyncByteStream):
            def __init__(self, data):
                self.data = data

            async def __aiter__(self):
                yield self.data
                await asyncio.sleep(0.05)

        def serve(request):
            nonlocal requests
            self.assertEqual(request.url.path, "/api/live")
            requests += 1
            snapshot = {"seats": [{"id": 7, "occupied": True, "reserved": requests > 1}]}
            frame = ("data: " + json.dumps(snapshot) + "\n\n").encode()
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=PausingStream(frame),
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
        with patch("seat_led.jetson_led.httpx.AsyncClient", return_value=client):
            task = asyncio.create_task(follow("http://app/api/live", [self.worker], {7, 8}))
            try:
                await self.wait_commands(2)
            finally:
                await self.stop(task)
        self.assertGreaterEqual(requests, 2)
        self.assertEqual(self.transport.commands,
                         [((self.device.address, 1), True), ((self.device.address, 1), False)])


class ProtocolTests(IsolatedAsyncioTestCase):
    async def test_ring_test_checks_on_and_off_through_one_connection(self):
        transport = FakeTransport()
        device = Device("a", "02:00:00:00:00:01")
        with self.assertLogs("seat_led") as logs:
            await run_ring_test(device, 1, transport, seconds=0.01)
        self.assertEqual(len(transport.connections), 1)
        self.assertEqual(transport.commands, [((device.address, 1), True), ((device.address, 1), False)])
        self.assertIn("TEST_PASS", logs.output[-1])

    async def test_ring_test_turns_ring_off_when_cancelled(self):
        transport = FakeTransport()
        device = Device("a", "02:00:00:00:00:01")
        task = asyncio.create_task(run_ring_test(device, 1, transport, seconds=10))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(transport.commands, [((device.address, 1), True), ((device.address, 1), False)])

    async def test_write_acknowledgement_and_rejection(self):
        test = self

        class Client:
            is_connected = True
            status = 0

            async def write_gatt_char(self, uuid, data, response):
                test.assertEqual(uuid, COMMAND_UUID)
                test.assertTrue(response)
                self.last_write = data

            async def read_gatt_char(self, uuid):
                test.assertEqual(uuid, STATUS_UUID)
                return bytes((self.status,)) + self.last_write

        client = Client()
        link = BleLink(client)
        await link.send(2, False)
        self.assertEqual(client.last_write[1:], bytes((2, 0)))
        client.status = 1
        with self.assertRaisesRegex(BleFailure, "Firmware rejected"):
            await link.send(1, True)
        with self.assertRaises(ValueError):
            await link.send(13, True)

    async def test_hold_refreshes_and_reconnects_without_sending_off(self):
        transport = FakeTransport()
        device = Device("a", "02:00:00:00:00:01")

        async def wait_until(predicate):
            async def wait():
                while not predicate():
                    await asyncio.sleep(0.005)

            await asyncio.wait_for(wait(), 2)

        task = asyncio.create_task(hold_ring(device, 1, transport, refresh_seconds=0.01, retry_seconds=0.01))
        try:
            await wait_until(lambda: len(transport.commands) >= 2)
            before_drop = len(transport.commands)
            transport.connections[-1].drop()
            await wait_until(lambda: len(transport.connections) == 2 and len(transport.commands) > before_drop)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertGreaterEqual(len(transport.commands), 3)
        self.assertEqual(set(transport.commands), {((device.address, 1), True)})


class ConfigTests(TestCase):
    def test_duplicate_ring_on_one_device_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({
                "devices": {"a": {"address": "02:00:00:00:00:01"}},
                "seats": [{"seat_id": seat, "device": "a", "ring": 1} for seat in (7, 8)],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate ring"):
                load_config(path)

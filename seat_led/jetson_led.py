"""Watch SeatSense application snapshots and control mapped ESP32 rings."""

import argparse
import asyncio
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx

from .ble_transport import (
    BleFailure, BleTransport, DryRunTransport, RING_COUNT, load_bleak, scan_rings,
)


LOG = logging.getLogger("seat_led")
MAC_ADDRESS = re.compile(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}")


@dataclass(frozen=True)
class Device:
    name: str
    address: str


@dataclass(frozen=True)
class SeatMapping:
    seat_id: int
    device: str
    ring: int


@dataclass(frozen=True)
class SeatState:
    occupied: bool
    reserved: bool

    @property
    def led_on(self):
        return self.occupied and not self.reserved


@dataclass(frozen=True)
class Config:
    app_url: str
    devices: dict[str, Device]
    seats: list[SeatMapping]


def load_config(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("devices"), dict):
        raise ValueError("Config must contain a devices object")
    devices = {}
    addresses = set()
    for name, details in data["devices"].items():
        address = details.get("address") if isinstance(details, dict) else None
        if not name.strip() or not isinstance(address, str) or not MAC_ADDRESS.fullmatch(address.upper()):
            raise ValueError(f"Device {name!r} needs a BLE MAC address from scan")
        address = address.upper()
        if address in addresses:
            raise ValueError(f"Device address {address} is configured twice")
        addresses.add(address)
        devices[name] = Device(name, address)
    if not devices or not isinstance(data.get("seats"), list):
        raise ValueError("Config must contain at least one device and a seats list")

    seats = []
    used_ids = set()
    used_rings = set()
    for item in data["seats"]:
        if not isinstance(item, dict):
            raise ValueError("A seat mapping must contain seat_id, device and ring")
        seat_id, name, ring = (item.get(key) for key in ("seat_id", "device", "ring"))
        if type(seat_id) is not int or seat_id < 1 or seat_id in used_ids:
            raise ValueError(f"Invalid or duplicate app seat ID {seat_id!r}")
        if not isinstance(name, str) or name not in devices:
            raise ValueError(f"Seat {seat_id} references unknown device {name!r}")
        if type(ring) is not int or not 1 <= ring <= RING_COUNT or (name, ring) in used_rings:
            raise ValueError(f"Seat {seat_id} has an invalid or duplicate ring on {name}: {ring!r}")
        used_ids.add(seat_id)
        used_rings.add((name, ring))
        seats.append(SeatMapping(seat_id, name, ring))

    url = data.get("app_url", "http://127.0.0.1:5000")
    if not isinstance(url, str):
        raise ValueError("app_url must be text")
    return Config(url, devices, seats)


def live_url(base):
    parsed = urlsplit(base)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or
            parsed.username is not None or parsed.query or parsed.fragment or
            parsed.path.rstrip("/")):
        raise ValueError("Use the app base URL, for example http://127.0.0.1:5000")
    return base.rstrip("/") + "/api/live"


async def read_snapshots(lines, seat_ids):
    """Read complete SSE events and extract the configured seats from each snapshot."""
    event = ""
    fields = []
    async for line in lines:
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                event = value.lstrip(" ")
            elif field == "data":
                fields.append(value[1:] if value.startswith(" ") else value)
            continue
        if fields and event != "heartbeat":
            try:
                payload = json.loads("\n".join(fields))
                seats = payload.get("seats") if isinstance(payload, dict) else None
                if not isinstance(seats, list):
                    raise ValueError("Snapshot lacks a seats list")
            except ValueError as exc:
                LOG.warning("Ignoring invalid SSE snapshot: %s", exc)
            else:
                states = {}
                for row in seats:
                    if not isinstance(row, dict):
                        continue
                    seat_id, occupied, reserved = (row.get(k) for k in ("id", "occupied", "reserved"))
                    if (type(seat_id) is int and seat_id in seat_ids and
                            type(occupied) is bool and type(reserved) is bool):
                        states[seat_id] = SeatState(occupied, reserved)
                yield states
        event = ""
        fields.clear()


class DeviceWorker:
    def __init__(self, device, mappings, transport, retry_seconds=2.0):
        self.device = device
        self.mappings = mappings
        self.transport = transport
        self.retry_seconds = retry_seconds
        self.changed = asyncio.Event()
        self.desired = {}
        self.last_sent = {}
        self.stream_current = False
        self.missing = set()

    def describe(self, mapping, state):
        return (f"seat={mapping.seat_id} occupied={str(state.occupied).lower()} "
                f"reserved={str(state.reserved).lower()} desired={'ON' if state.led_on else 'OFF'} "
                f"device={self.device.name} address={self.device.address} ring={mapping.ring}")

    def update(self, states):
        desired = {}
        for seat, mapping in self.mappings.items():
            if seat in states:
                desired[seat] = states[seat]
                if self.desired.get(seat) != states[seat]:
                    LOG.info("STATE %s", self.describe(mapping, states[seat]))
        missing = self.mappings.keys() - desired.keys()
        if missing - self.missing:
            LOG.warning("Mapped seats missing valid state: %s", sorted(missing))
        if not self.stream_current or desired != self.desired:
            self.changed.set()
        self.missing = missing
        self.desired = desired
        self.stream_current = True

    def stream_lost(self):
        self.stream_current = False

    async def run(self):
        while True:
            await self.changed.wait()
            self.changed.clear()
            if not self.stream_current or not self.desired:
                continue
            try:
                async with self.transport.connect(self.device, self.changed.set) as link:
                    self.last_sent.clear()
                    LOG.info("LINK device=%s address=%s mode=%s",
                             self.device.name, self.device.address,
                             "dry-run" if link.simulated else "BLE connected")
                    await self.reconcile(link)
                    LOG.warning("BLE disconnected device=%s address=%s",
                                self.device.name, self.device.address)
            except BleFailure as exc:
                LOG.warning("RETRY stage=%s device=%s address=%s error=%s",
                            exc.stage, self.device.name, self.device.address, exc)
            await asyncio.sleep(self.retry_seconds)
            if self.stream_current and self.desired:
                self.changed.set()

    async def reconcile(self, link):
        while link.connected:
            self.changed.clear()
            for seat, mapping in self.mappings.items():
                if not self.stream_current or not link.connected:
                    break
                state = self.desired.get(seat)
                if state is None or self.last_sent.get(seat) == state.led_on:
                    continue
                detail = self.describe(mapping, state)
                try:
                    await link.send(mapping.ring, state.led_on)
                except BleFailure as exc:
                    LOG.warning("SEND_FAILED %s error=%s", detail, exc)
                    raise
                self.last_sent[seat] = state.led_on
                LOG.info("SEND_%s %s", "DRY_RUN" if link.simulated else "OK", detail)
            if link.connected:
                await self.changed.wait()


async def follow(url, workers, seat_ids):
    delay = 1
    async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=5)) as client:
        while True:
            try:
                async with client.stream("GET", url, headers={"Accept": "text/event-stream"}) as response:
                    response.raise_for_status()
                    if not response.headers.get("content-type", "").lower().startswith("text/event-stream"):
                        raise ValueError("Expected a text/event-stream response")
                    LOG.info("SSE connected url=%s", url)
                    async for snapshot in read_snapshots(response.aiter_lines(), seat_ids):
                        delay = 1
                        for worker in workers:
                            worker.update(snapshot)
                raise ValueError("SSE stream ended")
            except (httpx.HTTPError, ValueError) as exc:
                LOG.warning("SSE retry in %ss: %s", delay, exc)
            finally:
                for worker in workers:
                    worker.stream_lost()
            await asyncio.sleep(delay)
            delay = min(2 * delay, 15)


async def hold_ring(device, ring, transport, refresh_seconds=1.0, retry_seconds=2.0):
    """Keep one ring on independently of the app until the command is stopped."""
    while True:
        try:
            async with transport.connect(device, lambda: None) as link:
                first = True
                while link.connected:
                    await link.send(ring, True)
                    if first:
                        LOG.info("HOLD_ON device=%s address=%s ring=%s", device.name, device.address, ring)
                        first = False
                    await asyncio.sleep(refresh_seconds)
            LOG.warning("HOLD_RETRY device=%s ring=%s: BLE disconnected", device.name, ring)
        except BleFailure as exc:
            LOG.warning("HOLD_RETRY stage=%s device=%s ring=%s error=%s",
                        exc.stage, device.name, ring, exc)
        await asyncio.sleep(retry_seconds)


async def run_ring_test(device, ring, transport, seconds):
    """Verify both ESP32 acknowledgements over a single BLE connection."""
    async with transport.connect(device, lambda: None) as link:
        try:
            await link.send(ring, True)
            LOG.info("TEST_ON_OK device=%s ring=%s hold_seconds=%g", device.name, ring, seconds)
            await asyncio.sleep(seconds)
        finally:
            await link.send(ring, False)
            LOG.info("TEST_OFF_OK device=%s ring=%s", device.name, ring)
    LOG.info("TEST_PASS device=%s ring=%s", device.name, ring)


async def run(args):
    if args.command == "scan":
        _, scanner = load_bleak()
        found = await scan_rings(scanner, args.timeout)
        if not found:
            raise BleFailure("scan", "No ESP32 advertising the SeatSense service was found")
        for peer, advertisement in sorted(found, key=lambda item: item[0].address):
            print(f"{peer.address}  {advertisement.local_name or peer.name or '(no name)'}")
        return

    cfg = load_config(args.config)
    if args.command in ("set", "hold", "test-ring"):
        if args.device not in cfg.devices:
            raise ValueError(f"Unknown configured device {args.device!r}")
        device = cfg.devices[args.device]
        transport = BleTransport()
        if args.command == "hold":
            await hold_ring(device, args.ring, transport)
            return
        if args.command == "test-ring":
            await run_ring_test(device, args.ring, transport, args.seconds)
            return
        async with transport.connect(device, lambda: None) as link:
            await link.send(args.ring, args.state == "on")
            LOG.info("SEND_OK device=%s address=%s ring=%s desired=%s",
                     device.name, device.address, args.ring, args.state.upper())
        return

    if not cfg.seats:
        raise ValueError("Add the app seat mappings to watch")
    url = live_url(args.app_url or cfg.app_url)
    transport = DryRunTransport() if args.dry_run else BleTransport()
    by_device = {}
    for mapping in cfg.seats:
        by_device.setdefault(mapping.device, {})[mapping.seat_id] = mapping
    workers = [
        DeviceWorker(cfg.devices[name], mappings, transport)
        for name, mappings in by_device.items()
    ]
    await asyncio.gather(
        follow(url, workers, {mapping.seat_id for mapping in cfg.seats}),
        *(worker.run() for worker in workers),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="List ESP32s advertising the SeatSense service")
    scan.add_argument("--timeout", type=float, default=6)
    send = commands.add_parser("set", help="Send one ON/OFF command with an ESP32 acknowledgement")
    hold = commands.add_parser("hold", help="Keep one ring on over BLE and reconnect as needed")
    test_ring = commands.add_parser("test-ring", help="Verify ON and OFF over BLE without the app or camera")
    for command in (send, hold, test_ring):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--device", required=True)
        command.add_argument("--ring", type=int, choices=range(1, RING_COUNT + 1), required=True)
    send.add_argument("state", choices=("on", "off"))
    test_ring.add_argument("--seconds", type=float, default=10.0, help="Seconds to leave the ring on (default 10)")
    watch = commands.add_parser("watch", help="Subscribe to the app and reconcile the mapped rings")
    watch.add_argument("--config", type=Path, required=True)
    watch.add_argument("--app-url", help="Override the app URL in config")
    watch.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "scan" and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be positive")
    if args.command == "test-ring" and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
    except BleFailure as exc:
        if args.command == "set":
            LOG.error("FAILED stage=%s device=%s ring=%s desired=%s error=%s",
                      exc.stage, args.device, args.ring, args.state.upper(), exc)
        elif args.command == "test-ring":
            LOG.error("TEST_FAILED stage=%s device=%s ring=%s error=%s", exc.stage, args.device, args.ring, exc)
        else:
            LOG.error("FAILED stage=%s error=%s", exc.stage, exc)
        return 1
    except (ValueError, OSError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""SeatSense ring GATT protocol shared by manual commands and the app bridge."""

import asyncio
from contextlib import asynccontextmanager
import logging
import secrets


SERVICE_UUID = "ac1b0d10-1412-4b80-a91f-9c044b6b3d10"
COMMAND_UUID = "ac1b0d11-1412-4b80-a91f-9c044b6b3d10"
STATUS_UUID = "ac1b0d12-1412-4b80-a91f-9c044b6b3d10"
RING_COUNT = 12
LOG = logging.getLogger(__name__)


class BleFailure(RuntimeError):
    def __init__(self, stage, detail):
        self.stage = stage
        super().__init__(detail)


def load_bleak():
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError as exc:
        raise BleFailure("setup", "Install seat_led/requirements.txt to use Bluetooth.") from exc
    return BleakClient, BleakScanner


async def scan_rings(scanner, timeout):
    try:
        devices = await scanner.discover(
            timeout=timeout, return_adv=True, service_uuids=[SERVICE_UUID]
        )
    except Exception as exc:
        raise BleFailure("scan", f"{type(exc).__name__}: {exc}") from exc
    return list(devices.values())


class BleLink:
    simulated = False

    def __init__(self, client):
        self.client = client
        self.request_id = secrets.randbelow(256)

    @property
    def connected(self):
        return self.client.is_connected

    async def send(self, ring, on):
        if type(ring) is not int or not 1 <= ring <= RING_COUNT or type(on) is not bool:
            raise ValueError("Expected a ring from 1 to 12 and a boolean state")
        self.request_id = (self.request_id + 1) % 256
        command = bytes((self.request_id, ring, int(on)))
        try:
            await asyncio.wait_for(self._apply(command), timeout=5)
        except BleFailure:
            raise
        except Exception as exc:
            raise BleFailure("write", f"{type(exc).__name__}: {exc}") from exc

    async def _apply(self, command):
        await self.client.write_gatt_char(COMMAND_UUID, command, response=True)
        reply = await self.client.read_gatt_char(STATUS_UUID)
        if len(reply) != 4 or reply[1:] != command:
            raise BleFailure("write", "Firmware status did not acknowledge the current command")
        if reply[0] != 0:
            raise BleFailure("write", f"Firmware rejected command (status {reply[0]})")


class BleTransport:
    def __init__(self, scan_timeout=5.0):
        self.client_type, self.scanner = load_bleak()
        self.scan_timeout = scan_timeout
        self.radio = asyncio.Lock()

    @asynccontextmanager
    async def connect(self, device, on_disconnect):
        client = None
        try:
            async with self.radio:
                discovered = await scan_rings(self.scanner, self.scan_timeout)
                peer = next(
                    (peer for peer, _ in discovered if peer.address.upper() == device.address),
                    None,
                )
                if peer is None:
                    raise BleFailure("scan", f"{device.address} is not advertising the SeatSense service")
                try:
                    client = self.client_type(
                        peer, disconnected_callback=lambda _: on_disconnect()
                    )
                    await asyncio.wait_for(client.connect(), timeout=12)
                    service = client.services.get_service(SERVICE_UUID)
                    if service is None or any(
                        service.get_characteristic(uuid) is None
                        for uuid in (COMMAND_UUID, STATUS_UUID)
                    ):
                        raise RuntimeError("SeatSense command/status characteristics are missing")
                except Exception as exc:
                    raise BleFailure("connect", f"{type(exc).__name__}: {exc}") from exc
            yield BleLink(client)
        finally:
            if client is not None:
                try:
                    await asyncio.wait_for(client.disconnect(), timeout=5)
                except Exception as exc:
                    LOG.warning("BLE disconnect failed device=%s address=%s error=%s",
                                device.name, device.address, exc)


class DryRunTransport:
    connected = True
    simulated = True

    @asynccontextmanager
    async def connect(self, device, on_disconnect):
        yield self

    async def send(self, ring, on):
        pass

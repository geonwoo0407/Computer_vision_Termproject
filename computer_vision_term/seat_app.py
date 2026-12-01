"""Publish confirmed camera observations to the SeatSense app."""

import base64
from contextlib import closing
from getpass import getpass
import http.client
import json
import os
import sys
import threading
import time
from urllib.parse import urlsplit

from seat_fusion import MAX_SAMPLE_GAP

STATE_REFRESH_SECONDS = 5.0
DEPARTURE_BOUNDARIES = (5.0, 10.0, 17.0, 20.0)

class SeatApp:
    def __init__(self, url, *, max_observation_age=MAX_SAMPLE_GAP):
        address = urlsplit(url)
        if (not address.hostname or address.username or address.password or address.query
                or address.fragment or address.path not in ("", "/")):
            raise ValueError("--app-url must be the SeatSense server's base URL.")
        if address.scheme == "https":
            self.connection = http.client.HTTPSConnection
        elif address.scheme == "http" and address.hostname in ("localhost", "127.0.0.1", "::1"):
            self.connection = http.client.HTTPConnection
        else:
            raise ValueError("Use HTTPS for a remote SeatSense server or HTTP on localhost.")
        self.host, self.port = address.hostname, address.port
        self.max_observation_age = max_observation_age
        password = os.getenv("SEAT_ADMIN_PASSWORD")
        if not password and sys.stdin.isatty():
            password = getpass("SeatSense 앱 관리자 비밀번호: ")
        if not password:
            raise ValueError("Set SEAT_ADMIN_PASSWORD to the app's configured admin password.")
        token = base64.b64encode(f"admin:{password}".encode()).decode()
        self.headers = {"Content-Type": "application/json", "Authorization": "Basic " + token}
        self.delivered = {}
        self.delivered_at = {}
        self.delivered_owners = {}
        self.delivered_absence = {}
        self.retry_at = 0.0

    def _post(self, payload):
        with closing(self.connection(self.host, self.port, timeout=2)) as client:
            client.request("POST", "/api/action", json.dumps(payload), self.headers)
            response = client.getresponse()
            return response.status, response.read()

    def _recover_camera_mode(self, body):
        try:
            error = json.loads(body).get('error')
        except (ValueError, TypeError, AttributeError):
            return False
        if error != '현재 모드와 입력 출처가 다릅니다.':
            return False
        status, body = self._post({'action': 'mode', 'mode': 'camera'})
        if status == 403:
            raise ValueError("SeatSense rejected admin authentication. Check SEAT_ADMIN_PASSWORD.")
        if status != 200:
            raise OSError(f"SeatSense camera-mode activation HTTP {status}")
        try:
            enabled = json.loads(body).get('mode') == 'camera'
        except (ValueError, TypeError, AttributeError):
            enabled = False
        if not enabled:
            raise OSError("SeatSense did not confirm camera mode")
        self.delivered.clear()
        self.delivered_at.clear()
        self.delivered_owners.clear()
        self.delivered_absence.clear()
        print("SeatSense camera input enabled automatically; sending fresh observations.", flush=True)
        return True

    def send(self, seat, state, captured, absence_started=None, owner_ids=None):
        now = time.monotonic()
        if now < self.retry_at or not 0 <= now-captured <= self.max_observation_age:
            return
        elapsed = max(0., captured - absence_started) if absence_started is not None and not state[0] else 0.
        unchanged = self.delivered.get(seat) == state and self.delivered_owners.get(seat) == owner_ids
        previous_elapsed = self.delivered_absence.get(seat, 0.)
        deadline_due = any(previous_elapsed < seconds <= elapsed for seconds in DEPARTURE_BOUNDARIES)
        restarted = elapsed < previous_elapsed
        if unchanged and not deadline_due and not restarted and now - self.delivered_at[seat] < STATE_REFRESH_SECONDS:
            return
        payload = dict(action="detect", source="camera", seat_id=seat,
                       occupied=state[0], belongings=state[1])
        if absence_started is not None and not state[0]:
            payload['absence_seconds'] = min(86400., elapsed)
        if owner_ids is not None:
            payload['occupant_owner_id'] = owner_ids.get('occupant_owner_id') if state[0] else None
            payload['belongings_owner_id'] = owner_ids.get('belongings_owner_id') if state[1] else None
        try:
            status, body = self._post(payload)
            if status == 403:
                raise ValueError("SeatSense rejected admin authentication. Check SEAT_ADMIN_PASSWORD.")
            if status == 409 and self._recover_camera_mode(body):
                # Mode negotiation may outlive this sample. Resume with the next fresh frame.
                return
            if 400 <= status < 500:
                raise ValueError(f"SeatSense rejected seat {seat} with HTTP {status}.")
            if status != 200:
                raise OSError(f"SeatSense HTTP {status}")
        except (OSError, http.client.HTTPException) as exc:
            self.delivered.pop(seat, None)
            self.retry_at = time.monotonic() + 2
            print(f"Camera update pending ({exc}); retrying fresh observations.", file=sys.stderr)
            return
        self.delivered[seat] = state
        self.delivered_at[seat] = now
        self.delivered_owners[seat] = dict(owner_ids) if owner_ids is not None else None
        self.delivered_absence[seat] = elapsed
        if not unchanged:
            print(f"SeatSense updated seat {seat}", flush=True)


class SeatPublisher:
    """Keep only the latest observations while the network worker is busy."""

    def __init__(self, app, seat_ids):
        self.app = app
        self.seat_ids = tuple(seat_ids)
        self.latest = {}
        self.changed = threading.Condition()
        self.pending = False
        self.stopping = False
        self.worker = threading.Thread(target=self._run, name="SeatSense-app")
        self.worker.start()

    def submit(self, latest):
        with self.changed:
            self.latest = latest
            self.pending = True
            self.changed.notify()

    def _run(self):
        retry_after = 0.0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.pending or self.stopping)
                if not self.pending:
                    return
                self.pending = False
            if time.monotonic() < retry_after:
                continue
            for number in self.seat_ids:
                with self.changed:
                    observation = self.latest.get(number)
                if observation is None:
                    continue
                try:
                    self.app.send(number, *observation)
                except ValueError as exc:
                    print(f"SeatSense: {exc} Retrying in 10s.", file=sys.stderr, flush=True)
                    retry_after = time.monotonic() + 10
                    break

    def close(self):
        with self.changed:
            self.stopping = True
            self.changed.notify()
        self.worker.join()


class GridPublisher(SeatPublisher):
    def __init__(self, app, seat_ids):
        if (not isinstance(seat_ids, (tuple, list)) or len(seat_ids) != 6
                or not all(type(s) is int and 1 <= s <= 288 for s in seat_ids) or len(set(seat_ids)) != 6):
            raise ValueError("--app-seats requires six distinct SeatSense seat numbers (1..288).")
        super().__init__(app, seat_ids)

    def update(self, seats, captured):
        latest = {}
        for seat in seats:
            number = self.seat_ids[seat["slot"] - 1]
            seat["app_seat_id"] = number
            if seat["confirmed_this_frame"]:
                state = seat["state"]
                latest[number] = ((state == "occupied", state == "away"), captured)
        self.submit(latest)

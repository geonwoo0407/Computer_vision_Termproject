import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from app import create_app
from test_app import authenticate, register


class AutoReturnTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = str(Path(temp.name) / 'seats.db')
        self.app = create_app(self.database)
        self.student = self.app.test_client()
        self.manager = self.app.test_client()
        register(self.student, '240010')
        authenticate(self.app, self.manager)
        self.base = time.time()
        self.now = self.base
        self.mode = 'camera'
        self.action(self.manager, 'mode', mode=self.mode)

    def at(self, seconds):
        self.now = self.base + seconds

    def action(self, client, action, **fields):
        with patch('app.time.time', return_value=self.now):
            response = client.post('/api/action', json=dict(action=action, seat_id=7, **fields))
        self.assertEqual(response.status_code, 200, response.json)
        return response.json

    def detect(self, occupied=False, belongings=False):
        return self.action(self.manager, 'detect', source=self.mode,
                           occupied=occupied, belongings=belongings)['seats'][6]

    def snapshot(self):
        with patch('app.time.time', return_value=self.now):
            return self.student.get('/api/seats').json

    def depart(self):
        self.action(self.student, 'reserve')
        self.detect(occupied=True)
        self.detect()

    def empty_until(self, start, end):
        for elapsed in range(start, end + 1, 5):
            self.at(elapsed)
            result = self.detect()
        return result

    def test_empty_reserved_seat_waits_at_ten_seconds_until_admin_returns_it(self):
        self.depart()
        self.at(5)
        self.detect()
        self.at(9.999)
        self.assertFalse(self.detect()['return_pending'])
        self.at(10)
        seat = self.detect()
        self.assertTrue(seat['reserved'] and seat['return_pending'])
        self.assertEqual(seat['admin_status'], 'exit-return-pending')
        self.at(60)
        self.assertTrue(self.snapshot()['seats'][6]['reserved'])
        self.action(self.manager, 'force_return')
        self.assertIsNone(self.snapshot()['my_reservation'])
        self.assertEqual(self.snapshot()['seats'][6]['color'], 'empty')

    def test_new_reservation_waiting_for_arrival_is_preserved(self):
        self.action(self.student, 'reserve')
        self.assertTrue(self.empty_until(0, 120)['reserved'])
        self.assertFalse(self.snapshot()['seats'][6]['return_pending'])

    def test_simultaneous_reports_request_return_only_once(self):
        self.depart()
        self.at(5)
        self.detect()
        other = self.app.test_client()
        authenticate(self.app, other)
        gate = threading.Barrier(2)
        def report(client):
            gate.wait(timeout=5)
            return client.post('/api/action', json=dict(action='detect', source='camera',
                seat_id=7, occupied=False, belongings=False)).status_code
        with patch('app.time.time', return_value=self.base + 10):
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(list(pool.map(report, (self.manager, other))), [200, 200])
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM reservation_events WHERE action='return_requested'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM reservations WHERE status='active'").fetchone()[0], 1)

    def test_previous_occupant_does_not_count_as_new_reservations_use(self):
        self.detect(occupied=True, belongings=True)
        self.detect(belongings=True)
        self.action(self.student, 'reserve', confirm_occupied=True)
        self.assertTrue(self.empty_until(0, 90)['reserved'])
        self.assertFalse(self.snapshot()['seats'][6]['return_pending'])

    def test_person_return_before_deadline_cancels_and_restarts_clock(self):
        self.depart()
        self.at(5)
        self.detect()
        self.at(9)
        self.assertIsNone(self.detect(occupied=True)['empty_since'])
        self.at(10)
        self.assertEqual(self.detect()['empty_since'], self.base + 10)
        self.at(15)
        self.detect()
        self.at(20)
        self.assertTrue(self.detect()['return_pending'])

    def test_bag_change_uses_same_departure_but_twenty_second_deadline(self):
        self.depart()
        self.at(5)
        self.detect(belongings=True)
        self.at(10)
        self.assertFalse(self.detect(belongings=True)['return_pending'])
        self.at(15)
        self.detect(belongings=True)
        self.at(20)
        seat = self.detect(belongings=True)
        self.assertTrue(seat['reserved'] and seat['return_pending'])
        self.assertEqual(seat['return_reason'], 'belongings')

    def test_camera_outage_is_not_counted_as_empty_time(self):
        self.depart()
        self.at(5)
        self.detect()
        self.at(120)
        seat = self.detect()
        self.assertFalse(seat['return_pending'])
        self.assertEqual(seat['empty_since'], self.now)
        self.at(125)
        self.detect()
        self.at(130)
        self.assertTrue(self.detect()['return_pending'])

    def test_restart_preserves_pending_reservation(self):
        self.depart()
        self.at(5)
        self.detect()
        self.at(10)
        self.detect()
        restarted = create_app(self.database)
        seat = restarted.test_client().get('/api/seats').json['seats'][6]
        self.assertTrue(seat['return_pending'] and seat['reserved'])

    def test_demo_stream_requests_return_without_new_detection(self):
        self.mode = 'demo'
        self.action(self.manager, 'mode', mode=self.mode)
        self.depart()
        with patch('app.time.time', return_value=self.now):
            stream = self.student.get('/api/live', buffered=False)
        self.addCleanup(stream.close)
        messages = iter(stream.response)
        next(messages)
        self.at(10)
        with patch('app.time.time', return_value=self.now):
            snapshot = json.loads(next(messages).decode().removeprefix('data: '))
        self.assertTrue(snapshot['seats'][6]['reserved'] and snapshot['seats'][6]['return_pending'])
        self.assertIsNotNone(snapshot['my_reservation'])

    def test_force_return_is_admin_only_and_unreserved_empty_is_immediately_available(self):
        self.depart()
        self.at(5)
        self.detect()
        self.at(10)
        self.detect()
        self.assertEqual(self.student.post('/api/action', json=dict(action='force_return', seat_id=7)).status_code, 403)
        self.action(self.manager, 'force_return')
        self.detect(occupied=True)
        seat = self.detect()
        self.assertFalse(seat['reserved'] or seat['away'] or seat['return_pending'])
        self.assertEqual(seat['color'], 'empty')


if __name__ == '__main__':
    unittest.main()

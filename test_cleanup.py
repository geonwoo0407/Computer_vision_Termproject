import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from app import create_app
from test_app import authenticate, register


class CleanupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = str(Path(temp.name) / 'seats.db')
        self.app = create_app(self.database)
        self.student = self.app.test_client()
        self.other = self.app.test_client()
        self.manager = self.app.test_client()
        register(self.student, '240030')
        register(self.other, '240031')
        authenticate(self.app, self.manager)
        self.base = time.time()
        self.elapsed = 0
        self.mode = 'camera'
        self.action(self.manager, 'mode', mode=self.mode)

    def action(self, client, action, expected=200, **fields):
        payload = dict(action=action, seat_id=7)
        payload.update(fields)
        with patch('app.time.time', return_value=self.base + self.elapsed):
            response = client.post('/api/action', json=payload)
        self.assertEqual(response.status_code, expected, response.json)
        return response.json

    def detect(self, at, occupied=False, belongings=True):
        self.elapsed = at
        return self.action(self.manager, 'detect', source=self.mode,
                           occupied=occupied, belongings=belongings)['seats'][6]

    def snapshot(self):
        with patch('app.time.time', return_value=self.base + self.elapsed):
            return self.student.get('/api/seats').json

    def leave_bag(self, reserved=True):
        if reserved:
            self.action(self.student, 'reserve')
        self.detect(0, occupied=True)
        self.detect(0)

    def wait_with_bag(self):
        for t in range(5, 21, 5):
            seat = self.detect(t)
        return seat

    def test_cleaned_seat_stays_pending_until_admin_returns_then_opens_immediately(self):
        self.leave_bag()
        for t in (5, 10, 15, 19.999):
            self.assertFalse(self.detect(t)['return_pending'])
        seat = self.detect(20)
        self.assertTrue(seat['return_pending'] and seat['reserved'])
        self.assertEqual(seat['admin_status'], 'away-return-pending')
        for t in range(25, 66, 5):
            seat = self.detect(t, belongings=False)
            self.assertTrue(seat['return_pending'] and seat['reserved'])
        result = self.action(self.manager, 'force_return')
        self.assert_open(result['seats'][6])
        self.assertIsNone(self.snapshot()['my_reservation'])
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute('SELECT status FROM reservations').fetchone()[0], 'force_return')
        self.action(self.other, 'reserve')

    def assert_open(self, seat):
        for field in ('reserved', 'occupied', 'belongings', 'used', 'away', 'return_pending', 'cleanup_pending'):
            self.assertFalse(seat[field], field)
        self.assertEqual(seat['color'], 'empty')
        self.assertEqual(seat['admin_status'], 'available')
        for field in ('departure_since', 'bag_away_since', 'empty_since', 'cleanup_empty_since'):
            self.assertIsNone(seat[field], field)

    def test_admin_cleanup_confirmation_clears_old_detection_and_owner_ids(self):
        self.leave_bag()
        self.wait_with_bag()
        self.action(self.manager, 'detect', source=self.mode, occupied=True, belongings=True,
                    occupant_owner_id='cleaner', belongings_owner_id='old-bag-owner')
        result = self.action(self.manager, 'force_return')
        self.assert_open(result['seats'][6])
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute('SELECT occupant_owner_id,belongings_owner_id,belongings_only_since FROM seats WHERE id=7').fetchone(), (None, None, None))
        self.assert_open(self.detect(25, belongings=False))
        self.action(self.other, 'reserve')

    def test_new_detection_after_admin_return_is_still_applied(self):
        self.leave_bag()
        self.wait_with_bag()
        self.action(self.manager, 'force_return')
        seat = self.detect(25, occupied=True, belongings=False)
        self.assertTrue(seat['occupied'])
        self.assertEqual(seat['admin_status'], 'unreserved-use')
        self.assertFalse(seat['return_pending'] or seat['cleanup_pending'])

    def test_return_preserves_other_seats_and_adjacent_belongings_owner(self):
        self.leave_bag()
        self.wait_with_bag()
        self.action(self.manager, 'detect', seat_id=8, source=self.mode,
                    occupied=True, belongings=False, occupant_owner_id='neighbor')
        self.action(self.manager, 'detect', seat_id=9, source=self.mode,
                    occupied=False, belongings=True, belongings_owner_id='neighbor')
        result = self.action(self.manager, 'force_return')
        self.assert_open(result['seats'][6])
        self.assertTrue(result['seats'][7]['occupied'])
        adjacent = result['seats'][8]
        self.assertTrue(adjacent['belongings'] and adjacent['belongings_owner_elsewhere'])
        self.assertEqual(adjacent['belongings_owner_seat_ids'], [8])
        self.assertFalse(adjacent['away'] or adjacent['return_pending'])

    def test_pending_and_student_return_cleanup_block_reservation_override(self):
        self.leave_bag()
        self.wait_with_bag()
        self.action(self.other, 'reserve', expected=409, confirm_occupied=True)
        self.action(self.student, 'return')
        self.action(self.other, 'reserve', expected=409, confirm_occupied=True)
        self.action(self.manager, 'grant', expected=409)
        for t in range(25, 61, 5):
            self.assertTrue(self.detect(t, belongings=False)['cleanup_pending'])
        self.assert_open(self.action(self.manager, 'force_return')['seats'][6])
        self.action(self.other, 'reserve')

    def test_unreserved_used_bag_seat_requires_admin_but_unattended_bag_does_not(self):
        for t in range(0, 61, 5):
            self.assertFalse(self.detect(t)['return_pending'])
        self.detect(65, occupied=True)
        for t in range(70, 91, 5):
            seat = self.detect(t)
        self.assertTrue(seat['return_pending'])
        self.assertFalse(seat['reserved'])
        self.assertEqual(seat['admin_status'], 'away-return-pending')
        self.assert_open(self.action(self.manager, 'force_return')['seats'][6])

    def test_only_admin_can_confirm_cleanup_and_duplicate_return_is_rejected(self):
        self.leave_bag()
        self.wait_with_bag()
        self.action(self.student, 'force_return', expected=403)
        self.action(self.other, 'force_return', expected=403)
        self.assertTrue(self.snapshot()['seats'][6]['return_pending'])
        self.action(self.manager, 'force_return')
        self.action(self.other, 'reserve')
        self.action(self.manager, 'force_return', expected=409)
        self.assertTrue(self.snapshot()['seats'][6]['reserved'])

    def test_camera_outage_does_not_create_pending(self):
        self.leave_bag()
        for t in (5, 10, 15):
            self.detect(t)
        self.assertFalse(self.detect(120)['return_pending'])
        for t in (125, 130, 135, 140):
            seat = self.detect(t)
        self.assertTrue(seat['return_pending'])

    def test_only_admin_can_cancel_pending_for_returned_user(self):
        self.leave_bag()
        self.wait_with_bag()
        self.detect(25, occupied=True)
        self.action(self.student, 'cancel_cleanup', expected=403)
        self.action(self.manager, 'cancel_cleanup')
        seat = self.snapshot()['seats'][6]
        self.assertFalse(seat['return_pending'])
        self.assertTrue(seat['reserved'] and seat['occupied'])

    def test_move_cannot_target_pending_seat(self):
        self.leave_bag(reserved=False)
        self.wait_with_bag()
        self.action(self.other, 'reserve', seat_id=8)
        self.action(self.other, 'move', seat_id=8, target_id=7, expected=409)

    def test_demo_cleanup_never_auto_opens_and_admin_return_is_immediate(self):
        self.mode = 'demo'
        self.action(self.manager, 'mode', mode=self.mode)
        self.leave_bag()
        self.elapsed = 20
        self.assertTrue(self.snapshot()['seats'][6]['return_pending'])
        self.action(self.student, 'return')
        self.detect(25, belongings=False)
        self.elapsed = 120
        self.assertTrue(self.snapshot()['seats'][6]['cleanup_pending'])
        self.assert_open(self.action(self.manager, 'force_return')['seats'][6])


if __name__ == '__main__':
    unittest.main()

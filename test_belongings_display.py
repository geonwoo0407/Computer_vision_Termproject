from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from app import create_app
from test_app import authenticate, register


class BelongingsDisplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = str(Path(temp.name) / 'seats.db')
        self.app = create_app(self.database)
        self.manager = self.app.test_client()
        self.student = self.app.test_client()
        authenticate(self.app, self.manager)
        register(self.student, '240003')
        self.started = time.time()

    def detect(self, seat=7, occupied=False, belongings=True, **fields):
        response = self.manager.post('/api/action', json=dict(
            action='detect', source='demo', seat_id=seat,
            occupied=occupied, belongings=belongings, **fields))
        self.assertEqual(response.status_code, 200)
        return response.json['seats'][seat - 1]

    def seat(self, seat=7):
        return self.student.get('/api/seats').json['seats'][seat - 1]

    def test_grace_survives_repeated_observations_and_restart(self):
        with patch('app.time.time', return_value=self.started):
            self.assertEqual(self.detect()['belongings_pending_until'], self.started + 3)
        with patch('app.time.time', return_value=self.started + 2.9):
            self.assertEqual(self.detect()['belongings_pending_until'], self.started + 3)
        client = create_app(self.database).test_client()
        self.assertEqual(client.get('/api/seats').json['seats'][6]['belongings_pending_until'], self.started + 3)

    def test_leaving_and_removing_bag_start_new_grace_periods(self):
        with patch('app.time.time', return_value=self.started):
            self.assertIsNone(self.detect(occupied=True)['belongings_pending_until'])
            seat = self.detect()
            self.assertTrue(seat['away'])
            self.assertEqual(seat['belongings_pending_until'], self.started + 3)
            self.assertIsNone(self.detect(belongings=False)['belongings_pending_until'])
        with patch('app.time.time', return_value=self.started + 10):
            self.assertEqual(self.detect()['belongings_pending_until'], self.started + 13)

    def test_matching_owner_requires_a_currently_occupied_other_seat(self):
        self.detect(belongings_owner_id='P001')
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])
        self.assertEqual(self.seat()['belongings_owner_seat_ids'], [])
        self.detect(seat=8, occupied=True, occupant_owner_id='P002')
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.assertTrue(self.seat()['belongings_owner_elsewhere'])
        self.assertEqual(self.seat()['belongings_owner_seat_ids'], [8])
        self.assertFalse(self.seat()['away'])
        # Clearing a match must not depend on the bag seat changing.
        self.detect(seat=8, occupied=True, occupant_owner_id=None)
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])
        self.assertEqual(self.seat()['belongings_owner_seat_ids'], [])
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.detect(seat=8, occupied=False)
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])
        self.detect(seat=8, occupied=True)
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])

    def test_same_seat_person_and_bag_are_not_bag_only(self):
        self.detect(occupied=True, occupant_owner_id='P001', belongings_owner_id='P001')
        seat = self.seat()
        self.assertTrue(seat['occupied'])
        self.assertTrue(seat['belongings'])
        self.assertFalse(seat['belongings_owner_elsewhere'])
        self.assertEqual(seat['belongings_owner_seat_ids'], [])
        self.assertIsNone(seat['belongings_pending_until'])

    def test_owner_seat_number_changes_when_the_person_moves(self):
        self.detect(belongings_owner_id='P001')
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.assertEqual(self.seat()['belongings_owner_seat_ids'], [8])
        self.detect(seat=8, occupied=False, belongings=False)
        self.detect(seat=9, occupied=True, occupant_owner_id='P001')
        self.assertEqual(self.seat()['belongings_owner_seat_ids'], [9])

    def test_reservation_account_is_not_a_camera_owner_and_ids_are_private(self):
        identity = self.student.get('/api/seats').json['viewer_id']
        self.student.post('/api/action', json=dict(action='reserve', seat_id=8))
        self.detect(seat=8, occupied=True)
        self.detect(belongings_owner_id=identity)
        self.assertFalse(self.seat()['belongings_owner_elsewhere'])
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.detect(belongings_owner_id='P001')
        for client in (self.student, self.app.test_client()):
            seats = client.get('/api/seats').json['seats']
            self.assertTrue(seats[6]['belongings_owner_elsewhere'])
            for seat in seats:
                for key in ('owner_id', 'occupant_owner_id', 'belongings_owner_id'):
                    self.assertNotIn(key, seat)

    def test_confirmation_still_required_during_grace_and_matching_owner(self):
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.detect(belongings_owner_id='P001')
        payload = dict(action='reserve', seat_id=7)
        self.assertEqual(self.student.post('/api/action', json=payload).status_code, 409)
        payload['confirm_occupied'] = True
        response = self.student.post('/api/action', json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json['seats'][6]['reserved'])
        self.assertTrue(response.json['seats'][6]['belongings'])
        other = self.app.test_client()
        register(other, '240004')
        self.assertEqual(other.post('/api/action', json=payload).status_code, 409)

    def test_invalid_owner_is_rejected_and_reset_clears_tracking_state(self):
        for key in ('occupant_owner_id', 'belongings_owner_id'):
            for value in (True, 123, [], 'x' * 129):
                response = self.manager.post('/api/action', json=dict(
                    action='detect', source='demo', seat_id=7,
                    occupied=True, belongings=True, **{key: value}))
                self.assertEqual(response.status_code, 400)
        self.detect(seat=8, occupied=True, occupant_owner_id='P001')
        self.detect(belongings_owner_id='P001')
        self.manager.post('/api/action', json=dict(action='reset'))
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute('SELECT occupant_owner_id, belongings_owner_id, belongings_only_since FROM seats WHERE id=7').fetchone(), (None, None, None))
            self.assertIsNone(db.execute('SELECT occupant_owner_id FROM seats WHERE id=8').fetchone()[0])

    def test_existing_bag_timestamp_is_preserved_on_migration(self):
        legacy = str(Path(self.database).with_name('legacy.db'))
        with sqlite3.connect(legacy) as db:
            db.execute('CREATE TABLE seats (id INTEGER PRIMARY KEY, reserved INTEGER DEFAULT 0, occupied INTEGER DEFAULT 0, belongings INTEGER DEFAULT 0, used INTEGER DEFAULT 0, away_since REAL, updated REAL)')
            db.execute('INSERT INTO seats VALUES (7, 1, 0, 1, 1, 900, 1000)')
        migrated = create_app(legacy).test_client()
        seat = migrated.get('/api/seats').json['seats'][6]
        self.assertTrue(seat['reserved'])
        self.assertEqual(seat['away_since'], 900)
        self.assertEqual(seat['belongings_pending_until'], 1003)


if __name__ == '__main__':
    unittest.main()

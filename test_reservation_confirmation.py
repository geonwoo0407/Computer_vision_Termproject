from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest

from app import create_app
from test_app import authenticate, register


class ReservationConfirmationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = create_app(str(Path(temp.name) / 'seats.db'))
        self.student = self.app.test_client()
        self.other = self.app.test_client()
        self.manager = self.app.test_client()
        register(self.student, '240001')
        register(self.other, '240002')
        authenticate(self.app, self.manager)
        self.manager.post('/api/action', json={'action': 'mode', 'mode': 'camera'})

    def detect(self, occupied, belongings):
        response = self.manager.post('/api/action', json={
            'action': 'detect', 'source': 'camera', 'seat_id': 7,
            'occupied': occupied, 'belongings': belongings,
            'belongings_owner_id': 'bag-track-1' if belongings else None,
        })
        self.assertEqual(response.status_code, 200)

    def seat(self):
        return self.manager.get('/api/seats?view=admin').json['seats'][6]

    def reserve(self, client=None, **fields):
        return (client or self.student).post('/api/action', json={
            'action': 'reserve', 'seat_id': 7, **fields,
        })

    def test_unreserved_person_leaves_bag_and_another_student_confirms(self):
        self.detect(True, True)
        self.detect(False, True)
        before = self.seat()
        self.assertTrue(before['away'])
        for value in (None, False, 'true', 1):
            fields = {} if value is None else {'confirm_occupied': value}
            response = self.reserve(**fields)
            self.assertEqual(response.status_code, 409)
            self.assertIn('누군가 사용 중', response.json['error'])
        self.assertFalse(self.seat()['reserved'])

        response = self.reserve(confirm_occupied=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['my_reservation']['seat_id'], 7)
        self.assertTrue(response.json['seats'][6]['mine'])
        after = self.seat()
        for key in ('occupied', 'belongings', 'used', 'away_since', 'updated', 'belongings_owner_id'):
            self.assertEqual(after[key], before[key], key)
        self.assertTrue(after['reserved'])
        self.assertFalse(after['warning'])
        self.assertEqual(self.reserve(self.other, confirm_occupied=True).status_code, 409)

    def test_bag_without_prior_person_also_requires_confirmation(self):
        self.detect(False, True)
        self.assertFalse(self.seat()['away'])
        self.assertEqual(self.reserve().status_code, 409)
        self.assertEqual(self.reserve(confirm_occupied=True).status_code, 200)
        self.assertTrue(self.seat()['belongings'])
        self.assertFalse(self.seat()['away'])

    def test_reserved_away_seat_cannot_be_taken_with_confirmation(self):
        self.assertEqual(self.reserve(self.other).status_code, 200)
        self.detect(True, True)
        self.detect(False, True)
        before = self.seat()
        self.assertEqual(self.reserve(confirm_occupied=True).status_code, 409)
        self.assertEqual(self.seat()['owner_id'], before['owner_id'])
        self.assertEqual(self.seat()['away_since'], before['away_since'])

    def test_confirmation_survives_person_leaving_while_dialog_is_open(self):
        self.detect(True, True)
        self.assertEqual(self.reserve().status_code, 409)
        self.detect(False, True)
        self.assertEqual(self.reserve(confirm_occupied=True).status_code, 200)

    def test_confirmation_does_not_allow_two_reservations(self):
        response = self.student.post('/api/action', json={'action': 'reserve', 'seat_id': 8})
        self.assertEqual(response.status_code, 200)
        self.detect(True, True)
        self.detect(False, True)
        self.assertEqual(self.reserve(confirm_occupied=True).status_code, 409)
        self.assertFalse(self.seat()['reserved'])
        self.assertEqual(self.student.get('/api/seats').json['my_reservation']['seat_id'], 8)

    def test_two_confirmations_cannot_take_the_same_away_seat(self):
        self.detect(True, True)
        self.detect(False, True)
        gate = threading.Barrier(2)

        def submit(client):
            gate.wait(timeout=5)
            return self.reserve(client, confirm_occupied=True).status_code

        with ThreadPoolExecutor(2) as pool:
            codes = list(pool.map(submit, (self.student, self.other)))
        self.assertCountEqual(codes, [200, 409])
        self.assertTrue(self.seat()['away'])
        self.assertTrue(self.seat()['belongings'])


if __name__ == '__main__':
    unittest.main()

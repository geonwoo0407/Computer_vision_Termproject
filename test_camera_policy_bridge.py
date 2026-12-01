"""Exercise tracked camera reports through the real Flask policy and admin actions."""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / 'computer_vision_term'))
from app import create_app
from seat_app import SeatApp
from seat_roi import SeatROIManager
from tracked_seats import TrackedSeatPublisher
from test_app import authenticate, register


PERSON = {'class_name': 'person', 'bbox': [22, 10, 60, 108], 'center': [41, 59],
          'confidence': .95, 'owner_id': 'P001', 'seat_id': '7'}
BAG = {'class_name': 'backpack', 'bbox': [94, 85, 120, 108], 'center': [107, 96],
       'confidence': .95, 'owner_id': 'P001'}
OWN_BAG = dict(BAG, bbox=[25, 85, 55, 108], center=[40, 96])


class CameraPolicyBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = create_app(str(Path(temp.name) / 'seats.db'))
        self.app.config['PUSH_BACKGROUND'] = False
        self.manager, self.student = self.app.test_client(), self.app.test_client()
        authenticate(self.app, self.manager)
        register(self.student, '240999')
        self.manager.post('/api/action', json={'action': 'mode', 'mode': 'camera'})
        with patch.dict(os.environ, SEAT_ADMIN_PASSWORD='test-only'):
            self.sender = SeatApp('http://127.0.0.1:5000')
        test = self

        class LocalConnection:
            def __init__(self, *args, **kwargs):
                pass

            def request(self, method, path, body, headers):
                test.payloads.append(json.loads(body))
                self.response = test.manager.post(path, json=json.loads(body))
                test.assertIn(self.response.status_code, (200, 409), self.response.json)

            def getresponse(self):
                return SimpleNamespace(status=self.response.status_code, read=lambda: self.response.data)

            def close(self):
                pass

        self.sender.connection = LocalConnection
        self.payloads = []
        layout = SeatROIManager({'calibrated': True, 'image_size': {'width': 160, 'height': 120},
            'seats': [
                {'seat_id': '7', 'rectangle': [20, 60, 65, 80], 'desk_rectangle': [15, 82, 68, 115]},
                {'seat_id': '8', 'rectangle': [85, 60, 130, 80], 'desk_rectangle': [83, 82, 139, 115]},
            ]})
        self.publisher = TrackedSeatPublisher(self.sender, {'front': layout, 'rear': layout},
                                              max_age=1., sample_gap_s=0.)
        self.addCleanup(self.publisher.close)
        self.base = time.time()

    def sample(self, elapsed, items):
        def deliver(rows):
            for seat, row in rows.items():
                self.sender.send(seat, *row)
        with patch('time.monotonic', return_value=100. + elapsed), \
                patch('app.time.time', return_value=self.base + elapsed), \
                patch.object(self.publisher, 'submit', side_effect=deliver):
            for serial in ('front', 'rear'):
                self.publisher.update(serial, 100. + elapsed, (160, 120), {'detections': items})
            return self.manager.get('/api/seats?view=admin').json

    def begin_reserved_use(self):
        self.assertEqual(self.student.post('/api/action', json={'action': 'reserve', 'seat_id': 7}).status_code, 200)
        for quarter in range(13):
            self.sample(quarter / 4, [PERSON])

    def test_empty_departure_counts_from_first_absent_frame_and_admin_reopens(self):
        self.begin_reserved_use()
        for quarter in range(16, 56):
            state = self.sample(quarter / 4, [])
            self.assertFalse(state['seats'][6]['return_pending'])
        state = self.sample(14, [])
        self.assertTrue(state['seats'][6]['return_pending'])
        self.assertEqual(state['seats'][6]['return_reason'], 'empty')
        self.assertTrue(any(p.get('absence_seconds') == 10 for p in self.payloads if p['seat_id'] == 7))
        response = self.manager.post('/api/action', json={'action': 'force_return', 'seat_id': 7})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json['seats'][6]['reserved'])
        self.assertEqual(response.json['seats'][6]['color'], 'empty')

    def test_bag_departure_waits_twenty_seconds_and_keeps_owner_id(self):
        self.begin_reserved_use()
        for quarter in range(16, 96):
            state = self.sample(quarter / 4, [OWN_BAG])
            self.assertFalse(state['seats'][6]['return_pending'])
        state = self.sample(24, [OWN_BAG])
        self.assertTrue(state['seats'][6]['return_pending'])
        self.assertEqual(state['seats'][6]['return_reason'], 'belongings')
        self.assertTrue(any(p.get('absence_seconds') == 17 for p in self.payloads if p['seat_id'] == 7))
        self.assertEqual(state['seats'][6]['belongings_owner_id'], self.publisher.owner_namespace + ':P001')

    def test_neighbor_bag_reports_owner_seat_and_unreserved_admin_state(self):
        for quarter in range(25):
            state = self.sample(quarter / 4, [PERSON, BAG])
        occupied, bag = state['seats'][6:8]
        self.assertEqual(occupied['admin_status'], 'unreserved-use')
        self.assertEqual(occupied['color'], 'unreserved')
        self.assertFalse(occupied['reserved'])
        self.assertFalse(bag['occupied'])
        self.assertEqual(bag['belongings_owner_seat_ids'], [7])
        self.assertTrue(bag['belongings_owner_elsewhere'])

    def test_owner_only_changes_send_and_unknown_owner_clears(self):
        for quarter in range(13):
            self.sample(quarter / 4, [PERSON, BAG])
        different = dict(PERSON, owner_id='P002')
        state = self.sample(3.25, [different, BAG])
        self.assertFalse(state['seats'][7]['belongings_owner_elsewhere'])
        state = self.sample(3.5, [different, dict(BAG, owner_id=None)])
        self.assertIsNone(state['seats'][7]['belongings_owner_id'])

    def test_passerby_does_not_publish_occupied_before_seat_confirmation(self):
        for quarter in range(25):
            self.sample(quarter / 4, [])
        for quarter in range(25, 49):
            state = self.sample(quarter / 4, [dict(PERSON, seat_id=None)])
            self.assertFalse(state['seats'][6]['occupied'])
        for quarter in range(49, 57):
            state = self.sample(quarter / 4, [PERSON])
            self.assertFalse(state['seats'][6]['occupied'])
        state = self.sample(14.25, [PERSON])
        self.assertTrue(state['seats'][6]['occupied'])

    def test_app_reset_to_demo_recovers_while_occupied_state_is_unchanged(self):
        for quarter in range(13):
            self.sample(quarter / 4, [PERSON])
        self.manager.post('/api/action', json={'action': 'mode', 'mode': 'demo'})
        self.manager.post('/api/action', json={'action': 'reset'})
        for quarter in range(13, 33):
            state = self.sample(quarter / 4, [PERSON])
        self.assertEqual(state['mode'], 'camera')
        self.assertTrue(state['seats'][6]['occupied'])
        self.assertIn({'action': 'mode', 'mode': 'camera'}, self.payloads)


if __name__ == '__main__':
    unittest.main()

from contextlib import closing
from functools import partial
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization

from app import create_app
from seat_push import encode
from pywebpush import webpush
from test_app import authenticate, register


class DeparturePushTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = str(Path(temp.name) / 'seats.db')
        self.app = create_app(self.database)
        self.app.config['PUSH_BACKGROUND'] = False
        self.push = self.app.extensions['seat_push']
        self.student, self.other, self.manager = (self.app.test_client() for _ in range(3))
        register(self.student, '240080')
        register(self.other, '240081')
        authenticate(self.app, self.manager)
        self.base = time.time()
        self.now = self.base
        self.action(self.manager, action='mode', mode='camera')
        public = ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        self.sub = dict(endpoint='https://fcm.googleapis.com/fcm/send/test-only',
                        keys=dict(auth=encode(b'0123456789abcdef'), p256dh=encode(public)))
        self.assertEqual(self.student.post('/api/push/subscribe', json=self.sub).status_code, 200)
        # Mocked request time must not predate the cookie renewed by subscribing.
        self.base = self.now = time.time()

    def action(self, client, **fields):
        with patch('app.time.time', return_value=self.now):
            response = client.post('/api/action', json=dict(seat_id=7, **fields))
        self.assertEqual(response.status_code, 200, response.json)
        return response.json

    def detect(self, elapsed, occupied=False, belongings=False, **extra):
        self.now = self.base + elapsed
        return self.action(self.manager, action='detect', source='camera',
                           occupied=occupied, belongings=belongings, **extra)

    def leave(self, belongings=False, subscribed=True):
        self.action(self.student, action='reserve')
        self.detect(0, occupied=True, belongings=belongings)
        # Fusion takes five seconds, but the timer must start at the first absent frame.
        return self.detect(5, belongings=belongings, absence_seconds=5)

    def test_empty_warning_at_five_then_admin_pending_at_ten(self):
        result = self.leave()
        self.assertIsNone(result['departure_warning'])  # The manager is not the owner.
        with patch('app.time.time', return_value=self.base + 5):
            warning = self.student.get('/api/seats').json['departure_warning']
            self.assertIsNone(self.other.get('/api/seats').json['departure_warning'])
        self.assertEqual(warning['warning_at'], self.base + 5)
        self.assertEqual(warning['return_at'], self.base + 10)
        sender = Mock()
        self.push.deliver_due(self.base + 4.999, sender)
        sender.assert_not_called()
        self.push.deliver_due(self.base + 5, sender)
        sender.assert_called_once()
        payload = json.loads(sender.call_args.kwargs['data'])
        self.assertIn('돌아오거나', payload['body'])
        self.assertIn('10초가 지나면 관리자 반납 대기', payload['body'])
        self.assertEqual(payload['expires_at'], self.base + 10)
        self.assertEqual(sender.call_args.kwargs['ttl'], 5)
        self.push.deliver_due(self.base + 6, sender)
        sender.assert_called_once()
        seat = self.detect(10, absence_seconds=10)['seats'][6]
        self.assertTrue(seat['reserved'] and seat['return_pending'])
        self.assertEqual(seat['return_reason'], 'empty')

    def test_bag_warning_at_seventeen_then_admin_pending_at_twenty(self):
        self.leave(belongings=True)
        self.detect(10, belongings=True, absence_seconds=10)
        self.detect(15, belongings=True, absence_seconds=15)
        with patch('app.time.time', return_value=self.base + 15):
            warning = self.student.get('/api/seats').json['departure_warning']
        self.assertEqual(warning['warning_at'], self.base + 17)
        self.assertEqual(warning['return_at'], self.base + 20)
        sender = Mock()
        self.push.deliver_due(self.base + 16.999, sender)
        sender.assert_not_called()
        self.push.deliver_due(self.base + 17, sender)
        sender.assert_called_once()
        payload = json.loads(sender.call_args.kwargs['data'])
        self.assertIn('20초가 지나면 관리자 반납 대기', payload['body'])
        self.assertEqual(sender.call_args.kwargs['ttl'], 3)
        self.push.deliver_due(self.base + 18, sender)
        sender.assert_called_once()
        seat = self.detect(20, belongings=True, absence_seconds=20)['seats'][6]
        self.assertTrue(seat['reserved'] and seat['return_pending'])
        self.assertEqual(seat['return_reason'], 'belongings')

    def test_person_return_cancels_push_and_restarts_clock_on_next_departure(self):
        self.leave(belongings=True)
        self.detect(9, occupied=True)
        sender = Mock()
        self.push.deliver_due(self.base + 17, sender)
        sender.assert_not_called()
        self.detect(14, belongings=True, absence_seconds=4)
        with patch('app.time.time', return_value=self.base + 14):
            warning = self.student.get('/api/seats').json['departure_warning']
        self.assertEqual(warning['warning_at'], self.base + 27)
        self.assertEqual(warning['return_at'], self.base + 30)

    def test_bag_changes_retime_push_without_resetting_departure(self):
        self.leave(belongings=True)
        self.detect(7, belongings=False, absence_seconds=7)
        sender = Mock()
        self.push.deliver_due(self.base + 7, sender)
        self.assertEqual(sender.call_count, 1)
        self.assertIn('10초', json.loads(sender.call_args.kwargs['data'])['body'])
        self.detect(8, belongings=True, absence_seconds=8)
        self.detect(13, belongings=True, absence_seconds=13)
        self.push.deliver_due(self.base + 16.999, sender)
        self.assertEqual(sender.call_count, 1)
        self.push.deliver_due(self.base + 17, sender)
        self.assertEqual(sender.call_count, 2)
        self.assertIn('20초', json.loads(sender.call_args.kwargs['data'])['body'])
        self.detect(18, belongings=True, absence_seconds=18)
        seat = self.detect(20, belongings=True, absence_seconds=20)['seats'][6]
        self.assertTrue(seat['reserved'] and seat['return_pending'])
        self.assertFalse(seat['cleanup_pending'])
        self.push.deliver_due(self.base + 20, sender)
        self.assertEqual(sender.call_count, 2)

    def test_unreserved_person_does_not_generate_personal_push(self):
        self.detect(0, occupied=True, belongings=True)
        for elapsed in (5, 10, 15, 20):
            result = self.detect(elapsed, belongings=True, absence_seconds=elapsed)
        self.assertTrue(result['seats'][6]['return_pending'])
        self.assertIsNone(self.student.get('/api/seats').json['departure_warning'])
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM push_jobs').fetchone()[0], 0)

    def test_stale_camera_or_expired_warning_never_sends(self):
        self.leave(belongings=True)
        sender = Mock()
        self.push.deliver_due(self.base + 17, sender)
        self.push.deliver_due(self.base + 21, sender)
        sender.assert_not_called()

    def test_logout_detaches_only_this_device(self):
        self.leave()
        self.student.post('/api/student/logout', json={})
        sender = Mock()
        self.push.deliver_due(self.base + 5, sender)
        sender.assert_not_called()

    def test_account_switch_does_not_receive_previous_students_warning(self):
        self.leave()
        response = self.student.post('/api/login', json=dict(student_number='240081', password='seat-test123'))
        self.assertEqual(response.status_code, 200)
        sender = Mock()
        self.push.deliver_due(self.base + 5, sender)
        sender.assert_not_called()

    def test_vapid_key_persists_and_subscription_validation_blocks_arbitrary_urls(self):
        first = self.student.get('/api/push/config').json['public_key']
        restarted = create_app(self.database)
        restarted.config['PUSH_BACKGROUND'] = False
        self.assertEqual(self.push.vapid().private_pem(), restarted.extensions['seat_push'].vapid().private_pem())
        self.assertTrue(first)
        for endpoint in ('http://127.0.0.1/secret', 'https://example.com/push',
                         'https://fcm.googleapis.com@127.0.0.1/', 'https://fcm.googleapis.com:444/push'):
            response = self.student.post('/api/push/subscribe', json={**self.sub, 'endpoint':endpoint})
            self.assertEqual(response.status_code, 400)
        self.assertEqual(self.app.test_client().post('/api/push/subscribe', json=self.sub).status_code, 401)

    def test_restart_updates_previously_queued_deadlines(self):
        self.leave()
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('UPDATE push_jobs SET notify_at=?,deadline=?', (self.base+10, self.base+20))
        restarted = create_app(self.database)
        restarted.config['PUSH_BACKGROUND'] = False
        sender = Mock()
        restarted.extensions['seat_push'].deliver_due(self.base+5, sender)
        sender.assert_called_once()
        self.assertEqual(json.loads(sender.call_args.kwargs['data'])['expires_at'], self.base+10)

    def test_transient_push_error_retries_once_without_duplicate_success(self):
        self.leave()
        sender = Mock(side_effect=[OSError('test network failure'), None])
        self.push.deliver_due(self.base + 5, sender)
        self.push.deliver_due(self.base + 5.5, sender)
        self.push.deliver_due(self.base + 6, sender)
        self.push.deliver_due(self.base + 7, sender)
        self.assertEqual(sender.call_count, 2)

    def test_revoked_push_subscription_is_removed(self):
        self.leave()
        error = RuntimeError('subscription gone')
        error.response = Mock(status_code=410)
        self.push.deliver_due(self.base + 5, Mock(side_effect=error))
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM push_subscriptions').fetchone()[0], 0)

    def test_invalid_absence_duration_cannot_modify_seat(self):
        self.action(self.student, action='reserve')
        self.detect(0, occupied=True)
        for value in (True, -1, '20', float('nan'), float('inf'), 86401):
            response = self.manager.post('/api/action', json=dict(action='detect', source='camera',
                seat_id=7, occupied=False, belongings=False, absence_seconds=value))
            self.assertEqual(response.status_code, 400)
        self.assertTrue(self.student.get('/api/seats').json['seats'][6]['occupied'])

    def test_network_jitter_does_not_delay_camera_deadline(self):
        self.action(self.student, action='reserve')
        self.detect(0, occupied=True)
        self.detect(5.1, absence_seconds=5)
        seat = self.detect(10.02, absence_seconds=10)['seats'][6]
        self.assertTrue(seat['return_pending'] and seat['reserved'])

    def test_real_webpush_signing_and_encryption_without_network(self):
        self.leave()
        transport = Mock()
        transport.post.return_value = Mock(status_code=201, text='', headers={})
        self.push.deliver_due(self.base + 5, partial(webpush, requests_session=transport))
        transport.post.assert_called_once()
        headers = {key.lower(): value for key, value in transport.post.call_args.kwargs['headers'].items()}
        self.assertEqual(headers['content-encoding'], 'aes128gcm')
        self.assertTrue(headers['authorization'].startswith('vapid '))
        self.assertIsInstance(transport.post.call_args.kwargs['data'], bytes)
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute('SELECT state FROM push_jobs').fetchone()[0], 'sent')


if __name__ == '__main__':
    unittest.main()

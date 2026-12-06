import unittest
import json
from unittest.mock import MagicMock, patch

from multiview import SeatApp
from seat_fusion import Observation, SeatFusion


class EmptyRefreshTests(unittest.TestCase):
    def setUp(self):
        with patch.dict('os.environ', {'SEAT_ADMIN_PASSWORD': 'test-only'}):
            self.app = SeatApp('http://127.0.0.1:5000')
        self.client = MagicMock()
        self.client.getresponse.return_value.status = 200
        self.app.connection = MagicMock(return_value=self.client)

    def send(self, at, state=(False, False), captured=None):
        with patch('multiview.time.monotonic', return_value=at):
            self.app.send(7, state, at if captured is None else captured)

    def test_empty_refresh_is_periodic_and_not_sent_every_frame(self):
        self.send(100)
        for frame in range(1, 150):
            self.send(100 + frame / 30)
        self.assertEqual(self.client.request.call_count, 1)
        self.send(105)
        self.assertEqual(self.client.request.call_count, 2)
        self.send(105.1, (True, False))
        self.assertEqual(self.client.request.call_count, 3)
        self.send(120, (True, False))
        self.assertEqual(self.client.request.call_count, 3)

    def test_stale_and_future_observations_do_not_extend_empty_confirmation(self):
        self.send(100)
        self.send(105, captured=103)
        self.send(105, captured=106)
        self.assertEqual(self.client.request.call_count, 1)
        self.assertEqual(self.app.delivered_at[7], 100)
        self.send(106)
        self.assertEqual(self.client.request.call_count, 2)

    def test_bag_only_state_refreshes_to_confirm_long_absence(self):
        self.send(100, (False, True))
        self.send(104, (False, True))
        self.assertEqual(self.client.request.call_count, 1)
        self.send(105, (False, True))
        self.assertEqual(self.client.request.call_count, 2)

    def test_failed_refresh_retries_with_fresh_observation(self):
        self.send(100)
        self.client.request.side_effect = OSError('test interruption')
        self.send(105)
        self.assertNotIn(7, self.app.delivered)
        self.client.request.side_effect = None
        self.send(106)
        self.assertEqual(self.client.request.call_count, 2)
        self.send(107)
        self.assertEqual(self.client.request.call_count, 3)
        self.assertEqual(self.app.delivered_at[7], 107)

    def test_all_policy_boundaries_do_not_wait_for_next_refresh(self):
        for now in (104.9, 105, 109.9, 110, 114.9, 115, 116.9, 117, 119.9, 120):
            with patch('multiview.time.monotonic', return_value=now):
                self.app.send(7, (False, False), now, absence_started=100)
        self.assertEqual(self.client.request.call_count, 6)
        payload = json.loads(self.client.request.call_args.args[2])
        self.assertEqual(payload['absence_seconds'], 20)


class DepartureCaptureTests(unittest.TestCase):
    def test_departure_starts_before_stabilization_and_survives_item_changes(self):
        fusion = SeatFusion(['front'])
        for t in range(6):
            result = fusion.update('front', t, {7: Observation(False, False, 'no_change', [])}, t)
        self.assertEqual(result[7][0], 'stable')
        self.assertEqual(fusion.absence_since[7], 0)
        fusion.update('front', 6, {7: Observation(False, None, 'uncertain', [])}, 6)
        self.assertEqual(fusion.absence_since[7], 0)
        fusion.update('front', 7, {7: Observation(False, True, 'change', [])}, 7)
        self.assertEqual(fusion.absence_since[7], 0)

    def test_raw_person_return_and_capture_gap_restart_departure(self):
        fusion = SeatFusion(['front'])
        fusion.update('front', 0, {7: Observation(False, False, 'no_change', [])}, 0)
        fusion.update('front', 1, {7: Observation(True, False, 'no_change', [])}, 1)
        self.assertNotIn(7, fusion.absence_since)
        fusion.update('front', 2, {7: Observation(False, False, 'no_change', [])}, 2)
        self.assertEqual(fusion.absence_since[7], 2)
        fusion.update('front', 4, {7: Observation(False, False, 'no_change', [])}, 4)
        self.assertEqual(fusion.absence_since[7], 4)


if __name__ == '__main__':
    unittest.main()

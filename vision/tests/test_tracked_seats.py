from types import SimpleNamespace
import unittest
from unittest.mock import patch

from seat_roi import SeatROIManager
from tracked_seats import TrackedSeatPublisher, observe_tracks


SIZE = (160, 120)


def layout():
    return SeatROIManager({
        "calibrated": True, "image_size": {"width": 160, "height": 120},
        "seats": [
            {"seat_id": "7", "rectangle": [20, 60, 65, 80], "desk_rectangle": [15, 82, 68, 115]},
            {"seat_id": "8", "rectangle": [85, 60, 130, 80], "desk_rectangle": [83, 82, 139, 115]},
        ],
    })


PERSON = {"class_name": "person", "bbox": [22, 10, 60, 108], "center": [41, 59],
          "stable_track_id": 1, "seat_id": "7", "confidence": .95, "owner_id": "P001"}
BAG = {"class_name": "backpack", "bbox": [94, 85, 120, 108], "center": [107, 96],
       "stable_track_id": 2, "confidence": .95, "owner_id": "P001"}


class TrackedSeatTests(unittest.TestCase):
    def test_person_needs_confirmed_identity_for_the_current_seat(self):
        regions = layout()
        for fields in ({'seat_id': None}, {'seat_id': '8'}, {'seat_identity_pending': True}):
            result = {'detections': [dict(PERSON, **fields)]}
            self.assertEqual(observe_tracks(regions, SIZE, result)[7], (None, False))
        self.assertEqual(observe_tracks(regions, SIZE, {'detections': [PERSON]})[7], (True, False))

    def test_belongings_follow_location_and_stale_assignment_is_not_occupied(self):
        regions = layout()
        result = {"detections": [PERSON, BAG]}
        self.assertEqual(observe_tracks(regions, SIZE, result), {7: (True, False), 8: (False, True)})
        result["detections"] = [BAG]
        result["seat_bindings"] = [{"seat_id": "7", "visible": True}]
        self.assertEqual(observe_tracks(regions, SIZE, result), {7: (False, False), 8: (False, True)})
        result["track_candidates"] = [PERSON]
        self.assertEqual(observe_tracks(regions, SIZE, result)[7], (None, False))

    def test_fresh_pairs_publish_and_occlusion_or_a_missing_view_does_not_clear(self):
        publisher = TrackedSeatPublisher(None, {"front": layout(), "rear": layout()},
                                          max_age=2.5, sample_gap_s=2.)
        self.addCleanup(publisher.close)
        covered = dict(PERSON, bbox=[15, 5, 80, 83])

        def sample(serial, stamp, items):
            result = {"detections": items}
            with patch("tracked_seats.time", SimpleNamespace(monotonic=lambda: stamp + 1.1)):
                publisher.update(serial, stamp, SIZE, result)
            return result["app_seat_fusion"]

        with patch.object(publisher, "submit") as send:
            for stamp in (10., 11.5, 13.):
                sample("front", stamp, [PERSON])
                sample("rear", stamp + .02, [])
            sent = send.call_args.args[0]
            self.assertEqual(set(sent), {7})
            self.assertEqual(sent[7][:3], ((True, False), 13.02, None))
            self.assertEqual(sent[7][3]['occupant_owner_id'], publisher.owner_namespace + ':P001')
            for stamp in (14.5, 16., 17.5, 19., 20.5):
                sample("front", stamp, [covered])
                states = sample("rear", stamp + .02, [])
                self.assertEqual(states[7]["status"], "uncertain")
                self.assertNotIn(7, send.call_args.args[0])
            send.reset_mock()
            for stamp in (22., 23.5, 25., 26.5):
                self.assertFalse(sample("front", stamp, []))
            send.assert_not_called()
            for stamp in (28., 29.5, 31., 32.5, 34.):
                sample("front", stamp, [])
                states = sample("rear", stamp + .02, [])
            self.assertEqual(states[7]["status"], "stable")
            self.assertEqual(send.call_args.args[0][7][:3], ((False, False), 34.02, 28.02))
            self.assertEqual(send.call_args.args[0][7][3],
                             {'occupant_owner_id': None, 'belongings_owner_id': None})

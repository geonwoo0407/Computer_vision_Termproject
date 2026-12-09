import unittest

import numpy as np

from person_reid import PersonReID
from person_tracking import TwoCameraPeople
from recorded_ownership import RecordedOwnership
from recorded_seat_identity import RecordedSeatIdentities
from seat_roi import SeatROIManager
from tracked_seats import observe_tracks


class SeatReplacementTests(unittest.TestCase):
    def setUp(self):
        self.encoder = PersonReID()
        self.layout = SeatROIManager({"calibrated": True, "image_size": {"width": 160, "height": 120},
                                     "seats": [{"seat_id": "8", "rectangle": [20, 50, 104, 105]}]})
        self.seats = RecordedSeatIdentities(self.layout, encoder=self.encoder)
        self.owners = RecordedOwnership(encoder=self.encoder)

    def sample(self, tick, color=None, raw=7):
        frame = np.zeros((120, 160, 3), np.uint8)
        items = []
        if color:
            frame[6:107, 22:100] = color
            items.append(dict(class_name="person", track_id=raw, bbox=[22, 6, 100, 107],
                              center=[61, 56.5], confidence=.95))
        result = {"detections": items, "frame_id": tick, "timestamp": tick / 10}
        self.encoder.begin(frame)
        self.seats.update(result, frame)
        self.owners.link_owners(result, frame)
        return result

    def test_same_seat_and_recycled_detector_id_do_not_transfer_owner(self):
        first, second = (40, 70, 190), (190, 65, 40)
        for tick in range(15):
            row = self.sample(tick, first)
        original = row["detections"][0]["owner_id"]
        self.assertIsNotNone(original)
        self.assertEqual(row["detections"][0]["seat_id"], "8")
        self.sample(15)
        for tick in range(16, 30):
            row = self.sample(tick, second)
            visitor = row["detections"][0]
            self.assertNotEqual(visitor["owner_id"], original)
            self.assertIsNone(visitor["seat_id"])
        self.assertIsNotNone(visitor["owner_id"])
        self.assertTrue(observe_tracks(self.layout, (160, 120), row)[8][0])
        self.sample(30)
        row = self.sample(31, first, raw=12)
        self.assertIsNone(row["detections"][0]["owner_id"])
        for tick in range(32, 38):
            row = self.sample(tick, first, raw=12)
        self.assertEqual(row["detections"][0]["owner_id"], original)
        self.assertEqual(row["detections"][0]["seat_id"], "8")
        self.assertEqual(self.owners.people.canonical(visitor["owner_id"]), visitor["owner_id"])

    def test_crop_without_appearance_gives_no_owner_and_no_seat_binding(self):
        frame = np.zeros((120, 160, 3), np.uint8)
        for tick in range(15):
            item = dict(class_name="person", track_id=9, bbox=[53, 64, 63, 85], center=[58, 74], confidence=.9)
            row = {"frame_id": tick, "timestamp": tick / 10, "detections": [item]}
            self.seats.update(row, frame)
            self.owners.link_owners(row, frame)
            self.assertIsNone(item["owner_id"])
        self.assertFalse(self.seats.bindings)
        self.assertTrue(observe_tracks(self.layout, (160, 120), row)[8][0])

    def test_different_people_in_same_seat_in_two_views_do_not_get_a_shared_id(self):
        tracker = TwoCameraPeople(("first", "second"), appearance_only=True, encoder=self.encoder,
                                  layouts={"first": self.layout, "second": self.layout})
        for tick in range(18):
            for serial, color, offset in (("first", (40, 70, 190), 0.), ("second", (190, 65, 40), .02)):
                frame = np.zeros((120, 160, 3), np.uint8)
                frame[6:107, 22:100] = color
                item = dict(class_name="person", bbox=[22, 6, 100, 107], confidence=.99)
                row = dict(serial_number=serial, frame_id=tick, capture_monotonic_s=tick / 10 + offset,
                           detections=[item])
                tracker.update(frame, row)
                self.assertIsNotNone(item["local_track_id"])
                self.assertIsNone(item["global_track_id"])

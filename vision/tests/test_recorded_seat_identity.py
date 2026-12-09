import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recorded_seat_identity import RecordedSeatIdentities
from seat_roi import SeatROIManager


class RecordedSeatIdentityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "rois.json"
        path.write_text(json.dumps({
            "image_size": {"width": 320, "height": 160},
            "calibrated": True,
            "seats": [
                {"seat_id": 5, "rectangle": [25, 40, 115, 135]},
                {"seat_id": 6, "rectangle": [180, 40, 270, 135]},
            ],
        }), encoding="utf-8")
        self.seats = RecordedSeatIdentities(SeatROIManager(str(path)))

    def observe(self, t, people=(), item_owner=None):
        frame = np.zeros((160, 320, 3), dtype=np.uint8)
        items = []
        for key, x, color in people:
            frame[20:130, x-17:x+17] = color
            items.append({"class_name": "person", "track_id": key, "owner_id": key,
                          "bbox": [x-17, 20, x+17, 130], "confidence": .9})
        if item_owner is not None:
            items.append({"class_name": "backpack", "track_id": 110, "owner_id": item_owner,
                          "bbox": [115, 105, 156, 139], "confidence": .9})
        result = {"detections": items, "timestamp": t}
        self.seats.update(result, frame)
        return result

    def claim(self, key=11):
        for index in range(11):
            result = self.observe(index / 10, [(key, 75, (50, 140, 210))])
            if index < 8:
                self.assertIsNone(result["detections"][0]["seat_id"])
        self.assertEqual(result["detections"][0]["person_id"], "S5")

    def test_holds_during_occlusion_and_recovers_when_raw_id_changes(self):
        self.claim()
        lost = self.observe(1.3, item_owner=11)
        self.assertEqual(lost["seat_bindings"], [{"seat_id": "5", "person_id": "S5", "visible": False}])
        for t in (2.0, 2.1, 2.2, 2.3):
            result = self.observe(t, [(37, 78, (50, 140, 210))], item_owner=11)
        person, bag = result["detections"]
        self.assertEqual((person["track_id"], person["seat_id"], person["person_id"]), (37, "5", "S5"))
        self.assertEqual(result["seat_rebindings"], [(11, 37)])
        self.assertNotIn("seat_id", bag)
        self.assertEqual(self.seats.rebindings, [("5", 11, 37, 2.3)])

    def test_same_confirmed_track_recovers_seat_immediately_after_short_miss(self):
        self.claim()
        self.observe(1.2)
        result = self.observe(1.58, [(11, 81, (50, 140, 210))])
        person = result["detections"][0]
        self.assertEqual(person["seat_id"], "5")
        self.assertNotIn("seat_identity_pending", person)

    def test_other_person_does_not_take_retained_seat(self):
        self.claim()
        self.observe(1.5)
        for index in range(16):
            result = self.observe(2 + index / 10, [(49, 73, (220, 50, 45))])
            self.assertIsNone(result["detections"][0]["seat_id"])
        self.assertFalse(result["seat_bindings"][0]["visible"])
        self.assertEqual(result["seat_bindings"][0]["person_id"], "S5")

    def test_existing_person_retains_seat_when_entering_another_roi(self):
        self.claim()
        for index in range(1, 20):
            result = self.observe(1 + index / 10, [(11, 75 + min(150, index * 10), (50, 140, 210))])
        self.assertEqual(result["detections"][0]["seat_id"], "5")
        self.assertEqual([item["seat_id"] for item in result["seat_bindings"]], ["5"])


    def test_recovers_away_from_original_roi_instead_of_claiming_second_seat(self):
        self.claim()
        self.observe(1.5)
        for index in range(10):
            result = self.observe(2 + index / 10, [(37, 225, (50, 140, 210))])
        self.assertEqual(result["detections"][0]["person_id"], "S5")
        self.assertEqual([item["seat_id"] for item in result["seat_bindings"]], ["5"])


    def test_recovers_after_long_exit_before_reaching_the_seat(self):
        self.claim()
        self.observe(33)
        for index in range(6):
            result = self.observe(34 + index / 10, [(37, 292, (50, 140, 210))])
        self.assertEqual(result["detections"][0]["seat_id"], "5")
        self.assertEqual(self.seats.rebindings[-1][:3], ("5", 11, 37))

    def test_explicit_return_clears_seat_without_granting_it_again_before_vacancy(self):
        self.seats = RecordedSeatIdentities(self.seats.rois, returns=[(1.5, "5")])
        self.claim()
        for index in range(12):
            result = self.observe(1.5+index/10, [(11, 75, (50, 140, 210))])
            self.assertIsNone(result["detections"][0]["seat_id"])
        for index in range(11):
            self.observe(2.7+index/10)
        for index in range(11):
            result = self.observe(3.9+index/10, [(29, 75, (220, 50, 45))])
        self.assertEqual(result["detections"][0]["seat_id"], "5")


    def test_second_person_standing_in_assigned_roi_never_receives_the_seat(self):
        self.claim()
        for index in range(24):
            result = self.observe(1.1 + index/10, [(11, 65, (50, 140, 210)),
                                                  (29, 95, (220, 50, 45))])
        old, new = result["detections"]
        self.assertEqual(old["seat_id"], "5")
        self.assertIsNone(new["seat_id"])
        self.assertEqual(len(result["seat_bindings"]), 1)


    def test_new_person_with_same_raw_tracker_id_does_not_take_existing_seat(self):
        self.claim()
        for index in range(15):
            result = self.observe(1.1 + index/10, [(11, 75, (220, 50, 45))])
        self.assertIsNone(result["detections"][0]["seat_id"])
        self.assertEqual(result["seat_bindings"], [{"seat_id": "5", "person_id": "S5", "visible": False}])

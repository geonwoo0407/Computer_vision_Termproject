import unittest

import numpy as np

from recorded_identity import IdentityRegistry
from recorded_ownership import RecordedOwnership


class RecordedOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.review = RecordedOwnership()

    @staticmethod
    def item(kind, key, x, y, width, height, confidence=0.85):
        return {"class_name": kind, "track_id": key, "confidence": confidence,
                "bbox": [x - width / 2, y - height / 2, x + width / 2, y + height / 2],
                "center": [x, y]}

    def update(self, frame, *items, image=None, rebindings=(), rois=None):
        result = {"timestamp": frame / 10, "frame_id": frame, "detections": list(items),
                  "seat_rebindings": rebindings}
        self.review.update(result, image, rois)
        return {item["track_id"]: item for item in result["detections"]}

    def test_carry_pauses_over_occlusion_and_keeps_owner_when_bag_is_left(self):
        for frame in range(29):
            person = self.item("person", 7, 100 + 5 * frame, 100, 70, 150)
            bag = self.item("backpack", 19, 120 + 5 * frame, 130, 24, 32)
            if frame == 10:
                output = self.update(frame, person)
                self.assertNotIn(19, output)
            else:
                output = self.update(frame, person, bag)
                if 2 <= frame < 24:
                    self.assertIsNone(output[19]["owner_id"])
        self.assertEqual(output[19]["owner_id"], output[7]["owner_id"])
        self.assertNotEqual(output[19]["track_id"], output[7]["track_id"])
        output = self.update(29, self.item("backpack", 19, 260, 130, 24, 32))
        self.assertEqual(output[19]["owner_id"], "P001")

    def test_stationary_bag_with_depth_links_to_one_person_and_retains_owner(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(26):
            person = dict(self.item("person", 7, 100, 100, 70, 150), depth_m=1.40)
            bag = dict(self.item("backpack", 19, 132, 130, 24, 32), depth_m=1.10)
            output = self.update(frame, person, bag)
            if 2 <= frame < 22:
                self.assertIsNone(output[19]["owner_id"])
            if frame == 22:
                self.assertEqual(output[19]["owner_assignment"], "depth_nearby")
        owner = output[7]["owner_id"]
        self.assertEqual(output[19]["owner_id"], owner)
        self.assertNotEqual(output[19]["stable_track_id"], output[7]["stable_track_id"])
        for frame in range(26, 60):
            visitor = dict(self.item("person", 8, 100, 100, 70, 150), depth_m=1.14)
            bag = dict(self.item("backpack", 19, 132, 130, 24, 32), depth_m=1.10)
            output = self.update(frame, visitor, bag)
        self.assertEqual(output[19]["owner_id"], owner)
        self.assertNotEqual(output[8]["owner_id"], owner)

    def test_stationary_bag_depth_timer_resets_on_out_of_range_depth(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(40):
            person = dict(self.item("person", 7, 100, 100, 70, 150), depth_m=1.45)
            z = 1.12 if frame == 18 else 1.18
            bag = dict(self.item("backpack", 19, 132, 130, 24, 32), depth_m=z)
            output = self.update(frame, person, bag)
            if 2 <= frame < 39:
                self.assertIsNone(output[19]["owner_id"])
        self.assertEqual(output[19]["owner_id"], output[7]["owner_id"])

    def test_stationary_bag_between_two_people_with_matching_depth_stays_unassigned(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(31):
            one = dict(self.item("person", 7, 100, 100, 70, 150), depth_m=1.36)
            two = dict(self.item("person", 8, 155, 100, 70, 150), depth_m=1.42)
            bag = dict(self.item("backpack", 19, 113, 130, 24, 32), depth_m=1.22)
            output = self.update(frame, one, two, bag)
        self.assertIsNone(output[19]["owner_id"])

    def test_stationary_bag_and_ambiguous_people_stay_unassigned(self):
        for frame in range(35):
            person = self.item("person", 7, 90 + frame, 100, 70, 150)
            other = self.item("person", 8, 140 + frame, 100, 70, 150)
            bag = self.item("backpack", 19, 120, 130, 24, 32)
            output = self.update(frame, person, other, bag)
        self.assertIsNone(output[19]["owner_id"])

    def test_chair_threshold_and_class_switch_do_not_override_existing_bag(self):
        for frame in range(6):
            output = self.update(frame, self.item("chair", 3, 100, 100, 70, 150, .4),
                                 self.item("backpack", 19, 120, 130, 24, 32))
            self.assertNotIn(3, output)
        output = self.update(6, self.item("chair", 19, 120, 130, 24, 32))
        self.assertNotIn(19, output)
        output = self.update(7, self.item("handbag", 19, 120, 130, 24, 32))
        self.assertEqual(output[19]["class_name"], "backpack")



    def test_person_and_object_can_both_change_raw_ids_without_changing_owner(self):
        def scene(frame, man_id, bag_id, x, kind="backpack"):
            image = np.zeros((200, 340, 3), dtype=np.uint8)
            image[25:160, x-29:x+30] = (45, 100, 205)
            image[120:152, x+20:x+41] = (185, 70, 30)
            person = self.item("person", man_id, x, 95, 60, 140)
            bag = self.item(kind, bag_id, x+30, 135, 22, 35)
            return self.update(frame, person, bag, image=image)

        for frame in range(30):
            output = scene(frame, 7, 19, 100 + 3 * frame)
        self.assertEqual(output[19]["owner_id"], "P001")
        self.assertEqual(output[19]["entity_id"], "O001")
        display_numbers = (output[7]["stable_track_id"], output[19]["stable_track_id"])
        self.update(30)
        self.update(31)
        for frame in range(32, 40):
            output = scene(frame, 27, 39, 187, kind="handbag")
        person, bag = output[27], output[39]
        self.assertEqual((person["track_id"], bag["track_id"]), (27, 39))
        self.assertEqual((person["stable_track_id"], bag["stable_track_id"]), display_numbers)
        self.assertNotEqual(*display_numbers)
        self.assertEqual((person["owner_id"], bag["owner_id"]), ("P001", "P001"))
        self.assertEqual((bag["entity_id"], bag["class_name"]), ("O001", "backpack"))
        self.assertNotIn("seat_id", bag)

    def test_verified_seat_rebind_preserves_old_people_and_bag_owner(self):
        for frame in range(27):
            output = self.update(frame, self.item("person", 7, 100+5*frame, 100, 70, 150),
                                 self.item("backpack", 19, 125+5*frame, 130, 24, 32))
        owner = output[7]["owner_id"]
        self.assertEqual(output[19]["owner_id"], owner)
        for frame in range(27, 30):
            output = self.update(frame, self.item("person", 27, 230, 100, 70, 150),
                                 self.item("backpack", 19, 255, 130, 24, 32),
                                 rebindings=((7, 27),))
        self.assertEqual((output[27]["owner_id"], output[19]["owner_id"]), (owner, owner))


    def test_bystander_time_does_not_count_toward_a_confirmed_handoff(self):
        for frame in range(28):
            x = 90 + 5 * frame
            output = self.update(frame, self.item("person", 7, x, 100, 70, 150),
                                 self.item("backpack", 19, x+20, 130, 24, 32))
        self.assertEqual(output[19]["owner_id"], "P001")

        for frame in range(28, 55):
            output = self.update(frame, self.item("person", 8, 205, 100, 70, 150),
                                 self.item("backpack", 19, 245, 130, 24, 32))
            self.assertEqual(output[19]["owner_id"], "P001")
        for frame in range(55, 77):
            x = 205 + 6 * (frame-54)
            output = self.update(frame, self.item("person", 8, x, 100, 70, 150),
                                 self.item("backpack", 19, x+40, 130, 24, 32))
            if frame < 74:
                self.assertEqual(output[19]["owner_id"], "P001")
        self.assertEqual(output[19]["owner_id"], output[8]["owner_id"])
        self.assertEqual(output[19]["owner_id"], "P002")


    def test_ambiguous_new_bag_tracks_do_not_receive_a_held_identity(self):
        registry = IdentityRegistry("O")
        image = np.zeros((180, 260, 3), dtype=np.uint8)
        image[50:100, 70:130] = (185, 70, 30)
        first = self.item("backpack", 19, 100, 75, 36, 45)
        registry.update([first], 0.0, image)
        self.assertEqual(first["entity_id"], "O001")
        for stamp in (.4, .5, .6, .7):
            candidates = [self.item("backpack", 35, 96, 75, 36, 45),
                          self.item("backpack", 39, 104, 75, 36, 45)]
            registry.update(candidates, stamp, image)
            self.assertTrue(all("entity_id" not in candidate for candidate in candidates))
        self.assertEqual(registry.aliases, {19: "O001"})


    def test_depth_boundary_links_correct_carrier_and_filters_a_crossing_person(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(29):
            x = 85 + 5 * frame
            carrier = dict(self.item("person", 7, x, 100, 70, 140), depth_m=2.30)
            passer = dict(self.item("person", 8, x+17, 100, 68, 140), depth_m=2.91)
            bag = dict(self.item("backpack", 19, x+20, 135, 24, 32), depth_m=2.60)
            result = self.update(frame, carrier, passer, bag)
        self.assertEqual(result[19]["owner_id"], result[7]["owner_id"])
        self.assertNotEqual(result[19]["owner_id"], result[8]["owner_id"])
        for frame in range(29, 60):
            x = 225 + 5 * (frame-28)
            passer = dict(self.item("person", 8, x+17, 100, 68, 140), depth_m=2.91)
            bag = dict(self.item("backpack", 19, x+20, 135, 24, 32), depth_m=2.60)
            result = self.update(frame, passer, bag)
        self.assertEqual(result[19]["owner_id"], "P001")

    def test_rgbd_never_uses_missing_depth_to_assign_a_new_owner(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(40):
            x = 85 + 5 * frame
            person = dict(self.item("person", 7, x, 100, 70, 140), depth_m=2.0)
            bag = dict(self.item("backpack", 19, x+20, 135, 24, 32), depth_m=None)
            result = self.update(frame, person, bag)
        self.assertIsNone(result[19]["owner_id"])


    def test_laptop_can_link_while_stationary_with_one_nearby_person_and_depth(self):
        from unittest.mock import Mock

        roi = Mock()
        roi.seat_at.return_value = "1"
        roi.people_in_rois.side_effect = lambda people, _size: {"1": people}
        image = np.zeros((200, 320, 3), dtype=np.uint8)
        for frame in range(30):
            person = dict(self.item("person", 7, 120, 92, 65, 120), seat_id="1", depth_m=2.0)
            laptop = dict(self.item("laptop", 19, 134, 150, 42, 24), depth_m=2.31)
            output = self.update(frame, person, laptop, image=image, rois=roi)
        # RGB video cannot infer desk ownership from a stationary image.
        self.assertIsNone(output[19]["owner_id"])

        self.review = RecordedOwnership(require_depth=True)
        for frame in range(30):
            person = dict(self.item("person", 7, 120, 92, 65, 120), seat_id="1", depth_m=2.0)
            laptop = dict(self.item("laptop", 19, 134, 150, 42, 24), depth_m=2.31)
            output = self.update(frame, person, laptop, image=image, rois=roi)
        self.assertEqual(output[19]["desk_owner_status"], "depth_gap")
        self.assertIsNone(output[19]["owner_id"])

        for frame in range(30, 55):
            person = dict(self.item("person", 7, 120, 92, 65, 120), seat_id="1", depth_m=2.0)
            newcomer = dict(self.item("person", 22, 128, 92, 65, 120), depth_m=2.1)
            laptop = dict(self.item("laptop", 19, 134, 150, 42, 24), depth_m=2.30)
            output = self.update(frame, person, newcomer, laptop, image=image, rois=roi)
        self.assertEqual(output[19]["desk_owner_status"], "ambiguous_person")
        self.assertIsNone(output[19]["owner_id"])

        for frame in range(55, 78):
            person = dict(self.item("person", 7, 120, 92, 65, 120), seat_id="1", depth_m=2.0)
            laptop = dict(self.item("laptop", 19, 134, 150, 42, 24), depth_m=2.30)
            output = self.update(frame, person, laptop, image=image, rois=roi)
            if frame < 75:
                self.assertIsNone(output[19]["owner_id"])
        self.assertEqual(output[19]["owner_id"], output[7]["owner_id"])
        self.assertNotEqual(output[19]["stable_track_id"], output[7]["stable_track_id"])
        self.assertNotIn("seat_id", output[19])

    def test_laptop_without_seat_roi_uses_depth_and_keeps_owner_after_the_person_leaves(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(28):
            person = dict(self.item("person", 7, 100, 80, 55, 96), depth_m=2.30)
            passer = dict(self.item("person", 8, 126, 70, 65, 110), depth_m=2.91)
            laptop = dict(self.item("laptop", 19, 116, 177, 45, 24),
                          depth_m=None if frame == 10 else 2.60)
            result = self.update(frame, person, passer, laptop)
            if 2 <= frame < 24:
                self.assertIsNone(result[19]["owner_id"])
        self.assertEqual(result[19]["owner_id"], result[7]["owner_id"])
        self.assertNotEqual(result[19]["owner_id"], result[8]["owner_id"])
        self.assertNotEqual(result[19]["stable_track_id"], result[7]["stable_track_id"])
        self.assertNotIn("seat_id", result[19])
        for frame in range(28, 60):
            laptop = dict(self.item("laptop", 19, 116, 177, 45, 24), depth_m=2.60)
            visitor = dict(self.item("person", 8, 126, 70, 65, 110), depth_m=2.60)
            result = self.update(frame, visitor, laptop)
            self.assertEqual(result[19]["owner_id"], "P001")

    def test_phone_and_laptop_use_person_depth_difference(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(29):
            person = dict(self.item("person", 7, 120, 90, 100, 140), depth_m=1.14)
            phone = dict(self.item("cell phone", 19, 135, 128, 26, 31), depth_m=1.17)
            laptop = dict(self.item("laptop", 20, 109, 164, 74, 42), depth_m=1.16)
            other_phone = dict(self.item("cell phone", 21, 170, 152, 25, 26), depth_m=1.45)
            result = self.update(frame, person, phone, laptop, other_phone)
            if 2 <= frame < 22:
                self.assertIsNone(result[19]["owner_id"])
                self.assertEqual(result[19]["owner_candidate_depth_gap_m"], .03)
        self.assertEqual(result[7]["owner_id"], result[19]["owner_id"])
        self.assertEqual(result[7]["owner_id"], result[20]["owner_id"])
        self.assertNotEqual(result[7]["stable_track_id"], result[19]["stable_track_id"])
        self.assertEqual(result[19]["owner_depth_gap_m"], .03)
        self.assertEqual(result[20]["owner_depth_gap_m"], .02)
        self.assertEqual(result[21]["owner_candidate_depth_gap_m"], .31)
        self.assertIsNone(result[21]["owner_id"])
        later = self.update(29, dict(self.item("cell phone", 19, 135, 128, 26, 31), depth_m=1.17))
        self.assertEqual(later[19]["owner_id"], result[7]["owner_id"])
        self.assertNotIn("owner_depth_gap_m", later[19])

    def test_moving_passer_cannot_claim_a_stationary_laptop_by_depth_alone(self):
        self.review = RecordedOwnership(require_depth=True)
        for frame in range(32):
            person = dict(self.item("person", 7, 72 + 3*frame, 80, 70, 120), depth_m=2.40)
            laptop = dict(self.item("laptop", 19, 119, 147, 45, 24), depth_m=2.50)
            result = self.update(frame, person, laptop)
        self.assertIsNone(result[19]["owner_id"])

    def test_new_person_reusing_raw_id_keeps_a_distinct_display_and_owner(self):
        first_image = np.zeros((200, 320, 3), dtype=np.uint8)
        first_image[35:155, 80:140] = (30, 50, 220)
        second_image = first_image.copy()
        second_image[35:155, 80:140] = (220, 70, 30)
        for frame in range(5):
            recent = self.update(frame, self.item("person", 7, 110, 95, 60, 120), image=first_image)
        for frame in range(5, 8):
            replacement = self.update(frame, self.item("person", 7, 110, 95, 60, 120), image=second_image)
        self.assertNotEqual(recent[7]["owner_id"], replacement[7]["owner_id"])
        self.assertNotEqual(recent[7]["stable_track_id"], replacement[7]["stable_track_id"])

        for frame in range(8, 13):
            recovered = self.update(frame, self.item("person", 29, 110, 95, 60, 120), image=first_image)
        self.assertEqual(recovered[29]["owner_id"], recent[7]["owner_id"])
        self.assertEqual(recovered[29]["stable_track_id"], recent[7]["stable_track_id"])

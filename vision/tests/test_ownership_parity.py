import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camera import CameraIntrinsics, FramePacket
from recorded_dual import rgbd_replay
from recorded_ownership import RecordedOwnership
from recorded_run import CONFIG, recording_take
from shared_ownership import SharedOwnership
from stereo_geometry import StereoCalibration


def detection(kind, box, xyz, z, **fields):
    x, y, right, bottom = box
    return dict(class_name=kind, bbox=box, center=[(x + right)/2, (y + bottom)/2],
                position_3d_m=xyz, depth_m=z, confidence=.95, **fields)


class OwnershipParityTests(unittest.TestCase):
    def test_same_camera_side_reentry_restores_local_owner_after_ten_seconds(self):
        tracker = RecordedOwnership(require_depth=True)
        image = np.zeros((180, 220, 3), np.uint8)
        image[10:108, 0:64] = (25, 75, 200)
        image[104:135, 65:106] = (60, 100, 60)
        last_person = None
        for index in range(136):
            laptop = detection("laptop", [65, 104, 106, 135], [0, 0, 2.2], 2.2, track_id=10)
            people = []
            if index < 26 or index >= 126:
                key = 7 if index < 26 else 11
                people.append(detection("person", [2, 10, 58, 108], [0, 0, 2.0], 2.0, track_id=key))
            result = {"timestamp": index/10, "frame_id": index, "detections": [*people, laptop]}
            tracker.update(result, image)
            if index == 25:
                last_person = people[0]["owner_id"], people[0]["stable_track_id"]
                self.assertEqual(laptop["owner_id"], last_person[0])
            if index >= 26:
                self.assertEqual(laptop["owner_id"], last_person[0])
            if index == 135:
                self.assertEqual((people[0]["owner_id"], people[0]["stable_track_id"]), last_person)

    def test_owned_laptop_reappears_in_both_views_after_long_occlusion(self):
        from seat_roi import SeatROIManager
        from shared_ownership import DualOwnership

        serials = ("front", "rear")
        layout = SeatROIManager({"image_size": {"width": 160, "height": 120}, "calibrated": True,
                                 "seats": [{"seat_id": "8", "rectangle": [24, 59, 94, 75],
                                            "desk_rectangle": [95, 77, 155, 116]}]})
        tracker = DualOwnership(serials, layouts=dict.fromkeys(serials, layout))

        def observe(serial, index, stamp, *, person=False, laptop=True, shifted=False, replacement=False):
            frame = np.zeros((120, 160, 3), np.uint8)
            items = []
            if person:
                frame[6:107, 22:100] = (40, 70, 190)
                items.append(detection("person", [22, 6, 100, 107], None, 2.))
            if laptop:
                dx = 5 if shifted else 0
                color = (110, 110, 190) if serial == "front" else (110, 160, 110)
                frame[82:114, 101+dx:151+dx] = (5, 10, 250) if replacement else color
                items.append(detection("laptop", [101+dx, 82, 151+dx, 114], None,
                                       2.2 if serial == "front" else 3.6))
            result = dict(timestamp=stamp, capture_monotonic_s=stamp, frame_id=index, serial_number=serial,
                          depth_available=True, detections=items)
            tracker.update(frame, result)
            return next((item for item in result["detections"] if item["class_name"] == "laptop"), None)

        for index in range(42):
            laptop_front = observe("front", index, index / 10, person=True)
            laptop_rear = observe("rear", index, index / 10 + .02)
        original = laptop_front["owner_id"], laptop_front["stable_track_id"]
        self.assertIsNotNone(original[0])
        self.assertEqual((laptop_rear["owner_id"], laptop_rear["stable_track_id"]), original)
        for serial in serials:
            self.assertIsNone(observe(serial, 42, 4.3, laptop=False))
        after_occlusion = {}
        for index in range(10):
            for view, serial in enumerate(serials):
                laptop = observe(serial, 43 + index, 50 + index / 10 + .02 * view, shifted=True)
                if laptop and laptop["owner_id"] is not None:
                    after_occlusion[serial] = laptop
        self.assertEqual(set(after_occlusion), set(serials))
        for serial, laptop in after_occlusion.items():
            self.assertEqual((laptop["owner_id"], laptop["stable_track_id"]), original)
            self.assertNotIn("owner_assignment", laptop)
            self.assertNotIn("owner_depth_gap_m", laptop)
            self.assertEqual(laptop["owner_depth_status"], "owner_not_visible")

        for index in range(10):
            separate = observe("rear", 60 + index, 100 + index / 10, shifted=True, replacement=True)
        self.assertIsNone(separate["owner_id"])
        self.assertNotEqual(separate["stable_track_id"], original[1])

    def test_other_camera_reentry_with_no_active_person_match_reuses_owner(self):
        tracker = SharedOwnership(("front", "rear"))
        frame = np.zeros((120, 160, 3), np.uint8)
        box = [10, 5, 65, 108]
        frame[5:108, 10:65] = (15, 40, 215)
        old = detection("person", box, [0, 0, 2], 2, entity_id="P001", position_common_m=[0, 0, 2])
        tracker.fuse("front", 0, [old], frame)
        tracker.fuse("front", 1, [], frame)
        tracker.fuse("rear", 1.02, [], frame)
        for index in range(3):
            new = detection("person", box, [.1, 0, 2], 2, entity_id="P005", position_common_m=[.1, 0, 2])
            tracker.fuse("rear", 10 + .1*index, [new], frame)
            if index < 2:
                self.assertIsNone(new["owner_id"])
        self.assertEqual((new["owner_id"], new["stable_track_id"]), (old["owner_id"], old["stable_track_id"]))

    def test_two_similar_dormant_people_do_not_transfer_a_wrong_owner(self):
        tracker = SharedOwnership(("front", "rear"))
        frame = np.zeros((120, 160, 3), np.uint8)
        frame[:] = (15, 40, 215)
        box = [10, 5, 65, 108]
        old = [detection("person", box, [x, 0, 2], 2, entity_id=key, position_common_m=[x, 0, 2])
               for key, x in (("P001", 0), ("P002", .10))]
        tracker.fuse("front", 0, old, frame)
        for index in range(5):
            entrant = detection("person", box, [.05, 0, 2], 2, entity_id="P009", position_common_m=[.05, 0, 2])
            tracker.fuse("rear", 5 + .1*index, [entrant], frame)
            self.assertIsNone(entrant["owner_id"])

    def test_saved_rgbd_replays_laptop_and_restores_person_using_live_engine(self):
        serials = ("front", "rear")
        intr = CameraIntrinsics(160, 120, 100, 100, 80, 60, "none", (0,)*5)
        transform = np.diag([-1., 1., -1., 1.])
        transform[2, 3] = 5.
        rig = StereoCalibration(serials, dict.fromkeys(serials, intr), transform,
                                {"fps": dict.fromkeys(serials, 10.)})
        rgb = np.zeros((120, 160, 3), np.uint8)
        rgb[6:107, 22:100] = (40, 70, 190)
        rgb[82:114, 101:151] = (90, 100, 100)
        depth = np.full((120, 160), 2.2, np.float32)
        results = []

        def detect(frame, name, time, measured, profile, *, serial_number, frame_id):
            self.assertEqual(measured.shape, frame.shape[:2])
            self.assertEqual(profile.width, 160)
            front = serial_number == "front"
            items = []
            if frame_id < 26 or (not front and frame_id >= 61):
                z = 2. if front else 3.
                items.append(detection("person", [22, 6, 100, 107], [0, 0, z], z))
            if front == (frame_id < 26):
                x, z = (.15, 2.2) if front else (-.15, 2.8)
                items.append(detection("laptop", [101, 82, 151, 114], [x, .1, z], z))
            return dict(camera_id=name, timestamp=time, frame_id=frame_id, serial_number=serial_number,
                        depth_available=True, detections=items)

        def draw(frame, result):
            results.append(result)
            return frame

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for camera_index, serial in enumerate(serials):
                def packet(index):
                    stamp = index/10 + camera_index*.02
                    return FramePacket(rgb, stamp, serial, index, depth, intr, serial,
                                       color_timestamp_ms=10000 + stamp*1000,
                                       timestamp_domain="timestamp_domain.system_time", received_monotonic=stamp)
                with recording_take(root / serial, packet(0), 10., (160, 120)) as (_, write):
                    for i in range(70):
                        write(packet(i))
            output = root / "comparison.mp4"
            args = SimpleNamespace(recordings=[root / serial for serial in serials], stereo=root/"mock.json",
                                   output=output, config=CONFIG, device="cpu", model="mock", cam2_offset_ms=0)
            with patch("stereo_geometry.load_calibration", return_value=rig), \
                    patch("recorded_dual.VisionDetector") as detector:
                detector.return_value.process_frame.side_effect = detect
                detector.return_value.draw_detections.side_effect = draw
                rgbd_replay(args)
            cap = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(cap.read()[0])
            finally:
                cap.release()

        first = next(r for r in results if r["serial_number"] == "front" and r["frame_id"] == 25)
        absent = next(r for r in results if r["serial_number"] == "rear" and r["frame_id"] == 43)
        returned = next(r for r in results if r["serial_number"] == "rear" and r["frame_id"] == 68)
        owner = next(d["owner_id"] for d in first["detections"] if d["class_name"] == "person")
        self.assertIsNotNone(owner)
        self.assertEqual([d["class_name"] for d in absent["detections"]], ["laptop"])
        self.assertEqual(absent["detections"][0]["owner_id"], owner)
        self.assertEqual({d["owner_id"] for d in returned["detections"]}, {owner})

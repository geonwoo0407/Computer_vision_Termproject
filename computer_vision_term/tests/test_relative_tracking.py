import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from camera import CameraIntrinsics
from seat_roi import SeatROIManager
from shared_ownership import DualOwnership
from stereo_geometry import StereoCalibration, load_calibration


class RelativeTrackingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.path = directory / "relative.json"
        self.serials = ("front", "rear")
        self.intr = CameraIntrinsics(360, 120, 120, 120, 180, 60, "none", (0,) * 5)
        profiles = dict.fromkeys(self.serials, self.intr)
        rotation = np.diag([-1., 1., -1.])
        self.path.write_text(json.dumps(dict(
            format="seatsense_rgb_stereo_relative_v1", serials=self.serials,
            rgb_intrinsics={s: asdict(i) for s, i in profiles.items()},
            R_2to1=rotation.tolist(), t_2to1_unit_vector=[0., 0., 1.], baseline_m=None)))
        self.metric_path = directory / "metric.json"
        transform = np.eye(4)
        transform[:3, :3], transform[2, 3] = rotation, 4.5
        rig = StereoCalibration(self.serials, profiles, transform, {"fps": dict.fromkeys(self.serials, 10)})
        rig.save(self.metric_path)

    def test_requires_measured_scale_and_matching_optics(self):
        for scale in (None, 0., -1., float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "baseline"):
                load_calibration(self.path, baseline_m=scale)
        with self.assertRaisesRegex(ValueError, "Metric"):
            load_calibration(self.metric_path, baseline_m=4.5)
        rig = load_calibration(self.path, baseline_m=4.5)
        rig.check_profile("front", self.intr, 30)
        with self.assertRaisesRegex(ValueError, "profile"):
            rig.check_profile("front", replace(self.intr, fx=145), 30)

    def track_pair(self, rig):
        layouts = {}
        for side, serial in enumerate(self.serials):
            seats = []
            for number in range(2):
                dx = 200 * (1 - number if side else number)
                seats.append(dict(seat_id=str(7 + number), rectangle=[24+dx, 59, 94+dx, 75],
                                  desk_rectangle=[95+dx, 77, 155+dx, 116]))
            layouts[serial] = SeatROIManager(dict(calibrated=True, image_size=dict(width=360, height=120), seats=seats))
        engine = DualOwnership(self.serials, calibration=rig, layouts=layouts)
        observed = {}
        for index in range(56):
            for side, serial in enumerate(self.serials):
                frame = np.zeros((120, 360, 3), np.uint8)
                items = []
                keys = []
                for number in ((1, 0) if side else (0, 1)):
                    offset = 200 * (1 - number if side else number)
                    for kind, box, z in (("person", (22, 6, 100, 107), 2.),
                                         ("laptop", (101, 82, 151, 114), 2.2)):
                        # After occlusion the laptops are visible only to the opposite camera.
                        if kind == "laptop" and bool(side) != (index >= 42):
                            continue
                        x = (number - .5) * 1.1 + (.12 if kind == "laptop" else 0.)
                        xyz = [-x, .1, 4.5 - z] if side else [x, .1, z]
                        left, top, right, bottom = box
                        left, right = left + offset, right + offset
                        frame[top:bottom, left:right] = (45, 70, 150)  # Identical clothes and cases.
                        items.append(dict(class_name=kind, confidence=.97, position_3d_m=xyz, depth_m=xyz[2],
                                          bbox=[left, top, right, bottom], center=[(left+right)/2, (top+bottom)/2]))
                        keys.append((serial, number, kind))
                stamp = index / 10 + .02 * side
                result = dict(serial_number=serial, capture_monotonic_s=stamp, timestamp=stamp,
                              frame_id=index, depth_available=True, detections=items)
                engine.update(frame, result)
                if index in (40, 55):
                    for key, item in zip(keys, items):
                        observed[(index, *key)] = (item["stable_track_id"], item["owner_id"],
                                                    item.get("position_common_m"), item.get("seat_id"))
        return observed

    def test_two_similar_people_and_their_laptops_match_the_metric_tracker(self):
        metric = self.track_pair(load_calibration(self.metric_path))
        relative = self.track_pair(load_calibration(self.path, baseline_m=4.5))
        self.assertEqual(relative, metric)
        for mode, rows in (("relative", relative), ("original ROI", self.track_pair(None))):
            with self.subTest(mode=mode):
                tracks, owners = set(), set()
                for number in range(2):
                    person = rows[40, "front", number, "person"]
                    laptop = rows[40, "front", number, "laptop"]
                    self.assertEqual(person, rows[40, "rear", number, "person"])
                    self.assertEqual(laptop, rows[55, "rear", number, "laptop"])
                    self.assertIsNotNone(person[1])
                    self.assertEqual(person[1], laptop[1])
                    self.assertEqual(person[3], str(7 + number))
                    tracks.update((person[0], laptop[0]))
                    owners.add(person[1])
                self.assertNotIn(None, tracks)
                self.assertEqual((len(tracks), len(owners)), (4, 2))

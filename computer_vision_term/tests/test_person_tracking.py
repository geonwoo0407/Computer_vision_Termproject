import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import cv2
import numpy as np

from person_tracking import TwoCameraPeople, flow_displacement
from camera import CameraIntrinsics, FramePacket
from main import build_parser, run
from stereo_geometry import StereoCalibration


class TwoCameraPeopleTests(unittest.TestCase):
    def setUp(self):
        self.tracker = TwoCameraPeople(("front", "rear"))

    def feed(self, camera, stamp, people):
        # Views can have reversed screen order. XYZ is already in the common optical frame.
        frame = np.zeros((120, 180, 3), np.uint8)
        dets = []
        for x, color, world_x in people:
            frame[10:110, x:x+30] = color
            dets.append(dict(class_name="person", bbox=[x, 10, x+30, 110],
                             position_common_m=None if world_x is None else [world_x, 0, 3]))
        result = dict(serial_number=camera, capture_monotonic_s=stamp,
                      frame_id=round(stamp*1000), detections=dets)
        self.tracker.update(frame, result)
        return result

    def test_opposing_views_and_reacquisition_with_one_camera_occluded(self):
        red, blue = (10, 10, 200), (200, 10, 10)
        for i in range(4):
            f = self.feed("front", i/10, [(12+i, red, .1+i*.04), (110-i, blue, 1.3-i*.04)])
            r = self.feed("rear", i/10+.02, [(15+i, blue, 1.35-i*.04), (115-i, red, .25+i*.04)])
            if i == 1:
                self.assertTrue(all(not d["global_track_id"] for d in r["detections"]))
        front_ids = [d["global_track_id"] for d in f["detections"]]
        self.assertEqual([d["global_track_id"] for d in r["detections"]], front_ids[::-1])
        self.assertEqual(len(set(front_ids)), 2)
        for i in range(4, 22):
            self.feed("front", i/10, [])
            r = self.feed("rear", i/10+.02, [(19, blue, 1.23), (111, red, .37)])
            self.assertEqual([d["global_track_id"] for d in r["detections"]], front_ids[::-1])
        for i in range(22, 26):
            f = self.feed("front", i/10, [(25, red, .22), (105, blue, 1.18)])
            self.feed("rear", i/10+.02, [(19, blue, 1.23), (111, red, .37)])
        self.assertEqual([d["global_track_id"] for d in f["detections"]], front_ids)
        self.assertGreater(f["detections"][0]["local_track_id"], 2)

    def test_no_link_on_identical_competitors_missing_depth_or_time_skew(self):
        gray = (80, 80, 80)
        a = [(10, gray, 0), (110, gray, .01)]
        b = [(110, gray, 0), (10, gray, .01)]
        for i in range(4):
            self.feed("front", i/10, a)
            r = self.feed("rear", i/10+.01, b)
            self.assertEqual(r["person_tracking_pair"]["matches"], [])
        for i in range(4, 8):
            self.feed("front", i/10, [(10, gray, None)])
            r = self.feed("rear", i/10+.01, b[:1])
            self.assertIsNone(r["detections"][0]["global_track_id"])
        for i in range(4):
            self.feed("front", 2+i, a[:1])
            r = self.feed("rear", 2+i+.40, b[:1])
            self.assertIsNone(r["person_tracking_pair"])
            self.assertIsNone(r["detections"][0]["global_track_id"])

    def test_crossing_people_keep_distinct_ids_when_detection_order_changes(self):
        red, blue = (0, 0, 220), (220, 0, 0)
        for i in range(15):
            x, y = 12 + 7*i, 128 - 7*i
            front = [(x, red, .08*i), (y, blue, 1.5-.08*i)]
            rear = [(140-x, red, .08*i+.07), (140-y, blue, 1.5-.08*i+.07)]
            if i > 7:
                front.reverse()
            f = self.feed("front", .1*i, front)
            r = self.feed("rear", .1*i+.02, rear)
            if i == 3:
                original = [d["global_track_id"] for d in f["detections"]]
                self.assertTrue(all(original))
        self.assertEqual([d["global_track_id"] for d in r["detections"]], original)
        self.assertEqual([d["global_track_id"] for d in f["detections"]], original[::-1])

    def test_rgb_matches_reversed_order_without_depth_after_sustained_evidence(self):
        self.tracker = TwoCameraPeople(("front", "rear"), appearance_only=True)
        red, blue = (10, 10, 200), (200, 10, 10)
        for i in range(11):
            f = self.feed("front", i*.07, [(12, red, None), (110, blue, None)])
            r = self.feed("rear", i*.07+.01, [(15, blue, None), (115, red, None)])
            if i <= 7:
                self.assertFalse(any(d["global_track_id"] for d in r["detections"]))
        ids = [d["global_track_id"] for d in f["detections"]]
        self.assertEqual(set(ids), {"1", "2"})
        self.assertEqual([d["global_track_id"] for d in r["detections"]], ids[::-1])
        self.assertEqual(r["person_tracking_mode"], "rgb_appearance")
        self.assertIsNone(r["person_tracking_pair"]["matches"][0]["separation_m"])

    def test_rgb_withholds_new_id_for_ambiguous_incompatible_and_async_views(self):
        gray, red = (80, 80, 80), (0, 0, 220)
        for rear, skew in (([(15, gray, None), (110, gray, None)], .02),
                           ([(110, red, None)], .02), ([(110, gray, None)], .4)):
            with self.subTest(rear=rear, skew=skew):
                self.tracker = TwoCameraPeople(("front", "rear"), appearance_only=True)
                # Each async pair is separated from the next pair by more than the skew limit.
                for i in range(8):
                    stamp = i * (1. if skew > .2 else .1)
                    self.feed("front", stamp, [(12, gray, None)])
                    result = self.feed("rear", stamp + skew, rear)
                    self.assertFalse(any(d["global_track_id"] for d in result["detections"]))

    def test_one_frame_cannot_vote_twice_and_incompatible_positions_break_a_link(self):
        green = (30, 175, 20)
        a = [(10, green, 0)]
        b = [(100, green, .1)]
        self.feed("front", 0, a)
        for stamp in (.01, .04, .07, .09):
            r = self.feed("rear", stamp, b)
            self.assertIsNone(r["detections"][0]["global_track_id"])
        for i in (1, 2):
            self.feed("front", i/10, a)
            r = self.feed("rear", i/10+.01, b)
        self.assertIsNotNone(r["detections"][0]["global_track_id"])
        # Gradual divergence retains the local tracks but disproves the cross-camera link.
        for i in range(3, 8):
            self.feed("front", i/10, a)
            r = self.feed("rear", i/10+.01, [(100, green, (i-2)*.25)])
        self.assertIsNone(r["detections"][0]["global_track_id"])

    def test_klt_recovers_known_displacement(self):
        old = np.zeros((100, 100), np.uint8)
        old[22:78, 28:71] = np.random.default_rng(3).integers(0, 250, (56, 43), np.uint8)
        new = cv2.warpAffine(old, np.float32([[1, 0, 5], [0, 1, 2]]), (100, 100))
        delta = flow_displacement(old, new, np.array([20, 10, 80, 90]))
        np.testing.assert_allclose(delta, [5, 2], atol=.3)

    def test_cli_uses_calibrated_serials_transforms_and_logs_both_ids(self):
        intr = CameraIntrinsics(160, 120, 100, 100, 80, 60, "none", (0,)*5)
        transform = np.diag([-1., 1., -1., 1.])
        transform[2, 3] = 5.
        serials = ("front", "rear")
        rig = StereoCalibration(serials, dict.fromkeys(serials, intr), transform,
                                {"fps": dict.fromkeys(serials, 10)})

        class Cameras:
            fps, frame_size, dropped_frames = 10., (160, 120), {}

            def __init__(self, serials, **options):
                self.serials = serials
                self.include_depth = options["include_depth"]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def reset_drop_counts(self):
                pass

            def frames(self):
                for i in range(8):
                    for j, serial in enumerate(self.serials):
                        stamp = i/10 + j*.02
                        yield FramePacket(np.full((120, 160, 3), (12, 12, 180), np.uint8),
                                          stamp, serial, i, serial_number=serial, intrinsics=intr,
                                          received_monotonic=stamp)

        def detect(packet):
            local = [0., 0., 2.] if packet.serial_number == "front" else [0., 0., 3.]
            return dict(serial_number=packet.serial_number, frame_id=packet.frame_index,
                        capture_monotonic_s=packet.received_monotonic, detections=[
                            dict(class_name="person", bbox=[50, 0, 110, 119], position_3d_m=local)])

        with tempfile.TemporaryDirectory() as folder:
            cal, log = (Path(folder)/name for name in ("rig.json", "run.jsonl"))
            rig.save(cal)
            args = build_parser().parse_args(["--track-people", "--stereo", str(cal),
                                              "--jsonl", str(log), "--no-display", "--config",
                                              str(Path(__file__).resolve().parents[1]/"config.json")])
            with patch("main.MultiRealSenseSource", Cameras), patch("main.VisionDetector") as model:
                model.return_value.process_packet.side_effect = detect
                self.assertEqual(run(args), 0)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([r["serial_number"] for r in rows[-2:]], list(serials))
            for row in rows[-2:]:
                self.assertEqual(row["detections"][0]["global_track_id"], "1")
                self.assertEqual(row["detections"][0]["position_common_m"], [0., 0., 2.])

            args.stereo = None
            args.serials = list(serials)
            args.jsonl = str(Path(folder)/"rgb.jsonl")
            class RgbCameras(Cameras):
                def frames(self):
                    if self.include_depth:
                        raise AssertionError("RGB-only matching requested depth")
                    yield from super().frames()

            with patch("main.MultiRealSenseSource", RgbCameras), patch("main.VisionDetector") as model:
                model.return_value.process_packet.side_effect = detect
                self.assertEqual(run(args), 0)
            rows = [json.loads(line) for line in Path(args.jsonl).read_text().splitlines()]
            for row in rows[-2:]:
                self.assertEqual(row["person_tracking_mode"], "rgb_appearance")
                self.assertEqual(row["detections"][0]["global_track_id"], "1")

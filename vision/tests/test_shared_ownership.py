import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from camera import CameraIntrinsics, FramePacket
from main import build_parser, run
from shared_ownership import CalibratedOwnership, DualOwnership, ITEM_MEMORY_S, SharedOwnership
from stereo_geometry import StereoCalibration


def person(entity, reid=None):
    return {"class_name": "person", "entity_id": entity, "global_track_id": reid, "depth_m": 2.0}


def item(entity, point, owner=None, assignment=None, kind="laptop"):
    return {"class_name": kind, "entity_id": entity, "position_common_m": point,
            "owner_id": owner, "owner_assignment": assignment, "depth_m": 2.2}


class SharedOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SharedOwnership(("front", "rear"))

    def feed(self, serial, stamp, *detections):
        self.tracker.fuse(serial, stamp, detections)

    def test_slow_live_frames_show_local_candidates_and_confirm_shared_tracks(self):
        from seat_roi import SeatROIManager

        serials = ("front", "rear")
        layout = SeatROIManager({"image_size": {"width": 160, "height": 120}, "calibrated": True,
                                 "seats": [{"seat_id": "7", "rectangle": [24, 59, 94, 75],
                                            "desk_rectangle": [95, 77, 155, 116]}]})
        tracker = DualOwnership(serials, layouts=dict.fromkeys(serials, layout),
                                sample_gap_s=2., show_candidates=True)
        frame = np.zeros((120, 160, 3), np.uint8)
        frame[6:107, 22:100] = (40, 70, 190)
        frame[82:114, 101:151] = (90, 100, 100)
        by_view = {}
        for index in range(17):
            for side, serial in enumerate(serials):
                stamp = index * 1.5 + .02 * side
                person = dict(class_name="person", bbox=[22, 6, 100, 107], center=[61, 56.5],
                              depth_m=2., confidence=.94)
                laptop = dict(class_name="laptop", bbox=[101, 82, 151, 114], center=[126, 98],
                              depth_m=2.2 if not side else 2.7, confidence=.92)
                result = dict(serial_number=serial, timestamp=stamp, frame_id=index,
                              capture_monotonic_s=stamp, depth_available=True, detections=[person, laptop])
                tracker.update(frame, result)
                if not index:
                    self.assertFalse(result["detections"])
                    self.assertTrue(all(item["track_id"] is not None for item in result["track_candidates"]))
                by_view[serial] = {item["class_name"]: item for item in result["detections"]}
        front, rear = (by_view[s] for s in serials)
        for kind in ("person", "laptop"):
            self.assertIsNotNone(front[kind]["stable_track_id"])
            self.assertEqual(front[kind]["stable_track_id"], rear[kind]["stable_track_id"])
        self.assertEqual(front["person"]["seat_id"], "7")
        self.assertEqual(rear["person"]["seat_id"], "7")
        self.assertIsNotNone(front["person"]["owner_id"])
        self.assertEqual(front["person"]["owner_id"], rear["laptop"]["owner_id"])

    def test_two_people_share_only_their_respective_reid_owner(self):
        front = [person("P001", "1"), person("P002", "2")]
        rear = [person("P001", "2"), person("P002", "1")]
        self.feed("front", 0, *front)
        self.feed("rear", .02, *rear)
        self.assertEqual([p["owner_id"] for p in rear], [p["owner_id"] for p in reversed(front)])
        self.assertNotEqual(front[0]["owner_id"], front[1]["owner_id"])

    def test_revealed_laptop_inherits_front_ownership_with_no_person_in_either_view(self):
        seat_owner = person("P001", "1")
        laptop = item("O001", [.2, .1, 2.2], "P001", "desk")
        self.feed("front", 0, seat_owner, laptop)
        self.feed("rear", .05, person("P002", "1"))
        self.feed("front", 1.0)
        for index in range(3):
            rear_laptop = item("O005", [.23, .1, 2.19])
            self.feed("rear", 3.0 + .10*index, rear_laptop)
            if index < 2:
                self.assertIsNone(rear_laptop["owner_id"])
        self.assertEqual(rear_laptop["owner_id"], seat_owner["owner_id"])
        self.assertEqual(rear_laptop["stable_track_id"], laptop["stable_track_id"])
        self.assertNotEqual(rear_laptop["stable_track_id"], seat_owner["stable_track_id"])
        self.assertNotIn("owner_depth_gap_m", rear_laptop)

    def test_nearby_indistinguishable_candidates_remain_unlinked(self):
        self.feed("front", 0, person("P001", "1"), person("P002", "2"),
                  item("O001", [0, 0, 2.2], "P001", "desk"),
                  item("O002", [.08, 0, 2.2], "P002", "desk"))
        for index in range(7):
            ambiguous = item("O009", [.035, 0, 2.2])
            self.feed("rear", .10 + .10*index, ambiguous)
            self.assertIsNone(ambiguous["owner_id"])

    def test_unknown_depth_wrong_class_far_point_and_expired_memory_do_not_inherit(self):
        for point, kind, delay in ((None, "laptop", 1.0), ([2, 0, 2.2], "laptop", 1.0),
                                   ([0, 0, 2.2], "book", 1.0), ([0, 0, 2.2], "laptop", ITEM_MEMORY_S + 1)):
            with self.subTest(point=point, kind=kind, delay=delay):
                self.tracker = SharedOwnership(("front", "rear"))
                self.feed("front", 0, person("P001", "1"), item("O001", [0, 0, 2.2], "P001", "desk"))
                for index in range(5):
                    observed = item("O009", point, kind=kind)
                    self.feed("rear", delay + .1*index, observed)
                    self.assertIsNone(observed["owner_id"])

    def test_bystander_desk_event_cannot_replace_owner_but_confirmed_carry_can(self):
        original = person("P001", "1")
        another = person("P002", "2")
        self.feed("front", 0, original, item("O001", [0, 0, 2.2], "P001", "desk"))
        for index in range(3):
            visible = item("O002", [0, 0, 2.2])
            self.feed("rear", 1 + .1*index, person("P002", "2"), visible)
        self.assertEqual(visible["owner_id"], original["owner_id"])
        visitor_laptop = item("O002", [0, 0, 2.2], "P002", "desk")
        self.feed("rear", 3, another, visitor_laptop)
        self.assertEqual(visitor_laptop["owner_id"], original["owner_id"])
        carried_laptop = item("O002", [.15, 0, 2.2], "P002", "carried")
        self.feed("rear", 5, person("P002", "2"), carried_laptop)
        self.assertEqual(carried_laptop["owner_id"], another["owner_id"])

    def test_conflicting_desk_confirmations_remain_separate(self):
        front = item("O001", [0, 0, 2.2], "P001", "desk")
        self.feed("front", 0, person("P001", "1"), front)
        for index in range(5):
            rear = item("O001", [.01, 0, 2.2], "P001", "desk")
            self.feed("rear", 1 + .1*index, person("P001", "2"), rear)
        self.assertNotEqual(front["owner_id"], rear["owner_id"])
        self.assertNotEqual(front["stable_track_id"], rear["stable_track_id"])

    def test_confirmed_owner_immediately_updates_other_views_last_frame(self):
        tracker = CalibratedOwnership(SimpleNamespace(serials=("front", "rear")))
        frame = np.zeros((60, 80, 3), np.uint8)
        a = item("O001", [0, 0, 2.2])
        front_person = person("P001", "7")
        front = dict(serial_number="front", capture_monotonic_s=0, detections=[front_person, a])
        with (
            patch("shared_ownership.add_common_positions"),
            patch.object(tracker.people, "update"),
            patch.object(tracker.owners.views["front"], "update"),
            patch.object(tracker.owners.views["rear"], "update"),
        ):
            tracker.update(frame, front)
            self.assertIsNone(a["owner_id"])
            for index in range(3):
                b = item("O004", [.01, 0, 2.2], "P004", "desk")
                rear = dict(serial_number="rear", capture_monotonic_s=.1*(index+1),
                            detections=[person("P004", "7"), b])
                updated = tracker.update(frame, rear)
        self.assertIn("front", updated)
        self.assertEqual(a["owner_id"], front_person["owner_id"])
        self.assertEqual(a["owner_id"], b["owner_id"])
        self.assertEqual(a["stable_track_id"], b["stable_track_id"])

    def test_two_camera_mode_requires_registered_rois_or_stereo(self):
        args = build_parser().parse_args(["--track-owners", "--serials", "front", "rear"])
        with self.assertRaisesRegex(ValueError, "measured --stereo"):
            run(args)

    def test_live_setup_keeps_seat_and_desk_rectangles_separate(self):
        import cv2
        from seat_roi import SeatSetupPreview, load_view_rois, select_view_rois

        serials = ("front", "rear")
        frame = np.zeros((120, 160, 3), np.uint8)
        packets = (SimpleNamespace(serial_number=serial, frame=frame) for serial in serials)
        rectangles = iter([(20, 20, 55, 50), (60, 60, 100, 85), (240, 20, 275, 50), (180, 70, 220, 95)])
        keys = iter(("freeze", "enter_early", "enter", "two_corners", "missing_release", "click"))
        with TemporaryDirectory() as directory:
            target = Path(directory) / "rois"
            with (patch("seat_roi.cv2.namedWindow") as window, patch("seat_roi.cv2.destroyWindow"),
                  patch("seat_roi.cv2.moveWindow"), patch("seat_roi.cv2.setMouseCallback") as callback,
                  patch("seat_roi.cv2.getWindowProperty", return_value=1), patch("seat_roi.cv2.imshow") as render,
                  patch("seat_roi.cv2.waitKey") as wait):
                def choose(_delay):
                    action = next(keys)
                    if action == "freeze":
                        return ord("f")
                    if action == "enter_early":
                        return 13
                    mouse = callback.call_args.args[1]
                    left, top, right, bottom = next(rectangles)
                    header = SeatSetupPreview.header
                    mouse(cv2.EVENT_LBUTTONDOWN, left, header + top, cv2.EVENT_FLAG_LBUTTON, None)
                    if action == "two_corners":
                        mouse(cv2.EVENT_LBUTTONUP, left, header + top, 0, None)
                        mouse(cv2.EVENT_LBUTTONDOWN, right, header + bottom, cv2.EVENT_FLAG_LBUTTON, None)
                        mouse(cv2.EVENT_LBUTTONUP, right, header + bottom, 0, None)
                    elif action == "missing_release":
                        mouse(cv2.EVENT_MOUSEMOVE, right, header + bottom, cv2.EVENT_FLAG_LBUTTON, None)
                    else:
                        mouse(cv2.EVENT_LBUTTONUP, right, header + bottom, 0, None)
                    if action in ("two_corners", "click"):
                        mouse(cv2.EVENT_LBUTTONDOWN, 300, 25, 0, None)
                        return -1
                    return 13 if action == "enter" else 32

                wait.side_effect = choose
                select_view_rois(packets, serials, [8], save_dir=target)
                window.assert_called_once()
                self.assertTrue(all(call.args[1].shape[1] == 320 for call in render.call_args_list))
            loaded = load_view_rois([f"{serial}={target / ('roi_' + serial + '.json')}" for serial in serials], serials)
        self.assertEqual(loaded["front"].seat_at((30, 25), (160, 120)), "8")
        self.assertIsNone(loaded["front"].seat_at((70, 65), (160, 120)))
        self.assertEqual(loaded["front"].desk_at((70, 65), (160, 120)), "8")
        self.assertEqual(loaded["rear"].desk_at((30, 75), (160, 120)), "8")

    def test_nested_duplicates_are_removed_but_different_depths_remain(self):
        from person_tracking import distinct_person_boxes

        long = dict(class_name="person", bbox=[158, 170, 403, 478], confidence=.44, depth_m=1.4)
        short = dict(class_name="person", bbox=[229, 170, 362, 300], confidence=.32, depth_m=1.51)
        item = dict(class_name="laptop")
        self.assertEqual(distinct_person_boxes([short, long, item]), [long, item])
        chair = dict(long, bbox=[161, 166, 390, 479], confidence=.38, depth_m=1.478)
        seated = dict(short, bbox=[246, 165, 383, 343], confidence=.226, depth_m=1.74)
        self.assertEqual(distinct_person_boxes([chair, seated, item]), [chair, item])
        other = dict(short, depth_m=1.85)
        self.assertEqual(distinct_person_boxes([other, long, item]), [other, long, item])

    def test_pending_seat_recovery_cannot_use_a_provisional_owner(self):
        from recorded_identity import IdentityRegistry

        registry = IdentityRegistry("P", person=True)
        observation = dict(class_name="person", track_id=19, center=[30, 40], bbox=[10, 10, 50, 70])
        initial = observation.copy()
        registry.update([initial], 0., None)
        pending = dict(observation, seat_identity_pending=True)
        registry.update([pending], .1, None)
        self.assertNotIn("entity_id", pending)
        registry.update([pending], .2, None, anchored={19: initial["entity_id"]})
        self.assertEqual(pending["entity_id"], initial["entity_id"])

    def test_owned_laptop_can_link_at_desk_edge_before_a_local_id_exists(self):
        from seat_roi import SeatROIManager

        serials = ("front", "rear")
        boxes = ([196, 155, 431, 454], [241, 15, 587, 470])
        frame = np.zeros((480, 640, 3), np.uint8)
        layouts = {serial: SeatROIManager({"image_size": {"width": 640, "height": 480}, "calibrated": True,
                                            "seats": [{"seat_id": "8", "rectangle": box}]})
                   for serial, box in zip(serials, boxes, strict=True)}

        for clear_source in (True, False):
            with self.subTest(clear_source=clear_source):
                tracker = SharedOwnership(serials, layouts=layouts, geometry=False)
                for index in range(12):
                    owner = person("P032")
                    laptop = dict(item("O004", None, "P032", "desk"), track_id=50, confidence=.86,
                                  bbox=[155, 343, 405, 480], center=[280, 411], depth_m=1.06)
                    second = dict(item("O027", None), track_id=102,
                                  confidence=.27 if clear_source else .80,
                                  bbox=[391, 377, 639, 480], center=[515, 428], depth_m=1.03)
                    tracker.fuse("rear", index / 10, [owner, laptop, second], frame)
                    upper = dict(class_name="laptop", track_id=134, bbox=[423, 212, 488, 288],
                                 center=[455, 250], confidence=.63, depth_m=2.12, reference_depth_gap_m=.61)
                    tracker.fuse("front", index / 10 + .02, [upper], frame)
                self.assertFalse(layouts["front"].desk_at(upper["center"], (640, 480)))
                if not clear_source:
                    self.assertIsNone(upper.get("owner_id"))
                    continue
                labels = laptop["stable_track_id"], laptop["owner_id"]
                self.assertEqual((upper["stable_track_id"], upper["owner_id"]), labels)
                self.assertEqual(upper["reference_depth_gap_m"], .61)
                self.assertNotIn("seat_id", upper)
                upper["entity_id"] = "O014"
                tracker.fuse("front", 1.22, [upper], frame)
                self.assertEqual((upper["stable_track_id"], upper["owner_id"]), labels)

    def test_two_camera_layout_rejects_nearly_duplicate_seats(self):
        from seat_roi import load_view_rois

        seats = [{"seat_id": "8", "rectangle": [20, 40, 100, 100]},
                 {"seat_id": "9", "rectangle": [22, 40, 102, 100]}]
        layout = {"image_size": {"width": 160, "height": 120}, "calibrated": True, "seats": seats}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "seats.json"
            path.write_text(json.dumps(layout), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seat areas 8 and 9 overlap"):
                load_view_rois([f"front={path}", f"rear={path}"], ("front", "rear"))

    def test_live_roi_mode_keeps_seat_and_connects_revealed_laptop_without_stereo(self):
        serials = ("front", "rear")
        layout = {"image_size": {"width": 160, "height": 120}, "calibrated": True, "seats": [
            {"seat_id": "8", "rectangle": [24, 59, 94, 75], "desk_rectangle": [95, 77, 155, 116]}]}

        class Cameras:
            frame_size, fps, dropped_frames = (160, 120), 10.0, {}

            def __init__(self, serials, **options):
                assert options["include_depth"]
                self.serials = serials

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def reset_drop_counts(self):
                pass

            def frames(self):
                for index in range(70):
                    for view, serial in enumerate(self.serials):
                        stamp = index / 10 + view * .02 + (22 if index >= 57 else 0)
                        frame = np.zeros((120, 160, 3), np.uint8)
                        frame[6:107, 22:100] = (40, 70, 190) if index < 37 or index >= 57 else (190, 65, 40)
                        if view and (index < 37 or index >= 57):
                            frame[6:55, 22:100] = (25, 170, 135)
                        # A laptop's front and back do not have the same appearance.
                        frame[82:114, 101:151] = (110, 160, 110) if view else (110, 110, 190)
                        yield FramePacket(frame, stamp, serial, 3 * index, serial_number=serial, received_monotonic=stamp)

        def detect(packet):
            index = packet.frame_index // 3
            front = packet.serial_number == "front"
            items = []
            if front or index < 37 or index >= 57:
                items.append(dict(class_name="person", bbox=[22, 6, 100, 107], center=[61, 56.5],
                                  depth_m=2., confidence=.97))
            if (index < 37) == front:
                items.append(dict(class_name="laptop", bbox=[101, 82, 151, 114], center=[126, 98],
                                  depth_m=(2.44 if index < 8 else 2.20) if front else 3.6, confidence=.94))
            return dict(camera_id=packet.camera_id, serial_number=packet.serial_number, frame_id=packet.frame_index,
                        timestamp=packet.timestamp, capture_monotonic_s=packet.received_monotonic,
                        depth_available=True, detections=items)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / f"{serial}.json" for serial in serials]
            for path in paths:
                path.write_text(json.dumps(layout), encoding="utf-8")
            # The same two input regions can be saved manually as JSON or registered as a stereo map.
            archive = root / "seats.npz"
            table = [[95, 77], [155, 77], [155, 116], [95, 116]]
            saved = [{"serial": sn, "seats": {"8": {"table": table, "chair": [24, 59, 70, 16]}}}
                     for sn in serials]
            image = np.zeros((120, 160, 3), np.uint8)
            np.savez(archive, views=json.dumps(saved), reference_0=image, reference_1=image)
            json_options = [arg for serial, path in zip(serials, paths, strict=True)
                            for arg in ("--camera-seat-rois", f"{serial}={path}")]
            runs = []
            for index, options in enumerate((["--serials", *serials, *json_options],
                                             ["--registered-seat-map", str(archive)])):
                log = root / f"roi_owners_{index}.jsonl"
                args = build_parser().parse_args(["--track-owners", *options, "--jsonl", str(log), "--no-display"])
                with patch("main.MultiRealSenseSource", Cameras), patch("main.VisionDetector") as detector:
                    detector.return_value.process_packet.side_effect = detect
                    self.assertEqual(run(args), 0)
                runs.append({(row["serial_number"], row["frame_id"] // 3): row
                             for line in log.read_text(encoding="utf-8").splitlines() if (row := json.loads(line))})
            rows, projected = runs
            self.assertEqual(rows.keys(), projected.keys())
            for key, row in rows.items():
                for field in ("detections", "seat_bindings", "seat_observations", "person_tracking_pair"):
                    self.assertEqual(row[field], projected[key][field])

        _, early_laptop = rows["front", 6]["detections"]
        self.assertIsNone(early_laptop["owner_id"])
        self.assertEqual(early_laptop["reference_depth_gap_m"], .44)
        self.assertTrue(any(match.get("matching_seat") == "8"
                            for row in rows.values() for match in (row.get("person_tracking_pair") or {}).get("matches", [])))
        front, laptop = rows["front", 36]["detections"]
        self.assertEqual(front["seat_id"], "8")
        self.assertEqual(laptop["owner_id"], front["owner_id"])
        self.assertNotEqual(laptop["stable_track_id"], front["stable_track_id"])
        self.assertNotIn("seat_id", laptop)
        self.assertEqual(rows["rear", 36]["detections"][0]["owner_id"], front["owner_id"])
        visitor = rows["front", 53]["detections"][0]
        self.assertIsNone(visitor["seat_id"])
        self.assertNotEqual(visitor["owner_id"], front["owner_id"])
        self.assertEqual(rows["front", 53]["seat_bindings"][0]["visible"], False)
        exposed = rows["rear", 53]["detections"][0]
        self.assertEqual(exposed["owner_id"], front["owner_id"])
        self.assertEqual(exposed["stable_track_id"], laptop["stable_track_id"])
        returned = rows["front", 69]["detections"][0]
        self.assertEqual(returned["seat_id"], "8")
        self.assertEqual(returned["stable_track_id"], front["stable_track_id"])
        self.assertEqual(returned["owner_id"], front["owner_id"])
        rear_returned = next(d for d in rows["rear", 69]["detections"] if d["class_name"] == "person")
        self.assertEqual(rear_returned["seat_id"], "8")
        self.assertEqual(rear_returned["stable_track_id"], front["stable_track_id"])
        self.assertEqual(rear_returned["owner_id"], front["owner_id"])
        for serial in serials:
            owner_labels = {item.get("owner_id") for index in range(57, 70)
                            for item in rows[serial, index]["detections"] if item["class_name"] == "person"}
            self.assertLessEqual(owner_labels, {None, front["owner_id"]})

    def test_live_entry_transforms_and_connects_laptop_after_occlusion(self):
        serials = ("front", "rear")
        intr = CameraIntrinsics(160, 120, 100, 100, 80, 60, "none", (0,)*5)
        # In-memory test transform for two opposing mock cameras. No deployed calibration file.
        transform = np.diag([-1., 1., -1., 1.])
        transform[2, 3] = 5.
        rig = StereoCalibration(serials, dict.fromkeys(serials, intr), transform,
                                {"fps": dict.fromkeys(serials, 10)})

        class Cameras:
            frame_size, fps, dropped_frames = (160, 120), 10.0, {}

            def __init__(self, serials, **options):
                assert tuple(serials) == ("front", "rear")
                assert options["include_depth"]
                self.serials = serials

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def reset_drop_counts(self):
                pass

            def frames(self):
                for i in range(38):
                    for j, serial in enumerate(self.serials):
                        stamp = i/10 + j*.02
                        frame = np.zeros((120, 160, 3), np.uint8)
                        frame[6:107, 22:100] = (40, 70, 190)
                        frame[82:114, 101:151] = (90, 100, 100)
                        yield FramePacket(frame, stamp, serial, i, serial_number=serial, intrinsics=intr,
                                          received_monotonic=stamp)

        def detect(packet):
            front = packet.serial_number == "front"
            detections = []
            if packet.frame_index < 26:
                z = 2.0 if front else 3.0
                detections.append(dict(class_name="person", bbox=[22, 6, 100, 107], center=[61, 56.5],
                                       position_3d_m=[0, 0, z], depth_m=z, confidence=.97))
            if front == (packet.frame_index < 26):
                x = .15 if front else -.15
                z = 2.2 if front else 2.8
                detections.append(dict(class_name="laptop", bbox=[101, 82, 151, 114], center=[126, 98],
                                       position_3d_m=[x, .1, z], depth_m=z, confidence=.93))
            return dict(camera_id=packet.camera_id, serial_number=packet.serial_number, frame_id=packet.frame_index,
                        timestamp=packet.timestamp, capture_monotonic_s=packet.received_monotonic,
                        depth_available=True, detections=detections)

        with TemporaryDirectory() as folder:
            path = Path(folder)/"reid_owners.jsonl"
            args = build_parser().parse_args(["--track-owners", "--serials", *serials, "--stereo", "mock.json",
                                              "--jsonl", str(path), "--no-display"])
            with patch("main.load_calibration", return_value=rig), patch("main.MultiRealSenseSource", Cameras), \
                    patch("main.VisionDetector") as detector:
                detector.return_value.process_packet.side_effect = detect
                self.assertEqual(run(args), 0)
                self.assertIn("laptop", detector.call_args.kwargs["target_classes"])
                self.assertIsNone(detector.call_args.kwargs["tracker"])
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        front, rear = rows[48:50]
        front_person = next(d for d in front["detections"] if d["class_name"] == "person")
        front_laptop = next(d for d in front["detections"] if d["class_name"] == "laptop")
        rear_person = next(d for d in rear["detections"] if d["class_name"] == "person")
        self.assertEqual(front_person["owner_id"], rear_person["owner_id"])
        self.assertEqual(front_laptop["owner_id"], front_person["owner_id"])
        self.assertEqual(front_laptop["owner_depth_gap_m"], .2)
        revealed = rows[-1]["detections"]
        self.assertEqual([d["class_name"] for d in revealed], ["laptop"])
        self.assertEqual(revealed[0]["owner_id"], front_laptop["owner_id"])
        self.assertEqual(revealed[0]["stable_track_id"], front_laptop["stable_track_id"])
        np.testing.assert_allclose(revealed[0]["position_common_m"], front_laptop["position_common_m"])

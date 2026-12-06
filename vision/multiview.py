"""Register seat regions in one or two fixed camera views and send observations to SeatSense."""

import argparse
import base64
from contextlib import closing
from dataclasses import asdict
import http.client
from itertools import islice
import json
import os
from pathlib import Path
import sys
import textwrap
import time
import warnings
from urllib.parse import urlsplit

import cv2
import numpy as np

from camera import InputSourceError, MultiRealSenseSource, RealSenseSource
from desk import REFERENCE_SAMPLES, sampled_frames
from detector import DetectorDependencyError, VisionDetector
from main import DEFAULT_CONFIG_PATH, load_config, show_camera_window
from seat_fusion import MAX_SAMPLE_GAP, PATCH_CORNERS, SeatFusion, SeatView, observe_view
from stereo_geometry import load_calibration
from roi_projection import project_chair, project_table
from stereo_points import collect_burst


def select_table(window, frozen, seat):
    points = []

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(window, click)
    while True:
        preview = frozen.copy()
        cv2.putText(preview, f"Seat {seat}: click A B C D | Enter: accept | R: redo | Q: quit",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 230, 230), 2)
        for label, point in zip("ABCD", points):
            cv2.putText(preview, label, point, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        if len(points) >= 2:
            cv2.polylines(preview, [np.int32(points)], len(points) == 4, (30, 210, 240), 2)
        cv2.imshow(window, preview)
        key = cv2.waitKey(25) & 255
        if key in (13, 10) and len(points) == 4:
            return points
        if key == ord("r"):
            points.clear()
        if key in (ord("q"), 27):
            raise KeyboardInterrupt


def capture_projection_reference(serials, config, stereo, window):
    latest = {}
    options = dict(width=config['realsense_width'], height=config['realsense_height'],
                   fps=config['realsense_fps'], include_depth=True,
                   depth_offsets_m=config.get('realsense_depth_offsets_m'))
    with MultiRealSenseSource(list(serials), **options) as cameras:
        checked = set()
        stream = cameras.frames()
        for packet in stream:
            if packet.serial_number not in checked:
                stereo.check_profile(packet.serial_number, packet.intrinsics, cameras.fps)
                checked.add(packet.serial_number)
            latest[packet.serial_number] = packet
            if len(latest) != 2:
                continue
            preview = np.hstack([latest[s].frame for s in serials]).copy()
            cv2.putText(preview, 'Clear BOTH desk/chair views. Keep cameras fixed. F: capture   Q: quit',
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                raise KeyboardInterrupt
            if key == ord('f'):
                pairs = collect_burst(stream, serials, samples=REFERENCE_SAMPLES)
                break
        else:
            raise InputSourceError('Cameras stopped before reference capture.')
    references, depths = [], []
    for side in (0, 1):
        references.append(np.median([pair[side].frame for pair in pairs], axis=0).astype(np.uint8))
        stack = np.stack([pair[side].depth_m for pair in pairs])
        valid = np.isfinite(stack) & (stack > 0)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
            depth = np.nanmedian(np.where(valid, stack, np.nan), axis=0)
        depth[(valid.sum(axis=0) < (len(pairs)+1)//2) | ~np.isfinite(depth)] = 0
        depths.append(depth)
    return references, depths, {p.serial_number: p.depth_offset_m for p in pairs[0]}


def review_projected_seat(window, references, seat, specs, error=None):
    images = []
    for side, (reference, spec) in enumerate(zip(references, specs)):
        image = reference.copy()
        if spec is not None:
            cv2.polylines(image, [np.rint(spec['table']).astype(np.int32)], True, (0, 255, 255), 2)
            x, y, w, h = spec['chair']
            cv2.rectangle(image, (x, y), (x+w-1, y+h-1), (255, 180, 0), 2)
        status = 'selected' if side == 0 else ('projection FAILED' if error else 'AUTO projected')
        cv2.putText(image, f"Camera {side+1}, seat {seat}: " + status,
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
        images.append(image)
    preview = np.hstack(images)
    messages = (textwrap.wrap('Projection failed: '+error, width=100) if error else
                ['Check table AND estimated chair region. Enter: accept'])
    top = preview.shape[0]-24*(len(messages)+1)-8
    cv2.rectangle(preview, (0, top), (preview.shape[1]-1, preview.shape[0]-1), (0, 0, 0), -1)
    for index, message in enumerate(messages):
        cv2.putText(preview, message, (8, top+22+24*index),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
    cv2.putText(preview, 'R: reselect in camera 1   F: recapture ALL seats   Q: quit',
                (8, preview.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
    cv2.imshow(window, preview)
    while True:
        key = cv2.waitKey(0) & 255
        if key in (27, ord('q')):
            raise KeyboardInterrupt
        if key in (10, 13) and error is None:
            return 'accept'
        if key in (ord('r'), ord('f')):
            return 'retry' if key == ord('r') else 'recapture'


def calibrate_projected(args, config, stereo):
    window = 'SeatSense automatic ROI setup'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    source, target = args.serials
    while True:
        references, depths, offsets = capture_projection_reference(args.serials, config, stereo, window)
        views = [dict(serial=s, seats={}) for s in args.serials]
        recapture = False
        for seat in args.seats:
            while True:
                table = select_table(window, references[0], seat)
                guide = references[0].copy()
                cv2.polylines(guide, [np.int32(table)], True, (0, 255, 255), 2)
                cv2.putText(guide, f'Seat {seat}: drag chair / seated-person region in CAMERA 1; Enter',
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 2)
                chair = list(map(int, cv2.selectROI(window, guide, fromCenter=False, showCrosshair=True)))
                if not all(chair[2:]):
                    raise KeyboardInterrupt
                original = dict(table=table, chair=chair)
                projected, error = None, None
                try:
                    SeatView(references[0], table, chair)
                    mapped_table, table_info = project_table(stereo, source, target, table, depths[0])
                    mapped_chair, chair_info = project_chair(stereo, source, target, chair, depths[0])
                    SeatView(references[1], mapped_table, mapped_chair)
                    projected = dict(table=mapped_table, chair=mapped_chair,
                                     projection=dict(table=table_info, chair=chair_info))
                    print(f'Seat {seat}: table plane RMSE {1000*table_info["plane_rmse_m"]:.1f} mm '
                          f'(plane fit only); camera 2 chair region is an estimate. Review both regions.', flush=True)
                except ValueError as exc:
                    error = str(exc)
                    print(f'Seat {seat}: {error}', flush=True)
                action = review_projected_seat(window, references, seat, [original, projected], error)
                if action == 'recapture':
                    recapture = True
                    break
                if action == 'accept':
                    views[0]['seats'][str(seat)] = original
                    views[1]['seats'][str(seat)] = projected
                    break
            if recapture:
                break
        if not recapture:
            break
    metadata = dict(method='rgbd_table_plane_auto_projection', source_serial=source, target_serial=target,
                    stereo_file=str(args.stereo.resolve()), T_cam1_from_cam2=stereo.cam1_from_cam2.tolist(),
                    depth_offsets_m=offsets, stereo_metadata=stereo.metadata,
                    rgb_intrinsics={s: asdict(stereo.get_camera_intrinsics(s)) for s in args.serials},
                    chair_region_is_estimate=True)
    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open('xb') as output:
        np.savez_compressed(output, views=json.dumps(views), projection_metadata=json.dumps(metadata),
                            reference_0=references[0], reference_1=references[1],
                            setup_depth_0=depths[0], setup_depth_1=depths[1])
    cv2.destroyWindow(window)
    print(f'Saved automatic ROI for {args.seats} to {args.file}', flush=True)


def calibrate(args):
    if args.file.exists():
        raise ValueError("Seat ROI file already exists. Choose a new filename.")
    if len(args.serials) not in (1, 2) or len(set(args.serials)) != len(args.serials):
        raise ValueError("Select one or two distinct RealSense serials.")
    if len(set(args.seats)) != len(args.seats):
        raise ValueError("Seat numbers must be distinct.")
    if args.stereo and len(args.serials) != 2:
        raise ValueError("--stereo requires two cameras.")
    stereo = load_calibration(args.stereo) if args.stereo else None
    if stereo and set(stereo.serials) != set(args.serials):
        raise ValueError("The stereo calibration belongs to a different camera pair.")
    config = load_config(args.config)
    if getattr(args, 'auto_project', False):
        if stereo is None or len(args.serials) != 2:
            raise ValueError('--auto-project requires two cameras and --stereo.')
        calibrate_projected(args, config, stereo)
        return
    width, height, fps = (config["realsense_"+k] for k in ("width","height","fps"))
    views, images = [], {}
    for index, serial in enumerate(args.serials):
        window = f"SeatSense setup - {serial}"
        with RealSenseSource(serial=serial, width=width, height=height, fps=fps, include_depth=False) as source:
            stream = source.frames()
            for packet in stream:
                preview = packet.frame.copy()
                cv2.putText(preview, "Clear the desk and chair | F: capture | Q: quit",
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 220, 240), 2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(1) & 255
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt
                if key == ord("f"):
                    break
            else:
                raise InputSourceError(f"Camera {serial} stopped before reference capture.")
            if stereo:
                stereo.check_profile(serial, packet.intrinsics, source.fps)
            samples = [p.frame.copy() for p in islice(sampled_frames(stream, packet.frame.shape), REFERENCE_SAMPLES)]
            if len(samples) != REFERENCE_SAMPLES:
                raise ValueError("Not enough empty reference frames.")
            reference = np.median(samples, axis=0).astype(np.uint8)
        seats = {}
        for seat in args.seats:
            while True:
                table = select_table(window, reference, seat)
                if not stereo or index == 0:
                    break
                first = views[0]["seats"][str(seat)]["table"]
                errors = stereo.epipolar_errors({args.serials[0]: first, serial: table})
                print(f"Seat {seat}, epipolar errors A/B/C/D (px): {errors.round(2)}", flush=True)
                if np.max(errors) <= 5.0:
                    break
                print("Correspondence exceeds 5 px. Reselect the same physical A/B/C/D in camera 2.", flush=True)
            guide = reference.copy()
            cv2.polylines(guide, [np.int32(table)], True, (30, 210, 240), 2)
            cv2.putText(guide, f"Seat {seat}: drag seated-person / chair region; Enter",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 220, 240), 2)
            chair = cv2.selectROI(window, guide, fromCenter=False, showCrosshair=True)
            if not all(chair[2:]):
                raise ValueError("Seat setup cancelled.")
            SeatView(reference, table, chair)
            seats[str(seat)] = {"table": table, "chair": list(map(int, chair))}
            if stereo and index == 1:
                seats[str(seat)]["epipolar_errors_px"] = errors.tolist()
        views.append({"serial": serial, "seats": seats})
        images[f"reference_{index}"] = reference
        cv2.destroyWindow(window)
    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open("xb") as output:
        np.savez_compressed(output, views=json.dumps(views), **images)
    print(f"Saved seat ROIs for {args.seats} to {args.file}")


def read_views(path):
    with np.load(path, allow_pickle=False) as archive:
        layout = json.loads(str(archive["views"]))
        if len(layout) not in (1, 2):
            raise ValueError("Expected one or two calibrated cameras.")
        views = {}
        for index, camera in enumerate(layout):
            if camera["serial"] in views:
                raise ValueError("Calibrated camera serials must be distinct.")
            reference = archive[f"reference_{index}"]
            views[camera["serial"]] = {
                int(seat): SeatView(reference, spec["table"], spec["chair"])
                for seat, spec in camera["seats"].items()
            }
    seat_ids = next(iter(views.values())).keys()
    if not seat_ids or any(not 1 <= seat <= 288 for seat in seat_ids):
        raise ValueError("Select at least one SeatSense seat in 1..288.")
    if any(seats.keys() != seat_ids for seats in views.values()):
        raise ValueError("Both cameras must cover the same selected SeatSense seats.")
    return views


EMPTY_REFRESH_SECONDS = 5.0


class SeatApp:
    def __init__(self, url):
        address = urlsplit(url)
        if (not address.hostname or address.username or address.password or address.query
                or address.fragment or address.path not in ("", "/")):
            raise ValueError("--app-url must be the SeatSense server's base URL.")
        if address.scheme == "https":
            self.connection = http.client.HTTPSConnection
        elif address.scheme == "http" and address.hostname in ("localhost", "127.0.0.1", "::1"):
            self.connection = http.client.HTTPConnection
        else:
            raise ValueError("Use HTTPS for a remote SeatSense server or HTTP on localhost.")
        self.host, self.port = address.hostname, address.port
        password = os.getenv("SEAT_ADMIN_PASSWORD")
        if not password:
            raise ValueError("Set SEAT_ADMIN_PASSWORD to the app's configured admin password.")
        token = base64.b64encode(f"admin:{password}".encode()).decode()
        self.headers = {"Content-Type": "application/json", "Authorization": "Basic " + token}
        self.delivered = {}
        self.delivered_at = {}
        self.retry_at = 0.0

    def send(self, seat, state, captured, absence_started=None):
        now = time.monotonic()
        if now < self.retry_at or not 0 <= now-captured <= MAX_SAMPLE_GAP:
            return
        unchanged = self.delivered.get(seat) == state
        deadline_due = absence_started is not None and any(
            self.delivered_at.get(seat, -float('inf')) < absence_started + seconds <= now
            for seconds in (5, 10, 17, 20))
        if unchanged and not deadline_due and (state[0] or
                          now - self.delivered_at[seat] < EMPTY_REFRESH_SECONDS):
            return
        payload = dict(action="detect", source="camera", seat_id=seat,
                       occupied=state[0], belongings=state[1])
        if absence_started is not None and not state[0]:
            payload['absence_seconds'] = min(86400, max(0, now - absence_started))
        try:
            with closing(self.connection(self.host, self.port, timeout=2)) as client:
                client.request("POST", "/api/action", json.dumps(payload), self.headers)
                response = client.getresponse()
                status = response.status
                response.read()
            if status == 403:
                raise ValueError("SeatSense rejected admin authentication. Check SEAT_ADMIN_PASSWORD.")
            if status == 409:
                raise ValueError("In SeatSense /demo select 카메라 API 모드, then start again.")
            if 400 <= status < 500:
                raise ValueError(f"SeatSense rejected seat {seat} with HTTP {status}.")
            if status != 200:
                raise OSError(f"SeatSense HTTP {status}")
        except (OSError, http.client.HTTPException) as exc:
            self.delivered.pop(seat, None)
            self.retry_at = time.monotonic() + 2
            print(f"Camera update pending ({exc}); retrying fresh observations.", file=sys.stderr)
            return
        self.delivered[seat] = state
        self.delivered_at[seat] = now
        if not unchanged:
            print(f"SeatSense updated seat {seat}", flush=True)


def report(results, last, app, captured, absence_since=None):
    for seat, (status, state) in sorted(results.items()):
        if last.get(seat) != (status, state):
            fields = "" if state is None else f" person={state[0]} belongings={state[1]}"
            print(f"seat {seat}: {status}{fields}", flush=True)
            last[seat] = (status, state)
        if app and status == "stable":
            app.send(seat, state, captured, (absence_since or {}).get(seat))


def record_observation(log, serial, stamp, observations, results):
    if log is not None:
        row = {"serial": serial, "capture_monotonic_s": stamp,
               "observations": {seat: asdict(obs) for seat, obs in observations.items()},
               "fusion": {seat: {"status": status, "occupied": state[0] if state else None,
                                 "belongings": state[1] if state else None}
                          for seat, (status, state) in results.items()}}
        print(json.dumps(row), file=log, flush=True)


def live(args, app, log):
    views = read_views(args.file)
    serials = list(views)
    single_camera = len(serials) == 1
    fusion = SeatFusion(serials)
    config = load_config(args.config)
    detector = VisionDetector(model_path=config["model"], confidence=config["confidence"],
                              image_size=config["image_size"], device=config["device"],
                              target_classes=config["target_classes"],
                              compiled_nms=config.get("compiled_nms", False))
    windows, last = {}, {}
    previous_frames, camera_fps = {}, {}
    processed = 0
    measured = 0
    measured_start = None
    predict_ms = 0.0
    stream_options = dict(width=config["realsense_width"], height=config["realsense_height"],
                          fps=config["realsense_fps"], include_depth=False)
    if single_camera:
        source = RealSenseSource(serial=serials[0], camera_id="camera_1", **stream_options)
    else:
        source = MultiRealSenseSource(serials, **stream_options)
    title = "SeatSense one view" if single_camera else "SeatSense two views"
    with source as cameras:
        for packet in cameras.frames():
            serial, captured = packet.serial_number, packet.received_monotonic
            detected = detector.process_frame(packet.frame, packet.camera_id, packet.timestamp)
            seats = views[serial]
            observations = observe_view(packet.frame, seats, detected["detections"])
            results = fusion.update(serial, captured, observations, time.monotonic())
            record_observation(log, serial, captured, observations, results)
            report(results, last, app, captured, fusion.absence_since)
            now = time.perf_counter()
            if serial in previous_frames:
                instant_fps = 1.0 / max(now - previous_frames[serial], 1e-9)
                camera_fps[serial] = 0.9 * camera_fps.get(serial, instant_fps) + 0.1 * instant_fps
            previous_frames[serial] = now
            if not args.no_display:
                preview = detector.draw_detections(packet.frame, detected, camera_fps.get(serial, 0.0))
                # Both views still contribute observations; only the first shows seat overlays.
                if serial == serials[0]:
                    for seat, view in seats.items():
                        polygon = view.corners.astype(np.int32)
                        cv2.polylines(preview, [polygon], True, (0, 210, 240), 2)
                        x, y, w, h = view.chair_region
                        cv2.rectangle(preview, (x, y), (x+w, y+h), (200, 160, 30), 1)
                        label = f"{seat} {observations[seat].table}"
                        if single_camera:
                            status, state = results.get(seat, ("waiting", None))
                            person = "" if state is None else (" person" if state[0] else " no person")
                            label = f"Seat {seat}:{person} ({status})"
                        cv2.putText(preview, label, tuple(polygon[0]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 240), 2)
                show_camera_window(title, packet.camera_id, preview, windows)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
            processed += 1
            # Exclude model startup and the first camera frames from throughput statistics.
            if processed == 10:
                measured_start = time.perf_counter()
            elif processed > 10:
                measured += 1
                predict_ms += detected["processing_time_ms"]
                if args.profile and measured % 100 == 0:
                    elapsed = time.perf_counter() - measured_start
                    print(f"Pipeline: {measured / elapsed:.2f} FPS | "
                          f"YOLO mean: {predict_ms / measured:.2f} ms", flush=True)
            if args.max_frames is not None and processed >= args.max_frames:
                break
        if args.profile and measured:
            elapsed = time.perf_counter() - measured_start
            print(f"Pipeline final: {measured / elapsed:.2f} FPS | "
                  f"YOLO mean: {predict_ms / measured:.2f} ms | frames={measured}", flush=True)


def demo(args, app, log):
    """Exercise the real image comparison, fusion and optional API using two synthetic views."""
    serials = ["demo-front", "demo-rear"]
    fusion = SeatFusion(serials)
    reference = np.full((150, 240, 3), 130, np.uint8)
    corners = [[[15, 62], [220, 51], [207, 129], [28, 133]],
               [[218, 123], [25, 134], [37, 58], [202, 54]]]
    views = [SeatView(reference, quad, (70, 0, 100, 50)) for quad in corners]
    spot = np.float32([[[71, 42], [90, 42], [90, 56], [71, 56]]])
    polygons = [cv2.perspectiveTransform(spot, cv2.getPerspectiveTransform(PATCH_CORNERS, view.corners))
                .round().astype(np.int32)[0] for view in views]
    phases = [("빈자리", False, (False, False), 25),
              ("뒤 카메라에만 사람", True, (False, False), 13),
              ("앞 상판에만 변화", False, (True, False), 13),
              ("두 상판 같은 위치에 소지품", False, (True, True), 16),
              ("두 시점 모두 비워짐", False, (False, False), 25)]
    last, step = {}, 0
    for name, person, objects, samples in phases:
        print(f"[모의 영상] {name}", flush=True)
        for _ in range(samples):
            stamp = time.monotonic() if app else step * 0.25
            for i, serial in enumerate(serials):
                frame = reference.copy()
                if objects[i]:
                    cv2.fillConvexPoly(frame, polygons[i], (20, 40, 190))
                detections = []
                if person and i == 1:
                    detections.append({"class_name": "person", "bbox": [85, 2, 145, 46]})
                observations = observe_view(frame, {args.seat: views[i]}, detections)
                results = fusion.update(serial, stamp, observations, stamp)
                record_observation(log, serial, stamp, observations, results)
                report(results, last, app, stamp, fusion.absence_since)
            step += 1
            if app:
                time.sleep(0.25)
    if app and app.delivered.get(args.seat) != (False, False):
        raise ValueError("Final demo observation did not reach SeatSense.")


def seat_number(text):
    value = int(text)
    if not 1 <= value <= 288:
        raise argparse.ArgumentTypeError("Seat number must be in 1..288.")
    return value


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    setup = modes.add_parser("register-seats", aliases=["calibrate"],
                             help="Capture empty reference images and register each seat's regions")
    setup.set_defaults(mode="register-seats")
    setup.add_argument("file", type=Path)
    setup.add_argument("--serials", nargs="+", required=True, help="One or two RealSense serials")
    setup.add_argument("--seats", nargs="+", type=seat_number, required=True)
    setup.add_argument("--stereo", type=Path, help="Stereo calibration JSON for ROI projection or epipolar checks")
    setup.add_argument("--auto-project", action="store_true",
                       help="Select ROIs only in the first camera; project table and estimate chair ROI in the second")
    setup.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    capture = modes.add_parser("live", help="Observe registered seats using RGB frames")
    capture.add_argument("file", type=Path)
    capture.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    capture.add_argument("--no-display", action="store_true")
    capture.add_argument("--max-frames", type=positive_int, help="Stop after this many frames")
    capture.add_argument("--profile", action="store_true", help="Report pipeline FPS after 10 startup frames")
    simulation = modes.add_parser("demo", help="Run a synthetic two-view sequence without hardware")
    simulation.add_argument("--seat", type=seat_number, default=1)
    for command in (capture, simulation):
        command.add_argument("--app-url", help="SeatSense base URL; omit to print observations locally")
        command.add_argument("--jsonl", type=Path, help="Write camera evidence and seat decisions to a new file")
    args = parser.parse_args()
    log = None
    try:
        if args.mode == "register-seats":
            calibrate(args)
        else:
            app = SeatApp(args.app_url) if args.app_url else None
            if args.jsonl:
                args.jsonl.parent.mkdir(parents=True, exist_ok=True)
                log = args.jsonl.open("x", encoding="utf-8")
            if args.mode == "demo":
                demo(args, app, log)
            else:
                live(args, app, log)
    except (DetectorDependencyError, InputSourceError, OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if log is not None:
            log.close()
        if args.mode == "register-seats" or (args.mode == "live" and not args.no_display):
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

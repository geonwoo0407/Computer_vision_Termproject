"""Record RealSense RGB or RGB-D, register seats, and track objects offline."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import count
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from camera import CameraIntrinsics, InputSourceError, RealSenseSource, VideoSource, list_realsense_devices
from detector import DetectorDependencyError, VisionDetector
from main import load_config
from multiview import seat_number, select_table
from seat_roi import SeatROIManager
from person_reid import PersonReID
from recorded_ownership import RecordedOwnership
from recorded_seat_identity import RecordedSeatIdentities


CONFIG = Path(__file__).with_name("config.json")
ENTER = (10, 13)
QUIT = (27, ord("q"), ord("Q"))


def show_window(window, size):
    width, height = size
    scale = min(1.0, 1100 / width, 710 / height)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, round(width * scale), round(height * scale))


def window_key(window, delay=25):
    key = cv2.waitKey(delay) & 255
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return 27  # The window no longer exists on some backends.
    return 27 if visible == 0 else key


def button_text(image, text, origin, color=(245, 245, 245)):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .56, color, 1, cv2.LINE_AA)


def reserve_recording_folder(base_directory):
    for number in count(1):
        directory = (base_directory if number == 1 else
                     base_directory.with_name(f"{base_directory.name}_{number:02d}"))
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory


@contextmanager
def recording_take(base_directory, first_packet, fps, size):
    directory = reserve_recording_folder(base_directory)
    partial = directory / "color.partial.mp4"
    depth_partial = directory / "depth.partial.zip" if first_packet.depth_m is not None else None
    count = 0
    completed = False
    width, height = size
    first_received = first_packet.received_monotonic
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "video": "color.mp4", "frame_log": "frames.jsonl",
        "camera_id": first_packet.camera_id, "serial": first_packet.serial_number,
        "width": width, "height": height, "fps": fps,
        "color_intrinsics": asdict(first_packet.intrinsics) if first_packet.intrinsics else None,
    }
    try:
        with ExitStack() as files:
            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            files.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f"Could not create an MP4 in {directory}.")
            log = files.enter_context((directory / "frames.jsonl").open("x", encoding="utf-8"))
            depth_archive = (files.enter_context(ZipFile(depth_partial, "x", ZIP_DEFLATED, compresslevel=1))
                             if depth_partial else None)

            def write_frame(packet):
                nonlocal count
                if depth_archive is not None:
                    depth = packet.depth_m
                    if depth is None or depth.shape != (height, width):
                        raise InputSourceError("Recording lost its aligned depth stream.")
                    valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
                    mm = np.rint(np.where(valid, depth, 0) * 1000).astype("<u2")
                    depth_archive.writestr(f"{count:08d}.u16", mm.tobytes())
                writer.write(packet.frame)
                elapsed = (packet.received_monotonic - first_received
                           if first_received is not None and packet.received_monotonic is not None else None)
                log.write(json.dumps({"frame_id": count, "video_s": count / fps,
                                      "source_frame_index": packet.frame_index,
                                      "color_timestamp_ms": packet.color_timestamp_ms,
                                      "timestamp_domain": packet.timestamp_domain,
                                      "received_elapsed_s": elapsed}, allow_nan=False) + "\n")
                count += 1
                return count

            yield directory, write_frame
        completed = True
    finally:
        if count:
            output = directory / "color.mp4"
            partial.replace(output)
            metadata.update(frames=count, completed=completed)
            if depth_partial:
                depth_partial.replace(directory / "depth.zip")
                metadata.update(depth_file="depth.zip", depth_encoding="aligned_u16_mm")
            (directory / "recording.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {count} frames to {output}", flush=True)


@contextmanager
def open_recorded_depth(video):
    """Read optional aligned depth by the frame number used in color.mp4."""
    metadata_path = video.parent / "recording.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig")) if metadata_path.is_file() else {}
    if video.name != metadata.get("video") or not metadata.get("depth_file"):
        yield None, None
        return
    if metadata["depth_file"] != "depth.zip" or metadata.get("depth_encoding") != "aligned_u16_mm":
        raise InputSourceError(f"Unsupported recorded depth format: {metadata_path}")
    shape = int(metadata["height"]), int(metadata["width"])
    frame_count = int(metadata["frames"])
    intrinsics = CameraIntrinsics(**metadata["color_intrinsics"]) if metadata.get("color_intrinsics") else None
    try:
        with ZipFile(video.parent / "depth.zip") as archive:
            if len(archive.infolist()) != frame_count:
                raise InputSourceError(f"Depth frame count differs from the recording: {metadata_path}")

            def read(index):
                raw = archive.read(f"{index:08d}.u16")
                if len(raw) != 2 * shape[0] * shape[1]:
                    raise InputSourceError(f"Invalid aligned depth dimensions at RGB frame {index}")
                return np.frombuffer(raw, dtype="<u2").reshape(shape).astype(np.float32) * .001

            yield read, intrinsics
    except (BadZipFile, KeyError) as exc:
        raise InputSourceError(f"Recorded depth is missing or corrupt: {video.parent}") from exc


def record_preview(source, base_directory):
    """Preview and save original frames. The controls are drawn on a separate copy."""
    width, height = source.frame_size
    fps = source.fps
    if min(width, height) < 2 or width % 2 or height % 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Recording requires a valid FPS and even RGB frame dimensions.")
    window = f"SeatSense - RealSense Recorder - {base_directory.name}"
    button = (12, height + 10, 141, height + 45)
    clicked = False

    def on_click(event, x, y, _flags, _data):
        nonlocal clicked
        x1, y1, x2, y2 = button
        if event == cv2.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
            clicked = True

    show_window(window, (width, height + 55))
    write_frame = None
    frame_count = 0
    ready = "R: record | Q: exit"
    callback_set = False
    with ExitStack() as active_take:
        for packet in source.frames():
            if packet.frame.shape != (height, width, 3) or packet.frame.dtype != np.uint8:
                raise InputSourceError("The color stream stopped matching its recording profile.")
            recording = write_frame is not None
            preview = cv2.copyMakeBorder(packet.frame, 0, 55, 0, 0, cv2.BORDER_CONSTANT,
                                         value=(31, 35, 40))
            x1, y1, x2, y2 = button
            cv2.rectangle(preview, (x1, y1), (x2, y2), (49, 57, 187) if recording else (64, 119, 37), -1)
            button_text(preview, "STOP" if recording else "RECORD", (x1 + 12, y1 + 23))
            status = f"{frame_count} frames | click STOP to save" if recording else ready
            button_text(preview, status, (x2 + 13, y1 + 23))
            cv2.imshow(window, preview)
            if not callback_set:
                cv2.setMouseCallback(window, on_click)
                callback_set = True
            key = window_key(window, 1)
            if key in QUIT:
                break
            if clicked or key in (ord("r"), ord("R")):
                clicked = False
                if recording:
                    active_take.close()
                    write_frame = None
                    ready = f"Saved {directory.name} | RECORD again or Q to exit"
                else:
                    directory, write_frame = active_take.enter_context(
                        recording_take(base_directory, packet, fps, (width, height))
                    )
            if write_frame is not None:
                frame_count = write_frame(packet)


def record(args):
    if not args.directory.name or args.directory.name == "..":
        raise ValueError("Specify a recording folder name, for example output/practice.")
    color_serials = [device.serial_number for device in list_realsense_devices() if device.has_color_sensor]
    if not color_serials:
        raise InputSourceError("No RealSense color camera detected. Connect the camera via USB and retry.")
    if args.serial and args.serial not in color_serials:
        raise InputSourceError(f"RealSense {args.serial} not found. Available: {', '.join(color_serials)}")
    if not args.serial and len(color_serials) != 1:
        raise InputSourceError(f"Use --serial for one of these cameras: {', '.join(color_serials)}")
    config = load_config(args.config)
    width, height, fps = (int(config[f"realsense_{key}"]) for key in ("width", "height", "fps"))
    serial = args.serial or color_serials[0]
    with RealSenseSource(serial=serial, width=width, height=height, fps=fps,
                         include_depth=args.depth) as source:
        record_preview(source, args.directory)


def video_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as video:
        for block in iter(lambda: video.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_reference(path):
    window = "SeatSense - Choose an empty frame"
    with closing_video(path) as video:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        ok, frame = video.read()
        if not ok or count < 1 or not math.isfinite(fps) or fps <= 0:
            raise InputSourceError(f"Could not read the video timeline: {path}")
        show_window(window, (frame.shape[1], frame.shape[0]))
        cv2.imshow(window, frame)
        cv2.createTrackbar("Frame", window, 0, max(1, count - 1), lambda _: None)
        current = 0
        while True:
            index = min(cv2.getTrackbarPos("Frame", window), count - 1)
            if index != current:
                ok = video.set(cv2.CAP_PROP_POS_FRAMES, index)
                if ok:
                    ok, frame = video.read()
                current = index
            if ok:
                preview = frame.copy()
                cv2.rectangle(preview, (0, 0), (preview.shape[1], 32), (31, 35, 40), -1)
                button_text(preview, f"{index / fps:.2f}s | F: use empty frame | Q: exit", (9, 22))
                cv2.imshow(window, preview)
            key = window_key(window)
            if key in QUIT:
                raise KeyboardInterrupt
            if key in (ord("f"), ord("F")) and ok:
                cv2.destroyWindow(window)
                return frame, index


@contextmanager
def closing_video(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise InputSourceError(f"Could not open video: {path}")
        yield video
    finally:
        video.release()


def layout_path(video):
    return video.with_suffix(".seats.json")


def calibrate(args):
    if len(set(args.seats)) != len(args.seats):
        raise ValueError("Use each seat number once.")
    destination = layout_path(args.video)
    if destination.exists():
        raise ValueError(f"A layout already exists: {destination}. Move it aside to recalibrate this clip.")
    digest = video_digest(args.video)
    reference, index = select_reference(args.video)
    height, width = reference.shape[:2]
    window = "SeatSense - Register seat areas"
    show_window(window, (width, height))
    while True:
        preview = reference.copy()
        cv2.imshow(window, preview)
        seats = []
        for seat in args.seats:
            while True:
                points = select_table(window, preview, seat, " area")
                contour = np.int32(points)
                inside = ((contour >= 0) & (contour < [width, height])).all()
                if inside and cv2.isContourConvex(contour) and cv2.contourArea(contour) >= 32:
                    break
                print(f"Seat {seat}: choose four distinct corners in perimeter order.", flush=True)
            seats.append({"seat_id": str(seat), "polygon": points})
            cv2.polylines(preview, [contour], True, (20, 230, 240), 2)
            button_text(preview, str(seat), points[0], (20, 230, 240))
        cv2.rectangle(preview, (0, 0), (width, 32), (31, 35, 40), -1)
        button_text(preview, "Enter: save | R: redo seat areas | Q: exit", (9, 22))
        cv2.imshow(window, preview)
        key = window_key(window)
        while key not in (*ENTER, *QUIT, ord("r"), ord("R")):
            key = window_key(window)
        if key in QUIT:
            raise KeyboardInterrupt
        if key in ENTER:
            break
    data = {"image_size": {"width": width, "height": height}, "calibrated": True, "seats": seats,
            "reference_frame": index, "video_sha256": digest}
    with destination.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
    print(f"Saved seat layout to {destination}", flush=True)


def read_recorded_rois(layout, video, config):
    if not layout.is_file():
        raise ValueError(f"Calibrate this video first: {video}")
    metadata = json.loads(layout.read_text(encoding="utf-8-sig"))
    if metadata.get("video_sha256") != video_digest(video):
        raise ValueError("This layout was made for a different video. Calibrate the current clip.")
    rois = SeatROIManager(str(layout), min_overlap=float(config.get("seat_min_overlap", .05)))
    if not rois.calibrated or not rois.seats:
        raise ValueError("The layout needs at least one calibrated seat.")
    return rois


def seat_return(value):
    seat, separator, raw_time = value.partition("=")
    try:
        stamp = float(raw_time)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use SEAT=SECONDS for a return") from exc
    if not separator or not seat or not math.isfinite(stamp) or stamp < 0:
        raise argparse.ArgumentTypeError("Use SEAT=SECONDS with a nonnegative time")
    return stamp, seat


def seat_session(rois, returns, encoder=None):
    valid_seats = {seat["seat_id"] for seat in rois.seats} if rois else set()
    if any(seat not in valid_seats for _, seat in returns):
        raise ValueError("Seat return refers to a seat missing from the recording layout")
    return RecordedSeatIdentities(rois, returns, encoder=encoder) if rois else None


def track(args):
    config = load_config(args.config)
    rois = read_recorded_rois(layout_path(args.video), args.video, config)
    encoder = PersonReID()
    seats = seat_session(rois, args.seat_return, encoder)
    ownership = RecordedOwnership(encoder=encoder)
    destination = args.jsonl or args.video.with_suffix(".tracks.jsonl")
    if destination.exists():
        raise ValueError(f"Choose a new tracking log with --jsonl: {destination}")
    window = "SeatSense - Recorded YOLO Tracking"
    count = 0
    with VideoSource(str(args.video)) as video, open_recorded_depth(args.video) as (read_depth, intrinsics):
        detector = VisionDetector(model_path=args.model or config.get("model", "yolo11n.pt"),
                                  confidence=float(config.get("tracking_confidence", .1)),
                                  image_size=int(config.get("image_size", 640)),
                                  device=config.get("device", "cpu"), target_classes=config.get("target_classes"),
                                  tracker="botsort.yaml", compiled_nms=config.get("compiled_nms", False))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8", buffering=1) as output:
            for packet in video.frames():
                size = packet.frame.shape[1], packet.frame.shape[0]
                if size != (rois.reference_width, rois.reference_height):
                    raise ValueError("Video frame size differs from the saved seat layout.")
                depth = read_depth(packet.frame_index) if read_depth else None
                result = detector.process_frame(packet.frame, packet.camera_id, packet.timestamp, depth, intrinsics,
                                                frame_id=packet.frame_index)
                result["seat_observations"] = rois.add_candidates(result["detections"], size)
                seats.update(result, packet.frame)
                ownership.link_owners(result, packet.frame, rois)
                output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
                if not args.no_display:
                    if count == 1:
                        show_window(window, size)
                    cv2.imshow(window, detector.draw_detections(seats.draw(packet.frame.copy(), result), result))
                    if window_key(window, 1) in QUIT:
                        break
                if count == args.max_frames:
                    break
    print(f"Wrote {count} tracking frames to {destination}", flush=True)


def review(args):
    config = load_config(args.config)
    layout = args.seat_rois or layout_path(args.video)
    rois = read_recorded_rois(layout, args.video, config) if args.seat_rois or layout.is_file() else None
    encoder = PersonReID()
    seats = seat_session(rois, args.seat_return, encoder)
    classes = config.get("target_classes")
    if not args.include_chairs:
        classes = [name for name in (classes or ("person", "backpack", "handbag", "suitcase",
                                                "laptop", "cell phone", "book")) if name != "chair"]
    tracker = Path(__file__).with_name("review_botsort.yaml")
    destination = args.output
    if destination.exists():
        raise ValueError(f"Choose a new review video path: {destination}")
    temporary = destination.with_name(f"{destination.stem}.partial.mp4")
    if temporary.exists():
        raise ValueError(f"Choose a new review video path: {temporary}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    ownership = RecordedOwnership(encoder=encoder)
    owner_pairs = set()
    track_ids = set()
    seat_owners = {}
    with VideoSource(str(args.video)) as video, open_recorded_depth(args.video) as (read_depth, intrinsics):
        if rois and video.frame_size != (rois.reference_width, rois.reference_height):
            raise ValueError("Video frame size differs from the saved seat layout.")
        detector = VisionDetector(model_path=args.model or config.get("model", "yolo11n.pt"),
                                  confidence=0.12, image_size=int(config.get("image_size", 640)),
                                  device=args.device or config.get("device", "cpu"),
                                  target_classes=classes, tracker=str(tracker),
                                  compiled_nms=config.get("compiled_nms", False))
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                 video.fps, video.frame_size)
        if not writer.isOpened():
            raise ValueError(f"Could not open the review video writer: {temporary}")
        frames = 0
        try:
            for packet in video.frames():
                depth = read_depth(frames) if read_depth else None
                result = detector.process_frame(packet.frame, args.video.parent.name,
                                                frames / video.fps, depth, intrinsics, frame_id=frames)
                encoder.begin(packet.frame)
                ownership.filter_tracks(result)
                if seats:
                    seats.update(result, packet.frame)
                ownership.link_owners(result, packet.frame, rois)
                for item in result["detections"]:
                    key, owner = item["track_id"], item["owner_id"]
                    track_ids.add(key)
                    if item.get("seat_id") and owner:
                        seat_owners.setdefault(item["seat_id"], set()).add(owner)
                    if owner is not None and item["class_name"] != "person":
                        pair = (owner, item["entity_id"])
                        if pair not in owner_pairs:
                            print(f"At {frames/video.fps:.1f}s: person {owner} and "
                                  f"{item['class_name']} {key} share Owner {owner}", flush=True)
                            owner_pairs.add(pair)
                preview = seats.draw(packet.frame.copy(), result) if seats else packet.frame
                writer.write(detector.draw_detections(preview, result))
                frames += 1
                if frames % 600 == 0:
                    print(f"{args.video.parent.name}: processed {frames} frames", flush=True)
        finally:
            writer.release()
    if not frames:
        raise ValueError(f"No frames to review in {args.video}")
    with closing_video(temporary) as check:
        if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != frames or not check.read()[0]:
            raise ValueError(f"Could not verify the saved review: {temporary}")
    temporary.rename(destination)
    if seats:
        for seat, track, stamp in seats.assignments:
            print(f"At {stamp:.1f}s: Track {track} assigned S{seat}")
        for seat, owners in sorted(seat_owners.items()):
            print(f"Seat {seat}: Owner {', '.join(sorted(owners))}")
        for seat, previous, current, stamp in seats.rebindings:
            print(f"At {stamp:.1f}s: S{seat} kept across Track {previous} -> {current}")
    print(f"Wrote {destination}: {frames} frames, {len(track_ids)} IDs, {len(owner_pairs)} owner links", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    capture = modes.add_parser("record", help="Open a RealSense preview with RECORD and STOP")
    capture.add_argument("directory", type=Path, help="Base folder name; later takes get numbered automatically")
    capture.add_argument("--serial", help="RealSense serial number, required when several are connected")
    capture.add_argument("--depth", action="store_true", help="Save aligned depth alongside RGB for offline ownership")
    capture.add_argument("--config", type=Path, default=CONFIG)
    setup = modes.add_parser("calibrate", help="Register seat areas on a saved video")
    setup.add_argument("video", type=Path)
    setup.add_argument("--seats", nargs="+", type=seat_number, required=True)
    replay = modes.add_parser("track", help="Replay a calibrated video with YOLO tracking and seat overlays")
    replay.add_argument("video", type=Path)
    replay.add_argument("--config", type=Path, default=CONFIG)
    replay.add_argument("--model", help="YOLO detection weights")
    replay.add_argument("--jsonl", type=Path, help="New tracking log path")
    replay.add_argument("--no-display", action="store_true")
    replay.add_argument("--max-frames", type=int)
    ownership = modes.add_parser("review", help="Save a video with Track and Owner IDs")
    ownership.add_argument("video", type=Path)
    ownership.add_argument("--output", type=Path, required=True, help="New overlay MP4 path")
    ownership.add_argument("--config", type=Path, default=CONFIG)
    ownership.add_argument("--model", help="YOLO model path")
    ownership.add_argument("--device", help="Override inference device")
    ownership.add_argument("--seat-rois", type=Path, help="Seat layout registered for this recording")
    ownership.add_argument("--include-chairs", action="store_true", help="Show consistently detected chairs")
    for command in (replay, ownership):
        command.add_argument("--seat-return", type=seat_return, action="append", default=[],
                             metavar="SEAT=SECONDS", help="Return a seat at a known time in the recording")
    args = parser.parse_args(argv)
    if args.command == "track" and args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    try:
        {"record": record, "calibrate": calibrate, "track": track, "review": review}[args.command](args)
    except (DetectorDependencyError, InputSourceError, OSError, ValueError, KeyError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Record a RealSense color clip, register its seats, and track objects offline."""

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

import cv2
import numpy as np

from camera import InputSourceError, RealSenseSource, VideoSource, list_realsense_devices
from detector import DetectorDependencyError, VisionDetector
from main import load_config
from multiview import seat_number, select_table
from seat_roi import SeatROIManager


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

            def write_frame(packet):
                nonlocal count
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
            (directory / "recording.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {count} frames to {output}", flush=True)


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
    with RealSenseSource(serial=serial, width=width, height=height, fps=fps, include_depth=False) as source:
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


def track(args):
    layout = layout_path(args.video)
    if not layout.is_file():
        raise ValueError(f"Calibrate this video first: {args.video}")
    metadata = json.loads(layout.read_text(encoding="utf-8"))
    if metadata.get("video_sha256") != video_digest(args.video):
        raise ValueError("This layout was made for a different video. Calibrate the current clip.")
    config = load_config(args.config)
    rois = SeatROIManager(str(layout), min_overlap=float(config.get("seat_min_overlap", .05)))
    if not rois.calibrated or not rois.seats:
        raise ValueError("The layout needs at least one calibrated seat.")
    destination = args.jsonl or args.video.with_suffix(".tracks.jsonl")
    if destination.exists():
        raise ValueError(f"Choose a new tracking log with --jsonl: {destination}")
    window = "SeatSense - Recorded YOLO Tracking"
    count = 0
    with VideoSource(str(args.video)) as video:
        detector = VisionDetector(model_path=args.model or config.get("model", "yolo11n.pt"),
                                  confidence=float(config.get("tracking_confidence", .1)),
                                  image_size=int(config.get("image_size", 640)),
                                  device=config.get("device", "cpu"), target_classes=config.get("target_classes"),
                                  tracker="botsort.yaml")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8", buffering=1) as output:
            for packet in video.frames():
                size = packet.frame.shape[1], packet.frame.shape[0]
                if size != (rois.reference_width, rois.reference_height):
                    raise ValueError("Video frame size differs from the saved seat layout.")
                result = detector.process_frame(packet.frame, packet.camera_id, packet.timestamp,
                                                frame_id=packet.frame_index)
                result["seat_observations"] = rois.add_candidates(result["detections"], size)
                output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
                if not args.no_display:
                    if count == 1:
                        show_window(window, size)
                    cv2.imshow(window, rois.draw(detector.draw_detections(packet.frame, result)))
                    if window_key(window, 1) in QUIT:
                        break
                if count == args.max_frames:
                    break
    print(f"Wrote {count} tracking frames to {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    capture = modes.add_parser("record", help="Open a RealSense preview with RECORD and STOP")
    capture.add_argument("directory", type=Path, help="Base folder name; later takes get numbered automatically")
    capture.add_argument("--serial", help="RealSense serial number, required when several are connected")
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
    args = parser.parse_args(argv)
    if args.command == "track" and args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    try:
        {"record": record, "calibrate": calibrate, "track": track}[args.command](args)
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

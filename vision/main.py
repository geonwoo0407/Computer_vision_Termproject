"""SeatSense RGB and RealSense RGB-D command-line runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from camera import (
    InputSourceError,
    MultiRealSenseSource,
    RealSenseSource,
    VideoSource,
    list_realsense_devices,
)
from detector import DetectorDependencyError, VisionDetector
from person_reid import PersonReID
from recorded_ownership import MAX_OWNER_DEPTH_GAP_M, RecordedOwnership
from recorded_seat_identity import RecordedSeatIdentities
from run_log import open_run_log
from seat_roi import SeatROIManager, load_view_rois, registered_view_rois, select_view_rois
from stereo_geometry import load_calibration


DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")


def load_config(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as config_file:
            return json.load(config_file)
    except FileNotFoundError as exc:
        raise ValueError(f"Config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON config: {path} ({exc})") from exc


def parse_source(value: str) -> int | str:
    return int(value) if value.isdecimal() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SeatSense detection on RGB video or RealSense RGB-D."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="JSON config path")
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List RealSense devices without loading YOLO",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--camera-only",
        action="store_true",
        help="Test RealSense RGB-D frames without loading YOLO",
    )
    modes.add_argument(
        "--chair-only",
        action="store_true",
        help="Detect the COCO chair class in full RGB frames",
    )
    modes.add_argument("--track-owners", action="store_true",
                       help="Track owners with a 0.30 m depth gate. Share IDs with two camera ROI layouts or --stereo.")
    modes.add_argument("--single-seat", action="store_true",
                       help="Observe one fixed seat using YOLO, an empty RGB reference and timed votes")
    modes.add_argument("--six-seats", action="store_true",
                       help="Observe two rows of three seats in a single fixed RGB view")
    modes.add_argument("--track-people", action="store_true",
                       help="Match person IDs across two RealSense views. Add --stereo to use RGB and common 3D position.")
    parser.add_argument("--grid-layout", type=Path, help="Six-seat ROI file (default: output/seat_grid_3x2.json)")
    parser.add_argument("--app-url", help="SeatSense base URL for confirmed tracking or six-seat observations")
    parser.add_argument("--app-seats", nargs=6, type=int, metavar="SEAT",
                        help="Six app seat numbers in camera slot order (far row first, then near row)")
    parser.add_argument("--desk-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--chair-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--confirm-seconds", type=float, help="Seat vote window (default 5s, minimum 5s)")
    parser.add_argument(
        "--input-type",
        choices=("video", "realsense"),
        help="Input backend (default comes from config.json)",
    )
    parser.add_argument("--source", help="Webcam index (for example 0) or video path")
    serial_group = parser.add_mutually_exclusive_group()
    serial_group.add_argument("--serial", help="RealSense serial number")
    serial_group.add_argument(
        "--serials",
        nargs="+",
        help="Two or more RealSense serials for multi-camera input",
    )
    serial_group.add_argument(
        "--dual-realsense",
        action="store_true",
        help="Use the two connected RealSense RGB-D cameras in serial number order",
    )
    parser.add_argument("--camera-id", help="Camera identifier included in each result")
    parser.add_argument("--stereo", help="Stereo calibration JSON for common camera-1 XYZ in RGB-D output")
    parser.add_argument("--model", help="Ultralytics model name or local weights path")
    parser.add_argument("--confidence", type=float, help="Detection confidence threshold")
    parser.add_argument("--device", help="Inference device: cpu, 0, 1, ...")
    parser.add_argument("--image-size", type=int, help="YOLO inference image size")
    parser.add_argument("--width", type=int, help="RealSense color/depth width")
    parser.add_argument("--height", type=int, help="RealSense color/depth height")
    parser.add_argument("--fps", type=int, help="RealSense stream FPS")
    parser.add_argument(
        "--seat-rois",
        help="Optional seat ROI JSON file",
    )
    parser.add_argument("--registered-seat-map", type=Path, metavar="SEATS.npz",
                        help="Use both camera layouts saved by multiview seat registration for owner tracking")
    parser.add_argument("--camera-seat-rois", action="append", metavar="SERIAL=FILE",
                        help="Use one registered ROI layout per camera with --track-owners")
    parser.add_argument("--setup-seats", nargs="+", type=int, metavar="SEAT",
                        help="Select seat and desk regions in both live views before tracking")
    parser.add_argument("--save-seat-rois", type=Path, metavar="NEW_DIRECTORY",
                        help="Save the layouts selected by --setup-seats for reuse")
    parser.add_argument(
        "--jsonl",
        help="Set the frame log path (default: a new file under output/logs/)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the OpenCV preview window",
    )
    parser.add_argument(
        "--show-raw", action="store_true",
        help="Also show clean RGB windows below the analysis windows (no extra inference)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Stop after this many frames (useful for a smoke test)",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=30,
        help="Ignore this many initial frames in --camera-only statistics",
    )
    return parser


def print_realsense_devices() -> int:
    devices = list_realsense_devices()
    print(f"Found {len(devices)} RealSense device(s).")
    for index, device in enumerate(devices, start=1):
        print(f"\n[{index}] {device.name}")
        print(f"  serial: {device.serial_number}")
        print(f"  firmware: {device.firmware_version}")
        print(f"  usb: {device.usb_type}")
        print(f"  color: {'yes' if device.has_color_sensor else 'no'}")
        print(f"  depth: {'yes' if device.has_depth_sensor else 'no'}")
    return 0


def show_camera_window(
    title_prefix: str,
    camera_id: str,
    frame: np.ndarray,
    window_indices: dict[str, int],
    *,
    row: int | None = None,
) -> None:
    """Show one persistent, side-by-side window per camera."""
    window_name = f"{title_prefix} - {camera_id} - press q to quit"
    if camera_id not in window_indices:
        window_index = len(window_indices)
        window_indices[camera_id] = window_index
        if row is None:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
            height, width = frame.shape[:2]
            cv2.moveWindow(window_name, 30 + window_index * (width + 30), 60)
        else:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(window_name, 600, 450)
            cv2.moveWindow(window_name, 30 + window_index * 630, 50 + row * 500)
    cv2.imshow(window_name, frame)


def run_camera_diagnostics(
    source: RealSenseSource | MultiRealSenseSource,
    max_frames: int | None,
    no_display: bool,
    min_depth_m: float,
    max_depth_m: float,
    warmup_frames: int,
    log=None,
) -> int:
    states: dict[str, dict[str, Any]] = {}
    sources = source.sources if isinstance(source, MultiRealSenseSource) else [source]
    for camera_source in sources:
        assert camera_source.camera_id is not None
        states[camera_source.camera_id] = {
            "source": camera_source,
            "started": None,
            "captured": 0,
            "processed": 0,
            "valid_ratios": [],
            "timestamp_differences": [],
            "non_monotonic_timestamps": 0,
            "previous_timestamp": None,
        }
    window_indices: dict[str, int] = {}

    for packet in source.frames():
        state = states[packet.camera_id]
        if max_frames is not None and state["processed"] >= max_frames:
            if all(item["processed"] >= max_frames for item in states.values()):
                break
            continue
        state["captured"] += 1
        if state["captured"] <= warmup_frames:
            continue
        if state["processed"] == 0:
            state["started"] = time.perf_counter()
        state["processed"] += 1
        valid_ratio = 0.0
        if packet.depth_m is not None:
            valid = (
                np.isfinite(packet.depth_m)
                & (packet.depth_m >= min_depth_m)
                & (packet.depth_m <= max_depth_m)
            )
            valid_ratio = float(np.count_nonzero(valid) / valid.size)
            state["valid_ratios"].append(valid_ratio)
        if log is not None:
            print(json.dumps({"mode": "camera_only", "camera_id": packet.camera_id,
                              "serial_number": packet.serial_number, "frame_id": packet.frame_index,
                              "timestamp": packet.timestamp, "color_timestamp_ms": packet.color_timestamp_ms,
                              "depth_timestamp_ms": packet.depth_timestamp_ms,
                              "valid_depth_ratio": valid_ratio if packet.depth_m is not None else None}),
                  file=log, flush=True)

        if (
            packet.color_timestamp_ms is not None
            and packet.depth_timestamp_ms is not None
        ):
            state["timestamp_differences"].append(
                abs(packet.color_timestamp_ms - packet.depth_timestamp_ms)
            )
        if (
            state["previous_timestamp"] is not None
            and packet.timestamp <= state["previous_timestamp"]
        ):
            state["non_monotonic_timestamps"] += 1
        state["previous_timestamp"] = packet.timestamp

        if not no_display:
            preview = packet.frame.copy()
            status = (
                f"{packet.camera_id} | frame {packet.frame_index} | "
                f"valid depth {valid_ratio:.1%}"
            )
            cv2.putText(
                preview,
                status,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            show_camera_window(
                "SeatSense Camera Test",
                packet.camera_id,
                preview,
                window_indices,
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if max_frames is not None and all(
            item["processed"] >= max_frames for item in states.values()
        ):
            break

    ended = time.perf_counter()
    print("\nCamera diagnostic summary")
    for camera_id, state in states.items():
        camera_source = state["source"]
        started = state["started"] or ended
        elapsed = max(ended - started, 1e-9)
        valid_ratios = state["valid_ratios"]
        timestamp_differences = state["timestamp_differences"]
        print(f"\n[{camera_id}]")
        print(f"  serial: {camera_source.serial}")
        print(f"  usb: {camera_source.usb_type}")
        print(f"  warmup_frames: {min(state['captured'], warmup_frames)}")
        print(f"  measured_frames: {state['processed']}")
        print(f"  total_frames_received: {state['captured']}")
        print(f"  missing_color_frames: {camera_source.missing_color_frames}")
        print(f"  missing_depth_frames: {camera_source.missing_depth_frames}")
        print(f"  timeouts: {camera_source.timeouts}")
        print(f"  measured_camera_fps: {state['processed'] / elapsed:.2f}")
        print(
            "  average_valid_depth_ratio: "
            f"{(sum(valid_ratios) / len(valid_ratios) if valid_ratios else 0.0):.4f}"
        )
        print(
            "  average_color_depth_timestamp_difference_ms: "
            f"{(sum(timestamp_differences) / len(timestamp_differences) if timestamp_differences else 0.0):.3f}"
        )
        print(
            "  non_monotonic_timestamps: "
            f"{state['non_monotonic_timestamps']}"
        )
        if isinstance(source, MultiRealSenseSource):
            print(f"  queue_dropped_frames: {source.dropped_frames[camera_id]}")
    return 0


def run(args: argparse.Namespace) -> int:
    if args.list_cameras:
        return print_realsense_devices()

    config = load_config(args.config)
    seat_mode = args.single_seat or args.six_seats
    if args.app_seats and not (args.six_seats and args.app_url):
        raise ValueError("--app-seats requires --six-seats with an app URL.")
    if seat_mode:
        if args.serials or args.dual_realsense or args.stereo or args.seat_rois:
            raise ValueError("Seat preview takes one RGB source and its own desk/chair ROIs.")
        if args.confirm_seconds is not None and not (np.isfinite(args.confirm_seconds) and args.confirm_seconds >= 5):
            raise ValueError("--confirm-seconds must be finite and at least 5.")
    elif args.confirm_seconds is not None:
        raise ValueError("--confirm-seconds requires --single-seat or --six-seats.")
    if args.single_seat:
        from single_seat import draw_status, prepare_single_seat
        if bool(args.desk_roi) != bool(args.chair_roi) or (args.no_display and not args.desk_roi):
            raise ValueError("Provide both --desk-roi and --chair-roi for preset or headless operation.")
    elif args.desk_roi or args.chair_roi:
        raise ValueError("--desk-roi and --chair-roi require --single-seat.")
    if args.six_seats:
        from seat_grid import DEFAULT_LAYOUT, draw_grid, prepare_grid
        layout = args.grid_layout or DEFAULT_LAYOUT
        if args.jsonl and layout.resolve() == Path(args.jsonl).resolve():
            raise ValueError("--jsonl and --grid-layout must be different files.")
    elif args.grid_layout:
        raise ValueError("--grid-layout requires --six-seats.")
    input_type = args.input_type or ("realsense" if args.dual_realsense else config.get("input_type", "video"))
    if args.registered_seat_map and (args.camera_seat_rois or args.setup_seats):
        raise ValueError("Select one ROI source: registered map, per-camera JSON, or interactive setup.")
    dual_layout = args.camera_seat_rois or args.setup_seats or args.registered_seat_map
    shared_owners = args.track_owners and (args.serials is not None or args.dual_realsense or args.stereo or dual_layout)
    inference_device = args.device or config.get("device", "cpu")
    # Dual inference on Jetson's CPU can leave over a second between views of one camera.
    slow_dual_tracking = shared_owners and inference_device == "cpu"
    sample_gap_s = 2.0 if slow_dual_tracking else 0.
    publish_tracks = bool(args.app_url and args.track_owners and dual_layout)
    if args.app_url and not (args.six_seats or publish_tracks):
        raise ValueError("--app-url requires --six-seats or --track-owners with two registered camera layouts.")
    if args.track_owners and input_type != "realsense":
        raise ValueError("--track-owners requires RealSense RGB-D input.")
    if dual_layout and (not args.track_owners or args.seat_rois or args.serial):
        raise ValueError("Two-camera ROI options require --track-owners. Select the cameras with --serials.")
    if args.setup_seats and (args.camera_seat_rois or args.no_display
                            or min(args.setup_seats) < 1 or len(set(args.setup_seats)) != len(args.setup_seats)):
        raise ValueError("--setup-seats needs a preview and distinct positive seat numbers.")
    if publish_tracks and args.setup_seats:
        from tracked_seats import validate_app_seats

        validate_app_seats(args.setup_seats)
    if args.save_seat_rois and (not args.setup_seats or args.save_seat_rois.exists()):
        raise ValueError("--save-seat-rois requires --setup-seats and a new directory.")
    if shared_owners and not (args.stereo or dual_layout):
        raise ValueError("Two-camera ownership needs --setup-seats, --camera-seat-rois, or a measured --stereo file.")
    source = parse_source(args.source or str(config.get("source", "0")))
    serial = args.serial or (None if seat_mode else config.get("realsense_serial"))
    camera_id = args.camera_id or config.get("camera_id")
    try:
        stereo = load_calibration(args.stereo) if args.stereo else None
    except FileNotFoundError as exc:
        raise ValueError(f"Stereo calibration file not found: {args.stereo}") from exc
    serials = args.serials
    dual_devices = []
    if args.dual_realsense:
        if input_type != "realsense":
            raise ValueError("--dual-realsense requires RealSense input")
        dual_devices = [
            device for device in list_realsense_devices()
            if device.has_color_sensor and device.has_depth_sensor
        ]
        serials = sorted(device.serial_number for device in dual_devices)
        if len(serials) != 2:
            raise InputSourceError(
                f"Expected two RealSense RGB-D cameras, found {len(serials)}. "
                "Run --list-cameras to check the connection, or use --serials to select a pair."
            )
    people_tracker = shared_ownership = None
    encoder = PersonReID() if args.track_people or args.track_owners else None
    view_rois = {}
    if args.registered_seat_map:
        view_rois = registered_view_rois(args.registered_seat_map, float(config.get("seat_min_overlap", .05)))
        if serials is not None and set(view_rois) != set(serials):
            raise ValueError("Selected cameras differ from the registered seat map.")
        serials = list(view_rois)
    if args.track_people or shared_owners:
        if input_type != "realsense" or args.serial:
            raise ValueError("Cross-camera tracking requires two RealSense cameras. Use --serials to select them.")
        if stereo:
            if serials is not None and (len(serials) != 2 or set(serials) != set(stereo.serials)):
                raise ValueError("--serials must match both cameras in the calibration.")
            serials = list(stereo.serials)
        elif serials is None:
            serials = sorted(device.serial_number for device in list_realsense_devices())
        if shared_owners:
            from shared_ownership import DualOwnership

            if len(serials) != 2 or len(set(serials)) != 2:
                raise ValueError("Select exactly two different RealSense serials.")
            if args.camera_seat_rois:
                view_rois = load_view_rois(args.camera_seat_rois, serials, float(config.get("seat_min_overlap", .05)))
            if not args.setup_seats:
                shared_ownership = DualOwnership(serials, calibration=stereo, layouts=view_rois,
                                                 sample_gap_s=sample_gap_s, show_candidates=True, encoder=encoder)
        else:
            from person_tracking import TwoCameraPeople

            people_tracker = TwoCameraPeople(serials, appearance_only=stereo is None, encoder=encoder)
    if stereo and (input_type != "realsense" or args.chair_only or args.camera_only):
        raise ValueError("--stereo requires RealSense RGB-D object detection.")
    if stereo:
        for requested in serials or ([serial] if serial else []):
            stereo.get_camera_intrinsics(requested)

    if args.camera_only and input_type != "realsense":
        raise ValueError("--camera-only requires --input-type realsense")

    if input_type == "realsense":
        width = args.width or int(config.get("realsense_width", 640))
        height = args.height or int(config.get("realsense_height", 480))
        fps = args.fps or int(config.get("realsense_fps", 30))
        if args.fps is None and fps > 15 and any(
            device.usb_type.startswith("2") for device in dual_devices
        ):
            fps = 15
            print("Using 15 FPS for the dual RealSense USB 2 connection.", flush=True)
        if serials:
            if len(serials) < 2:
                raise ValueError("--serials requires at least two serial numbers")
            depth_options = {}
            if stereo and stereo.metadata.get("depth_offsets_m"):
                depth_options["depth_offsets_m"] = stereo.metadata["depth_offsets_m"]
            input_source = MultiRealSenseSource(
                serials=serials,
                **depth_options,
                width=width,
                height=height,
                fps=fps,
                include_depth=not (args.chair_only or (people_tracker is not None and stereo is None)),
            )
            input_label = f"RealSense serials={','.join(serials)}"
        else:
            input_source = RealSenseSource(
                serial=serial,
                camera_id=camera_id,
                width=width,
                height=height,
                fps=fps,
                include_depth=not (args.chair_only or seat_mode),
            )
            input_label = f"RealSense serial={serial or 'auto'}"
    else:
        input_source = VideoSource(source, camera_id or "camera_1")
        input_label = repr(source)

    seat_roi_path = None if dual_layout else args.seat_rois or config.get("seat_roi_file")
    seat_rois = (
        SeatROIManager(
            seat_roi_path,
            min_overlap=float(config.get("seat_min_overlap", 0.05)),
        )
        if seat_roi_path and not seat_mode
        else None
    )

    ownership = RecordedOwnership(require_depth=True, encoder=encoder) if args.track_owners and not shared_owners else None
    if ownership and seat_rois and (not seat_rois.calibrated or not seat_rois.seats):
        raise ValueError("--track-owners needs calibrated seat ROIs when a layout is supplied")
    seat_ids = RecordedSeatIdentities(seat_rois, encoder=encoder) if ownership and seat_rois else None

    def return_on_click(event, x, y, flags, context):
        if event == cv2.EVENT_RBUTTONUP:
            layout, size = context
            seat_id = layout.seat_at((x, y), size)
            if seat_id is not None:
                returned = shared_ownership.return_seat(seat_id) if shared_ownership else seat_ids.return_seat(seat_id)
                if returned:
                    print(f"Returned seat {seat_id}.", flush=True)

    output_file = None

    processed_frames = 0
    smoothed_pipeline_fps = 0.0
    previous_time = time.perf_counter()
    previous_camera_times: dict[str, float] = {}
    smoothed_camera_fps: dict[str, float] = {}
    window_indices: dict[str, int] = {}
    raw_window_indices: dict[str, int] = {}
    publisher = None
    tracking_publisher = None
    shared_previews = {}
    try:
        if args.app_url and args.six_seats:
            from seat_app import GridPublisher, SeatApp
            app_seats = args.app_seats or config.get("six_seat_app_ids", [])
            publisher = GridPublisher(SeatApp(args.app_url), app_seats)
            print(f"SeatSense {args.app_url}: camera slots 1..6 -> {app_seats}", flush=True)
        elif args.six_seats:
            print("SeatSense app offline: preview only. To sync, set --app-url.", flush=True)
        if publish_tracks:
            from seat_app import SeatApp
            from seat_fusion import MAX_SAMPLE_GAP
            from tracked_seats import TrackedSeatPublisher

            max_age = max(MAX_SAMPLE_GAP, sample_gap_s + .5)
            tracking_app = SeatApp(args.app_url, max_observation_age=max_age)
        with input_source as video:
            if args.registered_seat_map and any(
                    video.frame_size != (layout.reference_width, layout.reference_height)
                    for layout in view_rois.values()):
                raise ValueError("Camera resolution differs from the registered seat map.")
            mode = next((name for name in ("six_seats", "single_seat", "chair_only", "camera_only",
                                           "track_owners", "track_people")
                         if getattr(args, name)), "detections")
            output_file = open_run_log(mode, args.jsonl)
            print(
                f"Input opened: {input_label}, size={video.frame_size}, "
                f"reported_fps={video.fps:.2f}", flush=True
            )
            if args.camera_only:
                depth_config = config.get("depth", {})
                return run_camera_diagnostics(
                    video,
                    args.max_frames,
                    args.no_display,
                    float(depth_config.get("min_depth_m", 0.1)),
                    float(depth_config.get("max_depth_m", 10.0)),
                    args.warmup_frames,
                    log=output_file,
                )

            packets = iter(video.frames())
            if args.setup_seats:
                view_rois = select_view_rois(packets, serials, args.setup_seats,
                                             float(config.get("seat_min_overlap", .05)), args.save_seat_rois)
                shared_ownership = DualOwnership(serials, calibration=stereo, layouts=view_rois,
                                                 sample_gap_s=sample_gap_s, show_candidates=True, encoder=encoder)
                print("ROI setup complete. Loading the detector and opening both tracking windows.", flush=True)
            if publish_tracks:
                tracking_publisher = TrackedSeatPublisher(tracking_app, view_rois, max_age=max_age,
                                                          sample_gap_s=sample_gap_s)
                print(f"SeatSense {args.app_url}: tracking app seats {list(tracking_publisher.seat_ids)}",
                      flush=True)
            classes = config.get("target_classes")
            if args.chair_only:
                classes = ["chair"]
            if people_tracker is not None:
                classes = ["person"]
                print(f"Cross-camera person matching: {people_tracker.mode}", flush=True)
            if seat_mode:
                classes = None
            if args.track_owners:
                print(f"Owner tracking: depth gap <= {MAX_OWNER_DEPTH_GAP_M:.2f} m"
                      + (" | shared by camera ROI" if view_rois and not stereo else
                         " | shared across calibrated views" if shared_owners else "")
                      + (" | right-click a seat to return it" if seat_ids or view_rois else ""), flush=True)
            detector = VisionDetector(
                model_path=args.model or config.get("model", "yolo11n.pt"),
                confidence=(
                    args.confidence
                    if args.confidence is not None
                    else 0.12 if args.track_owners else float(config.get("confidence", 0.35))
                ),
                image_size=args.image_size or (416 if slow_dual_tracking else int(config.get("image_size", 640))),
                device=inference_device,
                target_classes=classes,
                tracker=str(Path(__file__).with_name("review_botsort.yaml")) if ownership else None,
                compiled_nms=config.get("compiled_nms", False),
            )
            if isinstance(video, MultiRealSenseSource):
                video.reset_drop_counts()
            checked_profiles = set()
            seat = None
            if args.single_seat:
                seat = prepare_single_seat(packets, detector, args.desk_roi, args.chair_roi,
                                           args.no_display, args.confirm_seconds or 5.0)
                seat_key, draw_seats = "single_seat", draw_status
            elif args.six_seats:
                seat = prepare_grid(packets, detector, layout, args.no_display, args.confirm_seconds or 5.0)
                seat_key, draw_seats = "seat_grid", draw_grid
            if seat_mode and seat is None:
                return 0
            for packet in packets:
                captured = packet.received_monotonic if packet.received_monotonic is not None else time.monotonic()
                if stereo and packet.serial_number not in checked_profiles:
                    stereo.check_profile(packet.serial_number, packet.intrinsics, video.fps)
                    checked_profiles.add(packet.serial_number)
                result = detector.process_packet(packet)
                if ownership:
                    encoder.begin(packet.frame)
                    ownership.filter_tracks(result)
                    if seat_ids:
                        seat_ids.update(result, packet.frame)
                    ownership.link_owners(result, packet.frame, seat_rois, observation_index=processed_frames)
                if seat is not None:
                    result[seat_key] = seat.observe(packet.frame, result["detections"], packet.timestamp)
                    if publisher is not None:
                        publisher.update(result[seat_key], captured)
                refresh_views = ()
                if shared_ownership is not None:
                    refresh_views = shared_ownership.update(packet.frame, result)
                    if tracking_publisher is not None:
                        tracking_publisher.update(packet.serial_number, captured, video.frame_size, result)
                else:
                    if stereo:
                        from shared_ownership import add_common_positions
                        add_common_positions(stereo, result)
                    if people_tracker is not None:
                        people_tracker.update(packet.frame, result)
                frame_rois = view_rois.get(packet.serial_number, seat_rois)
                if frame_rois is not None:
                    result["seat_rois_calibrated"] = frame_rois.calibrated
                    result["seat_observations"] = frame_rois.add_candidates(
                        result["detections"], video.frame_size, people_only=args.track_owners
                    )
                else:
                    result["seat_rois_calibrated"] = False
                    result["seat_observations"] = []

                now = time.perf_counter()
                instant_pipeline_fps = 1.0 / max(now - previous_time, 1e-9)
                smoothed_pipeline_fps = (
                    instant_pipeline_fps
                    if smoothed_pipeline_fps == 0.0
                    else 0.9 * smoothed_pipeline_fps + 0.1 * instant_pipeline_fps
                )
                previous_time = now

                previous_camera_time = previous_camera_times.get(packet.camera_id)
                if previous_camera_time is None:
                    camera_fps = 0.0
                else:
                    instant_camera_fps = 1.0 / max(
                        now - previous_camera_time,
                        1e-9,
                    )
                    previous_smoothed = smoothed_camera_fps.get(packet.camera_id, 0.0)
                    camera_fps = (
                        instant_camera_fps
                        if previous_smoothed == 0.0
                        else 0.9 * previous_smoothed + 0.1 * instant_camera_fps
                    )
                previous_camera_times[packet.camera_id] = now
                smoothed_camera_fps[packet.camera_id] = camera_fps
                result["fps"] = round(camera_fps, 2)
                result["pipeline_fps"] = round(smoothed_pipeline_fps, 2)
                processed_frames += 1

                print(json.dumps(result, ensure_ascii=False), file=output_file, flush=True)

                if not args.no_display:
                    canvas = seat_ids.draw(packet.frame.copy(), result) if seat_ids else packet.frame
                    if shared_ownership:
                        canvas = shared_ownership.draw_seats(canvas, result)
                    preview = detector.draw_detections(canvas, result, camera_fps)
                    if seat_rois is not None and seat_ids is None:
                        preview = seat_rois.draw(preview)
                    if seat is not None:
                        preview = draw_seats(preview, result[seat_key])
                    new_window = packet.camera_id not in window_indices
                    show_camera_window("SeatSense Vision", packet.camera_id, preview, window_indices,
                                       row=0 if args.show_raw else None)
                    if args.show_raw:
                        show_camera_window("SeatSense Raw", packet.camera_id, packet.frame,
                                           raw_window_indices, row=1)
                    if shared_ownership is not None:
                        shared_previews[packet.serial_number] = packet.frame, result, camera_fps
                        for serial_to_redraw in refresh_views:
                            previous_frame, previous_result, previous_fps = shared_previews[serial_to_redraw]
                            previous_canvas = shared_ownership.draw_seats(previous_frame, previous_result)
                            previous_preview = detector.draw_detections(previous_canvas, previous_result, previous_fps)
                            if seat_rois is not None:
                                previous_preview = seat_rois.draw(previous_preview)
                            show_camera_window("SeatSense Vision", previous_result["camera_id"],
                                               previous_preview, window_indices,
                                               row=0 if args.show_raw else None)
                    window = f"SeatSense Vision - {packet.camera_id} - press q to quit"
                    if (seat_ids or view_rois) and new_window:
                        cv2.setMouseCallback(window, return_on_click, (frame_rois, video.frame_size))
                    if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                        break
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if args.show_raw and cv2.getWindowProperty(
                        f"SeatSense Raw - {packet.camera_id} - press q to quit", cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break

                if args.max_frames is not None and processed_frames >= args.max_frames:
                    break
            if isinstance(video, MultiRealSenseSource):
                print("Multi-camera queue drops:")
                for drop_camera_id, drop_count in video.dropped_frames.items():
                    print(f"  {drop_camera_id}: {drop_count}")
    finally:
        if publisher is not None:
            publisher.close()
        if tracking_publisher is not None:
            tracking_publisher.close()
        if output_file is not None:
            output_file.close()
        if window_indices or (args.camera_only and not args.no_display):
            cv2.destroyAllWindows()

    print(f"Finished normally. Processed {processed_frames} frame(s).")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.warmup_frames < 0:
        parser.error("--warmup-frames must not be negative")
    for name in ("width", "height", "fps", "image_size"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    try:
        return run(args)
    except (DetectorDependencyError, InputSourceError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())


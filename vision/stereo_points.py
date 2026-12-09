"""Estimate camera-2 to camera-1 geometry from manually paired RGB-D points."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from camera import InputSourceError, MultiRealSenseSource, depth_options, list_realsense_devices
from main import DEFAULT_CONFIG_PATH, load_config
from stereo_geometry import StereoCalibration, ideal_pixels, load_calibration, validate_transform

WINDOW = "SeatSense RGB-D points"
SAMPLES = 15
FIT_POINTS = 4
MAX_SKEW_SECONDS = 0.080


def measure_point(depth_frames, intrinsics, uv, max_spread_m=0.03):
    """Use a small aligned-depth patch across a stationary burst, rejecting holes/edges."""
    u, v = np.asarray(uv, dtype=float)
    if not np.isfinite([u, v]).all():
        raise ValueError("Point coordinates must be finite.")
    x, y = int(round(u)), int(round(v))
    depths = np.asarray(depth_frames)
    if depths.ndim != 3 or depths.shape[1:] != (intrinsics.height, intrinsics.width) or len(depths) < 5:
        raise ValueError("Need at least five RGB-aligned depth frames with the saved image size.")
    if not (2 <= x < intrinsics.width-2 and 2 <= y < intrinsics.height-2):
        raise ValueError("Choose a point away from the image border.")
    failures, outer_spread = [], None
    required_frames = int(np.ceil(0.6*len(depths)))
    for radius in (2, 1):
        size = 2*radius+1
        patch = depths[:, y-radius:y+radius+1, x-radius:x+radius+1].reshape(len(depths), -1)
        valid = np.isfinite(patch) & (patch > 0)
        usable = valid.sum(axis=1) >= (size*size//2+1)
        if radius == 1:
            # A smaller fallback must include actual measurements at the clicked pixel.
            center = depths[:, y, x]
            usable &= np.isfinite(center) & (center > 0)
        if usable.sum() < required_frames:
            failures.append(f"{size}x{size}: Too few valid depth samples ({usable.sum()}/{len(depths)} frames)")
            continue
        values = patch[usable][valid[usable]]
        spread = float(np.percentile(values, 90)-np.percentile(values, 10))
        frame_depths = np.array([np.median(row[mask]) for row, mask in zip(patch[usable], valid[usable])])
        temporal_spread = float(np.percentile(frame_depths, 90)-np.percentile(frame_depths, 10))
        if radius == 2:
            outer_spread = spread
        if spread > max_spread_m or temporal_spread > max_spread_m:
            failures.append(f"{size}x{size}: Depth varies too much: spread={spread*1000:.1f} mm, "
                            f"frame drift={temporal_spread*1000:.1f} mm")
            continue
        if radius == 1:
            center_values = center[usable]
            center_spread = float(np.percentile(center_values, 90)-np.percentile(center_values, 10))
            center_offset = float(np.median(np.abs(center_values-frame_depths)))
            if max(center_spread, center_offset) > max_spread_m:
                failures.append(f"3x3: center depth unstable: spread={center_spread*1000:.1f} mm, "
                                f"patch difference={center_offset*1000:.1f} mm")
                continue
        z = float(np.median(frame_depths))
        ideal = ideal_pixels(intrinsics, [[u, v]]).reshape(2)
        ray = np.r_[(ideal-[intrinsics.ppx, intrinsics.ppy])/[intrinsics.fx, intrinsics.fy], 1.]
        return ray*z, dict(depth_m=z, valid_frames=int(usable.sum()),
                           valid_pixels=int(valid[usable].sum()), spread_m=spread,
                           temporal_spread_m=temporal_spread, patch_size=size,
                           outer_spread_m=outer_spread)
    raise ValueError("; ".join(failures) + f" (limit {max_spread_m*1000:g} mm). "
                     "Choose an interior point or C then F to recapture.")


def check_points(points, minimum=3, *, require_spread=True):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < minimum or not np.isfinite(points).all():
        raise ValueError(f"Need at least {minimum} finite XYZ points in each camera.")
    if (points[:, 2] <= 0).any():
        raise ValueError("All measured points must be in front of the camera.")
    distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
    if np.any(distances[np.triu_indices(len(points), 1)] < 0.02):
        raise ValueError("Repeated/too-close points. Space markers at least 2 cm apart.")
    if require_spread:
        singular = np.linalg.svd(points-points.mean(axis=0), compute_uv=False)
        # Estimating a rotation needs two-dimensional spread; evaluating a saved one does not.
        if singular[1]/np.sqrt(len(points)) < 0.04 or singular[1] < 0.05*singular[0]:
            raise ValueError("Spread points across the desk in two directions, not along one line.")
    return points


def point_errors(transform, camera1, camera2):
    moved = np.asarray(camera2) @ transform[:3, :3].T + transform[:3, 3]
    return moved-np.asarray(camera1)


def fit_points(serials, intrinsics, camera1, camera2, fps, scales, max_error_m=0.03):
    a, b = check_points(camera1, FIT_POINTS), check_points(camera2, FIT_POINTS)
    if a.shape != b.shape:
        raise ValueError("Both cameras need the same number of corresponding points.")
    if not np.isfinite(max_error_m) or max_error_m <= 0:
        raise ValueError("The error limit must be positive and finite.")
    center_a, center_b = a.mean(axis=0), b.mean(axis=0)
    # Kabsch: centered row vectors b @ R.T match a. No scale is estimated.
    u, _, vt = np.linalg.svd((b-center_b).T @ (a-center_a))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = center_a-rotation @ center_b
    validate_transform(transform)
    errors = np.linalg.norm(point_errors(transform, a, b), axis=1)
    if errors.max() > max_error_m:
        raise ValueError(f"Fit max error {errors.max()*1000:.1f} mm exceeds {max_error_m*1000:g} mm. "
                         "Check matching marker IDs and depth; no points were silently discarded.")
    metadata = dict(method="manual_rgbd_points", date_utc=datetime.now(timezone.utc).isoformat(),
                    fps=fps, depth_scale_m=scales, point_count=len(a),
                    fit_rmse_m=float(np.sqrt(np.mean(errors**2))), fit_max_error_m=float(errors.max()),
                    fit_errors_m=errors.tolist(), max_error_m=max_error_m,
                    camera_xyz_m={serials[0]: a.tolist(), serials[1]: b.tolist()},
                    independent_validation="required_separate_report")
    return StereoCalibration(tuple(serials), intrinsics, transform, metadata)


def collect_burst(stream, serials, samples=SAMPLES):
    latest, pairs = {}, []
    start = time.monotonic()
    for packet in stream:
        if time.monotonic()-start > 8:
            raise ValueError("Could not collect fresh paired frames in 8 s. Check USB/cameras and retry F.")
        latest[packet.serial_number] = packet
        if not all(s in latest for s in serials):
            continue
        pair = [latest[s] for s in serials]
        stamps = [p.received_monotonic for p in pair]
        now = time.monotonic()
        if max(stamps)-min(stamps) > MAX_SKEW_SECONDS or not 0 <= now-min(stamps) <= .4:
            continue
        if any(p.depth_m is None or p.intrinsics is None for p in pair):
            raise ValueError("RGB-aligned depth and intrinsics are required from both cameras.")
        pairs.append(pair)
        latest.clear()  # A frame may belong to only one paired sample.
        if len(pairs) == samples:
            return pairs
    raise InputSourceError("Camera stream ended during depth capture.")


def select_points(pairs, count, label_start=1):
    """Select left/right alternately so correspondence order is explicit."""
    packets = pairs[len(pairs)//2]
    height, width = packets[0].frame.shape[:2]
    if packets[1].frame.shape != packets[0].frame.shape:
        raise ValueError("Use the same RGB image dimensions for both cameras.")
    points = [[], []]
    depths = [np.stack([pair[side].depth_m for pair in pairs]) for side in (0, 1)]
    message = "Click the center of the SAME marker in each camera."

    def measure(side, uv, index):
        try:
            return measure_point(depths[side], packets[side].intrinsics, uv)
        except ValueError as error:
            raise ValueError(f"Camera {side+1}, marker {label_start+index}: {error}") from error

    def mouse(event, x, y, flags, userdata):
        nonlocal message
        if event != cv2.EVENT_LBUTTONDOWN or not (0 <= y < height and 0 <= x < 2*width):
            return
        side = x//width
        expected = 0 if len(points[0]) == len(points[1]) else 1
        if side == expected and len(points[side]) < count:
            uv = (x-side*width, y)
            try:
                _, stats = measure(side, uv, len(points[side]))
            except ValueError as error:
                message = str(error)
                print(message, flush=True)
                return
            points[side].append(uv)
            message = (f"Camera {side+1}, marker {label_start+len(points[side])-1}: "
                       f"depth {stats['depth_m']:.3f} m, patch {stats['patch_size']}x{stats['patch_size']}, "
                       f"spread {stats['spread_m']*1000:.1f} mm")
            print(message, flush=True)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse)
    try:
        while True:
            display = np.hstack([p.frame.copy() for p in packets])
            for side, selected in enumerate(points):
                for index, (x, y) in enumerate(selected):
                    anchor = (x+side*width, y)
                    cv2.circle(display, anchor, 4, (0, 255, 255), 1)
                    text(display, str(label_start+index), (anchor[0]+5, anchor[1]-5))
            side = 0 if len(points[0]) == len(points[1]) else 1
            instruction = ("Enter: measure points" if len(points[1]) == count else
                           f"Click marker {label_start+len(points[side])} in CAMERA {side+1}")
            text(display, instruction+" | R: reset  C: recapture  Q: quit", (8, 22))
            text(display, message, (8, height-12))
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(20) & 255
            if key in (27, ord('q')):
                raise KeyboardInterrupt
            if key == ord('c'):
                return None
            if key == ord('r'):
                points = [[], []]
                message = "Selection reset. C then F captures NEW depth; Enter uses the same frozen data."
            if key in (10, 13) and len(points[1]) == count:
                try:
                    xyz, stats = [], []
                    for side in (0, 1):
                        measurements = [measure(side, uv, index) for index, uv in enumerate(points[side])]
                        xyz.append(np.array([m[0] for m in measurements]))
                        stats.append([m[1] for m in measurements])
                    return points, xyz, stats
                except ValueError as error:
                    message = str(error)
                    print(message, flush=True)
    finally:
        cv2.setMouseCallback(WINDOW, lambda *args: None)


def text(image, message, at):
    for color, thickness in (((0, 0, 0), 3), ((60, 245, 245), 1)):
        cv2.putText(image, message, at, cv2.FONT_HERSHEY_SIMPLEX, .48, color, thickness, cv2.LINE_AA)


def validation_rows(calibration, xyz, pixels, stats, packets):
    a, b = (check_points(measured, require_spread=False) for measured in xyz)
    if a.shape != b.shape:
        raise ValueError("Both cameras need matching validation points.")
    for serial, measured in zip(calibration.serials, (a, b)):
        fitted = calibration.metadata.get('camera_xyz_m', {}).get(serial)
        if fitted is not None and np.any(np.linalg.norm(measured[:, None]-np.asarray(fitted)[None, :], axis=2) < .02):
            raise ValueError("Use NEW validation markers at least 2 cm from the fit markers.")
    # Keep the saved transform fixed; validation must never refit it.
    differences = point_errors(calibration.cam1_from_cam2, a, b)
    rows = []
    for index, difference in enumerate(differences):
        row = dict(point=index+1, dx_m=difference[0], dy_m=difference[1], dz_m=difference[2],
                   error_mm=float(np.linalg.norm(difference)*1000))
        for side in (0, 1):
            prefix = f"cam{side+1}"
            row.update({f"{prefix}_host_s": packets[side].received_monotonic,
                        f"{prefix}_depth_offset_m": packets[side].depth_offset_m,
                        f"{prefix}_depth_gain": getattr(packets[side], "depth_gain", 1.),
                        f"{prefix}_serial": calibration.serials[side],
                        f"{prefix}_u": pixels[side][index][0], f"{prefix}_v": pixels[side][index][1]})
            row.update({f"{prefix}_{axis}_m": value for axis, value in zip('xyz', xyz[side][index])})
            row.update({f"{prefix}_{key}": value for key, value in stats[side][index].items()})
        rows.append(row)
    return rows


def save_evidence(args, pairs, pixels, xyz, stats, fps, scales):
    """Preserve measurements before fitting so rejected attempts can be diagnosed offline."""
    packets = pairs[len(pairs)//2]
    serials = [p.serial_number for p in packets]
    path = args.file.with_name(f"{args.file.stem}.{args.mode}-{time.time_ns()}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(mode=args.mode, first_marker_label=args.first_label, serials=serials,
                    rgb_intrinsics={p.serial_number: asdict(p.intrinsics) for p in packets},
                    pixels=pixels, depth_statistics=stats, fps=fps, depth_scale_m=scales,
                    depth_offsets_m={p.serial_number: p.depth_offset_m for p in packets},
                    depth_gains={p.serial_number: p.depth_gain for p in packets},
                    host_timestamps=[[p.received_monotonic for p in pair] for pair in pairs])
    arrays = dict(metadata=json.dumps(metadata, allow_nan=False),
                  xyz1=np.asarray(xyz[0]), xyz2=np.asarray(xyz[1]))
    previews = []
    for side, packet in enumerate(packets):
        arrays[f'rgb{side+1}'] = packet.frame
        arrays[f'depth{side+1}'] = np.stack([pair[side].depth_m for pair in pairs])
        preview = packet.frame.copy()
        text(preview, f"Camera {side+1}: {packet.serial_number}", (8, 22))
        for index, uv in enumerate(pixels[side]):
            x, y = map(int, np.rint(uv))
            cv2.circle(preview, (x, y), 5, (0, 255, 255), 1)
            text(preview, str(args.first_label+index), (x+6, y-6))
        previews.append(preview)
    with path.open('xb') as output:
        np.savez_compressed(output, **arrays)
    print(f"Diagnostic capture saved: {path}", flush=True)
    if cv2.imwrite(str(path.with_suffix('.png')), np.hstack(previews)):
        print(f"Selected-point preview: {path.with_suffix('.png')}", flush=True)
    for i in range(len(xyz[0])):
        for j in range(i+1, len(xyz[0])):
            distances = [float(np.linalg.norm(measured[i]-measured[j])*1000) for measured in xyz]
            print(f"Markers {args.first_label+i}-{args.first_label+j}: distances "
                  f"{distances[0]:.1f}/{distances[1]:.1f} mm, difference "
                  f"{abs(distances[0]-distances[1]):.1f} mm", flush=True)
    return path


def run(args):
    config = load_config(args.config)
    checking = args.mode == 'validate'
    calibration = load_calibration(args.file) if checking else None
    if (args.csv.exists() if checking else args.file.exists()):
        raise ValueError("Choose a new output filename; existing results are not overwritten.")
    serials = calibration.serials if checking else tuple(args.serials)
    available = {d.serial_number for d in list_realsense_devices()}
    if len(set(serials)) != 2 or not set(serials).issubset(available):
        raise ValueError(f"Need two distinct connected cameras. Found: {sorted(available)}")
    if args.points < (3 if checking else FIT_POINTS):
        raise ValueError(f"Use at least {FIT_POINTS} fit points or 3 independent validation points.")
    latest, candidate = {}, None
    status = "Keep cameras, desk and markers STILL. F: capture 15 paired depth frames"
    print(f"Camera 1 (common): {serials[0]} | Camera 2: {serials[1]}", flush=True)
    with MultiRealSenseSource(list(serials), width=config['realsense_width'], height=config['realsense_height'],
                             fps=config['realsense_fps'], include_depth=True,
                             **depth_options(config)) as cameras:
        fps = {s.serial: s.fps for s in cameras.sources}
        scales = {s.serial: s.depth_scale_m for s in cameras.sources}
        if checking and calibration.metadata.get('method') == 'manual_rgbd_points':
            saved_offsets = calibration.metadata.get('depth_offsets_m', {})
            saved_gains = calibration.metadata.get('depth_gains', {})
            if any(not np.isclose(s.depth_offset_m, saved_offsets.get(s.serial, 0.0))
                   or not np.isclose(s.depth_gain, saved_gains.get(s.serial, 1.0))
                   for s in cameras.sources):
                raise ValueError("Depth offset changed since the RGB-D point fit. Restore its offsets "
                                 "or capture a new point calibration; do not reuse its transform.")
        stream = cameras.frames()
        checked = set()
        for packet in stream:
            if checking and packet.serial_number not in checked:
                calibration.check_profile(packet.serial_number, packet.intrinsics, fps[packet.serial_number])
                checked.add(packet.serial_number)
            latest[packet.serial_number] = packet
            if not all(s in latest for s in serials):
                continue
            display = np.hstack([latest[s].frame.copy() for s in serials])
            text(display, "CAMERA 1", (8, 22))
            text(display, "CAMERA 2", (display.shape[1]//2+8, 22))
            text(display, status, (8, display.shape[0]-12))
            text(display, "F: capture / retry   S: save fit   Q: quit", (8, 46))
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                return
            if key == ord('s') and candidate is not None and not checking:
                candidate.save(args.file)
                print(f"Saved {args.file}. Independently validate with unused markers before relying on it.", flush=True)
                return
            if key != ord('f'):
                continue
            candidate = None
            try:
                pairs = collect_burst(stream, serials)
                packets = pairs[len(pairs)//2]
                selected = select_points(pairs, args.points, args.first_label)
                if selected is None:
                    status = "Cancelled. F: capture again"
                    continue
                pixels, xyz, stats = selected
                save_evidence(args, pairs, pixels, xyz, stats, fps, scales)
                if checking:
                    rows = validation_rows(calibration, xyz, pixels, stats, packets)
                    args.csv.parent.mkdir(parents=True, exist_ok=True)
                    with args.csv.open('x', encoding='utf-8', newline='') as output:
                        writer = csv.DictWriter(output, fieldnames=rows[0])
                        writer.writeheader()
                        writer.writerows(rows)
                    errors = np.array([row['error_mm'] for row in rows])
                    print(f"INDEPENDENT validation: mean {errors.mean():.1f} mm | max {errors.max():.1f} mm | "
                          f"RMSE {np.sqrt(np.mean(errors**2)):.1f} mm", flush=True)
                    within_limit = errors.max() <= args.max_error_mm
                    print(f"{'WITHIN' if within_limit else 'EXCEEDS'} "
                          f"{args.max_error_mm:g} mm check limit. Report: {args.csv}", flush=True)
                    print("This measures agreement between cameras, not absolute accuracy.", flush=True)
                    return within_limit
                intrinsics = {p.serial_number: p.intrinsics for p in packets}
                candidate = fit_points(serials, intrinsics, *xyz, fps, scales, args.max_error_mm/1000)
                candidate.metadata['depth_gains'] = {s.serial: getattr(s, 'depth_gain', 1.) for s in cameras.sources}
                candidate.metadata['pixels'] = dict(zip(serials, pixels))
                candidate.metadata['depth_statistics'] = dict(zip(serials, stats))
                candidate.metadata['first_marker_label'] = args.first_label
                candidate.metadata['depth_offsets_m'] = {s.serial: s.depth_offset_m for s in cameras.sources}
                status = (f"Fit RMSE {1000*candidate.metadata['fit_rmse_m']:.1f} mm | "
                          f"max {1000*candidate.metadata['fit_max_error_m']:.1f} mm | S: save, then validate")
                print(status, flush=True)
                print(candidate.cam1_from_cam2, flush=True)
            except ValueError as error:
                status = "Validation failed. See terminal; F: retry" if checking else "Capture/fit failed. See terminal; F: retry"
                print(str(error), flush=True)
            finally:
                latest.clear()


def positive_float(value):
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Use a positive finite value.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('capture', 'validate'):
        command = modes.add_parser(mode)
        command.add_argument('file', type=Path)
        command.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
        command.add_argument('--points', type=int, default=FIT_POINTS if mode == 'capture' else 3)
        command.add_argument('--first-label', type=int, default=1 if mode == 'capture' else FIT_POINTS+1)
        command.add_argument('--max-error-mm', type=positive_float, default=30,
                             help='Diagnostic maximum discrepancy, not a guarantee of absolute accuracy (default: 30 mm)')
        if mode == 'capture':
            command.add_argument('--serials', nargs=2, required=True)
        else:
            command.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    try:
        if run(args) is False:
            return 2
    except (InputSourceError, OSError, ValueError, KeyError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

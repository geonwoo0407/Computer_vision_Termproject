"""Fit camera 2 optical depth against camera 1 using a fixed stereo transform."""
import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roi_projection import project_xyz
from stereo_geometry import load_calibration


@dataclass
class Sample:
    capture: tuple
    reference: np.ndarray       # uncorrected camera 1 XYZ in its own optical frame
    ray: np.ndarray             # camera 2 ray rotated into camera 1, before translation
    z: float                    # uncorrected optical depth in camera 2
    pixel: tuple | None         # observed camera 1 pixel (when saved)


def number(value):
    """Empty and malformed measurement cells are missing observations."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def read_samples(path, cal):
    r, t = cal.cam1_from_cam2[:3, :3], cal.cam1_from_cam2[:3, 3]
    result = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        board = 'cam2_common_z_m' in fields
        stamps = ('host_s_1', 'host_s_2') if board else ('cam1_host_s', 'cam2_host_s')
        required = set(stamps)
        for j in (1, 2):
            prefix = f'cam{j}_common_' if board else f'cam{j}_'
            required.update(prefix + axis + '_m' for axis in 'xyz')
            if board:
                required.add(f'depth_m_{j}')
        if not required <= fields:
            raise ValueError(f'{path}: need a per-point stereo_board or stereo_points validation CSV.')
        total = 0
        for row in reader:
            total += 1
            if row.get('valid', 'true').lower() in ('false', '0'):
                continue
            points, raw = [], []
            for j, serial in enumerate(cal.serials, 1):
                prefix = f'cam{j}_'
                if board:
                    p = np.array([number(row[prefix+'common_'+axis+'_m']) for axis in 'xyz'])
                    z = number(row[f'depth_m_{j}'])
                    gain = number(row.get(f'depth_gain_{j}', 1))
                    offset = number(row.get(f'depth_offset_m_{j}', 0))
                    observed_serial = row.get(f'serial_{j}', serial)
                    if j == 2:
                        p = (p - t) @ r
                else:
                    p = np.array([number(row[prefix+axis+'_m']) for axis in 'xyz'])
                    z = p[2]
                    gain = number(row.get(prefix+'depth_gain', 1))
                    offset = number(row.get(prefix+'depth_offset_m', 0))
                    observed_serial = row.get(prefix+'serial', serial)
                if observed_serial != serial:
                    raise ValueError(f'{path}: camera serial/order differs from calibration.')
                if gain <= 0 or not np.isfinite([gain, offset]).all():
                    raise ValueError(f'{path}: invalid recorded depth coefficients.')
                sensor = (z - offset) / gain
                sensor_key = f'sensor_depth_m_{j}'
                if board and sensor_key in fields:
                    recorded = number(row[sensor_key])
                    if not np.isfinite(recorded) or recorded <= 0:
                        break
                    if abs(recorded - sensor) > .001:
                        raise ValueError(f'{path}: raw and corrected optical Z disagree at row {reader.line_num}.')
                    sensor = recorded
                if not np.isfinite(p).all() or not np.isfinite(sensor) or min(sensor, z) <= 0:
                    break
                if abs(p[2] - z) > .001:
                    raise ValueError(f'{path}: common XYZ and optical Z disagree; check stereo.json.')
                points.append(p * (sensor / z))
                raw.append(sensor)
            capture = tuple(number(row[k]) for k in stamps)
            if len(points) != 2 or not np.isfinite(capture).all():
                continue
            u, v = ('u_1', 'v_1') if board else ('cam1_u', 'cam1_v')
            pixel = (number(row[u]), number(row[v])) if u in fields and v in fields else None
            result.append(Sample(capture, points[0], r @ (points[1] / raw[1]), raw[1], pixel))
    return result, total


def split_poses(samples):
    groups = defaultdict(list)
    for s in samples:
        groups[s.capture].append(s.z)
    if len(groups) < 4:
        raise ValueError('Need at least four capture poses to split, or supply independent --test CSVs.')
    ordered = sorted(groups, key=lambda g: np.median(groups[g]))
    holdout = set(ordered[1::3])
    return [s for s in samples if s.capture not in holdout], [s for s in samples if s.capture in holdout]


def fit_depth(samples, translation, min_span):
    z = np.array([s.z for s in samples])
    rays = np.array([s.ray for s in samples])
    target = np.array([s.reference for s in samples]) - translation
    def check_coverage(mask):
        groups = defaultdict(list)
        for s, use in zip(samples, mask):
            if use:
                groups[s.capture].append(s.z)
        if mask.sum() < 3 or len(groups) < 2 or np.ptp([np.median(vals) for vals in groups.values()]) < min_span:
            raise ValueError('Insufficient independent camera 2 distances. Capture near and far board poses.')
    check_coverage(np.ones(len(z), dtype=bool))
    # Robust initialization. Project each reference onto the corresponding rotated ray.
    along = np.einsum('ij,ij->i', rays, target) / np.einsum('ij,ij->i', rays, rays)
    rng = np.random.default_rng(0)
    i, j = rng.integers(len(z), size=(2, 8192))
    wide = abs(z[i] - z[j]) >= min_span / 2
    if not wide.any():
        raise ValueError('Too little optical-depth variation to estimate a slope.')
    i, j = i[wide], j[wide]
    a = np.median((along[i] - along[j]) / (z[i] - z[j]))
    b = np.median(along - a * z)
    residual = np.linalg.norm(rays * (a * z + b)[:, None] - target, axis=1)
    median = np.median(residual)
    mad = np.median(abs(residual - median))
    keep = residual <= median + max(.003, 3.5 * 1.4826 * mad)
    check_coverage(keep)
    # Each corresponding point contributes X, Y, and Z rows to the same two unknowns.
    design = np.stack((rays[keep] * z[keep, None], rays[keep]), axis=-1).reshape(-1, 2)
    coeff, _, rank, _ = np.linalg.lstsq(design, target[keep].ravel(), rcond=None)
    if rank != 2 or not np.isfinite(coeff).all() or coeff[0] <= 0 or np.min(coeff[0]*z[keep]+coeff[1]) <= 0:
        raise ValueError('Fit is not a usable positive optical-depth model.')
    return coeff, keep


def metrics(samples, cal, a, b):
    z = np.array([s.z for s in samples])
    xyz2_common = np.array([s.ray for s in samples]) * (a*z+b)[:, None] + cal.cam1_from_cam2[:3, 3]
    errors = (xyz2_common - [s.reference for s in samples]) * 1000
    distance = np.linalg.norm(errors, axis=1)
    bins = np.floor(z * 10).astype(int)
    groups = []
    for k in np.unique(bins):
        values = distance[bins == k]
        groups.append(dict(range_m=[k/10, (k+1)/10], n=len(values), mean_mm=values.mean(),
                           rmse_mm=np.sqrt(np.mean(values**2)),
                           median_mm=np.median(values), p90_mm=np.percentile(values, 90)))
    reprojection = None
    visible = [i for i,s in enumerate(samples) if xyz2_common[i, 2] > .01 and s.reference[2] > .01]
    observed = [i for i in visible if samples[i].pixel is not None and np.isfinite(samples[i].pixel).all()]
    if visible:
        intr = cal.get_camera_intrinsics(cal.serials[0])
        if not np.any(intr.coefficients) or intr.distortion_model.split('.')[-1] == 'brown_conrady':
            cam1 = cal.serials[0]
            indices = observed or visible
            uv, _ = project_xyz(cal, cam1, cam1, xyz2_common[indices])
            if observed:
                reference_uv = np.array([samples[i].pixel for i in observed])
                source = 'observed_cam1_pixel'
            else:
                reference_uv, _ = project_xyz(cal, cam1, cam1, [samples[i].reference for i in visible])
                source = 'reconstructed_from_cam1_xyz'
            delta = uv - reference_uv
            reprojection = dict(n=len(indices), reference=source, rmse_px=np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    return dict(n=len(z), mean_mm=distance.mean(), rmse_mm=np.sqrt(np.mean(distance**2)), max_mm=distance.max(),
                bias_xyz_mm=errors.mean(axis=0).tolist(), rmse_xyz_mm=np.sqrt((errors**2).mean(axis=0)).tolist(),
                by_sensor_z=groups, point_reprojection_cam1=reprojection)


def compare(cal, train_paths, test_paths, min_span=.20, *, baseline_offset_m=None):
    if not np.isfinite(min_span) or min_span <= 0:
        raise ValueError('min-span-m must be positive.')
    if baseline_offset_m is not None and not np.isfinite(baseline_offset_m):
        raise ValueError('baseline-offset-m must be finite.')
    paths = [p.resolve() for p in [*train_paths, *test_paths]]
    if len(set(paths)) != len(paths):
        raise ValueError('A CSV cannot be used twice.')
    counts, train, test = {}, [], []
    for path, dest in [(p, train) for p in train_paths] + [(p, test) for p in test_paths]:
        rows, total = read_samples(path, cal)
        if not rows:
            raise ValueError(f'{path}: no valid paired depths.')
        counts[str(path)] = dict(valid=len(rows), total=total)
        dest.extend(rows)
    if not test_paths:
        train, test = split_poses(train)
    if {s.capture for s in train} & {s.capture for s in test}:
        raise ValueError('Train/test share a capture. Use separate physical poses.')
    (a,b), inlier = fit_depth(train, cal.cam1_from_cam2[:3, 3], min_span)
    modes = {'none': (1., 0.), 'linear': (a, b)}
    if baseline_offset_m is not None:
        modes['constant'] = (1., baseline_offset_m)
    common = [s for s in test if all(gain*s.z+offset > 0 for gain, offset in modes.values())]
    if not common:
        raise ValueError('No positive predicted test depths.')
    models = {cal.serials[1]: {'a': a, 'b': b}}
    return dict(files=counts, training_valid=len(train), training_inliers=int(inlier.sum()),
                training_poses=len({s.capture for s in train}), test_poses=len({s.capture for s in test}),
                training_inlier_z_m=[min(s.z for s, k in zip(train, inlier) if k),
                                     max(s.z for s, k in zip(train, inlier) if k)],
                test_sensor_z_m=[min(s.z for s in test), max(s.z for s in test)],
                test_valid=len(test), test_positive_all_modes=len(common),
                realsense_depth_linear=models, baseline_offset_m=baseline_offset_m,
                validation={mode: metrics(common, cal, gain, offset)
                            for mode, (gain, offset) in modes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stereo', type=Path)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--test', type=Path, nargs='+', default=[])
    parser.add_argument('--min-span-m', type=float, default=.20)
    parser.add_argument('--baseline-offset-m', type=float, help='Compare a historical offset offline.')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--save-config', type=Path, help='Write a new candidate runtime config; never overwrite.')
    args = parser.parse_args()
    try:
        report = compare(load_calibration(args.stereo), args.train, args.test, args.min_span_m,
                         baseline_offset_m=args.baseline_offset_m)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        if args.save_config:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            cfg.pop('realsense_depth_offsets_m', None)
            cfg.update(realsense_depth_mode='linear', realsense_depth_linear=report['realsense_depth_linear'])
            with args.save_config.open('x', encoding='utf-8') as out:
                json.dump(cfg, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write('\n')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

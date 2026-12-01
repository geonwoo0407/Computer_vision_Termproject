"""Project source RGB-D seat regions through a measured stereo transform."""

import cv2
import numpy as np

from stereo_geometry import camera_matrix, ideal_pixels


def pixel_rays(intrinsics, pixels):
    uv = ideal_pixels(intrinsics, pixels).reshape(-1, 2)
    return np.c_[(uv - [intrinsics.ppx, intrinsics.ppy]) /
                 [intrinsics.fx, intrinsics.fy], np.ones(len(uv))]


def project_xyz(calibration, source, target, xyz):
    """Transform source optical XYZ to target pixels, preserving corner order."""
    points = np.asarray(xyz, np.float64)
    calibration.get_camera_intrinsics(source)
    intr = calibration.get_camera_intrinsics(target)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx3 source coordinates.")
    transform = calibration.cam1_from_cam2
    rotation, translation = transform[:3, :3], transform[:3, 3]
    common = points if source == calibration.serials[0] else points @ rotation.T + translation
    local = common if target == calibration.serials[0] else (common - translation) @ rotation
    if (local[:, 2] <= .01).any():
        raise ValueError("Projected ROI lies behind the target camera.")
    model = intr.distortion_model.split('.')[-1]
    coefficients = np.asarray(intr.coefficients)
    if coefficients.any() and model != 'brown_conrady':
        raise ValueError("Automatic ROI projection requires zero distortion or Brown-Conrady RGB intrinsics.")
    uv = cv2.projectPoints(local, np.zeros(3), np.zeros(3), camera_matrix(intr), coefficients)[0]
    return uv.reshape(-1, 2), local


def fit_table_plane(xyz, tolerance_m=.02):
    """Reject foreground/background outliers before fitting the tabletop plane."""
    xyz = np.asarray(xyz, np.float64)
    if len(xyz) < 80 or not np.isfinite(xyz).all():
        raise ValueError("Not enough valid tabletop depth. Clear the desk and recapture.")
    rng = np.random.default_rng(0)
    best = np.zeros(len(xyz), bool)
    for _ in range(120):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        inside = np.abs((xyz-a) @ normal) <= tolerance_m
        if inside.sum() > best.sum():
            best = inside
    if best.mean() < .65:
        raise ValueError("Depth does not form one tabletop plane. Remove objects or select a smaller table ROI.")
    for _ in range(2):
        center = xyz[best].mean(axis=0)
        _, singular, vectors = np.linalg.svd(xyz[best]-center, full_matrices=False)
        if singular[1]/np.sqrt(best.sum()) < .015:
            raise ValueError("Table depth points are too narrow to estimate a plane.")
        normal = vectors[-1]
        distance = float(normal @ center)
        best = np.abs(xyz @ normal-distance) <= tolerance_m
        if best.mean() < .65:
            raise ValueError("Tabletop plane is unstable. Recapture an empty, flat tabletop.")
    error = xyz[best] @ normal-distance
    return normal, distance, dict(plane_inlier_fraction=float(best.mean()),
                                 plane_rmse_m=float(np.sqrt(np.mean(error**2))))


def project_table(calibration, source, target, corners, depth):
    intr = calibration.get_camera_intrinsics(source)
    points = np.asarray(corners, np.float32)
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or not cv2.isContourConvex(points) or cv2.contourArea(points) < 32
            or (points < 0).any() or (points > [intr.width-1, intr.height-1]).any()):
        raise ValueError("Select four tabletop corners in perimeter order.")
    if depth.shape != (intr.height, intr.width):
        raise ValueError("Depth must be aligned to the source RGB profile.")
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 1)
    # Stay inside the tabletop instead of sampling mixed depths at its edges.
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
    valid = mask & np.isfinite(depth) & (depth > .1) & (depth < 10.)
    if mask.sum() < 80 or valid.sum() < .5*mask.sum():
        raise ValueError("Too much missing tabletop depth. Reframe or recapture.")
    y, x = np.where(valid)
    indices = np.linspace(0, len(x)-1, min(len(x), 2000)).astype(int)
    x, y = x[indices], y[indices]
    xyz = pixel_rays(intr, np.c_[x, y]) * depth[y, x, None]
    normal, distance, quality = fit_table_plane(xyz)
    rays = pixel_rays(intr, points)
    denominator = rays @ normal
    if (np.abs(denominator) < 1e-4).any():
        raise ValueError("Table plane is nearly edge-on to the source camera.")
    z = distance/denominator
    if not np.isfinite(z).all() or (z <= .1).any() or (z >= 10.).any():
        raise ValueError("Invalid intersection between tabletop and source rays.")
    source_xyz = rays*z[:, None]
    projected, target_xyz = project_xyz(calibration, source, target, source_xyz)
    target_intr = calibration.get_camera_intrinsics(target)
    if ((projected < 0).any()
            or (projected > [target_intr.width-1, target_intr.height-1]).any()):
        raise ValueError("Table ROI is outside camera 2. Select a region visible in both cameras.")
    if not cv2.isContourConvex(projected.astype(np.float32)) or cv2.contourArea(projected.astype(np.float32)) < 32:
        raise ValueError("Table ROI is too small or edge-on in camera 2.")
    quality.update(source_xyz_m=source_xyz.tolist(), target_xyz_m=target_xyz.tolist(),
                   source_plane_normal=normal.tolist(), source_plane_distance_m=distance)
    return projected.tolist(), quality


def project_chair(calibration, source, target, rectangle, depth):
    """Estimate a target bounding box from a source rectangle's depth interval.

    This is a viewing volume, not a rigid planar correspondence. Operator review
    is required because an empty chair does not measure a future person's body.
    """
    x, y, w, h = map(int, rectangle)
    intr = calibration.get_camera_intrinsics(source)
    if min(x, y) < 0 or min(w, h) < 4 or x+w > intr.width or y+h > intr.height:
        raise ValueError("Select a chair/person rectangle inside camera 1.")
    patch = depth[y:y+h, x:x+w]
    valid = patch[np.isfinite(patch) & (patch > .1) & (patch < 10.)]
    if len(valid) < max(20, .3*patch.size):
        raise ValueError("Too much missing chair depth. Reframe or recapture.")
    near, far = np.percentile(valid, [10, 90])
    corners = [[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1]]
    rays = pixel_rays(intr, corners)
    projected, _ = project_xyz(calibration, source, target, np.vstack([rays*near, rays*far]))
    target_intr = calibration.get_camera_intrinsics(target)
    low, high = np.floor(projected.min(axis=0)), np.ceil(projected.max(axis=0))+1
    clipped_low = np.maximum(low, 0)
    clipped_high = np.minimum(high, [target_intr.width, target_intr.height])
    size = clipped_high-clipped_low
    if (size < 4).any():
        raise ValueError("Chair region is outside camera 2.")
    visible_fraction = float(np.prod(size)/np.prod(high-low))
    if visible_fraction < .5:
        raise ValueError("Most of the projected chair region is outside camera 2. Reframe the source ROI.")
    rectangle = np.r_[clipped_low, size].astype(int).tolist()
    return rectangle, dict(method='source_rectangle_depth_interval', approximate=True,
                           depth_interval_m=[float(near), float(far)],
                           clipped=bool((low != clipped_low).any() or (high != clipped_high).any()))

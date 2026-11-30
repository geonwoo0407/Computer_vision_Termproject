"""Triangulate matched RGB pixels in the first camera's optical frame."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from camera import CameraIntrinsics
from stereo_geometry import camera_matrix, ideal_pixels, validate_transform


@dataclass(frozen=True)
class TriangulatedPoint:
    position: tuple[float, float, float]
    unit: str
    frame: str
    reprojection_px: tuple[float, float]
    parallax_deg: float


class RgbStereoCalibration:
    """Relative pose with one camera separation as the unit of length."""

    def __init__(self, serials, intrinsics, rotation, translation):
        self.serials = tuple(serials)
        if len(self.serials) != 2 or len(set(self.serials)) != 2 or set(self.serials) != set(intrinsics):
            raise ValueError("Expected two distinct cameras with their RGB intrinsics.")
        self.intrinsics = tuple(intrinsics[serial] for serial in self.serials)
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.translation = np.asarray(translation, dtype=np.float64)
        if self.rotation.shape != (3, 3) or self.translation.shape != (3,):
            raise ValueError("Expected a 3x3 rotation and a 3-element translation direction.")
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = self.rotation, self.translation
        validate_transform(transform)
        if not np.isclose(np.linalg.norm(self.translation), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Translation must have unit length.")

        self.matrices = tuple(camera_matrix(intr) for intr in self.intrinsics)
        for intr, matrix in zip(self.intrinsics, self.matrices):
            if (min(intr.width, intr.height, intr.fx, intr.fy) <= 0 or len(intr.coefficients) != 5
                    or not np.isfinite(matrix).all() or not np.isfinite(intr.coefficients).all()):
                raise ValueError("Invalid RGB intrinsics.")
        # X_cam1 = R X_cam2 + t.  Project into camera 2 with the inverse.
        self.projections = (
            self.matrices[0] @ np.column_stack((np.eye(3), np.zeros(3))),
            self.matrices[1] @ np.column_stack((self.rotation.T, -self.rotation.T @ self.translation)),
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_data(data)

    @classmethod
    def from_data(cls, data):
        if data.get("format") != "seatsense_rgb_stereo_relative_v1":
            raise ValueError("Expected a SeatSense relative RGB stereo calibration.")
        intrinsics = {serial: CameraIntrinsics(**intr) for serial, intr in data["rgb_intrinsics"].items()}
        return cls(data["serials"], intrinsics, data["R_2to1"], data["t_2to1_unit_vector"])

    def triangulate(self, cam1_uv, cam2_uv, *, max_reprojection_px=6., min_parallax_deg=2.,
                    baseline_m=None) -> TriangulatedPoint | None:
        """Return a common point or None when the match fails a geometry check.

        Both UVs must mark the same physical point at the same time. Use the
        recorded RGB resolution and original pixel coordinates. A positive
        measured baseline_m converts the result to metres.
        """
        if not np.isfinite(max_reprojection_px) or max_reprojection_px <= 0:
            raise ValueError("The reprojection limit must be positive and finite.")
        if not 0 < min_parallax_deg < 90:
            raise ValueError("The minimum parallax must be between 0 and 90 degrees.")
        if baseline_m is not None and (not np.isfinite(baseline_m) or baseline_m <= 0):
            raise ValueError("The measured camera baseline must be positive and finite.")

        pixels = []
        for pixel, intr in zip((cam1_uv, cam2_uv), self.intrinsics):
            uv = np.asarray(pixel, dtype=np.float64)
            if uv.shape != (2,) or not (0 <= uv[0] < intr.width and 0 <= uv[1] < intr.height):
                return None
            pixels.append(ideal_pixels(intr, uv).reshape(2))
        ray1, ray2 = (np.linalg.solve(k, np.r_[p, 1.]) for k, p in zip(self.matrices, pixels))
        ray2 = self.rotation @ ray2
        cosine = abs(np.dot(ray1, ray2)) / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
        parallax = float(np.degrees(np.arccos(np.clip(cosine, 0., 1.))))
        if parallax < min_parallax_deg:
            return None

        point = cv2.triangulatePoints(*self.projections, *(p.reshape(2, 1) for p in pixels)).ravel()
        if not np.isfinite(point).all() or abs(point[3]) < 1e-12:
            return None
        point /= point[3]
        errors = []
        for projection, pixel in zip(self.projections, pixels):
            projected = projection @ point
            if projected[2] <= 0:
                return None
            errors.append(float(np.linalg.norm(projected[:2] / projected[2] - pixel)))
        if max(errors) > max_reprojection_px:
            return None

        scale = 1. if baseline_m is None else baseline_m
        unit = "camera_baseline" if baseline_m is None else "m"
        return TriangulatedPoint(tuple((point[:3] * scale).tolist()), unit,
                                 f"{self.serials[0]}_color_optical_frame", tuple(errors), parallax)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--cam1", nargs=2, type=float, required=True, metavar=("U", "V"))
    parser.add_argument("--cam2", nargs=2, type=float, required=True, metavar=("U", "V"))
    parser.add_argument("--baseline-m", type=float, help="Measured distance between the RGB camera centres")
    args = parser.parse_args()
    try:
        calibration = RgbStereoCalibration.load(args.calibration)
        result = calibration.triangulate(args.cam1, args.cam2, baseline_m=args.baseline_m)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(result) if result else None, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

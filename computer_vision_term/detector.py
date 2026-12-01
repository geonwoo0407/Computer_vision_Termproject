"""YOLO detector and tracking-module-friendly result serialization."""

from __future__ import annotations

from dataclasses import asdict
import sys
import time
from typing import Any, Iterable

import cv2
import numpy as np

from camera import CameraIntrinsics, FramePacket
from depth import estimate_object_depth

CLASS_COLORS_BGR = {"person": (60, 210, 90), "chair": (245, 170, 70)}


class DetectorDependencyError(RuntimeError):
    """Raised when the optional YOLO runtime is not installed."""


class VisionDetector:
    """Detect objects and optionally keep tracker IDs within one video stream."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.35,
        image_size: int = 640,
        device: str = "cpu",
        target_classes: Iterable[str] | None = None,
        *,
        tracker: str | None = None,
        compiled_nms: bool = False,
    ) -> None:
        try:
            from ultralytics import YOLO
            if compiled_nms:
                # Loading torchvision lets Ultralytics use its compiled NMS implementation.
                import torchvision
        except (ImportError, OSError) as exc:
            raise DetectorDependencyError(
                "Ultralytics YOLO is not available. Install project dependencies "
                "with: python -m pip install -r requirements.txt"
            ) from exc

        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in the range (0, 1]")
        if image_size <= 0:
            raise ValueError("image_size must be positive")

        self.model = YOLO(model_path)
        self.model_path = model_path
        self._reported_backend = False
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.tracker = tracker

        names = self.model.names
        self.class_names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
        requested = set(target_classes or self.class_names.values())
        self.class_ids = [
            class_id
            for class_id, class_name in self.class_names.items()
            if class_name in requested
        ]
        unsupported = requested.difference(self.class_names.values())
        if unsupported:
            unsupported_text = ", ".join(sorted(unsupported))
            raise ValueError(f"Model does not support configured classes: {unsupported_text}")
        self.settings = {
            "model": str(model_path), "confidence_threshold": confidence,
            "image_size": image_size, "device": str(device),
            "classes": "all" if len(self.class_ids) == len(self.class_names) else sorted(requested),
        }

    def process_packet(self, packet: FramePacket) -> dict[str, Any]:
        """Carry the camera's frame identity and clocks through inference."""
        result = self.process_frame(
            packet.frame, packet.camera_id, packet.timestamp, packet.depth_m, packet.intrinsics,
            native_intrinsics=packet.native_intrinsics, serial_number=packet.serial_number,
            frame_id=packet.frame_index, color_timestamp_ms=packet.color_timestamp_ms,
            depth_timestamp_ms=packet.depth_timestamp_ms,
        )
        result["capture_monotonic_s"] = packet.received_monotonic
        result["timestamp_domain"] = packet.timestamp_domain
        return result

    def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        timestamp: float,
        depth_m: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
        *,
        native_intrinsics: object | None = None,
        serial_number: str | None = None,
        frame_id: int | None = None,
        color_timestamp_ms: float | None = None,
        depth_timestamp_ms: float | None = None,
    ) -> dict[str, Any]:
        """Run detection and return JSON-serializable observations."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty BGR image")

        started = time.perf_counter()
        options = dict(
            source=frame,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            classes=self.class_ids,
            verbose=False,
        )
        if self.tracker:
            predictions = self.model.track(**options, persist=True, tracker=self.tracker)
        else:
            predictions = self.model.predict(**options)
        inference_ms = (time.perf_counter() - started) * 1000.0

        if not self._reported_backend:
            runtime = getattr(getattr(self.model, 'predictor', None), 'model', None)
            backend = getattr(runtime, 'backend', runtime)
            print(f"YOLO backend={type(backend).__name__} device={getattr(runtime, 'device', self.device)} "
                  f"input_fp16={getattr(runtime, 'fp16', 'unknown')} model={self.model_path}",
                  file=sys.stderr, flush=True)
            self._reported_backend = True

        detections: list[dict[str, Any]] = []
        boxes = predictions[0].boxes
        if boxes is not None:
            xyxy_values = boxes.xyxy.detach().cpu().numpy()
            confidence_values = boxes.conf.detach().cpu().numpy()
            class_values = boxes.cls.detach().cpu().numpy().astype(int)

            track_ids = boxes.id if self.tracker else None
            if track_ids is not None:
                track_ids = track_ids.detach().cpu().tolist()
            for index, (xyxy, score, class_id) in enumerate(zip(
                xyxy_values, confidence_values, class_values
            )):
                x1, y1, x2, y2 = (int(round(value)) for value in xyxy.tolist())
                object_depth = None
                position_3d = None
                valid_depth_pixels = 0
                if depth_m is not None:
                    object_depth, position_3d, valid_depth_pixels = (
                        estimate_object_depth(
                            depth_m,
                            [x1, y1, x2, y2],
                            intrinsics,
                            native_intrinsics=native_intrinsics,
                        )
                    )
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": self.class_names[int(class_id)],
                        "confidence": round(float(score), 4),
                        "bbox": [x1, y1, x2, y2],
                        "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                        "depth_m": object_depth,
                        "position_3d_m": position_3d,
                        "valid_depth_pixels": valid_depth_pixels,
                        "seat_candidates": [],
                    }
                )
                if self.tracker:
                    detections[-1]["track_id"] = int(track_ids[index]) if track_ids is not None else None

        height, width = frame.shape[:2]
        return {
            "schema_version": "1.0",
            "detector_settings": self.settings.copy(),
            "camera_id": camera_id,
            "serial_number": serial_number,
            "frame_id": frame_id,
            "timestamp": float(timestamp),
            "timestamp_ms": float(timestamp * 1000.0),
            "color_timestamp_ms": color_timestamp_ms,
            "depth_timestamp_ms": depth_timestamp_ms,
            "coordinate_system": f"{camera_id}_color_optical_frame",
            "image_width": width,
            "image_height": height,
            "frame_size": {"width": width, "height": height},
            "depth_available": depth_m is not None,
            "camera_intrinsics": asdict(intrinsics) if intrinsics else None,
            "processing_time_ms": round(inference_ms, 2),
            "detections": detections,
        }

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        result: dict[str, Any],
        fps: float | None = None,
    ) -> np.ndarray:
        """Draw a compact debugging overlay on a copy of the frame."""
        output = frame.copy()
        depth_limit = result.get("owner_depth_threshold_m")
        labels = []
        detections = result["detections"]
        candidates = result.get("track_candidates", ())
        for detection in (*detections, *candidates):
            x1, y1, x2, y2 = detection["bbox"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            color = CLASS_COLORS_BGR.get(class_name, (40, 170, 255))
            track_id = detection.get("track_id")
            if "owner_id" in detection or detection.get("person_id") is not None:
                owner_id = detection.get("owner_id")
                stable_track = detection.get("stable_track_id")
                if stable_track is not None:
                    colors = ((83, 232, 129), (75, 181, 255), (250, 195, 90), (224, 120, 245),
                              (103, 229, 247), (156, 153, 252), (229, 235, 104), (246, 138, 124),
                              (91, 234, 192), (167, 233, 255), (248, 170, 228), (238, 210, 160))
                    color = colors[(stable_track - 1) % len(colors)]
                identity = detection.get("person_id")
                track_label = stable_track if stable_track is not None else "?"
                owner_label = owner_id
                if owner_label is None:
                    owner_label = "checking" if detection.get("seat_identity_pending") else "?"
                label = f"{class_name}  Track:{track_label}  Owner:{owner_label}"
                if identity is not None and "current_seat_id" not in detection:
                    label += f"  Seat:{detection['seat_id']}"
            else:
                label = f"{class_name} {confidence:.2f}"
                if track_id is not None:
                    label += (f" Local:{abs(track_id)}" if "track_candidates" in result
                              else f" ID {track_id}")
            if class_name == "person" and "current_seat_id" in detection:
                label += f"  ROI:{detection['current_seat_id'] or '?'}"
                if detection.get("seat_id") is not None:
                    label += f"  Linked:{detection['seat_id']}"
            if "owner_id" in detection:
                cv2.rectangle(output, (x1, y1), (x2, y2), (24, 24, 24), 5)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            if class_name == "person" and "global_track_id" in detection and not result.get("shared_owner_mode"):
                identity = detection["global_track_id"] or "?"
                label = f"ID:{identity}  {label}"
            if detection.get("depth_m") is not None:
                label += f"  Z:{detection['depth_m']:.2f}m"
            if depth_limit is not None and class_name not in ("person", "chair"):
                gap = (detection.get("owner_depth_gap_m") if detection.get("owner_id") else
                       detection.get("owner_candidate_depth_gap_m"))
                if gap is not None:
                    label += f"  dZ:{gap:.2f}m"
                elif (reference := detection.get("reference_depth_gap_m")) is not None:
                    label += f"  ref dZ:{reference:.2f}m"
                elif detection.get("owner_depth_status") == "owner_not_visible":
                    label += "  dZ:? (owner absent)"
                else:
                    label += "  dZ:?"
            labels.append((label, x1, y1, color))

        occupied = []
        for label, x1, y1, color in labels:
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            label_x = max(0, min(x1, output.shape[1] - text_width - 8))
            label_y = max(y1, text_height + 8)
            if depth_limit is not None:
                label_height = text_height + 8
                hud_height = 38
                first = max(hud_height + label_height, label_y)
                maximum = output.shape[0] - 1
                step = label_height + 2
                options = [*range(first, maximum + 1, step),
                           *range(first - step, hud_height + label_height - 1, -step)]
                right = label_x + text_width + 6
                for y in options:
                    top = y - label_height
                    if all(right < x0 or label_x > x2 or y < y0 or top > y2
                           for x0, y0, x2, y2 in occupied):
                        label_y = y
                        break
                occupied.append((label_x, label_y - label_height, right, label_y))
            cv2.rectangle(
                output,
                (label_x, label_y - text_height - 8),
                (label_x + text_width + 6, label_y),
                color,
                -1,
            )
            cv2.putText(
                output,
                label,
                (label_x + 3, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        status = result["camera_id"]
        if fps is not None:
            status += f" | FPS {fps:.1f}"
        if depth_limit is not None:
            scope = "shared" if result.get("shared_owner_mode") else "local"
            status += f" | dZ limit {depth_limit:.2f}m | {scope}"
        if "track_candidates" in result and not detections and not candidates:
            status += " | no detections"
        if "seat_bindings" in result and depth_limit is None:
            return output
        cv2.putText(
            output,
            status,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output


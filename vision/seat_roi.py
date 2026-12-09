"""Seat ROI loading, object overlap candidates, and observation summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def overlapping_regions(first, second):
    smaller = min(cv2.contourArea(first), cv2.contourArea(second))
    return smaller > 0 and cv2.intersectConvexConvex(first, second)[0] > .60 * smaller


def rectangle_polygon(bounds):
    left, top, right, bottom = bounds
    return np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])


def load_view_rois(entries, serials, min_overlap=.05):
    layouts = {}
    for entry in entries or ():
        serial, separator, path = entry.partition("=")
        if not separator or serial in layouts or serial not in serials or not path:
            raise ValueError("Give one --camera-seat-rois SERIAL=FILE per selected camera.")
        layout = SeatROIManager(path, min_overlap)
        layouts[serial] = layout
    if set(layouts) != set(serials):
        raise ValueError("Give one --camera-seat-rois SERIAL=FILE per selected camera.")
    validate_view_rois(layouts)
    return layouts


def read_views(path):
    from seat_fusion import SeatView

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


def registered_view_rois(path, min_overlap=.05):
    views = read_views(path)
    if len(views) != 2:
        raise ValueError("Person tracking requires a registered map with two cameras.")
    layouts = {}
    for serial, seats in views.items():
        rows = []
        for seat, view in seats.items():
            x, y, w, h = view.chair_region
            rows.append({"seat_id": str(seat), "rectangle": [x, y, x+w, y+h],
                         "desk_polygon": view.corners.tolist()})
        height, width = next(iter(seats.values())).shape[:2]
        layouts[serial] = SeatROIManager({"calibrated": True, "seats": rows,
                                           "image_size": {"width": width, "height": height}}, min_overlap)
    validate_view_rois(layouts)
    return layouts


def validate_view_rois(layouts):
    for serial, layout in layouts.items():
        if not layout.calibrated or not layout.seats:
            raise ValueError(f"Camera {serial} needs a registered seat layout.")
        for index, first in enumerate(layout.seats):
            for second in layout.seats[index + 1:]:
                for region in ("polygon", "desk"):
                    if overlapping_regions(first.get(region, first["polygon"]), second.get(region, second["polygon"])):
                        raise ValueError(f"Camera {serial}: seat areas {first['seat_id']} and {second['seat_id']} "
                                         "overlap too much. Choose different areas or use one seat for the test.")


class SeatSetupPreview:
    """Keep both camera views and the mouse selection in one window."""

    name = "SeatSense - Two camera seat setup"
    header = 94
    colors = {"rectangle": (0, 230, 255), "desk_rectangle": (221, 182, 85)}

    def __init__(self, serials, shape):
        self.serials = tuple(serials)
        height, width = shape[:2]
        self.width = min(520, width)
        self.height = round(height * self.width / width)
        self.active = None
        self.clear()
        self.requested = self.accept_enabled = False
        self.button_x = 2 * self.width - 150
        self.marked = {serial: [] for serial in self.serials}

    def clear(self):
        self.start = self.end = None
        self.dragging = self.waiting_for_corner = False
        self.overlap_with = None

    def rectangle(self):
        if self.start is None:
            return None
        left, right = sorted((self.start[0], self.end[0]))
        top, bottom = sorted((self.start[1], self.end[1]))
        if right - left < 4 or bottom - top < 4:
            return None
        return left, top, right, bottom

    def mouse(self, event, x, y, flags, _context):
        pressed = event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK)
        if pressed and self.accept_enabled and x >= self.button_x and 10 <= y <= 55:
            self.requested = True
            return
        if self.active is None:
            return
        x, y = x - self.active * self.width, y - self.header
        inside = 0 <= x < self.width and 0 <= y < self.height
        point = min(max(x, 0), self.width), min(max(y, 0), self.height)
        if pressed and inside:
            self.overlap_with = None
            if self.waiting_for_corner or (self.dragging and self.rectangle() is None):
                self.end = point
                self.dragging = False
                self.waiting_for_corner = self.rectangle() is None
            else:
                self.start = self.end = point
                self.dragging = True
        elif self.dragging and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            self.end = point
            self.dragging = event == cv2.EVENT_MOUSEMOVE and bool(flags & cv2.EVENT_FLAG_LBUTTON)
            if not self.dragging:
                self.waiting_for_corner = self.rectangle() is None
        elif event == cv2.EVENT_RBUTTONUP:
            self.clear()

    def accept(self, frame, serial, seat, field):
        bounds = self.rectangle()
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        polygon = rectangle_polygon(bounds)
        for other, kind, *selected in self.marked[serial]:
            if kind == field and overlapping_regions(polygon, rectangle_polygon(selected)):
                self.clear()
                self.overlap_with = other
                return None
        self.marked[serial].append((seat, field, left, top, right, bottom))
        height, width = frame.shape[:2]
        return [round(left * width / self.width), round(top * height / self.height),
                round(right * width / self.width), round(bottom * height / self.height)]

    def show(self, frames, title, detail, button, *, ready):
        self.accept_enabled = ready
        canvas = np.full((self.header + self.height, 2 * self.width, 3), 26, np.uint8)
        cv2.putText(canvas, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .61, (245, 245, 245), 1, cv2.LINE_AA)
        if self.active is not None:
            if self.overlap_with:
                detail = f"Overlaps seat {self.overlap_with}. Choose a different area."
            elif self.rectangle():
                detail = "Area selected. Press Enter or click the button. Right-click to clear."
            elif self.waiting_for_corner:
                detail = "First corner selected. Click the opposite corner."
        cv2.putText(canvas, detail, (12, 53), cv2.FONT_HERSHEY_SIMPLEX, .49, (210, 220, 230), 1, cv2.LINE_AA)
        color = (60, 175, 235) if ready else (85, 85, 85)
        cv2.rectangle(canvas, (self.button_x, 10), (canvas.shape[1] - 7, 55), color, -1)
        cv2.putText(canvas, button, (self.button_x + 9, 37), cv2.FONT_HERSHEY_SIMPLEX, .49,
                    (20, 23, 26) if ready else (215, 215, 215), 1, cv2.LINE_AA)
        for index, serial in enumerate(self.serials):
            x = index * self.width
            if serial in frames:
                view = cv2.resize(frames[serial], (self.width, self.height), interpolation=cv2.INTER_AREA)
                for seat, field, left, top, right, bottom in self.marked[serial]:
                    cv2.rectangle(view, (left, top), (right, bottom), self.colors[field], 2)
                    cv2.putText(view, seat, (left + 3, max(13, top + 14)), cv2.FONT_HERSHEY_SIMPLEX,
                                .48, self.colors[field], 1, cv2.LINE_AA)
                if index == self.active:
                    cv2.rectangle(view, (0, 0), (self.width - 1, self.height - 1), (0, 230, 255), 2)
                    if self.start is not None:
                        cv2.circle(view, self.start, 4, (245, 245, 245), -1)
                        cv2.rectangle(view, self.start, self.end, (245, 245, 245), 2)
                canvas[self.header:, x:x + self.width] = view
            cv2.putText(canvas, f"Camera {index + 1}  {serial}", (x + 12, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, .54, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow(self.name, canvas)
        key = cv2.waitKey(1 if self.active is None else 16) & 255
        try:
            visible = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            visible = False
        if not visible or key in (27, ord("q"), ord("Q")):
            raise KeyboardInterrupt
        pressed, self.requested = self.requested, False
        return ready and (pressed or key in (10, 13, 32)
                          or (self.active is None and key in (ord("f"), ord("F"))))


def select_view_rois(packets, serials, seat_numbers, min_overlap=.05, save_dir=None):
    packets = iter(packets)
    first = next(packets, None)
    if first is None:
        raise ValueError("Could not open both camera views for ROI selection.")
    frames = {first.serial_number: first.frame}
    preview = SeatSetupPreview(serials, first.frame.shape)
    cv2.namedWindow(preview.name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(preview.name, 28, 65)
    cv2.setMouseCallback(preview.name, preview.mouse)
    try:
        ready = False
        for packet in packets:
            frames[packet.serial_number] = packet.frame
            both_ready = all(serial in frames for serial in serials)
            if both_ready and not ready:
                print("Both camera views are ready. Press F or click Freeze views.", flush=True)
                ready = True
            description = "Freeze both views to begin selecting areas." if ready else "Waiting for both cameras."
            if preview.show(frames, description, "F or Enter: freeze  |  Q: cancel", "Freeze views", ready=ready):
                break
        else:
            raise ValueError("Camera preview ended before ROI selection.")
        data_by_serial = {}
        total = 2 * len(serials) * len(seat_numbers)
        step = 0
        for index, serial in enumerate(serials):
            frame = frames[serial]
            height, width = frame.shape[:2]
            preview.active = index
            rows = []
            for number in seat_numbers:
                row = {"seat_id": str(number)}
                for field, region in (("rectangle", "seated lower torso"), ("desk_rectangle", "desk surface")):
                    step += 1
                    preview.clear()
                    title = f"{step}/{total}  |  Camera {index + 1}  |  Seat {number}  |  {region}"
                    detail = "Click two opposite corners, or drag a box in the highlighted view."
                    button = "Start tracking" if step == total else "Next"
                    while True:
                        if not preview.show(frames, title, detail, button, ready=True):
                            continue
                        rectangle = preview.accept(frame, serial, str(number), field)
                        if rectangle is not None:
                            row[field] = rectangle
                            break
                        detail = "Select an area. Click one corner, then the opposite corner."
                rows.append(row)
            data_by_serial[serial] = {"image_size": {"width": width, "height": height},
                                      "calibrated": True, "seats": rows}
    finally:
        try:
            cv2.destroyWindow(preview.name)
        except cv2.error:
            pass
    layouts = {serial: SeatROIManager(data, min_overlap) for serial, data in data_by_serial.items()}
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=False)
        for serial, data in data_by_serial.items():
            path = save_dir / f"roi_{serial}.json"
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"Saved seat ROIs: {serial}={path}", flush=True)
    return layouts


class SeatROIManager:
    def __init__(self, config_path: str | dict, min_overlap: float = 0.05) -> None:
        if isinstance(config_path, dict):
            data = config_path
        else:
            path = Path(config_path)
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except FileNotFoundError as exc:
                raise ValueError(f"Seat ROI file not found: {path}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid seat ROI JSON: {path} ({exc})") from exc

        image_size = data.get("image_size", {})
        self.reference_width = int(image_size.get("width", 0))
        self.reference_height = int(image_size.get("height", 0))
        if self.reference_width <= 0 or self.reference_height <= 0:
            raise ValueError("Seat ROI image_size width and height must be positive")
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be in the range [0, 1]")

        self.calibrated = bool(data.get("calibrated", False))
        self.min_overlap = min_overlap
        self.seats: list[dict[str, Any]] = []
        seat_ids: set[str] = set()
        for seat in data.get("seats", []):
            seat_id = str(seat["seat_id"])
            if seat_id in seat_ids:
                raise ValueError(f"Duplicate seat_id in ROI config: {seat_id}")
            seat_ids.add(seat_id)

            if "rectangle" in seat:
                x1, y1, x2, y2 = seat["rectangle"]
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            else:
                points = seat.get("polygon", [])
            polygon = np.asarray(points, dtype=np.float32)
            if polygon.shape[0] < 3 or polygon.shape[1:] != (2,):
                raise ValueError(f"Seat {seat_id} needs a rectangle or polygon")
            if not cv2.isContourConvex(polygon):
                raise ValueError(f"Seat {seat_id} polygon must be convex")
            if "desk_polygon" in seat:
                desk = np.asarray(seat["desk_polygon"], np.float32)
                if (desk.shape != (4, 2) or not np.isfinite(desk).all() or not cv2.isContourConvex(desk)
                        or (desk < 0).any() or (desk > [self.reference_width, self.reference_height]).any()):
                    raise ValueError(f"Seat {seat_id} needs a convex desk polygon inside the reference image")
                self.seats.append({"seat_id": seat_id, "polygon": polygon, "desk": desk})
                continue
            desk = seat.get("desk_rectangle")
            if desk is None:
                self.seats.append({"seat_id": seat_id, "polygon": polygon})
                continue
            x1, y1, x2, y2 = desk
            if not (0 <= x1 < x2 <= self.reference_width and 0 <= y1 < y2 <= self.reference_height):
                raise ValueError(f"Seat {seat_id} desk rectangle is outside the reference image")
            desk_polygon = rectangle_polygon(desk)
            self.seats.append({"seat_id": seat_id, "polygon": polygon, "desk": desk_polygon})

    def add_candidates(
        self,
        detections: list[dict[str, Any]],
        frame_size: tuple[int, int],
        *,
        people_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Attach ROI/bbox intersection ratios and return per-seat observations."""
        if not self.calibrated:
            return []

        width, height = frame_size
        scaled_seats = self.scaled_seats(width, height)
        subjects = [(index, item) for index, item in enumerate(detections)
                    if not people_only or item["class_name"] == "person"]
        for _, detection in subjects:
            x1, y1, x2, y2 = detection["bbox"]
            bbox_width = max(0, x2 - x1)
            bbox_height = max(0, y2 - y1)
            bbox_area = float(bbox_width * bbox_height)
            candidates = []
            if bbox_area > 0:
                bbox_polygon = np.asarray(
                    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    dtype=np.float32,
                )
                for seat in scaled_seats:
                    intersection, _ = cv2.intersectConvexConvex(
                        bbox_polygon, seat["polygon"]
                    )
                    ratio = float(intersection) / bbox_area
                    if ratio >= self.min_overlap:
                        candidates.append(
                            {
                                "seat_id": seat["seat_id"],
                                "overlap_ratio": round(ratio, 4),
                            }
                        )
            detection["seat_candidates"] = sorted(
                candidates, key=lambda item: item["overlap_ratio"], reverse=True
            )

        observations = []
        for seat in scaled_seats:
            seat_id = seat["seat_id"]
            matched = [
                (index, detection)
                for index, detection in subjects
                if any(
                    candidate["seat_id"] == seat_id
                    for candidate in detection["seat_candidates"]
                )
            ]
            observations.append(
                {
                    "seat_id": seat_id,
                    "person_detected": any(
                        detection["class_name"] == "person"
                        for _, detection in matched
                    ),
                    "belonging_classes": sorted(
                        {
                            detection["class_name"]
                            for _, detection in matched
                            if detection["class_name"] not in ("person", "chair")
                        }
                    ),
                    "detection_indices": [index for index, _ in matched],
                }
            )
        return observations

    def seat_at(self, point, frame_size):
        """Return a unique seat at an image point."""
        matches = [seat["seat_id"] for seat in self.scaled_seats(*frame_size)
                   if cv2.pointPolygonTest(seat["polygon"], point, False) >= 0]
        return matches[0] if self.calibrated and len(matches) == 1 else None

    def desk_at(self, point, frame_size):
        """Find a desk zone without assigning a seat to the object."""
        if not self.calibrated:
            return None
        matches = [seat["seat_id"] for seat in self.scaled_seats(*frame_size)
                   if cv2.pointPolygonTest(seat.get("desk", seat["polygon"]), tuple(map(float, point)), False) >= 0]
        return matches[0] if len(matches) == 1 else None

    def desk_at_box(self, box, frame_size):
        """Check partial laptop boxes at a desk edge for cross-camera matching."""
        if not self.calibrated:
            return None
        x1, y1, x2, y2 = map(float, box)
        if x2 <= x1 or y2 <= y1:
            return None
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        polygon = rectangle_polygon((x1, y1, x2, y2))
        margin = .065 * min(frame_size)
        desks = self.scaled_seats(*frame_size)
        for padding in (0, margin):
            if padding:
                polygon = rectangle_polygon((x1 - padding, y1 - padding, x2 + padding, y2 + padding))
            matches = [seat["seat_id"] for seat in desks if
                       cv2.intersectConvexConvex(polygon, seat.get("desk", seat["polygon"]))[0] > 0]
            if matches:
                return matches[0] if len(matches) == 1 else self.desk_at(center, frame_size) if not padding else None
        return None

    def people_in_rois(self, detections, frame_size):
        """Locate the lower torso of each detected person in the seat polygons."""
        if not self.calibrated:
            return {}
        people = []
        for item in detections:
            if item["class_name"] == "person":
                x1, y1, x2, y2 = item["bbox"]
                people.append((item, ((x1 + x2) / 2, y1 + .62 * (y2 - y1))))
        return {
            seat["seat_id"]: [item for item, point in people
                              if cv2.pointPolygonTest(seat["polygon"], point, False) >= 0]
            for seat in self.scaled_seats(*frame_size)
        }

    def draw(self, frame: np.ndarray, *, labels=None) -> np.ndarray:
        height, width = frame.shape[:2]
        color = (80, 220, 255) if self.calibrated else (80, 80, 255)
        for seat in self.scaled_seats(width, height):
            polygon = np.rint(seat["polygon"]).astype(np.int32)
            cv2.polylines(frame, [polygon], True, color, 2)
            if "desk" in seat:
                desk = np.rint(seat["desk"]).astype(np.int32)
                cv2.polylines(frame, [desk], True, (221, 182, 85), 1)
                cv2.putText(frame, f"Desk {seat['seat_id']}", tuple(desk[-1] + [3, -4]),
                            cv2.FONT_HERSHEY_SIMPLEX, .42, (221, 182, 85), 1, cv2.LINE_AA)
            anchor = (int(polygon[0][0]) + 3, max(14, int(polygon[0][1]) + 16))
            label = (labels or {}).get(seat["seat_id"], f"Seat {seat['seat_id']}")
            if not self.calibrated:
                label += " (setup)"
            cv2.putText(
                frame,
                label,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame

    def scaled_seats(self, width: int, height: int) -> list[dict[str, Any]]:
        scale = np.asarray(
            [width / self.reference_width, height / self.reference_height],
            dtype=np.float32,
        )
        return [
            {**seat, "polygon": seat["polygon"] * scale,
             **({"desk": seat["desk"] * scale} if "desk" in seat else {})}
            for seat in self.seats
        ]

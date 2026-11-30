"""Turn current tracked detections in two views into confirmed app observations."""

from collections import Counter
import time

import cv2

from seat_app import SeatPublisher
from seat_fusion import MAX_SAMPLE_GAP, SeatFusion
from seat_roi import rectangle_polygon


MIN_CANDIDATE_CONFIDENCE = .33
CHAIR_OCCLUSION_FRACTION = .50


def validate_app_seats(seat_ids):
    if any(not str(seat).isascii() or not str(seat).isdecimal() for seat in seat_ids):
        raise ValueError("SeatSense needs numeric seat IDs in 1..288.")
    seats = tuple(int(seat) for seat in seat_ids)
    if not seats or len(set(seats)) != len(seats) or any(not 1 <= seat <= 288 for seat in seats):
        raise ValueError("SeatSense needs distinct seat IDs in 1..288.")
    return seats


def observe_tracks(layout, frame_size, result):
    confirmed = result["detections"]
    candidates = [item for item in result.get("track_candidates", ())
                  if item["confidence"] >= MIN_CANDIDATE_CONFIDENCE]
    people = layout.people_in_rois(confirmed, frame_size)
    possible = layout.people_in_rois(candidates, frame_size)
    membership = Counter(id(person) for occupants in people.values() for person in occupants)
    scaled = layout.scaled_seats(*frame_size)
    people_boxes = [rectangle_polygon(item["bbox"]) for item in (*confirmed, *candidates)
                    if item["class_name"] == "person"]
    occluded = {seat["seat_id"] for seat in scaled if any(
        cv2.intersectConvexConvex(box, seat["polygon"])[0]
        >= CHAIR_OCCLUSION_FRACTION * cv2.contourArea(seat["polygon"]) for box in people_boxes
    )}

    def item_seats(items):
        return {layout.desk_at(item["center"], frame_size) or layout.seat_at(item["center"], frame_size)
                for item in items if item["class_name"] not in ("person", "chair")}

    belongings, possible_items = item_seats(confirmed), item_seats(candidates)
    views = {}
    for seat, occupants in people.items():
        if len(occupants) == 1 and membership[id(occupants[0])] == 1:
            occupied = True
        elif occupants or possible[seat] or seat in occluded:
            occupied = None
        else:
            occupied = False
        item_present = True if seat in belongings else None if seat in possible_items else False
        views[int(seat)] = (occupied, item_present)
    return views


def combine_track_views(left, right):
    values = tuple(True if True in pair else None if None in pair else False
                   for pair in zip(left, right, strict=True))
    return None if None in values else values


class TrackedSeatPublisher(SeatPublisher):
    def __init__(self, app, layouts, *, max_age, sample_gap_s):
        expected = [tuple(seat["seat_id"] for seat in layout.seats) for layout in layouts.values()]
        if len(expected) != 2 or set(expected[0]) != set(expected[1]):
            raise ValueError("Register the same app seat numbers in both camera views.")
        self.fusion = SeatFusion(layouts, combine_views=combine_track_views, max_age=max_age,
                                 max_gap=max(MAX_SAMPLE_GAP, sample_gap_s))
        self.layouts = layouts
        super().__init__(app, validate_app_seats(expected[0]))

    def update(self, serial, captured, frame_size, result):
        views = observe_tracks(self.layouts[serial], frame_size, result)
        states = self.fusion.update(serial, captured, views, time.monotonic())
        result["app_seat_observations"] = {
            seat: dict(occupied=state[0], belongings=state[1]) for seat, state in views.items()
        }
        result["app_seat_fusion"] = {
            seat: dict(status=status, occupied=state[0] if state else None, belongings=state[1] if state else None)
            for seat, (status, state) in states.items()
        }
        if states:
            self.submit({seat: (state, captured) for seat, (status, state) in states.items() if status == "stable"})

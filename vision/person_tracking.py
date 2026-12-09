"""Short-lived anonymous IDs across two overlapping views, optionally using stereo geometry."""

from dataclasses import dataclass

import cv2
import numpy as np


LOCAL_TTL_S = 1.2
PAIR_SKEW_S = 0.20
PAIR_GAP_S = 0.60
PAIR_VOTES = 3
MAX_SEPARATION_M = 0.85
RGB_MAX_DISTANCE = .38
RGB_PAIR_VOTES = 5
RGB_MIN_SPAN_S = .5
SEAT_STABLE_S = .8
SEAT_RGB_MAX_DISTANCE = .78


def clothing_descriptor(frame, box):
    """Root-normalized HSV histograms for separate torso and leg patches."""
    h, w = frame.shape[:2]
    x, y, right, bottom = np.rint(box).astype(int)
    width, height = right - x, bottom - y
    if width < 8 or height < 16:
        return None
    parts = []
    for top, end in ((.20, .55), (.56, .85)):
        patch = frame[max(0, y + int(top*height)):min(h, y + int(end*height)),
                      max(0, x + int(.25*width)):min(w, x + int(.75*width))]
        if patch.size == 0:
            return None
        hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
        # Achromatic clothing has little usable hue. Keep its brightness instead.
        bins = ((hue.astype(int) + 7) % 180) // 15 + 12 * (val >= 128)
        bins = np.where((sat < 45) | (val < 35), 24 + val // 64, bins)
        hist = np.bincount(bins.ravel(), minlength=28)
        parts.append(np.sqrt(hist / hist.sum()))
    return np.concatenate(parts) / np.sqrt(2.)


def appearance_distance(a, b):
    if a is None or b is None:
        return None
    return float(np.sqrt(max(0., 1. - np.clip(a @ b, 0., 1.))))


def unique_matches(costs, margin):
    """Accept only mutual best choices separated from both runner-ups."""
    pairs = []
    for row in range(costs.shape[0]):
        valid = np.flatnonzero(np.isfinite(costs[row]))
        if not len(valid):
            continue
        col = valid[np.argmin(costs[row, valid])]
        cost = costs[row, col]
        if (np.count_nonzero(costs[row] < cost + margin) == 1
                and np.count_nonzero(costs[:, col] < cost + margin) == 1):
            pairs.append((row, col))
    return pairs


def duplicate_person_box(first, second):
    ax, ay, ar, ab = first["bbox"]
    bx, by, br, bb = second["bbox"]
    width, height = min(ar - ax, br - bx), min(ab - ay, bb - by)
    overlap = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    area = min((ar - ax) * (ab - ay), (br - bx) * (bb - by))
    if (area <= 0 or overlap < .90 * area
            or abs(ay - by) > .12 * height or abs((ax + ar) - (bx + br)) > .76 * width):
        return False
    confidence = min(first["confidence"], second["confidence"])
    first_z, second_z = first.get("depth_m"), second.get("depth_m")
    if first_z is None or second_z is None:
        return confidence < .40
    gap = abs(first_z - second_z)
    if gap <= .24:
        return True
    # A low-confidence box extending over the chair can sample a different surface.
    return (gap <= .35 and confidence < .38 and overlap >= .97 * area
            and abs(ay - by) <= .05 * height and abs((ax + ar) - (bx + br)) <= .66 * width)


def distinct_person_boxes(detections):
    def priority(person):
        x1, y1, x2, y2 = person["bbox"]
        return (int(person["confidence"] / .20), (x2 - x1) * (y2 - y1), person["confidence"])

    people = sorted((item for item in detections if item["class_name"] == "person"), key=priority, reverse=True)
    accepted = []
    for person in people:
        if not any(duplicate_person_box(person, other) for other in accepted):
            accepted.append(person)
    kept = {id(person) for person in accepted}
    return [item for item in detections if item["class_name"] != "person" or id(item) in kept]


def flow_displacement(previous, current, box):
    """Median KLT displacement of body features passing a forward/backward check."""
    h, w = previous.shape
    x, y, r, b = box
    x, r = max(0, int(x + .22*(r-x))), min(w, int(r - .22*(r-x)))
    y, b = max(0, int(y + .18*(b-y))), min(h, int(b - .15*(b-y)))
    if r-x < 6 or b-y < 6:
        return None
    points = cv2.goodFeaturesToTrack(previous[y:b, x:r], 20, .02, 4)
    if points is None or len(points) < 3:
        return None
    points += np.float32([x, y])
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    keep = (ok.ravel() != 0) & (back_ok.ravel() != 0)
    keep &= np.linalg.norm((back - points)[:, 0], axis=1) < 1.5
    if np.count_nonzero(keep) < 3:
        return None
    return np.median((moved - points)[keep, 0], axis=0)


@dataclass
class Observation:
    box: np.ndarray
    color: np.ndarray | None
    xyz: np.ndarray | None


@dataclass
class Track:
    number: int
    obs: Observation
    stamp: float
    velocity: np.ndarray
    global_id: str | None = None
    seat: str | None = None
    seat_since: float = 0.
    seat_seen: float = 0.
    seat_anchor: np.ndarray | None = None


def center(box):
    return (box[:2] + box[2:]) / 2


def local_cost(obs, previous, predicted, dt):
    size = np.maximum(predicted[2:] - predicted[:2], 1)
    displacement = np.linalg.norm((center(obs.box) - center(predicted)) / size)
    color = appearance_distance(obs.color, previous.color)
    if displacement > .7 + .4 * dt or (color is not None and color > .86):
        return np.inf
    if previous.xyz is not None and obs.xyz is not None:
        if np.linalg.norm(obs.xyz - previous.xyz) > .65 + 2.8 * dt:
            return np.inf
    overlap = np.prod(np.maximum(0., np.minimum(obs.box[2:], predicted[2:]) -
                                 np.maximum(obs.box[:2], predicted[:2])))
    union = np.prod(size) + np.prod(obs.box[2:] - obs.box[:2]) - overlap
    return .50 * displacement + .22 * (1. - overlap / max(union, 1.)) + .35 * (color if color is not None else .5)


class CameraTracks:
    def __init__(self, *, sample_gap_s=0., encoder=None):
        self.encoder = encoder
        self.track_ttl_s = max(LOCAL_TTL_S, sample_gap_s)
        self.tracks = []
        self.next_number = 1
        self.gray = None
        self.stamp = None

    def update(self, frame, people, stamp):
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError("Person tracking requires increasing capture time per camera.")
        self.tracks = [t for t in self.tracks if stamp - t.stamp <= self.track_ttl_s]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        observations = []
        for person in people:
            box = np.array(person["bbox"], dtype=float)
            xyz = person.get("position_common_m")
            if xyz is not None:
                xyz = np.asarray(xyz, dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    xyz = None
            observations.append(Observation(box, self.encoder(frame, box) if self.encoder else clothing_descriptor(frame, box), xyz))

        costs = np.full((len(people), len(self.tracks)), np.inf)
        for j, track in enumerate(self.tracks):
            dt = stamp - track.stamp
            delta = None
            if observations and self.stamp == track.stamp and dt <= .30:
                delta = flow_displacement(self.gray, gray, track.obs.box)
            if delta is None:
                delta = track.velocity * min(dt, .5)
            predicted = track.obs.box + np.tile(delta, 2)
            for i, obs in enumerate(observations):
                if self.encoder:
                    # A location or retained local number alone cannot identify a person.
                    minimum = .72 if self.stamp == track.stamp and dt <= .35 else .84
                    if obs.color is None or track.obs.color is None or obs.color @ track.obs.color < minimum:
                        continue
                costs[i, j] = local_cost(obs, track.obs, predicted, dt)
        assigned = [None] * len(people)
        for i, j in unique_matches(costs, .09):
            track = self.tracks[j]
            obs = observations[i]
            speed = (center(obs.box) - center(track.obs.box)) / max(.02, stamp - track.stamp)
            track.velocity = .5 * (track.velocity + speed)
            track.obs, track.stamp = obs, stamp
            assigned[i] = track
        for i, obs in enumerate(observations):
            if not np.isfinite(costs[i]).any():
                track = Track(self.next_number, obs, stamp, np.zeros(2))
                self.next_number += 1
                self.tracks.append(track)
                assigned[i] = track
        self.gray, self.stamp = gray, stamp
        return assigned


class TwoCameraPeople:
    def __init__(self, serials, *, appearance_only=False, layouts=None, sample_gap_s=0., encoder=None):
        self.encoder = encoder
        self.serials = tuple(serials)
        if len(self.serials) != 2 or len(set(self.serials)) != 2:
            raise ValueError("Person tracking needs exactly two different cameras. Connect two cameras or specify --serials.")
        self.appearance_only = appearance_only
        self.mode = "rgb_appearance" if appearance_only else "rgbd_geometry"
        self.views = {s: CameraTracks(sample_gap_s=sample_gap_s, encoder=encoder) for s in self.serials}
        self.pair_gap_s = max(PAIR_GAP_S, sample_gap_s)
        self.seat_gap_s = max(.36, sample_gap_s)
        self.layouts = layouts or {}
        self.used_seat_pairs = set()
        self.pending = {}
        self.votes = {}
        self.next_id = 1

    def _observe_seat_regions(self, serial, frame, people, tracks, stamp):
        layout = self.layouts.get(serial)
        if not self.appearance_only or layout is None:
            return
        height, width = frame.shape[:2]
        regions = []
        for person in people:
            x1, y1, x2, y2 = person["bbox"]
            regions.append(layout.seat_at(((x1 + x2) / 2, y1 + .62 * (y2 - y1)), (width, height)))
        for track, seat in zip(tracks, regions, strict=True):
            if track is None:
                continue
            seat = seat if seat and regions.count(seat) == 1 else None
            point = center(track.obs.box)
            scale = track.obs.box[3] - track.obs.box[1]
            if (seat is None or seat != track.seat or stamp - track.seat_seen > self.seat_gap_s
                    or track.seat_anchor is None or np.linalg.norm(point - track.seat_anchor) > max(12, .20 * scale)):
                track.seat_since = stamp
                track.seat_anchor = point
            track.seat, track.seat_seen = seat, stamp

    def _pair(self):
        # Each image may support at most one vote. The newer image is kept if skew is too large.
        (ta, fa, left), (tb, fb, right) = (self.pending[s] for s in self.serials)
        if abs(ta - tb) > PAIR_SKEW_S:
            del self.pending[self.serials[0 if ta < tb else 1]]
            return None
        self.pending.clear()
        costs = np.full((len(left), len(right)), np.inf)
        distances = {}
        seat_matches = {}
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                color = appearance_distance(a.obs.color, b.obs.color)
                if self.appearance_only and self.encoder and (color is None or color ** 2 > .24):
                    continue
                if self.appearance_only:
                    if color is None:
                        continue
                    steady = a.seat and b.seat and min(ta - a.seat_since, tb - b.seat_since) >= SEAT_STABLE_S
                    if steady and a.seat != b.seat:
                        continue
                    same_seat = (steady and a.seat not in self.used_seat_pairs and not (a.global_id or b.global_id))
                    if same_seat and color <= SEAT_RGB_MAX_DISTANCE:
                        seat_matches[i, j] = a.seat
                    # Keep runners-up in the matrix even when their appearance fails the final threshold.
                    costs[i, j] = color * .42 if (i, j) in seat_matches and not self.encoder else color
                    distances[i, j] = (None, color)
                    continue
                if a.obs.xyz is None or b.obs.xyz is None:
                    continue
                distance = float(np.linalg.norm(a.obs.xyz - b.obs.xyz))
                if distance > MAX_SEPARATION_M and a.global_id is not None and a.global_id == b.global_id:
                    # Both ID holders are visible in physically incompatible locations.
                    a.global_id = b.global_id = None
                if distance > MAX_SEPARATION_M or color is None or color > (.24 ** .5 if self.encoder else .78):
                    continue
                costs[i, j] = .60 * distance / MAX_SEPARATION_M + .40 * color
                distances[i, j] = (distance, color)
        now = max(ta, tb)
        votes, links = {}, []
        required = RGB_PAIR_VOTES if self.appearance_only else PAIR_VOTES
        for i, j in unique_matches(costs, .18 if self.appearance_only else .14):
            distance, color = distances[i, j]
            matched_seat = seat_matches.get((i, j))
            if self.appearance_only and not self.encoder and not matched_seat and color > RGB_MAX_DISTANCE:
                continue
            a, b = left[i], right[j]
            key = (a.number, b.number)
            start, last, count = self.votes.get(key, (now, now, 0))
            if now - last > self.pair_gap_s:
                start, count = now, 0
            count = min(required, count + 1)
            votes[key] = (start, now, count)
            same = a.global_id is not None and a.global_id == b.global_id
            if not same and count >= required and (not self.appearance_only or now - start >= RGB_MIN_SPAN_S):
                # Never merge two established IDs or steal one from another visible person.
                gid = a.global_id or b.global_id
                conflict = a.global_id and b.global_id and a.global_id != b.global_id
                if gid and any(t.global_id == gid and t is not a and t is not b for t in left + right):
                    conflict = True
                if not conflict:
                    if gid is None:
                        gid = str(self.next_id)
                        self.next_id += 1
                    for view in self.views.values():
                        for t in view.tracks:
                            if t.global_id == gid:
                                t.global_id = None
                    a.global_id = b.global_id = gid
                    if matched_seat:
                        self.used_seat_pairs.add(matched_seat)
                    elif a.seat and a.seat == b.seat:
                        self.used_seat_pairs.add(a.seat)
                    same = True
            link = dict(local_ids=list(key), votes=count, global_track_id=a.global_id if same else None,
                        separation_m=round(distance, 3) if distance is not None else None,
                        appearance_distance=round(color, 3))
            if matched_seat:
                link["matching_seat"] = matched_seat
            elif same and a.seat and a.seat == b.seat and min(ta-a.seat_since, tb-b.seat_since) >= SEAT_STABLE_S:
                link["matching_seat"] = a.seat
            links.append(link)
        self.votes = votes
        return dict(serials=self.serials, frame_ids=[fa, fb], skew_s=round(abs(ta-tb), 3), matches=links)

    def update(self, frame, result):
        serial, stamp = result["serial_number"], result["capture_monotonic_s"]
        if serial not in self.views or stamp is None or not np.isfinite(stamp):
            raise ValueError("Person tracking needs the selected cameras and host capture timestamps.")
        if serial in self.layouts:
            result["detections"] = distinct_person_boxes(result["detections"])
        people = [d for d in result["detections"] if d["class_name"] == "person"]
        if self.encoder:
            self.encoder.begin(frame)
            result["person_appearance_model"] = "osnet_x0_25_msmt17"
        tracks = self.views[serial].update(frame, people, stamp)
        self._observe_seat_regions(serial, frame, people, tracks, stamp)
        self.pending[serial] = (stamp, result["frame_id"], [t for t in tracks if t is not None])
        pair = self._pair() if len(self.pending) == 2 else None
        result["person_tracking_mode"] = self.mode
        result["person_tracking_pair"] = pair
        matched = {m["global_track_id"] for m in pair["matches"] if m["global_track_id"]} if pair else set()
        for person, track in zip(people, tracks):
            gid = track.global_id if track else None
            person["local_track_id"] = track.number if track else None
            person["global_track_id"] = gid
            if track is None:
                status = "ambiguous_local"
            elif gid is None:
                status = "local_only"
            else:
                status = "paired" if gid in matched else "continued"
            person["track_status"] = status

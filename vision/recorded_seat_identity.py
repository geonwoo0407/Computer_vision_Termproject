"""Hold a recorded person's seat ID across temporary tracker loss."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass
class SeatBinding:
    track_id: int
    anchor: tuple[float, float]
    last_seen: float
    gallery: list[np.ndarray]
    sampled_at: float
    reid: str | None = None
    depth: float | None = None


@dataclass
class SeatEvidence:
    seat: str
    start: float
    last: float
    anchor: tuple[float, float]
    observations: int = 1


def torso_descriptor(frame, box, *, person=True):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    horizontal, upper, lower = (.17, .24, .72) if person else (.12, .12, .88)
    l = max(0, int(x1 + width * horizontal))
    r = min(frame.shape[1], int(x2 - width * horizontal))
    top, bottom = max(0, int(y1 + height * upper)), min(frame.shape[0], int(y1 + height * lower))
    crop = frame[top:bottom, l:r]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (24, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if np.std(hsv[:, :, 2]) < 4 and np.mean(hsv[:, :, 1]) < 45:
        return None

    colors = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    brightness = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx = np.abs(np.diff(gray, axis=1)).ravel()
    dy = np.abs(np.diff(gray, axis=0)).ravel()
    contrast = np.concatenate([np.histogram(axis, bins=[0, 4, 10, 23, 46, 256])[0] for axis in (dx, dy)])
    return np.concatenate([
        np.sqrt(hist / hist.sum() * weight)
        for hist, weight in ((colors, .40), (brightness, .29), (contrast, .31))
    ])


def appearance_distance(first, second):
    if first is None or second is None:
        return float("inf")
    return max(0.0, 1.0 - float(np.dot(first, second)))


class RecordedSeatIdentities:
    """Assignments are local to a recording, with one person per registered seat."""

    def __init__(self, rois, returns=(), *, sample_gap_s=0., encoder=None):
        self.encoder = encoder
        self.describe = encoder or torso_descriptor
        self.presence = {}
        self.visible_raw = set()
        self.rois = rois
        self.sample_gap_s = sample_gap_s
        self.returns = iter(sorted(returns))
        self.next_return = next(self.returns, None)
        self.returned = {}
        self.returned_this_frame = []
        self.bindings = {}
        self.aliases = {}
        self.pending = {}
        self.rebindings = []
        self.assignments = []

    def _confirmed(self, track, seat, now, anchor, seconds, max_motion):
        proof = self.pending.get(track)
        if (proof is None or proof.seat != seat or now - proof.last > max(.28, self.sample_gap_s)
                or hypot(anchor[0] - proof.anchor[0], anchor[1] - proof.anchor[1]) > max_motion):
            self.pending[track] = SeatEvidence(seat, now, now, anchor)
            return False
        proof.last = now
        proof.observations += 1
        return proof.observations >= 3 and now - proof.start >= seconds

    def _mark(self, seat, track, item, anchor, now, feature, *, resumed=False):
        previous = self.bindings.get(seat)
        if previous is None:
            self.bindings[seat] = SeatBinding(track, anchor, now, [] if feature is None else [feature], now)
            self.assignments.append((seat, track, now))
        else:
            if resumed:
                self.rebindings.append((seat, previous.track_id, track, now))
            previous.track_id, previous.anchor, previous.last_seen = track, anchor, now
            if feature is not None and not resumed:
                nearest = min((appearance_distance(feature, sample) for sample in previous.gallery),
                              default=float("inf"))
                if not previous.gallery or .025 < nearest <= .42:
                    if len(previous.gallery) >= 8:
                        del previous.gallery[1]
                    previous.gallery.append(feature)
                previous.sampled_at = now
        state = self.bindings[seat]
        if item.get("global_track_id") is not None:
            state.reid = item["global_track_id"]
        if (depth := item.get("depth_m")) is not None and np.isfinite(depth) and depth > 0:
            state.depth = depth
        self.aliases[track] = seat
        self.pending.pop(track, None)
        item["seat_id"] = seat
        item["person_id"] = f"S{seat}"

    def confirm_from_other_view(self, seat, person, frame, now):
        """Start a local appearance gallery after an independent cross-camera match."""
        track = person["track_id"]
        if seat in self.bindings or seat in self.returned or track in self.aliases:
            return False
        left, top, right, bottom = person["bbox"]
        anchor = ((left + right) / 2, top + .62 * (bottom - top))
        size = frame.shape[1], frame.shape[0]
        if self.rois.seat_at(anchor, size) != seat:
            return False
        feature = self.describe(frame, person["bbox"])
        if feature is None:
            return False
        self._mark(seat, track, person, anchor, now, feature)
        return True

    def return_seat(self, seat):
        seat = str(seat)
        if seat not in self.bindings:
            return False
        del self.bindings[seat]
        self.aliases = {track: alias for track, alias in self.aliases.items() if alias != seat}
        self.pending = {track: proof for track, proof in self.pending.items() if proof.seat != seat}
        self.returned[seat] = None
        self.returned_this_frame.append(seat)
        return True

    def _apply_returns(self, now, occupants):
        while self.next_return is not None and self.next_return[0] <= now:
            _, seat = self.next_return
            self.next_return = next(self.returns, None)
            self.return_seat(seat)
        for seat, clear_since in self.returned.copy().items():
            if occupants.get(seat):
                self.returned[seat] = None
            elif clear_since is None:
                self.returned[seat] = now
            elif now - clear_since >= .75:
                del self.returned[seat]

    def update(self, result, frame, *, reserved=()):
        rebind_count = len(self.rebindings)
        now = result["timestamp"]
        detections = result["detections"]
        size = (frame.shape[1], frame.shape[0])
        occupants = self.rois.people_in_rois(detections, size)
        self._apply_returns(now, occupants)
        memberships = {}
        for seat, people in occupants.items():
            for person in people:
                memberships.setdefault(id(person), []).append(seat)
        candidates = {}
        self.pending = {track: proof for track, proof in self.pending.items()
                        if now - proof.last <= max(.28, self.sample_gap_s)}
        for item in detections:
            if item["class_name"] != "person":
                continue
            item["seat_id"] = None
            item["person_id"] = None
            item.pop("seat_identity_pending", None)
            item.pop("occupied_seat_id", None)
            track = item.get("track_id")
            if track is None:
                continue
            if item["confidence"] < .26 and track not in self.aliases:
                if any(seat in self.bindings or seat in reserved for seat in memberships.get(id(item), ())):
                    item["seat_identity_pending"] = True
                continue
            left, top, right, bottom = item["bbox"]
            anchor = ((left + right) / 2, top + .62 * (bottom - top))
            candidates[track] = (item, anchor, max(right - left, bottom - top, 1))

        # A stationary occupant may be a visitor at a seat held by somebody else.
        present = {}
        for track, (item, anchor, scale) in candidates.items():
            regions = memberships.get(id(item), ())
            if len(regions) != 1 or len(occupants[regions[0]]) != 1 or item["confidence"] < .33:
                continue
            seat = regions[0]
            proof = self.presence.get(track)
            if (not proof or proof.seat != seat or now - proof.last > max(.28, self.sample_gap_s)
                    or hypot(anchor[0]-proof.anchor[0], anchor[1]-proof.anchor[1]) > .27 * scale):
                proof = SeatEvidence(seat, now, now, anchor)
            else:
                proof.observations += 1
                proof.last = now
            present[track] = proof
            if proof.observations >= 3 and now - proof.start >= .85:
                item["occupied_seat_id"] = seat
        self.presence = present
        previously_visible = self.visible_raw
        self.visible_raw = set(candidates)
        linked, visible = set(), set()
        for seat, state in self.bindings.items():
            candidate = candidates.get(state.track_id)
            if candidate is None:
                continue
            item, anchor, scale = candidate
            elapsed = now - state.last_seen
            reid_agrees = state.reid is not None and item.get("global_track_id") == state.reid
            if elapsed > max(1.2 if reid_agrees else .75, self.sample_gap_s):
                continue
            distance = hypot(anchor[0] - state.anchor[0], anchor[1] - state.anchor[1]) / scale
            if distance > (.65 if elapsed <= .28 or reid_agrees else .45):
                continue
            feature = self.describe(frame, item["bbox"])
            visual = min((appearance_distance(feature, sample) for sample in state.gallery), default=float("inf"))
            if self.encoder and (visual > .25 or state.track_id not in previously_visible
                                 or elapsed > max(.28, self.sample_gap_s)):
                # A reused raw ID after a gap must also pass the multi-frame recovery below.
                continue
            if elapsed > .28:
                depth = item.get("depth_m")
                depth_agrees = (state.depth is not None and depth is not None and np.isfinite(depth)
                                and depth > 0 and abs(depth - state.depth) <= .25)
                if visual > .24 and not (reid_agrees and depth_agrees and (feature is None or visual <= .40)):
                    continue
            elif feature is not None and state.gallery and visual > .34:
                continue
            sampled = feature if (not state.gallery or (visual <= .34 and now - state.sampled_at >= .30)) else None
            self._mark(seat, state.track_id, item, anchor, now, sampled)
            linked.add(state.track_id)
            visible.add(seat)

        scores_by_track = {}
        scores_by_seat = {}
        features = {}
        uncertain = set()
        for track, (item, anchor, scale) in candidates.items():
            if track in linked:
                continue
            features[track] = feature = self.describe(frame, item["bbox"])
            for seat, state in self.bindings.items():
                if seat in visible or (track in self.aliases and self.aliases[track] != seat):
                    continue
                distance = hypot(anchor[0] - state.anchor[0], anchor[1] - state.anchor[1]) / scale
                gap = now - state.last_seen
                nearby = distance <= .85 and gap <= 3.0
                score = min((appearance_distance(feature, sample) for sample in state.gallery),
                            default=float("inf"))
                limit = .16 if nearby else .105
                if score <= limit + .04:
                    uncertain.add(track)
                if score > limit:
                    continue
                scores_by_track.setdefault(track, []).append((score, seat))
                scores_by_seat.setdefault(seat, []).append((score, track))

        for track, (item, anchor, scale) in candidates.items():
            if track in linked:
                continue
            matches = sorted(scores_by_track.get(track, []))
            if matches:
                item["seat_identity_pending"] = True
                score, seat = matches[0]
                competitors = sorted(scores_by_seat[seat])
                ambiguous = ((len(matches) > 1 and matches[1][0] - score < .06)
                             or (len(competitors) > 1 and competitors[1][0] - score < .06))
                if not ambiguous and competitors[0][1] == track and seat not in visible:
                    if self._confirmed(track, seat, now, anchor, .25, scale * .75):
                        self._mark(seat, track, item, anchor, now, features[track],
                                   resumed=track != self.bindings[seat].track_id)
                        visible.add(seat)
                        item.pop("seat_identity_pending", None)
                else:
                    self.pending.pop(track, None)
                continue
            if track in uncertain:
                item["seat_identity_pending"] = True
            regions = memberships.get(id(item), [])
            if (track in self.aliases or track in uncertain or len(regions) != 1
                    or regions[0] in self.bindings or regions[0] in self.returned or regions[0] in reserved):
                self.pending.pop(track, None)
                continue
            seat = regions[0]
            if self.encoder and features[track] is None:
                item["seat_identity_pending"] = True
                self.pending.pop(track, None)
                continue
            if len(occupants[seat]) == 1 and self._confirmed(track, seat, now, anchor, .85, scale * .27):
                self._mark(seat, track, item, anchor, now, features[track])
                visible.add(seat)
            elif len(occupants[seat]) > 1:
                self.pending.pop(track, None)

        result["seat_rebindings"] = [(old, new) for _, old, new, _ in self.rebindings[rebind_count:]]
        result["returned_seats"] = self.returned_this_frame
        self.returned_this_frame = []
        result["seat_bindings"] = [
            {"seat_id": seat, "person_id": f"S{seat}", "visible": seat in visible}
            for seat in self.bindings
        ]

    def draw(self, frame, result):
        labels = {seat["seat_id"]: f"Seat {seat['seat_id']} | {seat['person_id']}"
                  + ("" if seat["visible"] else " held") for seat in result["seat_bindings"]}
        return self.rois.draw(frame, labels=labels)


"""Vet tracked RGB detections and link observed carried items to people."""

from dataclasses import dataclass
from math import hypot, isfinite

from recorded_identity import BAG_CLASSES, IdentityRegistry


MAX_OWNER_DEPTH_GAP_M = 0.30
CARRY_SECONDS = 2.0
MAX_GAP_SECONDS = 0.35
BAG_PROXIMITY_GAP_SECONDS = 0.50
TRACK_MEMORY_SECONDS = 3.0
DESK_ITEM_CLASSES = frozenset({"laptop", "cell phone"})


@dataclass
class SeenTrack:
    kind: str
    last_seen: float
    hits: int = 0


@dataclass
class Carry:
    person: str
    item_start: tuple[float, float]
    person_start: tuple[float, float]
    item_last: tuple[float, float]
    person_last: tuple[float, float]
    time: float
    frame: int
    observed: float = 0.0
    near_observed: float = 0.0
    near_valid: bool = False


@dataclass
class DeskEvidence:
    person: str
    center: tuple[float, float]
    person_center: tuple[float, float]
    time: float
    frame: int
    observed: float = 0.0


def depth_difference(person, item):
    """Difference along the camera's depth axis for two boxes in one view."""
    first, second = person.get("depth_m"), item.get("depth_m")
    if any(value is None or not isfinite(value) or value <= 0 for value in (first, second)):
        return None
    return abs(first - second)


def within_owner_depth(gap):
    return gap is not None and gap <= MAX_OWNER_DEPTH_GAP_M + 1e-9


def displacement(start, end):
    return end[0] - start[0], end[1] - start[1]


def motion_difference(first, second):
    return hypot(first[0] - second[0], first[1] - second[1])


class RecordedOwnership:
    def __init__(self, *, require_depth=False, sample_gap_s=0.):
        self.require_depth = require_depth
        self.sample_gap_s = max(MAX_GAP_SECONDS, sample_gap_s)
        self.tracks = {}
        self.carry = {}
        self.people = IdentityRegistry("P", person=True, sample_gap_s=sample_gap_s)
        self.objects = IdentityRegistry("O", sample_gap_s=sample_gap_s)
        self.owner_by_item = {}
        self.owner_by_seat = {}
        self.display_tracks = {}
        self.desk_evidence = {}

    def update(self, result, image=None, rois=None):
        self.filter_tracks(result)
        self.link_owners(result, image, rois)

    def filter_tracks(self, result):
        now = result["timestamp"]
        self.tracks = {key: state for key, state in self.tracks.items()
                       if now - state.last_seen <= TRACK_MEMORY_SECONDS}
        stable = []
        for item in result["detections"]:
            key = item.get("track_id")
            if key is None:
                continue
            kind = item["class_name"]
            state = self.tracks.get(key)
            high = 0.65 if kind == "chair" else 0.33
            minimum = 0.55 if kind == "chair" else 0.18
            if state is None or (state.hits < 3 and state.kind != kind):
                if item["confidence"] < high:
                    continue
                state = self.tracks[key] = SeenTrack(kind, now)
            if item["confidence"] < minimum:
                continue
            if kind != state.kind and not (kind in BAG_CLASSES and state.kind in BAG_CLASSES):
                continue
            if state.hits < 3 and now - state.last_seen > self.sample_gap_s:
                state.hits = 0
            state.last_seen = now
            state.hits += item["confidence"] >= high
            if state.hits < 3:
                continue
            if state.kind != kind:
                item["class_name"] = state.kind
            stable.append(item)

        result["detections"] = stable

    def link_owners(self, result, image, rois=None, *, desk_zones=None, observation_index=None,
                    retained_objects=()):
        now = result["timestamp"]
        frame = result["frame_id"] if observation_index is None else observation_index
        self.carry = {key: state for key, state in self.carry.items()
                      if now - state.time <= (BAG_PROXIMITY_GAP_SECONDS if state.near_valid else MAX_GAP_SECONDS)}
        people = [item for item in result["detections"] if item["class_name"] == "person"]
        items = [item for item in result["detections"] if item["class_name"] not in ("person", "chair")]
        for seat in result.get("returned_seats", ()):
            self.owner_by_seat.pop(seat, None)
        for item in result["detections"]:
            item.pop("entity_id", None)
            item["stable_track_id"] = None
            item["owner_id"] = None
        anchors = {item["track_id"]: self.owner_by_seat[item["seat_id"]] for item in people
                   if item.get("track_id") is not None and item.get("seat_id") in self.owner_by_seat}
        self.people.update(people, now, image, result.get("seat_rebindings", ()), anchored=anchors)
        owned_objects = self.owner_by_item.keys() | set(retained_objects)
        self.objects.update(items, now, image, retained=owned_objects)
        depth_required = self.require_depth or result.get("depth_available", False)
        result["owner_depth_threshold_m"] = MAX_OWNER_DEPTH_GAP_M if depth_required else None
        people_by_owner = {item["entity_id"]: item for item in people if item.get("entity_id")}
        recognized_people = list(people_by_owner.values())
        for key, person in people_by_owner.items():
            person["owner_id"] = key
            if person.get("seat_id") is not None:
                self.owner_by_seat[person["seat_id"]] = key
        self.desk_evidence = {key: evidence for key, evidence in self.desk_evidence.items()
                              if now - evidence.time <= self.sample_gap_s}
        for item in items:
            if depth_required and len(people) == 1 and (gap := depth_difference(people[0], item)) is not None:
                item["reference_depth_gap_m"] = round(gap, 4)
            key = item.get("entity_id")
            if key:
                self._observe_carry(item, recognized_people, now, frame, depth_required,
                                    already_owned=key in owned_objects)
                if (depth_required and item["class_name"] in DESK_ITEM_CLASSES
                        and key not in owned_objects and key not in self.owner_by_item):
                    item.pop("owner_candidate_depth_gap_m", None)
                    desk_people = people
                    if desk_zones is not None:
                        zone = desk_zones.get(id(item))
                        desk_people = [person for person in people if zone and person.get("seat_id") == zone]
                    self._observe_desk_item(item, desk_people, now, frame)
                item["owner_id"] = self.people.canonical(self.owner_by_item.get(key))
                owner = people_by_owner.get(item["owner_id"])
                if depth_required and item["owner_id"] is not None:
                    item["owner_depth_status"] = "owner_not_visible" if owner is None else "owner_visible"
                    if owner is not None and (gap := depth_difference(owner, item)) is not None:
                        item["owner_depth_gap_m"] = round(gap, 4)
        for item in result["detections"]:
            key = item.get("entity_id")
            if key:
                item["stable_track_id"] = self.display_tracks.setdefault(key, len(self.display_tracks) + 1)

    def _observe_desk_item(self, item, people, now, frame):
        key = item["entity_id"]
        left, _, right, _ = item["bbox"]
        _, y = item["center"]
        nearby = []
        for person in people:
            x1, y1, x2, y2 = person["bbox"]
            height = y2 - y1
            horizontal_gap = max(x1 - right, left - x2, 0)
            if (horizontal_gap <= max(.55 * (x2 - x1), .14 * height)
                    and y1 + .35 * height <= y <= y2 + .70 * height):
                nearby.append((person, depth_difference(person, item)))

        measured = [(person, gap) for person, gap in nearby if gap is not None]
        eligible = [(person, gap) for person, gap in measured if within_owner_depth(gap)]
        if not nearby:
            status = "no_nearby_person"
            if len(people) == 1 and (gap := depth_difference(people[0], item)) is not None:
                item["reference_depth_gap_m"] = round(gap, 4)
        elif not measured:
            status = "depth_unavailable"
        elif not eligible:
            status = "depth_gap"
            item["owner_candidate_depth_gap_m"] = round(min(gap for _, gap in measured), 4)
        elif len(eligible) != 1 or len(measured) != len(nearby) or not eligible[0][0].get("entity_id"):
            status = "ambiguous_person"
        else:
            status = "observing"
        item["desk_owner_status"] = status
        if status != "observing":
            if status != "depth_unavailable":
                self.desk_evidence.pop(key, None)
            return

        person, gap = eligible[0]
        item["owner_candidate_depth_gap_m"] = round(gap, 4)
        candidate = person["entity_id"]
        center = tuple(item["center"])
        person_center = tuple(person["center"])
        height = person["bbox"][3] - person["bbox"][1]
        evidence = self.desk_evidence.get(key)
        if (evidence is None or self.people.canonical(evidence.person) != candidate
                or hypot(*displacement(evidence.center, center)) > 12
                or hypot(*displacement(evidence.person_center, person_center)) > max(10, .18 * height)):
            self.desk_evidence[key] = DeskEvidence(candidate, center, person_center, now, frame)
            return
        if frame == evidence.frame + 1:
            # Sparse snapshots cannot prove the full interval was continuously occupied.
            evidence.observed += min(MAX_GAP_SECONDS, max(0.0, now - evidence.time))
        evidence.time, evidence.frame = now, frame
        if evidence.observed >= CARRY_SECONDS - 1e-9:
            self.owner_by_item[key] = candidate
            item["desk_owner_status"] = "confirmed"
            item["owner_assignment"] = "desk"
            self.desk_evidence.pop(key, None)

    def _candidate(self, item, people, depth_required, *, allow_nearby_bag):
        bx, by = item["center"]
        pending = self.carry.get(item["entity_id"])
        scores = []
        for person in people:
            depth_gap = depth_difference(person, item)
            if (depth_required or depth_gap is not None) and not within_owner_depth(depth_gap):
                continue
            depth_gap = depth_gap or 0.0
            x1, y1, x2, y2 = person["bbox"]
            width, height = x2 - x1, y2 - y1
            left, top, right, bottom = item["bbox"]
            side_gap = max(x1 - right, left - x2, 0)
            nearby_bag = (allow_nearby_bag and side_gap <= max(.25 * width, .09 * height)
                          and bottom >= y1 + .15 * height and top <= y2 + .12 * height)
            carry_range = (x1 - 0.6 * width <= bx <= x2 + 0.6 * width
                           and y1 + 0.12 * height <= by <= y2 + 0.20 * height)
            if not (nearby_bag or carry_range):
                continue
            size = max(hypot(width, height), 1.0)
            score = (hypot(*displacement(person["center"], item["center"])) / size
                     + .25 * depth_gap / MAX_OWNER_DEPTH_GAP_M)
            if pending and person["entity_id"] == self.people.canonical(pending.person):
                item_delta = displacement(pending.item_last, item["center"])
                body_delta = displacement(pending.person_last, person["center"])
                score += 0.3 * motion_difference(item_delta, body_delta) / size
            scores.append((score, person["entity_id"], person, size, nearby_bag))
        scores.sort(key=lambda entry: entry[:2])
        if not scores or (len(scores) > 1 and scores[1][0] - scores[0][0] < 0.13):
            return None
        _, _, person, size, nearby_bag = scores[0]
        return person, size, nearby_bag and len(scores) == 1

    def _observe_carry(self, item, people, now, frame, depth_required, *, already_owned=False):
        key = item["entity_id"]
        allow_nearby_bag = depth_required and item["class_name"] in BAG_CLASSES and not already_owned
        candidate = self._candidate(item, people, depth_required, allow_nearby_bag=allow_nearby_bag)
        if candidate is None:
            pending = self.carry.get(key)
            if allow_nearby_bag and pending and any(depth_difference(person, item) is not None for person in people):
                pending.near_observed, pending.near_valid = 0., False
            return
        person, size, nearby_bag = candidate
        if depth_required and (gap := depth_difference(person, item)) is not None:
            item["owner_candidate_depth_gap_m"] = round(gap, 4)
        person_id = person["entity_id"]
        owner = self.people.canonical(self.owner_by_item.get(key))
        if owner == person_id:
            self.carry.pop(key, None)
            return
        pending = self.carry.get(key)
        item_center, person_center = tuple(item["center"]), tuple(person["center"])
        if pending is not None:
            item_step = displacement(pending.item_last, item_center)
            person_step = displacement(pending.person_last, person_center)
        if (pending is None or self.people.canonical(pending.person) != person_id
                or motion_difference(item_step, person_step) > 0.15 * size):
            self.carry[key] = Carry(person_id, item_center, person_center,
                                    item_center, person_center, now, frame, near_valid=nearby_bag)
            return
        elapsed = now - pending.time
        consecutive = frame == pending.frame + 1 and elapsed > 0
        if nearby_bag and pending.near_valid and consecutive:
            pending.near_observed += elapsed
        elif not nearby_bag or not pending.near_valid:
            pending.near_observed = 0.
        pending.near_valid = nearby_bag
        if nearby_bag:
            item["owner_proximity_seconds"] = round(pending.near_observed, 3)
        moving = min(hypot(*item_step), hypot(*person_step)) >= .06 * size * elapsed
        aligned = sum(a * b for a, b in zip(item_step, person_step)) > 0
        if consecutive and moving and aligned and elapsed <= MAX_GAP_SECONDS:
            pending.observed += elapsed
        pending.item_last, pending.person_last = item_center, person_center
        pending.time, pending.frame = now, frame
        object_motion = displacement(pending.item_start, item_center)
        person_motion = displacement(pending.person_start, person_center)
        minimum_motion = 0.30 if owner is not None or already_owned else 0.18
        carried = (pending.observed >= CARRY_SECONDS
                   and min(hypot(*object_motion), hypot(*person_motion)) >= minimum_motion * size
                   and motion_difference(object_motion, person_motion) <= 0.22 * size)
        if carried or pending.near_observed >= CARRY_SECONDS - 1e-9:
            self.owner_by_item[key] = person_id
            item["owner_assignment"] = "carried" if carried else "depth_nearby"
            del self.carry[key]


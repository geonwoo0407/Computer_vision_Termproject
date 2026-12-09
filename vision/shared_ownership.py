"""Share confirmed people, object tracks and ownership across RGB-D views."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from person_tracking import CameraTracks, TwoCameraPeople, appearance_distance, clothing_descriptor, unique_matches
from recorded_identity import BAG_CLASSES, PERSON_REENTRY_S, compatible_kind
from recorded_ownership import RecordedOwnership, depth_difference
from recorded_seat_identity import RecordedSeatIdentities, appearance_distance as object_distance, torso_descriptor

ITEM_MATCH_M = .30
ITEM_MARGIN_M = .06
ITEM_MEMORY_S = 30.
UNOWNED_MEMORY_S = 1.0
MATCH_GAP_S = .6
MATCH_FRAMES = 3
PERSON_REENTRY_M = .65
PERSON_REENTRY_APPEARANCE = .12


@dataclass
class Sighting:
    kind: str
    point: np.ndarray | None
    stamp: float
    desk: str | None = None
    center: tuple | None = None
    still_since: float | None = None
    appearance: np.ndarray | None = None
    confidence: float = 0.

    @property
    def settled(self):
        return self.desk is not None and self.still_since is not None and self.stamp - self.still_since >= .3


@dataclass
class PersonSighting:
    point: np.ndarray
    clothing: np.ndarray
    stamp: float


@dataclass
class OwnerEvidence:
    person: int
    time: float
    method: str


def canonical(number, redirects):
    while number in redirects:
        number = redirects[number]
    return number


def spatial_point(item):
    point = item.get("position_common_m")
    if point is None:
        return None
    point = np.asarray(point, dtype=float)
    return point if point.shape == (3,) and np.isfinite(point).all() else None


class ViewOwnership:
    """Keep independent image tracks and depth-based ownership evidence per camera."""

    def __init__(self, rois=None, *, sample_gap_s=0., encoder=None):
        self.sample_gap_s = sample_gap_s
        self.owners = RecordedOwnership(require_depth=True, sample_gap_s=sample_gap_s, encoder=encoder)
        self.rois = rois
        self.seats = RecordedSeatIdentities(rois, sample_gap_s=sample_gap_s, encoder=encoder) if rois else None
        self.object_trackers = {}
        self.object_ids = {}
        self.confirmed_objects = set()
        self.observation_index = 0

    def update(self, frame, result, *, reservations=(), reid_seats=None):
        stamp = result["capture_monotonic_s"]
        groups = defaultdict(list)
        for item in result["detections"]:
            kind = item["class_name"]
            if kind == "person":
                local = item.get("local_track_id")
                item["track_id"] = -local if local is not None else None
            elif kind == "chair" or item["confidence"] < .18:
                item["track_id"] = None
            else:
                groups["bag" if kind in BAG_CLASSES else kind].append(item)
                item["track_id"] = None
        for kind in groups.keys() - self.object_trackers.keys():
            self.object_trackers[kind] = CameraTracks(sample_gap_s=self.sample_gap_s)
        for kind, tracker in self.object_trackers.items():
            objects = groups[kind]
            for item, local in zip(objects, tracker.update(frame, objects, stamp), strict=True):
                if local is not None:
                    item["track_id"] = self.object_ids.setdefault((kind, local.number), len(self.object_ids) + 1)
        self.owners.filter_tracks(result)
        self.observation_index += 1
        if self.seats is None:
            self.owners.link_owners(result, frame, observation_index=self.observation_index,
                                    retained_objects=self.confirmed_objects)
            return
        self.seats.update(result, frame, reserved=reservations)
        for person in result["detections"]:
            if person["class_name"] == "person" and person["seat_id"] is None:
                seat = (reid_seats or {}).get(person.get("global_track_id"))
                if seat is not None and not person.get("seat_identity_pending"):
                    confirmed = self.seats.confirm_from_other_view(seat, person, frame, result["timestamp"])
                    if not confirmed and seat not in self.seats.bindings:
                        person["seat_id"] = seat
                        person["person_id"] = f"S{seat}"
        size = frame.shape[1], frame.shape[0]
        desks = {id(item): self.rois.desk_at(item["center"], size) for item in result["detections"]
                 if item["class_name"] not in ("person", "chair")}
        self.owners.link_owners(result, frame, self.rois, desk_zones=desks, observation_index=self.observation_index,
                                retained_objects=self.confirmed_objects)


class SharedOwnership:
    def __init__(self, serials, *, layouts=None, geometry=True, sample_gap_s=0., encoder=None):
        self.describe = encoder or clothing_descriptor
        self.views = {serial: ViewOwnership((layouts or {}).get(serial), sample_gap_s=sample_gap_s, encoder=encoder)
                      for serial in serials}
        self.match_gap_s = max(MATCH_GAP_S, sample_gap_s)
        self.unowned_memory_s = max(UNOWNED_MEMORY_S, sample_gap_s)
        self.geometry = geometry
        self.reservations = {}
        self.person_tracks = {}
        self.person_reid = {}
        self.person_redirects = {}
        self.person_sightings = {}
        self.person_votes = {}
        self.object_tracks = {}
        self.object_redirects = {}
        self.sightings = {serial: {} for serial in serials}
        self.visible = {serial: set() for serial in serials}
        self.votes = {}
        self.owners = {}
        self.next_track = 1
        self.revision = 0

    def _track(self, registry, key):
        if key not in registry:
            registry[key] = self.next_track
            self.next_track += 1
        return registry[key]

    def _person(self, serial, person):
        local = self._track(self.person_tracks, (serial, person["entity_id"]))
        stable = canonical(local, self.person_redirects)
        reid = person.get("global_track_id")
        if reid is not None:
            shared = canonical(self.person_reid.setdefault(reid, stable), self.person_redirects)
            seats = self._seats_by_owner()
            existing, incoming = seats.get(shared), seats.get(stable)
            if shared != stable:
                if existing and (incoming or (existing[1] == serial and person.get("seat_id") != existing[0])):
                    return stable
                if incoming:
                    shared, stable = stable, shared
                    self.person_reid[reid] = shared
                self.person_redirects[stable] = shared
                self.revision += 1
            return shared
        return stable

    def _seats_by_owner(self):
        return {canonical(owner, self.person_redirects): (seat, camera)
                for seat, (owner, camera) in self.reservations.items()}

    def return_seat(self, seat):
        if self.reservations.pop(seat, None) is None:
            return False
        for view in self.views.values():
            if view.seats and not view.seats.return_seat(seat):
                view.seats.returned[seat] = None
                view.seats.returned_this_frame.append(seat)
        self.revision += 1
        return True

    def _recover_people(self, serial, stamp, people, frame):
        """Confirm a unique recently missing person before reusing their owner ID."""
        if frame is None:
            return set(), {}
        self.person_sightings = {key: value for key, value in self.person_sightings.items()
                                 if stamp - value.stamp <= PERSON_REENTRY_S}
        self.person_votes = {key: value for key, value in self.person_votes.items()
                             if stamp - value[1] <= MATCH_GAP_S}
        profiles = {}
        for entity, person in people.items():
            point = spatial_point(person)
            clothing = self.describe(frame, person["bbox"]) if point is not None else None
            if clothing is not None:
                profiles[entity] = PersonSighting(point, clothing, stamp)
        known_now = {canonical(self.person_tracks[serial, entity], self.person_redirects)
                     for entity in people if (serial, entity) in self.person_tracks}
        recent = {}
        last_seen = {}
        for local, seen in self.person_sightings.items():
            owner = canonical(self.person_tracks[local], self.person_redirects)
            last_seen[owner] = max(last_seen.get(owner, float("-inf")), seen.stamp)
            recent.setdefault(owner, []).append(seen)
        dormant = [owner for owner in recent if owner not in known_now and stamp - last_seen[owner] > MATCH_GAP_S]
        incoming = [entity for entity in profiles if (serial, entity) not in self.person_tracks
                    and people[entity].get("global_track_id") not in self.person_reid]
        costs = np.full((len(incoming), len(dormant)), np.inf)
        for row, entity in enumerate(incoming):
            current = profiles[entity]
            for col, owner in enumerate(dormant):
                for seen in recent[owner]:
                    distance = np.linalg.norm(current.point - seen.point)
                    clothing = appearance_distance(current.clothing, seen.clothing)
                    if distance <= PERSON_REENTRY_M and clothing <= PERSON_REENTRY_APPEARANCE:
                        costs[row, col] = min(costs[row, col], clothing + .2 * distance)
        waiting = {entity for row, entity in enumerate(incoming) if np.isfinite(costs[row]).any()}
        for row, col in unique_matches(costs, .055):
            entity, owner = incoming[row], dormant[col]
            key = serial, entity
            previous, _, hits = self.person_votes.get(key, (None, stamp, 0))
            count = hits + 1 if previous == owner else 1
            if count >= MATCH_FRAMES:
                self.person_tracks[key] = owner
                self.person_votes.pop(key, None)
                waiting.discard(entity)
            else:
                self.person_votes[key] = owner, stamp, count
        for entity in waiting:
            people[entity]["stable_track_id"] = None
            people[entity]["owner_id"] = None
        return waiting, profiles

    def _object(self, serial, entity):
        return canonical(self._track(self.object_tracks, (serial, entity)), self.object_redirects)

    def _raw_laptop_key(self, item):
        raw = item.get("track_id")
        if not self.geometry and item["class_name"] == "laptop" and raw is not None:
            return "laptop_raw", raw
        return None

    def _object_key(self, item):
        return item.get("entity_id") or self._raw_laptop_key(item)

    def _remember_owner(self, track, evidence):
        old = self.owners.get(track)
        if old is None or (evidence.method == "carried" and evidence.time > old.time):
            self.owners[track] = evidence
            self.revision += 1

    def _compatible_ownership(self, first, second):
        a, b = self.owners.get(first), self.owners.get(second)
        if a is None or b is None:
            return True
        if canonical(a.person, self.person_redirects) == canonical(b.person, self.person_redirects):
            return True
        # Disagreeing desk assignments cannot establish which owner to keep.
        newer = a if a.time > b.time else b
        return a.time != b.time and newer.method == "carried"

    def _merge_objects(self, first, second):
        keep, discard = sorted((first, second))
        self.object_redirects[discard] = keep
        self.revision += 1
        evidence = sorted((e for t in (keep, discard) if (e := self.owners.pop(t, None)) is not None),
                          key=lambda e: e.time)
        for owner in evidence:
            self._remember_owner(keep, owner)

    def _other_objects(self, serial, stamp):
        newest = {}
        for other, entries in self.sightings.items():
            if other == serial:
                continue
            for entity, sighting in entries.items():
                track = self._object(other, entity)
                memory = ITEM_MEMORY_S if track in self.owners else self.unowned_memory_s
                if (abs(stamp - sighting.stamp) <= memory
                        and (track not in newest or newest[track].stamp < sighting.stamp)):
                    newest[track] = sighting
        return newest

    def _sighting(self, serial, item, stamp, frame):
        if self.geometry:
            point = spatial_point(item)
            return Sighting(item["class_name"], point, stamp) if point is not None else None
        view = self.views[serial]
        center = tuple(item["center"])
        size = frame.shape[1], frame.shape[0]
        desk = (view.rois.desk_at_box(item["bbox"], size) if item["class_name"] == "laptop"
                else view.rois.desk_at(center, size))
        appearance = torso_descriptor(frame, item["bbox"], person=False)
        old = self.sightings[serial].get(self._object_key(item))
        anchor, since = center, stamp
        if old and old.desk == desk and stamp - old.stamp <= self.match_gap_s:
            width = item["bbox"][2] - item["bbox"][0]
            height = item["bbox"][3] - item["bbox"][1]
            tolerance = .24 if item["class_name"] == "laptop" else .12
            if np.linalg.norm(np.subtract(center, old.center)) <= max(4, tolerance * max(width, height)):
                anchor, since = old.center, old.still_since
        return Sighting(item["class_name"], None, stamp, desk, anchor, since, appearance, item["confidence"])

    def _object_cost(self, current, previous, local, track, incoming, other):
        if self.geometry:
            distance = np.linalg.norm(current.point - previous.point)
            return distance if distance <= ITEM_MATCH_M else np.inf
        if current.settled and previous.settled and current.desk == previous.desk:
            # Two objects of the same kind in either view make a desk-only match ambiguous.
            def same_zone(sighting):
                return (sighting is not None and sighting.desk == current.desk
                        and compatible_kind(current.kind, sighting.kind))

            candidates = [s for _, s in other if same_zone(s)]
            here = [s for _, s in incoming if same_zone(s)]
            if current.kind == "laptop":
                recent = [s for s in candidates if abs(current.stamp - s.stamp) <= self.match_gap_s]
                candidates = recent or candidates
                if ((local in self.owners or track in self.owners)
                        and self._clear_laptop(current, here) and self._clear_laptop(previous, candidates)):
                    return 0.
            elif len(here) == 1 and len(candidates) == 1 and (local in self.owners or track in self.owners):
                return 0.
        first, second = self.owners.get(local), self.owners.get(track)
        if (first and second and abs(current.stamp - previous.stamp) <= self.match_gap_s
                and canonical(first.person, self.person_redirects) == canonical(second.person, self.person_redirects)
                and (current.desk is None or previous.desk is None or current.desk == previous.desk)):
            distance = object_distance(current.appearance, previous.appearance)
            if distance <= .14:
                return distance
        return np.inf

    @staticmethod
    def _clear_laptop(target, candidates):
        if not any(target is other for other in candidates):
            return False
        return (len(candidates) == 1 or
                (target.confidence >= .50 and all(target is other or target.confidence - other.confidence >= .18
                                                 for other in candidates)))

    def _pair_objects(self, serial, objects, stamp, frame):
        incoming = [(item, self._sighting(serial, item, stamp, frame)) for item in objects]
        other = list(self._other_objects(serial, stamp).items())
        costs = np.full((len(incoming), len(other)), np.inf)
        present = {self._object(serial, self._object_key(item)) for item in objects}
        other_present = {self._object(camera, entity) for camera in self.views if camera != serial
                         for entity in self.visible[camera]}
        for row, (item, current) in enumerate(incoming):
            if current is None:
                continue
            local = self._object(serial, self._object_key(item))
            for col, (track, sighting) in enumerate(other):
                if local != track and (track in present or local in other_present):
                    continue
                if compatible_kind(item["class_name"], sighting.kind) and self._compatible_ownership(local, track):
                    costs[row, col] = self._object_cost(current, sighting, local, track, incoming, other)
        self.votes = {key: evidence for key, evidence in self.votes.items()
                      if stamp - evidence[0] <= self.match_gap_s}
        previous = {key: self.votes.pop(key) for key in list(self.votes) if key[0] == serial}
        for row, col in unique_matches(costs, ITEM_MARGIN_M):
            item, _ = incoming[row]
            local = self._object(serial, self._object_key(item))
            shared = other[col][0]
            if local == shared:
                continue
            key = serial, local, shared
            _, count = previous.get(key, (stamp, 0))
            if count + 1 >= MATCH_FRAMES:
                self._merge_objects(local, shared)
            else:
                self.votes[key] = stamp, count + 1
        entries = self.sightings[serial]
        for entity in list(entries):
            if stamp - entries[entity].stamp > ITEM_MEMORY_S:
                del entries[entity]
        for item, sighting in incoming:
            if sighting is not None:
                entries[self._object_key(item)] = sighting
        self.visible[serial] = {self._object_key(item) for item in objects}

    def update(self, frame, result):
        serial = result["serial_number"]
        stamp = result["capture_monotonic_s"]
        view = self.views[serial]
        if view.seats is not None:
            seats = self._seats_by_owner()
            reid_seats = {reid: seats[owner][0] for reid, key in self.person_reid.items()
                          if (owner := canonical(key, self.person_redirects)) in seats and seats[owner][1] != serial}
            view.update(frame, result, reservations=self.reservations, reid_seats=reid_seats)
        else:
            view.update(frame, result)
        self.fuse(serial, stamp, result["detections"], frame)
        result["shared_owner_mode"] = "calibrated_rgbd" if self.geometry else "seat_rois_rgbd"

    def fuse(self, serial, stamp, detections, frame=None):
        people = {}
        objects = []
        for item in detections:
            entity = item.get("entity_id")
            if item["class_name"] == "person":
                if entity is not None:
                    people[entity] = item
            elif item["class_name"] != "chair" and self._object_key(item) is not None:
                objects.append(item)

        waiting, profiles = self._recover_people(serial, stamp, people, frame)
        for entity, person in people.items():
            if entity not in waiting:
                owner = self._person(serial, person)
                seat = person.get("seat_id")
                if seat and seat not in self.reservations and owner not in self._seats_by_owner():
                    self.reservations[seat] = owner, serial
                    self.revision += 1
                if entity in profiles:
                    self.person_sightings[serial, entity] = profiles[entity]

        current_keys = {self._object_key(item) for item in objects}
        for item in objects:
            key = self._object_key(item)
            track = self._object(serial, key)
            raw = self._raw_laptop_key(item)
            prior = canonical(self.object_tracks.get((serial, raw)), self.object_redirects)
            # Transfer a verified raw-track link to the stable local ID when it becomes available.
            if (key != raw and prior in self.owners and track != prior and track not in self.owners
                    and not any(other != key and self._object(serial, other) == prior for other in current_keys)):
                self.object_redirects[track] = prior
                self.revision += 1
                track = prior
            local_owner = self.person_tracks.get((serial, item.get("owner_id")))
            if local_owner is not None:
                self._remember_owner(track, OwnerEvidence(local_owner, stamp, item.get("owner_assignment", "held")))
        self._pair_objects(serial, objects, stamp, frame)
        self.refresh_labels(serial, detections)

    def refresh_labels(self, serial, detections):
        """Apply the latest confirmed aliases without adding another tracking observation."""
        visible_owners = {}
        seats = self._seats_by_owner()
        for person in detections:
            if person["class_name"] != "person":
                continue
            known = self.person_tracks.get((serial, person.get("entity_id")))
            if known is not None:
                owner = canonical(known, self.person_redirects)
                person["stable_track_id"] = owner
                person["owner_id"] = f"P{owner:03d}"
                visible_owners[owner] = person
                if self.views[serial].seats is not None:
                    seat = seats.get(owner, (None, None))[0]
                    person["seat_id"] = seat
                    person["person_id"] = f"S{seat}" if seat is not None else None
        for item in detections:
            known = self.object_tracks.get((serial, self._object_key(item)))
            if item["class_name"] in ("person", "chair") or known is None:
                continue
            track = canonical(known, self.object_redirects)
            evidence = self.owners.get(track)
            if item.get("entity_id") is None and evidence is None:
                continue
            item["stable_track_id"] = track
            owner = canonical(evidence.person, self.person_redirects) if evidence is not None else None
            item["owner_id"] = f"P{owner:03d}" if owner is not None else None
            if evidence is not None:
                entity = item.get("entity_id")
                if entity is not None:
                    self.views[serial].confirmed_objects.add(entity)
                    raw = self._raw_laptop_key(item)
                    prior = canonical(self.object_tracks.get((serial, raw)), self.object_redirects)
                    if raw is not None and (prior not in self.owners or prior == track):
                        self.object_tracks[serial, raw] = track
                item.pop("owner_depth_gap_m", None)
                other_owner = visible_owners.get(owner)
                item["owner_depth_status"] = "owner_not_visible" if other_owner is None else "owner_visible"
                if other_owner is not None and (gap := depth_difference(other_owner, item)) is not None:
                    item["owner_depth_gap_m"] = round(gap, 4)



def add_common_positions(calibration, result):
    serial = result["serial_number"]
    result["common_frame"] = f"{calibration.serials[0]}_color_optical_frame"
    for item in result["detections"]:
        local = item.get("position_3d_m")
        point = np.asarray(local, dtype=float) if local is not None else None
        item["position_common_m"] = (calibration.transform_to_common_frame(serial, point).tolist()
                                     if point is not None and point.shape == (3,) and np.isfinite(point).all()
                                     else None)


class DualOwnership:
    """Run the same RGB-D owner tracking on live and recorded input."""

    def __init__(self, serials, *, calibration=None, layouts=None, sample_gap_s=0., show_candidates=False, encoder=None):
        self.calibration = calibration
        self.show_candidates = show_candidates
        self.people = TwoCameraPeople(serials, appearance_only=calibration is None, layouts=layouts,
                                      sample_gap_s=sample_gap_s, encoder=encoder)
        self.owners = SharedOwnership(serials, layouts=layouts, geometry=calibration is not None,
                                      sample_gap_s=sample_gap_s, encoder=encoder)
        self.latest = {}
        self.revision = 0

    def return_seat(self, seat):
        if not self.owners.return_seat(seat):
            return False
        self.people.used_seat_pairs.discard(seat)
        return True

    def draw_seats(self, frame, result):
        view = self.owners.views[result["serial_number"]]
        return view.seats.draw(frame.copy(), result) if view.seats else frame

    def _note_visible_seats(self, result):
        if self.owners.views[result["serial_number"]].seats is not None:
            visible = {item.get("seat_id") for item in result["detections"] if item["class_name"] == "person"}
            result["seat_bindings"] = [{"seat_id": seat, "person_id": f"S{seat}", "visible": seat in visible}
                                       for seat in self.owners.reservations]

    def update(self, frame, result):
        if self.calibration is not None:
            add_common_positions(self.calibration, result)
        view = self.owners.views[result["serial_number"]]
        if view.rois is not None:
            for item in result["detections"]:
                if item["class_name"] == "person":
                    left, top, right, bottom = item["bbox"]
                    anchor = ((left + right) / 2, top + .62 * (bottom - top))
                    # Current image location is separate from the retained owner-seat link.
                    item["current_seat_id"] = view.rois.seat_at(anchor, (frame.shape[1], frame.shape[0]))
        self.people.update(frame, result)
        candidates = result["detections"]
        self.owners.update(frame, result)
        if self.show_candidates:
            confirmed = {id(item) for item in result["detections"]}
            result["track_candidates"] = [item for item in candidates if id(item) not in confirmed]
        serial = result["serial_number"]
        self.latest[serial] = result
        self._note_visible_seats(result)
        changed = []
        if self.owners.revision != self.revision:
            self.revision = self.owners.revision
            for other, previous in self.latest.items():
                if other != serial:
                    self.owners.refresh_labels(other, previous["detections"])
                    self._note_visible_seats(previous)
                    changed.append(other)
        return changed


class CalibratedOwnership(DualOwnership):
    def __init__(self, calibration, *, layouts=None):
        super().__init__(calibration.serials, calibration=calibration, layouts=layouts)

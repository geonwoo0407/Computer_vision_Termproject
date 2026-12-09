"""Associate short-lived detector tracks with stable identities within a recording."""

from dataclasses import dataclass, field
from math import hypot, isfinite

import numpy as np

from recorded_seat_identity import appearance_distance, torso_descriptor


BAG_CLASSES = frozenset({"backpack", "handbag", "suitcase"})
PERSON_OCCLUSION_S = 8.
PERSON_REENTRY_S = 15.


def compatible_kind(first, second):
    return first == second or (first in BAG_CLASSES and second in BAG_CLASSES)


def side_edges(box, frame):
    if frame is None:
        return frozenset()
    width = frame.shape[1]
    return frozenset(side for side, edge in (("left", box[0]), ("right", width - box[2]))
                     if edge <= .06 * width)


def person_point(item):
    value = item.get("position_3d_m")
    if value is None:
        return None
    value = np.asarray(value, dtype=float)
    return value if value.shape == (3,) and np.isfinite(value).all() and value[2] > 0 else None


@dataclass
class Identity:
    raw_id: int
    kind: str
    center: tuple[float, float]
    size: float
    last: float
    velocity: tuple[float, float] = (0.0, 0.0)
    samples: list[np.ndarray] = field(default_factory=list)
    sampled: float = float("-inf")
    edges: frozenset = frozenset()
    point: np.ndarray | None = None
    depth: float | None = None


class IdentityRegistry:
    def __init__(self, prefix, *, person=False, sample_gap_s=0., encoder=None):
        self.encoder = encoder
        self.prefix = prefix
        self.person = person
        self.sample_gap_s = max(.35, sample_gap_s)
        self.identities = {}
        self.aliases = {}
        self.redirects = {}
        self.pending = {}
        self.sequence = 0
        self.visible_raw = set()

    def canonical(self, key):
        while key in self.redirects:
            key = self.redirects[key]
        return key

    def _profile(self, frame, item):
        if frame is None:
            return None
        if self.encoder:
            return self.encoder(frame, item["bbox"])
        return torso_descriptor(frame, item["bbox"], person=self.person)

    def _bind(self, key, item, feature, now, frame):
        raw = item["track_id"]
        x1, y1, x2, y2 = item["bbox"]
        center = tuple(item["center"])
        size = max(hypot(x2 - x1, y2 - y1), 1.0)
        state = self.identities.get(key)
        if state is None:
            state = self.identities[key] = Identity(raw, item["class_name"], center, size, now)
        dt = now - state.last
        if raw == state.raw_id and 0 < dt <= .35:
            state.velocity = tuple(.55 * old + .45 * (after - before) / dt
                                   for old, after, before in zip(state.velocity, center, state.center))
        elif raw != state.raw_id or dt > .35:
            state.velocity = (0.0, 0.0)
        if feature is not None:
            distance = min((appearance_distance(feature, sample) for sample in state.samples), default=0)
            if not state.samples or .018 < distance <= .24:
                if len(state.samples) >= 6:
                    del state.samples[1]
                state.samples.append(feature)
            state.sampled = now
        state.raw_id, state.center, state.size, state.last = raw, center, size, now
        if self.person:
            state.edges = side_edges(item["bbox"], frame)
            state.point = person_point(item)
        elif (depth := item.get("depth_m")) is not None and isfinite(depth) and depth > 0:
            state.depth = depth
        self.aliases[raw] = key
        self.pending.pop(raw, None)
        item["entity_id"] = key
        item["class_name"] = state.kind

    def _merge_verified(self, key, current):
        key = self.canonical(key)
        other = self.canonical(self.aliases.get(current))
        if key is None:
            return None
        if other is not None and other != key:
            self.redirects[other] = key
            self.identities.pop(other, None)
        return key

    def _score(self, item, feature, state, now, frame, retained):
        if not compatible_kind(state.kind, item["class_name"]):
            return None
        gap = now - state.last
        if gap <= 0 or (not retained and gap > (PERSON_REENTRY_S if self.person else 5.0)):
            return None
        x1, y1, x2, y2 = item["bbox"]
        size = max(hypot(x2 - x1, y2 - y1), 1.0)
        if not .55 <= size / state.size <= 1.8:
            return None
        predicted = tuple(pos + speed * min(gap, .45) for pos, speed in zip(state.center, state.velocity))
        distance = min(hypot(*(a - b for a, b in zip(item["center"], predicted))),
                       hypot(*(a - b for a, b in zip(item["center"], state.center)))) / max(size, state.size)
        visual = min((appearance_distance(feature, sample) for sample in state.samples),
                     default=float("inf"))
        recent = distance <= (.95 if self.person else .65) and gap <= (PERSON_OCCLUSION_S if self.person else 5.)
        if recent and visual <= (.14 if self.person else .11):
            return visual + .12 * distance
        if retained:
            # A confirmed object can remain behind an occluder beyond the short tracking window.
            direct = hypot(*(a - b for a, b in zip(item["center"], state.center))) / max(size, state.size)
            depth = item.get("depth_m")
            comparable_depth = state.depth is not None and depth is not None and isfinite(depth) and depth > 0
            if comparable_depth and abs(depth - state.depth) > max(.14, .08 * state.depth):
                return None
            if (.65 <= size / state.size <= 1.55 and direct <= (.32 if comparable_depth else .22)
                    and visual <= (.26 if comparable_depth else .10)):
                return visual + .20 * direct + .02
        if recent or not self.person or distance > 1.7 or not state.edges.intersection(side_edges(item["bbox"], frame)):
            return None
        point = person_point(item)
        appearance_limit = .09
        if point is not None and state.point is not None:
            separation = float(np.linalg.norm(point - state.point))
            if separation > .65:
                return None
            if separation <= .30:
                appearance_limit = .14
        return visual + .12 * distance + .04 if visual <= appearance_limit else None

    def update(self, items, now, frame, verified=(), anchored=None, *, retained=()):
        by_raw = {item["track_id"]: item for item in items if item.get("track_id") is not None}
        self.pending = {raw: proof for raw, proof in self.pending.items() if now - proof[1] <= self.sample_gap_s}
        previously_visible = self.visible_raw
        self.visible_raw = set(by_raw)
        used = set()
        anchors = dict(anchored or {})
        for previous, current in verified:
            anchors.setdefault(current, self.aliases.get(previous))
        for current, known_id in anchors.items():
            if current not in by_raw:
                continue
            key = self.canonical(known_id)
            if key is None or key in used:
                continue
            if self.encoder:
                state = self.identities.get(key)
                profile = self._profile(frame, by_raw[current])
                if (state is None or any(raw != current and self.canonical(self.aliases.get(raw)) == key
                                          for raw in by_raw)
                        or min((appearance_distance(profile, s) for s in state.samples), default=float("inf")) > .20):
                    continue
            # A recycled raw number may have belonged to a different person. Keep their history.
            if not self.encoder:
                key = self._merge_verified(key, current)
            item = by_raw[current]
            self._bind(key, item, self._profile(frame, item), now, frame)
            used.add(key)

        for raw, item in by_raw.items():
            if "entity_id" in item or (self.person and item.get("seat_identity_pending")):
                continue
            key = self.canonical(self.aliases.get(raw))
            state = self.identities.get(key)
            if (state is None or key in used or state.raw_id != raw or (self.encoder and raw not in previously_visible)
                    or now - state.last > self.sample_gap_s or not compatible_kind(state.kind, item["class_name"])):
                continue
            x1, y1, x2, y2 = item["bbox"]
            scale = max(state.size, hypot(x2 - x1, y2 - y1), 1.0)
            if hypot(*(a - b for a, b in zip(item["center"], state.center))) > .65 * scale:
                continue
            feature = self._profile(frame, item)
            if self.encoder and (feature is None or not state.samples):
                continue
            if feature is not None and state.samples and min(
                    appearance_distance(feature, sample) for sample in state.samples) > (.25 if self.encoder else .34):
                continue
            self._bind(key, item, feature if now - state.sampled >= .35 else None, now, frame)
            used.add(key)

        candidates, rivals, features = {}, {}, {}
        for raw, item in by_raw.items():
            if "entity_id" in item or (self.person and item.get("seat_identity_pending")):
                continue
            features[raw] = feature = self._profile(frame, item)
            if self.encoder and feature is None:
                item["seat_identity_pending"] = True
                continue
            for key, state in self.identities.items():
                if key in used:
                    continue
                score = self._score(item, feature, state, now, frame, key in retained)
                if score is not None:
                    candidates.setdefault(raw, []).append((score, key))
                    rivals.setdefault(key, []).append((score, raw))
        for raw, item in by_raw.items():
            if "entity_id" in item or item.get("seat_identity_pending"):
                continue
            matches = sorted(candidates.get(raw, []))
            if not matches:
                self.sequence += 1
                key = f"{self.prefix}{self.sequence:03d}"
            else:
                score, key = matches[0]
                choices = sorted(rivals[key])
                if (key in used or choices[0][1] != raw
                        or (len(choices) > 1 and choices[1][0] - score < .045)
                        or (len(matches) > 1 and matches[1][0] - score < .045)):
                    self.pending.pop(raw, None)
                    continue
                former, _, count = self.pending.get(raw, (None, now, 0))
                count = count + 1 if former == key else 1
                if count < 3:
                    self.pending[raw] = key, now, count
                    continue
            self._bind(key, item, features[raw], now, frame)
            used.add(key)


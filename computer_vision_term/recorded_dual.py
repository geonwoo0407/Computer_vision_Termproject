"""Synchronize, review and export shared tracks for two RealSense recordings."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import ExitStack
from itertools import chain
import json
from pathlib import Path

import cv2
import numpy as np

from camera import InputSourceError, VideoSource
from detector import VisionDetector
from main import load_config
from recorded_identity import compatible_kind
from recorded_ownership import RecordedOwnership
from recorded_run import CONFIG, closing_video, open_recorded_depth, read_recorded_rois, seat_session


def read_clock(folder):
    metadata = json.loads((folder / "recording.json").read_text(encoding="utf-8-sig"))
    video = folder / metadata["video"]
    with (folder / metadata["frame_log"]).open(encoding="utf-8-sig") as source:
        log = [json.loads(line) for line in source]
    stamps = [row["color_timestamp_ms"] for row in log]
    if (len(log) != metadata["frames"] or len(log) < 2
            or any(row["frame_id"] != index or row["timestamp_domain"] != "timestamp_domain.system_time"
                   for index, row in enumerate(log))
            or not np.isfinite(stamps).all()
            or any(previous >= current for previous, current in zip(stamps, stamps[1:]))):
        raise ValueError(f"{folder}: need a complete, increasing shared system-time frame log")
    return video, stamps, float(metadata["fps"]), str(metadata["serial"])


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)


def scan(args):
    video_path, stamps, _, serial = read_clock(args.recording)
    if args.output.exists():
        raise ValueError(f"Choose a new scan output path: {args.output}")
    config = load_config(args.config)
    layout = args.seat_rois
    rois = read_recorded_rois(layout, video_path, config) if layout else None
    seats = seat_session(rois, [])
    classes = config.get("target_classes") or ["person", "backpack", "handbag", "suitcase",
                                                "laptop", "cell phone", "book"]
    detector = VisionDetector(model_path=args.model or config.get("model", "yolo11n.pt"),
                              confidence=.12, image_size=int(config.get("image_size", 640)), device=args.device or config.get("device", "cpu"),
                              target_classes=[kind for kind in classes if kind != "chair"],
                              tracker=str(Path(__file__).with_name("review_botsort.yaml")))
    ownership = RecordedOwnership()
    frames = []
    with VideoSource(str(video_path)) as video, open_recorded_depth(video_path) as (read_depth, intrinsics):
        if rois and video.frame_size != (rois.reference_width, rois.reference_height):
            raise ValueError("Video frame size differs from the saved seat layout")
        for index, packet in enumerate(video.frames()):
            if index >= len(stamps):
                raise ValueError(f"{video_path}: video is longer than its frame log")
            seconds = (stamps[index] - stamps[0]) / 1000
            depth = read_depth(index) if read_depth else None
            result = detector.process_frame(packet.frame, args.recording.name, seconds, depth, intrinsics, frame_id=index)
            ownership.filter_tracks(result)
            if seats:
                seats.update(result, packet.frame)
            ownership.link_owners(result, packet.frame, rois)
            frames.append([item for item in result["detections"] if item.get("entity_id")])
            if (index + 1) % 600 == 0:
                print(f"{args.recording.name}: {index + 1}/{len(stamps)}", flush=True)
    if len(frames) != len(stamps):
        raise ValueError(f"{video_path}: video and frame log lengths differ")
    write_json(args.output, {"recording": str(args.recording.resolve()), "serial": serial,
                             "first_timestamp_ms": stamps[0], "frames": frames})
    print(f"Saved {args.output} ({len(frames)} frames)", flush=True)


def nearest(clock, stamp):
    right = min(bisect_left(clock, stamp), len(clock) - 1)
    left = max(0, right - 1)
    return min((left, right), key=lambda index: abs(clock[index] - stamp))


def shifted_clocks(specs, cam2_offset_ms):
    """A positive correction means the same Cam 2 frame belongs later on the common clock."""
    if not np.isfinite(cam2_offset_ms):
        raise ValueError("Cam 2 offset must be finite")
    return specs[0][1], [stamp + cam2_offset_ms for stamp in specs[1][1]]


def motion_profile(spec):
    """Measure frame-to-frame motion without relying on matching screen positions."""
    video, stamps, _, _ = spec
    values = []
    with closing_video(video) as capture:
        previous = None
        for index in range(len(stamps)):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{video}: missing RGB frame {index}")
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, 144))
            if previous is not None:
                delta = cv2.absdiff(gray, previous).astype(np.int16)
                values.append(np.log1p(np.maximum(delta - 9, 0).sum()))
            previous = gray
    clock = np.asarray(stamps)
    return (clock[:-1] + clock[1:]) / 2, np.asarray(values)


def motion_offsets(left, right, start, end, limit):
    """Report offsets that align strongly correlated motion in independent windows."""
    if not np.isfinite(limit) or not 20 <= limit <= 10000:
        raise ValueError("--max-offset-ms must be between 20 and 10000")
    step = 20
    first = max(start, left[0][0], right[0][0] + limit)
    last = min(end, left[0][-1], right[0][-1] - limit)
    offsets = np.arange(-int(limit // step), int(limit // step) + 1) * step
    results = []
    for begin in np.arange(first, last - 3000, 5000):
        times = np.arange(begin, min(last, begin + 5000), step)
        reference = np.interp(times, *left)
        if np.std(reference) < .35:
            continue
        reference -= reference.mean()
        samples = np.interp(times[None, :] - offsets[:, None], *right)
        samples -= samples.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(samples, axis=1)
        scores = (samples @ reference) / np.maximum(norm * np.linalg.norm(reference), 1e-9)
        best = np.argmax(scores)
        offset, peak = int(offsets[best]), float(scores[best])
        if 0 < best < len(offsets) - 1 and peak >= .65:
            results.append(((begin - start) / 1000, offset, peak))
    return results


def sync(args):
    specs = [read_clock(folder) for folder in args.recordings]
    if specs[0][3] == specs[1][3]:
        raise ValueError("Choose recordings from two different cameras")
    start = max(spec[1][0] for spec in specs)
    end = min(spec[1][-1] for spec in specs)
    results = motion_offsets(*(motion_profile(spec) for spec in specs), start, end, args.max_offset_ms)
    for begin, offset, score in results:
        print(f"At {begin:.1f}s: Cam 2 correction {offset:+d} ms, motion correlation {score:.2f}")
    offsets = [entry[1] for entry in results]
    if offsets:
        ordered = sorted(offsets)
        agreeing = max(([offset for offset in ordered if first <= offset <= first + 150] for first in ordered),
                       key=len)
        if len(agreeing) >= max(2, len(offsets) // 2 + 1):
            print(f"Review these frames with --cam2-offset-ms {round(float(np.median(agreeing)))}")
            return
    print("The motion windows do not agree. Identify the same visible event before selecting a correction.")


def paired_frames(clocks, fps):
    first, second = clocks
    start, end = max(first[0], second[0]), min(first[-1], second[-1])
    if start >= end or fps <= 0:
        raise ValueError("The recordings do not have an overlapping system-time interval")
    period = 1000 / fps
    for tick in range(int((end - start) / period) + 1):
        stamp = start + tick * period
        indexes = [nearest(clock, stamp) for clock in clocks]
        times = [clock[index] for clock, index in zip(clocks, indexes)]
        selected = [index if abs(time - stamp) <= period else None for index, time in zip(indexes, times)]
        if None not in selected and abs(times[0] - times[1]) > period:
            farther = int(abs(times[1] - stamp) >= abs(times[0] - stamp))
            selected[farther] = None
        yield tuple(selected)


def load_scan(path):
    scan_data = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = read_clock(Path(scan_data["recording"]))
    if (len(scan_data["frames"]) != len(expected[1])
            or scan_data.get("serial", expected[3]) != expected[3]
            or scan_data.get("first_timestamp_ms", expected[1][0]) != expected[1][0]):
        raise ValueError(f"Scan and capture clock lengths differ: {path}")
    return expected, scan_data["frames"]


def observed_entities(frames):
    result = defaultdict(dict)
    for index, detections in enumerate(frames):
        for item in detections:
            result[item["entity_id"]][index] = item["class_name"]
    return result


def shared_tracks(scans, groups):
    """Allocate each reviewed group one number, rejecting overlapping same-view fragments."""
    observed = [observed_entities(frames) for frames in scans]
    track = {}
    for number, group in enumerate(groups, 1):
        if len(group) != 2 or not any(group):
            raise ValueError("Each group needs two lists of reviewed track IDs")
        kinds = set()
        for view, ids in enumerate(group):
            used_frames = set()
            for identity in ids:
                match = observed[view].get(identity)
                key = view, identity
                if not match or key in track or used_frames.intersection(match):
                    raise ValueError(f"Unknown, reused or simultaneous track in Cam {view + 1}: {identity}")
                kinds.update(match.values())
                used_frames.update(match)
                track[key] = number
        if any(not compatible_kind(kind, other) for kind in kinds for other in kinds):
            raise ValueError(f"Reviewed group {number} mixes incompatible classes")
    next_number = len(groups) + 1
    for view, entities in enumerate(observed):
        for identity in entities:
            if (view, identity) not in track:
                track[view, identity] = next_number
                next_number += 1
    return track


class Owners:
    def __init__(self, tracks):
        self.tracks = tracks
        self.evidence = defaultdict(dict)
        self.reviewed = {}
        self.inherited = {}

    def update(self, pair):
        for view, detections in enumerate(pair):
            for item in detections:
                owner = item.get("owner_id")
                if item["class_name"] != "person" and owner is not None:
                    track = self.tracks[view, item["entity_id"]]
                    owner_track = self.tracks.get((view, owner))
                    if owner_track is not None:
                        self.evidence[track][view] = owner_track

    def owner_of(self, track):
        if track in self.reviewed:
            return self.reviewed[track]
        candidates = set(self.evidence.get(track, {}).values())
        if candidates:
            return next(iter(candidates)) if len(candidates) == 1 else None
        return self.inherited.get(track)

    def label(self, view, item):
        track = self.tracks[view, item["entity_id"]]
        owner = track if item["class_name"] == "person" else self.owner_of(track)
        return {**item, "stable_track_id": track, "owner_id": f"P{owner:03d}" if owner is not None else None}


def apply_edits(frames, edits):
    """Separate a reviewed identity switch and exclude verified false positives."""
    by_id = defaultdict(list)
    for edit in edits:
        first, last = edit["first"], edit["last"]
        intervals = by_id[edit["source"]]
        if not 0 <= first <= last < len(frames) or any(
                start <= last and first <= end for start, end, _ in intervals):
            raise ValueError("Reviewed correction intervals must be distinct and within the clip")
        intervals.append((first, last, edit.get("id")))

    def renamed(local, index):
        return next((updated for first, last, updated in by_id.get(local, ()) if first <= index <= last), local)

    return [[{**item, "entity_id": new, "owner_id": renamed(item.get("owner_id"), index)}
             for item in detections if (new := renamed(item["entity_id"], index)) is not None]
            for index, detections in enumerate(frames)]


def load_templates(video, entries, length):
    """Verify a reviewed stationary item around its reference location in each frame."""
    templates = {}
    if not entries:
        return templates
    with closing_video(video) as reference:
        for entry in entries:
            first, anchor, last = entry["first"], entry["frame"], entry["last"]
            if not 0 <= first <= anchor <= last < length or entry["id"] in templates:
                raise ValueError("Invalid reviewed reference interval or duplicate reference ID")
            reference.set(cv2.CAP_PROP_POS_FRAMES, anchor)
            ok, raw = reference.read()
            x1, y1, x2, y2 = entry["bbox"]
            if not ok or not (0 <= x1 < x2 <= raw.shape[1] and 0 <= y1 < y2 <= raw.shape[0]):
                raise ValueError("Could not read reviewed reference box")
            gray = cv2.cvtColor(raw[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if min(gray.shape) < 12 or gray.std() < 8:
                raise ValueError("Reviewed reference needs a textured item")
            templates[entry["id"]] = entry, gray
    return templates


def template_detection(gray, entry, reference):
    x1, y1, x2, y2 = entry["bbox"]
    left, top = max(0, x1 - 8), max(0, y1 - 8)
    search = gray[top:y2 + 8, left:x2 + 8]
    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED))
    if score < .82:
        return None
    x, y = left + dx, top + dy
    height, width = reference.shape
    return {"bbox": [x, y, x + width, y + height], "class_name": entry["kind"],
            "confidence": score, "entity_id": entry["id"], "owner_id": None}


def load_links(path, specs):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    captures = [{"serial": spec[3], "first_timestamp_ms": spec[1][0]} for spec in specs]
    if data["captures"] != captures:
        raise ValueError("Reviewed links belong to a different pair of recordings")
    return data


def prepare_segment(scan_paths, links_path):
    inputs = [load_scan(path) for path in scan_paths]
    specs, scans = zip(*inputs)
    if specs[0][3] == specs[1][3]:
        raise ValueError("Choose two recordings from different cameras")
    links = load_links(links_path, specs)
    groups = links.get("groups", [])
    scans = [apply_edits(frames, edits) for frames, edits in zip(scans, links.get("edits", [[], []]), strict=True)]
    templates = [load_templates(spec[0], entries, len(frames)) for spec, frames, entries in
                 zip(specs, scans, links.get("templates", [[], []]), strict=True)]
    catalog = [[*frames, *([{"class_name": entry["kind"], "entity_id": key}]
                           for key, (entry, _) in refs.items())] for frames, refs in zip(scans, templates)]
    tracks = shared_tracks(catalog, groups)
    kinds_by_track = defaultdict(set)
    for view, frames in enumerate(catalog):
        for key, observations in observed_entities(frames).items():
            kinds_by_track[tracks[view, key]].update(observations.values())
    return specs, scans, templates, tracks, kinds_by_track, links.get("verified_carries", [])


def continue_segment(previous, following, correspondences):
    """Map reviewed pair-local track numbers onto a common sequence namespace."""
    _, _, _, first_tracks, first_kinds, _ = previous
    specs, scans, templates, second_tracks, second_kinds, carries = following
    old_ids, new_ids = zip(*correspondences, strict=True) if correspondences else ((), ())
    if len(set(old_ids)) != len(old_ids) or len(set(new_ids)) != len(new_ids):
        raise ValueError("--same-track mappings must be one-to-one")
    first_to_second = dict(correspondences)
    for first, second in correspondences:
        if (first not in first_kinds or second not in second_kinds
                or any(not compatible_kind(a, b) for a in first_kinds[first] for b in second_kinds[second])):
            raise ValueError(f"Incompatible or unknown continuation {first}={second}")

    mapped = {second: first for first, second in correspondences}
    next_id = max(first_tracks.values(), default=0) + 1
    for second in sorted(second_kinds):
        if second not in mapped:
            mapped[second] = next_id
            next_id += 1
    tracks = {key: mapped[value] for key, value in second_tracks.items()}
    kinds = {mapped[key]: value for key, value in second_kinds.items()}
    carries = [{**carry, "item_track": mapped[carry["item_track"]],
                "person_track": mapped[carry["person_track"]]} for carry in carries]
    return (specs, scans, templates, tracks, kinds, carries), set(first_to_second)


def inherit_owners(previous, continuing_ids):
    return {track: owner for track in continuing_ids
            if (owner := previous.owner_of(track)) is not None and owner in continuing_ids}


def render_segment(writer, segment, fps, *, show_local=False, inherited=None, segment_name="", offset_ms=0):
    specs, scans, templates, tracks, kinds_by_track, carries = segment
    clocks = shifted_clocks(specs, offset_ms)
    previous_start = max(spec[1][0] for spec in specs)
    common_start = max(clock[0] for clock in clocks)
    # Reviewed carry times were captured on the original clock. Wait for both views.
    carry_shift_s = (previous_start + max(0, offset_ms) - common_start) / 1000
    width, height = 640, 480
    owners = Owners(tracks)
    owners.inherited = inherited or {}
    count = 0
    confirmations = []
    for carry in carries:
        start, end = carry["from_s"], carry["through_s"]
        owner, item = carry["person_track"], carry["item_track"]
        if (not np.isfinite([start, end]).all() or start < 0 or end - start < 2
                or kinds_by_track[owner] != {"person"} or not kinds_by_track[item]
                or "person" in kinds_by_track[item]):
            raise ValueError("A reviewed carry needs two observed seconds, a person and an item")
        confirmations.append((end + carry_shift_s, item, owner))
    confirmations.sort(reverse=True)
    cross_seen = [set(), set()]
    owners_seen = [set(), set()]
    skews = []
    cameras = [cv2.VideoCapture(str(spec[0])) for spec in specs]
    try:
        if not all(cap.isOpened() for cap in cameras):
            raise ValueError("Could not open both recording videos")
        last_indexes, last_images = [-1, -1], [None, None]
        for indexes in paired_frames(clocks, fps):
            skew_ms = abs(clocks[0][indexes[0]] - clocks[1][indexes[1]]) if None not in indexes else None
            if skew_ms is not None:
                skews.append(skew_ms)
            detections = [scan[index] if index is not None else [] for scan, index in zip(scans, indexes)]
            owners.update(detections)
            while confirmations and confirmations[-1][0] <= count / fps:
                _, item, owner = confirmations.pop()
                owners.reviewed[item] = owner
            panels = []
            for view, (video, index, items) in enumerate(zip(cameras, indexes, detections)):
                if index is not None:
                    if index != last_indexes[view]:
                        gap = index - last_indexes[view] - 1
                        if gap > 40:
                            video.set(cv2.CAP_PROP_POS_FRAMES, index)
                        else:
                            for _ in range(gap):
                                video.grab()
                        ok, raw = video.read()
                        if not ok:
                            raise ValueError(f"Could not read Cam {view + 1}, frame {index}")
                        last_indexes[view], last_images[view] = index, raw
                    raw = last_images[view]
                    items = list(items)
                    if templates[view]:
                        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                        drawn = {tracks[view, item["entity_id"]] for item in items}
                        for key, (entry, reference) in templates[view].items():
                            if entry["first"] <= index <= entry["last"] and tracks[view, key] not in drawn:
                                item = template_detection(gray, entry, reference)
                                if item is not None:
                                    items.append(item)
                                    drawn.add(tracks[view, key])
                    labels = [owners.label(view, item) for item in items]
                    cross_seen[view].update(item["stable_track_id"] for item in labels)
                    owners_seen[view].update((item["stable_track_id"], item["owner_id"]) for item in labels
                                             if item["class_name"] != "person" and item["owner_id"] is not None)
                    if show_local:
                        for item in labels:
                            item["class_name"] += f" [{item['entity_id']}]"
                    result = {"camera_id": f"Cam {view + 1}", "detections": labels, "seat_bindings": {}}
                    frame = VisionDetector.draw_detections(raw, result)
                    frame = cv2.resize(frame, (width, height))
                else:
                    frame = np.zeros((height, width, 3), np.uint8)
                panel = cv2.copyMakeBorder(frame, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 28, 32))
                if index is None:
                    cv2.putText(panel, "No synced frame", (211, 258), cv2.FONT_HERSHEY_SIMPLEX,
                                .7, (190, 190, 190), 1, cv2.LINE_AA)
                else:
                    cv2.putText(panel, f"Source #{index}", (490, 24), cv2.FONT_HERSHEY_SIMPLEX,
                                .54, (200, 210, 220), 1, cv2.LINE_AA)
                cv2.putText(panel, f"Cam {view + 1}   |   {segment_name}{count / fps:06.2f}s", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .62, (244, 244, 244), 1, cv2.LINE_AA)
                panels.append(panel)
            combined = cv2.hconcat(panels)
            combined = cv2.copyMakeBorder(combined, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(26, 28, 32))
            status = "Frame time gap: --" if skew_ms is None else f"Frame time gap: {skew_ms:.0f} ms"
            cv2.putText(combined, f"Cam 2 correction: {offset_ms:+g} ms   |   {status}   |   Owner ? = unconfirmed",
                        (12, height + 58), cv2.FONT_HERSHEY_SIMPLEX, .56, (244, 244, 244), 1, cv2.LINE_AA)
            writer.write(combined)
            count += 1
    finally:
        for capture in cameras:
            capture.release()
    print(f"{segment_name or 'Clip'}: {count} frames; tracks in both views: "
          f"{sorted(cross_seen[0] & cross_seen[1])}; item owners in both views: "
          f"{sorted(owners_seen[0] & owners_seen[1])}", flush=True)
    if skews:
        print(f"Cam 2 correction {offset_ms:+g} ms; paired {len(skews)}/{count}; "
              f"corrected clock difference p95 {np.percentile(skews, 95):.1f} ms, "
              f"max {max(skews):.1f} ms", flush=True)
    return count, owners


def write_review(output, segments, fps, show_local=False, continuing_ids=(), gap_s=None, offsets=None):
    temporary = output.with_suffix(".partial.mp4")
    if output.exists() or temporary.exists():
        raise ValueError("Choose a new output filename")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 548))
    if not writer.isOpened():
        raise ValueError(f"Could not open video writer: {temporary}")
    count = 0
    inherited = None
    try:
        for number, (segment, offset_ms) in enumerate(zip(segments, offsets or [0] * len(segments), strict=True), 1):
            if number > 1:
                slate = np.full((548, 1280, 3), (26, 28, 32), np.uint8)
                cv2.putText(slate, f"Recording gap: {gap_s:.1f}s", (365, 243),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.65, (245, 245, 245), 2, cv2.LINE_AA)
                cv2.putText(slate, "Reviewed identities continue in clip 2", (350, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, .9, (220, 220, 220), 2, cv2.LINE_AA)
                for _ in range(round(fps * 2)):
                    writer.write(slate)
                    count += 1
            frames, owners = render_segment(
                writer, segment, fps, show_local=show_local, inherited=inherited,
                segment_name=f"Clip {number}   |   " if len(segments) > 1 else "", offset_ms=offset_ms,
            )
            count += frames
            inherited = inherit_owners(owners, continuing_ids)
            if number < len(segments):
                print(f"Continuing confirmed item owners: {inherited}", flush=True)
    finally:
        writer.release()
    with closing_video(temporary) as check:
        if count == 0 or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not check.read()[0]:
            raise ValueError(f"Could not verify saved review: {temporary}")
    temporary.rename(output)
    print(f"Wrote {output}: {count} frames", flush=True)


def render(args):
    segment = prepare_segment(args.scans, args.links)
    write_review(args.output, [segment], min(spec[2] for spec in segment[0]), args.show_local,
                 offsets=[args.cam2_offset_ms])


def track_pair(value):
    try:
        first, second = map(int, value.split("="))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected FIRST=SECOND track numbers") from exc
    if first <= 0 or second <= 0:
        raise argparse.ArgumentTypeError("Track numbers must be positive")
    return first, second


def sequence(args):
    first = prepare_segment(args.scans[:2], args.links[0])
    second = prepare_segment(args.scans[2:], args.links[1])
    if tuple(spec[3] for spec in first[0]) != tuple(spec[3] for spec in second[0]):
        raise ValueError("Use the same two camera serials in the same order in both clips")
    first_end = min(clock[-1] for clock in shifted_clocks(first[0], args.cam2_offset_ms[0]))
    second_start = max(clock[0] for clock in shifted_clocks(second[0], args.cam2_offset_ms[1]))
    if second_start < first_end:
        raise ValueError("Use two non-overlapping clips in capture order")
    second, continuing = continue_segment(first, second, args.same_track)
    fps = min(spec[2] for segment in (first, second) for spec in segment[0])
    write_review(args.output, [first, second], fps, continuing_ids=continuing,
                 gap_s=(second_start - first_end) / 1000, offsets=args.cam2_offset_ms)


def rgbd_replay(args):
    """Track two saved RGB-D views with the live ownership pipeline."""
    from seat_roi import load_view_rois
    from shared_ownership import DualOwnership
    from stereo_geometry import load_calibration

    baseline_m = getattr(args, "baseline_m", None)
    if baseline_m is not None and not args.stereo:
        raise ValueError("--baseline-m requires --stereo with a relative RGB pose.")
    try:
        calibration = load_calibration(args.stereo, baseline_m=baseline_m) if args.stereo else None
    except FileNotFoundError as exc:
        raise ValueError(f"Stereo calibration file not found: {args.stereo}") from exc
    specs = [read_clock(folder) for folder in args.recordings]
    serials = [spec[3] for spec in specs]
    if len(set(serials)) != 2 or (calibration and set(serials) != set(calibration.serials)):
        raise ValueError("The recordings must belong to two different cameras matching the supplied calibration.")
    config = load_config(args.config)
    entries = getattr(args, "camera_seat_rois", None)
    layouts = load_view_rois(entries, serials, float(config.get("seat_min_overlap", .05))) if entries else None
    if calibration is None and layouts is None:
        raise ValueError("Supply --stereo or one --camera-seat-rois SERIAL=FILE per recording.")
    clocks = shifted_clocks(specs, args.cam2_offset_ms)
    fps = min(spec[2] for spec in specs)
    pairs = iter(paired_frames(clocks, fps))
    first = next(pairs)
    origin = min(clock[0] for clock in clocks)
    temporary = args.output.with_suffix(".partial.mp4")
    if args.output.exists() or temporary.exists():
        raise ValueError("Choose a new output filename")

    with ExitStack() as stack:
        videos = [stack.enter_context(closing_video(spec[0])) for spec in specs]
        rgbd = [stack.enter_context(open_recorded_depth(spec[0])) for spec in specs]
        for spec, video, (depth, intrinsics) in zip(specs, videos, rgbd, strict=True):
            if depth is None or intrinsics is None:
                raise ValueError(f"{spec[0].parent}: RGB-D replay needs a recording made with --depth.")
            if calibration is not None:
                calibration.check_profile(spec[3], intrinsics, spec[2])
            layout = (layouts or {}).get(spec[3])
            if layout and (layout.reference_width, layout.reference_height) != (intrinsics.width, intrinsics.height):
                raise ValueError(f"{spec[0]}: ROI layout resolution differs from the recording.")
            if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(spec[1]):
                raise ValueError(f"{spec[0]}: RGB frame count differs from the timing log.")
        detector = VisionDetector(model_path=args.model or config.get("model", "yolo11n.pt"),
                                  confidence=.12, image_size=int(config.get("image_size", 640)),
                                  device=args.device or config.get("device", "cpu"),
                                  target_classes=config.get("target_classes"))
        tracker = DualOwnership(serials, calibration=calibration, layouts=layouts)
        width, height = rgbd[0][1].width, rgbd[0][1].height
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (2 * width, height + 32))
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError(f"Could not open video writer: {temporary}")
        cursor = [0, 0]
        previews = [None, None]
        count = 0
        for pair in chain((first,), pairs):
            # Decode each original frame at most once, including frames between preview samples.
            while ready := [view for view, wanted in enumerate(pair) if wanted is not None and cursor[view] <= wanted]:
                view = min(ready, key=lambda i: clocks[i][cursor[i]])
                index = cursor[view]
                ok, frame = videos[view].read()
                if not ok:
                    raise ValueError(f"{specs[view][0]}: missing frame {index}.")
                depth, intrinsics = rgbd[view]
                pixels = depth(index)
                if frame.shape[:2] != pixels.shape:
                    raise ValueError(f"{specs[view][0]}: RGB and depth have different image dimensions.")
                stamp = (clocks[view][index] - origin) / 1000
                result = detector.process_frame(frame, f"Cam {view + 1}", stamp, pixels, intrinsics,
                                                serial_number=serials[view], frame_id=index)
                result["capture_monotonic_s"] = stamp
                tracker.update(frame, result)
                if index == pair[view]:
                    previews[view] = frame, result
                cursor[view] += 1
            panels = []
            for view, wanted in enumerate(pair):
                if wanted is None:
                    panels.append(np.zeros((height, width, 3), np.uint8))
                    continue
                frame, result = previews[view]
                drawn = detector.draw_detections(tracker.draw_seats(frame, result), result)
                panels.append(cv2.resize(drawn, (width, height)))
            combined = cv2.copyMakeBorder(cv2.hconcat(panels), 0, 32, 0, 0, cv2.BORDER_CONSTANT,
                                          value=(26, 28, 32))
            cv2.putText(combined, f"Shared RGB-D ownership  |  {count / fps:.2f}s", (12, height + 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .62, (240, 240, 240), 1, cv2.LINE_AA)
            writer.write(combined)
            count += 1
            if count % 300 == 0:
                print(f"Rendered {count} synchronized RGB-D frames", flush=True)
    with closing_video(temporary) as check:
        if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not check.read()[0]:
            raise ValueError(f"Could not verify saved replay: {temporary}")
    temporary.rename(args.output)
    print(f"Wrote {args.output}: {count} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    scan_mode = commands.add_parser("scan")
    scan_mode.add_argument("recording", type=Path)
    scan_mode.add_argument("--model")
    scan_mode.add_argument("--device")
    scan_mode.add_argument("--config", type=Path, default=CONFIG)
    scan_mode.add_argument("--seat-rois", type=Path)
    scan_mode.add_argument("--output", type=Path, required=True)
    sync_mode = commands.add_parser("sync", help="Estimate a signed Cam 2 correction from shared movement")
    sync_mode.add_argument("recordings", type=Path, nargs=2, metavar="RECORDING")
    sync_mode.add_argument("--max-offset-ms", type=float, default=3000)
    render_mode = commands.add_parser("render")
    render_mode.add_argument("scans", type=Path, nargs=2)
    render_mode.add_argument("--links", type=Path, help="Reviewed track correspondences for this capture pair")
    render_mode.add_argument("--show-local", action="store_true", help="Display scan IDs for visual review")
    render_mode.add_argument("--cam2-offset-ms", type=float, default=0, help="Signed correction to the Cam 2 clock")
    render_mode.add_argument("--output", type=Path, required=True)
    sequence_mode = commands.add_parser("sequence", help="Join two reviewed pairs and continue confirmed owners")
    sequence_mode.add_argument("scans", type=Path, nargs=4, metavar="SCAN")
    sequence_mode.add_argument("--links", type=Path, nargs=2, required=True)
    sequence_mode.add_argument("--same-track", type=track_pair, action="append", required=True, metavar="FIRST=SECOND")
    sequence_mode.add_argument("--cam2-offset-ms", type=float, nargs=2, default=[0, 0], metavar="MS",
                               help="Signed Cam 2 clock correction for each clip in order")
    sequence_mode.add_argument("--output", type=Path, required=True)
    rgbd = commands.add_parser("rgbd-replay", help="Replay two recorded RGB-D views with the live tracker")
    rgbd.add_argument("recordings", type=Path, nargs=2, metavar="RECORDING")
    rgbd.add_argument("--stereo", type=Path)
    rgbd.add_argument("--baseline-m", type=float, help="Measured RGB lens separation in metres for a relative RGB pose")
    rgbd.add_argument("--camera-seat-rois", action="append", metavar="SERIAL=FILE",
                      help="Use one ROI layout per recording, with or without stereo calibration")
    rgbd.add_argument("--output", type=Path, required=True)
    rgbd.add_argument("--cam2-offset-ms", type=float, default=0)
    rgbd.add_argument("--model")
    rgbd.add_argument("--device")
    rgbd.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    try:
        {"scan": scan, "sync": sync, "render": render, "sequence": sequence, "rgbd-replay": rgbd_replay}[args.mode](args)
    except (InputSourceError, OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

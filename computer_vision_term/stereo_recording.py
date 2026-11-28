"""Paired checkerboard video and the RGB profiles needed to calibrate it offline."""

from contextlib import contextmanager
from dataclasses import asdict
import json

import cv2


VIDEO_FPS = 6
MAX_SKEW_S = .080


def paired_frames(packets, serials):
    latest = {}
    for packet in packets:
        latest[packet.serial_number] = packet
        if all(s in latest for s in serials):
            pair = tuple(latest[s] for s in serials)
            stamps = [p.received_monotonic for p in pair]
            if abs(stamps[0] - stamps[1]) <= MAX_SKEW_S:
                latest.clear()
                yield pair
            else:
                del latest[serials[stamps.index(min(stamps))]]


@contextmanager
def new_recording(folder, pair, pattern, square_mm, rates, scales):
    height, width = pair[0].frame.shape[:2]
    if pair[1].frame.shape != pair[0].frame.shape:
        raise ValueError("Both RGB views must use the same resolution.")
    folder.mkdir(parents=True, exist_ok=False)
    path = str(folder / "views.avi")
    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), VIDEO_FPS, (2*width, height))
    try:
        if not video.isOpened():
            raise ValueError("OpenCV could not open the FFV1 lossless video writer.")
        profile = dict(version=1, serials=[p.serial_number for p in pair], fps=rates,
                       depth_scale_m=scales, rgb_intrinsics={p.serial_number: asdict(p.intrinsics) for p in pair},
                       inner_corners=list(pattern), square_mm=square_mm)
        with (folder / "setup.json").open("x", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, allow_nan=False)
        with (folder / "frames.jsonl").open("x", encoding="utf-8") as journal:
            yield video, journal
    finally:
        video.release()


def save_frame(video, journal, pair, marked):
    video.write(cv2.hconcat([p.frame for p in pair]))
    row = dict(host_s=[p.received_monotonic for p in pair],
               camera_frames=[p.frame_index for p in pair], marked=marked)
    print(json.dumps(row, allow_nan=False), file=journal, flush=True)


def read_setup(folder):
    with (folder / "setup.json").open(encoding="utf-8") as f:
        setup = json.load(f)
    if setup.get("version") != 1 or len(set(setup["serials"])) != 2 or len(setup["serials"]) != 2:
        raise ValueError("Expected a two-camera checkerboard recording.")
    return setup


def review_frames(folder, setup, every):
    """Yield marked pairs, or sample an unmarked video at regular frame intervals."""
    with (folder / "frames.jsonl").open(encoding="utf-8") as journal:
        rows = [json.loads(line) for line in journal]
    if not rows:
        raise ValueError("No pairs recorded. Start recording with R.")
    if every is None and not any(row["marked"] for row in rows):
        every = VIDEO_FPS
    if every is not None and every < 1:
        raise ValueError("--every must be a positive frame interval.")
    video = cv2.VideoCapture(str(folder / "views.avi"))
    try:
        if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows):
            raise ValueError("Video and frame log do not contain the same number of pairs.")
        left, right = [setup["rgb_intrinsics"][s] for s in setup["serials"]]
        for number, row in enumerate(rows, 1):
            if not video.grab():
                raise ValueError(f"Cannot read recorded pair {number}.")
            selected = (number - 1) % every == 0 if every is not None else row["marked"]
            if not selected:
                continue
            t1, t2 = row["host_s"]
            if not abs(t2 - t1) <= MAX_SKEW_S:
                raise ValueError(f"Recorded pair {number} exceeds the host timing limit.")
            ok, frame = video.retrieve()
            if (not ok or frame.shape[:2] != (left["height"], left["width"] + right["width"])
                    or left["height"] != right["height"]):
                raise ValueError(f"RGB frame {number} does not match the recorded profiles.")
            yield number, (frame[:, :left["width"]], frame[:, left["width"]:])
    finally:
        video.release()

"""Benchmark the unchanged detection pipeline on repeatable, saved input frames."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from detector import VisionDetector
from main import DEFAULT_CONFIG_PATH, load_config


def load_frames(source, limit):
    if source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            return [archive[key].copy() for key in sorted(archive.files)
                    if key.startswith("reference_")]
    capture = cv2.VideoCapture(str(source))
    frames = []
    try:
        while len(frames) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Video/image or calibration NPZ")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=16, help="Maximum saved video frames to replay")
    parser.add_argument("--output", required=True, type=Path, help="New JSON report including detections")
    args = parser.parse_args()
    if min(args.frames, args.samples) < 1 or args.warmup < 0:
        parser.error("frames/samples must be positive and warmup must be non-negative")
    if args.output.exists():
        parser.error("Choose a new output filename; existing evidence is never overwritten")
    frames = load_frames(args.source, args.samples)
    if not frames:
        parser.error(f"No frames found in {args.source}")
    config = load_config(args.config)
    detector = VisionDetector(model_path=config["model"], confidence=config["confidence"],
                              image_size=config["image_size"], device=config["device"],
                              target_classes=config["target_classes"],
                              compiled_nms=config.get("compiled_nms", False))
    for i in range(args.warmup):
        detector.process_frame(frames[i % len(frames)], "benchmark", 0.0)

    timings, stages, evidence = [], [], {}
    for i in range(args.frames):
        index = i % len(frames)
        started = time.perf_counter()
        result = detector.process_frame(frames[index], "benchmark", float(i))
        timings.append((time.perf_counter() - started) * 1000.0)
        stages.append(dict(detector.model.predictor.results[0].speed))
        if index not in evidence:
            evidence[index] = result["detections"]

    runtime = detector.model.predictor.model
    backend = getattr(runtime, "backend", runtime)
    summary = {"frames": len(timings), "mean_ms": float(np.mean(timings)),
               "median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
               "detector_fps": 1000.0 / float(np.mean(timings)),
               "mean_stages_ms": {key: float(np.mean([s[key] for s in stages])) for key in stages[0]}}
    report = {"source": str(args.source.resolve()), "config": config,
              "backend": type(backend).__name__, "device": str(runtime.device),
              "input_fp16": bool(runtime.fp16), "warmup": args.warmup,
              "input_shapes": [list(frame.shape) for frame in frames],
              "summary": summary, "wall_ms": timings, "detections": evidence}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps({"backend": report["backend"], **summary}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

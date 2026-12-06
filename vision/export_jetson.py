"""Build a Jetson-local TensorRT engine from a copy of the original weights."""

import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys


def build_engine(onnx_path, output):
    import onnx
    import tensorrt as trt

    if not trt.__version__.startswith("10."):
        raise RuntimeError("This builder is validated with JetPack's TensorRT 10.x.")
    metadata = {}
    for item in onnx.load(str(onnx_path)).metadata_props:
        try:
            metadata[item.key] = ast.literal_eval(item.value)
        except (ValueError, SyntaxError):
            metadata[item.key] = item.value
    if not metadata.get("names") or metadata.get("task") != "detect":
        raise ValueError("Expected an Ultralytics detection ONNX with class metadata.")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs != 1:
        raise ValueError("Expected one image input.")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 2
    profile = builder.create_optimization_profile()
    # Preserve rectangular letterboxing; do not reserve memory for unused 1280px inputs.
    shapes = ((1, 3, 32, 32), (1, 3, 480, 640), (1, 3, 640, 640))
    profile.set_shape(network.get_input(0).name, *shapes)
    if not profile:
        raise ValueError("Invalid TensorRT input profile.")
    config.add_optimization_profile(profile)
    print(f"Building FP16 TensorRT {trt.__version__}, min/opt/max={shapes}", flush=True)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT build failed; see the builder log.")
    metadata.setdefault("args", {}).update(dynamic=True, quantize=16)
    metadata["build_profile"] = {"min": shapes[0], "opt": shapes[1], "max": shapes[2]}
    header = json.dumps(metadata).encode("utf-8")
    with output.open("xb") as stream:
        stream.write(len(header).to_bytes(4, "little", signed=True))
        stream.write(header)
        stream.write(engine)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/jetson"))
    parser.add_argument("--onnx", type=Path, help="Reuse an existing dynamic Ultralytics ONNX")
    args = parser.parse_args()
    target = args.output_dir / (args.onnx.name if args.onnx else args.weights.name)
    output = target.with_suffix(".engine")
    if output.exists():
        parser.error("Engine already exists. Choose a new --output-dir to preserve it.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.onnx
    if onnx_path is None:
        if not args.weights.is_file():
            parser.error(f"Weights not found: {args.weights}")
        if target.exists() or target.with_suffix(".onnx").exists():
            parser.error("Export files already exist. Choose a new --output-dir to preserve them.")
        shutil.copy2(args.weights, target)
        # Release PyTorch and its CUDA memory before starting the TensorRT builder.
        subprocess.run([sys.executable, "-c",
                        "import sys; from ultralytics import YOLO; "
                        "YOLO(sys.argv[1]).export(format='onnx', imgsz=640, batch=1, "
                        "dynamic=True, simplify=True, opset=18, device='cpu')", str(target)], check=True)
        onnx_path = target.with_suffix(".onnx")
    build_engine(onnx_path, output)


if __name__ == "__main__":
    main()

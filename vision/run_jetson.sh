#!/usr/bin/env bash
set -euo pipefail

vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
jetson_env="$vision_dir/../.venv-jetson"
export LD_LIBRARY_PATH="$jetson_env/lib/python3.10/site-packages/nvidia/cu12/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export YOLO_CONFIG_DIR="$vision_dir/output/ultralytics"
export YOLO_AUTOINSTALL=false
cd "$vision_dir"

if [[ ! -x "$jetson_env/bin/python" ]]; then
    echo "Missing .venv-jetson. See the Jetson setup in README.md." >&2
    exit 1
fi

mode="${1:-main}"
if [[ $# -gt 0 ]]; then shift; fi
config_args=(--config "$vision_dir/config.jetson.json")
for argument in "$@"; do
    case "$argument" in
        --config|--config=*) config_args=(); break ;;
    esac
done
case "$mode" in
    main|benchmark)
        exec "$jetson_env/bin/python" "$mode.py" "$@" "${config_args[@]}"
        ;;
    multiview)
        if [[ "${1:-}" == "demo" ]]; then
            exec "$jetson_env/bin/python" multiview.py "$@"
        fi
        exec "$jetson_env/bin/python" multiview.py "$@" "${config_args[@]}"
        ;;
    board)
        exec "$jetson_env/bin/python" stereo_board.py "${config_args[@]}" "$@"
        ;;
    points)
        exec "$jetson_env/bin/python" stereo_points.py "$@" "${config_args[@]}"
        ;;
    export)
        exec "$jetson_env/bin/python" export_jetson.py "$@"
        ;;
    test)
        exec "$jetson_env/bin/python" -m unittest discover -s tests "$@"
        ;;
    *)
        echo "Usage: $0 {board|points|multiview|main|benchmark|export|test} [arguments]" >&2
        exit 2
        ;;
esac

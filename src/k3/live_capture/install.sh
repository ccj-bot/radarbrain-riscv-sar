#!/bin/sh
# Run in a checkout on K3; use the project's existing runtime and local model.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
release=$(CDPATH= cd -- "$here/../../.." && pwd)
live=${K3_LIVE_ROOT:-/root/k3-radar-live}
mkdir -p "$release/lib" "$release/bin" "$live/models" "$live/sessions"
sh "$here/../perf_lab/build_replay.sh" "$release/lib"
sh "$here/build_control.sh" "$release/lib"
g++ -O3 -std=c++17 -pthread "$release/src/acquisition/radar_stack/capture/dca_segment_receiver.cpp" -o "$release/bin/dca_segment_receiver"
if [ -n "${1:-}" ]; then
    test -f "$1"
    ln -sfnT "$(readlink -f "$1")" "$live/models/rect384.onnx"
fi
chmod +x "$here/run.sh"
ln -sfnT "$release" "$live/current"
ln -sfnT "$live/current/src/k3/live_capture/run.sh" "$live/run"
echo "$live/run --velocity-mps 1 --mode gray --frames 30"

#!/bin/sh
# Run the measured 3 cm preset on completed files. This wrapper installs nothing.
# Required: --libs DIR --nx-session DIR --velocity-mps VALUE --output NEW_DIR
# Optional: --fast-model /path/to/locally-derived-rect384.onnx, --display-every N
set -eu
lab=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$lab/env.sh"
export PYTHONPATH="$lab:$lab/../optimization_v2/app:$K3_ROOT/optimization_v2/app:$PYTHONPATH"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=4
exec python3 "$lab/replay_k3.py" --grid-spacing-m .03 --interp spline-cell --nx-engine energy32 \
    --footprint rvv --az-tile 16 --slots 3 "$@"

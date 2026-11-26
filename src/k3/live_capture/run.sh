#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$(readlink -f "$0")")" && pwd)
lab="$here/../perf_lab"
. "$lab/env.sh"
export PYTHONPATH="$lab:$here/../../acquisition:$lab/../optimization_v2/app:$K3_ROOT/optimization_v2/app:$PYTHONPATH"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=4
exec python3 -u "$here/live.py" "$@"

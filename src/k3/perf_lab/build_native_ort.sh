#!/bin/sh
# Optional: use only the headers and libraries of the already deployed release.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base="${K3_ROOT:-/root/radarbrain_k3_20261108}/runtime/vendor/root/usr"
out=${1:?choose a private output directory}
mkdir -p "$out"
g++ -O3 -std=c++17 -march=rv64gcv -mabi=lp64d -fPIC -shared -I"$base/include" "$src/ort_buffers.cpp" -L"$base/lib" -lspacemit_ep -lonnxruntime -o "$out/libort_buffers.so"

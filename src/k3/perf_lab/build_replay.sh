#!/bin/sh
# Build the five native libraries used by the default ADC/image/video replay path.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=${K3_ROOT:-/root/radarbrain_k3_20261108}
out=${1:?usage: sh build_replay.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
inc="$root/runtime/root/usr/include"
libs="$root/runtime/root/usr/lib/riscv64-linux-gnu"
set -- -O3 -std=c++17 -march=rv64gcv -mabi=lp64d -fPIC -shared
g++ "$@" -ffp-contract=off -fopenmp "$src/nx_front.cpp" -I"$inc" -L"$libs" -lfftw3_threads -lfftw3 -o "$out/libnx_front.so"
g++ "$@" -ffp-contract=off -fopenmp "$src/nx_remap.cpp" -o "$out/libnx_remap.so"
g++ "$@" -ffp-contract=off -fopenmp "$src/intensity_gray.cpp" -o "$out/libintensity.so"
g++ "$@" -ffp-contract=off -fopenmp "$src/palette_input.cpp" -I"$inc/opencv4" -L"$libs" -lopencv_core -lopencv_imgproc -o "$out/libpalette.so"
g++ "$@" "$src/scan_rvv.cpp" -o "$out/libscan.so"

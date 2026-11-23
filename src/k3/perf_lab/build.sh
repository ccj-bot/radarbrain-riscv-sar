#!/bin/sh
# Build only into the given directory. Uses the existing K3 release and headers.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=${K3_ROOT:-/root/radarbrain_k3_20261108}
out=${1:?usage: sh build.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
lib="$root/runtime/root/usr/lib/riscv64-linux-gnu"
inc="$root/runtime/root/usr/include"
png="$root/optimization_v5/runtime/root/usr/include/libpng16"
common="-O3 -std=c++17 -march=rv64gcv -mabi=lp64d -fPIC -shared"
g++ $common -ffp-contract=off -fopenmp "$src/bp_tiled.cpp" -o "$out/libbp_tiled.so"
g++ $common "$src/scan_rvv.cpp" -o "$out/libscan.so"
g++ $common -ffp-contract=off -fopenmp "$src/rd_frame.cpp" -I"$inc" -L"$lib" -lfftw3f_threads -lfftw3f -o "$out/librd.so"
for mode in float i8; do
  if [ "$mode" = float ]; then flag=; name=libpre_fast; else flag=-DK3_PERF_PIXEL_I8; name=libpre_i8; fi
  g++ $common -DK3_PERF_PREPROCESS $flag -I"$src" -I"$inc/opencv4" -I"$png" -L"$lib" \
    "$src/../optimization_v5/preprocess_file.cpp" -lopencv_core -lopencv_imgproc -l:libpng16.so.16 -o "$out/$name.so"
done
# Fixed geometry, sliding apertures and single-plane transport. Keep the same
# floating-point contraction policy as the comparison builds.
for spec in "bp_descriptor:libbp_descriptor" "v11_remap:libv11" "intensity_gray:libintensity" "nx_remap:libnx_remap" "rda_rolling:librda_rolling" "rda_guard:librda_guard"; do
  g++ $common -ffp-contract=off -fopenmp "$src/${spec%:*}.cpp" -o "$out/${spec#*:}.so"
done
g++ $common -ffp-contract=off -fopenmp "$src/range_native.cpp" -I"$inc" -L"$lib" -lfftw3_threads -lfftw3 -o "$out/librange_native.so"
g++ $common -ffp-contract=off -fopenmp "$src/nx_front.cpp" -I"$inc" -L"$lib" -lfftw3_threads -lfftw3 -o "$out/libnx_front.so"
for spec in "rda_descriptor:librda_descriptor" "inverse_lut:libinverse"; do
  g++ $common -ffp-contract=off -fopenmp "$src/${spec%:*}.cpp" -I"$inc" -L"$lib" -lfftw3f_threads -lfftw3f -o "$out/${spec#*:}.so"
done
g++ $common -ffp-contract=off -fopenmp "$src/palette_input.cpp" -I"$inc/opencv4" -L"$lib" -lopencv_core -lopencv_imgproc -o "$out/libpalette.so"

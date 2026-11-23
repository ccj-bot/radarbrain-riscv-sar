#!/bin/sh
# Optional private comparison build from an existing NX CPU source tree. No driver or service.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
nx=${1:?usage: build_nx_reference.sh NX_SOURCE EIGEN_INCLUDE LIBRARY_PATH}
eigen=${2:?}
dest=${3:?}
root=${K3_ROOT:-/root/radarbrain_k3_20261108}
inc="$root/runtime/root/usr/include";lib="$root/runtime/root/usr/lib/riscv64-linux-gnu"
test -f "$eigen/Eigen/Core"
test ! -e "$dest"
g++ -O3 -std=c++17 -march=rv64gcv -mabi=lp64d -fopenmp -fPIC -shared -DFFT_IMAGING_HAVE_OPENMP=1 \
  -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-z,defs \
  -I"$nx/include" -I"$eigen" -I"$inc" -I"$inc/opencv4" -I"${NX_OPENCV_EXTRA:-$inc/opencv4}" -L"$lib" "$here/nx_reference_bridge.cpp" \
  "$nx/src/core_pipeline.cpp" "$nx/src/fft_engine.cpp" "$nx/src/matrix_ops.cpp" "$nx/src/session.cpp" \
  "$nx/src/range_angle_imager.cpp" "$nx/src/spline_interp1.cpp" "$nx/src/spline_interp2.cpp" "$nx/src/image_writer.cpp" \
  -lfftw3 -lopencv_core -lopencv_imgproc -o "$dest"

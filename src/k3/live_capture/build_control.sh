#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src="$here/../../acquisition/fpga_udp/src"
dfp="$src/mmwaveDFP_2G"
ti="$dfp/ti/control/mmwavelink"
ex="$dfp/ti/example/mmWaveLink_SingleChip_NonOS_Example"
port="$dfp/FTDILib/SourceCode"
out=${1:?usage: build_control.sh LIB_DIRECTORY}
mkdir -p "$out"
obj=$(mktemp -d)
trap 'rm -f "$obj"/*.o; rmdir "$obj"' EXIT
set -- -O2 -fPIC -pthread -I"$here" -I"$ti" -I"$ti/include" -I"$ex" -I"$port" -I"$dfp/firmware" -I"$src/pevents"
for f in "$ti"/src/*.c "$ex"/*.c; do
    gcc -std=gnu11 "$@" -c "$f" -o "$obj/$(basename "$f").o"
done
for f in "$ex"/*.cpp "$port/mmwl_port_ftdi.cpp" "$src/pevents/pevents.cpp" "$here/ftdi_port.cpp" "$here/control.cpp"; do
    g++ -std=c++17 "$@" $(pkgconf --cflags libftdi1 libusb-1.0) -c "$f" -o "$obj/$(basename "$f").o"
done
g++ -shared -pthread -Wl,-z,defs "$obj"/*.o $(pkgconf --libs libftdi1 libusb-1.0) -o "$out/libk3radar.so"

# Source this file in the shell used to run the experiments.
export K3_ROOT=${K3_ROOT:-/root/radarbrain_k3_20261108}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$K3_ROOT/runtime/vendor/root/usr/lib/python3.14/dist-packages:$K3_ROOT/runtime/root/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
klib="$K3_ROOT/runtime/root/usr/lib/riscv64-linux-gnu"
export LD_LIBRARY_PATH="$K3_ROOT/runtime/vendor/root/usr/lib:$klib:$klib/blas:$klib/lapack${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_INTRA_THREAD_NUM=8 SPACEMIT_EP_INTER_THREAD_NUM=1
export OPENBLAS_NUM_THREADS=1
unset klib

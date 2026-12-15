#!/bin/bash
# Host side: run an aarch64 venv's Python under bare `qemu-aarch64 -L <rootfs>`, without proot. For in-process,
# thread-heavy jobs (stress_cache.py, the race job's threaded tests), which proot's ptrace layer slows by orders of
# magnitude (probe/gil_switch.py, README). Limits: the guest cannot start aarch64 child processes (no binfmt
# handler), and paths are host paths (qemu -L only redirects absolute paths that exist under the rootfs), so the
# venv's site-packages go on PYTHONPATH and the rootfs interpreter runs directly.
#   brun.sh <venv> <python args...>   (cwd: $AWD or the current dir; extra environment: AENV; CPU model: QCPU)
BASE=/tmp/sdim-arm64; R=$BASE/rootfs
V=$1; shift
cd "${AWD:-.}" || exit 2
exec env -i HOME=$HOME USER=$USER TERM=dumb PATH=/usr/bin:/bin LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 \
  LD_LIBRARY_PATH=/opt/rh/gcc-toolset-14/root/usr/lib64:/opt/rh/gcc-toolset-14/root/usr/lib \
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=$V/lib/python3.13/site-packages ${AENV:-} \
  $BASE/bin/qemu-aarch64 -cpu ${QCPU:-neoverse-n2} -L $R $R/opt/_internal/cpython-3.13.18/bin/python3.13 "$@"

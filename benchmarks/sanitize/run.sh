#!/bin/bash
# Run a command inside an instrumented venv with the matching sanitizer runtime preloaded.
# Usage: run.sh <variant> <cmd...>   (cwd: the checkout; python is the venv's)
set -uo pipefail
variant=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
D=${SAN_DIR:-/tmp/sdim-sanitize}
export PATH=$D/$variant/bin:$PATH VIRTUAL_ENV=$D/$variant
# numba's thread count is also sdim's (dem._thread_count): SAN_NUMBA_THREADS=4 runs the samplers' worker
# threads. A caller's NUMBA_NUM_THREADS is deliberately not inherited, so stray environments stay single-threaded.
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=${SAN_NUMBA_THREADS:-1} OPENBLAS_NUM_THREADS=1 SDIM_REQUIRE_NATIVE=1
export PYTHONMALLOC=malloc   # route CPython's small objects through ASan/TSan's allocator too
case $variant in
  asan)
    export LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)"
    export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=0:symbolize=1:detect_odr_violation=0}
    export UBSAN_OPTIONS=${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1} ;;
  tsan)
    export LD_PRELOAD="$(gcc -print-file-name=libtsan.so)"
    export TSAN_OPTIONS=${TSAN_OPTIONS:-halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=$here/tsan.supp:log_path=$D/logs/tsan/tsan} ;;
esac
exec nice -n 19 "$@"

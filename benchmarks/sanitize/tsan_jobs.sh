#!/bin/bash
# The TSan workload of the sanitizer audit: every test file that starts threads (with numba's thread
# count 1 and 4, so the samplers' own worker threads run too), the shared-Program stress, and
# shepherd's thread tests. Reports go to $D/logs/tsan/<job>.<pid>; a summary to $D/logs/tsan/jobs.tsv.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# ONLY=regex runs the matching jobs only; LOG_TAG=name logs to $D/logs/<name> instead of $D/logs/tsan.
D=${SAN_DIR:-/tmp/sdim-sanitize}; SRC=$(cd "$here/../.." && pwd); L=$D/logs/${LOG_TAG:-tsan}
mkdir -p "$L"; rm -f "$L"/*; : > "$L/jobs.tsv"
R=$here/run.sh
job() {  # job <name> <dir> <numba threads> <cmd...>
  name=$1 dir=$2 nt=$3; shift 3
  start=$(date +%s)
  ( cd "$dir" && SAN_NUMBA_THREADS=$nt \
    TSAN_OPTIONS="halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=$here/tsan.supp:log_path=$L/$name" \
    timeout 10800 "$R" tsan "$@" > "$L/$name.out" 2>&1 )
  rc=$?
  printf '%s\t%s\t%ss\t%s\n' "$name" "$rc" "$(( $(date +%s) - start ))" "$(grep -E '[0-9]+ (passed|failed)|checks=' "$L/$name.out" | tail -1)" >> "$L/jobs.tsv"
}
export -f job; export D SRC L R here
PT="python -P -m pytest -q -p no:cacheprovider --import-mode=append"
{
  for f in test_circuit_bulk test_dem_backward test_dem_fast_paths test_dem_fast test_dem_fault_count test_dem_fired \
           test_dem_postselect test_dem_sampler_compiled test_dem_sampler_dtype test_dem_sparse test_dem_table_sampler \
           test_frame_cache_threads test_jit_modes test_magic_sampler test_native_first_call test_shared_builds \
           test_native_compile test_frame_cache test_frame_packed test_tableau_runner; do
    echo "sdim_$f $SRC 1 $PT tests/$f.py"
  done
  for f in test_dem_fast_paths test_dem_sampler_compiled test_dem_postselect test_dem_bit_packed test_frame_sampler test_program; do
    echo "sdim_${f}_nt4 $SRC 4 $PT tests/$f.py"
  done
  STRESS_SCRIPT=${STRESS_SCRIPT:-$here/stress_cache.py}   # shared-Program and per-thread stress
  for s in 1234 7 99; do
    echo "stress_shared_$s /tmp 1 env STRESS_SHARED=1 python -P $STRESS_SCRIPT 40 $s"
    echo "stress_perthread_$s /tmp 1 env STRESS_SHARED=0 python -P $STRESS_SCRIPT 40 $s"
  done
  echo "shepherd_thread $SRC/shepherd 1 $PT tests -k thread"
  echo "shepherd_magic_exact_correction $SRC/shepherd 1 $PT tests/test_magic_exact_correction.py"
  echo "shepherd_pymatching_batch_nt4 $SRC/shepherd 4 $PT tests/test_pymatching_batch.py"
} | grep -E "^(${ONLY:-.*}) " | xargs -P "${P:-8}" -L 1 bash -c 'job "$@"' _
sort "$L/jobs.tsv" -o "$L/jobs.tsv"
cat "$L/jobs.tsv"
echo "reports: $(cat "$L"/*.[0-9]* 2>/dev/null | grep -c 'WARNING: ThreadSanitizer')"

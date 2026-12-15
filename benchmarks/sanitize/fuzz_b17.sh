#!/bin/bash
# Long public-API fuzz of b17 (fuzz_b17.py) under several configurations until a deadline.
# Usage: SAN_DIR=/tmp/sanitize-b17 UNTIL=<epoch seconds> P=<workers> fuzz_b17.sh <config>
#   configs: rel pure asan asan-sse2 asan-scalar tsan (venvs $SAN_DIR/<rel|pure|asan|tsan>)
# Worker w runs seeds w+1, w+1+P, ...; seed s always runs mode MODES[s % 4] with that mode's case
# count, so every config's out/<config>/<mode>-<seed>.txt pairs with the same file of any other
# config. Seed 0 is the bounds mode. fuzz_b17_compare.sh diffs them against pure.
set -u
here=$(cd "$(dirname "$0")" && pwd)
SAN_DIR=${SAN_DIR:-/tmp/sanitize-b17}
config=$1; UNTIL=${UNTIL:?}; P=${P:-4}
out=$SAN_DIR/fuzz17/$config; mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=$SAN_DIR/numbacache-$config
# Hostile sizes make either backend allocate (lazily, so the node's OOM killer would end it): cap
# one allocation at 2 GiB under the sanitizers (refused like a Release std::bad_alloc, instead of
# ASan's fatal allocation-size-too-big) and the address space at 6 GiB for rel and pure.
ASAN_OPTS="detect_leaks=0:halt_on_error=1:abort_on_error=0:symbolize=1:detect_odr_violation=0:allocator_may_return_null=1:max_allocation_size_mb=2048"
TSAN_OPTS="halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=$here/tsan.supp:allocator_may_return_null=1:max_allocation_size_mb=2048"
export ASAN_OPTS TSAN_OPTS
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
MEM_WAIT=$((18 << 30)); RSS_KILL_KB=${RSS_KILL_KB:-$((3 << 20))}
export CG MEM_WAIT RSS_KILL_KB
tree_rss() {  # RSS in kB of process $1 and its descendants
  local pids=$1 next=$1 kids
  while [ -n "$next" ]; do kids=$(pgrep -P "$(echo $next | tr ' ' ,)" | tr '\n' ' '); pids="$pids $kids"; next=$kids; done
  ps -o rss= -p "$(echo $pids | tr ' ' ,)" 2>/dev/null | awk '{s += $1} END {print s + 0}'
}
watch_rss() {  # kill the tree of $1 when its RSS passes RSS_KILL_KB; mark the output file $2
  while kill -0 "$1" 2>/dev/null; do
    if [ "$(tree_rss "$1")" -gt "$RSS_KILL_KB" ]; then
      echo "RSSKILL over $RSS_KILL_KB kB (harness cap, not a finding)" >> "$2"; pkill -KILL -P "$1"; kill -KILL "$1"; return
    fi
    sleep 2
  done
}
one() {  # one <seed>
  s=$1; modes=(dem decode hostile reent); cases=(12 6 3 6)
  if [ "$s" = 0 ]; then mode=bounds n=0; else mode=${modes[$((s % 4))]} n=${cases[$((s % 4))]}; fi
  f=$out/$mode-$s.txt
  cmd=(python -P "$here/fuzz_b17.py" "$mode" "$n" "$s")
  while [ "$(cat $CG)" -gt "$MEM_WAIT" ]; do sleep 30; done   # the node's user cgroup above 18 GiB
  start=$(date +%s)
  run_config "${cmd[@]}" &
  pid=$!; watch_rss "$pid" "$f" & wpid=$!
  wait "$pid"; rc=$?; kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  grep -q '^RSSKILL' "$f" && rc=RSSKILL
  printf '%s\t%s\t%s\t%ss\t%s\n' "$config" "$mode-$s" "$rc" "$(( $(date +%s) - start ))" "$(wc -l < "$f")" >> "$out/runs.tsv"
}
run_config() {
  cmd=("$@")
  case $config in
    rel) (cd /tmp && ulimit -v 6291456 && SDIM_REQUIRE_NATIVE=1 nice -n 19 "$SAN_DIR/rel/bin/${cmd[@]}") > "$f" 2>&1 ;;
    pure) (cd /tmp && ulimit -v 6291456 && SDIM_NO_NATIVE=1 nice -n 19 "$SAN_DIR/pure/bin/${cmd[@]}") > "$f" 2>&1 ;;
    asan) (cd /tmp && ASAN_OPTIONS=$ASAN_OPTS nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    asan-sse2) (cd /tmp && ASAN_OPTIONS=$ASAN_OPTS SDIM_NATIVE_ISA=sse2 nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    asan-scalar) (cd /tmp && ASAN_OPTIONS=$ASAN_OPTS SDIM_NATIVE_ISA=scalar nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    tsan) (cd /tmp && TSAN_OPTIONS=$TSAN_OPTS nice -n 19 "$here/run.sh" tsan "${cmd[@]}") > "$f" 2>&1 ;;
  esac
}
worker() {
  w=$1; s=$((w + 1))
  [ "$w" = 0 ] && one 0
  while [ "$(date +%s)" -lt "$UNTIL" ]; do one $s; s=$((s + P)); done
}
for w in $(seq 0 $((P - 1))); do worker "$w" & done
wait
echo "fuzz17 $config done $(date)"

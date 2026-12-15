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
one() {  # one <seed>
  s=$1; modes=(dem decode hostile reent); cases=(12 6 3 6)
  if [ "$s" = 0 ]; then mode=bounds n=0; else mode=${modes[$((s % 4))]} n=${cases[$((s % 4))]}; fi
  f=$out/$mode-$s.txt
  cmd=(python -P "$here/fuzz_b17.py" "$mode" "$n" "$s")
  start=$(date +%s)
  case $config in
    rel) (cd /tmp && SDIM_REQUIRE_NATIVE=1 nice -n 19 "$SAN_DIR/rel/bin/${cmd[@]}") > "$f" 2>&1 ;;
    pure) (cd /tmp && SDIM_NO_NATIVE=1 nice -n 19 "$SAN_DIR/pure/bin/${cmd[@]}") > "$f" 2>&1 ;;
    asan) (cd /tmp && nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    asan-sse2) (cd /tmp && SDIM_NATIVE_ISA=sse2 nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    asan-scalar) (cd /tmp && SDIM_NATIVE_ISA=scalar nice -n 19 "$here/run.sh" asan "${cmd[@]}") > "$f" 2>&1 ;;
    tsan) (cd /tmp && TSAN_OPTIONS="halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=$here/tsan.supp" \
           nice -n 19 "$here/run.sh" tsan "${cmd[@]}") > "$f" 2>&1 ;;
  esac
  printf '%s\t%s\t%s\t%ss\t%s\n' "$config" "$mode-$s" "$?" "$(( $(date +%s) - start ))" "$(wc -l < "$f")" >> "$out/runs.tsv"
}
worker() {
  w=$1; s=$((w + 1))
  [ "$w" = 0 ] && one 0
  while [ "$(date +%s)" -lt "$UNTIL" ]; do one $s; s=$((s + P)); done
}
for w in $(seq 0 $((P - 1))); do worker "$w" & done
wait
echo "fuzz17 $config done $(date)"

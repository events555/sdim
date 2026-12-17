#!/bin/bash
# Host side: benchmarks/fingerprints.py --check, split per (mode, q) into parallel processes inside the
# emulated rootfs. Same modes as --all-modes: "native <best>" (SDIM_NATIVE_ISA=<best>) and "numba"
# (SDIM_NO_NATIVE=1) at every q, the other ISAs at --isa-q (2 3 65537 2147483629).
#   run_fp.sh <venv> <src> <outdir> <nproc> <modes...>   mode = neon | scalar | numba
# Each process: <outdir>/<mode>-q<q>.log, values in <outdir>/dump-<mode>/q<q>/.
set -uo pipefail
V=$1; SRC=$2; OUT=$3; N=$4; shift 4
T=$(dirname "$(readlink -f "$0")")
mkdir -p $OUT
export V SRC OUT T
jobs=()
# heaviest dimensions first (QS overrides the list, e.g. QS=2 to warm numba's cache)
for q in ${QS:-65537 1000003 2147483629 7 5 3 2}; do
  for m in "$@"; do
    case $m in
      scalar) case $q in 2|3|65537|2147483629) ;; *) continue ;; esac ;;
    esac
    jobs+=("$m:$q")
  done
done
one() {
  m=${1%%:*}; q=${1##*:}; s=$(date +%s)
  case $m in
    numba) e="SDIM_NO_NATIVE=1" ;;
    *) e="SDIM_NATIVE_ISA=$m" ;;
  esac
  [ -n "${XENV:-}" ] && e="$e $XENV"
  mkdir -p $OUT/dump-$m/q$q
  AWD=$SRC AENV="$e" nice -n 19 $T/arun.sh $V/bin/python -P benchmarks/fingerprints.py --quiet \
      --check benchmarks/fingerprints.json --q $q --dump $OUT/dump-$m/q$q > $OUT/$m-q$q.log 2>&1
  rc=$?
  # proot exits with the status of the last process to end, so a main process that died before a child
  # (e.g. fingerprints' spawn worker) can show rc=0. The status comes from the "check against" line
  # (results.sh): none, or changed, missing or new keys, is a failure.
  . $T/results.sh || return 1
  rc=$(fingerprint_status $OUT/$m-q$q.log $rc)
  echo "$m q=$q rc=$rc $(( $(date +%s) - s ))s $(grep '^check against' $OUT/$m-q$q.log | sed 's/.*json: //')" >> $OUT/summary.txt
}
export -f one
printf '%s\n' "${jobs[@]}" | xargs -P $N -I{} bash -c 'one {}'

#!/bin/bash
# Host side, on a login/compute node: run pytest files of the checkout inside the emulated rootfs,
# one process per file, N at a time, against the wheel installed in venv V (python -P,
# --import-mode=append: the installed wheel is tested, not the checkout).
#   run_tests.sh <venv> <src> <outdir> <nproc> <env, e.g. SDIM_REQUIRE_NATIVE=1> <file>...
# Writes <outdir>/<file>.log and a summary line per file into <outdir>/summary.txt.
set -uo pipefail
V=$1; SRC=$2; OUT=$3; N=$4; ENVS=$5; shift 5
T=$(dirname "$(readlink -f "$0")")
mkdir -p $OUT
export V SRC OUT ENVS T
one() {
  f=$1; b=$(basename $f .py); s=$(date +%s)
  AWD=$SRC AENV="$ENVS" nice -n 19 $T/arun.sh $V/bin/python -P -m pytest -q -p no:cacheprovider \
      --import-mode=append --durations=5 $f > $OUT/$b.log 2>&1
  rc=$?
  last=$(grep -E "(passed|failed|error|skipped|no tests ran)" $OUT/$b.log | tail -1)
  # proot can exit 0 although pytest failed: the status comes from pytest's summary line (results.sh).
  . $T/results.sh || return 1
  rc=$(pytest_status $OUT/$b.log $rc 1 empty-ok)   # one file: a file without tests passes
  echo "$b rc=$rc $(( $(date +%s) - s ))s $last" >> $OUT/summary.txt
}
export -f one
printf '%s\n' "$@" | xargs -P $N -I{} bash -c 'one {}'

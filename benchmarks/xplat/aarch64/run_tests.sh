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
  # proot exits with the status of the last process to end; no pytest summary line is a failure.
  grep -qE "^(=+ )?[0-9]+ (passed|failed|error|skipped)|no tests ran" <<< "$(tail -n 1 $OUT/$b.log)" || [ $rc -ne 0 ] || rc=99
  echo "$b rc=$rc $(( $(date +%s) - s ))s $last" >> $OUT/summary.txt
}
export -f one
printf '%s\n' "$@" | xargs -P $N -I{} bash -c 'one {}'

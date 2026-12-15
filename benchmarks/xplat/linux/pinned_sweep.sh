#!/bin/bash
# The b12a validation sweep's pytest jobs (tools/worker.sh, job kind "t") for one wheel of container
# <name>, in a venv with the sweep's pins (requirements-val.txt, stim included; cibw_inner.sh pinnedvenv):
# one process per test file of tests/ and shepherd/tests/, from the checkout (/project, shepherd files
# from /project/shepherd), `python -P -m pytest -q -p no:cacheprovider --import-mode=append <file>`,
# with the sweep's environment. MODE native (default): SDIM_REQUIRE_NATIVE=1; numba: SDIM_NO_NATIVE=1.
# At most P jobs at once (default 12), longest first by the sweep's timings (SWEEP, default b12a).
# Compare afterwards with compare_sweep.py.
#   pinned_sweep.sh <name> <id>
set -uo pipefail
NAME=$1; id=$2
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
P=${P:-12}; MODE=${MODE:-native}; SWEEP=${SWEEP:-b12a}
v=${id%%-*}
L=$XBASE/c/$NAME/log/pinned-$v-$MODE; mkdir -p "$L"
W="$S/cibw.sh $NAME"
R=$XBASE/c/$NAME/rootfs
[ -d "$R/tmp/cibw-pinned-$id/venv" ] || $W pinnedvenv "$id" > "$L/pinnedvenv.log" 2>&1 || { echo "pinnedvenv $id failed"; exit 1; }
case $MODE in
  native) ENVM="SDIM_REQUIRE_NATIVE=1"; CHECK='assert b._native() is not None' ;;
  numba) ENVM="SDIM_NO_NATIVE=1"; CHECK='assert b._native() is None' ;;
  *) echo "MODE native or numba"; exit 2 ;;
esac
SWEEPENV="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0"
$W run "$id" pinned env -u SDIM_REQUIRE_NATIVE $ENVM sh -c "cd /tmp && python -P -c 'import sdim, shepherd, sdim._backend as b; print(sdim.__file__, shepherd.__file__); assert \"/site-packages/\" in sdim.__file__ and \"/site-packages/\" in shepherd.__file__; $CHECK; print(b.report())'" > "$L/where.log" 2>&1 \
  || { echo "$id: check failed"; cat "$L/where.log"; exit 1; }
cat "$L/where.log"

secs() {  # the sweep's time for job t:<mode>:<file>, or a large number
  local f=$HOME/sdim-wp7-val/val/$SWEEP/results/t__${MODE}__${1//\//_}
  [ -f "$f" ] && sed -n 's/.* secs=\([0-9]*\) .*/\1/p' "$f" || echo 100000
}
: > "$L/jobs.tsv"
for f in $(cd "$R/project" && ls tests/test_*.py shepherd/tests/test_*.py); do
  if [[ $f == shepherd/* ]]; then wd=/project/shepherd t=${f#shepherd/}; else wd=/project t=$f; fi
  printf '%s\t%s\tt__%s__%s\t%s run %s pinned env -u SDIM_REQUIRE_NATIVE %s %s sh -c "cd %s && python -P -m pytest -q -p no:cacheprovider --import-mode=append %s"\n' \
    "$(secs "$f")" "$f" "$MODE" "${f//\//_}" "$W" "$id" "$ENVM" "$SWEEPENV" "$wd" "$t" >> "$L/jobs.tsv"
done
s=$(date +%s)
sort -t$'\t' -k1,1nr "$L/jobs.tsv" | cut -f3- | "$S/jobs.sh" "$L" "$P"
echo "all $(wc -l < "$L/jobs.tsv") jobs done in $(( $(date +%s) - s )) s" >> "$L/summary.txt"
tail -1 "$L/summary.txt"

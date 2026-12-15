#!/bin/bash
# The test step of cibuildwheel for every wheel of container <name> (after build_all.sh), as the
# workflow's `binary` job runs it on ubuntu-latest, plus extra coverage:
#   1. per id: cibuildwheel's test venv (testvenv), then an assertion that sdim and sdim._native are
#      imported from the venv's site-packages (python -P), then
#   2. cp311, cp312, cp314: the default test-command, all items joined by " && " as cibuildwheel does;
#      cp313 (the override): items 1 and 2, then (FULL=1, default) items 3 and 4 joined by " && " in one
#      process, as CI runs them (fingerprints --all-modes --dump, then the test suite without
#      test_tomography.py), or (FULL=0) item 3 alone; and item 4 split into CHUNKS jobs with chunkplug
#      (CHUNKS=0: none), which reorders the tests (it found D1);
#   3. EXTRA=1: in the cp311/cp312/cp314 venvs, pymatching + shepherd --no-deps, then the cp313
#      fingerprint command (--dump /project/fingerprint-dump-<id>).
# At most P jobs at once (default 16). Logs: $XBASE/c/<name>/log/tests/.
#   test_wheels.sh <name> [ids...]
set -uo pipefail
NAME=$1; shift
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
P=${P:-16}; CHUNKS=${CHUNKS:-12}; EXTRA=${EXTRA:-1}; FULL=${FULL:-1}
IDS=("$@"); [ ${#IDS[@]} -gt 0 ] || IDS=(cp311-manylinux_x86_64 cp312-manylinux_x86_64 cp313-manylinux_x86_64 cp314-manylinux_x86_64)
L=$XBASE/c/$NAME/log/tests; mkdir -p "$L"
W="$S/cibw.sh $NAME"
WHERE='import sdim, sdim._native; print(sdim.__file__); print(sdim._native.__file__); assert "/site-packages/" in sdim.__file__ and "/site-packages/" in sdim._native.__file__'
FP='python -P /project/benchmarks/fingerprints.py --check /project/benchmarks/fingerprints.json --all-modes --dump'

for id in "${IDS[@]}"; do
  v=${id%%-*}
  [ -d "$XBASE/c/$NAME/rootfs/tmp/cibw-test-$id/venv" ] || $W testvenv "$id" > "$L/testvenv-$v.log" 2>&1 || { echo "testvenv $id failed"; exit 1; }
  $W run "$id" ci python -P -c "$WHERE" > "$L/where-$v.log" 2>&1 || { echo "$id: sdim not from site-packages"; cat "$L/where-$v.log"; exit 1; }
  if [ "$v" = cp313 ]; then
    $W test "$id" 1 2 > "$L/test-$v-items12.log" 2>&1 || { echo "$id items 1-2 failed"; exit 1; }
  elif [ "$EXTRA" = 1 ]; then
    $W run "$id" ci sh -c 'pip install pymatching && pip install --no-deps /project/shepherd' > "$L/extra-venv-$v.log" 2>&1 || { echo "$id extra venv failed"; exit 1; }
  fi
done

{
  for id in "${IDS[@]}"; do
    v=${id%%-*}
    if [ "$v" = cp313 ]; then
      if [ "$FULL" = 1 ]; then printf 'full-%s\t%s test %s 3 4\n' "$v" "$W" "$id"
      else printf 'fp-%s\t%s test %s 3\n' "$v" "$W" "$id"; fi
      for ((i = 0; i < CHUNKS; i++)); do printf 'item4-%s-%02d\t%s chunk %s 4 %d/%d\n' "$v" $i "$W" "$id" $i "$CHUNKS"; done
    else
      printf 'test-%s\t%s test %s\n' "$v" "$W" "$id"
      [ "$EXTRA" = 1 ] && printf 'fp-%s\t%s run %s ci %s /project/fingerprint-dump-%s\n' "$v" "$W" "$id" "$FP" "$v"
    fi
  done
} | sort > "$L/jobs.tsv"
# longest first: cp313 items 3+4, fingerprints, then the chunks, then the short default commands
{ grep '^full-' "$L/jobs.tsv"; grep '^fp-' "$L/jobs.tsv"; grep '^item4-' "$L/jobs.tsv"; grep '^test-' "$L/jobs.tsv"; } > "$L/jobs.ordered.tsv"
s=$(date +%s)
"$S/jobs.sh" "$L" "$P" < "$L/jobs.ordered.tsv"
echo "all jobs done in $(( $(date +%s) - s )) s" >> "$L/summary.txt"

#!/bin/bash
# Everything for one WP7 snapshot, in the order and with the process counts used on login15 (at most 16
# processes; few containers at a time, because /tmp is a tmpfs charged to the user's cgroup):
#   1. host_ref.sh (host build's fingerprints + dump) and job `pure`, next to build_all.sh <tag>-ci
#      (the four wheels as GitHub builds them: no SOURCE_DATE_EPOCH, CMAKE_BUILD_PARALLEL_LEVEL=8);
#   2. inspect_wheels.sh, test_wheels.sh (P=14: default test-commands, the cp313 override with items 3
#      and 4 joined as CI runs them, item 4 split in 12, fingerprints of the other wheels), compare_dumps.sh;
#   3. pinned_sweep.sh cp312 (P=12) and, if the sweep's results are complete, compare_sweep.py;
#   4. job `no-compiler` next to job `source` and the reproducibility pair <tag>-r1, <tag>-r2
#      (SOURCE_DATE_EPOCH = commit time, CMAKE_BUILD_PARALLEL_LEVEL=6), then zipdiff.py.
# Each finished container's logs, job dir, outputs (wheels, sdist, dumps) go to $EVID (mode 700), then the
# container is deleted (KEEP=1 keeps them). Progress: $XBASE/logs/<tag>/run_all.log.
#   run_all.sh <tag> <dist dir with repo.tar.gz, wheels/native/*.whl>
set -uo pipefail
TAG=$1; D=$(readlink -f "$2"); SRC=$D/repo.tar.gz
S=$(dirname "$(readlink -f "$0")")
XBASE=${XBASE:-/tmp/sdim-xlinux}; export XBASE
EVID=${EVID:-/pscratch/sd/s/sohan100/sdim-xlinux-evidence/$TAG}
VAL=${VAL:-$HOME/sdim-wp7-val/val}
L=$XBASE/logs/$TAG; mkdir -p "$L"; mkdir -p -m 700 "$EVID"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# git archive dates every member with the commit time
EPOCH=$(python3 -c "import sys, tarfile; print(max(m.mtime for m in tarfile.open(sys.argv[1])))" "$SRC")
log() { echo "$(date -Is) $*" | tee -a "$L/run_all.log"; }
archive() {  # <container name>
  local c=$XBASE/c/$1 x d
  ( umask 077; mkdir -p "$EVID/$1"
    for x in log job rootfs.env; do [ -e "$c/$x" ] && cp -a "$c/$x" "$EVID/$1/"; done
    [ -d "$c/rootfs/output" ] && cp -a "$c/rootfs/output" "$EVID/$1/"
    for d in "$c/rootfs/home/runner/work/sdim/sdim/dist" "$c/rootfs/__w/sdim/sdim/dist"; do [ -d "$d" ] && cp -a "$d" "$EVID/$1/"; done
    ls -d "$c"/rootfs/project/fingerprint-dump* > /dev/null 2>&1 && tar -czf "$EVID/$1/fingerprint-dumps.tar.gz" -C "$c/rootfs/project" $(cd "$c/rootfs/project" && ls -d fingerprint-dump*) )
  [ "${KEEP:-0}" = 1 ] || { chmod -R u+rwX "$c" 2>/dev/null; rm -rf "$c"; }
  log "archived $1"
}
log "start $TAG src $SRC ($(sha256sum "$SRC" | cut -c1-16)) commit $(cat "$D/COMMIT" 2>/dev/null) epoch $EPOCH"

"$S/host_ref.sh" "$D" "$TAG" > "$L/host_ref.out" 2>&1 & HOST=$!
( "$S/run_job.sh" pure "$SRC" "$TAG-pure" > "$L/job-pure.out" 2>&1; log "job pure rc=$?"; archive "$TAG-pure" ) & PURE=$!
JOBS=8 "$S/build_all.sh" "$TAG-ci" "$SRC" > "$L/build-ci.out" 2>&1; log "build $TAG-ci rc=$?"
wait $PURE

"$S/inspect_wheels.sh" "$XBASE/c/$TAG-ci/rootfs/output/"*.whl "$D"/wheels/native/*.whl > "$L/inspect.txt" 2>&1; log "inspect rc=$?"
P=14 "$S/test_wheels.sh" "$TAG-ci" > "$L/test-ci.out" 2>&1; log "tests rc=$?"
wait $HOST; log "host_ref rc=$? $(grep '^modes: ' "$XBASE/host-$TAG/fp-allmodes.log")"
"$S/compare_dumps.sh" "$XBASE/host-$TAG/fp-dump" "$XBASE/c/$TAG-ci/rootfs/project/"fingerprint-dump* > "$L/dumps.txt" 2>&1; log "dumps rc=$?"

P=12 SWEEP=$TAG "$S/pinned_sweep.sh" "$TAG-ci" cp312-manylinux_x86_64 > "$L/pinned.out" 2>&1; log "pinned sweep rc=$?"
if [ "$(ls "$VAL/$TAG/results" 2>/dev/null | wc -l)" -ge "$(grep -c -v -x -E "barrier|" "$VAL/$TAG/jobs.txt" 2>/dev/null || echo 1)" ]; then
  python3 "$S/compare_sweep.py" "$XBASE/c/$TAG-ci/log/pinned-cp312-native" "$VAL/$TAG/results" native > "$L/sweep-compare.txt" 2>&1
  log "compare_sweep rc=$?"
else
  log "sweep $TAG not complete: run compare_sweep.py later on $EVID/$TAG-ci/log/pinned-cp312-native"
fi
archive "$TAG-ci"

( "$S/run_job.sh" no-compiler "$SRC" "$TAG-nocc" > "$L/job-nocc.out" 2>&1; log "job no-compiler rc=$?"; archive "$TAG-nocc" ) & NOCC=$!
"$S/run_job.sh" source "$SRC" "$TAG-source" > "$L/job-source.out" 2>&1; log "job source rc=$?"; archive "$TAG-source"
for r in r1 r2; do
  SOURCE_DATE_EPOCH=$EPOCH JOBS=6 "$S/build_all.sh" "$TAG-$r" "$SRC" > "$L/build-$r.out" 2>&1; log "build $TAG-$r rc=$?"
done
for v in 311 312 313 314; do
  python3 "$S/zipdiff.py" "$XBASE/c/$TAG-r1/rootfs/output/"*cp$v-cp$v-*.whl "$XBASE/c/$TAG-r2/rootfs/output/"*cp$v-cp$v-*.whl | tail -2
  python3 "$S/zipdiff.py" "$EVID/$TAG-ci/output/"*cp$v-cp$v-*.whl "$XBASE/c/$TAG-r1/rootfs/output/"*cp$v-cp$v-*.whl | tail -2
done > "$L/repro.txt" 2>&1
archive "$TAG-r1"; archive "$TAG-r2"
wait $NOCC
( umask 077; cp -a "$L" "$EVID/logs" )
log "end"

#!/bin/bash
# Re-runs the Part B harnesses (pickles, then the differential corpus) on a new head.
#
#   [JOBS=N] benchmarks/compat/rerun_head.sh TAG [CASES]
#
# TAG names a validated build in $HOME/sdim-wp7-val/dist/TAG (wheels/{native,pure}, repo.tar.gz, COMMIT).
# It makes /tmp/sdim-audit/venv-TAG-{native,pure} with the pinned requirements, the wheels and the head's
# shepherd (no deps), then compares against OLD (venv-test-pure, daa2041). Outputs:
# /tmp/sdim-audit/{pk,dc}-TAG/ with report.txt and compare-*.txt; a summary at the end.
# Run it on the login node with at most 12 processes (JOBS corpus workers, default 12); it is niced and single-threaded per process.
set -eu
TAG=$1
CASES=${2:-600}
JOBS=${JOBS:-12}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_CACHE_DIR=$HOME/.cache/uv
W=/tmp/sdim-audit
D=$HOME/sdim-wp7-val/dist/$TAG
REQ=$HOME/sdim-wp7-val/dist/requirements-val.txt
PY=/opt/cray/pe/python/3.12.12/bin/python3
UV=$HOME/.local/bin/uv
HERE=$(cd "$(dirname "$0")" && pwd)
OLD=$W/venv-test-pure/bin/python
[ -x "$OLD" ] || { echo "missing $OLD (run setup_venvs.sh first)"; exit 2; }
mkdir -p $W/src-$TAG
[ -d $W/src-$TAG/shepherd ] || tar -xzf $D/repo.tar.gz -C $W/src-$TAG
SRC=$W/src-$TAG
[ -d $SRC/shepherd ] || SRC=$(dirname "$(find $W/src-$TAG -maxdepth 3 -type d -name shepherd | head -1)")
for mode in native pure; do
  V=$W/venv-$TAG-$mode
  if [ ! -x $V/bin/python ]; then
    $UV venv -q -p $PY $V
    VIRTUAL_ENV=$V $UV pip install -q -r $REQ
    VIRTUAL_ENV=$V $UV pip install -q --no-deps --force-reinstall $D/wheels/$mode/*.whl
    VIRTUAL_ENV=$V $UV pip install -q --no-deps $SRC/shepherd
  fi
done
NEW=$W/venv-$TAG-native/bin/python
PURE=$W/venv-$TAG-pure/bin/python
(cd /tmp && $NEW -P -c "import sdim, sdim._backend as b; assert b._native() is not None, 'native not loaded'; print('native', sdim.__file__)")
(cd /tmp && SDIM_NO_NATIVE=1 $PURE -P -c "import sdim, sdim._backend as b; assert b._native() is None; print('pure', sdim.__file__)")
echo "head $(cat $D/COMMIT)"
rm -rf $W/pk-$TAG $W/dc-$TAG
cd /tmp
nice -n 19 $NEW $HERE/pickle_compat.py run --env old=$OLD --env new=$NEW --env new-pure=$PURE:SDIM_NO_NATIVE=1 \
  --out $W/pk-$TAG > $W/pk-$TAG.out 2>&1 || echo "pickle_compat exit $?"
nice -n 19 $NEW $HERE/diff_corpus.py run --env old=$OLD --env new=$NEW --env new-pure=$PURE:SDIM_NO_NATIVE=1 \
  --cases $CASES --jobs $JOBS --out $W/dc-$TAG > $W/dc-$TAG.out 2>&1 || echo "diff_corpus exit $?"
echo "== pickles"; grep "^counts" $W/pk-$TAG/report.txt
grep "FINDING" $W/pk-$TAG/report.txt | sed -E 's/: differs in (\[[^]]*\]).*/: \1/' | sort | uniq -c || true
for f in $W/dc-$TAG/compare-*.txt; do echo "== $(basename $f)"; grep "^counts\|^## " $f; done

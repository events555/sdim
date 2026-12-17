#!/bin/bash
# Host side: the cibuildwheel job of another CPython on ubuntu-24.04-arm (cp311, cp312, cp314). Builds the native
# wheel (SDIM_REQUIRE_NATIVE=1, auditwheel repair), installs it in a fresh venv with its dependencies from PyPI plus
# pytest (as cibuildwheel's test step does; no shepherd), then runs that job's test-command: the backend report and
# one pytest process over the five test files.
#   [JOBS=10] [SNAP=<repo.tar.gz>] [XTESTS="tests/x.py ..."] xpy.sh <cpXY-cpXY> <workdir>
# XTESTS: more test files for a second pytest process after the CI's five (e.g. the CPython-version-dependent
# tableau runner allocation of t15).
set -uo pipefail
TAG=$1; W=$2
T=$(cd "$(dirname "$0")" && pwd)   # logical path: the rootfs binds $HOME by its own path
S=$W/src-$TAG; O=$W/out-$TAG; V=/tmp/sdim-arm64/v${TAG:2:3}c
mkdir -p $S $O
[ -e $S/pyproject.toml ] || tar xzf ${SNAP:-$HOME/sdim-wp7-val/dist/b9/repo.tar.gz} -C $S
. $T/results.sh || exit 1
step() {  # name, cmd...
  local n=$1; shift; local s=$(date +%s)
  "$@" > $O/$n.log 2>&1; local rc=$?
  # proot can exit 0 although pytest failed: test steps take their status from pytest's summary line.
  case $n in tests|xtests) rc=$(pytest_status $O/$n.log $rc) ;; esac
  echo "$TAG $n rc=$rc $(( $(date +%s) - s ))s $(tail -n 1 $O/$n.log)" | tee -a $W/summary.txt; return $rc
}
AENV="JOBS=${JOBS:-10}" step build $T/arun.sh /bin/bash $T/build_sdim.sh $TAG $S $O native || exit 1
WHL=$(ls $O/wheelhouse/*.whl)
step venv $T/arun.sh /bin/bash -c "rm -rf $V && /opt/python/$TAG/bin/python3 -m venv $V && $V/bin/pip install -q $WHL pytest && $V/bin/pip freeze" || exit 1
AWD=$S AENV="SDIM_REQUIRE_NATIVE=1" step report $T/arun.sh $V/bin/python -P -c "import sdim._backend as b; print(b.report())"
AWD=$S AENV="SDIM_REQUIRE_NATIVE=1 NUMBA_NUM_THREADS=4" step tests $T/arun.sh $V/bin/python -P -m pytest -q \
  -p no:cacheprovider --import-mode=append --durations=5 tests/test_native.py tests/test_frame_sampler.py \
  tests/test_program.py tests/test_circuit.py tests/test_dem_compact.py
[ -n "${XTESTS:-}" ] && AWD=$S AENV="SDIM_REQUIRE_NATIVE=1 NUMBA_NUM_THREADS=4" step xtests $T/arun.sh $V/bin/python -P -m pytest \
  -q -p no:cacheprovider --import-mode=append --durations=5 $XTESTS

#!/bin/bash
# Wine recheck of one candidate snapshot with this directory's recipe (README.md), split over two nodes.
# Usage, on a node that already ran setup.sh into $SDIM_WIN (default /tmp/sdim-win):
#   WHEELS=<the win_amd64 wheel directory given to setup.sh> run_candidate.sh A|B <repo.tar.gz> <tag> > log 2>&1
#   A: build, install, smoke; fingerprints --all-modes (plain) || sdim tests native P=10, then sdim tests pure P=10.
#   B: build, install, smoke; fingerprints --all-modes with SDIM_WINE_LIBM_PERTURB=1 || shepherd tests P=8,
#      then pure-package fingerprints plain || pure-package fingerprints with SDIM_WINE_LIBM_PERTURB=2.
# At most 11 Windows Python processes at a time; everything under nice -n 19 (inside the scripts). The candidate's
# own copies of these scripts run, so a candidate older than them needs them copied in.
set -u
ROLE=$1; TGZ=$(readlink -f "$2"); TAG=$3
export SDIM_WIN=${SDIM_WIN:-/tmp/sdim-win}
WHEELS=${WHEELS:?set WHEELS to the win_amd64 wheel directory given to setup.sh}
export PATH=$HOME/.local/bin:$PATH
S=$SDIM_WIN/src-$TAG; O=$SDIM_WIN/out; mkdir -p $O
t0=$(date +%s); st() { echo "== $1 t=$(( $(date +%s)-t0 ))s $(date -Is)"; }
st archive
rm -rf $S; mkdir -p $S; tar -xzf "$TGZ" -C $S
T=$S/benchmarks/xplat/windows
st build
# CXXFLAGS from the caller reach CMake's first configure (fresh build dir), e.g. -D_LIBCPP_KEEP_TRANSITIVE_INCLUDES_LLVM23.
echo "CXXFLAGS=${CXXFLAGS:-}"
rm -rf $SDIM_WIN/build-$TAG $SDIM_WIN/whl/win
BUILD_DIR=$SDIM_WIN/build-$TAG JOBS=8 bash $T/build_wheel.sh $S > $O/build-$TAG.txt 2>&1; rc=$?
grep -v '^  python313.dll' $O/build-$TAG.txt
[ $rc = 0 ] && [ -f $SDIM_WIN/build-$TAG/_native.cp313-win_amd64.pyd ] || { echo "BUILD FAILED rc=$rc"; exit 1; }
sha256sum $SDIM_WIN/build-$TAG/_native.cp313-win_amd64.pyd $SDIM_WIN/whl/win/*.whl
(cd $SDIM_WIN/build-$TAG && PATH=$SDIM_WIN/hostvenv/bin:$PATH ninja -t compdb > $SDIM_WIN/compdb-$TAG.json)
st install
bash $T/install.sh $S "$WHEELS" > $O/install-$TAG.txt 2>&1; rc=$?
grep -v -e 'notice\]' -e '^$' $O/install-$TAG.txt
[ $rc = 0 ] || { echo "INSTALL FAILED rc=$rc"; exit 1; }
sha256sum $SDIM_WIN/prefix/drive_c/venv/Lib/site-packages/sdim/_native.cp313-win_amd64.pyd
st smoke
source $T/winenv.sh
mkdir -p $SDIM_WIN/smoke-$ROLE
nice -n 19 wine 'C:\venv\Scripts\python.exe' -P "$(winpath $T/probes/smoke_sdim.py)" "$(winpath $SDIM_WIN/smoke-$ROLE)" > $O/smoke-$TAG-venv.txt 2>&1; echo "smoke venv rc=$?"
SDIM_NO_NATIVE=1 nice -n 19 wine 'C:\venv-pure\Scripts\python.exe' -P "$(winpath $T/probes/smoke_sdim.py)" "$(winpath $SDIM_WIN/smoke-$ROLE)" > $O/smoke-$TAG-venv-pure.txt 2>&1; echo "smoke venv-pure rc=$?"
SDIM_WINE_UCRT_SHIM=1 nice -n 19 wine 'C:\venv\Scripts\python.exe' -P "$(winpath $T/shim/check_shim.py)" "$(winpath $T/shim)" "$(winpath $T/shim/ref-linux.json)" 2>&1 | tail -1
st runs
if [ "$ROLE" = A ]; then
  SRC=$S bash $T/fp_canon.sh fp-$TAG &
  SRC=$S SDIM_WINE_UCRT_SHIM=1 SDIM_REQUIRE_NATIVE=1 bash $T/run_shards.sh tests-$TAG 10 tests
  st pure-tests
  SRC=$S SDIM_WINE_UCRT_SHIM=1 SDIM_NO_NATIVE=1 PY='C:\venv-pure\Scripts\python.exe' bash $T/run_shards.sh tests-$TAG-pure 10 tests
  wait
else
  SRC=$S SDIM_WINE_LIBM_PERTURB=1 SDIM_WINE_LIBM_PERTURB_STATS="$(winpath $O)\\fp-$TAG-pt1.stats" bash $T/fp_canon.sh fp-$TAG-pt1 &
  SRC=$S SDIM_WINE_UCRT_SHIM=1 bash $T/run_shards.sh shepherd-$TAG 8 shepherd/tests
  st pure-fp
  SRC=$S MODES= PY='C:\venv-pure\Scripts\python.exe' SDIM_NO_NATIVE=1 bash $T/fp_canon.sh fp-$TAG-pure &
  SRC=$S MODES= PY='C:\venv-pure\Scripts\python.exe' SDIM_NO_NATIVE=1 SDIM_WINE_LIBM_PERTURB=2 \
    SDIM_WINE_LIBM_PERTURB_STATS="$(winpath $O)\\fp-$TAG-pure-pt2.stats" bash $T/fp_canon.sh fp-$TAG-pure-pt2 &
  wait
fi
st done

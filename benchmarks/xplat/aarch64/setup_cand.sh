#!/bin/bash
# Host side: aarch64 test venvs for a candidate, then a pack for the other nodes.
#  1. Copies the pinned-deps venvs of an earlier candidate (same deps) and swaps in the candidate's sdim wheel
#     (--no-deps, --no-index) and shepherd from its checkout (--no-deps). The old numba cache goes with the old sdim.
#  2. Byte-compiles the checkout's benchmarks without the libm shim (CPython folds constants such as 2.0 ** 63
#     through libm pow at compile time) and builds the aarch64 libperturb.so (XLIBM_MODE shim, tools/xlibm).
#  3. Fills numba's cache with `python -m sdim.precompile` in both venvs, without the shim.
#  4. Packs the venvs, the checkout and the shim into $XPLAT/<cand>-aarch64/nodepack.tar; other nodes extract it to
#     /tmp/sdim-arm64 (same paths and mtimes, so numba's cache stays valid there).
#   [PJ=16] setup_cand.sh <cand> <checkout> <native wheel> <pure wheel> [base native venv] [base pure venv]
set -euo pipefail
C=$1; SRC=$2; WN=$3; WP=$4; BN=${5:-/tmp/sdim-arm64/v313t}; BP=${6:-/tmp/sdim-arm64/v313p}
T=$(cd "$(dirname "$0")" && pwd); B=/tmp/sdim-arm64; X=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}
VN=$B/v${C}n; VP=$B/v${C}p
s=$(date +%s)
# shepherd is built once: two pip builds in one checkout share (and break) its build/ directory.
SW=$B/work/shepherd-$C; rm -rf $SW $SRC/shepherd/build
AWD=$SRC $T/arun.sh $BN/bin/python -m pip wheel -q --no-deps --no-build-isolation -w $SW $SRC/shepherd
mk() {  # base, venv, wheel
  rm -rf $2; cp -a $1 $2
  local sp=$2/lib/python3.13/site-packages
  rm -rf $sp/sdim $sp/sdim-*.dist-info $sp/shepherd $sp/shepherd-*.dist-info
  $T/arun.sh $2/bin/python -m pip install -q --no-deps --no-index $3 $SW/shepherd-*.whl
}
mk $BN $VN $WN & mk $BP $VP $WP & wait
AWD=$SRC $T/arun.sh $VN/bin/python -m compileall -q -j 0 $SRC/benchmarks > /dev/null
$T/arun.sh /bin/bash -c "gcc -O2 -shared -fPIC -o $B/libperturb.so ${XLIBM_C:-$HOME/sdim-wp7-val/tools/xlibm/perturb.c} -ldl -lm"
for v in $VN $VP; do
  (cd /tmp && AWD=/tmp $T/arun.sh $v/bin/python -P -c "
import sdim, shepherd, sdim._backend as b
assert sdim.__file__.startswith('$v/') and shepherd.__file__.startswith('$v/'), (sdim.__file__, shepherd.__file__)
print('$v', sdim.__file__, b.report())")
done
echo "TIME venvs $C $(( $(date +%s) - s )) s"
s=$(date +%s)
AWD=/tmp AENV="SDIM_REQUIRE_NATIVE=1" $T/arun.sh $VN/bin/python -P -m sdim.precompile --processes ${PJ:-16} \
    > $B/work/precompile-$C-n.log 2>&1 &
AWD=/tmp AENV="SDIM_NO_NATIVE=1" $T/arun.sh $VP/bin/python -P -m sdim.precompile --processes ${PJ:-16} \
    > $B/work/precompile-$C-p.log 2>&1 &
wait
tail -n 2 $B/work/precompile-$C-n.log $B/work/precompile-$C-p.log
echo "TIME precompile $C $(( $(date +%s) - s )) s"
s=$(date +%s)
mkdir -p $X/$C-aarch64
tar -C $B -cf $X/$C-aarch64/nodepack.tar v${C}n v${C}p libperturb.so work/$(basename $SRC)
echo "TIME pack $C $(( $(date +%s) - s )) s $(du -sh $X/$C-aarch64/nodepack.tar | cut -f1)"

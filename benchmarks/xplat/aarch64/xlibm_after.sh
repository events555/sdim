#!/bin/bash
# Host side: the XLIBM fingerprint runs (libm results nudged by one ulp through LD_PRELOAD=libperturb.so, modes 1 and
# 2), each (mode, q) started as soon as its clean run_fp.sh run has finished, in a copy of the venv made after it:
# numba's cache is then warm for that q, so LLVM does not constant-fold libm calls through the shim while compiling
# (the x86_64 sweep runs them after a barrier for the same reason). Outputs <out>-x1/ and <out>-x2/ next to <clean>.
#   xlibm_after.sh <venv> <src> <clean outdir> <mode> <q...>
set -u
V=$1; SRC=$2; C=$3; M=$4; shift 4
T=$(cd "$(dirname "$0")" && pwd); SHIM=${SHIM:-/tmp/sdim-arm64/libperturb.so}
# MAXP, or the number in the file CAPF (read each time, so a shared node's allowance can change during the run)
capv() { local c=; [ -n "${CAPF:-}" ] && c=$(cat $CAPF 2>/dev/null); echo ${c:-${MAXP:-60}}; }
for q in "$@"; do
  (
    until grep -q "^$M q=$q " $C/summary.txt 2>/dev/null; do sleep 30; done
    vx=/tmp/sdim-arm64/vx-$(basename $C)-$M-q$q; rm -rf $vx; cp -a $V $vx   # per candidate: runs may overlap
    nc() { find $vx -name '*.nb[ic]' | wc -l; }
    b=$(nc)
    for x in 1 2; do
      # fewer emulated processes of this user on the node than the cap
      until [ $(pgrep -u $USER -fc "^/tmp/sdim-arm64/bin/qemu-aarch64") -lt $(capv) ]; do sleep $(( 20 + RANDOM % 20 )); done
      XENV="XLIBM_MODE=$x LD_PRELOAD=$SHIM" QS=$q $T/run_fp.sh $vx $SRC $C-x$x 1 $M > /dev/null 2>&1 &
    done
    wait
    # numba cache files written under the shim would mean a compile (and LLVM constant folding) under perturbed libm
    echo "$M q=$q numba cache files before=$b after=$(nc)" >> $C-x1/cache.txt
    rm -rf $vx
  ) &
done
wait

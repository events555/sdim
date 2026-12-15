#!/bin/bash
# Host side: benchmarks/compat/decode_tables_native.py (the C++ decode_tables kernels against the numba/NumPy code they
# port) in the emulated aarch64 rootfs, one process per stage so the stages run in parallel, longest first.
#   [STAGES="random lift shapes ..."] [CAPF=<file>] run_dtn.sh <native venv> <checkout> <outdir>
# STAGES defaults to every stage the checkout's script has (its STAGES dict), random first. With CAPF (a file holding a
# number, read each time) each stage starts only while this user's emulated processes on the node are fewer. Each
# stage's last line goes to <outdir>/summary.txt; the script ends with "DTN-DONE".
set -u
V=$1; S=$2; O=$3
T=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O; : > $O/summary.txt
n() { pgrep -u $USER -fc "^/tmp/sdim-arm64/bin/qemu-aarch64"; }
capv() { local c=; [ -n "${CAPF:-}" ] && c=$(cat $CAPF 2>/dev/null); echo ${c:-1000}; }
if [ -z "${STAGES:-}" ]; then
  STAGES=$(sed -n '/^STAGES = {/,/}/p' $S/benchmarks/compat/decode_tables_native.py | grep -o '"[a-z_]*":' | tr -d '":' \
           | tr '\n' ' ')
  # Longest first: random is the slowest stage on every candidate so far.
  STAGES="random $(echo $STAGES | tr ' ' '\n' | grep -vx random | tr '\n' ' ')"
fi
s0=$(date +%s)
echo "start $(hostname) $(date +%T) qemu=$(n) stages: $STAGES $(git -C $S rev-parse HEAD 2>/dev/null)"
for st in $STAGES; do
  until [ $(n) -lt $(capv) ]; do sleep $(( 20 + RANDOM % 20 )); done
  ( s=$(date +%s); echo "$st start $(date +%T)"
    AWD=$S AENV="SDIM_REQUIRE_NATIVE=1 PYTHONHASHSEED=0" nice -n 19 $T/arun.sh $V/bin/python -P \
        benchmarks/compat/decode_tables_native.py --stages $st > $O/$st.log 2>&1
    echo "$st rc=$? $(( $(date +%s) - s )) s :: $(tail -n 1 $O/$st.log)" | tee -a $O/summary.txt ) &
  sleep 10
done
wait
echo "DTN-DONE $(date +%T) wall $(( $(date +%s) - s0 )) s"

#!/bin/bash
# Timing reproducer for the wall/CPU-time assertions that fail under emulation. Runs the given tests with the
# perfprobe plugin in four configurations on one x86_64 host: x86_64 native (the x86 wheel of the same commit,
# avx2), the same x86_64 venv under qemu-x86_64 user-mode TCG (-cpu EPYC-Milan = the host CPU model; run twice so
# numba's cache is warm for the second), and aarch64 under qemu-aarch64 (-cpu neoverse-n2, warm cache).
#   [FILES="..."] [SUB=shepherd] [PENV="SDIM_NO_NATIVE=1"] [XV=<x86 venv>] [SNAP=<repo.tar.gz>] run_probe.sh <outdir>
# PENV (default SDIM_REQUIRE_NATIVE=1) selects the backend in all four configurations; CONFIGS picks a subset
# (default "x86-native x86-qemu-1 x86-qemu-2 arm64-qemu").
set -u
O=$1; mkdir -p $O
# Logical path (not readlink -f): the rootfs binds $HOME by its own path, not by the target of a symlink.
T=$(cd "$(dirname "$0")/.." && pwd); PR=$T/probe
FILES=${FILES:-"tests/test_dem_table_lines.py tests/test_law_oracle.py tests/test_dem_fast_paths.py"}; SUB=${SUB:-.}
X=/tmp/sdim-arm64/work/b9x; [ -e $X/pyproject.toml ] || { mkdir -p $X; tar xzf ${SNAP:-$HOME/sdim-wp7-val/dist/b9/repo.tar.gz} -C $X; }
QX=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/dl/arm64/bin/qemu-x86_64
# qemu-x86_64 alone would run x86 child processes natively. The wrapper is passed to the guest as argv[0] (-0), so
# sys.executable is the wrapper and every subprocess the tests start is emulated too.
XV=${XV:-/tmp/sdim-arm64/x86-b9-native}; XQ=$XV/bin/python-qemu
printf '#!/bin/sh\nexec %s -cpu EPYC-Milan -0 %s %s "$@"\n' $QX $XQ $XV/bin/python > $XQ; chmod +x $XQ
PYT="-P -m pytest -q -p no:cacheprovider --import-mode=append -p perfprobe"
run() {  # name, cmd...
  local n=$1; shift; s=$(date +%s)
  PROBE_OUT=$O/$n.probe "$@" > $O/$n.log 2>&1; echo "$n rc=$? $(( $(date +%s)-s ))s $(tail -1 $O/$n.log)" | tee -a $O/summary.txt
}
cd $X/$SUB
PENV=${PENV:-SDIM_REQUIRE_NATIVE=1}
export PYTHONPATH=$PR $PENV NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for c in ${CONFIGS:-x86-native x86-qemu-1 x86-qemu-2 arm64-qemu}; do
  case $c in
    x86-native) run $c $XV/bin/python $PYT $FILES ;;
    x86-qemu-*) run $c $XQ $PYT $FILES ;;
    arm64-qemu) ( unset PYTHONPATH ${PENV%%=*}
      AWD=/tmp/sdim-arm64/work/b9/$SUB AENV="PYTHONPATH=$PR PROBE_OUT=$O/$c.probe $PENV NUMBA_NUM_THREADS=4" \
        run $c $T/arun.sh /tmp/sdim-arm64/v313t/bin/python $PYT $FILES ) ;;
  esac
done

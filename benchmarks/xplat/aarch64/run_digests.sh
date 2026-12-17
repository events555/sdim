#!/bin/bash
# Host side: isa_digest.py under several emulated aarch64 CPU models (SVE2-128 neoverse-n2, no-SVE neoverse-n1 and
# max,sve=off,sme=off, ARMv8.0 cortex-a57, SVE-256 neoverse-v1, SVE-512 a64fx) x {native neon, native scalar, numba}, each
# CPU in its own venv copies (numba caches by CPU), then compare_digests.py against the x86_64 scalar reference.
#   [CPUS="..."] [MODES="neon scalar numba"] [CAPF=<file>] run_digests.sh <native venv> <pure venv> <outdir> <reference.json> [--quick]
# MODES picks the runs per CPU (e.g. MODES="neon scalar" when only the native module changed); the pure venv is then
# not copied.
# The venv copies are named after the venvs (vd-<venv>-<cpu>), so candidates do not share them. With CAPF (a file
# holding a number, read each time) each run starts only while this user's emulated processes on the node are fewer.
set -u
VN=$1; VP=$2; O=$3; REF=$4; QUICK=${5:-}
T=$(cd "$(dirname "$0")" && pwd)
# Not max,sve=off alone: it leaves SME without SVE, where SciPy's bundled OpenBLAS dies with SIGILL on import.
CPUS=${CPUS:-"neoverse-n2 neoverse-n1 max,sve=off,sme=off cortex-a57 neoverse-v1 a64fx"}
MODES=${MODES:-"neon scalar numba"}
mkdir -p $O
capv() { local c=; [ -n "${CAPF:-}" ] && c=$(cat $CAPF 2>/dev/null); echo ${c:-1000}; }
one() {  # cpu, mode, venv
  local c=$1 m=$2 v=$3 tag=${1//[,=]/_}-$2 env
  until [ $(pgrep -u $USER -fc "^/tmp/sdim-arm64/bin/qemu-aarch64") -lt $(capv) ]; do sleep $(( 20 + RANDOM % 20 )); done
  case $m in numba) env="SDIM_NO_NATIVE=1" ;; *) env="SDIM_REQUIRE_NATIVE=1 SDIM_NATIVE_ISA=$m" ;; esac
  local s=$(date +%s)
  QCPU=$c AWD=/tmp AENV="$env PYTHONHASHSEED=0" nice -n 19 $T/arun.sh $v/bin/python -P $T/isa_digest.py \
      $O/arm64-$tag.json $QUICK > $O/arm64-$tag.log 2>&1
  echo "$tag rc=$? $(( $(date +%s) - s )) s" | tee -a $O/summary.txt
}
for c in $CPUS; do
  t=${c//[,=]/_}; dn=/tmp/sdim-arm64/vd-$(basename $VN)-$t; dp=/tmp/sdim-arm64/vd-$(basename $VP)-$t
  ( for m in $MODES; do
      case $m in
        numba) [ -d $dp ] || cp -a $VP $dp; one $c numba $dp & ;;
        *) [ -d $dn ] || cp -a $VN $dn; one $c $m $dn & ;;
      esac
      sleep 10
    done; wait ) &
  sleep 10
done
wait
python3 $T/compare_digests.py $REF $O/arm64-*.json | tee $O/compare.txt

#!/bin/bash
# Host side: isa_digest.py under several emulated aarch64 CPU models (SVE2-128 neoverse-n2, no-SVE neoverse-n1 and
# max,sve=off,sme=off, ARMv8.0 cortex-a57, SVE-256 neoverse-v1, SVE-512 a64fx) x {native neon, native scalar, numba}, each
# CPU in its own venv copies (numba caches by CPU), then compare_digests.py against the x86_64 scalar reference.
#   [CPUS="..."] run_digests.sh <native venv> <pure venv> <outdir> <reference.json> [--quick]
set -u
VN=$1; VP=$2; O=$3; REF=$4; QUICK=${5:-}
T=$(cd "$(dirname "$0")" && pwd)
# Not max,sve=off alone: it leaves SME without SVE, where SciPy's bundled OpenBLAS dies with SIGILL on import.
CPUS=${CPUS:-"neoverse-n2 neoverse-n1 max,sve=off,sme=off cortex-a57 neoverse-v1 a64fx"}
mkdir -p $O
one() {  # cpu, mode, venv
  local c=$1 m=$2 v=$3 tag=${1//[,=]/_}-$2 env
  case $m in numba) env="SDIM_NO_NATIVE=1" ;; *) env="SDIM_REQUIRE_NATIVE=1 SDIM_NATIVE_ISA=$m" ;; esac
  local s=$(date +%s)
  QCPU=$c AWD=/tmp AENV="$env PYTHONHASHSEED=0" nice -n 19 $T/arun.sh $v/bin/python -P $T/isa_digest.py \
      $O/arm64-$tag.json $QUICK > $O/arm64-$tag.log 2>&1
  echo "$tag rc=$? $(( $(date +%s) - s )) s" | tee -a $O/summary.txt
}
for c in $CPUS; do
  t=${c//[,=]/_}; dn=/tmp/sdim-arm64/vd-$t-n; dp=/tmp/sdim-arm64/vd-$t-p
  ( [ -d $dn ] || cp -a $VN $dn; [ -d $dp ] || cp -a $VP $dp
    one $c neon $dn & one $c scalar $dn & one $c numba $dp & wait ) &
done
wait
python3 $T/compare_digests.py $REF $O/arm64-*.json | tee $O/compare.txt

#!/bin/bash
# Archive a candidate's aarch64 wheels and check them:
#   scan_wheel.sh <cand> <build out dir> [x86 pure wheel dir]
# Copies wheelhouse/*.whl and pure/*.whl to $XPLAT/<cand>-aarch64 with SHA256SUMS, disassembles the
# native module with the rootfs objdump (counts contracted FP instructions: there must be none) and
# lists its libm imports; compares the pure wheel file by file with the x86_64 one.
set -euo pipefail
C=$1 OUT=$2 X86P=${3:-}
XPLAT=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}
T=$(dirname "$(readlink -f "$0")")
D=$XPLAT/$C-aarch64
mkdir -p $D
cp $OUT/wheelhouse/*.whl $OUT/pure/*.whl $D/
(cd $D && sha256sum *.whl > SHA256SUMS && cat SHA256SUMS)
S=/tmp/sdim-arm64/work/scan-$C
rm -rf $S && mkdir -p $S/n $S/p $S/x
(cd $S/n && unzip -q $OUT/wheelhouse/*.whl)
SO=$(ls $S/n/sdim/_native*.so)
$T/arun.sh /opt/rh/gcc-toolset-14/root/usr/bin/objdump -d --no-show-raw-insn $SO > $S/dis.txt
echo "disassembly lines $(wc -l < $S/dis.txt)"
for m in fmadd fmsub fnmadd fnmsub fmla fmls fmul fadd fsub fdiv; do
  printf '%s %s  ' $m "$(grep -cP "^\s+[0-9a-f]+:\s+$m\s" $S/dis.txt || true)"
done; echo
$T/arun.sh /opt/rh/gcc-toolset-14/root/usr/bin/objdump -T $SO > $S/dyn.txt
echo "libm imports: $(grep -P '\*UND\*' $S/dyn.txt | grep -P 'GLIBC' | awk '{print $NF}' \
  | grep -xP '(log|exp|pow|sqrt|log1p|expm1|log2|exp2|sin|cos|tan|atan2?|lgamma|erfc?|floor|ceil|fma|round|trunc|cbrt|hypot)f?l?' \
  | sort -u | tr '\n' ' ')"
if [ -n "$X86P" ]; then
  (cd $S/p && unzip -q $OUT/pure/*.whl)
  (cd $S/x && unzip -q $X86P/*.whl)
  if diff -r $S/p $S/x > $S/pure-diff.txt; then echo "pure wheel: every file identical to x86_64 $(ls $X86P)"
  else echo "pure wheel differs from x86_64:"; head -20 $S/pure-diff.txt; fi
fi

#!/bin/bash
# Extra coverage that CI does not have: the five stim-using test files (24 tests skip without stim) of candidate
# <cand>, with its setup_cand.sh test venvs v<cand>n / v<cand>p copied and given the stim 1.16.0 aarch64 wheel
# built from its sdist (build_dep.sh). One pytest process per (mode, file), installed wheel, python -P.
#   stim_extra.sh <cand> [native] [numba]   (default both; output in /tmp/sdim-arm64/work/stim<cand>/summary.txt)
T=$(dirname "$(readlink -f "$0")"); V=/tmp/sdim-arm64; W=$V/work; C=$1; shift; O=$W/stim$C
. $T/results.sh || exit 1
S=${STIM_WHEEL:-/pscratch/sd/s/sohan100/sdim-xplat/wheels-aarch64-cp313/stim-1.16.0-cp313-cp313-linux_aarch64.whl}
modes=${*:-native numba}
mkdir -p $O; s0=$(date +%s)
for m in $modes; do
  case $m in native) k=n ;; numba) k=p ;; *) echo "unknown mode $m"; exit 2 ;; esac
  ( rm -rf $V/v$C${k}s; cp -a $V/v$C$k $V/v$C${k}s
    AWD=/tmp $T/arun.sh $V/v$C${k}s/bin/python -m pip install -q --no-deps --no-index $S > $O/pip-$m.log 2>&1 ) &
done; wait
echo "TIME venvs $(( $(date +%s) - s0 )) s ($modes)" >> $O/summary.txt
for m in $modes; do
  case $m in native) v=$V/v${C}ns; e= ;; numba) v=$V/v${C}ps; e=SDIM_NO_NATIVE=1 ;; esac
  for f in dem_compact dem_gates dem_table_sampler law_oracle pauli_classes; do
    ( s=$(date +%s); AWD=$W/b$C AENV="$e" nice -n 19 $T/arun.sh $v/bin/python -P -m pytest -q -p no:cacheprovider \
        --import-mode=append tests/test_$f.py > $O/$m-$f.log 2>&1
      rc=$(pytest_status $O/$m-$f.log $? 1 empty-ok)   # results.sh: proot can exit 0 although pytest failed
      echo "$m $f rc=$rc $(( $(date +%s) - s ))s $(tail -1 $O/$m-$f.log)" >> $O/summary.txt ) &
  done
done; wait
echo "TIME all $(( $(date +%s) - s0 )) s ($modes)" >> $O/summary.txt

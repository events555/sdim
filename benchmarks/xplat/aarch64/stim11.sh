#!/bin/bash
# b11 stim extra coverage: the 5 stim-using test files, native + numba, installed wheel.
T=$HOME/sdim-wp7-val/tools/arm64; V=/tmp/sdim-arm64; W=$V/work; O=$W/stim11; S=/pscratch/sd/s/sohan100/sdim-xplat/wheels-aarch64-cp313/stim-1.16.0-cp313-cp313-linux_aarch64.whl
. "$(dirname "$(readlink -f "$0")")/results.sh" || exit 1
mkdir -p $O; s0=$(date +%s)
for m in n p; do
  rm -rf $V/v11${m}s; cp -a $V/v11$m $V/v11${m}s
  AWD=/tmp $T/arun.sh $V/v11${m}s/bin/python -m pip install -q --no-deps --no-index $S > $O/pip-$m.log 2>&1 &
done; wait
echo "TIME venvs $(( $(date +%s) - s0 )) s" >> $O/summary.txt
for m in native numba; do
  case $m in native) v=$V/v11ns; e= ;; numba) v=$V/v11ps; e=SDIM_NO_NATIVE=1 ;; esac
  for f in dem_compact dem_gates dem_table_sampler law_oracle pauli_classes; do
    ( s=$(date +%s); AWD=$W/b11 AENV="$e" nice -n 19 $T/arun.sh $v/bin/python -P -m pytest -q -p no:cacheprovider \
        --import-mode=append tests/test_$f.py > $O/$m-$f.log 2>&1
      rc=$(pytest_status $O/$m-$f.log $? 1 empty-ok)   # results.sh: proot can exit 0 although pytest failed
      echo "$m $f rc=$rc $(( $(date +%s) - s ))s $(tail -1 $O/$m-$f.log)" >> $O/summary.txt ) &
  done
done; wait
echo "TIME all $(( $(date +%s) - s0 )) s" >> $O/summary.txt

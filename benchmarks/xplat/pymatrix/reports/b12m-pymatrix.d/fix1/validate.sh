#!/bin/bash
# validate.sh CELL MODE REPS [WHOLE]: runs test_compile_time_is_linear_in_rounds REPS times (and the whole file once
# if WHOLE=1) from a private copy of the cell's repo with the fixed tests/test_dem_backward.py (= 252b6ff merged
# into 462192d). MODE native: venv-native, SDIM_REQUIRE_NATIVE=1; numba: venv-pure, SDIM_NO_NATIVE=1.
set -u
CELL=$1 MODE=$2 REPS=$3 WHOLE=${4:-0}
V=/tmp/sdim-matrix-$USER/b12m/$CELL
D=/tmp/sohan100/fixC/$CELL
rm -rf $D; mkdir -p $D; cp -a $V/repo $D/repo
cp $HOME/sdim-wp7-val/reports/b12m-pymatrix.d/fix1/test_dem_backward.py $D/repo/tests/test_dem_backward.py
cd $D/repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0
if [ $MODE = native ]; then PY=$V/venv-native/bin/python; export SDIM_REQUIRE_NATIVE=1; else PY=$V/venv-pure/bin/python; export SDIM_NO_NATIVE=1; fi
pass=0; fail=0
for i in $(seq 1 $REPS); do
  if nice -n 19 $PY -P -m pytest -q -p no:cacheprovider --import-mode=append "tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds" >$D/run$i.log 2>&1; then pass=$((pass+1)); else fail=$((fail+1)); tail -5 $D/run$i.log; fi
done
echo "$(hostname) $CELL $MODE $($PY -c 'import sys; print(sys.version.split()[0])') linear test: $pass passed, $fail failed of $REPS"
if [ $WHOLE = 1 ]; then echo "  whole file: $(nice -n 19 $PY -P -m pytest -q -p no:cacheprovider --import-mode=append tests/test_dem_backward.py 2>&1 | tail -1)"; fi
rm -rf $D

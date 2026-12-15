#!/bin/bash
# t1load.sh CELL CONC ROUNDS: CONC concurrent SDIM_NO_NATIVE=1 runs of tests/test_dem_robustness.py (as the matrix runs
# it) with the t1probe plugin, ROUNDS times; prints pytest's last line per run and the probe lines.
set -u
CELL=$1 CONC=$2 ROUNDS=$3
V=/tmp/sdim-matrix-$USER/b12m/$CELL
OUT=/tmp/sohan100/t1load-$CELL.txt; mkdir -p /tmp/sohan100; rm -f $OUT
cd $V/repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 SDIM_NO_NATIVE=1
export PYTHONPATH=$HOME/sdim-wp7-val/reports/b12m-pymatrix.d/t1plug T1_OUT=$OUT
for r in $(seq 1 $ROUNDS); do
  for i in $(seq 1 $CONC); do
    nice -n 19 $V/venv-pure/bin/python -P -m pytest -q -p no:cacheprovider --import-mode=append -p t1probe tests/test_dem_robustness.py 2>&1 | tail -1 &
  done
  wait
done | sort | uniq -c
cat $OUT
echo "runs: $(wc -l < $OUT), failed in-test: $(grep -c 'failed=True' $OUT)"

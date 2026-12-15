# runs inside ONE outer flock; V=t31 venv, V2=b17 venv
R=$HOME/sdim-wp7-ws/bench-review/benchmarks/compare
export R PYTHONPATH=$R:$R/adapters:$HOME/sdim-wp7-ws/bench-review/shepherd/src
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=/tmp/sdim-bench-review/venv-t31/bin/python; V2=/tmp/sdim-bench-review/venv-b17/bin/python
S=/tmp/sdim-bench/venv-stim/bin/python; X=/tmp/sdim-bench/venv-xtim/bin/python; Q=/tmp/sdim-bench/venv-qq/bin/python
export V V2 S X Q
python3 $R/review/r5_cells3.py | while read -r line; do eval "$line"; done >> "$1"

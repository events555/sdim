#!/bin/bash
# Review driver: runs bench_cells.py cells one fresh process each, taskset core 2 (CELLS_CPU), under the bench flock.
# Usage (inside srun on the timing node): flock /tmp/sdim-bench.lock bash run_cells.sh <outfile>
R=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONHASHSEED=0
SD=${SDIM_PY:-/tmp/sdim-bench-review/venv/bin/python}; XT=${XTIM_PY:-/tmp/sdim-bench/venv-xtim/bin/python}
ST=${STIM_PY:-/tmp/sdim-bench/venv-stim/bin/python}
CELLS=("rotated 9" "repetition 27" "rotated 3")
# A cell that bench_cells.py refuses, or a run that fails, stops the sweep: no cell is left out quietly.
for cell in "${CELLS[@]}"; do
  $SD -P $R/benchmarks/compare/review/bench_cells.py --check $cell > /dev/null || { echo "run_cells.sh: invalid cell: $cell" >&2; exit 1; }
done
run() { # python tool step code L [opts]
  local py=$1; shift
  PYTHONPATH=$R/benchmarks/compare:$R/shepherd/src taskset -c ${CELLS_CPU:-2} $py -P $R/benchmarks/compare/review/bench_cells.py "$@" >> $OUT \
    || { echo "run_cells.sh: failed: $*" >&2; exit 1; }
}
for cell in "${CELLS[@]}"; do
  set -- $cell
  for rep in 1 2; do
    run $SD sdim frame_sample $1 $2
    run $SD sdim frame_sample $1 $2 '{"sampler_settings":{"bit_packed":true}}'
    run $XT xtim frame_sample $1 $2
    run $SD sdim dem_sample $1 $2
    run $SD sdim dem_sample $1 $2 '{"sampler_settings":{"bit_packed":true}}'
    run $XT xtim dem_sample $1 $2
    run $SD sdim frame_compile $1 $2
    run $SD sdim frame_compile_fresh $1 $2
    run $XT xtim frame_compile $1 $2
    run $ST stim frame_compile $1 $2
    run $SD sdim dem $1 $2
    run $SD sdim dem_fresh $1 $2
    run $ST stim dem $1 $2
    run $SD sdim dem_compile $1 $2
    run $SD sdim dem_compile_fresh $1 $2
    run $ST stim dem_compile $1 $2
    run $SD sdim decoder_compile $1 $2
    run $SD sdim decoder_compile_fresh $1 $2
    run $ST stim decoder_compile $1 $2
  done
done

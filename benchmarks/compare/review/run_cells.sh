#!/bin/bash
# Review driver: runs bench_cells.py cells one fresh process each, taskset core 2, under the bench flock.
# Usage (inside srun on the timing node): flock /tmp/sdim-bench.lock bash run_cells.sh <outfile>
R=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONHASHSEED=0
SD=/tmp/sdim-bench-review/venv/bin/python; XT=/tmp/sdim-bench/venv-xtim/bin/python; ST=/tmp/sdim-bench/venv-stim/bin/python
run() { # python tool step family L [opts]
  local py=$1; shift
  PYTHONPATH=$R/benchmarks/compare:$R/shepherd/src taskset -c 2 $py -P $R/benchmarks/compare/review/bench_cells.py "$@" >> $OUT
}
for cell in "rotated 9" "repetition 27" "rotated 3"; do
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

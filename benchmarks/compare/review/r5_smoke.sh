R=$HOME/sdim-wp7-ws/bench-review/benchmarks/compare
V=/tmp/sdim-bench-review/venv-b12m/bin/python
S=/tmp/sdim-bench/venv-stim/bin/python
X=/tmp/sdim-bench/venv-xtim/bin/python
Q=/tmp/sdim-bench/venv-qq/bin/python
export PYTHONPATH=$R:$R/adapters:$HOME/sdim-wp7-ws/bench-review/shepherd/src
D="nice -n 19 taskset -c 1"
for st in frame_setup dem dem_setup decoder_setup frame_sample dem_sample measure_sample decode tableau_sim tableau_array; do $D $V -P $R/review/r5_driver.py sdim $st rotated 3 --reps 2 2>&1 | tail -1 | cut -c1-300; done
for st in frame_setup dem dem_setup decoder_setup frame_sample dem_sample measure_sample decode tableau; do $D $S -P $R/review/r5_driver.py stim $st rotated 3 --reps 2 2>&1 | tail -1| cut -c1-300; done
for st in frame_setup frame_sample dem dem_setup dem_sample; do $D $X -P $R/review/r5_driver.py xtim $st rotated 3 --reps 2 2>&1 | tail -1| cut -c1-300; done
for st in frame_setup measure_sample tableau; do $D $Q -P $R/review/r5_driver.py qq $st rotated 3 --d 3 --noise dep1 --fresh-anc --reps 2 2>&1 | tail -3| cut -c1-300; done

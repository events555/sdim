R=$HOME/sdim-wp7-ws/bench-review/benchmarks/compare
export PYTHONPATH=$R:$R/adapters:$HOME/sdim-wp7-ws/bench-review/shepherd/src N=400000
O=/tmp/sdim-bench-review/x5
for t in "stim /tmp/sdim-bench/venv-stim/bin/python" "xtim /tmp/sdim-bench/venv-xtim/bin/python" "qq /tmp/sdim-bench/venv-qq/bin/python"; do
  set -- $t; $2 -P $R/review/x5_sample.py $1 $O 2>&1 | tail -1
done
P=/tmp/sdim-bench/venv-stim/bin/python
for pair in "sdim stim" "xtim stim" "sdim qq"; do set -- $pair; $P -P $R/review/x5_compare.py $O $1 $2; done

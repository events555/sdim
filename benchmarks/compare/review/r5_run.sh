# usage (inside ONE outer flock; takes no flock itself): r5_run.sh VENVTAG ROUND OUT   (ROUND = fwd | rev)
R=$HOME/sdim-wp7-ws/bench-review/benchmarks/compare
export R PYTHONPATH=$R:$R/adapters:$HOME/sdim-wp7-ws/bench-review/shepherd/src
V=/tmp/sdim-bench-review/venv-$1/bin/python
S=/tmp/sdim-bench/venv-stim/bin/python
X=/tmp/sdim-bench/venv-xtim/bin/python
Q=/tmp/sdim-bench/venv-qq/bin/python
export V S X Q
python3 $R/review/${CELLS:-r5_cells.py} $2 | while read -r line; do eval "$line"; done >> "$3"

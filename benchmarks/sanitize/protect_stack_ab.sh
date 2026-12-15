#!/bin/bash
# PROTECT_STACK A/B on the benchmark node (job 63198523): installs the two wheels into node-local
# venvs, then runs protect_stack_ab.py in interleaved rounds (the order alternates), pinned with
# taskset and single-threaded, and prints the median over the rounds of each workload's time per
# variant and their ratio. The whole measurement loop holds flock /tmp/sdim-bench.lock once: other
# benchmark sessions keep that lock busy, and one hold keeps every base/ps pair under the same load.
# Usage: srun --jobid=63198523 --overlap -N1 -n1 protect_stack_ab.sh BASE_WHEEL PS_WHEEL [rounds] [reps] [core]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
base_whl=$1; ps_whl=$2; rounds=${3:-9}; reps=${4:-7}; core=${5:-2}
B=/tmp/sdim-ps-ab
PY=/opt/cray/pe/python/3.12.12/bin/python3
UV=$HOME/.local/bin/uv
# uv cannot lock a cache on the compute nodes' view of $HOME (flock: os error 524), so it stays node-local.
export UV_CACHE_DIR=$B/uv-cache UV_LINK_MODE=copy
REQ=$HOME/sdim-wp7-val/dist/requirements-val.txt
mkdir -p $B
for k in base ps; do
    whl=$base_whl; [ $k = ps ] && whl=$ps_whl
    rm -rf $B/$k
    $UV venv -q -p $PY $B/$k
    $UV pip install -q -p $B/$k/bin/python -r $REQ
    $UV pip install -q -p $B/$k/bin/python --no-deps --reinstall "$whl"
done
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDIM_REQUIRE_NATIVE=1
out=$B/results.jsonl
: > $out
cd $B
for k in base ps; do $B/$k/bin/python -P "$here/protect_stack_ab.py" 1 > /dev/null; done  # numba caches, page cache
exec 9> /tmp/sdim-bench.lock
flock 9
echo "lock held from $(date +%T)" >&2
for r in $(seq 1 "$rounds"); do
    if [ $((r % 2)) = 1 ]; then order="base ps"; else order="ps base"; fi
    for k in $order; do
        line=$(taskset -c "$core" $B/$k/bin/python -P "$here/protect_stack_ab.py" "$reps")
        echo "{\"variant\": \"$k\", \"round\": $r, \"t\": $line}" >> $out
    done
done
flock -u 9
echo "lock released at $(date +%T)" >&2
$PY - "$out" <<'EOF'
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
names = list(rows[0]["t"])
print(f"{'workload':34s} {'base ms':>9s} {'ps ms':>9s} {'ps/base':>8s}   (median of {len(rows) // 2} rounds)")
for n in names:
    med = {k: statistics.median(r["t"][n] for r in rows if r["variant"] == k) for k in ("base", "ps")}
    print(f"{n:34s} {med['base'] * 1e3:9.3f} {med['ps'] * 1e3:9.3f} {med['ps'] / med['base']:8.3f}")
EOF

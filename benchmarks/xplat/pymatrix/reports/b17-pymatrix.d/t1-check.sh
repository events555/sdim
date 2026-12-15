#!/bin/bash
set -euo pipefail

base=/tmp/pymatrix-b17-t1
report="$HOME/sdim-wp7-val/reports/b17-pymatrix.d"
candidate="$HOME/sdim-wp7-val/dist/t19"
archive=/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py314-new-20261215T114236Z.tar.zst
python="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.14-linux-x86_64-gnu/bin/python3.14"
memory=$(cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current")
[ "$memory" -lt $((20 * 1024 * 1024 * 1024)) ]
[ ! -e "$base" ] || { echo "$base already exists" >&2; exit 1; }
mkdir -p "$base/repo" "$base/data" "$base/cache" "$base/logs"
export UV_CACHE_DIR="$base/cache" UV_LINK_MODE=copy TMPDIR="$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
tar -xzf "$candidate/repo.tar.gz" -C "$base/repo"
zstd -dc "$archive" | tar -xf - -C "$base/data" \
  b17-py314-new/cells/py314-new/wheels
"$HOME/.local/bin/uv" venv --python "$python" "$base/venv"
"$HOME/.local/bin/uv" pip install --python "$base/venv/bin/python" \
  -r "$HOME/sdim-wp7-val/pymatrix/runs/b12m/cells/py314-old/requirements.txt" \
  "$base/data/b17-py314-new/cells/py314-new/wheels/pure/"*.whl
cd "$base/repo"
export SDIM_NO_NATIVE=1
target=tests/test_dem_robustness.py

run_batch() {
  local label=$1 round i p
  for round in 1 2 3 4 5 6; do
    pids=()
    for i in 1 2 3 4 5 6 7 8; do
      (
        set +e
        nice -n 19 "$base/venv/bin/python" -P -m pytest -q -p no:cacheprovider \
          --import-mode=append "$target" > "$base/logs/$label-$round-$i.log" 2>&1
        rc=$?
        echo "$rc" > "$base/logs/$label-$round-$i.rc"
      ) &
      pids+=("$!")
    done
    for p in "${pids[@]}"; do wait "$p"; done
  done
  echo "=== $label ==="
  sort "$base/logs/$label-"*.rc | uniq -c
  grep -h -E '^FAILED |^E +AssertionError:|^E +assert ' "$base/logs/$label-"*.log || true
}

run_batch original
patch -p1 < "$report/t1-fix.patch"
run_batch paired
set +e
PYTHONPATH="$report" nice -n 19 "$base/venv/bin/python" -P -m pytest -q \
  -p no:cacheprovider --import-mode=append -p t1_regression \
  "$target::test_bytecode_scan_is_a_small_part_of_the_symbolic_call" > "$base/logs/injected.log" 2>&1
rc=$?
set -e
echo "=== injected slow scan rc=$rc ==="
grep -E '^FAILED |^E +assert |^E +AssertionError:' "$base/logs/injected.log" || true
[ "$rc" -eq 1 ]
grep -q 'FAILED tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call' "$base/logs/injected.log"
"$HOME/sdim-wp7-val/tools/archive-done.sh" b17-t1-check "$base/logs"
rm -rf "$base"

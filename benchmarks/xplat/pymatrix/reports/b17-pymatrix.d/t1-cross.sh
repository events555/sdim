#!/bin/bash
set -euo pipefail

base=/tmp/pymatrix-b17-cross
report="$HOME/sdim-wp7-val/reports/b17-pymatrix.d"
candidate="$HOME/sdim-wp7-val/dist/t19"
archive_log=/global/cfs/cdirs/m4980/sohan100/sdim-archive/ARCHIVE_LOG.tsv
memory=$(cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current")
[ "$memory" -lt $((20 * 1024 * 1024 * 1024)) ]
[ ! -e "$base" ] || { echo "$base already exists" >&2; exit 1; }
mkdir -p "$base/repo" "$base/data" "$base/cache" "$base/logs"
export UV_CACHE_DIR="$base/cache" UV_LINK_MODE=copy TMPDIR="$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0
tar -xzf "$candidate/repo.tar.gz" -C "$base/repo"
cd "$base/repo"
patch -p1 < "$report/t1-fix.patch"

for minor in 11 12 13 14; do
  cell="py3$minor-old"
  tag="b17-$cell"
  archive=$(awk -F '\t' -v tag="$tag" '$7 == tag { line = $5 } END { print line }' "$archive_log")
  sum=$(awk -F '\t' -v tag="$tag" '$7 == tag { line = $6 } END { print line }' "$archive_log")
  [ -n "$archive" ] && [ -n "$sum" ]
  printf '%s  %s\n' "$sum" "$archive" | sha256sum -c -
  zstd -dc "$archive" | tar -xf - -C "$base/data" "$tag/wheels/cp3$minor"
  wheels=("$base/data/$tag/wheels/cp3$minor/"*.whl)
  [ "${#wheels[@]}" -eq 1 ] && [ -f "${wheels[0]}" ]
  python="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.$minor-linux-x86_64-gnu/bin/python3.$minor"
  "$HOME/.local/bin/uv" venv --python "$python" "$base/venv"
  "$HOME/.local/bin/uv" pip install --python "$base/venv/bin/python" \
    -r "$HOME/sdim-wp7-val/pymatrix/runs/b12m/cells/$cell/requirements.txt" \
    "${wheels[0]}"
  "$base/venv/bin/python" -P - "${wheels[0]}" <<'PY'
import importlib.metadata
import sys
import zipfile

dist = importlib.metadata.distribution("sdim")
with zipfile.ZipFile(sys.argv[1]) as wheel:
    names = [name for name in wheel.namelist() if name.startswith("sdim/") and not name.endswith("/")]
    assert names
    for name in names:
        assert dist.locate_file(name).read_bytes() == wheel.read(name), name
print(f"Verified {len(names)} installed sdim files against wheel")
PY
  for mode in native nonative; do
    echo "=== Python 3.$minor $mode ==="
    if [ "$mode" = native ]; then
      unset SDIM_NO_NATIVE
    else
      export SDIM_NO_NATIVE=1
    fi
    "$base/venv/bin/python" -P -c 'from sdim import _backend; print(_backend.report())'
    nice -n 19 "$base/venv/bin/python" -P -m pytest -q -p no:cacheprovider \
      --import-mode=append tests/test_dem_robustness.py 2>&1 | tee "$base/logs/$cell-$mode.log"
  done
  rm -rf "$base/venv" "$base/data/$tag"
done
"$HOME/sdim-wp7-val/tools/archive-done.sh" b17-t1-cross "$base/logs"
rm -rf "$base"

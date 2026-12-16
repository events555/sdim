#!/bin/bash
# Re-run one fingerprint job of an archived t31 cell with that cell's exact requirements and archived wheel.
# usage: rerun-fp.sh PY_VERSION RUN_DIR CELL MODE TARGET REPEATS   (e.g. 3.14 /tmp/pymatrix-t31-ref/t31-py314 py314-new native "scalar|none|65537" 2)
set -uo pipefail
version=${1:?}; run=${2:?}; cell=${3:?}; mode=${4:?}; target=${5:?}; repeats=${6:-1}
base=/tmp/pymatrix-t31-rerun
out="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31/rerun-$cell-$mode-${target//|/_}.txt"
[ ! -e "$base" ] || { echo "$base is occupied" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do sleep 30; done
mkdir -p "$base/repo"
export UV_CACHE_DIR="$base/uv-cache" UV_LINK_MODE=copy TMPDIR="$base" NUMBA_CACHE_DIR="$base/numba-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
uv=$HOME/.local/bin/uv
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-$version-linux-x86_64-gnu/bin/python$version"
tar xzf "$HOME/sdim-wp7-val/dist/t31/repo.tar.gz" -C "$base/repo"
case $mode in native) kind=native; env_mode="SDIM_REQUIRE_NATIVE=1" ;; numba) kind=pure; env_mode="SDIM_NO_NATIVE=1" ;; *) echo "mode?"; exit 2 ;; esac
if [ $kind = native ]; then whl=$(ls "$run"/wheels/cp*/sdim-*.whl); else whl=$HOME/sdim-wp7-val/dist/t31/wheels/pure/sdim-1.4.0-py3-none-any.whl; fi
IFS='|' read -r isa xl qs <<< "$target"
extra=(); [ "$isa" != none ] && extra+=(SDIM_NATIVE_ISA=$isa)
[ "$xl" = none ] || { echo "XLIBM targets are not handled here"; exit 2; }
{
  echo "== $(date) $(hostname -s) rerun of $cell $mode:$target, t31 $(cat "$HOME/sdim-wp7-val/dist/t31/COMMIT")"
  echo "wheel $(sha256sum "$whl")"
  "$uv" venv -q -p "$py" "$base/venv" &&
  "$uv" pip install -q -p "$base/venv/bin/python" --only-binary :all: -r "$run/cells/$cell/requirements.txt" &&
  "$uv" pip install -q -p "$base/venv/bin/python" --no-deps "$whl" &&
  "$uv" pip install -q -p "$base/venv/bin/python" --no-deps "$base/repo/shepherd" || { echo "install failed"; exit 1; }
  (cd /tmp && env $env_mode "$base/venv/bin/python" -P -c 'import sdim._backend as b, numpy, numba; print(b.report(), "numpy", numpy.__version__, "numba", numba.__version__)')
  for i in $(seq "$repeats"); do
    t0=$(date +%s)
    (cd "$base/repo" && env $env_mode "${extra[@]}" timeout 14400 nice -n 19 "$base/venv/bin/python" -P benchmarks/fingerprints.py \
        --quiet --check benchmarks/fingerprints.json --q $qs) > "$base/fp.log" 2>&1
    rc=$?
    echo "run $i: rc=$rc secs=$(( $(date +%s) - t0 )) :: $(tail -1 "$base/fp.log")"
    grep -c -E "Traceback|Warning" "$base/fp.log" | sed 's/^/  traceback or warning lines: /'
  done
} > "$out.new" 2>&1
mv -f "$out.new" "$out"
cat "$out"
cd /tmp && rm -rf "$base"

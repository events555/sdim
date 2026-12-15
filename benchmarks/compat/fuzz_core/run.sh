#!/bin/bash
# fuzz-core: randomized differential fuzzing, OLD (origin/test bc3bd5d) vs a candidate in two modes.
#
#   run.sh [CANDIDATE] [--smoke | --minutes M] [--cases N] [--first S] [--lanes L]
#
# CANDIDATE is one of
#   $HOME/sdim-wp7-val/dist/TAG          (uses wheels/native/*.whl; default: dist/b12m)
#   a directory holding a cp312 linux_x86_64 wheel, or the wheel file itself
#   a repo.tar.gz (a native wheel is built from it with SDIM_REQUIRE_NATIVE=1)
# Modes compared: old (bc3bd5d pure wheel), native (candidate wheel, SDIM_REQUIRE_NATIVE=1),
# pure (the same wheel with SDIM_NO_NATIVE=1).  Work dir: $FZC_WORK (default /tmp/fuzz-core-run),
# node-local; FZC_LANES (default 2) lanes x 3 workers + 3 shrink workers + the driver = 10 processes
# (3L+4; keep it within the per-node cap of 12), nice 19.
# Results: WORK/out-TAG/{findings.jsonl,coverage.json,progress.log,cases.log,repro/}.  The harness
# (driver.py gen.py interp.py) is taken from this script's directory (FZC_HARNESS overrides); it is
# also at benchmarks/compat/fuzz_core on branch wp7-fuzz-core.
# Re-check the stored reproducers of an earlier run on this candidate:  run.sh CANDIDATE --recheck OUTDIR
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAND="${1:-$HOME/sdim-wp7-val/dist/b12m}"
shift || true
MODE=(--minutes 30)
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) MODE=(--smoke-run); shift ;;
    --recheck) MODE=(--recheck "$2"); shift 2 ;;
    --minutes) MODE=(--minutes "$2"); shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
PY=${PY:-/opt/cray/pe/python/3.12.12/bin/python3}
UV=${UV:-$HOME/.local/bin/uv}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
WORK=${FZC_WORK:-/tmp/fuzz-core-run}
REQ=${FZC_REQ:-$HOME/sdim-wp7-val/dist/requirements-val.txt}
REPO_URL=${FZC_REPO:-git@github.com:events555/sdim.git}
OLD_SHA=bc3bd5d19de690550410a1e393b1132bc164a547   # origin/test, the OLD of WP7 (FZC_OLD_TREE: an unpacked tree instead)
mkdir -p "$WORK"
TAG=$(basename "${CAND%.tar.gz}")
[ "$TAG" = repo ] && TAG=$(basename "$(dirname "$CAND")")
[ -f "$CAND/COMMIT" ] && TAG="$(basename "$CAND")-$(cut -c1-7 "$CAND/COMMIT")"

venv() {  # venv DIR
  [ -x "$1/bin/python" ] || { "$UV" venv -q -p "$PY" "$1"; VIRTUAL_ENV="$1" "$UV" pip install -q -r "$REQ"; }
}

# OLD = origin/test (bc3bd5d): a pure wheel (flit_core) in its own venv, built once.
OLDV="$WORK/venv-old"
if [ ! -f "$OLDV/.built" ]; then
  venv "$OLDV"
  rm -rf "$WORK/old-src" && mkdir -p "$WORK/old-src"
  if [ -n "${FZC_OLD_TREE:-}" ]; then
    cp -a "$FZC_OLD_TREE"/. "$WORK/old-src"/
  else
    git -C "$WORK/old-src" init -q
    git -C "$WORK/old-src" fetch -q --depth 1 "$REPO_URL" "$OLD_SHA"
    git -C "$WORK/old-src" checkout -q FETCH_HEAD
    git -C "$WORK/old-src" log -1 --format='OLD = %H %s'
  fi
  rm -rf "$WORK/old-wheel"
  SDIM_NO_NATIVE=1 "$UV" build -q --wheel -p "$OLDV/bin/python" -o "$WORK/old-wheel" "$WORK/old-src"
  VIRTUAL_ENV="$OLDV" "$UV" pip install -q --no-deps --force-reinstall "$WORK"/old-wheel/*.whl
  touch "$OLDV/.built"
fi

# NEW: find or build the candidate's native wheel.
if [ -d "$CAND/wheels/native" ]; then
  WHEEL=$(ls "$CAND"/wheels/native/*cp312*linux_x86_64.whl | head -1)
elif [ -d "$CAND" ]; then
  WHEEL=$(ls "$CAND"/*cp312*linux_x86_64.whl | head -1)
elif [[ "$CAND" == *.whl ]]; then
  WHEEL="$CAND"
else
  SRC="$WORK/src-$TAG"
  rm -rf "$SRC" && mkdir -p "$SRC" && tar -xzf "$CAND" -C "$SRC"
  [ -f "$SRC/pyproject.toml" ] || SRC=$(dirname "$(ls "$SRC"/*/pyproject.toml | head -1)")
  venv "$WORK/venv-build"
  SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=8 nice -n 19 "$UV" build -q --wheel -p "$WORK/venv-build/bin/python" -o "$WORK/wheel-$TAG" "$SRC"
  WHEEL=$(ls "$WORK/wheel-$TAG"/*.whl | head -1)
fi
NEWV="$WORK/venv-$TAG"
venv "$NEWV"
SUM=$(sha256sum "$WHEEL" | cut -d' ' -f1)
if [ "$(cat "$NEWV/.wheel" 2>/dev/null)" != "$SUM" ]; then   # not under running workers of the same wheel
  VIRTUAL_ENV="$NEWV" "$UV" pip install -q --no-deps --force-reinstall "$WHEEL"
  echo "$SUM" > "$NEWV/.wheel"
fi
(cd /tmp && SDIM_REQUIRE_NATIVE=1 "$NEWV/bin/python" -P -c "import sdim, sys; assert '$NEWV' in sdim.__file__, sdim.__file__; print('NEW', sdim.__file__)")
sha256sum "$WHEEL"

HARNESS=${FZC_HARNESS:-$HERE}
[ -f "$HARNESS/driver.py" ] || { echo "no fuzz_core harness (driver.py, gen.py, interp.py) next to run.sh; set FZC_HARNESS"; exit 2; }
OUT="$WORK/out-$TAG"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Each process of the run (the driver and every worker) gets at most FZC_VMEM_KB of address space
# (default 3000000, about 3 GB; a worker peaks near 0.6 GB).  A case that allocates without bound, e.g.
# simulate(building_error_mechanism=True) at d = 2147483629 (d**2 index pairs, at bc3bd5d as well),
# then raises MemoryError in every env at once instead of growing in all three until the OOM killer
# of the node's cgroup stops them.  With FZC_LANES=1 the run stays under 7 x 3 GB.  0 lifts the cap.
if [ "${FZC_VMEM_KB:-3000000}" != 0 ]; then ulimit -v "${FZC_VMEM_KB:-3000000}"; fi
if [ "${MODE[0]}" = "--recheck" ]; then
  exec nice -n 19 "$OLDV/bin/python" -P "$HARNESS/driver.py" recheck --out "${MODE[1]}" --tag "$TAG" \
    --env "native=$NEWV/bin/python:SDIM_REQUIRE_NATIVE=1" --env "pure=$NEWV/bin/python:SDIM_NO_NATIVE=1" "${EXTRA[@]}"
elif [ "${MODE[0]}" = "--smoke-run" ]; then
  ARGS=(smoke --cases 100000)
else
  ARGS=(run "${MODE[@]}" --cases 1000000)
fi
nice -n 19 "$OLDV/bin/python" -P "$HARNESS/driver.py" "${ARGS[@]}" \
  --env "old=$OLDV/bin/python" \
  --env "native=$NEWV/bin/python:SDIM_REQUIRE_NATIVE=1" \
  --env "pure=$NEWV/bin/python:SDIM_NO_NATIVE=1" \
  --lanes "${FZC_LANES:-2}" --out "$OUT" "${EXTRA[@]}"
echo "results: $OUT/findings.jsonl  $OUT/coverage.json  $OUT/repro/"

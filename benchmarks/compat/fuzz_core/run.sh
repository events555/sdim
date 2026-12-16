#!/bin/bash
# fuzz-core: randomized differential fuzzing, OLD (origin/test daa2041) vs candidate wheel modes.
#
#   run.sh [CANDIDATE] [--control SNAPSHOT] [--smoke | --minutes M] [--threads] [--cases N]
#           [--first S] [--lanes 1|2]
#   --threads: only differential shared-Program cases; --smoke also includes them in its mix.
#
# CANDIDATE is one of
#   $HOME/sdim-wp7-val/dist/TAG          (uses wheels/native/*.whl; default: dist/b12m)
#   a directory holding a cp312 linux_x86_64 wheel, or the wheel file itself
#   a repo.tar.gz (a native wheel is built from it with SDIM_REQUIRE_NATIVE=1)
# Modes compared: OLD, plus native and pure wheels for candidate and optional --control snapshot.
# Work dir: $FZC_WORK (default /tmp/fuzz-core-run),
# node-local; with --control, FZC_LANES lanes x 5 workers + 5 shrink workers + driver.
# Requires a systemd user manager with cgroup v2 memory accounting on the login node.
# Results: WORK/out-TAG/{findings.jsonl,coverage.json,progress.log,cases.log,repro/}.  The harness
# (driver.py gen.py interp.py) is taken from this script's directory (FZC_HARNESS overrides); it is
# also at benchmarks/compat/fuzz_core on branch wp7-fuzz-core.
# Re-check the stored reproducers of an earlier run on this candidate:  run.sh CANDIDATE --recheck OUTDIR
set -euo pipefail
SCOPE_MAX=${FZC_MEMORY_MAX:-10737418240}
if [[ ! $SCOPE_MAX =~ ^[1-9][0-9]{9,10}$ ]] || (( SCOPE_MAX < 8589934592 || SCOPE_MAX > 17179869184 )); then
  echo 'fuzz-core: FZC_MEMORY_MAX must be 8..16 GiB in bytes' >&2
  exit 2
fi
if [[ ${FZC_SCOPED:-} != 1 ]]; then
  exec systemd-run --user --quiet --scope -p MemoryMax="$SCOPE_MAX" -p MemorySwapMax=0 \
    nice -n 19 env FZC_SCOPED=1 bash "$0" "$@"
fi
# Include setup, all lanes, shrinking and standalone replays in one hard limit. Never run uncapped.
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
if [[ $(<"$CG/memory.max") != "$SCOPE_MAX" || $(<"$CG/memory.swap.max") != 0 ]]; then
  echo "fuzz-core: ${SCOPE_MAX}-byte scope with swap disabled required" >&2
  exit 2
fi
echo "fuzz-core: aggregate memory.max=$(<"$CG/memory.max") memory.swap.max=$(<"$CG/memory.swap.max")"
trap 'echo "fuzz-core: memory.peak=$(<"$CG/memory.peak")"; cat "$CG/memory.events"; if grep -q "^oom_kill [1-9]" "$CG/memory.events"; then exit 1; fi' EXIT
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
VMEM=${FZC_VMEM_KB:-1500000}
if [[ ! $VMEM =~ ^[1-9][0-9]{0,6}$ ]] || (( VMEM > 3000000 )); then
  echo 'fuzz-core: FZC_VMEM_KB must be 1..3000000 KiB' >&2
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAND="${1:-$HOME/sdim-wp7-val/dist/b12m}"
shift || true
MODE=(--minutes 30)
EXTRA=()
OUT=
SUFFIX=
CONTROL=
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) MODE=(--smoke-run); shift ;;
    --threads) SUFFIX=-threads; EXTRA+=("$1"); shift ;;
    --out) OUT="$2"; shift 2 ;;
    --control) CONTROL="$2"; shift 2 ;;
    --recheck) MODE=(--recheck "$2"); shift 2 ;;
    --minutes) MODE=(--minutes "$2"); shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
PY=${PY:-/opt/cray/pe/python/3.12.12/bin/python3}
UV=${UV:-$HOME/.local/bin/uv}
WORK=${FZC_WORK:-/tmp/fuzz-core-run}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/uv-cache}
REQ=${FZC_REQ:-$HOME/sdim-wp7-val/dist/requirements-val.txt}
REPO_URL=${FZC_REPO:-git@github.com:events555/sdim.git}
OLD_SHA=daa204113ce3cb25c4aa6aca972fa3dd8a4b40e2   # origin/test, the OLD of WP7 (FZC_OLD_TREE: an unpacked tree instead)
mkdir -p "$WORK"
export TMPDIR="$WORK"
TAG=$(basename "${CAND%.tar.gz}")
[ "$TAG" = repo ] && TAG=$(basename "$(dirname "$CAND")")
[ -f "$CAND/COMMIT" ] && TAG="$(basename "$CAND")-$(cut -c1-7 "$CAND/COMMIT")"

venv() {  # venv DIR
  [ -x "$1/bin/python" ] || { "$UV" venv -q -p "$PY" "$1"; VIRTUAL_ENV="$1" "$UV" pip install -q -r "$REQ"; }
}

# OLD = origin/test (daa2041): a pure wheel (flit_core) in its own venv, built once.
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
  VIRTUAL_ENV="$OLDV" "$UV" pip install --no-cache -q --no-deps --force-reinstall "$WORK"/old-wheel/*.whl
  touch "$OLDV/.built"
fi

# NEW: find or build the candidate's native wheel.
if [ -d "$CAND/wheels/native" ]; then
  WHEEL=$(ls "$CAND"/wheels/native/*cp312*linux_x86_64.whl | head -1)
  PURE_WHEEL=$(ls "$CAND"/wheels/pure/*py3-none-any.whl | head -1)
elif [ -d "$CAND" ]; then
  WHEEL=$(ls "$CAND"/*cp312*linux_x86_64.whl | head -1)
  PURE_WHEEL="$WHEEL"
elif [[ "$CAND" == *.whl ]]; then
  WHEEL="$CAND"; PURE_WHEEL="$WHEEL"
else
  SRC="$WORK/src-$TAG"
  rm -rf "$SRC" && mkdir -p "$SRC" && tar -xzf "$CAND" -C "$SRC"
  [ -f "$SRC/pyproject.toml" ] || SRC=$(dirname "$(ls "$SRC"/*/pyproject.toml | head -1)")
  venv "$WORK/venv-build"
  SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=8 nice -n 19 "$UV" build -q --wheel -p "$WORK/venv-build/bin/python" -o "$WORK/wheel-$TAG" "$SRC"
  WHEEL=$(ls "$WORK/wheel-$TAG"/*.whl | head -1)
fi
: "${PURE_WHEEL:=$WHEEL}"
NEWV="$WORK/venv-$TAG"
NEWP="$WORK/venv-$TAG-pure"
install_wheel() {
  venv "$1"
  sum=$(sha256sum "$2" | cut -d' ' -f1)
  if [ "$(cat "$1/.wheel" 2>/dev/null)" != "$sum" ]; then
    VIRTUAL_ENV="$1" "$UV" pip install --no-cache -q --no-deps --force-reinstall "$2"
    echo "$sum" > "$1/.wheel"
  fi
  echo "wheel $1 $sum"
}
install_wheel "$NEWV" "$WHEEL"
install_wheel "$NEWP" "$PURE_WHEEL"

ENVS=(--env "old=$OLDV/bin/python")
if [[ -n $CONTROL ]]; then
  if [ -d "$CONTROL/wheels/native" ]; then
    CWHEEL=$(ls "$CONTROL"/wheels/native/*cp312*linux_x86_64.whl | head -1)
    CPWHEEL=$(ls "$CONTROL"/wheels/pure/*py3-none-any.whl | head -1)
  elif [ -d "$CONTROL" ]; then
    CWHEEL=$(ls "$CONTROL"/*cp312*linux_x86_64.whl | head -1); CPWHEEL="$CWHEEL"
  elif [[ "$CONTROL" == *.whl ]]; then
    CWHEEL="$CONTROL"; CPWHEEL="$CWHEEL"
  else
    echo "bad --control wheel source: $CONTROL" >&2
    exit 2
  fi
  CTAG=$(basename "$CONTROL")
  [ -f "$CONTROL/COMMIT" ] && CTAG="$CTAG-$(cut -c1-7 "$CONTROL/COMMIT")"
  CV="$WORK/venv-$CTAG"
  CPV="$WORK/venv-$CTAG-pure"
  install_wheel "$CV" "$CWHEEL"
  install_wheel "$CPV" "$CPWHEEL"
  ENVS+=(--env "$CTAG-native=$CV/bin/python:SDIM_REQUIRE_NATIVE=1")
  ENVS+=(--env "$CTAG-pure=$CPV/bin/python:SDIM_NO_NATIVE=1")
fi
ENVS+=(--env "$TAG-native=$NEWV/bin/python:SDIM_REQUIRE_NATIVE=1")
ENVS+=(--env "$TAG-pure=$NEWP/bin/python:SDIM_NO_NATIVE=1")
# A huge d**2 allocation should fail in the worker before it can starve its siblings.
ulimit -v "$VMEM"
echo "fuzz-core: per-process ulimit -v $(ulimit -v) KiB"
verify_native() {
  (cd /tmp && unset SDIM_NO_NATIVE PYTHONPATH && SDIM_REQUIRE_NATIVE=1 "$1/bin/python" -P -c \
    "import sdim, sys; from sdim._backend import _native; assert sdim.__file__.startswith(sys.prefix + '/') and '/site-packages/' in sdim.__file__, sdim.__file__; assert _native() is not None; print('NATIVE', sdim.__file__)")
}
verify_pure() {
  (cd /tmp && unset SDIM_REQUIRE_NATIVE PYTHONPATH && SDIM_NO_NATIVE=1 "$1/bin/python" -P -c \
    "import sdim, sys; from sdim._backend import _native; assert sdim.__file__.startswith(sys.prefix + '/') and '/site-packages/' in sdim.__file__, sdim.__file__; assert _native() is None; print('PURE', sdim.__file__)")
}
verify_native "$NEWV"
verify_pure "$NEWP"
[[ -z $CONTROL ]] || verify_native "$CV"
[[ -z $CONTROL ]] || verify_pure "$CPV"
sha256sum "$WHEEL" "$PURE_WHEEL"

HARNESS=${FZC_HARNESS:-$HERE}
[ -f "$HARNESS/driver.py" ] || { echo "no fuzz_core harness (driver.py, gen.py, interp.py) next to run.sh; set FZC_HARNESS"; exit 2; }
OUT=${OUT:-"$WORK/out-$TAG$SUFFIX"}
if [ "${MODE[0]}" = "--recheck" ]; then
  nice -n 19 "$OLDV/bin/python" -P "$HARNESS/driver.py" recheck --out "${MODE[1]}" --tag "$TAG" \
    "${ENVS[@]}" "${EXTRA[@]}"
  exit
elif [ "${MODE[0]}" = "--smoke-run" ]; then
  ARGS=(smoke --cases 100000)
else
  ARGS=(run "${MODE[@]}" --cases 1000000)
fi
nice -n 19 "$OLDV/bin/python" -P "$HARNESS/driver.py" "${ARGS[@]}" \
  "${ENVS[@]}" \
  --lanes "${FZC_LANES:-1}" --out "$OUT" "${EXTRA[@]}"
echo "results: $OUT/findings.jsonl  $OUT/coverage.json  $OUT/repro/"

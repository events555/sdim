#!/bin/bash
# tests/test_lazy_imports.py in the tests.yml floors setup (Python 3.11, runtime deps pinned at the
# pyproject.toml floors, pytest stim, editable, native required), as shipped in t31 and with the fix.
# usage: floors-lazy.sh PATCHED_TEST_FILE
set -uo pipefail
patched=${1:?}
base=/tmp/pymatrix-t31-floorslazy
out="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31/floors-lazy.txt"
[ ! -e "$base" ] || { echo "$base is occupied" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do sleep 30; done
mkdir -p "$base/src"
export TMPDIR="$base" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 NUMBA_CACHE_DIR="$base/numba-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export SDIM_REQUIRE_NATIVE=1 CC=/opt/cray/pe/gcc-native/14/bin/gcc CXX=/opt/cray/pe/gcc-native/14/bin/g++
tar xzf "$HOME/sdim-wp7-val/dist/t31/repo.tar.gz" -C "$base/src"
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11"
cd "$base/src"
{
  echo "== $(date) $(hostname -s) floors setup, t31 $(cat "$HOME/sdim-wp7-val/dist/t31/COMMIT")"
  "$py" -m venv "$base/venv"
  v="$base/venv/bin/python"
  "$v" -c 'import tomllib
for dep in tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]:
    print(dep.replace(">=", "=="))' > "$base/floors.txt"
  tr '\n' ' ' < "$base/floors.txt"; echo
  nice -n 19 "$v" -m pip install -q -r "$base/floors.txt" pytest stim > "$base/install.log" 2>&1 &&
    nice -n 19 "$v" -m pip install -q --no-deps -e . >> "$base/install.log" 2>&1 || { echo "install failed"; tail -20 "$base/install.log"; exit 1; }
  "$v" -c 'import importlib.util as u, sdim._backend as b, numpy, numba; print(b.report(), "numpy", numpy.__version__, "numba", numba.__version__, "pymatching installed:", u.find_spec("pymatching") is not None)'
  run() { echo "-- $1"; (env $2 nice -n 19 "$v" -m pytest -q -p no:cacheprovider -rfE tests/test_lazy_imports.py 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | tail -3); }
  run "shipped test, native" SDIM_REQUIRE_NATIVE=1
  cp "$patched" tests/test_lazy_imports.py.new && mv -f tests/test_lazy_imports.py.new tests/test_lazy_imports.py
  run "fixed test, native" SDIM_REQUIRE_NATIVE=1
  run "fixed test, SDIM_NO_NATIVE=1" SDIM_NO_NATIVE=1
} > "$out.new" 2>&1
mv -f "$out.new" "$out"
cat "$out"
cd /tmp && rm -rf "$base"

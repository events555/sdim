#!/bin/bash
# tests.yml "test" job, deps "newest", on Python $1 (pip install -e . pytest stim; SDIM_REQUIRE_NATIVE=1),
# then tests/test_lazy_imports.py as shipped in t31 and with the wp7-pyver fix, without and with pymatching,
# native and SDIM_NO_NATIVE=1.  usage: ci-newest-lazy.sh VERSION PATCHED_TEST_FILE
set -uo pipefail
version=${1:?}; patched=${2:?}
base=/tmp/pymatrix-t31-ci-$version
out="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31/ci-newest-lazy-$version.txt"
[ ! -e "$base" ] || { echo "$base is occupied" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do sleep 30; done
mkdir -p "$base/src"
export TMPDIR="$base" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 NUMBA_CACHE_DIR="$base/numba-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export CC=/opt/cray/pe/gcc-native/14/bin/gcc CXX=/opt/cray/pe/gcc-native/14/bin/g++
tar xzf "$HOME/sdim-wp7-val/dist/t31/repo.tar.gz" -C "$base/src"
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-$version-linux-x86_64-gnu/bin/python$version"
cd "$base/src"
{
  echo "== $(date) $(hostname -s) Python $version, t31 $(cat "$HOME/sdim-wp7-val/dist/t31/COMMIT")"
  "$py" -m venv "$base/venv"
  v="$base/venv/bin/python"
  SDIM_REQUIRE_NATIVE=1 nice -n 19 "$v" -m pip install -q -e . pytest stim > "$base/install.log" 2>&1 || { echo "install failed"; tail -20 "$base/install.log"; exit 1; }
  "$v" -c 'import importlib.util as u, sdim._backend as b; print(b.report()); print("pymatching installed:", u.find_spec("pymatching") is not None)'
  run() {  # label, env
    echo "-- $1"
    (env $2 nice -n 19 "$v" -m pytest -q -p no:cacheprovider -rfE tests/test_lazy_imports.py 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed|ImportError:' | tail -4)
  }
  run "shipped test, no pymatching, native" SDIM_REQUIRE_NATIVE=1
  run "shipped test, no pymatching, SDIM_NO_NATIVE=1" SDIM_NO_NATIVE=1
  cp "$patched" tests/test_lazy_imports.py.new && mv -f tests/test_lazy_imports.py.new tests/test_lazy_imports.py
  run "fixed test, no pymatching, native" SDIM_REQUIRE_NATIVE=1
  run "fixed test, no pymatching, SDIM_NO_NATIVE=1" SDIM_NO_NATIVE=1
  "$py" -m venv "$base/venv-pm"
  v="$base/venv-pm/bin/python"
  SDIM_REQUIRE_NATIVE=1 nice -n 19 "$v" -m pip install -q -e . pytest stim pymatching > "$base/install-pm.log" 2>&1 || { echo "install failed"; tail -20 "$base/install-pm.log"; exit 1; }
  "$v" -c 'import pymatching; print("pymatching", pymatching.__version__)'
  run "fixed test, with pymatching, native" SDIM_REQUIRE_NATIVE=1
  run "fixed test, with pymatching, SDIM_NO_NATIVE=1" SDIM_NO_NATIVE=1
  echo "-- the decode check itself, fixed test, with pymatching, native (expects 'checked True')"
  SDIM_REQUIRE_NATIVE=1 nice -n 19 "$v" -m pytest -q -p no:cacheprovider -rfE \
    "tests/test_lazy_imports.py::test_native_pymatching_decoding_does_not_initialize_numba" 2>&1 | tail -1
} > "$out.new" 2>&1
mv -f "$out.new" "$out"
cat "$out"
cd /tmp && rm -rf "$base"

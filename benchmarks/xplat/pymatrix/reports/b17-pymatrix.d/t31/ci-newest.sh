#!/bin/bash
# The tests.yml "test" job, deps "newest", on t31 and Python $2: pip install -e . pytest stim (no pymatching),
# native extension required, one pytest process over every test file but test_tomography.py. usage: ci-newest.sh CANDIDATE VERSION
set -euo pipefail
candidate=${1:?candidate directory required}; version=${2:?python version required}
base=/tmp/pymatrix-t31-cinew-$version
out="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31"
[ ! -e "$base" ] || { echo "$base is occupied" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do sleep 30; done
mkdir -p "$base/floors/src" "$base/cache"
export UV_CACHE_DIR="$base/cache" TMPDIR="$base" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export CC=/opt/cray/pe/gcc-native/14/bin/gcc CXX=/opt/cray/pe/gcc-native/14/bin/g++
tar xzf "$candidate/repo.tar.gz" -C "$base/floors/src"
cd "$base/floors/src"
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-$version-linux-x86_64-gnu/bin/python$version"
"$py" -m venv "$base/floors/venv"
v="$base/floors/venv/bin/python"
echo "deps: newest (pip install -e . pytest stim)"
nice -n 19 "$v" -m pip install -e . pytest stim > "$base/floors/install.log" 2>&1
"$v" -m pip freeze > "$base/floors/installed.txt"
"$v" -c 'import sdim, sdim._backend as b; print(sdim.__file__); print(b.report()); assert b.backend() == "native"' \
    > "$base/floors/backend.txt"
set +e
nice -n 19 "$v" -m pytest -q -rfE --ignore=tests/test_tomography.py > "$base/floors/pytest.log" 2>&1
rc=$?
set -e
echo "pytest rc=$rc"
tail -40 "$base/floors/pytest.log"
for f in installed.txt backend.txt; do cp "$base/floors/$f" "$out/cinew-$version-$f"; done
{ printf 'pytest rc=%s\n' "$rc"; tail -100 "$base/floors/pytest.log"; } > "$out/cinew-$version-result.txt.new"
mv -f "$out/cinew-$version-result.txt.new" "$out/cinew-$version-result.txt"
cd /tmp
"$HOME/sdim-wp7-val/tools/archive-done.sh" t31-ci-newest-$version "$base/floors"
rm -rf "$base"
exit "$rc"

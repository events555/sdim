#!/bin/bash
# The tests.yml "floors" job on t31: Python 3.11, every runtime dependency pinned at the floor pyproject.toml
# declares (read from that file as tests.yml does), editable install with the native extension required.
set -euo pipefail
candidate=${1:?candidate directory required}
base=/tmp/pymatrix-t31-floors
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
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11"
"$py" -m venv "$base/floors/venv"
v="$base/floors/venv/bin/python"
"$v" - > "$base/floors/floors.txt" <<'PY'
import tomllib
for dep in tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]:
    print(dep.replace(">=", "=="))
PY
cat "$base/floors/floors.txt"
nice -n 19 "$v" -m pip install -r "$base/floors/floors.txt" pytest stim > "$base/floors/install.log" 2>&1
nice -n 19 "$v" -m pip install --no-deps -e . >> "$base/floors/install.log" 2>&1
"$v" -m pip freeze > "$base/floors/installed.txt"
"$v" -c 'import sdim, sdim._backend as b; print(sdim.__file__); print(b.report()); assert b.backend() == "native"' \
    > "$base/floors/backend.txt"
set +e
nice -n 19 "$v" -m pytest -q -rfE --ignore=tests/test_tomography.py > "$base/floors/pytest.log" 2>&1
rc=$?
set -e
echo "pytest rc=$rc"
tail -40 "$base/floors/pytest.log"
for f in floors.txt installed.txt backend.txt; do cp "$base/floors/$f" "$out/floors-$f"; done
{ printf 'pytest rc=%s\n' "$rc"; tail -100 "$base/floors/pytest.log"; } > "$out/floors-result.txt.new"
mv -f "$out/floors-result.txt.new" "$out/floors-result.txt"
cd /tmp
"$HOME/sdim-wp7-val/tools/archive-done.sh" t31-ci-floors "$base/floors"
rm -rf "$base"
exit "$rc"

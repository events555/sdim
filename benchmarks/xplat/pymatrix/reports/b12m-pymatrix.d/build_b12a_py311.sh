#!/bin/bash
# Build b12a's cp311 native wheel exactly like the matrix and install it with the b12a py311-new lock (node-local /tmp/sohan100).
set -e
B=/tmp/sohan100/b12a311; UV=$HOME/.local/bin/uv; PY=$HOME/sdim-wp7-val/pymatrix/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11
export UV_CACHE_DIR=/tmp/sohan100/uv-cache
rm -rf $B; mkdir -p $B/src $B/out
tar xzf $HOME/sdim-wp7-val/dist/b12a/repo.tar.gz -C $B/src
SDE=$(cd $B/src && $PY -c "import tarfile,sys; print(tarfile.open('$HOME/sdim-wp7-val/dist/b12a/repo.tar.gz').getmembers()[0].mtime)")
(cd $B/src && env SDIM_REQUIRE_NATIVE=1 SOURCE_DATE_EPOCH=$SDE UV_LINK_MODE=copy CMAKE_BUILD_PARALLEL_LEVEL=4 \
   CXX=/opt/cray/pe/gcc-native/14/bin/g++ CC=/opt/cray/pe/gcc-native/14/bin/gcc nice -n 19 $UV build --wheel -p $PY \
   --build-constraint $HOME/sdim-wp7-val/pymatrix/matrix/build-constraints.txt --out-dir $B/out .) > $B/build.log 2>&1
echo "build rc=$? warnings=$(grep -c -E '(^|: )warning:' $B/build.log) $(ls $B/out)"
$UV venv -q -p $PY $B/venv
VIRTUAL_ENV=$B/venv $UV pip install -q -r $HOME/sdim-wp7-val/pymatrix/runs/b12a/cells/py311-new/requirements.txt
VIRTUAL_ENV=$B/venv $UV pip install -q --no-deps $B/out/*.whl
echo installed

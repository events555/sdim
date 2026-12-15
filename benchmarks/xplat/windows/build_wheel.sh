#!/bin/bash
# build_wheel.sh <checkout> [pure wheel, under its standard filename]: cross-build
# sdim._native for win_amd64 with llvm-mingw through native/CMakeLists.txt, then turn sdim's
# pure-Python wheel (built here with SDIM_NO_NATIVE=1 unless given) into
# sdim-*-cp313-cp313-win_amd64.whl with the .pyd added.
# MinGW clang takes the GNU branch of CMakeLists.txt (-ffp-contract=off where CI's MSVC build
# uses /fp:precise). nanobind would take the module suffix from the Linux host interpreter
# (it rejects a two-part SOABI such as cp313-win_amd64), so NB_SUFFIX is given.
# Output: $SDIM_WIN/whl/win/. Run setup.sh first.
set -euo pipefail
SRC=$(readlink -f "$1"); PURE=${2:-}; H=$(dirname "$(readlink -f "$0")")
export SDIM_WIN=${SDIM_WIN:-/tmp/sdim-win}
HV=$SDIM_WIN/hostvenv; PY=$SDIM_WIN/py313/tools
export LLVM_MINGW=$(ls -d $SDIM_WIN/llvm-mingw-*-ucrt-*-x86_64 | tail -1)
B=${BUILD_DIR:-$SDIM_WIN/build-native}
export PATH=$HV/bin:$PATH
export SDIM_REQUIRE_NATIVE=1
cmake -S $SRC/native -B $B -G Ninja -DCMAKE_TOOLCHAIN_FILE=$H/mingw-toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$HV/bin/python \
  -DPython_INCLUDE_DIR=$PY/include -DPython_LIBRARY=$PY/libs/python313.lib \
  -DNB_SUFFIX=.cp313-win_amd64.pyd -DNB_SUFFIX_S=.pyd > $B.cfg.log 2>&1 || { tail -30 $B.cfg.log; exit 1; }
nice -n 19 cmake --build $B -j ${JOBS:-8} > $B.build.log 2>&1 || { tail -30 $B.build.log; exit 1; }
PYD=$B/_native.cp313-win_amd64.pyd
echo "built $PYD; CRT imports:"
$LLVM_MINGW/bin/llvm-readobj --coff-imports $PYD | awk '/Name: /{d=$2} /Symbol: /{print "  " d, $2}' | grep -iv kernel32 | sort -u
W=$SDIM_WIN/whl; rm -rf $W/work $W/win; mkdir -p $W/work $W/win $W/pure
if [ -z "$PURE" ]; then
  rm -f $W/pure/*.whl
  (cd $SRC && SDIM_NO_NATIVE=1 SDIM_REQUIRE_NATIVE= uv build -q --wheel --out-dir $W/pure)
  PURE=$(ls $W/pure/sdim-*-py3-none-any.whl)
fi
python -m wheel unpack -d $W/work "$PURE" > /dev/null
D=$(ls -d $W/work/sdim-*)
cp $PYD $D/sdim/
sed -i -e 's/^Root-Is-Purelib: true/Root-Is-Purelib: false/' -e 's/^Tag: .*/Tag: cp313-cp313-win_amd64/' $D/*.dist-info/WHEEL
python -m wheel pack -d $W/win $D
ls -l $W/win

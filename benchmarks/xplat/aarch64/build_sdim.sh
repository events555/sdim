#!/bin/bash
# Inside the emulated rootfs: build sdim wheels for one CPython as cibuildwheel would on
# ubuntu-24.04-arm (manylinux_2_28 image, SDIM_REQUIRE_NATIVE=1, then auditwheel repair), plus the
# pure wheel (SDIM_NO_NATIVE=1). Build deps are the pinned ones of requirements-val.txt.
#   build_sdim.sh <cpXY-cpXY> <src> <out> [native|pure|both]
set -euo pipefail
TAG=$1; SRC=$2; OUT=$3; WHAT=${4:-both}
WH=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/wheels-aarch64-${TAG%%-*}
PY=/opt/python/$TAG/bin/python3
BV=/tmp/sdim-arm64/bvenv-$TAG
t() { date +%s; }
if [ ! -x $BV/bin/python ]; then
  s=$(t); $PY -m venv $BV
  $BV/bin/pip install -q --no-index --find-links $WH scikit-build-core nanobind cmake ninja pathspec packaging
  echo "TIME build-venv $TAG $(( $(t) - s )) s"
fi
$BV/bin/python -c "import scikit_build_core, nanobind, cmake, ninja; print('build deps', scikit_build_core.__version__, nanobind.__version__, cmake.__version__)"
mkdir -p $OUT
if [ "$WHAT" != pure ]; then
  rm -rf $OUT/built $OUT/wheelhouse; mkdir -p $OUT/built $OUT/wheelhouse
  s=$(t)
  SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-16} PATH=$BV/bin:$PATH \
    $BV/bin/pip wheel --no-deps --no-build-isolation -v -w $OUT/built $SRC > $OUT/build-native.log 2>&1 \
    || { tail -60 $OUT/build-native.log; exit 1; }
  echo "TIME build-native $TAG $(( $(t) - s )) s"
  s=$(t)
  auditwheel repair -w $OUT/wheelhouse $OUT/built/*.whl > $OUT/repair.log 2>&1 || { cat $OUT/repair.log; exit 1; }
  echo "TIME auditwheel $TAG $(( $(t) - s )) s"
  ls -la $OUT/wheelhouse
  auditwheel show $OUT/wheelhouse/*.whl | head -20
fi
if [ "$WHAT" != native ]; then
  rm -rf $OUT/pure; mkdir -p $OUT/pure
  s=$(t)
  SDIM_NO_NATIVE=1 PATH=$BV/bin:$PATH $BV/bin/pip wheel --no-deps --no-build-isolation -w $OUT/pure $SRC > $OUT/build-pure.log 2>&1 \
    || { tail -40 $OUT/build-pure.log; exit 1; }
  echo "TIME build-pure $TAG $(( $(t) - s )) s"
  ls -la $OUT/pure
fi

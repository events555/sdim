#!/bin/bash
# Inside the emulated rootfs: build an aarch64 wheel of pymatching 2.4.0 or stim 1.16.0 from its sdist
# (neither has a cp3XX aarch64 wheel on PyPI), with the image's GCC, into the shared wheel dir.
#   build_dep.sh <cpXY-cpXY> <pymatching|stim> [jobs]
set -euo pipefail
TAG=$1; PKG=$2; JOBS=${3:-8}
WH=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/wheels-aarch64-${TAG%%-*}
SD=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/sdists
PY=/opt/python/$TAG/bin/python3
BV=/tmp/sdim-arm64/depvenv-$TAG-$PKG
WORK=/tmp/sdim-arm64/work/dep-$TAG-$PKG
s=$(date +%s)
rm -rf $BV $WORK; mkdir -p $WORK
$PY -m venv $BV
case $PKG in
  pymatching) V=2.4.0; $BV/bin/pip install -q --no-index --find-links $WH setuptools cmake ninja ;;
  stim) V=1.16.0; $BV/bin/pip install -q --no-index --find-links $WH setuptools wheel "pybind11~=2.11.1" ;;
esac
tar xzf $SD/$PKG-$V.tar.gz -C $WORK
cd $WORK/$PKG-$V
if [ $PKG = stim ]; then printf '\n[build_ext]\nparallel = %s\n' $JOBS >> setup.cfg; fi
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS PATH=$BV/bin:$PATH $BV/bin/pip wheel --no-deps --no-build-isolation -v -w $WORK/dist . > $WORK/build.log 2>&1 \
  || { tail -60 $WORK/build.log; exit 1; }
ls -la $WORK/dist
cp $WORK/dist/*.whl $WH/
echo "TIME build-$PKG $TAG $(( $(date +%s) - s )) s"

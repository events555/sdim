#!/bin/bash
# Inside the emulated rootfs: a fresh test venv with the pinned deps (requirements-val.txt, aarch64
# wheels from the shared dir; stim/pymatching built from their sdists), the sdim wheel under test
# (--no-deps) and shepherd from the checkout (--no-deps), as cibuildwheel's test step does.
#   mkvenv.sh <cpXY-cpXY> <wheel> <venv> <src>
set -euo pipefail
TAG=$1; WHEEL=$2; V=$3; SRC=$4
WH=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/wheels-aarch64-${TAG%%-*}
REQ=${REQ:-$HOME/sdim-wp7-val/dist/requirements-val.txt}
s=$(date +%s)
rm -rf $V
/opt/python/$TAG/bin/python3 -m venv $V
avail=$(ls $WH)
reqs=()
missing=()
while read -r r; do
  [ -z "$r" ] && continue
  n=${r%%==*}; f=$(echo "$n" | tr - _)
  if echo "$avail" | grep -qi "^${f}-${r##*==}-"; then reqs+=("$r"); else missing+=("$r"); fi
done < $REQ
$V/bin/pip install -q --no-index --find-links $WH "${reqs[@]}" setuptools
[ ${#missing[@]} -gt 0 ] && echo "NOT INSTALLED (no aarch64 wheel yet): ${missing[*]}"
$V/bin/pip install -q --no-deps --no-index $WHEEL
$V/bin/pip install -q --no-deps --no-build-isolation $SRC/shepherd
echo "TIME mkvenv $(basename $V) $(( $(date +%s) - s )) s"
cd $SRC
$V/bin/python -P -c "
import os, sys, sysconfig, sdim, shepherd
sp = sysconfig.get_paths()['purelib']
assert sdim.__file__.startswith(sp), sdim.__file__
assert shepherd.__file__.startswith(sp), shepherd.__file__
print('sdim', sdim.__file__)
print('shepherd', shepherd.__file__)
"
$V/bin/pip list 2>/dev/null | grep -i -E "^(sdim|shepherd|numpy|numba|llvmlite|stim|pymatching|pytest|scipy) "

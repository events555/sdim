#!/bin/bash
# setup.sh <downloads> <wheels-win313> <requirements>: node-local Wine prefix, Windows CPython and two venvs
# (C:\venv for the native wheel, C:\venv-pure for SDIM_NO_NATIVE=1), plus a Linux host venv with
# cmake, ninja, nanobind and wheel for the cross-build. <downloads> holds
#   wine-*-amd64-wow64.tar.xz              Kron4ek/Wine-Builds (Wine 11.0 was used)
#   llvm-mingw-*-ucrt-ubuntu-*-x86_64.tar.xz  mstorsjo/llvm-mingw
#   python.3.13.*.nupkg                     nuget.org package "python" (a zip of a full install)
# and <wheels-win313> the dependency wheels: pip download --platform win_amd64 --python-version 3.13
# --only-binary=:all: -r <requirements> -d <wheels-win313> (plus setuptools for shepherd's build).
# Needs uv on the host for the host venv. Idempotent; re-run after deleting $SDIM_WIN to start over.
set -euo pipefail
DL=$(readlink -f "$1"); WHL=$(readlink -f "$2"); REQ=$(readlink -f "$3"); H=$(dirname "$(readlink -f "$0")")
export SDIM_WIN=${SDIM_WIN:-/tmp/sdim-win}
mkdir -p $SDIM_WIN/out; cd $SDIM_WIN
ls -d wine-*-amd64-wow64 > /dev/null 2>&1 || tar xf $DL/wine-*-amd64-wow64.tar.xz
ls -d llvm-mingw-*-ucrt-* > /dev/null 2>&1 || tar xf $DL/llvm-mingw-*-ucrt-ubuntu-*-x86_64.tar.xz
[ -d py313 ] || { mkdir py313; (cd py313 && unzip -q $DL/python.3.13.*.nupkg); }
source $H/winenv.sh
if [ ! -f $WINEPREFIX/system.reg ]; then
  wineboot -i > out/wineboot.log 2>&1; wineserver -w
fi
[ -d $WINEPREFIX/drive_c/py313 ] || cp -r py313/tools $WINEPREFIX/drive_c/py313
WH=$(winpath $WHL); WR=$(winpath $REQ)
for v in venv venv-pure; do
  [ -d $WINEPREFIX/drive_c/$v ] || wine 'C:\py313\python.exe' -m venv "C:\\$v"
  wine "C:\\$v\\Scripts\\python.exe" -m pip install -q --no-index --find-links "$WH" -r "$WR"
done
if [ ! -x hostvenv/bin/python ]; then
  uv venv -q -p 3.13 hostvenv
  uv pip install -q -p hostvenv/bin/python $(grep -E '^(cmake|ninja|nanobind)==' $REQ) wheel
fi
wine 'C:\venv\Scripts\python.exe' -c "import sys, platform, numpy; print(sys.version, platform.platform(), numpy.__version__)"

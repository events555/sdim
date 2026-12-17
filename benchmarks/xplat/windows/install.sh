#!/bin/bash
# install.sh <checkout> <wheels-win313> [pure wheel]: install sdim and shepherd (from <checkout>/shepherd) without
# dependencies into the Windows venvs: the win_amd64 wheel from build_wheel.sh into C:\venv, the
# pure wheel into C:\venv-pure. Also builds the Wine-only shims (see README.md) and
# drops them into both site-packages; they stay inert unless their environment variable is set.
set -euo pipefail
SRC=$(readlink -f "$1"); WH=$(readlink -f "$2"); H=$(dirname "$(readlink -f "$0")")
source $H/winenv.sh
W=$SDIM_WIN/whl; PURE=${3:-$(ls $W/pure/sdim-*-py3-none-any.whl)}
bash $H/shim/build_shims.sh $SDIM_WIN/shim
for v in venv venv-pure; do
  # The native wheel goes into C:\venv and the pure one into C:\venv-pure. A missing native wheel stops the
  # script: falling back to the pure wheel would leave the native backend untested.
  if [ $v = venv ]; then
    whl=$(ls $W/win/sdim-*-win_amd64.whl)
  else
    whl=$PURE
  fi
  P="C:\\$v\\Scripts\\python.exe"
  wine "$P" -m pip install -q --no-deps --force-reinstall "$(winpath $whl)"
  wine "$P" -m pip install -q --no-deps --no-index --find-links "$(winpath $WH)" "$(winpath $SRC/shepherd)"
  SP=$WINEPREFIX/drive_c/$v/Lib/site-packages
  cp $SDIM_WIN/shim/*.dll $H/shim/_wine_ucrt_shim.py $H/shim/_wine_ucrt_perturb.py $H/shim/zz_wine_ucrt_*.pth $H/shim/ucrtbase-stubs.txt $SP/
done
wine 'C:\venv\Scripts\python.exe' -P -c "import sdim._backend as b; print(b.report())"
SDIM_NO_NATIVE=1 wine 'C:\venv-pure\Scripts\python.exe' -P -c "import sdim._backend as b; print(b.report())"

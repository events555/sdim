# Source me on the node: the headless Wine environment of the Windows validation (see README.md).
# SDIM_WIN is the node-local work directory (default /tmp/sdim-win; keep it off Lustre).
export SDIM_WIN=${SDIM_WIN:-/tmp/sdim-win}
export WINEROOT=${WINEROOT:-$(ls -d $SDIM_WIN/wine-*-amd64-wow64 2>/dev/null | tail -1)}
export PATH=$WINEROOT/bin:$PATH
export WINEPREFIX=$SDIM_WIN/prefix
export WINEDEBUG=-all
export WINEARCH=win64
export WINEDLLOVERRIDES="mscoree,mshtml,winemenubuilder.exe="
unset DISPLAY WAYLAND_DISPLAY
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Windows path of a Unix path (Wine maps Z: to /).
winpath() { local p; p=$(readlink -f "$1"); echo "Z:${p//\//\\}"; }

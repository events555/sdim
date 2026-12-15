#!/bin/bash
# Run a command inside a rootfs made by setup_rootfs.sh (or a container copy of it, see mkcontainer.sh),
# natively (x86_64 on x86_64: no emulation), with proot. The environment is the image's ENV plus
# HOME=/root and umask 022, as in a container; the rootfs keeps its own /tmp, /root and /project. Host /dev, /proc,
# /sys and the host's DNS files are bound, nothing else unless XBIND says so.
#   xrun.sh <rootfs> <cmd> [args...]
# XWD: cwd inside (default /). XENV: extra "VAR=value ..." for the command. XBIND: extra proot -b args.
set -euo pipefail
ROOT=$(readlink -f "$1"); shift
XDL=${XDL:-/pscratch/sd/s/sohan100/sdim-xplat-linux/dl}
PROOT=${PROOT:-$XDL/bin/proot}
mapfile -t IENV < "$ROOT.env"
mkdir -p "$ROOT.ptmp"
# docker's default umask (and the GitHub runner's): the modes of the files a build writes end up in
# the wheel's zip entries
umask 022
# shellcheck disable=SC2086
exec env -i HOME=/root TERM=dumb "${IENV[@]}" \
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ${XENV:-} \
  PROOT_TMP_DIR="$ROOT.ptmp" PROOT_NO_SECCOMP=${PROOT_NO_SECCOMP:-} \
  "$PROOT" -r "$ROOT" -b /dev -b /proc -b /sys -b /etc/resolv.conf -b /etc/hosts ${XBIND:-} \
  -w "${XWD:-/}" "$@"

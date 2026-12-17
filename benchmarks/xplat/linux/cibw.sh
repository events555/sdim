#!/bin/bash
# Host side: run one cibw_inner.sh step inside container <name> (made by mkcontainer.sh), natively
# with proot, at nice 19. The scripts directory is bound at /xs.
#   cibw.sh <name> <step> <id> [args...]       (steps: see cibw_inner.sh)
# XENV adds environment variables (e.g. "CMAKE_BUILD_PARALLEL_LEVEL=16 SOURCE_DATE_EPOCH=...").
set -uo pipefail
NAME=$1; shift
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
export XBIND="-b $S:/xs ${XBIND:-}" XWD=/
exec nice -n 19 "$S/xrun.sh" "$XBASE/c/$NAME/rootfs" bash /xs/cibw_inner.sh "$@"

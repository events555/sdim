#!/bin/bash
# Build every Linux x86_64 wheel of [tool.cibuildwheel] in ONE fresh container, one identifier after
# the other in cibuildwheel's order, as `cibuildwheel --platform linux` on ubuntu-latest does (tests
# are run separately by test_wheels.sh). CMAKE_BUILD_PARALLEL_LEVEL caps the compile jobs (default 16;
# ninja would otherwise start one per host CPU). Set SOURCE_DATE_EPOCH to make the wheel
# reproducible; cibuildwheel only forwards it when it is set, and wheels.yml does not set it.
#   build_all.sh <container name> <repo.tar.gz | checkout> [identifiers...]
# Output: $XBASE/c/<name>/rootfs/output/*.whl, logs and summary.txt in $XBASE/c/<name>/log/.
set -uo pipefail
NAME=$1; SRC=$2; shift 2
S=$(dirname "$(readlink -f "$0")")
XBASE=${XBASE:-/tmp/sdim-xlinux}
C=$XBASE/c/$NAME
# = cibuildwheel --print-build-identifiers --platform linux on x86_64 for this pyproject.toml
IDS=("$@")
[ ${#IDS[@]} -gt 0 ] || IDS=(cp311-manylinux_x86_64 cp312-manylinux_x86_64 cp313-manylinux_x86_64 cp314-manylinux_x86_64)
"$S/mkcontainer.sh" "$NAME" "$SRC" || exit 1
mkdir -p $C/log
export XENV="CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-16}${SOURCE_DATE_EPOCH:+ SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH} ${XENV:-}"
{
  echo "container $NAME src $SRC XENV=[$XENV] start $(date -Is)"
  for id in "${IDS[@]}"; do
    s=$(date +%s)
    "$S/cibw.sh" "$NAME" build "$id" > $C/log/build-$id.log 2>&1
    rc=$?
    echo "$id rc=$rc wall=$(( $(date +%s) - s ))s $(grep '^TIME' $C/log/build-$id.log | tr '\n' ' ')"
  done
  cd $C/rootfs/output && for w in *.whl; do echo "$(sha256sum $w | cut -c1-64) $(stat -c %s $w) $w"; done
  echo "end $(date -Is)"
} > $C/log/summary.txt 2>&1
cat $C/log/summary.txt

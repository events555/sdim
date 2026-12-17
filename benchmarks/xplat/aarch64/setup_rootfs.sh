#!/bin/bash
# Build the manylinux_2_28_aarch64 rootfs (cibuildwheel v4.4.0 pinned digest) under /tmp/sdim-arm64 on
# this node from the layers downloaded to pscratch, applying OCI whiteouts layer by layer. .complete
# is written only after every layer applied (apply_layer.sh), so a failed run is redone in full.
set -euo pipefail
# shellcheck source=../apply_layer.sh
. "$(dirname "$0")/../apply_layer.sh"
DL=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/dl/arm64
BASE=${ARM64_BASE:-/tmp/sdim-arm64}
ROOT=$BASE/rootfs
mkdir -p $BASE/bin $BASE/ptmp
cp -f $DL/bin/qemu-aarch64 $DL/bin/proot $BASE/bin/
if [ -e $ROOT/.complete ]; then echo "rootfs already complete"; exit 0; fi
if [ "$(tail -n +2 $DL/layers.txt | grep -c .)" -eq 0 ]; then echo "no layers in $DL/layers.txt" >&2; exit 1; fi
rm -rf $ROOT; mkdir -p $ROOT
start=$(date +%s)
tail -n +2 $DL/layers.txt | while read -r digest size || [ -n "$digest" ]; do
  apply_layer "$DL/blobs/${digest#sha256:}" "$ROOT"
done
touch $ROOT/.complete
echo "rootfs done in $(( $(date +%s) - start )) s; $(du -sh $ROOT | cut -f1)"

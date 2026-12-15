#!/bin/bash
# Build the manylinux_2_28_aarch64 rootfs (cibuildwheel v4.4.0 pinned digest) under /tmp/sdim-arm64 on
# this node from the layers downloaded to pscratch, applying OCI whiteouts layer by layer.
set -euo pipefail
DL=${XPLAT:-/pscratch/sd/s/sohan100/sdim-xplat}/dl/arm64
BASE=/tmp/sdim-arm64
ROOT=$BASE/rootfs
mkdir -p $BASE/bin $BASE/ptmp
cp -f $DL/bin/qemu-aarch64 $DL/bin/proot $BASE/bin/
if [ -e $ROOT/.complete ]; then echo "rootfs already complete"; exit 0; fi
rm -rf $ROOT; mkdir -p $ROOT
start=$(date +%s)
tail -n +2 $DL/layers.txt | while read -r digest size; do
  f=$DL/blobs/${digest#sha256:}
  # whiteouts of this layer apply to the layers below it
  tar tzf "$f" | grep -E '(^|/)\.wh\.' | while read -r w; do
    d=$(dirname "$w"); b=$(basename "$w")
    if [ "$b" = ".wh..wh..opq" ]; then
      [ -d "$ROOT/$d" ] && find "$ROOT/$d" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
    else
      rm -rf "$ROOT/$d/${b#.wh.}"
    fi
  done || true
  tar xzf "$f" -C $ROOT --no-same-owner --exclude='.wh.*' --exclude='*/.wh.*' 2>&1 | grep -v -E 'Cannot mknod|Exiting with failure' || true
  chmod -R u+rwX $ROOT 2>/dev/null || true
done
touch $ROOT/.complete
echo "rootfs done in $(( $(date +%s) - start )) s; $(du -sh $ROOT | cut -f1)"

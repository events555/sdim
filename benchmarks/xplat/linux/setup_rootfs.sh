#!/bin/bash
# Unpack an image fetched by fetch_image.py into a rootfs on this node (node-local /tmp), applying
# the layers bottom-up with OCI whiteouts (.wh.<name> deletes <name> of the layers below,
# .wh..wh..opq empties the directory). Every blob's sha256 is verified first. Also writes
# <dest>.env (the image's ENV, one VAR=value per line), which xrun.sh exports.
#   setup_rootfs.sh <image dir under $XDL, e.g. manylinux_2_28_x86_64> [dest]
# Default dest: $XBASE/img/<image>/rootfs, XBASE=/tmp/sdim-xlinux, XDL=<pscratch>/sdim-xplat-linux/dl.
set -euo pipefail
# As docker: file modes as in the image (tar -p; a non-root tar would otherwise apply the umask).
umask 022
IMG=$1
XDL=${XDL:-/pscratch/sd/s/sohan100/sdim-xplat-linux/dl}
XBASE=${XBASE:-/tmp/sdim-xlinux}
DL=$XDL/$IMG
ROOT=${2:-$XBASE/img/$IMG/rootfs}
PY=${HOSTPY:-/opt/cray/pe/python/3.12.12/bin/python3}
if [ -e $ROOT/.complete ]; then echo "rootfs $ROOT already complete"; exit 0; fi
start=$(date +%s)
tail -n +2 $DL/layers.txt | while read -r digest size; do
  echo "${digest#sha256:}  $DL/blobs/${digest#sha256:}"
done | sort -u | sha256sum --quiet -c -
echo "blobs verified in $(( $(date +%s) - start )) s"
rm -rf $ROOT; mkdir -p $ROOT
tail -n +2 $DL/layers.txt | while read -r digest size; do
  f=$DL/blobs/${digest#sha256:}
  tar tzf "$f" | grep -E '(^|/)\.wh\.' | while read -r w; do
    d=$(dirname "$w"); b=$(basename "$w")
    if [ "$b" = ".wh..wh..opq" ]; then
      [ -d "$ROOT/$d" ] && find "$ROOT/$d" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
    else
      rm -rf "$ROOT/$d/${b#.wh.}"
    fi
  done || true
  # Device nodes cannot be created without privileges; proot binds the host's /dev instead.
  tar xzpf "$f" -C $ROOT --no-same-owner --exclude='.wh.*' --exclude='*/.wh.*' 2>&1 \
    | grep -v -E 'Cannot mknod|Exiting with failure' || true
  chmod -R u+rwX $ROOT 2>/dev/null || true
done
$PY -c "
import json, sys
c = json.load(open('$DL/config.json'))
print('\n'.join(c.get('config', {}).get('Env', [])))" > $ROOT.env
touch $ROOT/.complete
echo "rootfs $ROOT done in $(( $(date +%s) - start )) s; $(du -sh $ROOT | cut -f1)"

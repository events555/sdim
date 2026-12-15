#!/bin/bash
# A fresh "container" for one cibuildwheel run: a copy of the pristine manylinux rootfs (as docker
# creates a container from the image), the checkout copied to /project (cibuildwheel copies the
# working tree there), and cibuildwheel's own resources (constraints-python3XY.txt, the test_fail.py
# it puts into the test cwd) under /cibw.
#   mkcontainer.sh <name> <repo.tar.gz | checkout dir> [image]
# Creates $XBASE/c/<name>/rootfs (+ .env). CIBW_RES: cibuildwheel's resources directory.
set -euo pipefail
umask 022
NAME=$1; SRC=$2; IMG=${3:-manylinux_2_28_x86_64}
XBASE=${XBASE:-/tmp/sdim-xlinux}
CIBW_RES=${CIBW_RES:-$(ls -d $XBASE/hostvenv-cibw/lib/python3*/site-packages/cibuildwheel/resources)}
PRISTINE=$XBASE/img/$IMG/rootfs
C=$XBASE/c/$NAME
[ -e $PRISTINE/.complete ] || { echo "no rootfs: run setup_rootfs.sh $IMG"; exit 1; }
s=$(date +%s)
rm -rf $C; mkdir -p $C
cp -a $PRISTINE $C/rootfs
cp $PRISTINE.env $C/rootfs.env
rm -f $C/rootfs/.complete
mkdir -p $C/rootfs/project $C/rootfs/cibw
if [ -d "$SRC" ]; then
  (cd "$SRC" && tar -cf - .) | tar -xf - -C $C/rootfs/project
else
  tar xzf "$SRC" -C $C/rootfs/project
fi
# The modes of a git checkout (actions/checkout): git stores only 644 and 755, the runner's umask is
# 022, and cibuildwheel's tar copy into the container keeps them. The wheel's zip entries carry these
# modes, so they change its sha256. (git archive writes 664/775 by default; tar.umask = 0002.)
chmod -R go-w $C/rootfs/project
cp $CIBW_RES/constraints-python3*.txt $CIBW_RES/testing_temp_dir_file.py $C/rootfs/cibw/
cp ${REQ:-$HOME/sdim-wp7-val/dist/requirements-val.txt} $C/rootfs/cibw/requirements-val.txt
echo "container $C ready in $(( $(date +%s) - s )) s"

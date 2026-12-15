#!/bin/bash
# Run a command inside the emulated manylinux_2_28_aarch64 rootfs on this node:
#   arun.sh <cmd> [args...]     (cwd inside: $AWD, default /tmp/sdim-arm64/work)
# proot -q intercepts execve, so aarch64 child processes run under qemu too. Host /tmp and $HOME
# are bound at the same paths (proot -R). QCPU picks the qemu CPU model (default neoverse-n2 = Azure
# Cobalt 100, the CPU of GitHub's ubuntu-24.04-arm runners).
BASE=/tmp/sdim-arm64
mkdir -p $BASE/work $BASE/ptmp
exec env -i HOME=$HOME USER=$USER TERM=dumb \
  PATH=/opt/clang/bin:/opt/rh/gcc-toolset-14/root/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 LANGUAGE=en_US.UTF-8 \
  AUDITWHEEL_POLICY=manylinux_2_28 AUDITWHEEL_ARCH=aarch64 AUDITWHEEL_PLAT=manylinux_2_28_aarch64 \
  DEVTOOLSET_ROOTPATH=/opt/rh/gcc-toolset-14/root \
  LD_LIBRARY_PATH=/opt/rh/gcc-toolset-14/root/usr/lib64:/opt/rh/gcc-toolset-14/root/usr/lib:/opt/rh/gcc-toolset-14/root/usr/lib64/dyninst:/opt/rh/gcc-toolset-14/root/usr/lib/dyninst \
  PKG_CONFIG_PATH=/usr/local/lib/pkgconfig SSL_CERT_FILE=/opt/_internal/certs.pem \
  PIPX_DISABLE_SHARED_LIBS_AUTO_UPGRADE=1 \
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ${AENV:-} \
  PROOT_TMP_DIR=$BASE/ptmp PROOT_NO_SECCOMP=${PROOT_NO_SECCOMP:-} \
  $BASE/bin/proot -q "$BASE/bin/qemu-aarch64 -cpu ${QCPU:-neoverse-n2}" -R $BASE/rootfs -b /pscratch -w ${AWD:-$BASE/work} "$@"

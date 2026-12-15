#!/bin/bash
# Turn the ubuntu:26.04 rootfs (setup_rootfs.sh ubuntu-26.04) into a stand-in for the GitHub runner
# image `ubuntu-latest` (= ubuntu-26.04, runner-images 20261129.15.1) for the `source` and `pure` jobs:
#   - build-essential from the Ubuntu archive (the runner's default gcc/g++ is 15.2, package gcc 4:15.2.0-5ubuntu1),
#   - CMake 4.5.1 and Ninja 1.13.2 on PATH in /usr/local/bin, as on the runner (here from their PyPI wheels),
#   - CPython 3.13.18 from actions/python-versions (the build that actions/setup-python@v5 installs for
#     "3.13" on ubuntu-26.04 x64), installed by its own setup.sh into /opt/hostedtoolcache.
# The result is $XBASE/img/ubuntu-26.04-runner/rootfs (+ .env with setup-python's variables); jobs copy it.
#   setup_runner.sh
set -euo pipefail
XDL=${XDL:-/pscratch/sd/s/sohan100/sdim-xplat-linux/dl}
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
PYTAR=$XDL/setup-python/python-3.13.18-linux-26.04-x64.tar.gz
PYSHA=f94bec47c63af298ee1fb5daee719ac4f835240e1e4507dc89cc276621eb7d67
DEST=$XBASE/img/ubuntu-26.04-runner/rootfs
if [ -e $DEST/.runner-complete ]; then echo "runner rootfs $DEST already complete"; exit 0; fi
rm -rf $DEST
echo "$PYSHA  $PYTAR" | sha256sum --quiet -c -
"$S/setup_rootfs.sh" ubuntu-26.04 "$DEST"
mkdir -p $DEST/tmp/py && tar xzf "$PYTAR" -C $DEST/tmp/py
# apt and dpkg need (fake) root: proot -0; apt's sandbox user does not exist under proot.
XBIND="-0" "$S/xrun.sh" $DEST bash -c '
  set -e
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o APT::Sandbox::User=root update
  apt-get -o APT::Sandbox::User=root install -y --no-install-recommends build-essential ca-certificates git
  cd /tmp/py && RUNNER_TOOL_CACHE=/opt/hostedtoolcache bash ./setup.sh
  cd / && rm -rf /tmp/py
  P=/opt/hostedtoolcache/Python/3.13.18/x64
  $P/bin/python -m venv /opt/runner-tools
  /opt/runner-tools/bin/pip install --disable-pip-version-check cmake==4.5.1 ninja==1.13.2
  ln -sf /opt/runner-tools/bin/cmake /opt/runner-tools/bin/ctest /opt/runner-tools/bin/cpack /opt/runner-tools/bin/ninja /usr/local/bin/
  apt-get clean
'
P=/opt/hostedtoolcache/Python/3.13.18/x64
# actions/setup-python@v5 on Linux: PATH += install dir and its bin, LD_LIBRARY_PATH = <dir>/lib, *_ROOT_DIR, pythonLocation
{
  echo "PATH=$P/bin:$P:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  echo "pythonLocation=$P"; echo "PKG_CONFIG_PATH=$P/lib/pkgconfig"
  echo "Python_ROOT_DIR=$P"; echo "Python2_ROOT_DIR=$P"; echo "Python3_ROOT_DIR=$P"
  echo "LD_LIBRARY_PATH=$P/lib"
  echo "CI=true"; echo "GITHUB_ACTIONS=true"; echo "RUNNER_OS=Linux"; echo "RUNNER_TOOL_CACHE=/opt/hostedtoolcache"
} > $DEST.env
"$S/xrun.sh" $DEST bash -c 'python -VV; which python pip; gcc --version | head -1; g++ --version | head -1; cmake --version | head -1; ninja --version; cat /etc/os-release | head -2'
touch $DEST/.runner-complete

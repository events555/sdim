#!/bin/bash
set -euo pipefail
candidate=${1:?candidate directory required}
version=${2:?Python version required}
deps=${3:?new or old required}
case "$deps" in new|old) ;; *) echo "invalid dependency set: $deps" >&2; exit 2 ;; esac
memory=$(cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current")
[ "$memory" -lt $((20 * 1024 * 1024 * 1024)) ] || {
    echo "refusing to start above 20 GiB: $memory" >&2
    exit 1
}
sed "s/for deps in new old;/for deps in $deps;/" \
    "$HOME/sdim-wp7-val/reports/b17-pymatrix.d/run.sh" | bash -s -- "$candidate" "$version"

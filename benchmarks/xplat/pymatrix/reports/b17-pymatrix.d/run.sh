#!/bin/bash
set -euo pipefail

# Run on an allowed login node. Each invocation owns /tmp/pymatrix-b17 on that node.
candidate=${1:?candidate directory required}
shift
versions=("$@")
[ "${#versions[@]}" -gt 0 ] || { echo "specify Python versions" >&2; exit 2; }
base=/tmp/pymatrix-b17
[ ! -e "$base" ] || { echo "$base already exists; refusing to reuse it" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
mem=$(cat "$cg")
[ "$mem" -lt $((25 * 1024 * 1024 * 1024)) ] || { echo "cgroup above 25 GiB: $mem" >&2; exit 1; }
mkdir -p "$base/tool" "$base/runs" "$base/cache"
cp "$HOME"/sdim-wp7-val/pymatrix/matrix/{matrix.sh,mworker.sh,mjobs.py,mreport.py,pkgcheck.sh,build-constraints.txt,test-deps.in,timings-b10.txt,perturb.c,stress_cache.py} "$base/tool/"

# Keep all builds and worker state on this node; do not overlap venvs of cells.
sed \
  -e 's@W=/tmp/sdim-matrix-$USER/$NAME@W=/tmp/pymatrix-b17/work/$NAME@' \
  -e 's/-m compileall -q -j 0 /-m compileall -q -j 2 /' \
  -e '/c=${E_CELL\[$i\]}; job=${E_JOB\[$i\]}/a\            if [ "$c" != pkg ] \&\& [ "$(ls "$M/cells/pkg/results" | wc -l)" -lt "${NJOBS[pkg]}" ]; then pending=1; continue; fi' \
  "$base/tool/mworker.sh" > "$base/tool/mworker.sh.new"
chmod --reference="$base/tool/mworker.sh" "$base/tool/mworker.sh.new"
mv -f "$base/tool/mworker.sh.new" "$base/tool/mworker.sh"
sed 's/CMAKE_BUILD_PARALLEL_LEVEL=8/CMAKE_BUILD_PARALLEL_LEVEL=4/' \
  "$base/tool/matrix.sh" > "$base/tool/matrix.sh.new"
chmod --reference="$base/tool/matrix.sh" "$base/tool/matrix.sh.new"
mv -f "$base/tool/matrix.sh.new" "$base/tool/matrix.sh"
sed 's@$(cat $M/PY_3.12)@$(cat "$M/PY_3.12" 2>/dev/null || cat "$M"/PY_3.* | head -1)@' \
  "$base/tool/pkgcheck.sh" > "$base/tool/pkgcheck.sh.new"
chmod --reference="$base/tool/pkgcheck.sh" "$base/tool/pkgcheck.sh.new"
mv -f "$base/tool/pkgcheck.sh.new" "$base/tool/pkgcheck.sh"

export MATRIX_ROOT="$base/runs"
export MATRIX_PYTHONS="$HOME/sdim-wp7-val/pymatrix/python"
export UV_CACHE_DIR="$base/cache"
export TMPDIR="$base"
export MEMCAP_GB=22
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
host=$(hostname -s)
archive="$HOME/sdim-wp7-val/tools/archive-done.sh"
report="$HOME/sdim-wp7-val/reports"

for version in "${versions[@]}"; do
  for deps in new old; do
    tag="b17-py${version/./}-$deps"
    cell="py${version/./}-$deps"
    while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do
      echo "Waiting for shared cgroup memory below 22 GiB before $tag"
      sleep 30
    done
    echo "START $tag $(date)"
    "$base/tool/matrix.sh" "$candidate" -n "$tag" -H "$host:6:2" \
      -p "$version" -d "$deps" -f "" -t 125 -R "$cell" \
      -w "$cell" -o "$report/$tag-auto.md"
    # matrix.sh returns before its SSH child exits; never archive live results.
    for _ in $(seq 1 90); do
      grep -q "^$host done " "$base/runs/$tag/hosts.txt" 2>/dev/null && break
      sleep 10
    done
    grep -q "^$host done " "$base/runs/$tag/hosts.txt" || {
      echo "worker still active: refusing to archive $tag" >&2
      exit 1
    }
    du -sh "$base"
    "$archive" "$tag" "$base/runs/$tag"
    rm -rf "$base/work/$tag"
    echo "END $tag $(date)"
  done
done
rm -rf "$base"

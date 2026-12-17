#!/bin/bash
# t31 Python x dependency matrix on one login node, both dependency sets of one Python in one matrix run:
# cells pkg, pyXY-old, pyXY-new in that order; 8 workers (2 also take fingerprint jobs); the files under
# review first in every cell, one fresh pytest process per file and mode.
# usage: run.sh CANDIDATE_DIR PYTHON_VERSION
set -euo pipefail
candidate=${1:?candidate directory required}
version=${2:?Python version required}
base=/tmp/pymatrix-t31
here="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31"
[ ! -e "$base" ] || { echo "$base already exists; refusing to reuse it" >&2; exit 1; }
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
while [ "$(cat "$cg")" -ge $((22 * 1024 * 1024 * 1024)) ]; do
  echo "waiting for the user cgroup below 22 GiB: $(cat "$cg")"; sleep 30
done
mkdir -p "$base/tool" "$base/runs" "$base/cache"
cp "$HOME"/sdim-wp7-val/pymatrix/matrix/{matrix.sh,mworker.sh,mjobs.py,mreport.py,pkgcheck.sh,build-constraints.txt,test-deps.in,timings-b10.txt,perturb.c,stress_cache.py} "$base/tool/"

# Node-local work dirs; venvs copied from uv's cache, not hard-linked (brief r5 rule 9); cell jobs start
# after the packaging jobs, as in the b17 run.
sed \
  -e 's@W=/tmp/sdim-matrix-$USER/$NAME@W=/tmp/pymatrix-t31/work/$NAME@' \
  -e 's/UV_LINK_MODE=hardlink/UV_LINK_MODE=copy/' \
  -e 's/-m compileall -q -j 0 /-m compileall -q -j 2 /' \
  -e '/c=${E_CELL\[$i\]}; job=${E_JOB\[$i\]}/a\            if [ "$c" != pkg ] \&\& [ "$(ls "$M/cells/pkg/results" | wc -l)" -lt "${NJOBS[pkg]}" ]; then pending=1; continue; fi' \
  "$base/tool/mworker.sh" > "$base/tool/mworker.sh.new"
chmod --reference="$base/tool/mworker.sh" "$base/tool/mworker.sh.new"
mv -f "$base/tool/mworker.sh.new" "$base/tool/mworker.sh"
grep -q "W=/tmp/pymatrix-t31/work" "$base/tool/mworker.sh" && grep -q 'UV_LINK_MODE=copy' "$base/tool/mworker.sh" && grep -q 'pending=1; continue; fi' "$base/tool/mworker.sh"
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
v=${version/./}
tag="t31-py$v"
old="py$v-old"; new="py$v-new"
M="$base/runs/$tag"
args=("$candidate" -n "$tag" -H "$host:8:2" -p "$version" -d "old new" -f "" -t 100 -R "$new" -w "$old $new")

echo "PREP $tag $(date)"
"$base/tool/matrix.sh" "${args[@]}" -x
printf '%s\n' pkg "$old" "$new" > "$M/cells.txt.new"
mv -f "$M/cells.txt.new" "$M/cells.txt"
for c in "$old" "$new"; do
  "$(cat "$M/PY_$version")" "$here/priority.py" "$M/cells/$c/jobs.txt"
done
echo "START $tag $(date)"
"$base/tool/matrix.sh" "${args[@]}" -o "$here/$tag-auto.md"
# matrix.sh can return before its ssh worker exits; never archive live results.
for _ in $(seq 1 90); do
  grep -q "^$host done " "$M/hosts.txt" 2>/dev/null && break
  sleep 10
done
grep -q "^$host done " "$M/hosts.txt" || { echo "worker still active: refusing to archive $tag" >&2; exit 1; }
du -sh "$base"
cd /tmp
"$HOME/sdim-wp7-val/tools/archive-done.sh" "$tag" "$M"
rm -rf "$base"
echo "END $tag $(date)"

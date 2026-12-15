#!/bin/bash
# The reference for the wheels' fingerprint dumps: the validated host build of a WP7 snapshot, in a venv
# made as the sweep makes it (tools/worker.sh setup: uv venv of PY, requirements-val.txt, the snapshot's
# native wheel and shepherd --no-deps), then the cp313 override's fingerprint command with --dump, from
# the snapshot's checkout. Compare with compare_dumps.sh $XBASE/host-<name>/fp-dump <wheel dumps>.
#   host_ref.sh <dist dir with repo.tar.gz and wheels/native/*.whl> <name>
# Output: $XBASE/host-<name>/{repo,venv,fp-dump,fp-allmodes.log}.
set -uo pipefail
D=$(readlink -f "$1"); NAME=$2
XBASE=${XBASE:-/tmp/sdim-xlinux}
PY=${PY:-/opt/cray/pe/python/3.12.12/bin/python3}
UV=${UV:-$HOME/.local/bin/uv}
REQ=${REQ:-$(dirname "$D")/requirements-val.txt}
H=$XBASE/host-$NAME
export UV_CACHE_DIR=${UV_CACHE_DIR:-$XBASE/uv-cache} UV_LINK_MODE=copy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 SDIM_REQUIRE_NATIVE=1
umask 022
rm -rf "$H"; mkdir -p "$H/repo"
tar xzf "$D/repo.tar.gz" -C "$H/repo" || exit 1
$UV venv -q -p "$PY" "$H/venv" || exit 1
$UV pip install -q -p "$H/venv/bin/python" -r "$REQ" || exit 1
$UV pip install -q -p "$H/venv/bin/python" --no-deps "$D"/wheels/native/*.whl "$H/repo/shepherd" || exit 1
cd "$H/repo"
"$H/venv/bin/python" -P -c "import sdim, sdim._native, sdim._backend as b; print(sdim.__file__); print(b.report()); assert '$H/venv/' in sdim.__file__" \
  > "$H/fp-allmodes.log" 2>&1 || { cat "$H/fp-allmodes.log"; exit 1; }
s=$(date +%s)
nice -n 19 "$H/venv/bin/python" -P benchmarks/fingerprints.py --check benchmarks/fingerprints.json --all-modes \
  --dump "$H/fp-dump" >> "$H/fp-allmodes.log" 2>&1
rc=$?
echo "rc=$rc wall=$(( $(date +%s) - s ))s" >> "$H/fp-allmodes.log"
tail -3 "$H/fp-allmodes.log"
exit $rc

#!/bin/bash
# Re-run the b12m sanitizer gate (sanitize-b12m.md) on one node.  Usage: run.sh <repo.tar.gz>
# Needs: GCC 14, uv, a pinned requirements file SAN_REQ (requirements-b12m.txt is the one used).
# Runs everything nice -n 19 and single-threaded; ~1.5 h on a login node (TSan job set: tsan_jobs.sh).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export SAN_DIR=${SAN_DIR:-/tmp/sanitize-b12m} SAN_REQ=${SAN_REQ:-$here/requirements-b12m.txt}
mkdir -p "$SAN_DIR/src" && tar xzf "$1" -C "$SAN_DIR/src" --strip-components=${STRIP:-1}
S=$SAN_DIR/src/benchmarks/sanitize
JOBS=8 bash $S/build.sh asan "$SAN_DIR/src"            # ASan+UBSan, -D_GLIBCXX_ASSERTIONS
JOBS=8 bash $S/build.sh tsan "$SAN_DIR/src"
JOBS=8 bash $S/build.sh fortify "$SAN_DIR/src"         # also the "pure" interpreter (SDIM_NO_NATIVE=1)
cp "$here"/*.py "$here"/*.sh "$SAN_DIR/"
LOG_TAG=asan-focus bash $S/suite.sh asan 6              # 44 sdim test files reaching native code
LOG_TAG=tsan-focus bash $S/tsan_jobs.sh                 # 13 jobs incl. stress_cache STRESS_SHARED=1 x3 seeds
for c in pure asan asan-scalar asan-sse2 fortify; do    # differential fuzz, outputs must be byte-identical
  JOBS="cases:400:1 mutate:150:1 boundary:0:1 invalid:0:1 threads:200:1" bash $S/fuzz_b11.sh $c
done
JOBS="threads:200:1 mutate:150:1 boundary:0:1" bash $S/fuzz_b11.sh tsan
P=5 bash "$SAN_DIR/shep.sh"                             # shepherd decode tests under ASan
bash "$SAN_DIR/repro_all.sh" asan; bash "$SAN_DIR/repro_core.sh" asan   # reviewers' private-API reproducers
for m in pure release asan; do                          # public-API probes (F6/F4/F1/threads) and P1
  case $m in pure) e="SDIM_NO_NATIVE=1"; py=$SAN_DIR/fortify/bin/python;; release) e=; py=$SAN_DIR/fortify/bin/python;;
             asan) e=; py="$S/run.sh asan python";; esac
  env $e PYTHONPATH=$SAN_DIR/src/shepherd/src $py -P "$SAN_DIR/public_probe.py" > "$SAN_DIR/logs/probe-$m.txt" 2>&1
  env $e PYTHONPATH=$SAN_DIR/src/shepherd/src $py -P "$SAN_DIR/p1_compiled_matching_decoder.py"; echo "P1 $m rc=$?"
done
$S/run.sh asan python -P "$SAN_DIR/n1_decode_tables_width.py"; echo "N1 rc=$? (expected: UBSan store to null pointer)"

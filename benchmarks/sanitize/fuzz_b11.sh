#!/bin/bash
# Run fuzz_b11.py in every mode under several configurations and diff each against the pure run.
# Usage: P=6 [JOBS="mode:cases:seed ..."] fuzz_b11.sh [config...]   configs: pure asan asan-sse2 asan-scalar fortify tsan
# Needs SAN_DIR with the venvs made by build.sh. Outputs go to $SAN_DIR/fuzz/<config>-<job>.txt.
set -u
here=$(cd "$(dirname "$0")" && pwd)
SAN_DIR=${SAN_DIR:-/tmp/sdim-sanitize}
out=$SAN_DIR/fuzz
mkdir -p "$out"
configs=${*:-pure asan asan-sse2 asan-scalar fortify}
JOBS=${JOBS:-"cases:400:1 cases:400:2 mutate:150:1 mutate:150:2 boundary:0:1 invalid:0:1 threads:100:1"}

run() {
  config=$1 job=$2
  IFS=: read -r mode cases seed <<< "$job"
  file=$out/$config-$mode-$seed.txt
  cmd=(python -P "$here/fuzz_b11.py" "$mode" "$cases" "$seed")
  start=$(date +%s)
  case $config in
    pure) SDIM_NO_NATIVE=1 nice -n 19 "$SAN_DIR/fortify/bin/${cmd[@]}" > "$file" 2>&1 ;;
    fortify) SDIM_REQUIRE_NATIVE=1 nice -n 19 "$SAN_DIR/fortify/bin/${cmd[@]}" > "$file" 2>&1 ;;
    asan) SDIM_REQUIRE_NATIVE=1 nice -n 19 "$here/run.sh" asan "${cmd[@]}" > "$file" 2>&1 ;;
    asan-sse2) SDIM_NATIVE_ISA=sse2 SDIM_REQUIRE_NATIVE=1 nice -n 19 "$here/run.sh" asan "${cmd[@]}" > "$file" 2>&1 ;;
    asan-scalar) SDIM_NATIVE_ISA=scalar SDIM_REQUIRE_NATIVE=1 nice -n 19 "$here/run.sh" asan "${cmd[@]}" > "$file" 2>&1 ;;
    tsan) SDIM_REQUIRE_NATIVE=1 nice -n 19 "$here/run.sh" tsan "${cmd[@]}" > "$file" 2>&1 ;;
  esac
  rc=$?
  printf '%s\t%s\t%s\t%ss\t%s lines\n' "$config" "$job" "$rc" "$(( $(date +%s) - start ))" "$(wc -l < "$file")" >> "$out/runs.tsv"
}
export -f run
export here out SAN_DIR

for c in $configs; do for j in $JOBS; do echo "$c $j"; done; done | xargs -P "${P:-6}" -L 1 bash -c 'run "$0" "$1"'

echo "== diffs against pure (lines differing; reports)"
for f in "$out"/*.txt; do
  name=$(basename "$f")
  case $name in pure-*|smoke-*) continue ;; esac
  ref=$out/pure-$(echo "$name" | sed -E 's/^(asan-sse2|asan-scalar|[a-z]+)-//')
  [ -f "$ref" ] || continue
  d=$(diff "$ref" "$f" | grep -c '^[<>]')
  r=$(grep -cE 'ERROR: AddressSanitizer|runtime error:|WARNING: ThreadSanitizer' "$f")
  printf '%s\tdiff=%s\treports=%s\n' "$name" "$d" "$r"
done
# TSan writes its reports to log_path (run.sh), not to the output.
ls "$SAN_DIR"/logs/tsan/tsan.* 2>/dev/null | sed 's/^/tsan report file: /'

#!/bin/bash
# Run every test file of sdim and shepherd, one pytest process per file, under a sanitizer variant.
# Usage: suite.sh <variant> [parallel] [pytest args...]
# Writes $D/logs/<variant>/<suite>__<file>.log and a summary table $D/logs/<variant>/summary.tsv.
# LOG_TAG=name writes to $D/logs/<name> instead (e.g. for a forced SDIM_NATIVE_ISA); FILES="tests/a.py
# tests/b.py" runs only those sdim files; LIST=file runs the "<suite> tests/<file>.py" lines of file.
set -uo pipefail
variant=$1; P=${2:-8}; shift; shift || true
here=$(cd "$(dirname "$0")" && pwd)
D=${SAN_DIR:-/tmp/sdim-sanitize}
SRC=$(cd "$here/../.." && pwd)
L=$D/logs/${LOG_TAG:-$variant}
mkdir -p "$L"
: > "$L/summary.tsv"
one() {
  suite=$1; f=$2; shift 2
  if [ "$suite" = sdim ]; then cd "$SRC"; else cd "$SRC/shepherd"; fi
  log=$L/${suite}__$(basename "$f" .py).log
  start=$(date +%s)
  timeout 7200 "$here/run.sh" "$variant" python -P -m pytest -q -p no:cacheprovider \
    --import-mode=append "$f" "$@" > "$log" 2>&1
  rc=$?
  tail=$(grep -E '^(=+ )?[0-9]+ (passed|failed|error)|no tests ran' "$log" | tail -1 | tr -d '=')
  printf '%s\t%s\t%s\t%ss\t%s\n' "$suite" "$f" "$rc" "$(( $(date +%s) - start ))" "$tail" >> "$L/summary.tsv"
}
export -f one; export variant D SRC L here
{
  if [ -n "${LIST:-}" ]; then
    cat "$LIST"                        # lines "<sdim|shepherd> tests/<file>.py", e.g. to resume a run
  elif [ -n "${FILES:-}" ]; then
    for f in $FILES; do echo "sdim $f"; done
  else
    for f in "$SRC"/tests/test_*.py; do echo "sdim tests/$(basename "$f")"; done
    for f in "$SRC"/shepherd/tests/test_*.py; do echo "shepherd tests/$(basename "$f")"; done
  fi
} | xargs -P "$P" -L 1 bash -c 'one "$0" "$1" '"$*"
sort "$L/summary.tsv" -o "$L/summary.tsv"
awk -F'\t' '$3 != 0' "$L/summary.tsv"
echo "files: $(wc -l < "$L/summary.tsv"), nonzero rc: $(awk -F'\t' '$3 != 0' "$L/summary.tsv" | wc -l)"

#!/bin/bash
set -euo pipefail
base=/tmp/pymatrix-b17
[ ! -e "$base" ] || { echo "$base is occupied" >&2; exit 1; }
mkdir -p "$base"
trap 'rm -rf /tmp/pymatrix-b17' EXIT
log=/global/cfs/cdirs/m4980/sohan100/sdim-archive/ARCHIVE_LOG.tsv
out="$HOME/sdim-wp7-val/reports/b17-pymatrix.d"
baseline="$HOME/sdim-wp7-val/pymatrix/runs/b12m"
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
for cell in "$@"; do
  case "$cell" in py31[1-4]-new|py31[1-4]-old) ;; *) echo "invalid cell: $cell" >&2; exit 2 ;; esac
  tag="b17-$cell"
  line=$(awk -F '\t' -v tag="$tag" '$7 == tag { line = $0 } END { print line }' "$log")
  [ -n "$line" ] || { echo "missing archive: $tag" >&2; exit 1; }
  archive=$(printf '%s\n' "$line" | cut -f5)
  sum=$(printf '%s\n' "$line" | cut -f6)
  printf '%s  %s\n' "$sum" "$archive" | sha256sum -c -
  mkdir -p "$base/ref/cells"
  ln -s "$baseline/cells/$cell" "$base/ref/cells/$cell"
  zstd -dc "$archive" | tar -xf - -C "$base"
  "$py" "$out/audit.py" "$base/$tag" > "$out/audit-$cell.txt"
  "$py" "$HOME/sdim-wp7-val/reports/b12m-pymatrix.d/cmp_runs.py" \
    "$base/ref" "$base/$tag" > "$out/compare-$cell.txt"
  "$py" "$out/compare_warnings.py" "$baseline/cells/$cell" "$base/$tag/cells/$cell" \
    > "$out/warnings-$cell.txt"
  echo "$cell $archive $sum"
  grep -E '^rc changes|^count changes|^duration outliers' "$out/compare-$cell.txt"
  cat "$out/warnings-$cell.txt"
  grep -E '^(NONZERO|MISSING_LOG|MALFORMED|NUMBA_WARNING|BUILD_WARNING|WARNINGS)' "$out/audit-$cell.txt" || true
  rm -rf "$base/ref" "$base/$tag"
done

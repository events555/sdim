#!/bin/bash
# Extract the t31 run archive of each named Python run (latest per tag in ARCHIVE_LOG.tsv, sha256 checked) to
# /tmp/pymatrix-t31-ref/t31-py3X on this node, for t31cmp.py, after run.sh removed the live run.  usage: t31ref.sh py3X...
set -euo pipefail
log=/global/cfs/cdirs/m4980/sohan100/sdim-archive/ARCHIVE_LOG.tsv
dest=/tmp/pymatrix-t31-ref
mkdir -p "$dest"
for cell in "$@"; do
  case "$cell" in py31[1-4]) ;; *) echo "invalid cell: $cell" >&2; exit 2 ;; esac
  tag="t31-$cell"
  [ -d "$dest/$tag" ] && continue
  line=$(awk -F '\t' -v tag="$tag" '$7 == tag { line = $0 } END { print line }' "$log")
  [ -n "$line" ] || { echo "missing archive: $tag" >&2; exit 1; }
  archive=$(printf '%s\n' "$line" | cut -f5)
  sum=$(printf '%s\n' "$line" | cut -f6)
  printf '%s  %s\n' "$sum" "$archive" | sha256sum -c --quiet -
  mkdir -p "$dest/.x-$tag"
  zstd -dc "$archive" | tar -xf - -C "$dest/.x-$tag"
  mv -f "$dest/.x-$tag/$tag" "$dest/$tag"
  rmdir "$dest/.x-$tag"
  echo "$tag $archive $sum"
done

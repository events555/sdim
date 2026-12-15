#!/bin/bash
# Extract the b17 archive of each named cell (latest per tag in ARCHIVE_LOG.tsv, sha256 checked) to
# /tmp/pymatrix-t31-ref/b17-CELL on this node, for t31cmp.py.  usage: b17ref.sh CELL...
set -euo pipefail
log=/global/cfs/cdirs/m4980/sohan100/sdim-archive/ARCHIVE_LOG.tsv
dest=/tmp/pymatrix-t31-ref
mkdir -p "$dest"
for cell in "$@"; do
  case "$cell" in py31[1-4]-new|py31[1-4]-old) ;; *) echo "invalid cell: $cell" >&2; exit 2 ;; esac
  tag="b17-$cell"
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

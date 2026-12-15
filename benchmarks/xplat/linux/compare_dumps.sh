#!/bin/bash
# Compare fingerprint dumps (fingerprints.py --dump <dir>: one file per fingerprint key holding the
# hashed value in readable form, floats as float.hex) with a reference dump, file by file.
#   compare_dumps.sh <reference dir> <dir>...
set -uo pipefail
REF=$1; shift
echo "reference $REF: $(ls "$REF" | wc -l) files, sha256 of the sorted listing+contents $(cd "$REF" && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)"
for d in "$@"; do
  n=$(ls "$d" | wc -l)
  h=$(cd "$d" && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
  out=$(diff -rq "$REF" "$d")
  nd=$(printf '%s' "$out" | grep -c . || true)
  echo "$d: $n files, $h, $nd differences"
  [ -n "$out" ] && printf '%s\n' "$out" | head -20
done

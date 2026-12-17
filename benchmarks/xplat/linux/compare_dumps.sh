#!/bin/bash
# Compare fingerprint dumps (fingerprints.py --dump <dir>: one file per fingerprint key holding the
# hashed value in readable form, floats as float.hex) with a reference dump, file by file.
#   compare_dumps.sh <reference dir> <dir>...
# Exit status: 0 if every dir has the reference's files with the same contents, 1 otherwise. A dump
# directory that is missing or unreadable is a failed comparison: diff exits with status 2 then, and
# its message is printed.
set -uo pipefail
if [ $# -lt 2 ]; then echo "usage: compare_dumps.sh <reference dir> <dir>..." >&2; exit 1; fi
REF=$1; shift
bad=0
summary() {
  # The number of files and a hash of the sorted listing and contents, or the reason there are none.
  if [ -d "$1" ] && [ -r "$1" ] && [ -x "$1" ]; then
    echo "$(find "$1" -type f | wc -l) files, $(cd "$1" && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)"
  else
    echo "not a readable directory"
  fi
}
echo "reference $REF: $(summary "$REF")"
for d in "$@"; do
  if [ ! -d "$d" ] || [ ! -d "$REF" ]; then
    echo "$d: comparison failed: $([ -d "$REF" ] && echo "$d" || echo "$REF") is not a directory"
    bad=1
    continue
  fi
  out=$(diff -rq "$REF" "$d" 2>&1)
  status=$?
  if [ "$status" -gt 1 ]; then
    echo "$d: $(summary "$d"), comparison failed (diff exit status $status)"
    printf '%s\n' "$out" | head -20
    bad=1
    continue
  fi
  nd=$(printf '%s' "$out" | grep -c . || true)
  echo "$d: $(summary "$d"), $nd differences"
  if [ "$status" -ne 0 ] || [ -n "$out" ]; then printf '%s\n' "$out" | head -20; bad=1; fi
done
exit $bad

#!/bin/bash
# Compare fuzz_b17.sh outputs: every finished file of each config against the pure file of the same
# mode and seed (pure files missing are run first when CATCHUP=1), and count sanitizer reports.
# Usage: SAN_DIR=... fuzz_b17_compare.sh <dir with config subdirs (copied from all nodes)>
set -u
here=$(cd "$(dirname "$0")" && pwd)
D=${1:?}; SAN_DIR=${SAN_DIR:-/tmp/sanitize-b17}
if [ "${CATCHUP:-0}" = 1 ]; then
  for f in "$D"/*/*-*.txt; do b=$(basename "$f"); [ -e "$D/pure/$b" ] || echo "${b%.txt}"; done | sort -u |
    xargs -r -P "${P:-4}" -I{} bash -c 'm=${1%-*}; s=${1##*-}; modes=(dem decode hostile reent); cases=(12 6 3 6);
      n=0; [ "$m" = bounds ] || n=${cases[$((s % 4))]}
      (cd /tmp && ulimit -v 6291456 && SDIM_NO_NATIVE=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$SAN_DIR/numbacache-pure \
        nice -n 19 $SAN_DIR/pure/bin/python -P '"$here"'/fuzz_b17.py $m $n $s) > '"$D"'/pure/$1.txt 2>&1' _ {}
fi
printf 'config\tfiles\tfinished\tcompared\tdiffering\treports\n'
for c in "$D"/*/; do
  c=$(basename "$c"); [ "$c" = pure ] && continue
  files=0 fin=0 cmp=0 dif=0 rep=0
  for f in "$D/$c"/*-*.txt; do
    files=$((files + 1)); b=$(basename "$f")
    r=$(grep -cE "ERROR: AddressSanitizer|runtime error:|WARNING: ThreadSanitizer|ERROR: LeakSanitizer|SUMMARY: UndefinedBehavior" "$f")
    rep=$((rep + r)); [ "$r" -gt 0 ] && echo "REPORT $c/$b" >&2
    tail -1 "$f" | grep -q '^done$' || { echo "UNFINISHED $c/$b: $(tail -1 "$f" | cut -c1-120)" >&2; continue; }
    fin=$((fin + 1))
    [ -e "$D/pure/$b" ] && tail -1 "$D/pure/$b" | grep -q '^done$' || continue
    cmp=$((cmp + 1))
    # Only the fuzz's own lines: warnings carry site-packages paths that differ by venv.
    if ! diff -q <(grep -E '^(dem|decode|hostile|reent|bounds|done)' "$f") <(grep -E '^(dem|decode|hostile|reent|bounds|done)' "$D/pure/$b") > /dev/null; then
      dif=$((dif + 1)); echo "DIFF $c/$b" >&2
      diff <(grep -E '^(dem|decode|hostile|reent|bounds|done)' "$f") <(grep -E '^(dem|decode|hostile|reent|bounds|done)' "$D/pure/$b") | head -6 >&2
    fi
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$c" "$files" "$fin" "$cmp" "$dif" "$rep"
done

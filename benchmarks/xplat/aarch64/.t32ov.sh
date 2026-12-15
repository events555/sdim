#!/bin/bash
# t32 (833185b) = t31 82edc39 + docs + pure-Python sdim/dem_legacy.py (+ tests/test_audit_restored.py); no native,
# CMake or pyproject change. Copies of the t31 venvs get t32's sdim/*.py laid over the installed files that differ
# (new file + mv -f), then a check that every installed sdim/*.py equals t32's; then the files that exercise the change
# run in both modes from the t32 checkout (qworker.sh, same result lines as the queues).
#   .t32ov.sh       (on the compute node; CAPF default cap-t31)
T=$HOME/sdim-wp7-val/tools/arm64; B=/tmp/sdim-arm64; W=$B/work; S=$W/t32; s0=$(date +%s)
export CAPF=${CAPF:-$T/cap-t31}
for m in n p; do
  v=$B/vt32$m; rm -rf $v; cp -a $B/vt31$m $v
  sp=$v/lib/python3.13/site-packages
  for f in $(cd $S && find sdim -name '*.py' | sort); do
    [ -e $sp/$f ] || { echo "vt32$m: not installed: $f"; continue; }
    cmp -s $S/$f $sp/$f || { cp $S/$f $sp/$f.new && mv -f $sp/$f.new $sp/$f && echo "vt32$m: replaced $f"; }
  done
  d=0; for f in $(cd $S && find sdim -name '*.py'); do [ -e $sp/$f ] && ! cmp -s $S/$f $sp/$f && d=$((d+1)); done
  echo "vt32$m: installed sdim/*.py differing from t32 after: $d ($(( $(date +%s) - s0 )) s)"
done
Q=$B/q-t32; rm -rf $Q; mkdir -p $Q
for f in test_audit_restored test_dem_compact test_api_hygiene; do
  for mo in native numba; do echo "t:$mo:tests/$f.py"; done
done > $Q/jobs.txt
echo "q-t32: $(wc -l < $Q/jobs.txt) jobs from $(date +%T)"
$T/qworker.sh $Q 6 $S $B/vt32n $B/vt32p > $Q/worker.log 2>&1
echo "T32-DONE $(date +%T) wall $(( $(date +%s) - s0 )) s"
for r in $Q/results/*; do echo "$(basename $r) $(cut -c1-160 $r)"; done
grep -h "^FAILED" $Q/logs/* 2>/dev/null

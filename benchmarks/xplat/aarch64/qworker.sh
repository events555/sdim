#!/bin/bash
# Host side: claim-and-run worker over a job list shared by several nodes, like the x86_64 sweep's worker.sh (same
# job syntax and result files, so the results compare file by file), running each job in the emulated aarch64 rootfs.
#   qworker.sh <queue dir with jobs.txt> <nproc> [src] [native venv] [pure venv]
# Jobs: t:<native|numba>:<tests/x.py | shepherd/tests/x.py>, stress:<mode>:<seed>, sstress:<mode>:<seed>,
# race:<mode>:x. native = SDIM_REQUIRE_NATIVE=1 in the native venv; numba = SDIM_NO_NATIVE=1 in the pure venv.
# A job is claimed with an atomic mkdir in <queue>/claims; its result line goes to <queue>/results/<name>.
# With CAP (or CAPF, a file holding the cap, read each time) one spawner starts single-job workers, at most <nproc> at
# once and only while this user's emulated processes on this host (any run, any candidate) number fewer than the cap.
# SKIP (a bash regex) leaves matching jobs to the other hosts' workers, e.g. SKIP='^(stress|race):' on the shared
# login nodes: those jobs run 8 threads at a 1e-6 s GIL switch interval, which proot's ptrace layer slows by orders
# of magnitude (probe/gil_switch.py; see README). BARE=1 runs the stress, sstress and race jobs under bare qemu
# (brun.sh, no proot; their result lines say host=<host>-bare) instead. ONLY="<job> ..." runs just the named jobs, in
# parallel and whether claimed or not, overwriting their result files (reruns).
set -u
Q=$1; N=$2; SRC=${3:-/tmp/sdim-arm64/work/b11}; VN=${4:-/tmp/sdim-arm64/v11n}; VP=${5:-/tmp/sdim-arm64/v11p}
T=$(cd "$(dirname "$0")" && pwd)   # logical path: the rootfs binds $HOME by its own path
. $T/results.sh || exit 1
mkdir -p $Q/claims $Q/results $Q/logs
host=$(hostname)
# The WP7 sweep's cache-publication stress script (not in the repository).
STRESS=${STRESS:-$HOME/sdim-wp7-val/tools/stress_cache.py}
run_job() {
  local job=$1 name=${1//\//_}; name=${name//:/__}
  local log=$Q/logs/$name.log kind=${job%%:*} rest=${job#*:}
  local mode=${rest%%:*} target=${rest#*:} venv envm
  if [ "$mode" = numba ]; then venv=$VP; envm="SDIM_NO_NATIVE=1"; else venv=$VN; envm="SDIM_REQUIRE_NATIVE=1"; fi
  envm="$envm MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0"   # as the x86_64 sweep's worker.sh
  local s=$(date +%s) rc tag= py=($T/arun.sh $venv/bin/python)
  [ -n "${BARE:-}" ] && [ $kind != t ] && { py=($T/brun.sh $venv); tag=-bare; }
  case $kind in
    t) local wd=$SRC f=$target
       [[ $target == shepherd/* ]] && { wd=$SRC/shepherd; f=${target#shepherd/}; }
       AWD=$wd AENV="$envm" timeout 14400 nice -n 19 $T/arun.sh $venv/bin/python -P -m pytest -q -p no:cacheprovider \
           --import-mode=append --durations=5 $f > $log 2>&1; rc=$? ;;
    stress|sstress) local sh=0; [ $kind = sstress ] && sh=1
       AWD=/tmp AENV="$envm STRESS_SHARED=$sh" timeout 14400 nice -n 19 "${py[@]}" -P \
           $STRESS 40 $target > $log 2>&1; rc=$? ;;
    race) rc=0
       : > $log   # pytest_status counts the summary lines of this run's log only
       for i in 1 2 3 4 5; do
         AWD=$SRC/shepherd AENV="$envm" timeout 7200 nice -n 19 "${py[@]}" -P -m pytest -q \
             -p no:cacheprovider --import-mode=append tests/test_pymatching_batch.py tests/test_magic_exact_correction.py \
             -k thread >> $log 2>&1 || rc=1
       done ;;
    *) echo "unknown job $job" > $log; rc=2 ;;
  esac
  local last=$(grep -E 'passed|failed|error|skipped|no tests ran|check against|stress |Error' $log | tail -1)
  # proot exits with the status of the last process to end: pytest jobs take their status from pytest's
  # summary lines (results.sh, five runs for race), other jobs need a result line at all.
  case $kind in
    t) rc=$(pytest_status $log $rc 1 empty-ok) ;;   # one file: a file without tests passes
    race) rc=$(pytest_status $log $rc 5) ;;
    *) [ -z "$last" ] && [ $rc = 0 ] && rc=99 ;;
  esac
  echo "rc=$rc host=$host$tag secs=$(( $(date +%s) - s )) job=$job :: $last" > $Q/results/$name
}
worker() {  # [max jobs]
  local max=${1:-0} k=0
  while read -r job; do
    [ -z "$job" ] && continue
    local name=${job//\//_}; name=${name//:/__}
    [ -e $Q/STOP ] && break
    [ -n "${SKIP:-}" ] && [[ $job =~ $SKIP ]] && continue
    mkdir $Q/claims/$name 2>/dev/null || continue
    echo "$host" > $Q/claims/$name/host
    run_job "$job"
    k=$((k + 1)); [ $max -gt 0 ] && [ $k -ge $max ] && break
  done < $Q/jobs.txt
}
if [ -n "${ONLY:-}" ]; then
  for job in $ONLY; do run_job "$job" & sleep 1; done
  wait; exit 0
fi
cap() { local c=; [ -n "${CAPF:-}" ] && c=$(cat $CAPF 2>/dev/null); echo ${c:-${CAP:-$N}}; }
if [ -n "${CAP:-}${CAPF:-}" ]; then
  total=$(grep -c . $Q/jobs.txt)
  while [ ! -e $Q/STOP ] && [ $(ls $Q/claims | wc -l) -lt $total ]; do
    if [ $(jobs -rp | wc -l) -lt $N ] && [ $(pgrep -u $USER -fc "^/tmp/sdim-arm64/bin/qemu-aarch64") -lt $(cap) ]; then
      worker 1 &
      sleep 5   # until its emulated process shows up in the count
    else
      sleep 20
    fi
  done
else
  for i in $(seq 1 $N); do worker & sleep 1; done
fi
wait
echo "$host done $(date)" >> $Q/hosts-done.txt

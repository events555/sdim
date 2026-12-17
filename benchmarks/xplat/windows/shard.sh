#!/bin/bash
# One test file under Wine: shard.sh <label> <test file> (run from the checkout root; see run_shards.sh).
H=$(dirname "$(readlink -f "$0")"); source $H/winenv.sh
LABEL=$1; f=$2
PY=${PY:-'C:\venv\Scripts\python.exe'}
OUT=$SDIM_WIN/out/$LABEL; mkdir -p $OUT
name=$(basename "$f" .py)
t0=$(date +%s)
nice -n 19 wine "$PY" -P -m pytest -q -rs -p no:cacheprovider --import-mode=append --durations=5 "$f" > $OUT/$name.log 2>&1
rc=$?
last=$(grep -E '(passed|failed|error|skipped|no tests ran)' $OUT/$name.log | tail -1)
# A file that holds no tests (pytest: "no tests ran", exit 5) is an empty shard, not a failure.
[ $rc -eq 5 ] && grep -qE '^(=+ )?no tests ran in ' <<< "$last" && rc=0
echo "$name rc=$rc wall=$(( $(date +%s)-t0 ))s :: $last" >> $OUT/summary.txt

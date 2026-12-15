#!/bin/bash
# run_shards.sh <label> <parallel> <tests|shepherd/tests> [file-regex]: pytest under Wine, one process
# per test file (test_tomography.py excluded, as in CI), -P and --import-mode=append from the checkout
# ${SRC:-$SDIM_WIN/src} so the INSTALLED package is tested. Results: $SDIM_WIN/out/<label>/summary.txt.
# Env: PY, SDIM_NO_NATIVE, SDIM_REQUIRE_NATIVE, SDIM_WINE_UCRT_SHIM=1 (needed for NumPy complex ufuncs).
LABEL=$1; P=$2; DIR=$3; RE=${4:-.}
H=$(dirname "$(readlink -f "$0")"); export SDIM_WIN=${SDIM_WIN:-/tmp/sdim-win}
cd ${SRC:-$SDIM_WIN/src}
[ "$DIR" = shepherd/tests ] && cd shepherd && DIR=tests
OUT=$SDIM_WIN/out/$LABEL; mkdir -p $OUT; : > $OUT/summary.txt
t0=$(date +%s); echo "start $(date -Is) host $(hostname) P=$P PY=${PY:-venv} SDIM_NO_NATIVE=${SDIM_NO_NATIVE:-} SHIM=${SDIM_WINE_UCRT_SHIM:-0} SRC=$PWD" > $OUT/run.log
ls $DIR/test_*.py | grep -v 'test_tomography.py' | grep -E "$RE" | xargs -P $P -I{} bash $H/shard.sh $LABEL {}
echo "done wall=$(( $(date +%s)-t0 ))s end $(date -Is)" >> $OUT/run.log

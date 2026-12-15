#!/bin/bash
# CI's Windows fingerprint step under Wine: fp_canon.sh <label> [extra fingerprints.py args]
# Env: PY (Windows python, default C:\venv), SRC (checkout, default $SDIM_WIN/src), MODES (default
# --all-modes; set it empty for the current backend only), SDIM_NO_NATIVE, SDIM_WINE_LIBM_PERTURB.
# Log $SDIM_WIN/out/<label>.log, values in $SDIM_WIN/out/<label>-dump.
H=$(dirname "$(readlink -f "$0")"); source $H/winenv.sh
PY=${PY:-'C:\venv\Scripts\python.exe'}
LABEL=${1:-fp-canon}
OUT=$SDIM_WIN/out; mkdir -p $OUT
cd ${SRC:-$SDIM_WIN/src}
t0=$(date +%s)
echo "start $(date -Is) host $(hostname) py $PY src $PWD modes ${MODES---all-modes} SDIM_NO_NATIVE=${SDIM_NO_NATIVE:-} PERTURB=${SDIM_WINE_LIBM_PERTURB:-}" > $OUT/$LABEL.log
nice -n 19 wine "$PY" -P benchmarks/fingerprints.py --check benchmarks/fingerprints.json ${MODES---all-modes} --dump "$(winpath $OUT)\\$LABEL-dump" "${@:2}" >> $OUT/$LABEL.log 2>&1
echo "rc=$? wall=$(( $(date +%s)-t0 ))s end $(date -Is)" >> $OUT/$LABEL.log

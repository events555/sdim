#!/bin/bash
# Calibration against the last real Windows CI run (48901025953, commit d95e5bf): fingerprints of a
# d95e5bf checkout ($SDIM_WIN/src-d95) under Wine in numba mode, from source via PYTHONPATH on top of
# C:\venv-pure, against d95e5bf's own baseline; compare the dump with CI's using cmp_dumps.py.
#   fp_calib_d95.sh <label> <q...>     (SDIM_WINE_LIBM_PERTURB=<salt> for the perturbed control)
H=$(dirname "$(readlink -f "$0")"); source $H/winenv.sh
LABEL=$1; shift
OUT=$SDIM_WIN/out; mkdir -p $OUT
cd $SDIM_WIN/src-d95
S=$(winpath .)
export SDIM_NO_NATIVE=1 PYTHONPATH="$S;$S\\shepherd\\src"
t0=$(date +%s)
echo "start $(date -Is) host $(hostname) d95e5bf numba q=$* PERTURB=${SDIM_WINE_LIBM_PERTURB:-}" > $OUT/$LABEL.log
nice -n 19 wine 'C:\venv-pure\Scripts\python.exe' -c "import sdim, shepherd; print(sdim.__file__, shepherd.__file__)" >> $OUT/$LABEL.log 2>&1
nice -n 19 wine 'C:\venv-pure\Scripts\python.exe' benchmarks/fingerprints.py --check benchmarks/fingerprints.json --q "$@" --dump "$(winpath $OUT)\\$LABEL-dump" >> $OUT/$LABEL.log 2>&1
echo "rc=$? wall=$(( $(date +%s)-t0 ))s end $(date -Is)" >> $OUT/$LABEL.log

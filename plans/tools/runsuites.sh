#!/bin/bash
# runsuites.sh SRC INST TAG: both suites against the installed copy INST, native and not. SRC is only appended to the path.
S=/tmp/claude-0/s/406379194471/scratchpad; SRC=$1; INST=$2; T=$3; PY=$S/venv-rc/bin/python
export PYTHONSAFEPATH=1 PYTHONPATH=$INST:$SRC/shepherd/src:$S/guard GUARD_INST=$INST GUARD_LOG=$S/$T.guard.log
rm -f $GUARD_LOG $S/$T.{sdim,sdimnn,shep,shepnn,fp}.log; cd $SRC
O="-P -m pytest -q -rf -n 4 --dist loadfile -p no:cacheprovider -p sdim_guard --import-mode=append"
GUARD_NATIVE=1 NUMBA_CACHE_DIR=$S/nc_$T $PY $O tests --ignore tests/test_tomography.py > $S/$T.sdim.log 2>&1
GUARD_NATIVE=1 NUMBA_CACHE_DIR=$S/nc_$T $PY $O shepherd/tests > $S/$T.shep.log 2>&1
GUARD_NATIVE=0 SDIM_NO_NATIVE=1 NUMBA_CACHE_DIR=$S/nc_${T}b $PY $O tests --ignore tests/test_tomography.py > $S/$T.sdimnn.log 2>&1
GUARD_NATIVE=0 SDIM_NO_NATIVE=1 NUMBA_CACHE_DIR=$S/nc_${T}b $PY $O shepherd/tests > $S/$T.shepnn.log 2>&1
NUMBA_CACHE_DIR=$S/nc_$T $PY -P benchmarks/fingerprints.py --check > $S/$T.fp.log 2>&1; echo "fingerprints exit $?" >> $S/$T.fp.log
for x in sdim shep sdimnn shepnn fp; do echo "== $x"; tail -n 2 $S/$T.$x.log; done; sort $GUARD_LOG | uniq -c

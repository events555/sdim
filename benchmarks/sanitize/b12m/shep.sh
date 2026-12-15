#!/bin/bash
# shepherd decode tests under ASan (covers decode_tables / decode_certify / decode_presolve)
D=${SAN_DIR:-/tmp/sdim-sanitize}; L=$D/logs/asan-shep; mkdir -p $L; cd $D/src/shepherd
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SDIM_REQUIRE_NATIVE=1
run() { t=$1; timeout 3000 nice -n 19 $D/src/benchmarks/sanitize/run.sh asan python -P -m pytest -q -p no:cacheprovider -x tests/$t.py > $L/$t.log 2>&1; echo "$t $?" >> $L/rc.txt; }
export -f run; export D L
printf '%s\n' test_pymatching test_pymatching_batch test_pymatching_fast_decode test_pymatching_keppens test_pymatching_lift test_decoder_cache test_magic_decoder_model | xargs -P ${P:-3} -I{} bash -c 'run {}'
echo done >> $L/rc.txt

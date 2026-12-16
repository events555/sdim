#!/bin/bash
# Distributed validation worker.  usage: worker.sh BATCH NWORKERS [BIG]
# Sets up node-local venvs from $ROOT/dist/BATCH (repo.tar.gz, wheels/native, wheels/pure), then
# claims jobs from $ROOT/val/BATCH/jobs.txt with atomic mkdir and runs them one thread each.
# BIG=1 workers also take "big:" jobs (fingerprints, which need several GiB). A "barrier" line makes
# each worker wait until every job above it has a result.
set -u
B=$1; N=$2; BIG=${3:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${SDIM_VAL_ROOT:-$HOME/sdim-wp7-val}
REQS=${SDIM_VAL_REQUIREMENTS:-$HERE/../requirements-val.txt}
D=$ROOT/dist/$B; Q=$ROOT/val/$B
S=${SDIM_VAL_SCRATCH:-/tmp/sdim-val-$USER}
W=$S/$B
PY=${SDIM_VAL_PYTHON:-python3}
UV=${UV:-uv}
mkdir -p $W $Q/claims $Q/results $Q/logs
export UV_CACHE_DIR=$S/uv-cache UV_LINK_MODE=copy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
host=$(hostname)

setup() {
    [ -f $W/ready ] && return 0
    rm -rf $W/repo $W/venv-native $W/venv-pure
    mkdir -p $W/repo && tar xzf $D/repo.tar.gz -C $W/repo || return 1
    for kind in native pure; do
        $UV venv -q -p $PY $W/venv-$kind || return 1
        $UV pip install -q -p $W/venv-$kind/bin/python -r $REQS || return 1
        $UV pip install -q -p $W/venv-$kind/bin/python --no-deps $D/wheels/$kind/*.whl || return 1
        $UV pip install -q -p $W/venv-$kind/bin/python --no-deps $W/repo/shepherd || return 1
    done
    # Bytecode compiled now, without the libm shim: CPython folds constants such as 2.0 ** 63 through libm
    # pow at compile time, so a module first compiled under XLIBM_MODE carries perturbed constants.
    for kind in native pure; do
        local sp=$($W/venv-$kind/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
        $W/venv-$kind/bin/python -m compileall -q -j 0 $sp $W/repo/benchmarks > /dev/null || return 1
    done
    gcc -O2 -shared -fPIC -o $W/libperturb.so $HERE/xlibm/perturb.c -ldl -lm || return 1
    (cd /tmp && $W/venv-native/bin/python -P -c "
import sdim, sdim._backend as b, shepherd
assert '/venv-native/' in sdim.__file__ and '/venv-native/' in shepherd.__file__, (sdim.__file__, shepherd.__file__)
assert b._native() is not None, b.report()
print(b.report())") > $W/check-native.txt 2>&1 || return 1
    (cd /tmp && SDIM_NO_NATIVE=1 $W/venv-pure/bin/python -P -c "
import sdim, sdim._backend as b, shepherd
assert '/venv-pure/' in sdim.__file__ and '/venv-pure/' in shepherd.__file__, (sdim.__file__, shepherd.__file__)
assert b._native() is None, b.report()
print(b.report())") > $W/check-pure.txt 2>&1 || return 1
    touch $W/ready
}

exec 9>$W/setup.lock
flock 9
setup || { echo "$host setup FAILED" >> $Q/setup-errors.txt; exit 1; }
flock -u 9
echo "$host $(cat $W/check-native.txt) | $(cat $W/check-pure.txt)" >> $Q/setup-ok.txt

run_job() {
    local job=$1 name=${1//\//_}
    name=${name//:/__}
    local log=$Q/logs/$name.log
    local kind=${job%%:*} rest=${job#*:}
    [ "$kind" = big ] && { kind=${rest%%:*}; rest=${rest#*:}; }
    local mode=${rest%%:*} target=${rest#*:}
    local venv env_mode
    if [ "$mode" = numba ]; then venv=$W/venv-pure; env_mode="SDIM_NO_NATIVE=1"; else venv=$W/venv-native; env_mode="SDIM_REQUIRE_NATIVE=1"; fi
    local start=$(date +%s) rc
    case $kind in
      t)
        if [[ $target == shepherd/* ]]; then
            (cd $W/repo/shepherd && env $env_mode timeout 10800 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
                --import-mode=append ${target#shepherd/}) > $log 2>&1
        else
            (cd $W/repo && env $env_mode timeout 10800 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
                --import-mode=append $target) > $log 2>&1
        fi
        rc=$? ;;
      fp)
        # target: "<isa-or-none>|<xlibm-mode-or-none>|<q list>"
        IFS='|' read -r isa xl qs <<< "$target"
        local extra=()
        [ "$isa" != none ] && extra+=(SDIM_NATIVE_ISA=$isa)
        [ "$xl" != none ] && extra+=(XLIBM_MODE=$xl LD_PRELOAD=$W/libperturb.so)
        (cd $W/repo && env $env_mode "${extra[@]}" timeout 14400 nice -n 19 $venv/bin/python -P benchmarks/fingerprints.py \
            --quiet --check benchmarks/fingerprints.json --q $qs) > $log 2>&1
        rc=$? ;;
      stress)
        (cd /tmp && env $env_mode STRESS_SHARED=0 timeout 7200 nice -n 19 $venv/bin/python -P $HERE/stress_cache.py 40 $target) > $log 2>&1
        rc=$? ;;
      sstress)
        # Threads share Programs and mutate circuits in place (the case that crashed b9).
        (cd /tmp && env $env_mode STRESS_SHARED=1 timeout 7200 nice -n 19 $venv/bin/python -P $HERE/stress_cache.py 40 $target) > $log 2>&1
        rc=$? ;;
      race)
        rc=0
        for i in 1 2 3 4 5; do
            (cd $W/repo/shepherd && env $env_mode timeout 3600 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
                --import-mode=append tests/test_pymatching_batch.py tests/test_magic_exact_correction.py -k thread) >> $log 2>&1 || rc=1
        done ;;
      *) echo "unknown job $job" > $log; rc=2 ;;
    esac
    local secs=$(( $(date +%s) - start ))
    local last=$(grep -E 'passed|failed|error|skipped|no tests ran|check against|stress |Error' $log | tail -1)
    echo "rc=$rc host=$host secs=$secs job=$job :: $last" > $Q/results/$name
}

worker() {
    local seen=()
    while read -r job; do
        [ -z "$job" ] && continue
        if [ "$job" = barrier ]; then
            # Waits until every job above has a result (any host), e.g. clean runs that warm numba's cache.
            local n
            while :; do
                n=0
                for s in "${seen[@]}"; do [ -f $Q/results/$s ] || { n=1; break; }; done
                [ $n = 0 ] && break
                sleep 10
            done
            continue
        fi
        local sname=${job//\//_}; seen+=("${sname//:/__}")
        [[ $job == big:* && $BIG != 1 ]] && continue
        local name=${job//\//_}; name=${name//:/__}
        mkdir $Q/claims/$name 2>/dev/null || continue
        echo "$host" > $Q/claims/$name/host
        run_job "$job"
    done < $Q/jobs.txt
}

for i in $(seq 1 $N); do worker & done
wait
echo "$host done $(date)" >> $Q/hosts-done.txt

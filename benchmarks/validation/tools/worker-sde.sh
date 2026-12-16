#!/bin/bash
# AVX-512 validation worker: like worker.sh, but every python runs under Intel SDE (-skx), so the
# AVX-512 code paths of the native extension run although the Perlmutter CPUs (AMD Zen3) have none.
# usage: worker-sde.sh BATCH NWORKERS [BIG]      jobs: val/BATCH/jobs.txt  (t:native:<file>, big:fp:native:avx512|none|<q>)
# SDE: https://downloadmirror.intel.com/934942/sde-external-10.17.0-2026-12-02-lin.tar.xz (SHA512 9c6d0d01...)
set -u
B=$1; N=$2; BIG=${3:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${SDIM_VAL_ROOT:-$HOME/sdim-wp7-val}
REQS=${SDIM_VAL_REQUIREMENTS:-$HERE/../requirements-val.txt}
D=$ROOT/dist/${B%-avx512}; Q=$ROOT/val/$B
S=${SDIM_VAL_SCRATCH:-/tmp/sdim-val-$USER}
W=$S/$B
SDE_TAR=${SDE_TAR:?set SDE_TAR to the sde-external-*-lin.tar.xz archive}
# -assert-on-memory-conflict FIXED_ONLY: CPython/glibc pass address hints that overlap Pin's own mappings (otherwise Pin aborts)
SDE_CPU=${SDE_CPU:--skx -assert-on-memory-conflict FIXED_ONLY}
PY=${SDIM_VAL_PYTHON:-python3}
UV=${UV:-uv}
mkdir -p $W $Q/claims $Q/results $Q/logs
export UV_CACHE_DIR=$S/uv-cache UV_LINK_MODE=copy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
host=$(hostname)

setup() {
    [ -f $W/ready ] && return 0
    rm -rf $W/repo $W/venv-native $W/sde
    mkdir -p $W/repo $W/sde && tar xzf $D/repo.tar.gz -C $W/repo || return 1
    tar xJf $SDE_TAR -C $W/sde || return 1
    SDE=$(ls -d $W/sde/sde-external-*/)sde64
    $UV venv -q -p $PY $W/venv-native || return 1
    $UV pip install -q -p $W/venv-native/bin/python -r $REQS || return 1
    $UV pip install -q -p $W/venv-native/bin/python --no-deps $D/wheels/native/*.whl || return 1
    $UV pip install -q -p $W/venv-native/bin/python --no-deps $W/repo/shepherd || return 1
    local sp=$($W/venv-native/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    $W/venv-native/bin/python -m compileall -q -j 0 $sp $W/repo/benchmarks > /dev/null || return 1
    (cd /tmp && SDIM_REQUIRE_NATIVE=1 $SDE $SDE_CPU -- $W/venv-native/bin/python -P -c "
import sdim, sdim._backend as b, shepherd
assert '/venv-native/' in sdim.__file__ and '/venv-native/' in shepherd.__file__, (sdim.__file__, shepherd.__file__)
assert b.native_isa() == 'avx512', b.report()
print(b.report())") > $W/check-native.txt 2>&1 || return 1
    touch $W/ready
}

exec 9>$W/setup.lock
flock 9
setup || { echo "$host setup FAILED" >> $Q/setup-errors.txt; exit 1; }
flock -u 9
SDE=$(ls -d $W/sde/sde-external-*/)sde64
echo "$host $(cat $W/check-native.txt)" >> $Q/setup-ok.txt

run_job() {
    local job=$1 name=${1//\//_}
    name=${name//:/__}
    local log=$Q/logs/$name.log
    local kind=${job%%:*} rest=${job#*:}
    [ "$kind" = big ] && { kind=${rest%%:*}; rest=${rest#*:}; }
    local mode=${rest%%:*} target=${rest#*:}
    local venv=$W/venv-native env_mode="SDIM_REQUIRE_NATIVE=1"
    local chunk=""
    if [[ $target == *"#"* ]]; then chunk=${target#*#}; target=${target%%#*}; fi
    [ -n "$chunk" ] && env_mode="$env_mode SDIM_CHUNK=$chunk PYTHONPATH=$HERE/plug" && PLUG="-p chunkplug" || PLUG=""
    local PYR="$SDE $SDE_CPU -- $venv/bin/python"
    local start=$(date +%s) rc
    case $kind in
      t)
        if [[ $target == shepherd/* ]]; then
            (cd $W/repo/shepherd && env $env_mode timeout 43200 nice -n 19 $PYR -P -m pytest -q -p no:cacheprovider \
                --import-mode=append $PLUG ${target#shepherd/}) > $log 2>&1
        else
            (cd $W/repo && env $env_mode timeout 43200 nice -n 19 $PYR -P -m pytest -q -p no:cacheprovider \
                --import-mode=append $PLUG $target) > $log 2>&1
        fi
        rc=$? ;;
      fp)
        # target: "<isa>|none|<q list>"
        IFS='|' read -r isa xl qs <<< "$target"
        (cd $W/repo && env $env_mode SDIM_NATIVE_ISA=$isa timeout 86400 nice -n 19 $PYR -P benchmarks/fingerprints.py \
            --quiet --check benchmarks/fingerprints.json --q $qs) > $log 2>&1
        rc=$? ;;
      *) echo "unknown job $job" > $log; rc=2 ;;
    esac
    local secs=$(( $(date +%s) - start ))
    local last=$(grep -E 'passed|failed|error|skipped|no tests ran|check against|Error' $log | tail -1)
    echo "rc=$rc host=$host secs=$secs job=$job :: $last" > $Q/results/$name
}

worker() {
    while read -r job; do
        [ -z "$job" ] && continue
        [ "$job" = barrier ] && continue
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

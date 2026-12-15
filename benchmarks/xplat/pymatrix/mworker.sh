#!/bin/bash
# Worker of a matrix run (see matrix.sh).  usage: mworker.sh MDIR NWORKERS [NBIG]
#
# Starts NWORKERS workers on this host; the first NBIG of them also take "big:" jobs (fingerprints,
# several GiB each). Each worker scans the cells of MDIR/cells.txt in order and claims the first job
# that has no claim yet (atomic mkdir in MDIR/cells/CELL/claims), so the cells finish roughly in that
# order and any number of hosts can share a run. A cell's jobs after its "barrier" line are claimable
# only once every job above the barrier has a result (the XLIBM fingerprints run after the clean ones,
# on bytecode compiled at setup and a warm numba cache).
#
# A cell is set up on a host when a worker there first needs it: node-local venvs (native wheel and
# pure wheel) from the cell's lock, shepherd from the checkout, compileall, and a version record in
# MDIR/cells/CELL/setup/HOST.txt. A cell whose setup fails is skipped on that host (the error is in
# MDIR/cells/CELL/setup-errors.txt). No new job is claimed while this user's memory cgroup uses more
# than MEMCAP_GB (login nodes give each user one cgroup for all of their processes and /tmp files),
# or while MDIR/STOP exists (the deadline). Results: MDIR/cells/CELL/results/JOB, one line
# "rc=... host=... secs=... job=... :: last summary line"; logs next to them in logs/.
set -u
M=$1; N=$2; NBIG=${3:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV=$(cat $M/UV)
NAME=$(basename $M)
W=/tmp/sdim-matrix-$USER/$NAME
MEMCAP=$(( $(cat $M/MEMCAP_GB) * 1073741824 ))
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
host=$(hostname)
mkdir -p $W
# The venvs hard-link the files of uv's cache (same /tmp file system), so a package version takes
# memory once per host, not once per venv.
export UV_CACHE_DIR=$W/uv-cache UV_LINK_MODE=hardlink OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PIP_DISABLE_PIP_VERSION_CHECK=1 \
       PIP_NO_INPUT=1 PIP_CACHE_DIR=$W/pip-cache XDG_CACHE_HOME=$W/xdg-cache MPLCONFIGDIR=$W/mpl-config
# (Caches stay on this host's /tmp: $HOME has a small quota shared by every session of the user.)
unset SDIM_NO_NATIVE SDIM_REQUIRE_NATIVE SDIM_NATIVE_ISA XLIBM_MODE LD_PRELOAD

jname() { local n=${1//\//_}; echo "${n//:/__}"; }

versions_py='
import importlib.metadata as m, json, sys
d = {"python": sys.version.split()[0]}
for p in ("sdim", "numpy", "numba", "llvmlite", "sympy", "cirq-core", "scipy", "stim", "pymatching", "matplotlib", "pytest", "nanobind"):
    try: d[p] = m.version(p)
    except m.PackageNotFoundError: d[p] = None
import sdim._backend as b
d["report"] = b.report()
print(json.dumps(d))'

do_setup() {
    local c=$1 C=$M/cells/$1 V=$W/$1
    rm -rf $V; mkdir -p $V/repo
    tar xzf $M/repo.tar.gz -C $V/repo || return 1
    if [ "$c" = pkg ]; then return 0; fi
    local PY=$(cat $C/PYTHON) kind
    for kind in native pure; do
        $UV venv -q -p $PY $V/venv-$kind || return 1
        $UV pip install -q -p $V/venv-$kind/bin/python --only-binary :all: -r $C/requirements.txt || return 1
        $UV pip install -q -p $V/venv-$kind/bin/python --no-deps $C/wheels/$kind/*.whl || return 1
        $UV pip install -q -p $V/venv-$kind/bin/python --no-deps $V/repo/shepherd || return 1
        # Bytecode compiled now, without the libm shim: CPython folds constants such as 2.0 ** 63 through
        # libm pow at compile time, so a module first compiled under XLIBM_MODE would keep perturbed constants.
        local sp=$($V/venv-$kind/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
        $V/venv-$kind/bin/python -m compileall -q -j 0 $sp $V/repo/benchmarks > /dev/null || return 1
    done
    gcc -O2 -shared -fPIC -o $V/libperturb.so $HERE/perturb.c -ldl -lm || return 1
    # Cells listed in MDIR/PREWARM (e.g. a numba whose cold compiles take ~10 min, F2) fill this host's numba
    # cache first, the documented way (python -m sdim.precompile), so their jobs do not each compile cold.
    # The other workers wait for it on the cell's setup lock.
    if [ -f $M/PREWARM ] && grep -qx "$c" $M/PREWARM; then
        local t0=$(date +%s)
        (cd /tmp && SDIM_NO_NATIVE=1 timeout 7200 $V/venv-pure/bin/python -P -m sdim.precompile --processes 2) & local p1=$!
        (cd /tmp && SDIM_REQUIRE_NATIVE=1 timeout 7200 $V/venv-native/bin/python -P -m sdim.precompile --processes 2) & local p2=$!
        wait $p1 || return 1; wait $p2 || return 1
        echo "prewarm: sdim.precompile in both venvs took $(( $(date +%s) - t0 )) s"
    fi
    (cd /tmp && SDIM_REQUIRE_NATIVE=1 $V/venv-native/bin/python -P -c "
import sdim, sdim._backend as b, shepherd
assert '/venv-native/' in sdim.__file__ and '/venv-native/' in shepherd.__file__, (sdim.__file__, shepherd.__file__)
assert b._native() is not None, b.report()
$versions_py") > $V/check-native.txt || return 1
    (cd /tmp && SDIM_NO_NATIVE=1 $V/venv-pure/bin/python -P -c "
import sdim, sdim._backend as b, shepherd
assert '/venv-pure/' in sdim.__file__ and '/venv-pure/' in shepherd.__file__, (sdim.__file__, shepherd.__file__)
assert b._native() is None, b.report()
$versions_py") > $V/check-pure.txt || return 1
    mkdir -p $C/setup
    { echo "native $(tail -1 $V/check-native.txt)"; echo "pure $(tail -1 $V/check-pure.txt)"; } > $C/setup/$host.txt
}

setup_cell() {
    local c=$1 V=$W/$1
    [ -f $V/ready ] && return 0
    [ -f $V/failed ] && return 1
    (
        flock 8
        [ -f $V/ready ] && exit 0
        [ -f $V/failed ] && exit 1
        mkdir -p $M/cells/$c/setup
        if do_setup $c > $M/cells/$c/setup/$host.log 2>&1; then
            touch $V/ready
        else
            touch $V/failed
            { echo "== $host $(date)"; tail -20 $M/cells/$c/setup/$host.log; } >> $M/cells/$c/setup-errors.txt
            exit 1
        fi
    ) 8>$W/$c.lock
}

run_job() {
    local c=$1 job=$2 C=$M/cells/$1 V=$W/$1
    local name=$(jname "$job")
    local log=$C/logs/$name.log
    local kind=${job%%:*} rest=${job#*:}
    [ "$kind" = big ] && { kind=${rest%%:*}; rest=${rest#*:}; }
    local mode=${rest%%:*} target=${rest#*:}
    local venv= env_mode=SDIM_MATRIX_MODE=$mode
    case $mode in
      native)   venv=$V/venv-native; env_mode="SDIM_REQUIRE_NATIVE=1" ;;
      numba)    venv=$V/venv-pure;   env_mode="SDIM_NO_NATIVE=1" ;;
      pure)     venv=$V/venv-pure ;;                                  # pure wheel, no SDIM_* variable
      nonative) venv=$V/venv-native; env_mode="SDIM_NO_NATIVE=1" ;;   # native wheel, extension switched off
    esac
    local start=$(date +%s) rc
    case $kind in
      t)
        local dir=$V/repo file=$target
        [[ $target == shepherd/* ]] && { dir=$V/repo/shepherd; file=${target#shepherd/}; }
        (cd $dir && env $env_mode timeout 10800 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
            --import-mode=append -rfEs $file) > $log 2>&1
        rc=$? ;;
      cibw)
        # The cibuildwheel test command (pyproject.toml [tool.cibuildwheel] test-command): backend report, then
        # pytest over the listed files.
        (cd $V/repo && env $env_mode timeout 3600 nice -n 19 $venv/bin/python -P -c "import sdim._backend as b; print(b.report())" &&
         cd $V/repo && env $env_mode timeout 3600 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
            --import-mode=append --durations=5 -rfEs ${target//,/ }) > $log 2>&1
        rc=$? ;;
      fp)
        # target: "<isa-or-none>|<xlibm-mode-or-none>|<q>"
        IFS='|' read -r isa xl qs <<< "$target"
        local extra=()
        [ "$isa" != none ] && extra+=(SDIM_NATIVE_ISA=$isa)
        [ "$xl" != none ] && extra+=(XLIBM_MODE=$xl LD_PRELOAD=$V/libperturb.so)
        # Numba compiled under the libm shim could fold perturbed constants; the count of cached numba
        # functions present before the run tells a cold cache (harness) from a real libm dependence.
        : > $log
        [ "$xl" != none ] && echo "numba cache index files before run: $(find $venv/lib -path '*sdim*' -name '*.nbi' 2>/dev/null | wc -l)" >> $log
        (cd $V/repo && env $env_mode "${extra[@]}" timeout 14400 nice -n 19 $venv/bin/python -P benchmarks/fingerprints.py \
            --quiet --check benchmarks/fingerprints.json --q $qs) >> $log 2>&1
        rc=$? ;;
      stress|sstress)
        # sstress: threads share Programs and mutate circuits in place.
        local shared=0; [ $kind = sstress ] && shared=1
        (cd /tmp && env $env_mode STRESS_SHARED=$shared timeout 7200 nice -n 19 $venv/bin/python -P $HERE/stress_cache.py 40 $target) > $log 2>&1
        rc=$? ;;
      race)
        rc=0
        for i in 1 2 3 4 5; do
            (cd $V/repo/shepherd && env $env_mode timeout 3600 nice -n 19 $venv/bin/python -P -m pytest -q -p no:cacheprovider \
                --import-mode=append tests/test_pymatching_batch.py tests/test_magic_exact_correction.py -k thread) >> $log 2>&1 || rc=1
        done ;;
      pc)
        # sdim.precompile into this venv's numba cache, in one process (one CPU, like the other jobs).
        (cd /tmp && env $env_mode timeout 5400 nice -n 19 $venv/bin/python -P -m sdim.precompile --processes 1) > $log 2>&1
        rc=$? ;;
      pkg)
        (cd /tmp && timeout 3600 nice -n 19 bash $HERE/pkgcheck.sh $M $V "$mode" "$target") > $log 2>&1
        rc=$? ;;
      *) echo "unknown job $job" > $log; rc=2 ;;
    esac
    local secs=$(( $(date +%s) - start ))
    local last=$(grep -E 'passed|failed|error|skipped|no tests ran|check against|stress |Error|^RESULT' $log | tail -1)
    echo "rc=$rc host=$host secs=$secs job=$job :: $last" > $C/results/$name
}

mem_ok() {
    [ -r $CG ] || return 0
    [ $(cat $CG) -lt $(( MEMCAP - $1 )) ]
}

mapfile -t CELLS < <(grep -v '^\s*$' $M/cells.txt)
E_CELL=(); E_PH=(); E_JOB=(); E_NAME=(); declare -A NPRE NJOBS
for c in "${CELLS[@]}"; do
    mkdir -p $M/cells/$c/claims $M/cells/$c/results $M/cells/$c/logs
    ph=pre; npre=0; nj=0
    while read -r job; do
        [ -z "$job" ] && continue
        [ "$job" = barrier ] && { ph=post; continue; }
        E_CELL+=("$c"); E_PH+=("$ph"); E_JOB+=("$job"); E_NAME+=("$(jname "$job")")
        nj=$((nj + 1)); [ $ph = pre ] && npre=$((npre + 1))
    done < $M/cells/$c/jobs.txt
    NPRE[$c]=$npre; NJOBS[$c]=$nj
done
NE=${#E_JOB[@]}

worker() {
    local BIG=$1 i c job name picked pending now need
    local -A TAKEN BROKEN BOPEN BCHK
    while :; do
        [ -f $M/STOP ] && return
        picked=-1; pending=0
        for (( i = 0; i < NE; i++ )); do
            [ -n "${TAKEN[$i]+x}" ] && continue
            c=${E_CELL[$i]}; job=${E_JOB[$i]}
            [ -n "${BROKEN[$c]+x}" ] && continue
            if [[ $job == big:* && $BIG != 1 ]]; then
                # Another host's big worker takes it; once claimed, this worker need not wait for it.
                [ -d $M/cells/$c/claims/${E_NAME[$i]} ] && { TAKEN[$i]=1; continue; }
                pending=1; continue
            fi
            if [ ${E_PH[$i]} = post ] && [ -z "${BOPEN[$c]+x}" ]; then
                pending=1
                now=$(date +%s)
                [ $(( now - ${BCHK[$c]:-0} )) -lt 30 ] && continue
                BCHK[$c]=$now
                [ $(ls $M/cells/$c/results | wc -l) -ge ${NPRE[$c]} ] || continue
                BOPEN[$c]=1
            fi
            [ -d $M/cells/$c/claims/${E_NAME[$i]} ] && { TAKEN[$i]=1; continue; }
            pending=1; picked=$i; break
        done
        if [ $picked -lt 0 ]; then
            [ $pending = 0 ] && return
            sleep 20; continue
        fi
        c=${E_CELL[$picked]}; job=${E_JOB[$picked]}; name=${E_NAME[$picked]}
        need=0; [[ $job == big:* ]] && need=4294967296
        if ! mem_ok $need; then sleep 15; continue; fi
        setup_cell $c || { BROKEN[$c]=1; continue; }
        mkdir $M/cells/$c/claims/$name 2>/dev/null || { TAKEN[$picked]=1; continue; }
        echo "$host $(date +%s)" > $M/cells/$c/claims/$name/host
        TAKEN[$picked]=1
        run_job $c "$job"
        # A finished cell's venvs are removed from this host (every job of it has a result, so none runs).
        if [ $(ls $M/cells/$c/results | wc -l) -ge ${NJOBS[$c]} ] && [ -d $W/$c ]; then
            ( flock 8; rm -rf $W/$c ) 8>$W/$c.lock
        fi
    done
}

echo "$host start $(date) workers=$N big=$NBIG cells=${#CELLS[@]} jobs=$NE" >> $M/hosts.txt
for i in $(seq 1 $N); do worker $(( i <= NBIG )) & sleep 2; done
wait
echo "$host done $(date)" >> $M/hosts.txt

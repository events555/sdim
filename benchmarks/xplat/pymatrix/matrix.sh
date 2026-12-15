#!/bin/bash
# One-command Python x dependency matrix for an SDIM candidate snapshot (Linux x86_64).
#
# usage: matrix.sh CAND_DIR [-n NAME] [-H "host:workers[:big] ..."] [-p "3.11 3.12 3.13 3.14"] [-d "new old"]
#                  [-f "3.13t 3.14t"] [-t DEADLINE_MIN] [-R REFCELL] [-o REPORT] [-w "CELL ..."] [-x | -r]
#
# CAND_DIR holds a candidate as tools/mkcand.sh writes it: COMMIT, repo.tar.gz (git archive), SHA256SUMS,
# wheels/native/*.whl (the native wheel of at least one Python) and wheels/pure/*.whl.
# Steps (each skipped when its output exists, so a run can be resumed by running the same command):
#   1. sha256sum -c SHA256SUMS; the archive's commit id must equal COMMIT.
#   2. interpreters: uv-managed CPython of each -p version (and the free-threaded -f ones) in $MATRIX_PYTHONS.
#   3. native wheels: the candidate's for its Python; for the other Pythons built from the archive like
#      mkcand.sh (uv build, SDIM_REQUIRE_NATIVE=1, SOURCE_DATE_EPOCH = commit time, build-constraints.txt),
#      with $BUILD_CXX; plus the sdist. Compiler warnings are counted in builds.txt.
#   4. locks per Python and dependency set: "new" = the newest wheels of the candidate's dependencies and
#      the test dependencies (test-deps.in); "old" = uv's lowest-direct resolution of the candidate's
#      dependencies (the oldest release of each that has a wheel for that Python), with the test
#      dependencies resolved against them.
#   5. jobs per cell (mjobs.py): every sdim and shepherd test file in native mode (native wheel,
#      SDIM_REQUIRE_NATIVE=1) and numba mode (pure wheel, SDIM_NO_NATIVE=1); the cibuildwheel test files and
#      one fingerprint run with the pure wheel and no variable, and with the native wheel and
#      SDIM_NO_NATIVE=1; stress, shared-Program stress, thread races, sdim.precompile; fingerprints
#      (--check) native avx2/sse2/scalar and numba, then after a barrier the XLIBM 1/2 ones. Plus the
#      cell "pkg": the sdist with plain pip on every Python, twine check, free-threaded import smoke.
#   6. launch mworker.sh on every host (ssh, nice 19), wait until every job has a result or the deadline
#      passes (then MDIR/STOP stops new claims and the report counts the missing jobs as not run).
#   7. report (mreport.py): versions, results per cell, differences from the reference cell (default
#      py312-new), and a classification of every failure.
# -w: cells whose hosts fill numba's cache with `python -m sdim.precompile` before their first job (cells
#     with a numba whose cold compiles are slow, e.g. py311-old with numba 0.57: F2).
# -x: steps 1-5 only.  -r: step 7 only.  A run's directory is $MATRIX_ROOT/NAME.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CAND=$(cd "$1" && pwd) || exit 1; shift
NAME=$(basename $CAND); HOSTS=${MATRIX_HOSTS:-"$(hostname):8"}; PYS="3.11 3.12 3.13 3.14"; DEPS="new old"
FT="3.13t 3.14t"; DEADLINE=240; REF=py312-new; REPORT=; ONLY=; PREWARM=
while getopts "n:H:p:d:f:t:R:o:w:xr" o; do
    case $o in
      n) NAME=$OPTARG ;; H) HOSTS=$OPTARG ;; p) PYS=$OPTARG ;; d) DEPS=$OPTARG ;; f) FT=$OPTARG ;;
      t) DEADLINE=$OPTARG ;; R) REF=$OPTARG ;; o) REPORT=$OPTARG ;; w) PREWARM=$OPTARG ;; x) ONLY=prep ;; r) ONLY=report ;;
      *) sed -n '2,6p' $0; exit 2 ;;
    esac
done
ROOT=${MATRIX_ROOT:-$HOME/sdim-wp7-val/pymatrix/runs}
PYDIR=${MATRIX_PYTHONS:-$HOME/sdim-wp7-val/pymatrix/python}
UV=${UV:-$(command -v uv || echo $HOME/.local/bin/uv)}
# uv's cache stays out of $HOME (small quota shared by every session of the user).
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/sdim-matrix-$USER/uv-cache-prep}
M=$ROOT/$NAME
mkdir -p $M/logs
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a $M/logs/matrix.txt; }

report() {
    local py=$(cat $M/PY_3.12 2>/dev/null || cat $M/PY_$(echo $PYS | cut -d' ' -f1))
    $py $HERE/mreport.py $M $REF > $M/report.md
    [ -n "$REPORT" ] && cp $M/report.md $REPORT
    log "report: $M/report.md${REPORT:+ -> $REPORT}"
}
[ "$ONLY" = report ] && { report; exit 0; }

# 1. candidate
(cd $CAND && sha256sum -c --quiet SHA256SUMS) || { log "sha256sum -c failed in $CAND"; exit 1; }
ln -sfn $CAND $M/cand; ln -sf $CAND/repo.tar.gz $M/repo.tar.gz
COMMIT=$(cat $CAND/COMMIT)
if [ ! -d $M/src ]; then mkdir -p $M/src.tmp && tar xzf $CAND/repo.tar.gz -C $M/src.tmp && mv $M/src.tmp $M/src; fi
echo $UV > $M/UV; echo ${MEMCAP_GB:-24} > $M/MEMCAP_GB
[ -n "$PREWARM" ] && printf '%s\n' $PREWARM > $M/PREWARM
log "candidate $CAND commit $COMMIT"

# 2. interpreters
for v in $PYS $FT; do
    [ -s $M/PY_$v ] && continue
    UV_PYTHON_INSTALL_DIR=$PYDIR $UV python install --no-bin $v >> $M/logs/python.log 2>&1
    p=$(UV_PYTHON_INSTALL_DIR=$PYDIR $UV python find --managed-python $v 2>/dev/null) || { log "no CPython $v"; continue; }
    echo $p > $M/PY_$v; log "python $v: $($p -c 'import sys; print(sys.version.split()[0])') $p"
done
PYM=$(cat $M/PY_3.12 2>/dev/null || cat $M/PY_$(echo $PYS | cut -d' ' -f1))
read -r ARCHIVE_COMMIT SDE < <($PYM -c "
import sys, tarfile
t = tarfile.open(sys.argv[1])
print(t.pax_headers.get('comment', '-'), max(m.mtime for m in t.getmembers()))" $CAND/repo.tar.gz)
[ "$ARCHIVE_COMMIT" = "$COMMIT" ] || { log "archive commit $ARCHIVE_COMMIT != COMMIT $COMMIT"; exit 1; }
echo $SDE > $M/SOURCE_DATE_EPOCH

# 3. wheels and sdist
BUILD_CXX=${BUILD_CXX:-$( [ -x /opt/cray/pe/gcc-native/14/bin/g++ ] && echo /opt/cray/pe/gcc-native/14/bin/g++ )}
BUILD_CC=${BUILD_CC:-$( [ -x /opt/cray/pe/gcc-native/14/bin/gcc ] && echo /opt/cray/pe/gcc-native/14/bin/gcc )}
echo "$BUILD_CXX" > $M/BUILD_CXX; echo "$BUILD_CC" > $M/BUILD_CC
build() {   # build TAG PYTHON --wheel|--sdist OUTDIR
    local tag=$1 py=$2 what=$3 out=$4 src=$M/build/src-$1 start=$(date +%s)
    rm -rf $src $out; mkdir -p $src $out
    tar xzf $CAND/repo.tar.gz -C $src
    (cd $src && env SDIM_REQUIRE_NATIVE=1 SOURCE_DATE_EPOCH=$SDE UV_LINK_MODE=copy CMAKE_BUILD_PARALLEL_LEVEL=8 \
        ${BUILD_CXX:+CXX=$BUILD_CXX} ${BUILD_CC:+CC=$BUILD_CC} nice -n 10 $UV build $what -p $py \
        --build-constraint $HERE/build-constraints.txt --out-dir $out .) > $M/logs/build-$tag.log 2>&1
    local rc=$?
    echo "$tag rc=$rc secs=$(( $(date +%s) - start )) compiler_warnings=$(grep -c -E '(^|: )warning:' $M/logs/build-$tag.log) out=$(ls $out 2>/dev/null | tr '\n' ' ')" > $M/build/$tag.status
    rm -rf $src
}
mkdir -p $M/build
for v in $PYS; do
    [ -s $M/PY_$v ] || continue
    tag=cp${v/./}
    ls $M/wheels/$tag/*.whl > /dev/null 2>&1 && continue
    w=$(ls $CAND/wheels/native/*-$tag-$tag-*.whl 2>/dev/null | head -1)
    if [ -n "$w" ]; then
        mkdir -p $M/wheels/$tag && ln -sf $w $M/wheels/$tag/
        echo "$tag candidate wheel $(basename $w)" > $M/build/$tag.status
    else
        build $tag $(cat $M/PY_$v) --wheel $M/wheels/$tag &
    fi
done
ls $M/sdist/*.tar.gz > /dev/null 2>&1 || build sdist $PYM --sdist $M/sdist &
wait
cat $M/build/*.status | tee $M/builds.txt | sed 's/^/  build /' | tee -a $M/logs/matrix.txt

# 4. locks
mkdir -p $M/req
$PYM -c "
import sys, tomllib
print('\n'.join(tomllib.load(open(sys.argv[1], 'rb'))['project']['dependencies']))" $M/src/pyproject.toml > $M/req/deps.in
cp $HERE/test-deps.in $M/req/test.in
flat() { grep -v -E '^\s*(#|$)' "$1" | sed 's/ .*//'; }
CELLS=()
for v in $PYS; do
    [ -s $M/PY_$v ] || continue
    py=$(cat $M/PY_$v); tag=cp${v/./}
    for d in $DEPS; do
        c=py${v/./}-$d; C=$M/cells/$c
        mkdir -p $C/wheels/pure
        if [ ! -s $C/requirements.txt ]; then
            if [ $d = new ]; then
                $UV pip compile -q --no-header -p $py --only-binary :all: $M/req/deps.in $M/req/test.in -o $C/lock.txt 2> $C/lock.err
            else
                $UV pip compile -q --no-header -p $py --only-binary :all: --resolution lowest-direct $M/req/deps.in \
                    -o $C/floors.txt 2> $C/lock.err &&
                flat $C/floors.txt | grep -i -E "^($(sed -E 's/[<>=!~;[ ].*//' $M/req/deps.in | paste -sd'|'))==" > $C/floors.in &&
                $UV pip compile -q --no-header -p $py --only-binary :all: $M/req/deps.in $M/req/test.in -c $C/floors.in \
                    -o $C/lock.txt 2>> $C/lock.err
            fi
            if [ $? = 0 ]; then flat $C/lock.txt > $C/requirements.txt; else log "lock $c FAILED: $(tail -3 $C/lock.err | tr '\n' ' ')"; continue; fi
        fi
        echo $py > $C/PYTHON
        rm -rf $C/wheels/native; mkdir -p $C/wheels/native
        ln -sf $(ls $M/wheels/$tag/*.whl 2>/dev/null | head -1) $C/wheels/native/ 2>/dev/null
        ln -sf $(ls $CAND/wheels/pure/*.whl | head -1) $C/wheels/pure/
        [ -e $C/wheels/native/$(ls $M/wheels/$tag 2>/dev/null | head -1) ] || { log "cell $c: no native wheel"; continue; }
        CELLS+=($c)
        log "cell $c: $(grep -i -E '^(numpy|numba|llvmlite|sympy|cirq-core)==' $C/requirements.txt | paste -sd' ')"
    done
done

# 5. jobs
if [ ! -s $M/cells.txt ]; then
    # Packaging first (long builds), then each test cell; "new" cells before "old" ones, reference first.
    order=$(printf '%s\n' "${CELLS[@]}" | awk -v ref=$REF '{k = ($0 == ref) ? 0 : ($0 ~ /-new$/) ? 1 : 2; print k, $0}' | sort -s -k1,1n | cut -d' ' -f2)
    printf '%s\n' pkg $order > $M/cells.txt
    $PYM $HERE/mjobs.py $M pkg $order | tee -a $M/logs/matrix.txt
fi
[ "$ONLY" = prep ] && { log "prepared $(wc -l < $M/cells.txt) cells"; exit 0; }

# 6. launch and wait
rm -f $M/STOP
for spec in $HOSTS; do
    IFS=: read -r h n b <<< "$spec"
    b=${b:-$(( (n + 2) / 3 ))}
    log "launch $h: $n workers, $b big"
    ssh -n -o BatchMode=yes $h "cd /tmp && nice -n 19 bash $HERE/mworker.sh $M $n $b" > $M/logs/host-$h.log 2>&1 &
done
end=$(( $(date +%s) + DEADLINE * 60 ))
total=$(cat $M/cells/*/jobs.txt | grep -c -v -E '^(barrier|\s*)$')
while :; do
    sleep 60
    done_=$(ls $M/cells/*/results | grep -c -v -E '^(/|$)')
    running=$(( $(ls $M/cells/*/claims | grep -c -v -E '^(/|$)') - done_ ))
    log "progress: $done_/$total results, $running running"
    [ $done_ -ge $total ] && break
    if [ $(date +%s) -ge $end ] && [ ! -f $M/STOP ]; then
        touch $M/STOP; log "deadline: no new claims; waiting for the $running running jobs (at most 30 min)"
        end=$(( $(date +%s) + 1800 ))
    elif [ -f $M/STOP ] && { [ $running -le 0 ] || [ $(date +%s) -ge $end ]; }; then
        break
    fi
done
[ -f $M/STOP ] && log "workers finish their current job and exit (STOP); missing results are reported as not run"
report

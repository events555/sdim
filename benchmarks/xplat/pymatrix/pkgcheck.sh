#!/bin/bash
# Packaging checks of a matrix run (matrix.sh), with plain pip in fresh `python -m venv` environments.
# usage: pkgcheck.sh MDIR WORKDIR KIND TARGET
#   sdist X.Y    pip install the sdist (compiles the extension with the build dependencies pip resolves
#                today), then the backend report and the cibuildwheel test files, with SDIM_REQUIRE_NATIVE=1
#   twine all    twine check of the sdist and of every wheel (the candidate's and the ones built here)
#   ft X.Yt      free-threaded interpreter, informational: the pure wheel with its dependencies, then the
#                sdist; reports what installs, whether sdim imports, and whether importing it enables the GIL
# The last line, "RESULT ...", is what the report shows.
set -u
M=$1; V=$2; kind=$3; target=$4
UV=$(cat $M/UV)
W=$V/$kind-$target; rm -rf $W; mkdir -p $W
export PIP_CACHE_DIR=$V/pip-cache CMAKE_BUILD_PARALLEL_LEVEL=2
[ -s $M/BUILD_CXX ] && export CXX=$(cat $M/BUILD_CXX) CC=$(cat $M/BUILD_CC)
sdist=$(ls $M/sdist/*.tar.gz)
pure=$(ls $M/cand/wheels/pure/*.whl)
files=$(tr , ' ' < $M/CIBW_FILES)
gil='import sys
g0 = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else "n/a"
try:
    import sdim, sdim._backend as b
    print("report:", b.report())
    try:
        import sdim._native
        print("sdim._native: present")
    except ImportError as e:
        print("sdim._native: ImportError", e)
except Exception as e:
    print("import sdim FAILED:", type(e).__name__, e)
print("GIL enabled before/after import:", g0, sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else "n/a")'
case $kind in
  sdist)
    py=$(cat $M/PY_$target)
    $py -m venv $W/venv || { echo "RESULT venv failed"; exit 1; }
    $W/venv/bin/python -m pip install -v "$sdist" pytest > $W/pip.log 2>&1; rc=$?
    grep -E 'CXX compiler identification|sdim: building without|Successfully installed' $W/pip.log
    grep -E '(^|: )warning:' $W/pip.log | sort | uniq -c | head -20
    if [ $rc != 0 ]; then tail -40 $W/pip.log; echo "RESULT pip install sdist rc=$rc"; exit 1; fi
    cd $V/repo
    SDIM_REQUIRE_NATIVE=1 $W/venv/bin/python -P -c 'import sdim._backend as b; print(b.report())' || { echo "RESULT import failed"; exit 1; }
    SDIM_REQUIRE_NATIVE=1 $W/venv/bin/python -P -m pytest -q -p no:cacheprovider --import-mode=append -rfEs $files; rc=$?
    echo "RESULT sdist on $target: compiler warnings=$(grep -c -E '(^|: )warning:' $W/pip.log) pytest rc=$rc"
    exit $rc ;;
  twine)
    $UV venv -q -p $(cat $M/PY_3.12) $W/venv && $UV pip install -q -p $W/venv/bin/python twine || { echo "RESULT twine install failed"; exit 1; }
    $W/venv/bin/twine check $sdist $M/cand/wheels/*/*.whl $M/wheels/*/*.whl 2>&1 | tee $W/twine.log; rc=${PIPESTATUS[0]}
    echo "RESULT twine check rc=$rc: $(grep -c PASSED $W/twine.log) passed, $(grep -c WARNING $W/twine.log) warnings, $(grep -c FAILED $W/twine.log) failed"
    exit $rc ;;
  ft)
    py=$(cat $M/PY_$target)
    $UV venv -q -p $py $W/a
    echo "== pure wheel with its dependencies (wheels only)"
    $UV pip install -p $W/a/bin/python --only-binary :all: "$pure" > $W/a.log 2>&1; a=$?
    tail -8 $W/a.log
    if [ $a != 0 ]; then
        echo "== the pure wheel without dependencies, plus numpy, sympy and cirq-core (wheels only)"
        $UV pip install -q -p $W/a/bin/python --only-binary :all: numpy sympy cirq-core 2>&1 | tail -3
        $UV pip install -q -p $W/a/bin/python --no-deps "$pure" 2>&1 | tail -3
    fi
    (cd /tmp && $W/a/bin/python -P -c "$gil") 2>&1 | tail -6 | tee $W/a.out
    echo "== sdist with plain pip (compiles the extension), dependencies that have wheels for $target"
    $py -m venv $W/b
    for dep in numpy sympy cirq-core numba; do
        $W/b/bin/python -m pip install -q --only-binary :all: $dep > /dev/null 2>&1 && echo "  $dep: wheel installed" || echo "  $dep: no wheel for $target"
    done
    $W/b/bin/python -m pip install -v --no-deps "$sdist" > $W/b.log 2>&1; b=$?
    grep -E 'sdim: building without|Successfully installed|(^|: )error' $W/b.log | head -5
    (cd /tmp && $W/b/bin/python -P -c "$gil") 2>&1 | tail -6 | tee $W/b.out
    gil_of() { grep -h -o 'GIL enabled before/after import: .*' $1 | sed 's/.*: //'; }
    echo "RESULT ft $target: pure wheel with deps rc=$a ($(grep -m1 -o -E 'import sdim FAILED.*|report: .{0,90}' $W/a.out); GIL before/after $(gil_of $W/a.out)); sdist (deps with wheels) rc=$b ($(grep -m1 -o -E 'import sdim FAILED.*|report: .{0,90}' $W/b.out); GIL before/after $(gil_of $W/b.out))"
    exit 0 ;;
esac
echo "RESULT unknown kind $kind"; exit 2

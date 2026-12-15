#!/bin/bash
# Build an instrumented sdim wheel and install it, with shepherd, into its own venv on this node.
# Usage: build.sh <variant> [src]   variant: asan | tsan | fortify | warn
set -euo pipefail
variant=$1
here=$(cd "$(dirname "$0")" && pwd)
src=${2:-$(cd "$here/../.." && pwd)}
D=${SAN_DIR:-/tmp/sdim-sanitize}
PY=${SAN_PYTHON:-python3}
REQ=${SAN_REQ:?set SAN_REQ to a pinned requirements file (numpy, numba, scipy, pytest, ...)}
UV=${UV:-uv}
mkdir -p "$D/wheels/$variant" "$D/logs"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CC=gcc CXX=g++ SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-8}
build_type=RelWithDebInfo     # -O2 -g, then the flags below
case $variant in
  asan)
    export CXXFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined -D_GLIBCXX_ASSERTIONS"
    export LDFLAGS="-fsanitize=address,undefined" ;;
  tsan)
    export CXXFLAGS="-fsanitize=thread -fno-omit-frame-pointer"
    export LDFLAGS="-fsanitize=thread" ;;
  fortify)
    build_type=Release        # -O3 -DNDEBUG; -O2 below comes first, so -O3 wins as in the shipped wheel
    export CXXFLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 -D_GLIBCXX_ASSERTIONS -fstack-protector-strong -fstack-clash-protection"
    export LDFLAGS="" ;;
  warn)
    build_type=Release
    export CXXFLAGS="-Wall -Wextra"
    export LDFLAGS="" ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac
rm -rf "$D/build-$variant" "$D/wheels/$variant"/*.whl
nice -n 19 "$UV" build --wheel -p "$PY" --build-constraint "$REQ" -o "$D/wheels/$variant" \
  -C cmake.build-type=$build_type -C build-dir="$D/build-$variant" -C build.verbose=true "$src"
if [ ! -x "$D/$variant/bin/python" ]; then
  nice -n 19 "$UV" venv -q -p "$PY" "$D/$variant"
  nice -n 19 "$UV" pip install -q -p "$D/$variant/bin/python" -r "$REQ"
fi
nice -n 19 "$UV" pip install -q -p "$D/$variant/bin/python" --reinstall --no-deps "$D/wheels/$variant"/sdim-*.whl
# shepherd is built from a copy, so its build files stay out of the checkout.
rm -rf "$D/shepherd-src-$variant" && cp -r "$src/shepherd" "$D/shepherd-src-$variant"
nice -n 19 "$UV" pip install -q -p "$D/$variant/bin/python" --reinstall --no-deps "$D/shepherd-src-$variant"
sha256sum "$D/wheels/$variant"/*.whl

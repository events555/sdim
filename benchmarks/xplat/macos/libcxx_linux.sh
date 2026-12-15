#!/bin/bash
# Builds sdim._native for x86_64 Linux with zig c++ (clang + LLVM libc++, linked statically)
# instead of g++ and libstdc++, with compile_tus.sh's flags, and installs it into a copy of an
# installed sdim.  Running the fingerprints and the tests on that copy checks, on a Linux host, the
# part of the macOS wheels' native code that the Linux wheels do not share: libc++'s algorithms and
# containers (std::sort, std::unordered_map, ...) and clang's code generation.  The .so needs no
# libm: zig links its compiler_rt's log, floor and ceilf (log is a port of musl's log.c) into it,
# so the matching edge weights' log((1 - s) / s) is not glibc's either.
# usage: libcxx_linux.sh <repo-root> <outdir> <python>
#   <python>: a Python in which sdim, built from the same tree, is installed; its headers are used.
# then:  PYTHONPATH=<outdir>/site <python> -P <repo-root>/benchmarks/fingerprints.py --check --all-modes
# env:   SDIM_MAC as for setup.sh; JOBS as for compile_tus.sh.
set -eu
HERE=$(dirname "$(readlink -f "$0")")
ROOT=$(readlink -f "$1"); OUT=$2; PY=$3
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT")
M=${SDIM_MAC:-/tmp/sdim-mac}
export ZIG_GLOBAL_CACHE_DIR=$M/zig-cache ZIG_LOCAL_CACHE_DIR=$M/zig-cache
T=x86_64-linux-gnu.2.28
LINUX_PY_INC=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])') TARGETS=$T \
    bash "$HERE/compile_tus.sh" "$ROOT" "$OUT/obj"
if grep -L '^0$' "$OUT/obj/$T"/*.rc | grep -q .; then echo "compile failed"; exit 1; fi
PKG=$(cd / && "$PY" -P -c 'import os, importlib.util as u; print(os.path.dirname(u.find_spec("sdim").origin))')
SUFFIX=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
rm -rf "$OUT/site"; mkdir -p "$OUT/site"
cp -r "$PKG" "$OUT/site/sdim"
find "$OUT/site/sdim" -name '__pycache__' -prune -exec rm -rf {} +
rm -f "$OUT/site/sdim"/_native*.so
"$M/venv/bin/python" -m ziglang c++ -target $T -shared -Wl,--gc-sections "$OUT/obj/$T"/*.o \
    -o "$OUT/site/sdim/_native$SUFFIX"
cd / && PYTHONPATH="$OUT/site" "$PY" -P -c 'import sdim, sdim._native as n, sdim._backend as b
assert sdim.__file__.startswith("'"$OUT"'/site/"), sdim.__file__
print(n.__file__); print(b.report())'

#!/bin/bash
# The full macOS matrix of a checkout: compile_tus.sh for every wheel target (aarch64-macos.11.0 and
# x86_64-macos.10.15 at CPython 3.11-3.14) plus linux-gcc, link_check.sh on every macOS target, and
# the count of fused multiply-add instructions in sdim's objects (expected 0), with a positive
# control per architecture.
# usage: matrix.sh <repo-root> <outdir>
# env:   LLVM_BIN  directory with llvm-nm and llvm-objdump that read Mach-O (default: from PATH);
#        PYVERS    CPython minors (default "3.11 3.12 3.13 3.14"); JOBS, SDIM_MAC as for compile_tus.sh.
# The compiles use a fresh zig cache in <outdir> (removed at the end), so that every unit prints its
# warnings: zig prints none for a unit it takes from its cache.
set -u
HERE=$(dirname "$(readlink -f "$0")")
ROOT=$(readlink -f "$1"); OUT=$2
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT")
M=${SDIM_MAC:-/tmp/sdim-mac}
export ZIG_GLOBAL_CACHE_DIR=$M/zig-cache ZIG_LOCAL_CACHE_DIR=$M/zig-cache
NM=${LLVM_BIN:+$LLVM_BIN/}llvm-nm
OBJDUMP=${LLVM_BIN:+$LLVM_BIN/}llvm-objdump
FMA=$'\t''(v?f(n)?m(add|sub)[0-9a-z]*|fmla|fmls)\b'
T=""
for a in aarch64-macos.11.0 x86_64-macos.10.15; do
    for v in ${PYVERS:-3.11 3.12 3.13 3.14}; do T="$T $a@$v"; done
done
start=$(date +%s)
rm -rf "$OUT/zig-cache"
ZIG_CACHE=$OUT/zig-cache TARGETS="$T linux-gcc" JOBS=${JOBS:-6} bash "$HERE/compile_tus.sh" "$ROOT" "$OUT"
echo "compile wall $(( $(date +%s) - start )) s"
rm -rf "$OUT/zig-cache"
NM=$NM nice -n 19 bash "$HERE/link_check.sh" "$ROOT/native/CMakeLists.txt" "$OUT"/aarch64-* "$OUT"/x86_64-*
for d in "$OUT"/*@*/ "$OUT"/linux-gcc/; do
    n=0
    for o in "$d"*.o; do
        case $(basename "$o") in nb_*) continue;; esac
        n=$(( n + $("$OBJDUMP" -d --no-show-raw-insn "$o" 2>/dev/null | grep -c -E "$FMA") ))
    done
    echo "FMA $(basename "$d"): $n"
done
echo 'double f(double a, double b, double c) { return a * b + c; }' > "$OUT/fma.cpp"
for t in aarch64-macos.11.0 "x86_64-macos.10.15 -mfma"; do
    # shellcheck disable=SC2086  # $t carries the target and, for x86_64, -mfma
    "$M/venv/bin/python" -m ziglang c++ -target $t -O2 -c "$OUT/fma.cpp" -o "$OUT/fma.o"
    echo "FMA control $t: $("$OBJDUMP" -d --no-show-raw-insn "$OUT/fma.o" | grep -c -E "$FMA") (expected >= 1)"
done
rm -f "$OUT/fma.cpp" "$OUT/fma.o"

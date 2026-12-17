#!/bin/bash
# build_shims.sh <outdir>: build the two Wine-only test DLLs with llvm-mingw (reproducible: no timestamp).
set -euo pipefail
H=$(dirname "$(readlink -f "$0")"); OUT=$1; mkdir -p $OUT
CC=$(ls -d ${SDIM_WIN:-/tmp/sdim-win}/llvm-mingw-*-ucrt-*-x86_64 | tail -1)/bin/x86_64-w64-mingw32-clang
for n in wineucrtshim wineucrtperturb; do
  $CC -O2 -fno-builtin -ffp-contract=off -shared -o $OUT/$n.dll $H/$n.c -Wl,--no-insert-timestamp
done
sha256sum $OUT/*.dll

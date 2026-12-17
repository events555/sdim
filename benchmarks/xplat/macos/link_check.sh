#!/bin/bash
# Links the objects of a compile_tus.sh target into a macOS bundle with zig (-undefined
# dynamic_lookup, so that the link itself succeeds) and lists the undefined CPython symbols that
# the -U lists of the real build do not cover: nanobind's darwin-ld-cpython.sym plus the
# SDIM_DARWIN_UNDEFINED list of native/CMakeLists.txt.  Apple's ld, which gets only those lists,
# would fail on such a symbol with "Undefined symbols" when building the wheel.
# usage: link_check.sh <native/CMakeLists.txt> <outdir>/<target[@ver]> ...
# env:   SDIM_MAC as for setup.sh; NM an llvm-nm that reads Mach-O (default llvm-nm).
set -u
M=${SDIM_MAC:-/tmp/sdim-mac}
export ZIG_GLOBAL_CACHE_DIR=$M/zig-cache ZIG_LOCAL_CACHE_DIR=$M/zig-cache
NB=$("$M/venv/bin/python" -c 'import nanobind, os; print(os.path.dirname(nanobind.__file__))')
NM=${NM:-llvm-nm}
CML=$1; shift
covered=$(mktemp)
{ sed -n 's/^-U _//p' "$NB/cmake/darwin-ld-cpython.sym"
  sed -n '/set(SDIM_DARWIN_UNDEFINED/,/)/p' "$CML" | tr ' ()' '\n\n\n' | grep -E '^_?Py[A-Za-z0-9_]+$' | sed 's/^_//'
} | sort -u > "$covered"
for d in "$@"; do
  spec=$(basename "$d"); tgt=${spec%@*}
  out="$d/_native.so"
  "$M/venv/bin/python" -m ziglang c++ -target "$tgt" -shared -undefined dynamic_lookup -Wl,-dead_strip \
      "$d"/*.o -o "$out" > "$d/link.log" 2>&1 || { echo "$spec: LINK FAILED"; cat "$d/link.log"; continue; }
  $NM -m -u "$out" | grep -v 'from libSystem' | awk '{print $3}' | sed 's/^_//' | sort -u > "$d/undef.txt"
  missing=$(comm -23 "$d/undef.txt" "$covered" | tr '\n' ' ')
  echo "$spec: undefined outside libSystem=$(wc -l < "$d/undef.txt") not covered by -U: [${missing}]"
done
rm -f "$covered"

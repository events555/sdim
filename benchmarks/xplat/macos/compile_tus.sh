#!/bin/bash
# Cross-compiles every native/src translation unit for macOS with zig c++ (clang + libc++), with
# the flags that CMake and nanobind_add_module(NB_STATIC NOMINSIZE) give AppleClang in a Release
# build (the per-source options of native/CMakeLists.txt included: -ffp-contract=off, -fwrapv),
# and the same units with the host's g++ and the same warning flags, for comparison.  nanobind's
# own sources are compiled for the macOS targets too, so that link_check.sh can link a whole bundle.
# usage: compile_tus.sh <repo-root> <outdir>
# env:   TARGETS  zig targets, each optionally @<python minor> (default: the wheels' targets at 3.13
#                 and linux-gcc); a zig *-linux-* target (clang + libc++ for Linux, as
#                 libcxx_linux.sh uses) takes LINUX_PY_INC's headers and no availability markup;
#                 JOBS parallel compiles (default 8); SDIM_MAC as for setup.sh;
#                 LINUX_PY_INC  CPython include dir for linux-gcc (default: that of setup.sh's
#                 venv, whose Python is >= 3.10 as nanobind needs; a bare python3 may be older);
#                 ZIG_CACHE  zig's cache (default $SDIM_MAC/zig-cache).  zig prints no warnings
#                 for a unit it takes from its cache, so count warnings only with a fresh one.
set -u
ROOT=$(readlink -f "$1"); OUT=$2; mkdir -p "$OUT"; OUT=$(readlink -f "$OUT")
M=${SDIM_MAC:-/tmp/sdim-mac}
ZC=${ZIG_CACHE:-$M/zig-cache}
export ZIG_GLOBAL_CACHE_DIR=$ZC ZIG_LOCAL_CACHE_DIR=$ZC
NB=$("$M/venv/bin/python" -c 'import nanobind, os; print(os.path.dirname(nanobind.__file__))')
ZIG="$M/venv/bin/python -m ziglang"
LINUX_PY_INC=${LINUX_PY_INC:-$("$M/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')}
SRC=$ROOT/native/src
# The per-source options of native/CMakeLists.txt for GCC and Clang (-ffp-contract=off, -fwrapv,
# ...), as "<source> <option>" lines; MSVC's /options are left out.  Both forms count:
# set_source_files_properties(<files> PROPERTIES COMPILE_OPTIONS "<opt>") and
# set_property(SOURCE <files> APPEND PROPERTY COMPILE_OPTIONS "<opt>").
PEROPT=$(sed -n -e 's/.*set_source_files_properties(\(.*\) PROPERTIES COMPILE_OPTIONS "\(-[^"]*\)").*/\2 \1/p' \
  -e 's/.*set_property(SOURCE \(.*\) APPEND PROPERTY COMPILE_OPTIONS "\(-[^"]*\)").*/\2 \1/p' "$ROOT/native/CMakeLists.txt" |
  while read -r opt files; do for f in $files; do echo "${f#src/} $opt"; done; done)
FPOFF=$(echo "$PEROPT" | awk '$2 == "-ffp-contract=off" {print $1}')
SOURCES=$(sed -n '/^set(SDIM_SOURCES/,/)/p' "$ROOT/native/CMakeLists.txt" | grep -o 'src/[a-z_0-9]*\.cpp' | sed 's#src/##')
WARN="-Wall -Wextra"
# CMAKE_BUILD_TYPE=Release (scikit-build-core's default), CXX_EXTENSIONS OFF -> -std=c++20, MODULE
# -> -fPIC, nanobind_set_visibility -> -fvisibility=hidden, nanobind_disable_stack_protector.
MOD="-O3 -DNDEBUG -std=c++20 -fPIC -fvisibility=hidden -fno-stack-protector -D_native_EXPORTS -I$NB/include"
# libnanobind-static: cxx_std_17 with extensions, -fno-strict-aliasing, NB_BUILD, NB_COMPACT_ASSERTIONS.
NBLIB="-O3 -DNDEBUG -std=gnu++17 -fPIC -fvisibility=hidden -fno-strict-aliasing -fno-stack-protector -DNB_BUILD -DNB_COMPACT_ASSERTIONS -I$NB/include -I$NB/ext/robin_map/include"
NBSRC="nb_internals nb_func nb_type nb_enum nb_ndarray nb_static_property nb_datetime common error trampoline implicit"
# Re-enables libc++'s vendor availability markup (zig turns it off because it links libc++
# statically), so that a library feature newer than the deployment target is an error.  zig's
# libc++ is newer than Xcode's, and libc++ drops the markup of features that its oldest supported
# macOS (11 for libc++ 22, zig 0.17) already has, so this catches only features of macOS 12.3 and
# later (e.g. floating-point to_chars); std::filesystem below 10.15 or atomic wait below 11.0
# still compile.  An Apple-like check needs the libc++ release that the Xcode ships (19 for
# Xcode 16.3/16.4), with Apple's __config_site, compiled by a clang of that release.
AVAIL="-U_LIBCPP_HAS_VENDOR_AVAILABILITY_ANNOTATIONS -D_LIBCPP_HAS_VENDOR_AVAILABILITY_ANNOTATIONS=1"
# AppleClang raises an arm64 deployment target below 11.0 to 11.0; x86_64 keeps 10.15
# ([tool.cibuildwheel.macos] of pyproject.toml).
TARGETS=${TARGETS:-"aarch64-macos.11.0 x86_64-macos.10.15 linux-gcc"}
echo "$SOURCES" > "$OUT/sources.txt"; echo "$FPOFF" > "$OUT/fpoff.txt"; echo "$PEROPT" > "$OUT/per_source_options.txt"

jobs=()
for spec in $TARGETS; do
  tgt=${spec%@*}; ver=3.13; [ "$spec" != "$tgt" ] && ver=${spec#*@}
  tgt_dir="$OUT/$spec"; inc=$M/pyinc-$ver-${tgt%%-*}/python/include/python$ver
  mkdir -p "$tgt_dir"
  for s in $SOURCES; do
    b=${s%.cpp}
    extra=$(echo "$PEROPT" | awk -v s="$s" '$1 == s {printf "%s ", $2}')
    case $tgt in
      linux-gcc) cmd="g++ $MOD $extra $WARN -I$LINUX_PY_INC -c $SRC/$s -o $tgt_dir/$b.o";;
      *-linux-*) cmd="$ZIG c++ -target $tgt $MOD $extra $WARN -I$LINUX_PY_INC -c $SRC/$s -o $tgt_dir/$b.o";;
      *) cmd="$ZIG c++ -target $tgt $AVAIL $MOD $extra $WARN -I$inc -c $SRC/$s -o $tgt_dir/$b.o";;
    esac
    echo "$cmd" > "$tgt_dir/$b.cmd"
    jobs+=("cd $tgt_dir && ( $cmd ) > $b.log 2>&1; echo \$? > $b.rc")
  done
  if [ "$tgt" != linux-gcc ]; then
    tinc="$AVAIL -I$inc"; case $tgt in *-linux-*) tinc="-I$LINUX_PY_INC";; esac
    for s in $NBSRC; do
      jobs+=("cd $tgt_dir && ( $ZIG c++ -target $tgt $tinc $NBLIB -c $NB/src/$s.cpp -o nb_$s.o ) > nb_$s.log 2>&1; echo \$? > nb_$s.rc")
    done
  fi
done
printf '%s\0' "${jobs[@]}" | OMP_NUM_THREADS=1 nice -n 19 xargs -0 -P "${JOBS:-8}" -I{} bash -c '{}'

for tgt in $TARGETS; do
  fails=$(grep -L '^0$' "$OUT/$tgt"/*.rc 2>/dev/null | xargs -r -n1 basename | sed 's/\.rc$//' | tr '\n' ' ')
  nw=$(cat "$OUT/$tgt"/*.log | grep -c 'warning:')
  echo "$tgt: units=$(ls "$OUT/$tgt"/*.rc | wc -l) failed=[${fails}] warnings=$nw"
done

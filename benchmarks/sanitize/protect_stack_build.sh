#!/bin/bash
# Builds the two wheels of the PROTECT_STACK A/B (protect_stack_ab.sh) from `git archive REF`:
#   base  the tree as it is (Release, as the shipped wheel): nanobind adds -fno-stack-protector
#   ps    nanobind_add_module(... PROTECT_STACK ...), edited in the scratch copy only, which drops
#         that flag and links nanobind's -ps library, plus CXXFLAGS=-fstack-protector-strong.
#         PROTECT_STACK alone changes nothing with a compiler whose stack protector is off by
#         default (GCC 14.3 here gives a byte-identical .so), so the flag makes it a real variant.
# Usage: protect_stack_build.sh REF OUT_DIR      (run from the checkout; set SAN_REQ, SAN_PYTHON, UV)
set -euo pipefail
ref=$1; out=$2
REQ=${SAN_REQ:?set SAN_REQ to a pinned requirements file}
PY=${SAN_PYTHON:-python3}
UV=${UV:-uv}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CC=gcc CXX=g++ SDIM_REQUIRE_NATIVE=1 CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-8}
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct "$ref")
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for k in base ps; do
    mkdir -p "$tmp/$k"
    git archive "$ref" | tar -x -C "$tmp/$k"
    if [ $k = ps ]; then
        sed -i 's/^nanobind_add_module(_native NB_STATIC NOMINSIZE /nanobind_add_module(_native NB_STATIC NOMINSIZE PROTECT_STACK /' \
            "$tmp/$k/native/CMakeLists.txt"
        grep -q "NOMINSIZE PROTECT_STACK" "$tmp/$k/native/CMakeLists.txt"
        export CXXFLAGS=-fstack-protector-strong
    else
        unset CXXFLAGS
    fi
    rm -rf "${out:?}/$k" && mkdir -p "$out/$k"
    nice -n 19 "$UV" build -q --wheel -p "$PY" --build-constraint "$REQ" -o "$out/$k" \
        -C cmake.build-type=Release -C build-dir="$tmp/build-$k" "$tmp/$k"
    so=$(unzip -Z1 "$out/$k"/sdim-*.whl | grep '_native.*\.so$')
    unzip -q -o "$out/$k"/sdim-*.whl "$so" -d "$tmp/so-$k"
    echo "$k $(sha256sum "$out/$k"/sdim-*.whl | cut -c1-64) so=$(stat -c %s "$tmp/so-$k/$so") B" \
         "__stack_chk_fail calls=$(objdump -d "$tmp/so-$k/$so" | grep -c 'call.*<__stack_chk_fail')"
done

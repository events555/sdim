#!/bin/bash
# Sets up the macOS cross-check toolchain of this directory on Linux (no Apple hardware needed):
# zig c++ (clang with libc++ and the macOS libc headers) and nanobind in a venv, and the CPython
# headers of python-build-standalone's darwin builds for every Python version the wheels cover.
# usage: setup.sh [dir]   (default $SDIM_MAC, else /tmp/sdim-mac); needs python3 >= 3.10 and curl.
set -eu
M=${1:-${SDIM_MAC:-/tmp/sdim-mac}}
PY=${PYTHON:-python3}
mkdir -p "$M"
if [ ! -x "$M/venv/bin/python" ]; then
    $PY -m venv "$M/venv"
    "$M/venv/bin/python" -m pip install -q ziglang==0.17.1 nanobind==3.1.0
fi
REL=20261211
for v in 3.11.18 3.12.16 3.13.18 3.14.11; do
    for a in aarch64 x86_64; do
        d="$M/pyinc-${v%.*}-$a"
        [ -f "$d/python/include/python${v%.*}/Python.h" ] && continue
        mkdir -p "$d"
        curl -sSfL "https://github.com/astral-sh/python-build-standalone/releases/download/$REL/cpython-$v+$REL-$a-apple-darwin-install_only.tar.gz" \
            | tar xz -C "$d" python/include
    done
done
"$M/venv/bin/python" -m ziglang version
echo "toolchain ready in $M"

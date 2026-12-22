#!/bin/bash
# buildtree.sh SRC INST: build and install a local tree. SRC must be an absolute path to a tree of sdim, never a bare name (pip would look a bare name up on PyPI).
set -e
S=/tmp/claude-0/s/406379194471/scratchpad
case "$1" in /*) ;; *) echo "absolute path needed: $1"; exit 2;; esac
grep -q '^name = "sdim"' "$1/pyproject.toml"
rm -rf "$2"; nice $S/venv-rc/bin/python -m pip install --no-deps --target "$2" "$1" 2>&1 | tail -1
ls "$2"/sdim/_native*.so

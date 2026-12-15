#!/bin/bash
# For each wheel given (host paths): tag, size, sha256, and for every .so inside: the highest
# GLIBC_/GLIBCXX_/CXXABI_/GCC_ symbol version it needs, its NEEDED libraries, and the external
# (undefined, dynamic) symbols that are not from Python. Then `auditwheel show` of the wheel.
# Runs the tools inside the manylinux rootfs (readelf/objdump and auditwheel of the image).
#   inspect_wheels.sh <wheel>...
set -euo pipefail
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
ROOT=${ROOT:-$XBASE/img/manylinux_2_28_x86_64/rootfs}
for w in "$@"; do
  w=$(readlink -f "$w")
  echo "=== $(basename "$w")"
  echo "size $(stat -c %s "$w") sha256 $(sha256sum "$w" | cut -d' ' -f1)"
  XBIND="-b $(dirname "$w"):/whl" "$S/xrun.sh" "$ROOT" bash -c '
    set -e
    w=/whl/'"$(basename "$w")"'
    d=$(mktemp -d); cd $d; python3.13 -m zipfile -e $w . 2>/dev/null || /opt/python/cp313-cp313/bin/python -m zipfile -e $w .
    for so in $(find . -name "*.so*" -type f | sort); do
      echo "--- $so ($(stat -c %s $so) bytes)"
      readelf -d $so | sed -n "s/.*(NEEDED).*\[\(.*\)\]/NEEDED \1/p"
      for p in GLIBC_ GLIBCXX_ CXXABI_ GCC_; do
        v=$(objdump -T $so | grep -o "${p}[0-9.]*" | sort -u -V | tail -1)
        echo "max ${p%_}: ${v:-none}  (all: $(objdump -T $so | grep -o "${p}[0-9.]*" | sort -u -V | tr "\n" " "))"
      done
      echo "undefined non-Python dynamic symbols:"
      objdump -T $so | awk "\$0 ~ /\\*UND\\*/ {print \$(NF-1), \$NF}" | grep -v -E " _?Py|PyExc_|_Py" | sort -k2 | sed "s/^/  /"
      echo "build-id: $(readelf -n $so | sed -n "s/.*Build ID: //p")"
      echo "strings with /tmp/: $(strings -a $so | grep -c "/tmp/" || true)"; strings -a $so | grep "/tmp/" | sort -u | head -5 | sed "s/^/  /"
    done
    echo "--- auditwheel show"; auditwheel show $w
    rm -rf $d'
done

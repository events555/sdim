#!/bin/bash
# stub_exposure.sh <ucrtbase.spec of the Wine version>: imports of every PE file in the Windows Python
# and venv that resolve to functions Wine's ucrtbase only stubs (calling one aborts the process).
# The spec is dlls/ucrtbase/ucrtbase.spec from the Wine source tree of the same version.
set -u
H=$(dirname "$(readlink -f "$0")"); source $H/winenv.sh
RO=$(ls -d $SDIM_WIN/llvm-mingw-*-ucrt-*-x86_64 | tail -1)/bin/llvm-readobj
awk '$2=="stub"{print $3}' "$1" | sort -u > $SDIM_WIN/out/ucrt-stubs.txt
echo "stubbed ucrtbase exports: $(wc -l < $SDIM_WIN/out/ucrt-stubs.txt)"
cd $WINEPREFIX/drive_c
find py313 venv venv-pure -iname '*.pyd' -o -iname '*.dll' | while read -r f; do
  $RO --coff-imports "$f" 2>/dev/null | awk -v f="$f" '/Name: /{dll=$2} /Symbol: /{if (tolower(dll) ~ /^(ucrtbase|api-ms-win-crt)/) print $2, f}'
done | sort -k1,1 | join - $SDIM_WIN/out/ucrt-stubs.txt -1 1 -2 1 | sort -u

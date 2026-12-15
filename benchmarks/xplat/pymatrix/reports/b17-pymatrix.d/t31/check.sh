#!/bin/bash
# Compare the live t31 run of one Python on this node with b17.  usage: check.sh VERSION [priority]
set -euo pipefail
v=${1/./}; scope=${2:-}
here="$HOME/sdim-wp7-val/reports/b17-pymatrix.d/t31"
py="$HOME/sdim-wp7-val/pymatrix/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
bash "$here/b17ref.sh" "py$v-old" "py$v-new" > /dev/null
for d in old new; do
  "$py" "$here/t31cmp.py" "/tmp/pymatrix-t31-ref/b17-py$v-$d/cells/py$v-$d" \
    "/tmp/pymatrix-t31/runs/t31-py$v/cells/py$v-$d" $scope
done

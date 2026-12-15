#!/bin/bash
# dem direct_core cases (repro_all.sh's AST listing needs Python >= 3.8; listed here with the venv's python).
D=${SAN_DIR:-/tmp/sdim-sanitize}; V=${1:-asan}; L=$D/logs/repro-$V; W=$D/repro
for c in $(cd "$W/dem" && "$D/fortify/bin/python" -c "import ast;t=ast.parse(open('direct_core.py').read());print(' '.join(k.value for n in t.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='CASES' for k in n.value.keys))"); do
  ( cd "$W/dem" && SDIM_REQUIRE_NATIVE=1 timeout 900 nice -n 19 "$D/src/benchmarks/sanitize/run.sh" "$V" python -u -P direct_core.py "$c" > "$L/dem_core_$c.log" 2>&1 ); echo "dem_core_$c $?"
done

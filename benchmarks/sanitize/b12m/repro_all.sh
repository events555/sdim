#!/bin/bash
# Run every round-4 reviewer reproducer, one process each, under a sanitizer variant of sdim._native.
# Usage: SAN_DIR=... repro_all.sh <variant> <reports dir> ; writes $SAN_DIR/logs/repro-<variant>/{<case>.log,summary.tsv}
set -u
V=${1:-asan}; R=${2:-$HOME/sdim-wp7-val/reports}
D=${SAN_DIR:-/tmp/sdim-sanitize}; RUN=$D/src/benchmarks/sanitize/run.sh
L=$D/logs/repro-$V; mkdir -p "$L"; : > "$L/summary.tsv"
W=$D/repro; rm -rf "$W"; mkdir -p "$W"
cp -r "$R/review-native-core.d/repro" "$W/core"; cp -r "$R/review-native-frame.d" "$W/frame"; cp -r "$R/review-native-dem.d" "$W/dem"
one() {  # one <name> <dir> <args...>
  name=$1 dir=$2; shift 2
  ( cd "$dir" && SDIM_REQUIRE_NATIVE=1 timeout 900 nice -n 19 "$RUN" "$V" python -u -P "$@" > "$L/$name.log" 2>&1 ); rc=$?
  rep=$(grep -m1 -oE 'ERROR: AddressSanitizer: [a-z-]+|runtime error: .*|WARNING: ThreadSanitizer: [a-z ]+' "$L/$name.log")
  frame=$(grep -m1 -E '#[0-9]+ .* in .*(sdim_native|_native\.cpython)' "$L/$name.log" | sed -E 's/^ *#[0-9]+ 0x[0-9a-f]+ in //' | cut -c1-140)
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "${rep:-none}" "${frame:--}" "$(grep -vE '^(==|    #|SUMMARY|$)' "$L/$name.log" | tail -1 | cut -c1-100)" >> "$L/summary.tsv"
}
for f in r01_make_instructions_setattr r02_gate_table_copy_tp_new r03_line_groups_race r04_store_detector_exprs_eq \
         r05_list_records_source_freed r06_tableau_run_program_changed_in_draw r07_shot_program_changed_in_draw r08_fill_results_gc_py311; do
  one core_$f "$W/core" $f.py
done
for v in q2-dense q2-sched q3 draw2 run2; do one frame_r1_$v "$W/frame" r1_next_hit.py $v; done
for v in nonmono wrap; do one frame_r2_$v "$W/frame" r2_klist_ends.py $v; done
for v in q2 q3; do one frame_r3_$v "$W/frame" r3_outputs.py $v; done
for v in run2cap table cdf cap wide; do one frame_r4_$v "$W/frame" r4_draw2_ranges.py $v; done
for v in table cdf; do one frame_r5_$v "$W/frame" r5_offset_overflow.py $v; done
one frame_r6_threads "$W/frame" r6_threads.py
for c in narrow obs bits_obs bits_nd pack2 pack3 lk0 lkpos lknan plan_oob core_narrow; do one dem_walk_$c "$W/dem" direct_walk.py $c; done
for c in $(cd "$W/dem" && "$D/fortify/bin/python" -c "import ast,sys;t=ast.parse(open('direct_core.py').read());print(' '.join(k.value for n in t.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='CASES' for k in n.value.keys))"); do
  one dem_core_$c "$W/dem" direct_core.py $c
done
for f in "$W"/dem/edges/repro_*.py; do one dem_edges_$(basename "$f" .py) "$W/dem/edges" "$(basename "$f")"; done
cat "$L/summary.tsv"

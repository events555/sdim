"""Prints the shell lines of the round-5 re-measurement batch: one fresh process per line."""
import sys
SD, ST, XT, QQ = "$V", "$S", "$X", "$Q"
cells = []   # (tool, step, family, L, extra)
def add(tool, step, fam, L, extra=""):
    cells.append((tool, step, fam, L, extra))
# loss class 1: Stim fresh frame setup (published ratio 16-22x)
for fam, L in (("rotated", 9), ("repetition", 33), ("unrotated", 3)):
    add("sdim", "frame_setup", fam, L); add("stim", "frame_setup", fam, L)
add("sdim", "frame_setup", "rotated", 9, "--same")
# loss class 2: xtim frame sampling, default bytes and packed
for fam, L in (("rotated", 7), ("unrotated", 13)):
    add("sdim", "frame_sample", fam, L); add("sdim", "frame_sample", fam, L, "--packed"); add("xtim", "frame_sample", fam, L)
# loss class 3: Stim tableau
for fam, L in (("rotated", 9), ("repetition", 33), ("rotated", 3)):
    add("sdim", "tableau_sim", fam, L); add("sdim", "tableau_array", fam, L); add("stim", "tableau", fam, L)
add("sdim", "tableau_sim", "rotated", 9, "--same"); add("sdim", "tableau_array", "rotated", 9, "--same")
# win class 1: Stim frame sampling
for fam, L in (("rotated", 15), ("unrotated", 3)):
    add("sdim", "frame_sample", fam, L); add("sdim", "frame_sample", fam, L, "--packed")
    add("stim", "frame_sample", fam, L); add("stim", "frame_sample", fam, L, "--packed")
# win class 2: QuickQudits (d=3, fresh ancillas, dep1)
Q = "--d 3 --noise dep1 --fresh-anc"
for fam, L in (("rotated", 9), ("repetition", 13)):
    add("sdim", "measure_sample", fam, L, Q); add("qq", "measure_sample", fam, L, Q)
add("sdim", "frame_setup", "rotated", 9, Q); add("qq", "frame_setup", "rotated", 9, Q)
add("sdim", "tableau_sim", "rotated", 9, Q); add("sdim", "tableau_array", "rotated", 9, Q); add("qq", "tableau", "rotated", 9, Q)
# win class 3: Stim decode (win at L9, loss at L3), DEM sampling, DEM setup, decoder setup
for fam, L in (("rotated", 9), ("rotated", 3)):
    add("sdim", "decode", fam, L); add("stim", "decode", fam, L)
add("sdim", "dem_sample", "rotated", 9); add("stim", "dem_sample", "rotated", 9); add("stim", "dem_sample", "rotated", 9, "--packed")
add("sdim", "dem_setup", "rotated", 9); add("stim", "dem_setup", "rotated", 9)
add("sdim", "decoder_setup", "rotated", 9); add("stim", "decoder_setup", "rotated", 9)
add("sdim", "dem", "rotated", 9); add("stim", "dem", "rotated", 9)
# win class 4: xtim setup
add("sdim", "frame_setup", "rotated", 9); add("xtim", "frame_setup", "rotated", 9)
add("sdim", "dem_setup", "rotated", 9); add("xtim", "dem_setup", "rotated", 9)
add("sdim", "dem_sample", "rotated", 7); add("sdim", "dem_sample", "rotated", 7, "--packed"); add("xtim", "dem_sample", "rotated", 7)
order = cells if len(sys.argv) < 2 or sys.argv[1] != "rev" else cells[::-1]
py = {"sdim": "$V", "stim": "$S", "xtim": "$X", "qq": "$Q"}
for tool, step, fam, L, extra in order:
    print(f'echo "LOAD $(cut -d" " -f1-3 /proc/loadavg)"; taskset -c 0 {py[tool]} -P $R/review/r5_driver.py {tool} {step} {fam} {L} {extra} 2>&1 | tail -1')

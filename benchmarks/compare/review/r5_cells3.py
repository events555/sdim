"""Final-head batch: shortened, priority order; two fresh-process runs per cell; b17 control on some sdim cells."""
import sys
C = []
def add(tool, step, fam, L, extra="", ctl=False):
    C.append((tool, step, fam, L, extra, ctl))
Q = "--d 3 --noise dep1 --fresh-anc"
# DEM rows (release claim depends on them)
for fam, L in (("rotated", 9), ("repetition", 33), ("unrotated", 7)):
    add("sdim", "dem", fam, L, ctl=True); add("stim", "dem", fam, L)
    add("sdim", "dem_setup", fam, L, ctl=True); add("stim", "dem_setup", fam, L)
add("sdim", "dem", "rotated", 9, "--vary"); add("stim", "dem", "rotated", 9, "--vary")
add("sdim", "dem_setup", "rotated", 9); add("xtim", "dem_setup", "rotated", 9); add("xtim", "dem", "rotated", 9)
# frame/DEM sampling vs xtim (losses), default + packed
for fam, L in (("rotated", 7), ("unrotated", 13), ("rotated", 15)):
    add("sdim", "frame_sample", fam, L, ctl=(L == 7)); add("sdim", "frame_sample", fam, L, "--packed", ctl=(L == 7)); add("xtim", "frame_sample", fam, L)
for fam, L in (("rotated", 7), ("unrotated", 13)):
    add("sdim", "dem_sample", fam, L, ctl=(L == 7)); add("sdim", "dem_sample", fam, L, "--packed", ctl=(L == 7)); add("xtim", "dem_sample", fam, L)
# frame setup
for fam, L in (("rotated", 9), ("repetition", 33), ("unrotated", 3)):
    add("sdim", "frame_setup", fam, L, ctl=True); add("stim", "frame_setup", fam, L)
add("sdim", "frame_setup", "rotated", 9, "--vary"); add("xtim", "frame_setup", "rotated", 9)
# tableau
for fam, L in (("rotated", 9), ("repetition", 33), ("rotated", 3)):
    add("sdim", "tableau_sim", fam, L, ctl=(L == 9)); add("sdim", "tableau_array", fam, L); add("stim", "tableau", fam, L)
add("sdim", "tableau_sim", "rotated", 9, "--same"); add("sdim", "tableau_array", "rotated", 9, "--same")
# Stim sampling and DEM sampling
for fam, L in (("rotated", 15), ("unrotated", 3)):
    add("sdim", "frame_sample", fam, L); add("stim", "frame_sample", fam, L); add("stim", "frame_sample", fam, L, "--packed")
add("sdim", "dem_sample", "rotated", 9); add("stim", "dem_sample", "rotated", 9); add("stim", "dem_sample", "rotated", 9, "--packed")
# decode
for fam, L in (("rotated", 9), ("rotated", 3)):
    add("sdim", "decode", fam, L); add("stim", "decode", fam, L)
add("sdim", "decoder_setup", "rotated", 9); add("stim", "decoder_setup", "rotated", 9)
# QuickQudits
for fam, L in (("rotated", 9), ("repetition", 13)):
    add("sdim", "measure_sample", fam, L, Q); add("qq", "measure_sample", fam, L, Q)
add("sdim", "frame_setup", "rotated", 9, Q); add("qq", "frame_setup", "rotated", 9, Q)
add("sdim", "tableau_sim", "rotated", 9, Q); add("qq", "tableau", "rotated", 9, Q)
py = {"sdim": "$V", "stim": "$S", "xtim": "$X", "qq": "$Q"}
for rep in range(2):
    for tool, step, fam, L, extra, ctl in C:
        for tag, exe in ((("t31", py[tool]),) + ((("b17", "$V2"),) if ctl and tool == "sdim" else ())) if tool == "sdim" else (("comp", py[tool]),):
            print(f'taskset -c 0 {exe} -P $R/review/r5_driver.py {tool} {step} {fam} {L} {extra} 2>&1 | tail -1 | sed "s/^{{/{{\\"venv\\":\\"{tag}\\",/"')

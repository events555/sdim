"""Second batch: (1) equal-content fresh objects vs varied-content objects (cache check); (2) other noise strength."""
py = {"sdim": "$V", "stim": "$S", "xtim": "$X", "qq": "$Q"}
cells = []
def add(tool, step, fam, L, extra=""): cells.append((tool, step, fam, L, extra))
for fam, L in (("rotated", 9), ("repetition", 33), ("rotated", 3)):
    for step in ("frame_setup", "dem", "dem_setup", "decoder_setup"):
        add("sdim", step, fam, L); add("sdim", step, fam, L, "--vary")
        if step in ("frame_setup", "dem") : add("stim", step, fam, L); add("stim", step, fam, L, "--vary")
add("xtim", "frame_setup", "rotated", 9); add("xtim", "frame_setup", "rotated", 9, "--vary")
for p in ("0.01",):
    for fam, L in (("rotated", 9), ("repetition", 33)):
        for tool, packed in (("sdim", ""), ("sdim", "--packed"), ("stim", ""), ("stim", "--packed"), ("xtim", "")):
            add(tool, "frame_sample", fam, L, f"--p {p} {packed}")
        add("sdim", "dem_sample", fam, L, f"--p {p}"); add("stim", "dem_sample", fam, L, f"--p {p} --packed"); add("xtim", "dem_sample", fam, L, f"--p {p}")
for tool, step in (("sdim", "decode"), ("stim", "decode")):
    add(tool, step, "rotated", 9, "--p 0.01")
for tool, extra in (("sdim", ""), ("sdim", "--same"), ("stim", "")):
    add(tool, {"sdim": "tableau_sim", "stim": "tableau"}[tool], "rotated", 15, extra)
for tool, step, extra in cells and [(c[0], c[1], c[4]) for c in []]: pass
for tool, step, fam, L, extra in cells:
    print(f'echo "LOAD $(cut -d" " -f1-3 /proc/loadavg)"; taskset -c 0 {py[tool]} -P $R/review/r5_driver.py {tool} {step} {fam} {L} {extra} 2>&1 | tail -1')

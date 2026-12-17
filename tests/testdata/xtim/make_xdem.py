"""
Writes the xdem test data for tests/test_magic_xdem_q2.py: xtim's xdem files of small circuits and xtim's
laws of random sets of their lines.

Run it with xtim's python (xtim 4.4.0, commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0), with stim on the path:

    PYTHONPATH=/root/xtim-extra /root/venv-xtim/bin/python tests/testdata/xtim/make_xdem.py /path/to/xtim

The circuits are xtim's examples/xdem/*.stim (xtim is MIT licensed, copyright its authors; see
THIRD_PARTY_NOTICES.md). For each, xdem/<name>.stim is the circuit, xdem/<name>.xdem the file xtim writes
for it, and xdem_laws.json holds, per file, xtim's `XdemSampler.law` of single lines and of random sets of
2 to 6 lines (repeats allowed) with a random post-selection mask.
"""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import xtim

NAMES = ["tdag_cycle", "ccz_toy", "ccz_toy_obs", "ch_cultivation", "ex422_obs", "toy2obs", "miniature_oracle",
         "rm15rep", "distillation_15_1_3_gatenoise"]


def main(xtim_root):
    here = Path(__file__).parent / "xdem"
    here.mkdir(exist_ok=True)
    laws = {"xtim": xtim.__version__, "files": {}}
    for name in NAMES:
        circuit = (Path(xtim_root) / "examples" / "xdem" / f"{name}.stim").read_text()
        text = xtim.Circuit(circuit).detector_error_model_text(format="xdem")
        (here / f"{name}.stim").write_text(circuit)
        (here / f"{name}.xdem").write_text(text)
        s = xtim.XdemSampler(text)
        rng = random.Random(7)
        n, nd = s.num_lines, s.num_detectors
        sets = [[i] for i in range(min(n, 40))]
        sets += [[rng.randrange(n) for _ in range(rng.randint(2, 6))] for _ in range(60)]
        out = []
        for ls in sets:
            mask = [rng.random() < 0.5 for _ in range(nd)]
            law = s.law(ls, postselect=np.array(mask, dtype=bool))
            out.append({"lines": ls, "mask": mask,
                        "offset": np.asarray(law.offset, dtype=int).tolist(),
                        "coins": np.asarray(law.coins, dtype=int).reshape(-1, len(law.offset)).tolist(),
                        "acceptance": float(law.acceptance),
                        "marginals": [None if x != x else float(x) for x in law.observable_marginals],
                        "all_zero": None if law.p_observables_all_zero != law.p_observables_all_zero
                        else float(law.p_observables_all_zero)})
        laws["files"][name] = out
    (Path(__file__).parent / "xdem_laws.json").write_text(json.dumps(laws) + "\n")
    print("wrote", len(NAMES), "files")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/xtim-src")

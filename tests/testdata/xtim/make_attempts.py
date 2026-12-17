"""
Makes attempts.json: xtim's sample_until_accept on sdim's examples at q = 2, for tests/test_attempts.py.

Run it with sdim's python from this directory, with xtim's python in SDIM_XTIM_PYTHON:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python python make_attempts.py

The sdim step writes the Stim text of each case (attempts_<example>.stim, by sdim.stim_io.to_stim on
each example at q = 2, the magic forms with T, with its noise scaled to p) and the cases into attempts.json. The xtim
step (this script with --xtim-only, under xtim's python, without sdim) reads them, runs
xtim.attempts.sample_until_accept, and prints per case the sums and sums of squares of the attempts
and of the aborts of each stage. The sdim step stores them in attempts.json.
xtim 4.4.0, commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [  # example, noise strength, rows, seed
    ("magic_state_verification_clifford", 0.02, 40000, 1),
    ("encoded_magic_state_clifford", 0.01, 40000, 2),
    ("surface_memory_t_layer_clifford", 0.002, 40000, 3),
    ("magic_state_verification", 0.02, 40000, 4),
    ("encoded_magic_state", 0.01, 40000, 5),
    ("surface_memory_t_layer", 0.002, 40000, 6),
]


def xtim_only(seed_offset: int) -> None:
    import numpy as np
    import xtim
    import xtim.attempts as A
    with open(os.path.join(HERE, "attempts.json")) as f:
        cases = json.load(f)["cases"]
    out = {}
    for case in cases:
        with open(os.path.join(HERE, f"attempts_{case['example']}.stim")) as f:
            text = f.read()
        prog = A.compile(text, case["stages"])
        res = A.sample_until_accept(prog, case["rows"], seed=case["seed"] + seed_offset, min_round="auto")
        a = res.attempts.astype(np.float64)
        ab = res.aborts.astype(np.float64)
        out[case["example"]] = {"rows": len(a), "attempts_sum": float(a.sum()), "attempts_sq": float((a * a).sum()),
                                "aborts_sum": ab.sum(axis=0).tolist(), "aborts_sq": (ab * ab).sum(axis=0).tolist(),
                                "drawn": int(res.drawn), "xtim": xtim.__version__, "engine": xtim.ENGINE_VERSION}
    json.dump(out, sys.stdout)


def main() -> None:
    from sdim._magic_tools import scale_noise
    from sdim.examples import example_stages, load_example
    from sdim.stim_io import to_stim
    cases = []
    for name, p, rows, seed in CASES:
        c = scale_noise(load_example(name, 2), p)
        with open(os.path.join(HERE, f"attempts_{name}.stim"), "w") as f:
            f.write(to_stim(c))
        cases.append({"example": name, "p": p, "rows": rows, "seed": seed, "stages": example_stages(c)})
    path = os.path.join(HERE, "attempts.json")
    with open(path, "w") as f:
        json.dump({"cases": cases}, f)
    py = os.environ["SDIM_XTIM_PYTHON"]
    res = json.loads(subprocess.run([py, __file__, "--xtim-only"], capture_output=True, text=True, check=True).stdout)
    for case in cases:
        case["xtim"] = res[case["example"]]
    with open(path, "w") as f:
        json.dump({"source": "make_attempts.py", "cases": cases}, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xtim-only", action="store_true")
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()
    xtim_only(args.seed_offset) if args.xtim_only else main()

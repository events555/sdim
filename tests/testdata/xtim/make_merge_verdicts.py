"""
Makes merge_verdicts.json: xtim's verdict on small qubit circuits whose T gates need merging.

Each circuit is Stim text with T, T_DAG, Clifford gates, noise and detectors. The verdict is "accept" when
xtim's twirl sampler compiles it, or the `twirl_class` of its `XtimTwirlRefusal`. tests/test_magic_merge.py
compares sdim's verdicts with these (section 17 of sdim/tableau/MAGIC.md). Run from the repository root:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \
        python tests/testdata/xtim/make_merge_verdicts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests._xtim import run_xtim, xtim_version  # noqa: E402

ONE = ["H", "S", "S_DAG", "X", "Z"]
INVERSE = {"H": "H", "S": "S_DAG", "S_DAG": "S", "X": "X", "Z": "Z", "T": "T_DAG", "T_DAG": "T", "CX": "CX",
           "CZ": "CZ", "SWAP": "SWAP"}
NOISE = ["X_ERROR(0.1)", "Z_ERROR(0.1)", "DEPOLARIZE1(0.1)"]


def block(rng, qubits, length):
    """A random Clifford+T block on `qubits`."""
    out = []
    for _ in range(length):
        r = rng.random()
        if r < 0.15 and len(qubits) > 1:
            a, b = (int(x) for x in rng.choice(qubits, 2, replace=False))
            out.append((str(rng.choice(["CX", "CZ", "SWAP"])), a, b))
        elif r < 0.45:
            out.append((str(rng.choice(["T", "T_DAG"])), int(rng.choice(qubits))))
        else:
            out.append((str(rng.choice(ONE)), int(rng.choice(qubits))))
    return out


def circuit(rng, kind):
    """Stim text of one circuit of the given kind."""
    n = 2
    if kind == "mirror":
        w = block(rng, [0, 1], int(rng.integers(3, 6)))
        ops = [("H", 0)] + w + [(INVERSE[op[0]],) + op[1:] for op in reversed(w)] + [("H", 0)]
    elif kind == "tail":
        # T; H; T; T and its variants, with Cliffords that keep Z between the last gates.
        ops = [("H", 0), ("T", 0), ("H", 0), (str(rng.choice(["T", "T_DAG"])), 0)]
        for _ in range(int(rng.integers(1, 3))):
            if rng.random() < 0.5:
                ops.append((str(rng.choice(["S", "Z", "X"])), 0))
            ops.append((str(rng.choice(["T", "T_DAG"])), 0))
        ops.append(("H", 0))
    else:
        ops = block(rng, [0, 1], int(rng.integers(4, 9)))
    lines = []
    for op in ops:
        if rng.random() < 0.3:
            q = int(rng.integers(n))
            lines.append(f"{rng.choice(NOISE)} {q}")
        lines.append(" ".join(str(x) for x in op))
    lines += ["M 0 1", "DETECTOR rec[-2]", "DETECTOR rec[-1]"]
    return "\n".join(lines) + "\n"


def verdicts(texts):
    return run_xtim("""
        out = []
        for text in _args['texts']:
            try:
                xtim.compile_twirl_sampler(text, selfcheck=0)
                out.append('accept')
            except xtim.XtimTwirlRefusal as e:
                out.append(e.twirl_class.value)
        _out(out)
    """, texts=texts)


def main():
    rng = np.random.default_rng(17)
    texts = [circuit(rng, kind) for kind in ["mirror"] * 60 + ["tail"] * 60 + ["random"] * 80]
    texts = list(dict.fromkeys(texts))
    found = verdicts(texts)
    data = {"xtim": xtim_version(), "seed": 17,
            "circuits": [{"text": t, "verdict": v} for t, v in zip(texts, found)]}
    path = Path(__file__).with_name("merge_verdicts.json")
    path.write_text(json.dumps(data, indent=1) + "\n")
    counts = {}
    for v in found:
        counts[v] = counts.get(v, 0) + 1
    print(path, counts)


if __name__ == "__main__":
    main()

"""
Makes tests/testdata/xtim/qubit_laws.json: xtim's exact laws of sets of xdem lines on q = 2 circuits.

Run with xtim installed in its own environment:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python python tests/testdata/xtim/make_qubit_laws.py

For each circuit the file holds its Stim text (one sdim instruction per line, as `sdim.stim_io.to_stim`
writes it), xtim's xdem export with provenance, sets of line ids, and for each set the law that
`xtim.XdemSampler(xdem).law(lines)` returns, as the target indices of its offset and coin rows.
`tests/test_magic_qubit_xtim.py` compares them with the laws of `sdim.magic`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sdim.stim_io import from_stim, to_stim  # noqa: E402
from tests import _magic_circuits as mc  # noqa: E402
from tests._magic_qubit_xtim import parse_xdem  # noqa: E402
from tests._xtim import run_xtim, xtim_version  # noqa: E402
from tests.test_magic_model import noisy  # noqa: E402

OUT = Path(__file__).with_name("qubit_laws.json")


def with_observable(circuit_text: str) -> str:
    """The text with its last DETECTOR turned into the observable L0."""
    lines = circuit_text.splitlines()
    last = max(i for i, line in enumerate(lines) if line.startswith("DETECTOR"))
    lines[last] = lines[last].replace("DETECTOR", "OBSERVABLE_INCLUDE(0)", 1)
    return "\n".join(lines) + "\n"


def ccz_twice() -> str:
    """|+++>, CCZ, depolarizing noise, CCZ again, and every qubit read in X: weighted axes at q = 2."""
    text = ["H 0 1 2", "DEPOLARIZE1(0.01) 0 1 2", "CCZ 0 1 2", "DEPOLARIZE1(0.01) 0 1 2", "CCZ 0 1 2",
            "DEPOLARIZE1(0.01) 0 1 2", "MX 0 1 2", "DETECTOR rec[-3]", "DETECTOR rec[-2]", "OBSERVABLE_INCLUDE(0) rec[-1]"]
    return "\n".join(text) + "\n"


def circuits() -> list:
    out = []
    for build in (mc.worked_example, mc.magic_protocol, mc.hidden, mc.shared_gauge, mc.mid_measure, mc.reset_reuse):
        circuit, _ = noisy(build(2), everywhere=True)
        text = to_stim(circuit)
        out.append((build.__name__, with_observable(text) if build is mc.magic_protocol else text))
    rep = mc.x_repetition(2, 4)
    ops = []
    for op in rep.ops:
        ops.append(op)
        if op[0] == "T":
            ops.append(("T_INV", op[1]))
    rep = mc.Circuit(2, rep.n, ops, rep.detectors, name="x_repetition_gadget")
    circuit, _ = noisy(rep, everywhere=True)
    out.append(("x_repetition_gadget", to_stim(circuit)))
    out.append(("ccz_twice", to_stim(from_stim(ccz_twice()))))
    for name in ("cultivation_d3_faithful", "ch_cultivation"):
        text = run_xtim("_out(xtim.load_example(_args['n']).text)", n=name)
        out.append((name, to_stim(from_stim(text))))
    return out


def laws(xdem: str, sets: list) -> list:
    return run_xtim("""
        s = xtim.XdemSampler(_args['xdem'])
        out = []
        for lines in _args['sets']:
            law = s.law(list(lines))
            off = np.asarray(law.offset, dtype=int)
            coins = np.asarray(law.coins, dtype=int).reshape(-1, len(off))
            out.append([np.flatnonzero(off).tolist(), [np.flatnonzero(r).tolist() for r in coins]])
        _out(out)
    """, xdem=xdem, sets=sets)


def main():
    rng = np.random.default_rng(20261217)
    data = {"xtim": xtim_version(), "circuits": []}
    for name, text in circuits():
        xdem = run_xtim("_out(xtim.Circuit(_args['t']).detector_error_model_text(format='xdem', provenance=True))",
                        t=text)
        n_lines, prov = parse_xdem(xdem)
        ids = [i for i in range(n_lines) if prov.get(i)]
        sets = [[i] for i in ids[:400]]
        for size, count in ((2, 300), (3, 200), (5, 60)):
            if len(ids) >= size:
                sets += [sorted(int(i) for i in rng.choice(ids, size=size, replace=False)) for _ in range(count)]
        data["circuits"].append({"name": name, "text": text, "xdem": xdem, "sets": sets, "laws": laws(xdem, sets)})
        print(name, n_lines, len(sets))
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()

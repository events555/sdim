"""
Makes gate_laws.json: the exact joint law of the detectors and observables of small noisy qubit
circuits with T, CS, CS_DAG, CCZ, CH, TPP, TPP_DAG, SPP, SPP_DAG and Pauli feedback, as xtim computes
it.  tests/test_magic_gates.py compares these laws with sdim's statevector oracle at q = 2.

xtim writes the extended detector error model of each circuit (format "xdem"), whose error lines are
independent mechanisms.  The script sums `XdemSampler.law(lines)`, which is uniform on offset + span
of the coins, over every subset of the lines, each with its probability.  So the result is exact.

Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_gate_laws.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests._xtim import run_xtim, xtim_version  # noqa: E402

# Each circuit: Stim text with deterministic detectors and noise next to the new gates.
CIRCUITS = {
    "t": "RX 0\nT 0\nDEPOLARIZE1(0.05) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n",
    "cs_ccz": ("RX 0 1 2\nCCZ 0 1 2\nDEPOLARIZE1(0.05) 0 1\nCS 0 1\nCCZ 0 1 2\nCS_DAG 0 1\n"
               "MX 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"),
    "ch": ("RX 0\nR 1\nCH 0 1\nDEPOLARIZE1(0.04) 0 1\nCH 0 1\nX_ERROR(0.02) 1\nMX 0\nM 1\n"
           "DETECTOR rec[-2]\nDETECTOR rec[-1]\n"),
    "tpp": ("RX 0 1\nR 2\nTPP X0*Y1*Z2\nDEPOLARIZE1(0.03) 0 1 2\nTPP_DAG X0*Y1*Z2\n"
            "MX 0 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"),
    "tpp_negated": ("RX 0\nR 1\nTPP !X0*Z1\nZ_ERROR(0.1) 0\nX_ERROR(0.07) 1\nTPP !X0*Z1\nTPP X0*Z1\nTPP X0*Z1\n"
                    "MX 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"),
    "spp": ("RX 0\nR 1\nSPP X0*Z1\nDEPOLARIZE1(0.05) 0 1\nSPP_DAG X0*Z1\nMX 0\nM 1\n"
            "DETECTOR rec[-2]\nDETECTOR rec[-1]\n"),
    "feedback": ("R 0 1\nH 0\nM 0\nCX rec[-1] 1\nDEPOLARIZE1(0.05) 1\nM 1\nX_ERROR(0.02) 0\nM 0\n"
                 "DETECTOR rec[-2] rec[-3]\nDETECTOR rec[-1] rec[-3]\n"),
}

LAW = """
text = _args['text']
xdem = xtim.Circuit(text).detector_error_model_text(format='xdem')
s = xtim.XdemSampler(xdem)
probs = [float(line[len('error('):line.index(')')]) for line in xdem.splitlines() if line.startswith('error(')]
assert len(probs) == s.num_lines
n = s.num_detectors + s.num_observables
law = {}
for mask in range(1 << len(probs)):
    lines = [i for i in range(len(probs)) if mask >> i & 1]
    weight = 1.0
    for i, p in enumerate(probs):
        weight *= p if mask >> i & 1 else 1.0 - p
    if weight == 0.0:
        continue
    found = s.law(lines)
    offset = np.asarray(found.offset, dtype=int).reshape(-1)
    coins = np.asarray(found.coins, dtype=int).reshape(-1, n)
    points = {tuple(offset.tolist())}
    for row in coins:
        points |= {tuple(((np.array(p) + row) % 2).tolist()) for p in points}
    for point in points:
        key = ''.join(map(str, point))
        law[key] = law.get(key, 0.0) + weight / len(points)
_out({'law': law, 'lines': len(probs), 'xdem': xdem})
"""


def main():
    out = {"xtim": xtim_version(), "circuits": {}}
    for name, text in CIRCUITS.items():
        result = run_xtim(LAW, text=text)
        out["circuits"][name] = {"stim": text, "law": result["law"], "lines": result["lines"]}
        print(name, result["lines"], "lines", len(result["law"]), "outcomes")
    path = pathlib.Path(__file__).with_name("gate_laws.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

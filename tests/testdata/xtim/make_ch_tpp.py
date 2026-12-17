"""
Writes `ch_tpp.json`: what xtim computes on small qubit circuits with CH, TPP and SPP, for
`tests/test_magic_ch_tpp.py`. CI has no xtim, so the tests read this file.

Run it with xtim's python, with Stim on the path for xtim's DEM calls:

    PYTHONPATH=/root/xtim-extra /root/venv-xtim/bin/python tests/testdata/xtim/make_ch_tpp.py

For each circuit (Stim text at q = 2) the file holds:

- `xdem`: xtim's extended detector error model (`detector_error_model_text(format="xdem")`).
- `law`: the exact joint law of the detectors and observables, relative to their noiseless values,
  as [[outcome, probability], ...] with detector k at bit k and observable k at bit D + k. It is
  the sum over every set S of xdem lines of prod_{i in S} p_i prod_{i not in S} (1 - p_i) times
  `XdemSampler.law(S)`, uniform on its offset plus the span of its coins. With `XTIM_TESTS` set to
  the `tests` directory of an xtim checkout, the script also checks it against xtim's own exact
  oracle there (`_exact_law.xtim_exact_law`).
- `counts`: for the circuits listed in SAMPLED, the outcome counts of SHOTS shots of xtim's twirl
  sampler (`compile_twirl_sampler(text).sample`) with seed SEED.

The circuit `h_cultivation` is the protocol of xtim's example `ch_cultivation` written out here:
the script checks that its instructions are those of the example file that xtim ships, so the
data is xtim's on its own example.
"""
import itertools
import json
import math
import os
import sys

import numpy as np
import xtim

SHOTS = 200_000
SEED = 20261217
SAMPLED = ("h_cultivation", "h_cultivation_noisy")

H_PREP = "H 0\nT 0\nH 0\nS 0\nH 0\n"     # |H> = (H S H) T H |0>, the +1 eigenstate of H


def h_rounds(rounds, p_x, p_z):
    text = H_PREP
    for r in range(1, rounds + 1):
        text += (f"H {r}\nX_ERROR({p_x}) 0 {r}\nZ_ERROR({p_z}) 0\nCH {r} 0\nMX {r}\nDETECTOR rec[-1]\n")
    return text


TPP_PREP = "RX 0\nRY 1\nR 2\nRX 3\n"
TPP_READ = ("MX 0\nMY 1\nM 2\nMX 3\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\n"
            "OBSERVABLE_INCLUDE(0) rec[-1]\n")


def tpp_circuit(gate):
    return (TPP_PREP + "DEPOLARIZE1(0.04) 0 1 2 3\n" + gate + "\nX_ERROR(0.03) 0 1 2 3\n" + TPP_READ)


CIRCUITS = {
    # xtim's ch_cultivation protocol (without OUTPUT_QUBITS), and the same with more noise.
    "h_cultivation": h_rounds(3, 0.001, 0.001),
    "h_cultivation_noisy": h_rounds(3, 0.03, 0.02),
    # Two CH on one target with noise between them, and the target read out after the inverse prep.
    "two_ch_readout": (H_PREP + "H 1\nH 2\nDEPOLARIZE1(0.05) 0 1\nCH 1 0\nDEPOLARIZE1(0.04) 0\nCH 2 0\n"
                       "X_ERROR(0.03) 2\nMX 1\nMX 2\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
                       "H 0\nS_DAG 0\nH 0\nT_DAG 0\nH 0\nM 0\nDETECTOR rec[-1]\n"),
    # TPP and TPP_DAG with negated factors, on the states and readout of xtim's own TPP test.
    "tpp": tpp_circuit("TPP X0*Y1*Z2"),
    "tpp_dag": tpp_circuit("TPP_DAG X0*Y1*Z2"),
    "tpp_negated": tpp_circuit("TPP !X0*Y1*Z2"),
    "tpp_dag_negated": tpp_circuit("TPP_DAG X0*!Y1*Z2"),
    # A TPP pair about X0 X1 around an SPP and its inverse, with noise between every two gates.
    "tpp_spp": ("RX 0 1\nTPP X0*X1\nDEPOLARIZE1(0.05) 0 1\nSPP Z0*Z1\nDEPOLARIZE1(0.04) 0\nSPP_DAG Z0*Z1\n"
                "Z_ERROR(0.03) 1\nTPP_DAG X0*X1\nMX 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"),
    # A negated SPP between a TPP and its inverse about Y0 Z1.
    "spp_negated": ("RY 0\nR 1\nTPP Y0*Z1\nX_ERROR(0.05) 0 1\nSPP !X0*X1\nZ_ERROR(0.04) 0 1\nSPP_DAG !X0*X1\n"
                    "TPP_DAG Y0*Z1\nMY 0\nM 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"),
}


def instructions(text):
    """The instruction lines of a Stim text, without comments, blank lines and OUTPUT_QUBITS."""
    out = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("OUTPUT_QUBITS"):
            out.append(" ".join(line.split()))
    return out


def line_probabilities(xdem):
    probs = []
    for line in xdem.splitlines():
        if line.startswith("error("):
            probs.append(float(line[len("error("):line.index(")")]))
    return probs


def span(coins, width):
    """Every vector of the GF(2) span of the rows of coins (bool array), each of the given width."""
    rows = [np.asarray(r, dtype=bool) for r in coins]
    points = {tuple([False] * width)}
    for r in rows:
        points |= {tuple(np.logical_xor(p, r)) for p in points}
    return points


def to_int(bits):
    return sum(1 << i for i, b in enumerate(bits) if b)


def xdem_law(xdem):
    sampler = xtim.XdemSampler(xdem)
    probs = line_probabilities(xdem)
    if len(probs) != sampler.num_lines:
        raise RuntimeError("could not read the line probabilities")
    if len(probs) > 18:
        raise RuntimeError(f"{len(probs)} lines is too many to enumerate")
    law = {}
    for subset in itertools.product((0, 1), repeat=len(probs)):
        weight = math.prod(p if s else 1.0 - p for s, p in zip(subset, probs))
        if weight == 0.0:
            continue
        result = sampler.law([i for i, s in enumerate(subset) if s])
        offset = np.asarray(result.offset, dtype=bool)
        coins = np.asarray(result.coins, dtype=bool).reshape(-1, len(offset))
        points = span(coins, len(offset))
        for v in points:
            key = to_int(np.logical_xor(offset, v))
            law[key] = law.get(key, 0.0) + weight / len(points)
    return law, sampler.num_detectors, sampler.num_observables


def counts(text, n_bits):
    sampler = xtim.compile_twirl_sampler(text, selfcheck=0)
    dets, obs = sampler.sample(SHOTS, seed=SEED)[:2]
    d = np.unpackbits(np.asarray(dets, dtype=np.uint8), axis=1, bitorder="little")[:, :sampler.num_detectors]
    o = np.unpackbits(np.asarray(obs, dtype=np.uint8), axis=1, bitorder="little")[:, :sampler.num_observables]
    bits = np.concatenate((d, o), axis=1).astype(np.int64)
    keys = bits @ (1 << np.arange(bits.shape[1], dtype=np.int64))
    values, numbers = np.unique(keys, return_counts=True)
    return [[int(v), int(c)] for v, c in zip(values, numbers)]


def main():
    example = xtim.example_path("ch_cultivation")
    with open(example) as handle:
        if instructions(handle.read()) != instructions(CIRCUITS["h_cultivation"]):
            raise RuntimeError("h_cultivation is not xtim's ch_cultivation example")
    oracle = None
    if os.environ.get("XTIM_TESTS"):
        sys.path.insert(0, os.environ["XTIM_TESTS"])
        from _exact_law import xtim_exact_law as oracle
    data = {"xtim": f"{xtim.__version__} {xtim.ENGINE_VERSION}", "shots": SHOTS, "seed": SEED, "circuits": {}}
    for name, text in CIRCUITS.items():
        xdem = xtim.Circuit(text).detector_error_model_text(format="xdem")
        law, n_det, n_obs = xdem_law(xdem)
        if abs(sum(law.values()) - 1.0) > 1e-12:
            raise RuntimeError(f"{name}: the law does not sum to 1")
        if oracle is not None:
            exact = oracle(text)
            exact = exact[0] if isinstance(exact, tuple) else exact
            for key in set(law) | set(exact):
                if abs(law.get(key, 0.0) - exact.get(key, 0.0)) > 1e-12:
                    raise RuntimeError(f"{name}: the xdem law and xtim's exact oracle differ at {key}")
        entry = {"text": text, "num_detectors": n_det, "num_observables": n_obs, "xdem": xdem,
                 "law": sorted([k, v] for k, v in law.items() if v > 0.0)}
        if name in SAMPLED:
            entry["counts"] = counts(text, n_det + n_obs)
        data["circuits"][name] = entry
        print(name, len(entry["law"]), "outcomes", "checked against the exact oracle" if oracle else "")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch_tpp.json")
    with open(path, "w") as handle:
        json.dump(data, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()

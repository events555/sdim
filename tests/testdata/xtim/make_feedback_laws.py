"""
Makes feedback_laws.json: the exact joint law of the detectors of small noisy qubit circuits whose Pauli
feedback (`CX rec[-k] q`, `CZ rec[-k] q`) reaches T gates, as xtim computes it, with the method of
make_gate_laws.py (the sum of `XdemSampler.law` over every subset of the lines of xtim's xdem).
tests/test_magic_feedback.py compares these laws with sdim.magic's at q = 2 (section 18 of
sdim/tableau/MAGIC.md). Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_feedback_laws.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from make_gate_laws import LAW  # noqa: E402

from tests._xtim import run_xtim, xtim_version  # noqa: E402

CIRCUITS = {
    # A reset by feedback, whose X reaches a T gate, then H and a CZ feedback from qubit 1: qubit 0 ends in
    # Z^m1 |+>, so MX 0 reads the record of qubit 1.
    "active_reset": ("R 0 1\nH 0 1\nM 0\nCX rec[-1] 0\nDEPOLARIZE1(0.05) 0\nT 0\nH 0\nX_ERROR(0.03) 1\nM 1\n"
                     "CZ rec[-1] 0\nZ_ERROR(0.04) 0\nMX 0\nDETECTOR rec[-1] rec[-2]\n"),
    # T|+> on qubit 0 teleported to qubit 2 with X and Z feedback, which reaches a T_DAG.
    "teleport": ("R 0 1 2\nH 0\nT 0\nH 1\nCX 1 2\nCX 0 1\nH 0\nX_ERROR(0.03) 0\nM 0 1\nCX rec[-1] 2\n"
                 "DEPOLARIZE1(0.05) 2\nCZ rec[-2] 2\nZ_ERROR(0.04) 2\nT_DAG 2\nMX 2\nDETECTOR rec[-1]\n"),
}


def main():
    out = {"xtim": xtim_version(), "circuits": {}}
    for name, text in CIRCUITS.items():
        result = run_xtim(LAW, text=text)
        out["circuits"][name] = {"stim": text, "law": result["law"], "lines": result["lines"]}
        print(name, result["lines"], "lines", len(result["law"]), "outcomes")
    path = pathlib.Path(__file__).with_name("feedback_laws.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

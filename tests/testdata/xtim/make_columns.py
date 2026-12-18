"""
Makes columns.json: what xtim computes for the circuits of tests/test_magic_columns_xtim.py.

Run from the repository root with xtim's environment named, as tests/_xtim.py describes:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \
        python tests/testdata/xtim/make_columns.py

For each circuit (Stim text with DECISION and PAULI_EXPECTATION lines) it stores xtim's record classes,
the frequencies of the joint decision values over SHOTS shots of `compile_twirl_sampler`, and the text
of `Circuit.detector_error_model_text()` with its expectation columns.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tests._xtim import run_xtim, xtim_version  # noqa: E402

SHOTS = 200_000

CIRCUITS = {
    "coin": "R 0\nH 0\nM 0\nDECISION(0) rec[-1]\n",
    "coin_and_copy": "R 0 1\nH 0\nCX 0 1\nM 0 1\nDECISION(0) rec[-2]\nDECISION(1) rec[-1]\n",
    "coin_reads_axis": ("R 0 1 2\nH 0\nCX 0 1\nT 0\nX_ERROR(0.2) 0\nH 2\nCZ 2 0\nT_DAG 0\nMX 2\n"
                        "DECISION(0) rec[-1]\nCX 0 1\nM 1\nDETECTOR rec[-1]\n"),
    "noisy_coins": ("R 0 1 2\nH 0\nCX 0 1\nDEPOLARIZE1(0.1) 0 1\nM 0\nDECISION(0) rec[-1]\nH 2\nM 2\n"
                    "DECISION(1) rec[-1]\nM 1\nDETECTOR rec[-1] rec[-3]\n"),
    "born": "R 0\nH 0\nT 0\nH 0\nM 0\nDECISION(0) rec[-1]\n",
    "expectations": ("R 0 1\nH 0\nCX 0 1\nX_ERROR(0.1) 0\nZ_ERROR(0.2) 1\nM 1\n"
                     "PAULI_EXPECTATION(0) Z0 rec[-1]\nPAULI_EXPECTATION(1) X0\n"),
}


def main():
    out = {"xtim": xtim_version(), "shots": SHOTS, "circuits": {}}
    for name, text in CIRCUITS.items():
        out["circuits"][name] = run_xtim("""
            text = _args['text']
            c = xtim.Circuit(text)
            res = {'text': text, 'dem': c.detector_error_model_text()}
            s = xtim.compile_twirl_sampler(text, selfcheck=0)
            res['classes'] = s.record_report()['classes']
            if s.num_decisions:
                b = s.sample(_args['shots'], seed=1)
                d = np.unpackbits(np.asarray(b.decisions, dtype=np.uint8), axis=1, bitorder='little')
                d = d[:, :s.num_decisions]
                keys, counts = np.unique(d, axis=0, return_counts=True)
                res['decision_counts'] = {''.join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)}
            _out(res)
        """, text=text, shots=SHOTS)
    path = Path(__file__).with_name("columns.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

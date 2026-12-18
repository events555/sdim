"""
Makes correction_export.json: xtim's export of the "optimal" correction (`XdemSampler.correction`), per shot,
for the phase of the corrected readout at q = 2 (section 20.4 of MAGIC.md).

For each xdem file of tests/testdata/xtim/xdem/ named in FILES, `XdemSampler` reads the file and draws 1000
shots with their fired lines (seed 7). The file holds, per shot, the detectors, the fired lines and xtim's
export of "optimal" for the genie hypothesis (the fired lines): per observable the axes S_k, the bit y of its
S gate, its frame bit and whether it is lossy.

For each Stim circuit in CIRCUITS, a qubit prepared in |+>, one X fault between two T gates and a readout in
X, the file holds xtim's xdem text of the circuit and the export for the first of 40 single shots (seeds 0 to
39) in which the fault fires. The test reads the same Stim text into sdim and compares the two exports with
the output state.

Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_correction_export.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests._xtim import run_xtim, xtim_version  # noqa: E402

FILES = ["toy2obs", "rm15rep", "ex422_obs"]
CIRCUITS = {
    "T_X_T_DAG": "RX 0\nT 0\nX_ERROR(0.3) 0\nT_DAG 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "T_DAG_X_T": "RX 0\nT_DAG 0\nX_ERROR(0.3) 0\nT 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
}
SHOTS = 1000
SEED = 7

EXPORT = """
text, shots, seed = _args['text'], _args['shots'], _args['seed']
s = xtim.XdemSampler(text)
O = s.num_observables
def export(seed, shots):
    dets, status = s.sample(shots, seed=seed, fired=True)
    ptr, ids = status.fired
    fired = [sorted(int(v) for v in ids[ptr[k]:ptr[k + 1]]) for k in range(len(dets))]
    c = s.correction(status, lines=status.fired, correction='optimal')
    off, axes = c.axes
    un = np.unpackbits(np.asarray(dets, dtype=np.uint8), axis=1, bitorder='little')[:, :s.num_detectors]
    return {'dets': un.astype(int).tolist(), 'fired': fired,
            'axes': [[sorted(int(a) for a in axes[off[k * O + o]:off[k * O + o + 1]]) for o in range(O)]
                     for k in range(len(dets))],
            'y': np.asarray(c.y).astype(int).tolist(), 'frame': np.asarray(c.frame).astype(int).tolist(),
            'lossy': np.asarray(c.lossy).astype(int).tolist()}
if seed is None:
    out = None
    for seed in range(40):
        one = export(seed, 1)
        if one['fired'][0]:
            out = {'seed': seed, **{k: v[0] for k, v in one.items()}}
            break
else:
    out = export(seed, shots)
_out(out)
"""

TEXT = """
_out(xtim.Circuit(_args['circuit']).detector_error_model_text(format='xdem'))
"""


def main() -> None:
    folder = pathlib.Path(__file__).with_name("xdem")
    out = {"xtim": xtim_version(), "shots": SHOTS, "seed": SEED, "files": {}, "circuits": {}}
    for name in FILES:
        text = (folder / f"{name}.xdem").read_text()
        out["files"][name] = run_xtim(EXPORT, text=text, shots=SHOTS, seed=SEED)
    for name, circuit in CIRCUITS.items():
        text = run_xtim(TEXT, circuit=circuit)
        out["circuits"][name] = {"stim": circuit, "xdem": text,
                                 "shot": run_xtim(EXPORT, text=text, shots=1, seed=None)}
    path = pathlib.Path(__file__).with_name("correction_export.json")
    path.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

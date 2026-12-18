"""
Makes lossy_scores.json: xtim's per-shot scores of the three corrections on a small qubit circuit whose
"optimal" correction has lossy readouts. tests/test_magic_corrections_xtim.py scores the same shots with
sdim and compares them shot by shot.

The circuit is `measure_reuse(3, 35)` of tests/_magic_circuits.py read at q = 2, with its last
detector as the observable and DEPOLARIZE1(0.01) after every op (tests/test_magic_operator.py,
`with_observable`), written as Stim text by `sdim.stim_io.to_stim`. Under the genie about 3 % of its
shots have a lossy readout. xtim samples 2000 shots with their fired lines. The hypothesis of a shot is
the genie (its fired lines), or the genie with one random line added (30 %) or one dropped (20 %).
For each shot the file holds the detectors, the observables, the fired lines, the hypothesis, and
xtim's score under "none", "r2b" and "optimal" for the genie and for the hypothesis. The provenance of
each line (its first fault: qubits, Pauli and the Stim line of the noise channel) maps it to sdim's
rows.

Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_lossy_scores.py
"""
import dataclasses
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sdim.stim_io import to_stim  # noqa: E402
from tests import _magic_circuits as circuits  # noqa: E402
from tests._xtim import run_xtim, xtim_version  # noqa: E402
from tests.test_magic_operator import with_observable  # noqa: E402

SHOTS = 2000
SEED = 7

SCORES = """
import re
text, shots, seed = _args['text'], _args['shots'], _args['seed']
x = xtim.Circuit(text).detector_error_model_text(format='xdem', provenance=True)
prov = {}
for line in x.splitlines():
    m = re.match(r'# provenance line (\\d+): (.*)', line)
    if m:
        loc = m.group(2).split(' | ')[0]
        mm = re.match(r'(\\S+) ([\\d,]+) (\\S+) @(\\d+)#(\\d+) p=', loc)
        prov[int(m.group(1))] = [[int(v) for v in mm.group(2).split(',')], mm.group(3), int(mm.group(4))]
s = xtim.XdemSampler(x)
dets, status = s.sample(shots, seed=seed, fired=True)
ptr, ids = status.fired
fired = [sorted(int(v) for v in ids[ptr[k]:ptr[k + 1]]) for k in range(len(dets))]
rng = np.random.default_rng(seed)
hyps = []
for k in range(len(dets)):
    h = set(fired[k])
    r = rng.random()
    if r < 0.3:
        h ^= {int(rng.integers(s.num_lines))}
    elif r < 0.5 and h:
        h.discard(sorted(h)[int(rng.integers(len(h)))])
    hyps.append(sorted(h))
un = lambda a, n: np.unpackbits(np.asarray(a, dtype=np.uint8), axis=1, bitorder='little')[:, :n].astype(int).tolist()
out = {'dets': un(dets, s.num_detectors), 'obs': un(status.obs, s.num_observables), 'fired': fired, 'hyps': hyps,
       'prov': {str(k): v for k, v in prov.items()}, 'r2b': list(s.r2b_available), 'scores': {}, 'lossy': {},
       'invisible_residues': int(s.invisible_residues)}
for corr in ('none', 'r2b', 'optimal'):
    for name, L in (('genie', fired), ('hyp', hyps)):
        before = s.counters()['lines_lossy']
        out['scores'][corr + '/' + name] = np.asarray(s.score(status, lines=L, correction=corr), dtype=float).tolist()
        out['lossy'][corr + '/' + name] = int(s.counters()['lines_lossy'] - before)
_out(out)
"""


def circuit_text() -> str:
    circuit = with_observable(dataclasses.replace(circuits.measure_reuse(3, 35), d=2))
    return to_stim(circuit)


def main() -> None:
    text = circuit_text()
    out = {"xtim": xtim_version(), "shots": SHOTS, "seed": SEED, "text": text,
           **run_xtim(SCORES, text=text, shots=SHOTS, seed=SEED)}
    path = pathlib.Path(__file__).with_name("lossy_scores.json")
    path.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

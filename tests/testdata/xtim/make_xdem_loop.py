"""
Makes xdem_loop.json: xtim's decoder loop on stored xdem files, per shot, for the operator model that sdim
reads from an xdem file (`sdim.magic.operator_model(read_xdem(text))`, section 20.6 of MAGIC.md).

For each file of tests/testdata/xtim/xdem/ named below, `XdemSampler` reads the file and draws 1000 shots
with their fired lines (seed 7). The hypothesis of a shot is the genie (its fired lines), or the genie with
one random line added (30 %) or one dropped (20 %). The file holds xtim's `r2b_available`, `num_gauge`,
`num_hidden` and `invisible_residues`, and per shot the detectors, the observables, the fired lines, the
hypothesis, the status (the basis of the space C of observable values left open given the detectors, as
an index into a table of bases), xtim's score under "none", "r2b" and "optimal" for the genie and for the
hypothesis, and the counters of each of these six calls. For a file whose circuit (the `.stim` file next
to it) xtim writes with the same lines, the provenance of each line (its first fault) is stored too, so
that the test can score the same shots on sdim's operator model of the circuit.

Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_xdem_loop.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests._xtim import run_xtim, xtim_version  # noqa: E402

FILES = ["toy2obs", "rm15rep", "ex422_obs", "ch_cultivation", "tdag_cycle", "miniature_oracle"]
SHOTS = 1000
SEED = 7

LOOP = """
import re
text, circuit, shots, seed = _args['text'], _args['circuit'], _args['shots'], _args['seed']
s = xtim.XdemSampler(text)
prov = None
try:
    x = xtim.Circuit(circuit).detector_error_model_text(format='xdem', provenance=True)
except Exception:
    x = None
strip = lambda t: [l for l in t.splitlines() if l and not l.startswith('#')]
if x is not None and strip(x) == strip(text):
    prov = {}
    for line in x.splitlines():
        m = re.match(r'# provenance line (\\d+): (.*)', line)
        if m:
            loc = m.group(2).split(' | ')[0]
            mm = re.match(r'(\\S+) ([\\d,]+) (\\S+) @(\\d+)#(\\d+) p=', loc)
            prov[str(int(m.group(1)))] = [[int(v) for v in mm.group(2).split(',')], mm.group(3), int(mm.group(4))]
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
cspaces = [np.asarray(b, dtype=int).tolist() for b in status.cspaces]
out = {'r2b': list(s.r2b_available), 'num_gauge': int(s.num_gauge), 'num_hidden': int(s.num_hidden),
       'invisible_residues': int(s.invisible_residues), 'dets': un(dets, s.num_detectors),
       'obs': un(status.obs, s.num_observables), 'fired': fired, 'hyps': hyps,
       'cspace': np.asarray(status.cspace).astype(int).tolist(), 'cspaces': cspaces, 'prov': prov,
       'scores': {}, 'counters': {}}
keys = ('lines_applied', 'lines_withheld', 'lines_coin_after', 'lines_lossy', 'lines_outside')
for corr in ('none', 'r2b', 'optimal'):
    if corr == 'r2b' and not s.r2b_available[0]:
        continue
    for name, L in (('genie', fired), ('hyp', hyps)):
        before = s.counters()
        out['scores'][corr + '/' + name] = np.asarray(s.score(status, lines=L, correction=corr), dtype=float).tolist()
        after = s.counters()
        out['counters'][corr + '/' + name] = {k: int(after[k] - before[k]) for k in keys}
_out(out)
"""


def main() -> None:
    folder = pathlib.Path(__file__).with_name("xdem")
    out = {"xtim": xtim_version(), "shots": SHOTS, "seed": SEED, "files": {}}
    for name in FILES:
        text = (folder / f"{name}.xdem").read_text()
        circuit = (folder / f"{name}.stim").read_text()
        out["files"][name] = run_xtim(LOOP, text=text, circuit=circuit, shots=SHOTS, seed=SEED)
    path = pathlib.Path(__file__).with_name("xdem_loop.json")
    path.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

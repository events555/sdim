"""
Makes tests/testdata/xtim/qubit_samples.json: counts of xtim's samples on q = 2 circuits.

Run with xtim installed in its own environment:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python python tests/testdata/xtim/make_qubit_samples.py

For each circuit (Stim text, one sdim instruction per line) and each of xtim's two samplers
(`compile_twirl_sampler` and `XdemSampler` on xtim's xdem export), the file holds the number of shots, the
number of shots in which each target (detectors, then observables) is 1, and the number in which each pair
of targets has odd parity. `tests/test_magic_qubit_xtim.py` compares sdim's samples with these counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sdim.stim_io import from_stim, to_stim  # noqa: E402
from tests import _magic_circuits as mc  # noqa: E402
from tests._xtim import run_xtim, xtim_version  # noqa: E402
from tests.test_magic_model import noisy  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from make_qubit_laws import ccz_twice, with_observable  # noqa: E402

OUT = Path(__file__).with_name("qubit_samples.json")
SHOTS = 1_000_000


def circuits() -> list:
    circuit, _ = noisy(mc.magic_protocol(2), everywhere=True)
    out = [("magic_protocol", with_observable(to_stim(circuit)))]
    out.append(("ccz_twice", to_stim(from_stim(ccz_twice()))))
    text = run_xtim("_out(xtim.load_example('cultivation_d3_faithful').text)")
    out.append(("cultivation_d3_faithful", to_stim(from_stim(text))))
    return out


def counts(text: str, sampler: str, seed: int) -> dict:
    return run_xtim("""
        text, shots, seed = _args['text'], _args['shots'], _args['seed']
        if _args['sampler'] == 'twirl':
            s = xtim.compile_twirl_sampler(text, selfcheck=0)
            dets, obs = s.sample(shots, seed=seed)[:2]
        else:
            s = xtim.XdemSampler(xtim.Circuit(text).detector_error_model_text(format='xdem'))
            dets, obs = s.sample(shots, seed=seed, status=False)[:2]
        nd, no = s.num_detectors, s.num_observables
        un = lambda a, n: np.unpackbits(np.asarray(a, dtype=np.uint8), axis=1, bitorder='little')[:, :n]
        x = np.concatenate([un(dets, nd), un(obs, no)], axis=1).astype(np.int64)
        ones = x.sum(axis=0)
        pairs = (x.T @ x)
        odd = ones[:, None] + ones[None, :] - 2 * pairs
        iu = np.triu_indices(x.shape[1], 1)
        _out({'shots': shots, 'ones': ones.tolist(), 'odd_pairs': odd[iu].tolist()})
    """, text=text, shots=SHOTS, seed=seed, sampler=sampler)


def main():
    data = {"xtim": xtim_version(), "circuits": []}
    for name, text in circuits():
        entry = {"name": name, "text": text}
        for k, sampler in enumerate(("twirl", "xdem")):
            entry[sampler] = counts(text, sampler, 100 + k)
        data["circuits"].append(entry)
        print(name, entry["twirl"]["ones"][:5], entry["xdem"]["ones"][:5])
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()

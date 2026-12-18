"""
Makes corrections.json: xtim's infidelities of the zero decoder and of the genie under each Clifford
correction ("none", "r2b", "optimal") for small noisy qubit circuits with T gates.
tests/test_magic_corrections_xtim.py compares them with sdim.magic.MagicLoop at q = 2.

For each circuit xtim writes its extended detector error model (format "xdem") and samples it with
`XdemSampler`. The zero decoder is `infidelity(shots, None)`, with and without post-selection on
every detector. The genie's hypothesis is the lines that fired in each shot, scored with
`score(status, lines=status.fired, correction=rule)`. Each value is stored with its standard error, and
the counters of each genie score (shots where the r2b Pauli is applied or withheld, where an
observable stays open, lossy shots) with it.

Run with the environment of tests/_xtim.py set:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python tests/testdata/xtim/make_corrections.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests._xtim import run_xtim, xtim_version  # noqa: E402


def check(rounds: int, p: float, late: bool = False) -> str:
    """
    A Bell pair on qubits 0 and 1 between T and T_DAG layers, whose X0 X1 is checked `rounds` times
    by ancilla 2 and read at the end. Noise comes before each check. With `late`, noise also
    follows the last check, between it and the last T layer.
    """
    lines = ["R 0 1", "RX 2", "H 0", "CX 0 1"]
    for r in range(rounds):
        lines += ["T 0 1", f"DEPOLARIZE1({p}) 0 1", "T_DAG 0 1", "CX 2 0 2 1", f"Z_ERROR({p}) 2", "MX 2",
                  "DETECTOR rec[-1]" if r == 0 else "DETECTOR rec[-1] rec[-2]"]
        if r + 1 < rounds:
            lines.append("RX 2")
    if late:
        lines.append(f"DEPOLARIZE1({p}) 0 1")
    lines += ["T 0 1", "T_DAG 0 1", "MX 0 1", "OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]"]
    return "\n".join(lines) + "\n"


def protocol(p: float, late: bool = False) -> str:
    """
    The magic state protocol of tests/_magic_circuits.py at q = 2: qubits 0 and 1 hold (T x T) of a
    Bell pair, ancilla 2 measures (T X T_DAG) x (T X T_DAG) and ancilla 3 measures Z0 Z1, and the
    observable is X0 X1 after the ideal T_DAG layer. Every qubit gets DEPOLARIZE1(p) after each
    instruction up to the measurement of ancilla 3, the last detector record. With `late`, also after
    that measurement.
    """
    ops = ["H 0", "CX 0 1", "H 2", "T 0 1", "T_DAG 0 1", "CX 2 0 2 1", "MX 2", "T 0 1", "CX 0 3 1 3", "M 3"]
    lines = []
    for op in ops:
        lines += [op, f"DEPOLARIZE1({p}) 0 1 2 3"]
    if not late:
        lines.pop()
    lines += ["T_DAG 0 1", "MX 0 1", "DETECTOR rec[-4]", "DETECTOR rec[-3]", "OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]"]
    return "\n".join(lines) + "\n"


CIRCUITS = {
    "check": check(1, 0.03),
    "check_late": check(1, 0.03, late=True),
    "rounds": check(3, 0.02),
    "protocol": protocol(0.01),
    "protocol_late": protocol(0.01, late=True),
}
SHOTS = 4_000_000
SEED = 7

RUN = """
text = _args['text']
shots, seed = _args['shots'], _args['seed']
xdem = xtim.Circuit(text).detector_error_model_text(format='xdem')
s = xtim.XdemSampler(xdem)

def mean_se(p):
    p = np.asarray(p, dtype=float)
    return [float(p.mean()), float(p.std(ddof=1) / math.sqrt(len(p)))]

zero = s.infidelity(shots, None, seed=seed)
kept = s.infidelity(shots, None, seed=seed, postselect=np.ones(s.num_detectors, dtype=bool))
dets, status = s.sample(shots, seed=seed, fired=True)
available = bool(s.r2b_available[0])
genie, counters = {}, {}
for rule in ('none', 'r2b', 'optimal'):
    if rule == 'r2b' and not available:
        continue
    before = s.counters()
    genie[rule] = mean_se(s.score(status, lines=status.fired, correction=rule))
    after = s.counters()
    counters[rule] = {k: int(after[k] - before[k]) for k in ('lines_shots', 'lines_applied', 'lines_withheld',
                                                              'lines_coin_after', 'lines_lossy')}
_out({'r2b_available': available, 'invisible_residues': int(s.invisible_residues), 'zero': [zero.mean, zero.stderr],
      'zero_postselected': [kept.mean, kept.stderr, int(kept.accepted)], 'genie': genie,
      'genie_counters': counters})
"""


def main() -> None:
    out = {"xtim": xtim_version(), "shots": SHOTS, "seed": SEED, "circuits": {}}
    for name, text in CIRCUITS.items():
        out["circuits"][name] = {"text": text, **run_xtim(RUN, text=text, shots=SHOTS, seed=SEED)}
    path = pathlib.Path(__file__).with_name("corrections.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

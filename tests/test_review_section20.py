"""
Review tests for section 20 of `sdim/tableau/MAGIC.md` (the Clifford corrections and the decoder in the loop).

1. `test_q2_scores_match_xtim_shot_by_shot`: at q = 2, the three rules scored per shot against xtim 4.4.0.
   xtim samples the shots with their fired lines, and each xtim line is mapped back to sdim's rows
   through xtim's provenance comments. The hypothesis is the genie, or the genie with one line added
   or dropped. It needs xtim (`SDIM_XTIM_PYTHON`, see tests/_xtim.py) and sdim.magic at q = 2
   (magic-parity); otherwise it skips. On the magic protocol "r2b" differs from xtim on shots whose
   hypothesis names a Y or X right after an H: sdim drops that X part (a stabilizer of |+>), xtim
   keeps it as a line with late shifts and builds K from them.
2. `test_optimal_reads_the_hidden_qudits`: the "optimal" correction measured on the statevector of the
   circuit in normal form, with the constant phase fitted once per hypothesis on the hypothesis itself
   and then checked on other fault sets. It passes on parity-corrections and fails if the hidden-qudit
   columns of Gamma are dropped (the branch's own tests pass with them dropped).
"""
from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from sdim import _magic_correct as mc
from sdim import magic

from . import _magic_circuits as circuits
from . import _magic_reference as reference
from ._xtim import run_xtim
from .test_magic_decoder_loop import _projector
from .test_magic_operator import law_points, with_observable

PROTOCOL = """H 0
DEPOLARIZE1(0.02) 0
CX 0 1
DEPOLARIZE1(0.02) 0 1
H 2
DEPOLARIZE1(0.02) 2
T 0 1
DEPOLARIZE1(0.02) 0 1
T_DAG 0 1
DEPOLARIZE1(0.02) 0 1
CX 2 0
DEPOLARIZE1(0.02) 2 0
CX 2 1
DEPOLARIZE1(0.02) 2 1
MX 2
T 0 1
DEPOLARIZE1(0.02) 0 1
CX 0 3
DEPOLARIZE1(0.02) 0 3
CX 1 3
DEPOLARIZE1(0.02) 1 3
M 3
T_DAG 0 1
MX 0 1
DETECTOR rec[-4]
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
"""

_XTIM_SIDE = """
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
       'prov': {str(k): v for k, v in prov.items()}, 'r2b': list(s.r2b_available), 'scores': {}}
for corr in ('none', 'r2b', 'optimal'):
    for name, L in (('genie', fired), ('hyp', hyps)):
        out['scores'][corr + '/' + name] = np.asarray(s.score(status, lines=L, correction=corr), dtype=float).tolist()
_out(out)
"""


def test_q2_scores_match_xtim_shot_by_shot():
    from sdim import stim_io
    try:
        circuit = stim_io.from_stim(PROTOCOL)
        op = magic.operator_model(circuit, merge=False)
    except Exception as exc:  # sdim.magic at q = 2 comes with magic-parity
        pytest.skip(f"sdim.magic at q = 2 is not available here: {exc}")
    X = run_xtim(_XTIM_SIDE, text=PROTOCOL, shots=4000, seed=7)
    data = mc._Data(op)
    model = op.model
    lines = PROTOCOL.splitlines()
    span, prev = {}, 0
    for n in range(1, len(lines) + 1):
        size = len(stim_io.from_stim("\n".join(lines[:n])).operations)
        span[n] = (prev, size)
        prev = size
    rows_at = {(int(model.noise_instruction[int(model.fault_gate[r])]), int(model.fault_qudit[r]),
                int(model.fault_kind[r])): r for r in range(model.num_rows)}

    def line_rows(line):
        qubits, pauli, source = X["prov"][str(line)]
        (q,) = qubits
        a, b = span[source]
        (i,) = [j for j in range(a, b) if circuit.operations[j].name == "N1" and circuit.operations[j].qudit_index == q]
        out = {}
        for kind, char in ((0, "X"), (1, "Z")):
            if char in pauli or pauli == "Y":
                r = rows_at.get((i, q, kind))
                if r is not None:
                    out[r] = out.get(r, 0) ^ 1
        return out

    def rows_of(ids):
        total = {}
        for line in ids:
            for r, c in line_rows(line).items():
                total[r] = total.get(r, 0) ^ c
        return {r: c for r, c in total.items() if c}

    assert tuple(X["r2b"]) == tuple(op.r2b_available)
    late = set(op.late_axes)
    wrong = {}
    for k, s in enumerate(X["dets"]):
        true = mc.composite(data, rows_of(X["fired"][k]))
        assert mc.passes(data, mc.given(data, mc.law(data, true), s), X["obs"][k]) > 0
        for name, ids in (("genie", X["fired"][k]), ("hyp", X["hyps"][k])):
            hyp = mc.composite(data, rows_of(ids))
            for corr, rule in (("none", "frame"), ("r2b", "r2b"), ("optimal", "optimal")):
                key = f"{corr}/{name}"
                if abs(mc.score(data, true, s, rule, hyp, late) - X["scores"][key][k]) > 1e-12:
                    wrong.setdefault(key, []).append(k)
    assert not wrong, {key: (len(v), v[:5]) for key, v in wrong.items()}


def _physical_check(circ, n_hyp, n_true, seed):
    """(checked, wrong): the joint law of the detectors and O_L prod Q^-e on the statevector against mc.law."""
    d = circ.d
    rng = np.random.default_rng(seed)
    an = reference.analyze(circ)
    ref = reference.reference_outcome(an)
    circuit = with_observable(circ)
    op = magic.operator_model(circuit, merge=False)
    data = mc._Data(op)
    model = op.model

    def place(r):
        instr = int(model.noise_instruction[int(model.fault_gate[r])])
        return sum(1 for o in circuit.operations[:instr] if o.gate_id not in (17, 18, 19, 20, 21))

    measured = {o[1]: i for i, o in enumerate(circ.ops) if o[0] in ("M", "M_X")}
    rows = [i for i in range(model.num_rows) if place(i) <= measured[int(model.fault_qudit[i])]]
    ops = [o for o in circ.ops if o[0] not in ("M", "M_X")]
    strip = np.cumsum([0] + [o[0] not in ("M", "M_X") for o in circ.ops]).tolist()
    nd = len(an.det) - 1

    def physical(E, Op):
        faults = [(strip[place(i)], int(model.fault_qudit[i]), c * (1 - int(model.fault_kind[i])),
                   c * int(model.fault_kind[i])) for i, c in E.items()]
        psi = reference.dense_unitary(d, circ.n, ops, faults)[:, 0]
        out = {}
        for s in itertools.product(range(d), repeat=nd):
            v = psi
            for j in range(nd):
                v = _projector(an.det[j].dense(), d, (s[j] + ref[j]) % d) @ v
            for a in range(d):
                vv = _projector(Op, d, a) @ v
                p = float(np.vdot(vv, vv).real)
                if p > 1e-9:
                    out[s + (a,)] = round(p, 6)
        return out

    def model_law(E, K):
        points = law_points(d, data.n, mc.law(data, mc.composite(data, E), K))
        out = {}
        for x in points:
            key = tuple(x[:nd]) + (x[nd],)
            out[key] = out.get(key, 0) + 1 / len(points)
        return {k: round(v, 6) for k, v in out.items()}

    checked = wrong = 0
    for _ in range(n_hyp):
        H = {int(r): int(rng.integers(1, d)) for r in rng.choice(rows, size=int(rng.integers(1, 3)), replace=False)}
        corr = mc.optimal(data, mc.composite(data, H), [0] * nd)
        if corr.lossy[0] or not corr.axes[0]:
            continue
        Op = an.det[-1].dense()
        for g, y in corr.axes[0].items():
            Op = Op @ np.linalg.matrix_power(an.axes[g].dense(), (-y) % d)
        K = mc.Correction(corr.K.gamma, {})
        phys, mod = physical(H, Op), model_law(H, K)
        shift = next((t for t in range(d) if {s[:-1] + ((s[-1] + t) % d,) for s in phys} == set(mod)), None)
        if shift is None:
            wrong += 1
            continue
        for _ in range(n_true):
            E = {int(r): int(rng.integers(1, d)) for r in rng.choice(rows, size=int(rng.integers(1, 3)), replace=False)}
            moved = {s[:-1] + ((s[-1] + shift) % d,): p for s, p in physical(E, Op).items()}
            checked += 1
            wrong += moved != model_law(E, K)
    return checked, wrong


@pytest.mark.parametrize("d, name", [(3, "hidden"), (5, "hidden"), (5, "phase_axis")])
def test_optimal_reads_the_hidden_qudits(d, name):
    circ = getattr(circuits, name)(d)
    checked, wrong = _physical_check(circ, n_hyp=40, n_true=6, seed=3)
    assert checked > 40 and wrong == 0

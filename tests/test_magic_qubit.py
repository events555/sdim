"""
`sdim.magic` at q = 2 (section 19 of sdim/tableau/MAGIC.md) against the statevector oracle and the reference code.

The oracle is tests/_statevector.py with its qubit T gate. Laws are compared exactly, as point sets, and
the sampler is compared with the exact noisy law of the oracle by a chi-square test whose false-alarm
probability is below 1e-6 per test.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from sdim import magic

from . import _magic_circuits as mc
from . import _magic_qubit as mq
from . import _statevector as sv
from ._magic_reference import Circuit
from .test_magic_correction import with_observables
from .test_magic_model import fault_totals, noisy, oracle_points, points, unit_rows
from .test_magic_qubit_theory import _random_circuits

FIXED = (mc.worked_example, mc.reset_reuse, mc.hidden, mc.magic_protocol, mc.shared_gauge, mc.mid_measure)


def _circuits(seed: int, count: int) -> list:
    """Fixed circuits at q = 2 and random accepted ones (detectors chosen among the deterministic parities)."""
    out = [build(2) for build in FIXED] + [mc.measure_reuse(2, 1), mc.measure_reuse(2, 2)]
    for circ, n_det in _random_circuits(seed, count):
        if n_det:
            out.append(Circuit(2, circ.n, circ.ops, circ.detectors[:n_det], name=circ.name))
    return out


def _xor(a: dict, b: dict) -> dict:
    out = dict(a)
    for k in b:
        if k in out:
            del out[k]
        else:
            out[k] = 1
    return out


def _coset_points(law, n: int) -> set:
    base = {j for j in law.offset}
    pts = set()
    for coins in itertools.product((0, 1), repeat=len(law.basis)):
        v = set(base)
        for c, row in zip(coins, law.basis):
            if c:
                v ^= set(row)
        pts.add(tuple(1 if j in v else 0 for j in range(n)))
    return pts


def test_analysis_matches_the_reference_code():
    """Noiseless values and the acceptance of every detector, sdim against tests/_magic_qubit.py and the oracle."""
    for circ, _ in _random_circuits(13, 40):
        an = mq.analyze(circ)
        sdim_circuit = mq_to_sdim(circ)
        result = magic._analyze(sdim_circuit, True, check=False)
        random, _ = result.reference, None
        law = sv.detector_law(sdim_circuit, with_noise=False, reference="zero")
        for j in range(len(circ.detectors)):
            ok, value = mq.determinism(an, j)
            marg = law.sum(axis=tuple(i for i in range(law.ndim) if i != j))
            assert ok == (marg.max() > 1 - 1e-9)
            if ok:
                assert int(np.argmax(marg)) == value == int(random[j])
        try:
            magic.analyze(sdim_circuit)
            accepted = True
        except magic.MagicCircuitError as error:
            accepted = False
            assert error.code == "NONDETERMINISTIC_DETECTOR"
        assert accepted == (mq.reference(an) is not None)


def mq_to_sdim(circ):
    from ._magic_reference import to_sdim
    return to_sdim(circ)


@pytest.mark.parametrize("chains", (True, False))
def test_unit_faults_and_fault_sets_have_the_statevector_law(chains):
    """Every unit fault and random sets of 2 and 3 Paulis after noise gates, against the oracle."""
    rng = np.random.default_rng(5)
    coins = 0
    for circ in _circuits(31, 12):
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        if not chains:
            an = magic._analyze(circuit, True, chains=False)
            assert an.reference.tolist() == model.analysis.reference.tolist()
        rows = unit_rows(model)
        an = model.analysis
        gates = range(len(model.noise_code))
        singles = [[(g, ((int(model.noise_qudits[g, 0]), a, b),))] for g in gates for a, b in ((1, 0), (0, 1), (1, 1))]
        sets = singles + [[singles[i][0] for i in rng.choice(len(singles), size=k, replace=False)]
                          for k in (2, 3) for _ in range(8)]
        for faults in sets:
            F, T = {}, {}
            for gate, pauli in faults:
                f, t = fault_totals(model, rows, gate, pauli)
                F, T = _xor(F, f), _xor(T, t)
            law = an.law(F, T)
            expect = oracle_points(circuit, model, faults)
            assert points(model, law) == expect, (circ.name, faults)
            coins += len(expect) > 1
    assert coins >= 20


def test_sampler_shot_is_uniform_on_the_law():
    """The per-shot code of the sampler (`MagicSampler._shot`) over every coin value is the law of the faults."""
    rng = np.random.default_rng(3)
    odd_solves = 0
    for circ in _circuits(41, 10):
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit)
        sampler = magic.compile_sampler(model, seed=1)
        n = model.analysis.num_targets
        for _ in range(25):
            faults = []
            for m in rng.choice(model.num_mechanisms, size=min(3, model.num_mechanisms), replace=False):
                coefs = [int(c) for c in rng.integers(0, 2, size=len(model.rows(int(m))))]
                if any(coefs):
                    faults.append((int(m), coefs))
            law = model.law(faults)
            _, columns = sampler._shot(faults)
            seen = set()
            for values in itertools.product((0, 1), repeat=len(columns)):
                x, _ = sampler._shot(faults, dict(zip(columns, values)))
                seen.add(tuple(int(v) for v in x))
            assert seen == _coset_points(law, n), (circ.name, faults)
            odd_solves += len(law.basis) > 0
    assert odd_solves > 10


def _chi_square_p(counts: dict, probs: dict, shots: int) -> float:
    """The p-value of a chi-square test of the counts against probs, outcomes of expected count < 5 pooled."""
    stat, dof, pooled_obs, pooled_exp = 0.0, -1, 0.0, 0.0
    for key in set(probs) | set(counts):
        e = probs.get(key, 0.0) * shots
        o = counts.get(key, 0)
        if e < 5:
            pooled_obs += o
            pooled_exp += e
            continue
        stat += (o - e) ** 2 / e
        dof += 1
    if pooled_exp > 0:
        stat += (pooled_obs - pooled_exp) ** 2 / max(pooled_exp, 1e-12)
        dof += 1
    if dof <= 0:
        return 1.0
    # Wilson-Hilferty approximation of the chi-square tail.
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


def _with_noise_at(circ, places, prob):
    """The sdim circuit of a test circuit with an N1 depolarizing gate after the ops at `places` (qudit, index)."""
    import sdim
    out = sdim.Circuit(circ.n, circ.d)
    for i, op in enumerate(circ.ops):
        out.add_gate(op[0], *op[1:])
        for q, at in places:
            if at == i:
                out.add_gate("N1", q, prob=prob)
    for det in circ.detectors:
        out.add_gate("DETECTOR", expr=" + ".join(f"{c % 2}*rec[{r}]" for r, c in det.items()))
    return out


@pytest.mark.parametrize("build", (mc.worked_example, mc.magic_protocol, mc.hidden, mc.shared_gauge))
def test_samples_follow_the_exact_noisy_law(build):
    """Samples of `compile_sampler` against the exact noisy law of the oracle, with six noise gates at p = 0.1."""
    circ = build(2)
    rng = np.random.default_rng(1)
    measured = {op[1] for op in circ.ops if op[0] in ("M", "M_X")}
    places = [(int(rng.integers(circ.n)), int(rng.integers(len(circ.ops) - len(measured)))) for _ in range(6)]
    circuit = _with_noise_at(circ, places, 0.1)
    law = sv.detector_law(circuit, with_noise=True)
    probs = {tuple(int(v) for v in idx): float(law[idx]) for idx in zip(*np.nonzero(law > 1e-15))}
    shots = 100_000
    det, obs = magic.compile_sampler(circuit, seed=11).sample(shots)
    rows = np.concatenate((det, obs), axis=1)
    keys, counts = np.unique(rows, axis=0, return_counts=True)
    observed = {tuple(int(v) for v in k): int(c) for k, c in zip(keys, counts)}
    assert len(probs) > 1
    assert _chi_square_p(observed, probs, shots) > 1e-6


def test_lines_hold_every_outcome_and_correction_is_the_best_prediction():
    """
    The first-order lines of every subgroup mechanism hold the law of each of its faults (section 19.9), and
    `ExactCorrector.correct` gives, per shot, the least point of the coset that the law and the syndrome
    leave, relative to the reference prediction (sections 14.2, 14.3), or flags the shot as outside.
    """
    rng = np.random.default_rng(9)
    lossy = outside = 0
    for circ in _circuits(51, 8):
        if len(circ.detectors) < 2:
            continue
        circuit, model = with_observables(circ, k=1, rng=rng)
        model = magic.model(circuit)
        an = model.analysis
        n, nd = an.num_targets, an.num_detectors
        lines = model.to_generator_lines(approximate=True)
        by_mechanism: dict = {}
        for i, m in enumerate(lines.line_mechanism):
            by_mechanism.setdefault(int(m), []).append(set(lines.mechanisms[i].generators[0]))
        for m in range(model.num_mechanisms):
            if model.table(m) is not None:
                continue
            basis = mq.rref_bits(by_mechanism.get(m, []))
            for c in itertools.product((0, 1), repeat=len(model.rows(m))):
                if any(c):
                    law = model.law([(m, list(c))])
                    for vector in [law.offset] + law.basis:
                        assert not mq.reduce_bits(set(vector), basis), (circ.name, m, c)
        corrector = magic.compile_corrector(model)
        shots = 30
        ptr, rows, coefs, hyps = [0], [], [], []
        syn = np.zeros((shots, nd), dtype=np.int64)
        p0 = rng.integers(0, 2, size=(shots, n - nd))
        for s in range(shots):
            faults = []
            for m in rng.choice(model.num_mechanisms, size=min(2, model.num_mechanisms), replace=False):
                if model.table(int(m)) is None:
                    co = [int(x) for x in rng.integers(0, 2, size=len(model.rows(int(m))))]
                    faults.append((int(m), co))
                    rows += list(model.rows(int(m)))
                    coefs += co
            ptr.append(len(rows))
            hyps.append(faults)
            law = model.law(faults)
            x = set(law.offset)
            for row in law.basis:
                if rng.random() < 0.5:
                    x ^= set(row)
            if nd and rng.random() < 0.2:
                x ^= {int(rng.integers(nd))}
            for j in x:
                if j < nd:
                    syn[s, j] = 1
        result = corrector.correct(syn, magic.Hypothesis(np.array(ptr), np.array(rows, dtype=np.int64),
                                                         np.array(coefs, dtype=np.int64)), first_order=p0)
        for s in range(shots):
            pts = [p[nd:] for p in _coset_points(model.law(hyps[s]), n) if list(p[:nd]) == syn[s].tolist()]
            if pts:
                want = min(pts, key=lambda p: tuple((a - b) % 2 for a, b in zip(p, p0[s])))
            else:
                want = tuple(p0[s])
            assert tuple(result.predictions[s].tolist()) == want, (circ.name, hyps[s])
            assert bool(result.outside[s]) == (not pts)
            lossy += len(pts) > 1
            outside += not pts
    assert lossy > 0 and outside > 0


def test_text_form_and_sampling_of_the_export():
    """The `.qxdem` text of a q = 2 model reads back to an equal object that samples the same rows."""
    for build in FIXED:
        circuit, _ = noisy(build(2), everywhere=True)
        dem = magic.to_dem(circuit)
        assert dem.dimension == 2
        back = magic.MagicDetectorErrorModel.from_text(str(dem))
        assert back == dem
        a = dem.sample(500, seed=3)
        b = back.sample(500, seed=3)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        c = magic.compile_sampler(circuit, seed=3).sample(500)
        assert all(np.array_equal(x, y) for x, y in zip(a, c))


def test_verification_rounds_stay_linear():
    """A qubit checked R times with a T_INV before and a T after each check: the chain form stays linear in R."""
    sizes = []
    for rounds in (4, 8, 16):
        ops = [("H", 0), ("T", 0)]
        dets = []
        for r in range(rounds):
            ops += [("T_INV", 0), ("H", 1), ("CNOT", 1, 0), ("M_X", 1), ("RESET", 1), ("T", 0)]
            dets.append({r: 1})
        ops += [("T_INV", 0), ("M_X", 0)]
        dets.append({rounds: 1})
        circuit, _ = noisy(Circuit(2, 2, ops, dets, name="verification"), everywhere=True)
        model = magic.model(circuit)
        sizes.append((len(model.tau_value), len(model.analysis.kappa_column)))
    assert sizes[2][0] - sizes[1][0] == 2 * (sizes[1][0] - sizes[0][0])
    assert sizes[2][1] - sizes[1][1] == 2 * (sizes[1][1] - sizes[0][1])

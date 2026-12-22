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


@pytest.mark.parametrize("width", [64, 65, 127, 128, 129, 192, 255, 256, 257, 1025, 32768, 32769])
def test_native_sweep_matches_sparse_phases_and_probes(width):
    from sdim import _backend, _magic_qubit

    native = _backend._native()
    if native is None:
        pytest.skip("requires the native sweep")
    # OUTPUT_QUBITS and DECISION have no qubit. A measurement feeds X on the other qubit.
    # The first and last targets meet again at that record, and two probes share a representative.
    args = tuple(np.array(a, dtype=np.int64) for a in (
        [1, 14, 35, 1001, 34, 14], [1, 0, -1, 1, -1, 1], [-1, 0, -1, 0, -1, -1],
        [1] * 6, [1] * 6, [-1, 0, -1, -1, -1, 1],
        [0, 2, 4], [0, width - 1, 0, width - 1], [1, 3, 1, 1],
        [0, 1, 2], [3, 3, -1], [1, 1, 0], [0, 0, 0], [1, 1, 0],
    )) + (2, width)
    with _backend._without_native():
        expected = _magic_qubit._qubit_kernel(*args)
    if width <= 256:
        sweep = native.qubit_sweep_small if width <= 64 else native.qubit_sweep_wide
        actual = sweep(*args)
    else:
        with pytest.raises(ValueError, match="sweep bounds"):
            native.qubit_sweep_wide(*args)
        actual = _magic_qubit._qubit_kernel(*args)
    assert expected[3][-1] == 2
    assert expected[-1].tolist() == [0, 0, -1]
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("n_qubits,n_axes", [(4, 30), (4, 200), (150, 200), (6, 400)])
def test_native_sweep_matches_the_probe_classes_and_checks(n_qubits, n_axes):
    """Classes that keep the latest ops of a target, and the stop at the first clash, against the numba sweep."""
    from sdim import _backend, _magic_qubit

    native = _backend._native()
    if native is None:
        pytest.skip("requires the native sweep")
    rng = np.random.default_rng(n_axes + n_qubits)
    n_ops = 5 * n_axes
    gid = rng.choice([1, 3, 5, 6, 7, 8, 9, 11, 13, 16], n_ops)
    is_t = np.zeros(n_ops, dtype=bool)
    is_t[rng.choice(n_ops, n_axes, replace=False)] = True
    gid[is_t] = 23
    qa = rng.integers(0, n_qubits, n_ops)
    qb = np.where(np.isin(gid, (9, 11, 13)), (qa + rng.integers(1, n_qubits, n_ops)) % n_qubits, -1)
    rec = np.full(n_ops, -1)
    rec[is_t] = np.arange(n_axes)
    axis_op = np.flatnonzero(is_t)
    other = rng.integers(-1, n_ops, 300)
    probe_op = np.concatenate((axis_op, other))
    probe_qubit = np.concatenate((qa[axis_op], rng.integers(0, n_qubits, 300)))
    probe_kind = np.concatenate((np.ones(n_axes), rng.integers(0, 2, 300)))
    visit = np.argsort(-probe_op, kind="stable")
    ones = np.ones(n_ops)
    seen = set()
    for stop, target, limit in ((0, 0, 1), (0, 0, 3), (n_axes, 0, 32), (n_axes, n_axes - 3, 2), (n_axes, n_axes, 1)):
        for classes in (np.zeros(len(probe_op)), rng.integers(0, 5, len(probe_op))):
            args = tuple(np.ascontiguousarray(a, dtype=np.int64) for a in (
                gid, qa, qb, ones, ones, rec, np.arange(n_axes + 1), np.arange(n_axes), np.ones(n_axes), visit,
                probe_op, probe_qubit, probe_kind, classes)) + (n_qubits, n_axes, stop, target, limit)
            expected = _magic_qubit._qubit_kernel_jit(*args)
            small = n_axes <= 256 and n_qubits <= 128
            names = ["qubit_sweep_sparse"] + (["qubit_sweep_wide"] if small else [])
            for name in names + (["qubit_sweep_small"] if small and n_axes <= 64 else []):
                actual = getattr(native, name)(*args)
                assert actual is not None
                for got, want in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(got, want)
            seen.add(int(expected[0][-1]))
    assert len(seen) > 3


@pytest.mark.parametrize("nq,width", [(2, 256), (513, 256), (2, 2201), (4096, 32768)])
def test_wide_native_sweep_deduplicates_across_all_words(monkeypatch, nq, width):
    from sdim import _backend, _magic_qubit

    if not _backend.native_available():
        pytest.skip("requires the native sweep")
    # Only the last two targets distinguish the measurements. Probe 2 is visited first.
    args = tuple(np.array(a, dtype=np.int64) for a in (
        [14, 14, 0], [0, nq - 1, -1], [-1] * 3, [1] * 3, [1] * 3, [0, 1, -1],
        [0, 3, 6], [0, 64, width - 2, 0, 64, width - 1], [1] * 6,
        [2, 0, 1, 3], [-1] * 4, [0, nq - 1, 0, nq - 1], [0] * 4, [1] * 4,
    )) + (nq, width)
    with _backend._without_native():
        expected = _magic_qubit._qubit_kernel(*args)
    monkeypatch.setattr(_magic_qubit, "_qubit_kernel_jit", lambda *a: pytest.fail("unexpected sparse sweep"))
    actual = _magic_qubit._qubit_kernel(*args)
    assert actual[-1].tolist() == [2, 1, 2, 1]
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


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



class _DiagSweep(magic._Sweep):
    """
    `sdim.magic._Sweep` in which every P, P_INV, Z and Z_INV op is the op P^a Z^b (`_DIAG`, with
    a = mul_a and b = mul_inv), with a and b drawn among the lifts of the gate: a mod 4 and b mod 2
    are what count, and S^2 = Z.
    """

    LIFTS = {7: ((1, 0), (5, 0), (1, 2), (3, 1)), 8: ((3, 0), (7, 2), (1, 1), (5, 1)),
             3: ((0, 1), (2, 0), (4, 1), (6, 2)), 4: ((0, 1), (2, 0), (4, 1), (6, 2))}
    rng = np.random.default_rng(0)

    def __init__(self, circuit, merge=False, *args, **kwargs):
        super().__init__(circuit, merge, *args, **kwargs)
        gid, a, b = self.gid.copy(), self.mul_a.copy(), self.mul_inv.copy()
        for i in np.flatnonzero(np.isin(gid, (3, 4, 7, 8))).tolist():
            lifts = self.LIFTS[int(gid[i])]
            a[i], b[i] = lifts[int(self.rng.integers(len(lifts)))]
            gid[i] = magic._DIAG
        self.gid, self.mul_a, self.mul_inv = gid, a, b


def test_diag_ops_are_the_gates_they_lift(monkeypatch):
    """
    The op P^a Z^b of the sweep at q = 2 (`_DIAG`), which a merged run of T gates leaves, against
    the gates it lifts: with every P, P_INV and Z written as P^a Z^b, the reference values and the
    law of every unit fault and of sets of faults stay those of the circuit. `phase_axis` has a
    chain target with sign 1 (section 19.4), and with it the test tells the sign of a.
    """
    rng = np.random.default_rng(7)
    checked = 0
    for circ in [mc.phase_axis(2)] + _circuits(43, 20):
        circuit, _ = noisy(circ, everywhere=True)
        if not any(op[0] in ("P", "P_INV", "Z") for op in circ.ops):
            continue
        plain = magic.model(circuit, merge=False)
        with monkeypatch.context() as patch:
            patch.setattr(magic, "_Sweep", _DiagSweep)
            model = magic.model(circuit, merge=False)
        assert model.analysis.reference.tolist() == plain.analysis.reference.tolist(), circ.name
        rows, plain_rows = unit_rows(model), unit_rows(plain)
        singles = [[(g, ((int(model.noise_qudits[g, 0]), x, z),))] for g in range(len(model.noise_code))
                   for x, z in ((1, 0), (0, 1), (1, 1))]
        sets = singles + [[singles[i][0] for i in rng.choice(len(singles), size=k, replace=False)]
                          for k in (2, 3) for _ in range(8)]
        for faults in sets:
            laws = []
            for m, r in ((model, rows), (plain, plain_rows)):
                F, T = {}, {}
                for g, pauli in faults:
                    f, t = fault_totals(m, r, g, pauli)
                    F, T = _xor(F, f), _xor(T, t)
                laws.append(points(m, m.analysis.law(F, T)))
            assert laws[0] == laws[1], (circ.name, faults)
        checked += 1
    assert checked >= 10

class _FeedbackSweep(magic._Sweep):
    """
    `sdim.magic._Sweep` in which a CNOT or CZ right after an M of its control, or between two H of
    its control right after an M_X of it, becomes the Pauli controlled by that record: X^m (op
    `_FEEDBACK_X`) or Z^m (op `_FEEDBACK_Z`) on the target. The two H then cancel. Every record
    uses slot 0, which the kernel clears at the record, so a slot is used again whenever a circuit
    has two such records.
    """

    def __init__(self, circuit, merge=False, *args, **kwargs):
        super().__init__(circuit, merge, *args, **kwargs)
        gid, qa, qb = self.gid.copy(), self.qa.copy(), self.qb.copy()
        n, hits = len(gid), 0
        for i in range(n - 1):
            if gid[i] == 14 and gid[i + 1] in (9, 11) and qa[i + 1] == qa[i]:
                at = i + 1
            elif (gid[i] == 15 and i + 3 < n and gid[i + 1] == 5 and gid[i + 2] in (9, 11) and gid[i + 3] == 5
                  and qa[i + 1] == qa[i + 2] == qa[i + 3] == qa[i]):
                at = i + 2
            else:
                continue
            assert qb[i] < 0
            gid[at] = magic._FEEDBACK_X if gid[at] == 9 else magic._FEEDBACK_Z
            qa[at], qb[at], qb[i] = qb[at], 0, 0
            hits += 1
        self.gid, self.qa, self.qb = gid, qa, qb
        _FeedbackSweep.replaced += hits

    replaced = 0


def _feedback_pairs(ops) -> list:
    """(index of the record, its qubit, its basis, index of the gate) of every pattern that `_FeedbackSweep` converts."""
    out = []
    for i, op in enumerate(ops):
        if op[0] == "M" and i + 1 < len(ops) and ops[i + 1][0] in ("CNOT", "CZ") and ops[i + 1][1] == op[1]:
            out.append((i, op[1], "M", i + 1))
        elif (op[0] == "M_X" and i + 3 < len(ops) and ops[i + 1] == ("H", op[1]) and ops[i + 3] == ("H", op[1])
              and ops[i + 2][0] in ("CNOT", "CZ") and ops[i + 2][1] == op[1]):
            out.append((i, op[1], "M_X", i + 2))
    return out


def _feedback_circuits(seed: int, count: int, patterns, length=None) -> list:
    """
    Random circuits with the record-controlled patterns `patterns`, each (basis, gate): an M of
    qubit a right before `gate` from a to b, or an M_X of a, then H a, `gate` from a to b and H a.
    The detectors are the deterministic parities. Returns (circuit, excluded, clash) for each.
    excluded holds (place, qubit, kind) of the faults that tell a pattern from its feedback form:
    an X fault on a between the M and the gate, or a Z fault on a right after the M_X and an X
    fault on a right before the gate. clash says whether two T gates have axes that do not commute
    once each record is a qubit f of its own: M a becomes CNOT a f, M_X a becomes H a, CNOT a f,
    H a, the gate comes from f, and f is measured at the end.
    """
    from .test_magic_qubit_theory import _deterministic_parities, _random_ops
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.integers(2, 4))
        drawn = int(rng.integers(5, 11))
        blocks = [[op] for op in _random_ops(rng, n, drawn if length is None else length)]
        for basis, gate in patterns:
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            at = int(rng.integers(1, len(blocks) - n + 1))
            block = [("M", a), (gate, a, b)] if basis == "M" else [("M_X", a), ("H", a), (gate, a, b), ("H", a)]
            blocks.insert(at, block)
        ops = [op for block in blocks for op in block]
        records = sum(1 for op in ops if op[0] in ("M", "M_X"))
        if records > 8:
            continue
        probe = Circuit(2, n, ops, [{r: 1} for r in range(records)], name="probe")
        if mq.analyze(probe).clashes:
            continue
        basis_rows = _deterministic_parities(mq.dense_law(probe), records)
        if not basis_rows:
            continue
        pairs = _feedback_pairs(ops)
        excluded = set()
        for i, c, kind, g in pairs:
            excluded.add((g - 1, c, "x"))
            if kind == "M_X":
                excluded.add((i, c, "z"))
        fresh = {i: n + k for k, (i, _, _, _) in enumerate(pairs)}
        gates = {g: fresh[i] for i, _, _, g in pairs}
        normal = []
        for i, op in enumerate(ops):
            if i in fresh:
                c = op[1]
                normal += [("CNOT", c, fresh[i])] if op[0] == "M" else [("H", c), ("CNOT", c, fresh[i]), ("H", c)]
            elif i in gates:
                normal.append((op[0], gates[i], op[2]))
            else:
                normal.append(op)
        normal += [("M", n + k) for k in range(len(pairs))]
        clash = bool(mq.analyze(Circuit(2, n + len(pairs), normal, [{0: 1}], name="normal")).clashes)
        out.append((Circuit(2, n, ops, [{r: 1 for r in s} for s in basis_rows], name=f"feedback({seed}, {len(out)})"),
                    excluded, clash))
    return out


@pytest.mark.parametrize("patterns, seed, count, length", [
    ((("M", "CNOT"),), 29, 12, None), ((("M", "CZ"),), 31, 12, None), ((("M", "CZ"),), 112, 2, 14),
    ((("M", "CZ"),), 121, 4, 14), ((("M", "CNOT"),), 239, 4, 16), ((("M_X", "CNOT"),), 41, 10, None),
    ((("M_X", "CZ"),), 43, 10, None), ((("M_X", "CNOT"),), 311, 4, 14), ((("M_X", "CZ"),), 407, 3, 14),
    ((("M", "CNOT"), ("M_X", "CZ")), 47, 10, None)])
def test_record_controlled_paulis_have_the_statevector_law(patterns, seed, count, length, monkeypatch):
    """
    The feedback ops of the sweep at q = 2 (`_FEEDBACK_X`, `_FEEDBACK_Z` with their record slots).
    A CNOT or CZ right after an M of its control acts as X^m or Z^m on its target, with m the
    record, and so does a CNOT or CZ between two H of its control right after an M_X of it. So the
    sweep with the feedback op in place of the gate must give the statevector law of the circuit:
    the reference values, and the law of every unit fault and of sets of faults. The faults on
    the control between the record and the gate that tell the two forms apart are left out. Such
    patterns in the random part become feedback as well. The two forms make the same states but
    not the same T axes, so the feedback form is refused exactly when its axes clash with each
    record written as a qubit. The cases of seeds 112, 121 and 239 need the phase that a slot adds
    at an M record, those of seeds 311 and 407 the phase at an M_X record, and the case with two
    patterns uses one slot for two records.
    """
    monkeypatch.setattr(magic, "_Sweep", _FeedbackSweep)
    monkeypatch.setattr(_FeedbackSweep, "replaced", 0)
    rng = np.random.default_rng(23)
    checked = shifted = 0
    for circ, excluded, clash in _feedback_circuits(seed, count, patterns, length):
        circuit, place = noisy(circ, everywhere=True)
        before = _FeedbackSweep.replaced
        if clash:
            with pytest.raises(magic.MagicCircuitError) as error:
                magic.model(circuit, merge=False)
            assert error.value.code == "NONCOMMUTING_T_GATES"
            assert _FeedbackSweep.replaced > before
            checked += 1
            continue
        model = magic.model(circuit, merge=False)
        assert _FeedbackSweep.replaced > before
        law = sv.detector_law(circuit, with_noise=False, reference="zero")
        values = [int(np.argmax(law.sum(axis=tuple(i for i in range(law.ndim) if i != j))))
                  for j in range(len(circ.detectors))]
        assert model.analysis.reference.tolist() == values, circ.name
        rows = unit_rows(model)
        an = model.analysis
        singles = [[(g, ((int(model.noise_qudits[g, 0]), x, z),))] for g in range(len(model.noise_code))
                   for x, z in ((1, 0), (0, 1), (1, 1))
                   if not (x and (place[g], int(model.noise_qudits[g, 0]), "x") in excluded)
                   and not (z and (place[g], int(model.noise_qudits[g, 0]), "z") in excluded)]
        sets = singles + [[singles[i][0] for i in rng.choice(len(singles), size=k, replace=False)]
                          for k in (2, 3) for _ in range(6)]
        for faults in sets:
            F, T = {}, {}
            for g, pauli in faults:
                f, t = fault_totals(model, rows, g, pauli)
                F, T = _xor(F, f), _xor(T, t)
            expect = oracle_points(circuit, model, faults)
            assert points(model, an.law(F, T)) == expect, (circ.name, faults)
            shifted += expect != {tuple(values)}
        checked += 1
    assert checked == count and shifted >= 10 * count


def _flips_by_one_elimination(rows) -> list:
    """
    The flips of `sdim.dem._odd_term_flips` by one elimination on all terms, with Python integers as
    bit sets: the reduced basis of the radical of L = {s : sum_(i in s) rows_i = 0}, pivots at the
    lowest term, and the pivot of each basis vector s with |s| / 2 odd.
    """
    def reduce(vectors):
        pivots, kept, zero = {}, [], []
        for v, c in vectors:
            while v:
                low = (v & -v).bit_length() - 1
                if low not in pivots:
                    pivots[low] = (v, c)
                    break
                v ^= pivots[low][0]
                c ^= pivots[low][1]
            else:
                zero.append(c)
        return zero

    null = reduce([(sum(1 << col for col in r), 1 << i) for i, r in enumerate(rows)])
    k = len(null)
    gram = [sum((bin(null[a] & null[b]).count("1") & 1) << b for b in range(k)) for a in range(k)]
    rad = []
    for c in reduce([(gram[a], 1 << a) for a in range(k)]):
        rad.append(0)
        for b in range(k):
            if c >> b & 1:
                rad[-1] ^= null[b]
    basis = {}
    for v in rad:
        for p, b in list(basis.items()):
            if v >> p & 1:
                v ^= b
        if v:
            low = (v & -v).bit_length() - 1
            for p in list(basis):
                if basis[p] >> low & 1:
                    basis[p] ^= v
            basis[low] = v
    flips = [False] * len(rows)
    for p, v in basis.items():
        flips[p] = bool((bin(v).count("1") >> 1) & 1)
    return flips


def test_odd_term_flips_by_components_are_those_of_one_elimination():
    """
    `sdim.dem._odd_term_flips` solves each component of terms that share columns alone, small ones
    in single words, and `_odd_term_flips_small` solves up to 64 terms on 64 columns in single
    words. The reduced basis of the radical is unique, so both must give the flips of one
    elimination on all terms: random terms in several components, mixed in order, with repeated
    rows, and components of more than 64 terms or more than 64 columns.
    """
    from sdim.dem import _odd_term_flips, _odd_term_flips_small
    rng = np.random.default_rng(11)
    with_flips = small = 0
    for trial in range(600):
        rows, col0 = [], 0
        for _ in range(int(rng.integers(1, 6))):
            big = rng.random() < 0.08
            size = int(rng.integers(65, 90)) if big and rng.random() < 0.5 else int(rng.integers(1, 9 if not big else 40))
            ncols = int(rng.integers(66, 90)) if big else int(rng.integers(1, 6))
            for _ in range(size):
                r = {col0 + int(c) for c in rng.integers(0, ncols, size=int(rng.integers(1, 4 if not big else 8)))}
                rows.append(sorted(r))
            col0 += ncols
        rows = [rows[i] for i in rng.permutation(len(rows))]
        if rng.random() < 0.3:
            rows += [list(r) for r in rows[:int(rng.integers(1, len(rows) + 1))]]
        kap_ptr = np.zeros(len(rows) + 1, dtype=np.int64)
        kap_ptr[1:] = np.cumsum([len(r) for r in rows])
        kap_col = np.array([c for r in rows for c in r], dtype=np.int64)
        runs = np.arange(len(rows), dtype=np.int64)
        got = _odd_term_flips(runs, len(rows), kap_ptr, kap_col).tolist()
        want = _flips_by_one_elimination(rows)
        assert got == want, trial
        done, mask = _odd_term_flips_small(runs, len(rows), kap_ptr, kap_col)
        if done:
            assert [bool(int(mask) >> i & 1) for i in range(len(rows))] == want, trial
            small += 1
        else:
            assert len(rows) > 64 or len({c for r in rows for c in r}) > 64, trial
        with_flips += any(want)
    assert with_flips > 300 and small > 300

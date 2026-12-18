"""
Tests of the Clifford corrections and the decoder in the loop (section 20 of `sdim/tableau/MAGIC.md`):
`compile_corrector(..., correction=...)`, `MagicLoop` (`compile_loop`) and `score_plain`.

References:

- the Python code of `sdim._magic_correct`, the definitions of section 20 term by term: the scores
  of `MagicLoop.score` (which reads most shots off arrays) agree with it shot by shot for random
  hypotheses under every rule;
- a dense simulation of the operator model with the correction K applied: its readout law is the
  law that the scores read, for every syndrome;
- the statevector of the circuit in normal form (q = 3): the joint law of the detectors and the
  corrected observable O_L prod_g Q_g^(-e_g) of the "optimal" rule is the model's law up to one
  constant shift of the observable per hypothesis;
- the claims of section 20: with the true hypothesis and no lossy readout every "optimal" pass is 1,
  and the "frame" rule is `ExactCorrector`.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from sdim import magic
from sdim import _magic_correct as mc
from sdim.magic import Hypothesis

from . import _magic_circuits as circuits
from . import _magic_reference as reference
from .test_magic_model import noisy
from .test_magic_operator import dense_model_law, law_points, with_observable


def random_noise_circuit(d, circ=None, seed=1):
    circ = circ or circuits.magic_protocol(d)
    return with_observable(circ, np.random.default_rng(seed))


def random_hypothesis(model, rng, shots, d, most=3):
    rows = []
    for _ in range(shots):
        k = int(rng.integers(0, most + 1))
        rows.append({int(r): int(rng.integers(1, d)) for r in rng.choice(model.num_rows, size=k, replace=False)})
    ptr = np.zeros(shots + 1, dtype=np.int64)
    np.cumsum([len(r) for r in rows], out=ptr[1:])
    return Hypothesis(ptr, np.array([r for x in rows for r in sorted(x)], dtype=np.int64),
                      np.array([x[r] for x in rows for r in sorted(x)], dtype=np.int64)), rows


def reference_score(loop, status, shot, rows, rule):
    data = loop.data()
    s = [int(v) for v in status.detectors[shot]]
    true = mc.composite(data, {int(r): int(c) for r, c in zip(
        status.faults.row[status.faults.shot_ptr[shot]:status.faults.shot_ptr[shot + 1]].tolist(),
        status.faults.coefficient[status.faults.shot_ptr[shot]:status.faults.shot_ptr[shot + 1]].tolist())})
    hyp = mc.composite(data, rows)
    return mc.score(data, true, s, rule, hyp, set(loop.late_axes))


@pytest.mark.parametrize("d", (3, 5, 7, 2147483629))
def test_scores_agree_with_the_reference_shot_by_shot(d):
    circ = circuits.magic_protocol(d if d <= 7 else 5)
    if d > 7:
        circ = dataclasses.replace(circ, d=d)
    loop = magic.compile_loop(random_noise_circuit(d, circ), seed=3)
    det, obs, status = loop.sample(300)
    rng = np.random.default_rng(d % 1000)
    hyp, rows = random_hypothesis(loop.operator_model.model, rng, len(det), d)
    for rule in ("frame", "optimal"):
        got = loop.score(status, hypothesis=hyp, correction=rule)
        want = [reference_score(loop, status, shot, rows[shot], rule) for shot in range(len(det))]
        assert np.allclose(got, want), rule
        assert set(np.unique(got).tolist()) <= {0.0} | {float(d) ** -k for k in range(4)}
    # The genie: the fired faults themselves.
    genie = loop.score(status, hypothesis=status.faults, correction="frame")
    assert np.allclose(genie, [float(d) ** -int(k) for k in status.rank])
    opt = loop.correction(status, hypothesis=status.faults, correction="optimal")
    passes = loop.score(status, hypothesis=status.faults, correction="optimal")
    no_lossy = ~opt.lossy.any(axis=1)
    assert (passes[no_lossy] == 1.0).all()


def test_frame_rule_is_the_exact_corrector():
    d = 5
    circuit = random_noise_circuit(d)
    loop = magic.compile_loop(circuit, seed=9)
    det, obs, status = loop.sample(500)
    hyp, _ = random_hypothesis(loop.operator_model.model, np.random.default_rng(2), len(det), d)
    exact = magic.compile_corrector(loop.operator_model).correct(det, hyp)
    want = loop.score(status, exact.predictions)
    assert np.array_equal(loop.score(status, hypothesis=hyp, correction="none"), want)
    assert np.array_equal(loop.score(status, hypothesis=hyp), want)
    assert np.array_equal(magic.score_plain(obs, obs), np.ones(len(obs)))


@pytest.mark.parametrize("d", (3, 5))
def test_optimal_correction_law_matches_the_dense_model(d):
    """For every syndrome a hypothesis can give, the law of [E, K] that the score reads is the dense model's."""
    rng = np.random.default_rng(d + 10)
    for circ in circuits.accepted_circuits(d)[:4]:
        op = magic.operator_model(with_observable(circ), merge=False)
        data = mc._Data(op)
        if data.n + data.r + data.m > (10 if d == 3 else 6):
            continue
        model = op.model
        rows_of: dict = {}
        for i, g in enumerate(model.fault_gate.tolist()):
            rows_of.setdefault(g, []).append(i)
        gates = sorted(rows_of)
        for _ in range(6):
            hyp_rows = {i: int(rng.integers(0, d)) for g in rng.choice(gates, size=2, replace=False).tolist()
                        for i in rows_of[g]}
            hyp = mc.composite(data, hyp_rows)
            for s in itertools.product(range(d), repeat=data.n_det):
                corr = mc.optimal(data, hyp, list(s))
                faults = [{i: int(rng.integers(0, d)) for i in rows_of[g]}
                          for g in sorted(rng.choice(gates, size=2, replace=False).tolist())]
                total: dict = {}
                for f in faults:
                    for i, c in f.items():
                        total[i] = (total.get(i, 0) + c) % d
                p = _dense_with_k(data, faults, corr.K)
                support = {tuple(int(x) for x in idx) for idx in zip(*np.nonzero(p > 1e-9))}
                assert law_points(d, data.n, mc.law(data, mc.composite(data, total), corr.K)) == support
            # With the true hypothesis and no lossy observable the corrected readout is determined.
            true_law = mc.law(data, hyp)
            for point in law_points(d, data.n, true_law):
                s = list(point[:data.n_det])
                corr = mc.optimal(data, hyp, s)
                if not any(corr.lossy):
                    g = mc.given(data, mc.law(data, hyp, corr.K), s)
                    assert mc.passes(data, g, [0] * data.n_obs) == 1.0


def _dense_with_k(data, faults, K):
    d, n, r, m = data.d, data.n, data.r, data.m
    tot = n + r + m
    inv2 = pow(2, -1, d)
    w = np.exp(2j * np.pi / d)
    grids = np.meshgrid(*[np.arange(d)] * tot, indexing="ij")
    psi = np.ones((d,) * tot, dtype=complex) / np.sqrt(d ** (n + r))
    for t in range(m):
        psi = psi * (grids[n + r + t] == 0)
    value = [(data.phase[g] + sum(y * grids[c] for c, y in data.phi[g].items())) % d for g in range(data.n_axes)]
    for rows in faults:
        comp = mc.composite(data, rows)
        ph = np.zeros((d,) * tot, dtype=np.int64)
        for g, t in comp.T.items():
            e = data.lam * data.sign[g] * t % d
            ph = ph + e * inv2 * value[g] ** 2 + e * t * inv2 * value[g]
        for j, y in comp.F.items():
            ph = ph + y * grids[j]
        psi = psi * w ** (ph % d)
        for c, y in comp.chi.items():
            psi = np.roll(psi, y, axis=c)
    ph = np.zeros((d,) * tot, dtype=np.int64)
    for a, row in K.gamma.items():
        for c, y in row.items():
            ph = ph + y * inv2 * grids[a] * grids[c]
    for j, y in K.frame.items():
        ph = ph + y * grids[j]
    psi = psi * w ** (ph % d)
    hd = reference.matrices(d)["H"].conj().T
    for j in range(n):
        psi = np.moveaxis(np.tensordot(hd, psi, axes=([1], [j])), 0, j)
    p = np.abs(psi) ** 2
    return p.sum(axis=tuple(range(n, tot))) if tot > n else p


def _projector(P, d, a):
    w = np.exp(2j * np.pi / d)
    out = np.zeros_like(P)
    Pk = np.eye(P.shape[0], dtype=complex)
    for k in range(d):
        out += w ** (-a * k) * Pk
        Pk = Pk @ P
    return out / d


def test_optimal_correction_is_the_measurement_of_the_corrected_observable():
    """
    In the normal form, the correction K reads the observable O_L prod_g Q_g^(-e_g) instead of O_L, and
    the joint law of the detectors and that Pauli is the model's law of [E, K] with the observable
    shifted by the exported phase: the Pauli gives w^a where the model reads a + c_k - r_L. Faults after
    a measurement are left out: the dense oracle defers measurements to the end. With Z Z before the
    readout of the observable its noiseless value r_L is not 0.
    """
    d = 3
    rng = np.random.default_rng(7)
    checked = 0
    shifted = circuits.magic_protocol(d)
    last = max(i for i, o in enumerate(shifted.ops) if o[0] == "M_X")
    shifted = dataclasses.replace(shifted, ops=shifted.ops[:last] + [("Z", shifted.ops[last][1])] * 2
                                  + shifted.ops[last:])
    for circ in [circuits.magic_protocol(d), circuits.hidden(d), circuits.worked_example(d),
                 circuits.compute_uncompute(d, 0), shifted]:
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
        rows_of: dict = {}
        for i, g in enumerate(model.fault_gate.tolist()):
            if place(i) <= measured[int(model.fault_qudit[i])]:
                rows_of.setdefault(g, []).append(i)
        gates = sorted(rows_of)
        ops = [o for o in circ.ops if o[0] not in ("M", "M_X")]
        strip = np.cumsum([0] + [o[0] not in ("M", "M_X") for o in circ.ops]).tolist()
        nd = len(an.det) - 1
        for _ in range(3):
            hyp_rows = {i: int(rng.integers(0, d)) for g in rng.choice(gates, size=2, replace=False).tolist()
                        for i in rows_of[g]}
            corr = mc.optimal(data, mc.composite(data, hyp_rows), [0] * nd)
            if corr.lossy[0]:
                continue
            Op = an.det[-1].dense()
            for g, y in corr.axes[0].items():
                Op = Op @ np.linalg.matrix_power(an.axes[g].dense(), (-y) % d)
            K = mc.Correction(corr.K.gamma, {})
            shift = (corr.phase[0] - ref[-1]) % d
            for E in [hyp_rows] + [{i: int(rng.integers(0, d)) for g in rng.choice(gates, size=2, replace=False)
                                    .tolist() for i in rows_of[g]} for _ in range(3)]:
                faults = [(strip[place(i)], int(model.fault_qudit[i]), c * (1 - int(model.fault_kind[i])),
                           c * int(model.fault_kind[i])) for i, c in E.items()]
                psi = reference.dense_unitary(d, circ.n, ops, faults)[:, 0]
                phys = {}
                for s in itertools.product(range(d), repeat=nd):
                    v = psi
                    for j in range(nd):
                        v = _projector(an.det[j].dense(), d, (s[j] + ref[j]) % d) @ v
                    for a in range(d):
                        vv = _projector(Op, d, a) @ v
                        p = float(np.vdot(vv, vv).real)
                        if p > 1e-9:
                            phys[s + (a,)] = p
                lw = mc.law(data, mc.composite(data, E), K)
                model_joint = {}
                points = law_points(d, data.n, lw)
                for x in points:
                    key = tuple(x[:nd]) + (x[nd],)
                    model_joint[key] = model_joint.get(key, 0) + 1 / len(points)
                moved = {s[:-1] + ((s[-1] + shift) % d,): p for s, p in phys.items()}
                assert moved.keys() == model_joint.keys(), circ.name
                assert all(abs(moved[k] - model_joint[k]) < 1e-6 for k in moved)
                checked += 1
    assert checked >= 8


def test_infidelity_of_the_zero_decoder_and_the_genie():
    d = 3
    loop = magic.compile_loop(random_noise_circuit(d), seed=1)
    zero = loop.infidelity(2000, None, seed=5)
    det, obs, status = magic.compile_loop(loop.operator_model, seed=5).sample(2000)
    passes = loop.score(status, np.zeros_like(obs))
    assert zero.mean == pytest.approx(1 - passes.mean())
    assert zero.accepted == 2000 and zero.shots == 2000 and zero.giveup_fraction == 0.0
    batched = loop.infidelity(2000, None, seed=5, batch=300)
    assert batched.mean == pytest.approx(zero.mean)

    def genie(det_):
        return genie.status.faults

    def flips(det_):
        return np.zeros((len(det_), loop.num_observables), dtype=np.int64)

    r = loop.infidelity(2000, flips, seed=5)
    assert r.mean == pytest.approx(zero.mean)
    # A decoder that gives up on every shot.
    r = loop.infidelity(500, lambda det_: (np.zeros((len(det_), loop.num_observables), dtype=np.int64),
                                           np.ones(len(det_), dtype=bool)), seed=5)
    assert r.giveup_fraction == 1.0


@pytest.mark.parametrize("d", (3, 2147483629))
def test_the_status_gives_each_shot_from_its_faults_and_coins(d):
    from sdim._magic_sample import fired_rows
    loop = magic.compile_loop(canonical_circuit(d), seed=1)
    det, obs, status = loop.sample(600)
    sampler, model = loop._sampler, loop.operator_model.model
    assert status.coins.num_shots == 600 and len(status.coins.column) > 0
    for shot in range(600):
        x, columns = sampler._shot(fired_rows(model, status.fired, shot), status.coins.of_shot(shot))
        assert sorted(status.coins.of_shot(shot)) == columns
        assert np.array_equal(x, np.concatenate((det[shot], obs[shot])))


def test_postselected_infidelity_counts_only_accepted_shots():
    d = 5
    loop = magic.compile_loop(random_noise_circuit(d), seed=1)
    r = loop.infidelity(1000, None, seed=2, postselect=range(loop.num_detectors))
    det, _, status, discarded = magic.compile_loop(loop.operator_model, seed=2).sample(
        1000, postselect=range(loop.num_detectors))
    assert r.accepted == len(det) == 1000 - discarded


def test_unavailable_r2b_is_refused():
    d = 5
    circuit = with_observable(circuits.magic_protocol(d))   # noise after every op, also between t_c and the last T
    with pytest.raises(ValueError, match="r2b"):
        magic.compile_corrector(circuit, correction="r2b")
    with pytest.raises(ValueError, match="operator model"):
        magic.compile_corrector(magic.model(circuit), correction="optimal")
    with pytest.raises(ValueError, match="correction"):
        magic.compile_corrector(magic.model(circuit), correction="bogus")


def canonical_circuit(d):
    """The magic protocol with noise before t_c only (and none between t_c and the last T gate)."""
    circ = circuits.magic_protocol(d)
    # Noise after every op before the M of ancilla 3 (record 1, the last detector record), none after it.
    last = [i for i, o in enumerate(circ.ops) if o[0] == "M"][0]
    head = dataclasses.replace(circ, ops=circ.ops[:last], detectors=[])
    circuit, _ = noisy(head, everywhere=True)
    for o in circ.ops[last:]:
        circuit.add_gate(o[0], *o[1:])
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("DETECTOR", expr="rec[1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[2] + rec[3]")
    return circuit


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_r2b_scores_agree_with_the_reference(d):
    loop = magic.compile_loop(canonical_circuit(d) if d <= 7 else canonical_circuit_at(d), seed=4)
    assert loop.r2b_available == (True, None)
    assert loop.late_axes == [6, 7]
    det, obs, status = loop.sample(400)
    rng = np.random.default_rng(1)
    hyp, rows = random_hypothesis(loop.operator_model.model, rng, len(det), loop.dimension)
    got = loop.score(status, hypothesis=hyp, correction="r2b")
    want = [reference_score(loop, status, shot, rows[shot], "r2b") for shot in range(len(det))]
    assert np.allclose(got, want)
    genie = loop.score(status, hypothesis=status.faults, correction="r2b")
    assert set(np.unique(genie).tolist()) <= {0.0} | {float(loop.dimension) ** -k for k in range(4)}
    c = loop.counters()
    assert c["lines_applied"] + c["lines_withheld"] > 0


def canonical_with_pair(d):
    """canonical_circuit(d) with a noiseless T 0, T_INV 0 after t_c, which undo each other."""
    circ = circuits.magic_protocol(d)
    last = [i for i, o in enumerate(circ.ops) if o[0] == "M"][0]
    head = dataclasses.replace(circ, ops=circ.ops[:last], detectors=[])
    circuit, _ = noisy(head, everywhere=True)
    tail = circ.ops[last:]
    for o in tail[:1] + [("T", 0), ("T_INV", 0)] + tail[1:]:
        circuit.add_gate(o[0], *o[1:])
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("DETECTOR", expr="rec[1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[2] + rec[3]")
    return circuit


@pytest.mark.parametrize("d", (3, 5))
def test_late_gates_that_undo_each_other_do_not_count_for_r2b(d):
    """xtim multiplies T T_INV away: with sdim's axes the Pauli at t_c acts on the same shots as without them."""
    plain = magic.compile_loop(canonical_circuit(d), seed=4)
    paired = magic.compile_loop(canonical_with_pair(d), seed=4)
    assert plain.late_axes == [6, 7] and paired.late_axes == [6, 7, 8, 9] and paired.r2b_available[0]
    a, b = plain.sample(3000), paired.sample(3000)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(plain.score(a[2], hypothesis=a[2].faults, correction="r2b"),
                          paired.score(b[2], hypothesis=b[2].faults, correction="r2b"))
    keys = ("lines_applied", "lines_withheld", "lines_coin_after")
    counts = [{k: loop.counters()[k] for k in keys} for loop in (plain, paired)]
    assert counts[0] == counts[1] and counts[0]["lines_applied"] > 0 and counts[0]["lines_withheld"] > 0
    # A shot whose hypothesis rotates no late axis is neither applied nor withheld.
    assert counts[0]["lines_applied"] + counts[0]["lines_withheld"] < int(a[2].rotating.sum())


def canonical_circuit_at(d):
    import sdim
    small = canonical_circuit(5)
    out = sdim.Circuit(small.num_qudits, d)
    for instr in small.operations:
        if instr.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            continue
        if instr.name == "N1":
            out.add_gate("N1", instr.qudit_index, prob=0.01)
        elif instr.target_index is not None:
            out.add_gate(instr.name, instr.qudit_index, instr.target_index)
        else:
            out.add_gate(instr.name, instr.qudit_index)
    out.add_gate("DETECTOR", expr="rec[0]")
    out.add_gate("DETECTOR", expr="rec[1]")
    out.add_gate("LOGICAL_OBSERVABLE", expr="rec[2] + rec[3]")
    return out


@pytest.mark.parametrize("d", (2, 3, 5))
def test_optimal_never_scores_below_the_frame_rule_with_the_true_hypothesis(d):
    """Proposition 20.2, part 4, on circuits whose "optimal" correction has lossy readouts."""
    lossy = 0
    for maker, seed in (("measure_reuse", 35), ("measure_reuse", 29), ("compute_uncompute", 27)):
        circ = dataclasses.replace(getattr(circuits, maker)(3, seed), d=d)
        loop = magic.compile_loop(with_observable(circ), seed=1)
        det, obs, status = loop.sample(3000)
        before = loop.counters()["lines_lossy"]
        best = loop.score(status, hypothesis=status.faults, correction="optimal")
        lossy += loop.counters()["lines_lossy"] - before
        frame = loop.score(status, hypothesis=status.faults, correction="frame")
        assert (best >= frame - 1e-12).all(), (maker, seed)
    assert lossy > 0

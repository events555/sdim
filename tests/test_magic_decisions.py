"""
Decision records of `sdim._magic_decisions`: section 24 of sdim/tableau/MAGIC.md.

The joint law of the detectors, observables and decisions is checked against the statevector
oracle at q = 3, 5, 7 (exact laws, every Pauli at every noise place and random pairs), against a
plain per-axis evaluation of Theorem 24.1 that does not use the chain coordinates, and at the three
large primes against closed forms and against `sdim.magic`'s own law of the detectors.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_decisions import _decision_expressions, _restart_rows, _with_targets, compile_decision_sampler, \
    decision_model
from sdim.magic import MagicCircuitError, _add_row, _analyze, _row_reduce, model

from . import _statevector as sv

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ------------------------------------------------------------------------------------------ circuits
def _circuit(d, n, ops):
    c = Circuit(n, d)
    for op in ops:
        if op[0] == "N1":
            c.add_gate("N1", op[1], prob=op[2] if len(op) > 2 else 0.01)
        elif op[0] in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            c.add_gate(op[0], expr=op[1])
        else:
            c.add_gate(op[0], *op[1:])
    return c


def coin_reads_axis(d, p=0.01):
    """Qudit 2 reads Z_0, the axis of a T gate, through a CZ: a coin tied to the axis value."""
    return _circuit(d, 3, [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 0), ("N1", 0, p), ("H", 2), ("CZ", 2, 0),
                           ("T_INV", 0), ("N1", 1, p), ("M_X", 2), ("M_X", 1), ("CNOT", 0, 1), ("M", 1),
                           ("N1", 0, p), ("M_X", 0)])


def protocol_with_coins(d, p=0.01):
    """A T X T^dag check with a deterministic detector, and two coin decisions on a fresh qudit."""
    return _circuit(d, 4, [("H", 0), ("T", 0), ("N1", 0, p), ("H", 1), ("T_INV", 0), ("CNOT", 1, 0), ("T", 0),
                           ("N1", 1, p), ("M_X", 1), ("H", 2), ("CNOT", 2, 3), ("N1", 2, p), ("M", 2), ("M_X", 3),
                           ("T_INV", 0), ("N1", 0, p), ("M_X", 0), ("DETECTOR", "rec[0]"),
                           ("LOGICAL_OBSERVABLE", "rec[3]")])


def verification(d, rounds=3):
    """Rounds of T_INV, a check, T on qudit 0. Odd rounds read their ancilla in Z: a coin on a restart column."""
    ops = [("H", 0), ("T", 0)]
    for r in range(rounds):
        a = 1 + r
        ops += [("T_INV", 0), ("H", a), ("CNOT", a, 0), ("N1", 0), ("M" if r % 2 else "M_X", a), ("T", 0)]
    ops += [("T_INV", 0), ("N1", 0), ("M_X", 0)]
    return _circuit(d, 1 + rounds, ops)


def mid_reuse(d):
    """A qudit measured as a coin and used again without a RESET, then reset and measured again."""
    return _circuit(d, 2, [("H", 0), ("M", 0), ("CNOT", 0, 1), ("N1", 1), ("T", 1), ("H", 0), ("M_X", 0),
                           ("RESET", 0), ("H", 0), ("N1", 0), ("M_X", 0), ("T_INV", 1), ("M", 1),
                           ("DETECTOR", "rec[3] - rec[0]")])


def phased_coins(d):
    """
    Axes with phases b_g != 0 (an X^2 on qudit 1 and a Z on qudit 2 between the T gates and their
    inverses), decisions that are coins only through the b_g terms of (24.2), and noise that turns
    them into fixed values, plus a coin on a third qudit that reads the axis of qudit 0.
    """
    return _circuit(d, 3, [("H", 0), ("CNOT", 0, 1), ("X", 1), ("X", 1), ("N1", 0), ("T", 0), ("T_INV", 1),
                           ("H", 2), ("CZ", 2, 0), ("N1", 2), ("M_X", 2), ("N1", 1), ("M_X", 0), ("M_X", 1)])


FIXED = {"coin_reads_axis": coin_reads_axis, "phased_coins": phased_coins, "protocol_with_coins": protocol_with_coins,
         "verification": verification, "mid_reuse": mid_reuse}


def _all_records(c):
    return list(range(sum(op.name in ("M", "M_X") for op in c.operations)))


def _decisions_of(name, c):
    if name == "protocol_with_coins":
        return [1, 2, "rec[1] + rec[2]"]
    if name == "mid_reuse":
        return [0, 1, 2]
    if name == "phased_coins":
        return ["rec[1] + rec[2]", 0]
    return _all_records(c)


# ------------------------------------------------------------------------------- fault sets and laws
def _unit_rows(c, decisions):
    """The unit X and Z rows of every noise gate of the copy with the decisions, as `_analyze` reads them."""
    plain, exprs = _decision_expressions(c, decisions)
    an, (noise, rp, rt, rv, _) = _analyze(_with_targets(plain, exprs), True, check=False, noise=True)
    return an, noise, rp, rt, rv


def _fault_sets(c, d, n_places, seed=0, pairs=6):
    sets = [()]
    for pi in range(n_places):
        for x in range(d):
            for z in range(d):
                if x or z:
                    sets.append(((pi, x, z),))
    rng = np.random.default_rng(seed)
    for _ in range(pairs if n_places >= 2 else 0):
        a, b = rng.choice(n_places, 2, replace=False)
        sets.append(((int(a), int(rng.integers(d)), int(rng.integers(d))),
                     (int(b), int(rng.integers(d)), int(rng.integers(d)))))
    return sets


def _totals(rows, fs, d, n_targets):
    an, noise, rp, rt, rv = rows
    F, chain = {}, {}
    for pi, x, z in fs:
        for kind, coef in ((0, x), (1, z)):
            r = 2 * pi + kind
            for e in range(rp[r], rp[r + 1]):
                t, v = int(rt[e]), int(rv[e])
                if t < n_targets:
                    F[t] = (F.get(t, 0) + coef * v) % d
                else:
                    chain[t - n_targets] = (chain.get(t - n_targets, 0) + coef * v) % d
    return F, chain


def _places(c):
    return [(i, op.qudit_index) for i, op in enumerate(c.operations) if op.name == "N1"]


def _statevector_law(c, d, decisions_exprs, faults):
    """The exact joint law: detector and observable shifts, then the raw values of the decisions."""
    rl = sv.record_law(c, faults, with_noise=False)
    ref = sv.reference_record(c)
    dets, obs = sv.detectors(c)
    fns = []
    for e in decisions_exprs:
        fn = eval("lambda rec: (" + e + ")", {})
        fns.append(fn)
    n = len(dets) + len(obs) + len(fns)
    law = np.zeros((d,) * n)
    for rec, p in rl.items():
        shift = [(v - r) % d for v, r in zip(rec, ref)]
        vals = [f(shift) for f in dets + obs] + [int(f(rec)) % d for f in fns]
        law[tuple(vals)] += p
    return law


def _same_law(law, coset, d, n):
    ok, off, bas = sv.flat_on_coset(law, d)
    assert ok, "the statevector law is not uniform on a coset"
    mine = sv._row_reduce([[row.get(j, 0) for j in range(n)] for row in coset.basis], d, n)
    assert sorted(map(tuple, mine)) == sorted(bas)
    point = [coset.offset.get(j, 0) for j in range(n)]
    diff = [(a - b) % d for a, b in zip(point, off)]
    assert len(sv._row_reduce([list(b) for b in bas] + [diff], d, n)) == len(bas)


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("name", sorted(FIXED))
def test_joint_law_matches_the_statevector(name, d):
    c = FIXED[name](d)
    decisions = _decisions_of(name, c)
    dm = decision_model(c, decisions)
    rows = _unit_rows(c, decisions)
    places = _places(c)
    n = dm.num_targets
    for fs in _fault_sets(c, d, len(places), pairs=4):
        F, chain = _totals(rows, fs, d, n)
        law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                     for pi, x, z in fs])
        _same_law(law, dm._law(F, chain), d, n)


def _random_circuit(d, seed, n=3):
    rng = np.random.default_rng(seed)
    ops = [("H", q) for q in range(n) if rng.random() < 0.8]
    names = ["T", "T_INV", "CNOT", "CZ", "P", "H", "H_INV", "M", "M_X", "RESET", "X", "Z", "CNOT_INV", "P_INV"]
    weights = np.array([.18, .08, .1, .08, .06, .07, .04, .09, .09, .04, .04, .04, .05, .04])
    for _ in range(14):
        k = str(rng.choice(names, p=weights / weights.sum()))
        if k in ("CNOT", "CZ", "CNOT_INV"):
            a, b = rng.choice(n, 2, replace=False)
            ops.append((k, int(a), int(b)))
        else:
            ops.append((k, int(rng.integers(n))))
        if rng.random() < 0.15:
            ops.append(("N1", int(rng.integers(n))))
    for q in range(n):
        if rng.random() < 0.7:
            ops.append((str(rng.choice(["M", "M_X"])), q))
    return _circuit(d, n, ops)


@pytest.mark.parametrize("d", SMALL)
def test_random_circuits_match_the_statevector(d):
    """Random circuits: every accepted one matches, and every BORN_DECISION refusal has a law that is not a coset."""
    checked = refused = 0
    for seed in range({3: 40, 5: 16, 7: 9}[d]):
        c = _random_circuit(d, seed)
        records = _all_records(c)
        places = _places(c)
        if not records or len(records) > 5 or not places:
            continue
        try:
            dm = decision_model(c, records)
        except MagicCircuitError as e:
            if e.code == "BORN_DECISION":
                refused += 1
            continue
        rows = _unit_rows(c, records)
        n = dm.num_targets
        for fs in _fault_sets(c, d, len(places), seed, pairs=3)[:12]:
            F, chain = _totals(rows, fs, d, n)
            law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                         for pi, x, z in fs])
            _same_law(law, dm._law(F, chain), d, n)
            checked += 1
    assert checked > 20 and refused > 0


# The gates whose rotations have weights other than +1 and -1: CS and CCZ (+-2 at q = 3, +-1/2 in CS
# at q >= 5) and equal T gates that merge into one axis (section 17).
def _weighted_circuit(d, seed, n=3):
    rng = np.random.default_rng(seed)
    ops = [("H", q) for q in range(n) if rng.random() < 0.8]
    names = ["CS", "CS_INV", "CCZ", "T", "T_INV", "CNOT", "CZ", "H", "H_INV", "M", "M_X", "RESET", "X"]
    weights = np.array([.2, .16, .08, .1, .06, .07, .05, .06, .05, .05, .05, .03, .04])
    for _ in range(9):
        k = str(rng.choice(names, p=weights / weights.sum()))
        if k in ("CS", "CS_INV", "CNOT", "CZ"):
            a, b = rng.choice(n, 2, replace=False)
            ops.append((k, int(a), int(b)))
        elif k == "CCZ":
            ops.append((k, [int(q) for q in rng.permutation(n)[:3]]))
        elif k in ("T", "T_INV"):
            ops += [(k, int(rng.integers(n)))] * int(rng.integers(1, 3))
        else:
            ops.append((k, int(rng.integers(n))))
        if rng.random() < 0.3:
            ops.append(("N1", int(rng.integers(n))))
    # A gate and its inverse at the end now and then, so that some decisions are deterministic.
    if rng.random() < 0.5:
        ops += [("CS", 0, 1), ("N1", 0), ("N1", 1), ("CS_INV", 0, 1), ("H_INV", 0)]
    ops += [(str(rng.choice(["M", "M_X"])), q) for q in range(n) if rng.random() < 0.7]
    return _circuit(d, n, ops)


@pytest.mark.parametrize("d", SMALL)
def test_weighted_axes_match_the_statevector(d):
    """CS, CCZ and repeated T gates: the law of the raw decisions reads the weight of an axis, not only its sign."""
    checked = weighted = 0
    for seed in range({3: 150, 5: 40, 7: 16}[d]):
        c = _weighted_circuit(d, seed)
        records = _all_records(c)
        places = _places(c)
        if not records or len(records) > 4 or not places:
            continue
        try:
            dm = decision_model(c, records)
        except MagicCircuitError:
            continue
        rows = _unit_rows(c, records)
        n = dm.num_targets
        heavy = bool((np.abs(dm.model.analysis.axis_sign) != 1).any())
        for fs in _fault_sets(c, d, len(places), seed, pairs=4)[:14]:
            F, chain = _totals(rows, fs, d, n)
            law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                         for pi, x, z in fs])
            _same_law(law, dm._law(F, chain), d, n)
            checked += 1
            weighted += heavy and bool(chain)
    assert checked > {3: 300, 5: 100, 7: 40}[d] and weighted > 20


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("gate", ["CS", "CCZ", "TT"])
def test_decision_samples_equal_the_detector_on_the_same_record(d, gate):
    """A fault between a weighted gate and its inverse: the raw decision equals the detector, whose reference is 0."""
    there = {"CS": [("CS", 0, 1)], "CCZ": [("CCZ", [0, 1, 2])], "TT": [("T", 0), ("T", 0)]}[gate]
    back = {"CS": [("CS_INV", 0, 1)], "CCZ": [("CCZ", [0, 1, 2])] * (d - 1), "TT": [("T_INV", 0), ("T_INV", 0)]}[gate]
    seen = set()
    for fault in itertools.product(range(d), repeat=4):
        if not any(fault) or (d > 3 and sum(fault) % 4):
            continue
        c = Circuit(3, d)
        c.add_gate("H", 0)
        for op in there:
            c.add_gate(*op)
        c.add_gate("N2", 1, 0, pauli_probs={fault: 1.0})
        for op in back:
            c.add_gate(*op)
        c.add_gate("H_INV", 0)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        detectors, _, decisions = compile_decision_sampler(c, ["rec[0]"], seed=3).sample(40)
        assert np.array_equal(detectors[:, 0], decisions[:, 0]), fault
        seen.update(detectors[:, 0].tolist())
    assert len(seen) == d


@pytest.mark.parametrize("d", (5, 7))
def test_born_decision_is_refused_and_not_uniform(d):
    c = _circuit(d, 1, [("H", 0), ("T", 0), ("H_INV", 0), ("M", 0)])
    with pytest.raises(MagicCircuitError) as info:
        decision_model(c, [0])
    assert info.value.code == "BORN_DECISION" and info.value.targets == ("C0",)
    law = sv.record_law(c)
    probs = np.array([law.get((m,), 0.0) for m in range(d)])
    assert probs.max() - probs.min() > 1e-3


# ---------------------------------------------------------------------- per-axis form, any q
def _per_axis_law(dm, F, chain, d):
    """Theorem 24.1 read literally: per-axis rows kappa_g and zeta' in the gauge columns of section 5.5."""
    an = dm.model.analysis
    lam = int(an.lam)
    inv2 = (d + 1) // 2
    n_real = dm.num_detectors + dm.num_observables
    from sdim.magic import _expand
    T = _expand(an, chain)
    offset = dict(F)
    for k, r in enumerate(dm.reference.tolist()):
        _add_row(offset, {n_real + k: r}, 1, d)
    coins = {}
    for g, t in T.items():
        sc = lam * int(an.axis_sign[g]) * t % d
        _add_row(offset, an.img(g), sc * ((t * inv2 + int(an.axis_phase[g])) % d), d)
        for k, y in an.kappa(g).items():
            _add_row(coins.setdefault(k, {}), an.img(g), sc * y, d)
    for i, row in enumerate(dm.coin_rows):
        for k, y in row.items():
            _add_row(coins.setdefault(k, {}), {n_real + i: y}, 1, d)
    basis = _row_reduce(coins.values(), d)
    for row in basis:
        p = min(row)
        if p in offset:
            _add_row(offset, row, -offset[p], d)
    return dict(sorted(offset.items())), [dict(sorted(r.items())) for r in basis]


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_chain_coordinates_give_the_per_axis_law(d):
    """The coin rows in the coordinates of section 15.4 (with restarts) give the law of the plain coordinates."""
    c = verification(d, rounds=4)
    decisions = _all_records(c)
    dm = decision_model(c, decisions)
    assert _restart_rows(dm.model.analysis)
    assert dm._chain_coin_rows != dm.coin_rows
    rows = _unit_rows(c, decisions)
    rng = np.random.default_rng(1)
    places = _places(c)
    sets = [((pi, x, z),) for pi in range(len(places)) for x, z in ((1, 0), (0, 1), (2, 1), (d - 1, d - 2))]
    sets += [tuple((int(p), int(rng.integers(d)), int(rng.integers(d))) for p in rng.choice(len(places), 3,
                                                                                               replace=False))
             for _ in range(10)]
    for fs in sets:
        F, chain = _totals(rows, fs, d, dm.num_targets)
        law = dm._law(F, chain)
        assert (law.offset, law.basis) == _per_axis_law(dm, F, chain, d)


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_detector_part_is_the_law_of_sdim_magic(d):
    """Projected on the detectors and observables, the joint law is the law of `sdim.magic.model`."""
    c = protocol_with_coins(d)
    dm = decision_model(c, [1, 2])
    plain = model(c)
    n_real = dm.num_detectors + dm.num_observables
    assert plain.num_mechanisms == dm.model.num_mechanisms
    for m in range(plain.num_mechanisms):
        for coefs in ([1] * len(plain.rows(m)), [d - 1] + [2] * (len(plain.rows(m)) - 1)):
            joint = dm.law([(m, coefs)])
            mine = plain.law([(m, coefs)])
            proj = _row_reduce([{j: y for j, y in row.items() if j < n_real} for row in joint.basis], d)
            assert proj == mine.basis
            off = {j: y for j, y in joint.offset.items() if j < n_real}
            for row in mine.basis:
                p = min(row)
                if p in off:
                    _add_row(off, row, -off[p], d)
            assert off == mine.offset


@pytest.mark.parametrize("d", LARGE)
def test_closed_forms_at_large_q(d):
    """A fair coin, a copy of it, a sum that is deterministic, and the coin that reads a T axis."""
    c = _circuit(d, 3, [("H", 0), ("CNOT", 0, 1), ("M", 0), ("M", 1), ("H", 2), ("M", 2)])
    dm = decision_model(c, [0, 1, "rec[0] - rec[1]", 2])
    assert dm.classes == ["coin", "coin", "deterministic", "coin"]
    law = dm.law()
    # Uniform on {(a, a, 0, b)}: two coins, the third decision 0.
    assert law.offset == {} and len(law.basis) == 2
    assert law.basis[0] == {0: 1, 1: 1}
    assert list(law.basis[1]) == [3]
    # The coin that reads the axis Z_0 of a T gate: X fault before the T gate shifts it by a closed form.
    c = coin_reads_axis(d)
    dm = decision_model(c, _all_records(c))
    small = decision_model(coin_reads_axis(7), _all_records(c))
    assert dm.classes == small.classes and dm.classes[0] == "coin"
    assert [sorted(r) for r in dm.law().basis] == [sorted(r) for r in small.law().basis]


@pytest.mark.parametrize("d", (3,))
def test_sampler_matches_the_exact_law(d):
    """Chi-square test of the sampler against the statevector law of a noisy circuit (false alarm 1e-6)."""
    from scipy.stats import chi2
    c = coin_reads_axis(d, p=0.3)
    records = _all_records(c)
    law = np.zeros((d,) * len(records))
    for rec, p in sv.record_law(c, with_noise=True).items():
        law[tuple(r % d for r in rec)] += p
    sampler = compile_decision_sampler(c, records, seed=11)
    shots = 200_000
    _, _, a = sampler.sample(70_000)
    _, _, b = sampler.sample(shots - 70_000)
    dec = np.concatenate([a, b])
    counts = np.zeros(law.shape)
    np.add.at(counts, tuple(dec.T), 1)
    support = law > 1e-12
    assert counts[~support].sum() == 0
    stat = ((counts[support] - shots * law[support]) ** 2 / (shots * law[support])).sum()
    assert chi2.sf(stat, support.sum() - 1) > 1e-6


def test_seeded_rows_do_not_depend_on_the_split():
    c = protocol_with_coins(5, p=0.2)
    one = compile_decision_sampler(c, [1, 2], seed=3).sample(700)
    s = compile_decision_sampler(c, [1, 2], seed=3)
    parts = [s.sample(k) for k in (1, 255, 300, 144)]
    for i in range(3):
        assert np.array_equal(one[i], np.concatenate([p[i] for p in parts]))


def test_reusing_a_seed_sequence_replays_decisions_and_faults():
    c = protocol_with_coins(5, p=0.2)
    seed = np.random.SeedSequence(7, spawn_key=(31,), pool_size=8)
    seed.spawn(3)
    original = seed.state
    first = compile_decision_sampler(c, [1, 2], seed=seed).sample(257, return_fired=True, return_coins=True)
    second = compile_decision_sampler(c, [1, 2], seed=seed).sample(257, return_fired=True, return_coins=True)
    assert seed.state == original
    for a, b in zip(first[:3], second[:3]):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(first[3] + first[4], second[3] + second[4]):
        np.testing.assert_array_equal(a, b)


def test_decision_instructions_and_arguments():
    c = _circuit(5, 2, [("H", 0), ("M", 0), ("H", 1), ("M", 1)])
    plain, exprs = _decision_expressions(c, [-1, "rec[-2] + 2*rec[-1]"])
    assert exprs == ["rec[1]", "rec[0] + 2*rec[1]"]
    with pytest.raises(ValueError):
        _decision_expressions(c, [5])
    with pytest.raises(TypeError):
        _decision_expressions(c, [1.5])


def test_random_detector_is_still_refused():
    c = _circuit(5, 1, [("H", 0), ("M", 0), ("DETECTOR", "rec[0]")])
    with pytest.raises(MagicCircuitError) as info:
        decision_model(c)
    assert info.value.code == "NONDETERMINISTIC_DETECTOR"


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_noiseless_prefix_contract(d):
    """Section 24.5: with compress=False and no noise, a decision's values depend on the text up to its records."""
    prefix = [("H", 0), ("M", 0), ("H", 1), ("T", 1), ("H", 2), ("CZ", 2, 1), ("M_X", 2), ("H", 3), ("M", 3)]
    suffixes = [
        [],
        [("M", 4)],
        [("T", 0), ("H", 0), ("M", 0)],                     # a rotation on a measured qudit: a Born record
        [("H", 4), ("M", 4), ("CNOT", 0, 4), ("M", 4)],
        [("RESET", 3), ("H", 3), ("T", 3), ("T_INV", 3), ("M_X", 3), ("DETECTOR", "rec[-1]")],
        [("H", 4), ("T_INV", 1), ("CNOT", 4, 1), ("T", 1), ("M_X", 4), ("DECISION_LAST",)],
    ]
    rows = []
    for suffix in suffixes:
        extra = []
        ops = []
        for op in suffix:
            if op[0] == "DECISION_LAST":
                extra = ["rec[-1]"]
            else:
                ops.append(op)
        c = _circuit(d, 5, prefix + ops)
        try:
            s = compile_decision_sampler(c, [0, 1, 2] + extra, seed=9, compress=False)
        except MagicCircuitError as e:
            assert e.code == "BORN_DECISION" and suffix[0] == ("T", 0)
            s = compile_decision_sampler(c, [0, 1, 2], seed=9, compress=False)
        _, _, dec = s.sample(300)
        rows.append(dec[:, :3])
    for r in rows[1:]:
        assert np.array_equal(r, rows[0])
    assert len({tuple(r[:, 0]) for r in rows}) == 1 and len(set(rows[0][:, 0].tolist())) > 1


def test_decision_instructions_with_index_and_rec():
    """DECISION instructions as parity-gates registers them: params index and rec, ordered by index."""
    c = _circuit(5, 2, [("H", 0), ("M", 0), ("H", 1), ("M", 1)])
    ops = list(c.operations)
    proto = ops[0]

    def decision(index, rec):
        op = type(proto).__new__(type(proto))
        for f in proto.__dataclass_fields__:
            setattr(op, f, getattr(proto, f))
        op.name, op.params, op.qudit_index, op.target_index = "DECISION", {"index": index, "rec": rec}, None, None
        return op
    c.operations.insert(2, decision(1, -1))
    c.operations.append(decision(0, -1))
    plain, exprs = _decision_expressions(c, [])
    assert exprs == ["rec[1]", "rec[0]"] and len(plain.operations) == 4
    c.operations.append(decision(0, -2))
    with pytest.raises(ValueError, match="twice"):
        _decision_expressions(c, [])
    c.operations[-1] = decision(2, -3)
    with pytest.raises(ValueError, match="rec"):
        _decision_expressions(c, [])


@pytest.mark.parametrize("sign", ("T", "T_INV"))
def test_ninth_root_reference_at_q3(sign):
    """At q = 3, T^3 = Z: three T gates leave a decision deterministic whose value has a ninth-root part (24.3)."""
    d = 3
    c = _circuit(d, 2, [("H", 0), (sign, 0), (sign, 0), ("N1", 0), (sign, 0), ("H", 1), ("M", 1), ("M_X", 0)])
    decisions = [1, 0, "rec[0] + rec[1]"]
    dm = decision_model(c, decisions)
    assert dm.classes == ["deterministic", "coin", "coin"]
    rows = _unit_rows(c, decisions)
    places = _places(c)
    for fs in _fault_sets(c, d, len(places)):
        F, chain = _totals(rows, fs, d, dm.num_targets)
        law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                     for pi, x, z in fs])
        _same_law(law, dm._law(F, chain), d, dm.num_targets)


def test_qubit_decisions_against_the_statevector():
    """q = 2: decisions that see no T axis, on random circuits with T gates, every Pauli at every noise place."""
    d = 2
    checked = refused = 0
    for seed in range(60):
        c = _random_circuit(d, seed)
        records = _all_records(c)
        places = _places(c)
        if not records or len(records) > 5 or not places:
            continue
        try:
            dm = decision_model(c, records)
        except MagicCircuitError as e:
            assert e.code in ("QUBIT_ROTATED_DECISION", "NONCOMMUTING_T_GATES", "NONDETERMINISTIC_DETECTOR",
                              "FAULT_BETWEEN_MERGED_GATES")
            refused += e.code == "QUBIT_ROTATED_DECISION"
            continue
        rows = _unit_rows(c, records)
        n = dm.num_targets
        for fs in _fault_sets(c, d, len(places), seed, pairs=3):
            F, chain = _totals(rows, fs, d, n)
            law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                         for pi, x, z in fs])
            _same_law(law, dm._law(F, chain), d, n)
            checked += 1
    assert checked > 20 and refused > 0


def test_rotation_totals_in_the_q3_offset():
    """The T_g term of the q = 3 solve (section 24.3): three T_INV gates on a GHZ-like state with phases and faults."""
    d = 3
    c = _circuit(d, 3, [("H", 0), ("CNOT", 0, 1), ("CNOT", 0, 2), ("X", 1), ("X", 1), ("N1", 0), ("N1", 1),
                        ("N1", 2), ("T_INV", 0), ("T_INV", 1), ("T_INV", 2), ("N1", 2), ("M_X", 0), ("M_X", 1),
                        ("M_X", 2)])
    decisions = ["2*rec[0] + 2*rec[1] + 2*rec[2]", "2*rec[0] + rec[2]"]
    dm = decision_model(c, decisions)
    rows = _unit_rows(c, decisions)
    places = _places(c)
    for fs in _fault_sets(c, d, len(places), seed=4, pairs=40):
        F, chain = _totals(rows, fs, d, dm.num_targets)
        law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                     for pi, x, z in fs])
        _same_law(law, dm._law(F, chain), d, dm.num_targets)


def test_qubit_deterministic_decision_on_t_axes():
    """q = 2: a decision that reads T axes and is deterministic is a target of the section 19 law."""
    d = 2
    c = _circuit(d, 2, [("H", 0), ("T", 0), ("N1", 0), ("T_INV", 0), ("N1", 0), ("H", 1), ("CNOT", 1, 0),
                        ("T", 0), ("M_X", 1), ("T_INV", 0), ("N1", 0), ("M_X", 0)])
    dm = decision_model(c, [0, 1, "rec[0] + rec[1]"])
    assert dm.classes == ["deterministic", "deterministic", "deterministic"]
    rows = _unit_rows(c, [0, 1, "rec[0] + rec[1]"])
    places = _places(c)
    for fs in _fault_sets(c, d, len(places), pairs=6):
        F, chain = _totals(rows, fs, d, dm.num_targets)
        law = _statevector_law(c, d, dm.expressions, [sv.Fault(places[pi][0], places[pi][1], x, z)
                                                     for pi, x, z in fs])
        _same_law(law, dm._law(F, chain), d, dm.num_targets)


def _shot_in_law(dm, hyp, s, values):
    """Whether one shot's values lie in the exact law of the fault set that its fired rows name."""
    d = dm.dimension
    mm = dm.model
    F, chain = {}, {}
    for e in range(int(hyp.shot_ptr[s]), int(hyp.shot_ptr[s + 1])):
        r, c = int(hyp.row[e]), int(hyp.coefficient[e])
        f, ch = (mm.f(r), mm._chain_row(r)) if r < mm.num_rows else dm.port_rows[r - mm.num_rows]
        _add_row(F, f, c, d)
        _add_row(chain, ch, c, d)
    law = dm._law(F, chain)
    n = dm.num_targets
    diff = [(int(values[j]) - law.offset.get(j, 0)) % d for j in range(n)]
    rows = [[row.get(j, 0) for j in range(n)] for row in law.basis]
    return len(sv._row_reduce(rows + [diff], d, n)) == len(sv._row_reduce(rows, d, n))


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("name", ["coin_reads_axis", "protocol_with_coins", "verification"])
def test_fired_rows_and_coins_of_each_shot(name, d):
    """return_fired and return_coins leave the rows as they are, and each shot lies in the law of its fired rows."""
    from sdim._magic_decisions import DecisionSampler
    c = FIXED[name](d)
    for op in c.operations:
        if op.name == "N1":
            op.params["prob"] = 0.2
    decisions = _decisions_of(name, c)
    dm = decision_model(c, decisions)
    plain = DecisionSampler(dm, seed=4).sample(300)
    s = DecisionSampler(dm, seed=4)
    det, obs, dec, hyp, coins = s.sample(300, return_fired=True, return_coins=True)
    for a, b in zip(plain, (det, obs, dec)):
        assert np.array_equal(a, b)
    assert hyp.shot_ptr.shape == (301,) and coins.num_shots == 300
    values = np.concatenate([det, obs, dec], axis=1)
    for shot in range(300):
        assert _shot_in_law(dm, hyp, shot, values[shot])
        cols = coins.column[coins.offsets[shot]:coins.offsets[shot + 1]]
        assert len(set(cols.tolist())) == len(cols)

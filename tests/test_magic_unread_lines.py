"""
Tests of the fired lines that name no fault (section 14.4 of `sdim/tableau/MAGIC.md`).

A fault that acts through its coins only has lines on which no row of the fault table can be read. The tests check
that a hypothesis that rotates nothing then gives the decoder's own prediction under every rule, that a line of a
mechanism with one row is read as its fault at q = 2, and the mean pass over all fault sets of small circuits.
"""
from __future__ import annotations

import functools
import itertools

import numpy as np
import pytest

import sdim
from sdim import _magic_correct as mc
from sdim import magic

from . import _magic_circuits as circuits

ALL = (2, 3, 5, 7, 65537, 2147483629)
RULES = ("frame", "r2b", "optimal")


def one_qudit(d, channel="f"):
    c = sdim.Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.2, noise_channel=channel)
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    return c


def two_faults(d):
    """Two X faults on one axis, with T gates before, between and after them."""
    c = sdim.Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.2, noise_channel="f")
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.2, noise_channel="f")
    c.add_gate("T_INV", 0)
    c.add_gate("T_INV", 0)
    c.add_gate("H_INV", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    return c


def random_circuit(d, seed):
    """A small circuit with T gates, one to three N1 gates and one or two detectors."""
    rng = np.random.default_rng(seed)
    base = circuits.compute_uncompute(d, int(rng.integers(1 << 30)), n=2, n_clifford=int(rng.integers(0, 4)),
                                      n_diag=int(rng.integers(2, 6)))
    body = [op for op in base.ops if op[0] not in ("M", "M_X")]
    places = set(rng.choice(len(body), size=min(int(rng.integers(1, 4)), len(body)), replace=False).tolist())
    c = sdim.Circuit(2, d)
    for i, op in enumerate(body):
        c.add_gate(op[0], *op[1:])
        if i in places:
            c.add_gate("N1", int(rng.integers(2)), prob=0.1, noise_channel=str(rng.choice(["f", "p", "d"])))
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr=str(rng.choice(["rec[0]", "rec[0] + rec[1]"])))
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    return c


def random_lines(loop, shots, rng):
    """Random fired lines per shot, and the detectors and observables that they add up to."""
    d, nd = loop.dimension, loop.num_detectors
    vectors = np.zeros((len(loop.lines.mechanisms), nd + loop.num_observables), dtype=object)
    for i, mechanism in enumerate(loop.lines.mechanisms):
        for t, y in mechanism.generators[0].items():
            vectors[i, t] = y
    powers = rng.integers(0, d, size=(shots, len(vectors))) * (rng.random((shots, len(vectors))) < 0.5)
    total = (powers.astype(object) @ vectors % d).astype(np.int64)
    shot, line = np.nonzero(powers)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(shot, minlength=shots)))).astype(np.int64)
    return (ptr, line, powers[shot, line]), total[:, :nd], total[:, nd:]


@pytest.mark.parametrize("d", ALL)
def test_a_decoder_that_names_the_line_is_always_right(d):
    """The detector equals the observable, so every rule can be right on every shot, and was not for a coin line."""
    loop = magic.compile_loop(one_qudit(d), seed=1)
    det, obs, status = loop.sample(3000)
    assert loop.lines.mechanisms[0].generators == [{0: 1, 1: 1}] and det.any()
    fired = np.flatnonzero(det[:, 0])
    lines = (np.concatenate(([0], np.cumsum(det[:, 0] != 0))), np.zeros(len(fired), dtype=np.int64), det[fired, 0])
    for rule in RULES:
        assert (loop.score(status, lines=lines, correction=rule) == 1).all()
    assert loop.counters()["lines_approximate"] == (0 if d == 2 else 3 * len(fired))
    out = magic.compile_corrector(loop.operator_model.model).correct(det, loop.read_lines(*lines))
    np.testing.assert_array_equal(out.predictions, obs)
    for rule in ("r2b", "optimal"):
        result = loop.correction(status, lines=lines, correction=rule)
        assert not result.outside.any()

    def decoder(rows):
        at = np.flatnonzero(rows[:, 0])
        return np.concatenate(([0], np.cumsum(rows[:, 0] != 0))), np.zeros(len(at), dtype=np.int64), rows[at, 0]

    assert loop.infidelity(3000, decoder, seed=4, lines=True, correction="optimal").mean == 0


@pytest.mark.parametrize("d", ALL)
def test_a_hypothesis_that_rotates_nothing_gives_the_decoders_prediction(d):
    rng = np.random.default_rng(d)
    seen = plain = 0
    for make in [one_qudit, two_faults] + [functools.partial(random_circuit, seed=seed) for seed in range(150)]:
        try:
            loop = magic.compile_loop(make(d), seed=0)
        except magic.MagicCircuitError:
            continue
        if not loop.lines.mechanisms:
            continue
        lines, det, flips = random_lines(loop, 40, rng)
        hyp = loop.read_lines(*lines)
        rotates = np.array([any(loop._rotates[r] for r in hyp.row[a:b]) for a, b in itertools.pairwise(hyp.shot_ptr)])
        exact = magic.compile_corrector(loop.operator_model.model).correct(det, hyp)
        np.testing.assert_array_equal(exact.predictions[~rotates], flips[~rotates])
        assert not exact.outside[~rotates].any()
        for rule in ("r2b", "optimal"):
            if rule == "r2b" and not loop.operator_model.r2b_available[0]:
                continue
            got = magic.compile_corrector(loop.operator_model, correction=rule).correct(det, hyp)
            np.testing.assert_array_equal(got.predictions[~rotates], flips[~rotates])
        plain += int((~rotates).sum())
        seen += hyp._unread is not None
    assert plain > 200 and (d == 2 or seen >= 4)        # at q = 2 most such lines name their fault


def test_a_line_of_a_mechanism_with_one_row_is_its_fault_at_q2():
    loop = magic.compile_loop(one_qudit(2), seed=1)
    assert loop._exact.line_rows(0) == {}
    hyp = loop.read_lines([0, 1, 1, 3], [0, 0, 0], [1, 1, 1])
    assert hyp.shot_ptr.tolist() == [0, 1, 1, 1] and hyp.row.tolist() == [0] and hyp.coefficient.tolist() == [1]
    assert hyp._unread is None
    odd = magic.compile_loop(one_qudit(3), seed=1).read_lines([0, 1, 1, 3], [0, 0, 0], [2, 1, 2])
    assert odd.row.size == 0
    assert [a.tolist() for a in odd._unread] == [[0, 0], [0, 1], [2, 2]]


def mean_passes(circuit):
    """The exact mean pass of a decoder over all fault sets: (first order, {rule: with its lines}, best frame)."""
    loop = magic.compile_loop(circuit, seed=0)
    d, nd, no = loop.dimension, loop.num_detectors, loop.num_observables
    model, data, count = loop.operator_model.model, loop.data(), len(loop.lines.mechanisms)
    if not count or d ** count > 3000 or d ** model.num_rows > 130:
        return None
    # The decoder names the most likely lines of each syndrome, the lines being independent.
    p = np.minimum([m.probability * (1 - 1 / d) for m in loop.lines.mechanisms], 0.999)
    best = {}
    for powers in itertools.product(range(d), repeat=count):
        total = {}
        for m, a in zip(loop.lines.mechanisms, powers):
            mc._add(total, m.generators[0], a, d)
        key = tuple(total.get(j, 0) for j in range(nd))
        weight = float(np.prod(np.where(powers, p / (d - 1), 1 - p)))
        if key not in best or weight > best[key][0] * (1 + 1e-9):
            best[key] = weight, powers, [total.get(nd + j, 0) for j in range(no)]
    ptr = model.generator_ptr.tolist()
    weights, dets, obs, rows, lines = [], [], [], [], []
    for faults in itertools.product(range(d), repeat=model.num_rows):
        weight = 1.0
        for m, (a, b) in enumerate(itertools.pairwise(ptr)):
            weight *= model.probability[m] / d ** (b - a) + (0 if any(faults[a:b]) else 1 - model.probability[m])
        law = mc.law(data, mc.composite(data, dict(enumerate(faults))))
        points = {}
        for coins in itertools.product(range(d), repeat=len(law.basis)):
            x = dict(law.offset)
            for a, row in zip(coins, law.basis):
                mc._add(x, row, a, d)
            point = points.setdefault(tuple(x.get(j, 0) for j in range(nd)), [0, [x.get(nd + j, 0) for j in range(no)]])
            point[0] += weight / d ** len(law.basis)
        for s, (w, o) in points.items():
            if s not in best:
                return None
            weights.append(w)
            dets.append(s)
            obs.append(o)
            rows.append(faults)
            lines.append(best[s][1])

    def sparse(table):
        table = np.array(table, dtype=np.int64)
        shot, column = np.nonzero(table)
        return np.concatenate(([0], np.cumsum((table != 0).sum(axis=1)))), column, table[shot, column]

    weights = np.array(weights)
    assert np.isclose(weights.sum(), 1)
    status = loop._status_of(np.array(dets), np.array(obs), magic.Hypothesis(*sparse(rows)))
    rules = [r for r in RULES if r != "r2b" or loop.operator_model.r2b_available[0]]
    first = weights @ loop.score(status, np.array([best[s][2] for s in dets]))
    with_lines = {r: weights @ loop.score(status, lines=sparse(lines), correction=r) for r in rules}
    group = np.unique(np.array(dets), axis=0, return_inverse=True)[1].ravel()
    frames = np.array([np.bincount(group, weights * loop.score(status, np.tile(f, (len(dets), 1))))
                       for f in itertools.product(range(d), repeat=no)])
    return first, with_lines, frames.max(axis=0).sum(), loop.counters()["lines_approximate"]


@pytest.mark.parametrize("d", (2, 3, 5))
def test_the_mean_pass_over_all_fault_sets(d):
    found = [mean_passes(two_faults(d))]
    for seed in range(400 if d < 5 else 150):
        try:
            result = mean_passes(random_circuit(d, seed))
        except magic.MagicCircuitError:
            continue
        if result is not None:
            found.append(result)
    assert len(found) > 10 and (d == 2 or sum(r[3] > 0 for r in found) >= 3)
    first = np.array([r[0] for r in found])
    for rule in RULES:
        mine = np.array([r[1].get(rule, r[0]) for r in found])
        assert mine.mean() >= first.mean() - 1e-12
        if d > 2:       # here only lines without a named fault differ from first order
            assert (mine >= first - 1e-12).all()
    assert all(r[1]["frame"] <= r[2] + 1e-12 for r in found)

"""
Tests of the exact correction after decoding: `sdim.magic.ExactCorrector` (section 14 of
`sdim/tableau/MAGIC.md`).

References:

- the dense statevector oracle tests/_statevector.py at d = 3, 5, 7: with the faults of a
  hypothesis forced, the law of the observables given every syndrome, its support, its
  uniformity, the probability of the syndrome and the prediction that the tie rule picks are
  read off the joint law by brute force;
- at every d, including large primes, a reference in Python on `MagicAnalysis.law`;
- the first-order prediction itself on circuits without T gates.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from sdim import magic
from sdim.magic import ExactCorrector, Hypothesis

from . import _magic_circuits as circuits
from . import _magic_sparse as sparse
from . import _statevector as sv
from .test_magic_model import LARGE, SMALL, gate_paulis, noisy, noisy_memory, oracle_circuits, unit_rows


# ------------------------------------------------------------------------------ helpers
def with_observables(circ, k=1, rng=None):
    """The noisy sdim circuit of a test circuit whose last k detectors are observables, and its unmerged model."""
    d = circ.d
    circuit, _ = noisy(dataclasses.replace(circ, detectors=circ.detectors[:-k]), rng, everywhere=rng is None)
    for det in circ.detectors[-k:]:
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"{c % d}*rec[{r}]" for r, c in det.items()))
    return circuit, magic.model(circuit, merge=False)


def fault_rows(model, rows, faults) -> dict:
    """{row: coefficient} of Paulis [(gate, ((qudit, x, z), ...))] after noise gates. Unit faults without a row add nothing."""
    d = model.dimension
    out: dict = {}
    for gate, pauli in faults:
        for q, x, z in pauli:
            for kind, c in ((0, x), (1, z)):
                r = rows.get((gate, q, kind))
                if r is not None and c % d:
                    sparse.dict_add(out, {r: 1}, c, d)
    return out


def hypothesis(per_shot) -> Hypothesis:
    """A Hypothesis of a list of {row: coefficient} dicts, one per shot."""
    ptr = np.zeros(len(per_shot) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in per_shot], out=ptr[1:])
    row = np.array([r for c in per_shot for r in c], dtype=np.int64)
    coef = np.array([y for c in per_shot for y in c.values()], dtype=np.int64)
    return Hypothesis(ptr, row, coef)


def totals(model, coefficients) -> tuple:
    d = model.dimension
    F, T = {}, {}
    for r, c in coefficients.items():
        sparse.dict_add(F, model.f(r), c, d)
        sparse.dict_add(T, model.tau(r), c, d)
    return F, T


def reference(model, syndrome, coefficients, p0=None) -> tuple:
    """
    (prediction, outside, rank) from `MagicAnalysis.law`, in Python: condition the coset o + K on
    the detectors, then reduce l - p0 by the observable part of K that vanishes on the detectors.
    """
    an = model.analysis
    d, nd, no = an.dimension, an.num_detectors, an.num_observables
    F, T = totals(model, coefficients)
    law = an.law(F, T)
    if p0 is None:
        p0 = [F.get(nd + j, 0) for j in range(no)]
    p0 = [int(y) % d for y in p0]
    z = {j: (int(syndrome[j]) - law.offset.get(j, 0)) % d for j in range(nd)}
    k: dict = {}
    for row in law.basis:                       # reduced row echelon form, detectors first
        p = min(row)
        if p < nd and z[p]:
            sparse.dict_add(k, row, z[p], d)
    if any((k.get(j, 0) - z[j]) % d for j in range(nd)):
        return p0, True, 0
    diff = [(law.offset.get(nd + j, 0) + k.get(nd + j, 0) - p0[j]) % d for j in range(no)]
    zero_on_detectors = [row for row in law.basis if min(row) >= nd]
    for row in zero_on_detectors:
        f = diff[min(row) - nd]
        for t, y in row.items():
            diff[t - nd] = (diff[t - nd] - f * y) % d
    return [(a + b) % d for a, b in zip(p0, diff)], False, len(zero_on_detectors)


def random_faults(model, circuit, rng, d, most=3):
    n_gates = len(model.noise_code)
    return [(g, gate_paulis(circuit, model, g, rng, d)) for g in rng.integers(n_gates, size=int(rng.integers(1, most + 1)))]


def solve(vectors, x, d):
    """Coefficients a with sum a_l vectors[l] = x over F_d (dicts), or None."""
    pivots: dict = {}
    for i, v in enumerate(vectors):
        v, tag = {t: y % d for t, y in v.items() if y % d}, {i: 1}
        while v:
            p = min(v)
            if p not in pivots:
                inv = pow(v[p], -1, d)
                pivots[p] = ({t: y * inv % d for t, y in v.items()}, {j: y * inv % d for j, y in tag.items()})
                break
            s = -v[p]
            sparse.dict_add(v, pivots[p][0], s, d)
            sparse.dict_add(tag, pivots[p][1], s, d)
    x, out = {t: y % d for t, y in x.items() if y % d}, {}
    while x:
        p = min(x)
        if p not in pivots:
            return None
        s = x[p]
        sparse.dict_add(x, pivots[p][0], -s, d)
        sparse.dict_add(out, pivots[p][1], s, d)
    return out


# ------------------------------------------------------------------------------ the statevector oracle
def check_with_oracle(circuit, model, corrector, faults, rng, seen):
    """
    Every syndrome of one fault set against the statevector law with the faults forced: the
    syndrome has probability d**-(dim K - rank) or 0 (`outside`, the prediction is p0), the
    observables given it are uniform on d**rank points, and the prediction is the point of that
    support whose difference from p0 is lexicographically least. Half the shots take p0 = F_L,
    and also the default p0, the other half a random p0.
    """
    an = model.analysis
    d, nd, no = an.dimension, an.num_detectors, an.num_observables
    coefficients = fault_rows(model, unit_rows(model), faults)
    forced = sorted((sv.Fault(int(model.noise_instruction[g]), q, x, z) for g, p in faults for q, x, z in p),
                    key=lambda f: f.after)
    joint = sv.detector_law(circuit, forced, with_noise=False, reference="zero")
    syndromes = np.array(list(itertools.product(range(d), repeat=nd)), dtype=np.int64)
    F, T = totals(model, coefficients)
    dim_k = len(an.law(F, T).basis)
    shots = len(syndromes)
    p0 = rng.integers(d, size=(shots, no))
    p0[: shots // 2] = [F.get(nd + j, 0) for j in range(no)]
    got = corrector.correct(syndromes, hypothesis([coefficients] * shots), first_order=p0)
    default = corrector.correct(syndromes, hypothesis([coefficients] * shots))
    assert np.array_equal(default.predictions[: shots // 2], got.predictions[: shots // 2])
    for i, s in enumerate(syndromes):
        cond = joint[tuple(int((a + b) % d) for a, b in zip(s, an.reference[:nd]))]
        total = cond.sum()
        if total < 1e-9:
            assert got.outside[i] and got.rank[i] == 0 and not got.lossy[i]
            assert np.array_equal(got.predictions[i], p0[i])
            seen["outside"] += 1
            continue
        assert not got.outside[i], (faults, s)
        rank = int(got.rank[i])
        assert got.lossy[i] == (rank > 0)
        assert abs(total - float(d) ** -(dim_k - rank)) < 1e-9, (faults, s)
        support = np.argwhere(cond > 1e-9)
        assert len(support) == d ** rank
        assert np.allclose(cond[tuple(support.T)], total / len(support))
        shifts = (support - an.reference[nd:]) % d
        best = min(shifts.tolist(), key=lambda p: [(a - b) % d for a, b in zip(p, p0[i])])
        assert got.predictions[i].tolist() == best, (faults, s.tolist(), p0[i])
        seen["lossy" if rank else "determined"] += 1
        seen["p0_in_support"] += p0[i].tolist() in shifts.tolist()


@pytest.mark.parametrize("d", SMALL)
def test_conditional_law_is_the_statevector_law(d):
    """Random sets of one to three faults, of every channel, on the oracle circuits. d = 3 checks the phases mod 9."""
    rng = np.random.default_rng(700 + d)
    n_sets = {3: 10, 5: 5, 7: 3}[d]
    seen = dict(lossy=0, determined=0, outside=0, p0_in_support=0)
    cases = [(c, 1) for c in oracle_circuits(d)] + [(circuits.magic_protocol(d), 2), (circuits.reset_reuse(d), 2)]
    for circ, k in cases:
        circuit, model = with_observables(circ, k, rng=np.random.default_rng(d))
        corrector = ExactCorrector(model)
        for _ in range(n_sets):
            check_with_oracle(circuit, model, corrector, random_faults(model, circuit, rng, d), rng, seen)
    assert min(seen.values()) >= 1, seen


@pytest.mark.parametrize("d", SMALL)
def test_faults_of_different_mechanisms_combine(d):
    """
    Two faults of different noise gates that rotate a common axis. Their offset has the cross
    term lam sum_g sigma_g T1_g T2_g img_g, and their coin space is that of the summed T: here
    each fault alone leaves the readout lossy, and the pair has a smaller coin space than the
    two together, so the law of the pair is not made of the laws of its faults. The corrector
    takes the whole hypothesis at once and matches the statevector on every syndrome.
    """
    rng = np.random.default_rng(90 + d)
    seen = dict(lossy=0, determined=0, outside=0, p0_in_support=0)
    found = {}
    for circ in (circuits.hidden(d), circuits.magic_protocol(d)):
        found[circ.name] = 0
        circuit, model = with_observables(circ)
        an = model.analysis
        corrector = ExactCorrector(model)
        by_row = {r: (int(g), int(q), int(k)) for (g, q, k), r in unit_rows(model).items()}
        for r1, r2 in itertools.combinations(range(model.num_rows), 2):
            (g1, q1, k1), (g2, q2, k2) = by_row[r1], by_row[r2]
            if g1 == g2 or not any(g in model.tau(r2) and an.img(g) for g in model.tau(r1)):
                continue
            for c2 in range(1, d):
                singles = [an.law(*totals(model, {r1: 1})), an.law(*totals(model, {r2: c2}))]
                pair = an.law(*totals(model, {r1: 1, r2: c2}))
                if len(pair.basis) >= len(magic._row_reduce(singles[0].basis + singles[1].basis, d)):
                    continue
                faults = [(g1, ((q1, 1 - k1, k1),)), (g2, ((q2, c2 * (1 - k2), c2 * k2),))]
                check_with_oracle(circuit, model, corrector, faults, rng, seen)
                found[circ.name] += 1
                break
            if found[circ.name] == 3:
                break
    assert min(found.values()) == 3 and seen["determined"] >= 1, (found, seen)


@pytest.mark.parametrize("d, seed", [(3, 155), (5, 15), (7, 155)])
def test_one_read_fault_can_change_the_prediction(d, seed):
    """
    One rotating fault, of a row that the lines read, whose law is a plain shift with an
    observable part other than F_L: by (6.3) its offset is c A + c**2 B', and here B' reaches the
    observable. The exact correction of that one fault predicts the value the statevector gives,
    and the first-order prediction F_L is wrong, so a change of prediction does not need two
    read faults (section 14.4 of the note).
    """
    circuit, model = with_observables(circuits.compute_uncompute(d, seed), 1)
    an = model.analysis
    nd, no = an.num_detectors, an.num_observables
    corrector = ExactCorrector(model)
    read = set()
    for i in range(len(corrector.lines.mechanisms)):
        read |= set(corrector.line_rows(i))
    found = 0
    for r in sorted(read):
        if not any(an.img(g) for g in model.tau(r)):
            continue
        F, T = totals(model, {r: 1})
        law = an.law(F, T)
        first_order = [F.get(nd + j, 0) for j in range(no)]
        if law.basis or [law.offset.get(nd + j, 0) for j in range(no)] == first_order:
            continue
        g, q, kind = int(model.fault_gate[r]), int(model.fault_qudit[r]), int(model.fault_kind[r])
        fault = sv.Fault(int(model.noise_instruction[g]), q, 1 - kind, kind)
        joint = sv.detector_law(circuit, [fault], with_noise=False)
        support = np.argwhere(joint > 1e-9)
        assert len(support) == 1
        syndrome, truth = support[0][:nd], support[0][nd:].tolist()
        got = corrector.correct(syndrome[None, :], hypothesis([{r: 1}]), first_order=np.array([first_order]))
        assert not got.outside[0] and not got.lossy[0]
        assert got.predictions[0].tolist() == truth != first_order, (r, truth, first_order)
        found += 1
    assert found >= 1


# ------------------------------------------------------------------------------ every d
def batch(model, rng, shots, most=4):
    """Random hypotheses and syndromes: half in the support of the hypothesis, half random."""
    an = model.analysis
    d, nd = an.dimension, an.num_detectors
    per_shot, syn = [], np.zeros((shots, nd), dtype=np.int64)
    for i in range(shots):
        rows = rng.choice(model.num_rows, size=int(rng.integers(1, most + 1)), replace=False)
        c = {int(r): int(rng.integers(1, d)) for r in rows}
        per_shot.append(c)
        if i % 2:
            syn[i] = rng.integers(d, size=nd) * (rng.random(nd) < 0.3)
        else:
            law = an.law(*totals(model, c))
            x = dict(law.offset)
            for row in law.basis:
                sparse.dict_add(x, row, int(rng.integers(d)), d)
            syn[i] = [x.get(j, 0) for j in range(nd)]
    return per_shot, syn


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_kernel_is_the_reference_at_every_d(d):
    """The batch kernel equals the Python reference on `MagicAnalysis.law`, at small and large primes."""
    rng = np.random.default_rng(31 + d % 1000)
    seen = dict(lossy=0, determined=0, outside=0)
    for circ, k in [(circuits.reset_reuse(d), 2), (circuits.phase_axis(d), 1), (circuits.magic_protocol(d), 1),
                    (circuits.worked_example(d), 1)]:
        _, model = with_observables(circ, k)
        per_shot, syn = batch(model, rng, 60)
        p0 = rng.integers(d, size=(60, model.analysis.num_observables))
        for first in (None, p0):
            got = ExactCorrector(model).correct(syn, hypothesis(per_shot), first_order=first)
            for i, c in enumerate(per_shot):
                pred, out, rank = reference(model, syn[i], c, None if first is None else p0[i])
                assert (got.predictions[i].tolist(), bool(got.outside[i]), int(got.rank[i])) == (pred, out, rank)
                seen["outside" if out else "lossy" if rank else "determined"] += 1
    assert min(seen.values()) >= 10, seen


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_memory_readout_is_determined_and_the_same_at_every_d(d):
    """
    The repetition memory with a T layer: the coin rows of faults next to the T gates never reach
    the observable, so every hypothesis whose law is a plain shift determines the readout, and the
    kernel predicts what the law says, at every d.
    """
    circuit = noisy_memory(d, 5, 4)
    model = magic.model(circuit)
    an = model.analysis
    rng = np.random.default_rng(5)
    per_shot, syn = [], []
    for _ in range(200):
        rows = rng.choice(model.num_rows, size=int(rng.integers(1, 4)), replace=False)
        c = {int(r): int(rng.choice([1, d - 1])) for r in rows}
        law = an.law(*totals(model, c))
        if law.basis:
            continue
        per_shot.append(c)
        syn.append([law.offset.get(j, 0) for j in range(an.num_detectors)])
    got = ExactCorrector(model).correct(np.array(syn), hypothesis(per_shot))
    assert not got.outside.any() and not got.lossy.any() and len(per_shot) > 100
    for i, c in enumerate(per_shot):
        assert got.predictions[i].tolist() == reference(model, syn[i], c)[0]


# ------------------------------------------------------------------------------ reading a decoder
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_lines_read_as_the_coefficients_of_the_fault(d):
    """
    A fault c of one mechanism and a point x of its law: x written on the lines of the mechanism
    reads back as c, when (R1) the A_i of the mechanism are independent and (R2) span{A} meets
    span{B, w} only in 0. Any way of writing x on the lines reads the same, since the reading is
    linear. Table mechanisms fire the rows of their table.
    """
    rng = np.random.default_rng(11 + d % 1000)
    checked, skipped, tables = 0, 0, 0
    for circ, merge in [(circuits.phase_axis(d), False), (circuits.reset_reuse(d), False),
                        (circuits.magic_protocol(d), True), (circuits.worked_example(d), True)]:
        circuit, _ = with_observables(circ, 1, rng=np.random.default_rng(3))
        model = magic.model(circuit, merge=merge)
        corrector = ExactCorrector(model)
        lines = corrector.lines
        an = model.analysis
        by_mechanism: dict = {}
        for i, m in enumerate(lines.line_mechanism):
            by_mechanism.setdefault(int(m), []).append(i)
        for m, members in by_mechanism.items():
            first, last = int(model.generator_ptr[m]), int(model.generator_ptr[m + 1])
            rows = [(model.f(r), {g: y for g, y in model.tau(r).items() if an.img(g)}) for r in range(first, last)]
            a_rows, others = magic._support_parts(rows, d, an.lam, lambda g: (
                int(an.axis_sign[g]), int(an.axis_phase[g]), an.img(g), an.kappa(g)))
            rank_a, rank_o = len(magic._row_reduce(a_rows, d)), len(magic._row_reduce(others, d))
            if rank_a < len(a_rows) or len(magic._row_reduce(a_rows + others, d)) < rank_a + rank_o:
                skipped += 1
                continue
            table = model.table(m)
            for _ in range(3):
                if table is None:
                    c = {first + i: int(y) for i, y in enumerate(rng.integers(d, size=last - first)) if y}
                else:
                    key = table.coefficients[int(rng.integers(len(table.coefficients)))]
                    c = {first + i: int(y) % d for i, y in enumerate(key) if y % d}
                    tables += 1
                if not c:
                    continue
                law = an.law(*totals(model, c))
                x = dict(law.offset)
                for row in law.basis:
                    sparse.dict_add(x, row, int(rng.integers(d)), d)
                powers = solve([lines.mechanisms[i].generators[0] for i in members], x, d)
                assert powers is not None, (m, c)
                order = list(powers)
                hyp = corrector.read_lines(np.array([0, len(order)]), np.array([members[i] for i in order]),
                                           np.array([powers[i] for i in order]))
                assert dict(zip(hyp.row.tolist(), hyp.coefficient.tolist())) == c, (m, c)
                checked += 1
    assert checked >= 40 and tables >= 3, (checked, skipped, tables)


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_t_free_circuit_gives_the_first_order_prediction(d):
    """
    Without T gates, lines fired with any powers read as a hypothesis whose total F is their sum.
    When its detector part is the syndrome, the prediction is its observable part, the
    first-order prediction; otherwise the shot is outside and keeps p0. Nothing is lossy.
    """
    circuit = noisy_memory(d, 5, 4, magic_layer=False)
    model = magic.model(circuit)
    assert len(model.tau_axis) == 0
    corrector = ExactCorrector(model)
    lines = corrector.lines
    an = model.analysis
    nd, no = an.num_detectors, an.num_observables
    rng = np.random.default_rng(2)
    shots = 300
    ptr = np.zeros(shots + 1, dtype=np.int64)
    fired, powers, syn, first = [], [], np.zeros((shots, nd), dtype=np.int64), np.zeros((shots, no), dtype=np.int64)
    for i in range(shots):
        k = int(rng.integers(0, 5))
        ls = rng.integers(len(lines.mechanisms), size=k)
        ps = rng.integers(-3 * d, 3 * d, size=k)
        total: dict = {}
        for line, p in zip(ls, ps):
            sparse.dict_add(total, lines.mechanisms[line].generators[0], int(p), d)
        fired += ls.tolist()
        powers += ps.tolist()
        ptr[i + 1] = len(fired)
        syn[i] = [total.get(j, 0) for j in range(nd)]
        first[i] = [total.get(nd + j, 0) for j in range(no)]
        if i % 3 == 2:
            syn[i, int(rng.integers(nd))] += 1
    hyp = corrector.read_lines(ptr, np.array(fired, dtype=np.int64), np.array(powers, dtype=np.int64))
    p0 = rng.integers(d, size=(shots, no))
    got = corrector.correct(syn, hyp, first_order=p0)
    explained = np.arange(shots) % 3 != 2
    assert np.array_equal(got.outside, ~explained) and not got.lossy.any()
    assert np.array_equal(got.predictions[explained], first[explained])
    assert np.array_equal(got.predictions[~explained], p0[~explained])
    assert np.array_equal(corrector.correct(syn, hyp).predictions, first)


# ------------------------------------------------------------------------------ refusals
def test_syndromes_are_read_mod_d_in_any_dtype():
    """Unsigned, negative and unreduced syndromes give the result of their residues."""
    d = 5
    _, model = with_observables(circuits.magic_protocol(d))
    per_shot, syn = batch(model, np.random.default_rng(4), 40)
    corrector = ExactCorrector(model)
    want = corrector.correct(syn, hypothesis(per_shot))
    for other in (syn.astype(np.uint8), syn.astype(np.uint64) + np.uint64(3 * d), syn - 2 * d, syn.astype(float)):
        got = corrector.correct(other, hypothesis(per_shot))
        assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_bad_inputs_raise():
    d = 5
    _, model = with_observables(circuits.worked_example(d))
    corrector = ExactCorrector(model)
    nd, no = model.analysis.num_detectors, model.analysis.num_observables
    good = hypothesis([{0: 1}])
    with pytest.raises(TypeError, match="MagicModel"):
        ExactCorrector(model.analysis)
    with pytest.raises(ValueError, match="syndromes has shape"):
        corrector.correct(np.zeros((1, nd + 1)), good)
    with pytest.raises(ValueError, match="the hypothesis has 1 shots"):
        corrector.correct(np.zeros((2, nd)), good)
    with pytest.raises(ValueError, match="rows must lie"):
        corrector.correct(np.zeros((1, nd)), hypothesis([{model.num_rows: 1}]))
    with pytest.raises(ValueError, match="shot_ptr must start at 0"):
        corrector.correct(np.zeros((1, nd)), Hypothesis(np.array([1, 1]), np.array([0]), np.array([1])))
    with pytest.raises(ValueError, match="entries"):
        corrector.correct(np.zeros((1, nd)), Hypothesis(np.array([0, 1]), np.array([0]), np.array([1, 2])))
    with pytest.raises(ValueError, match="first_order has shape"):
        corrector.correct(np.zeros((1, nd)), good, first_order=np.zeros((1, no + 1)))
    with pytest.raises(ValueError, match="named line -1.*not compiled on this corrector's first-order model"):
        corrector.read_lines(np.array([0, 1]), np.array([-1]), np.array([1]))
    with pytest.raises(ValueError, match="line indices"):
        corrector.read_lines(np.array([0, 1]), np.array([len(corrector.lines.mechanisms)]), np.array([1]))
    with pytest.raises(IndexError, match="out of range"):
        corrector.line_rows(len(corrector.lines.mechanisms))
    with pytest.raises(TypeError, match="GeneratorLineModel"):
        ExactCorrector(model, lines=model)
    other = with_observables(circuits.worked_example(7))[1].to_generator_lines(approximate=True)
    with pytest.raises(ValueError, match="not its first-order lines"):
        magic.compile_corrector(model, lines=other)

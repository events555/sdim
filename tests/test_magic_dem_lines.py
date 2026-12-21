"""
Tests of the line forms for decoders (section 21 of `sdim/tableau/MAGIC.md`, `sdim._magic_lines`).

The laws of the Clifford records are checked against the statevector at q = 3, 5, 7. The split of a
record into lines is checked as an identity of exact laws: the product of the laws of the lines
against the record's law, on dense arrays over the span of the record, at q = 2, 3, 5, 7. Text at
q = 2 is checked against xtim's own text, stored under `tests/testdata/xtim/`, and against Stim's DEM
for Clifford circuits. The closed forms are checked at q = 65537, 1000003 and 2147483629.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import magic
from sdim import _magic_lines as ml
from sdim.dem import line_probability
from sdim.magic import PostselectFault

from . import _magic_circuits as circuits
from . import _magic_reference as ref
from . import _statevector as sv
from .test_magic_model import noisy, oracle_circuits

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)
TESTDATA = Path(__file__).parent / "testdata" / "xtim"


# ------------------------------------------------------------------------------ exact laws on a span
def _coords(vec: dict, basis: list, d: int) -> tuple:
    """The coordinates of a vector of the span of `basis` (RREF, smallest-target pivots)."""
    c = tuple(vec.get(min(row), 0) % d for row in basis)
    back: dict = {}
    for a, row in zip(c, basis):
        ml._add(back, row, a, d)
    assert back == {t: y % d for t, y in vec.items() if y % d}, "vector outside the span"
    return c


def line_law(vec: dict, pi: float, basis: list, d: int) -> np.ndarray:
    """The law of one line on the span: with probability pi a uniform multiple of vec (pi may be negative)."""
    k = len(basis)
    law = np.zeros((d,) * k)
    c = _coords(vec, basis, d)
    law[(0,) * k] += 1 - pi
    for a in range(d):
        law[tuple(a * x % d for x in c)] += pi / d
    return law


def convolve(a: np.ndarray, b: np.ndarray, d: int) -> np.ndarray:
    """The law of the sum of two independent variables on F_q^k, by the Fourier transform."""
    return np.real(np.fft.ifftn(np.fft.fftn(a) * np.fft.fftn(b)))


def product_law(lines, basis, d) -> np.ndarray:
    k = len(basis)
    law = np.zeros((d,) * k)
    law[(0,) * k] = 1.0
    for vec, pi in lines:
        law = convolve(law, line_law(vec, pi, basis, d), d)
    return law


def coset_law(p: float, offset: dict, W: list, basis: list, d: int, spread: bool = False) -> np.ndarray:
    """(1 - p) at 0 plus p uniform on offset + W, or on (F_q^* offset) + W with `spread`."""
    k = len(basis)
    law = np.zeros((d,) * k)
    law[(0,) * k] = 1 - p
    scales = range(1, d) if spread else (1,)
    points = []
    for s in scales:
        for coeffs in itertools.product(range(d), repeat=len(W)):
            vec: dict = {}
            ml._add(vec, offset, s, d)
            for a, w in zip(coeffs, W):
                ml._add(vec, w, a, d)
            points.append(_coords(vec, basis, d))
    for c in points:
        law[c] += p / len(points)
    return law


def record_lines(rec: ml.CliffordRecord, n_det: int, d: int, cutoff=None):
    lines, dropped = ml._record_patterns(rec, n_det, d, cutoff)
    if rec.has_offset:
        pi = ml.offset_line_probability(rec.probability, d, rec.v)
    else:
        pi = ml.exact_line_probability(rec.probability, d, rec.v)
    return [(v, pi) for v in lines], dropped


def span_basis(rec: ml.CliffordRecord, d: int) -> list:
    return ml._rref([rec.offset] + list(rec.basis), d)


def random_record(rng, d: int, n: int, v: int, offset: bool, p: float) -> ml.CliffordRecord:
    """A record with a random coin space of dimension v on n targets, and an offset outside it or not."""
    while True:
        rows = [{t: int(rng.integers(0, d)) for t in range(n)} for _ in range(v + 1)]
        rows = [{t: y for t, y in r.items() if y} for r in rows]
        basis = ml._rref(rows[:v], d)
        if len(basis) != v:
            continue
        off = ml._reduce(rows[v], basis, d) if offset else {}
        if offset and not off:
            continue
        return ml.CliffordRecord(0, 0, p, off, basis, ("X0",), "test")


# ------------------------------------------------------------------------------ the split of one record
@pytest.mark.parametrize("d", (2,) + SMALL)
def test_split_without_offset_is_exact(d):
    """
    (21.2): the (q**v - 1) / (q - 1) lines of W at 1 - (1 - p)**(q**(1 - v)) have exactly the law
    (1 - p) delta_0 + p U(W).
    """
    rng = np.random.default_rng(d)
    for v in (1, 2, 3):
        for p in (0.003, 0.2):
            rec = random_record(rng, d, 5, v, False, p)
            lines, dropped = record_lines(rec, 5, d)
            assert dropped == 0 and len(lines) == (d ** v - 1) // (d - 1)
            basis = span_basis(rec, d)
            got = product_law(lines, basis, d)
            want = coset_law(p, {}, rec.basis, basis, d)
            assert np.max(np.abs(got - want)) < 1e-13, (v, p)


@pytest.mark.parametrize("d", (2,) + SMALL)
def test_split_with_offset_and_its_omitted_lines(d):
    """
    (21.4), (21.5): the q**v lines through c + w at the offset probability, with the lines of W at
    the (negative) omitted probability, have exactly the law with the offset spread over its
    non-zero multiples, which is the law itself at q = 2. Without the omitted lines the law is
    right to first order: the error is below a constant times p**2.
    """
    rng = np.random.default_rng(10 + d)
    for v in (1, 2):
        for p in (0.003, 0.05):
            rec = random_record(rng, d, 5, v, True, p)
            lines, _ = record_lines(rec, 5, d)
            assert len(lines) == d ** v
            omitted = ml.omitted_line_probability(p, d, v)
            assert omitted <= 0 and abs(omitted) < 2 * p * p
            basis = span_basis(rec, d)
            w_lines = [(ml._combine(rec.basis, c, d), omitted) for c in ml._projective_points(v, d)]
            got = product_law(lines + w_lines, basis, d)
            spread = coset_law(p, rec.offset, rec.basis, basis, d, spread=True)
            assert np.max(np.abs(got - spread)) < 1e-13, (v, p)
            if d == 2:
                assert np.max(np.abs(got - coset_law(p, rec.offset, rec.basis, basis, d))) < 1e-13
            first_order = product_law(lines, basis, d)
            assert np.max(np.abs(first_order - spread)) < 4 * p * p


def test_offset_probability_reduces_to_xtim_at_q2():
    """At q = 2 half of the line probabilities are xtim's q and qW (erasure_q in xtim's dem_solve_channel.cpp)."""
    for p in (1e-4, 0.003, 0.02, 0.2):
        for v in (1, 2, 5):
            l1, l2 = math.log1p(-p), math.log1p(-2 * p)
            x = -math.expm1(l2 * 2.0 ** -v) / 2
            qw = -math.expm1((2 * l1 - l2) * 2.0 ** -v) / 2
            assert ml.offset_line_probability(p, 2, v) / 2 == pytest.approx(x, rel=1e-14)
            assert ml.omitted_line_probability(p, 2, v) / 2 == pytest.approx(qw, rel=1e-12)
            pure = -math.expm1(l1 * 2.0 ** (1 - v)) / 2
            assert ml.exact_line_probability(p, 2, v) / 2 == pytest.approx(pure, rel=1e-14)


@pytest.mark.parametrize("d", LARGE)
def test_closed_forms_at_large_q(d):
    """
    The closed forms at large q: a line of an offset law moves along its line with probability
    about p / q**v, the omitted lines are negative and of order p**2 / q**(v - 1), and a rank-1
    record is its own line. Nothing is enumerated.
    """
    for p in (1e-3, 0.1):
        assert ml.exact_line_probability(p, d, 1) == p
        assert ml.exact_line_probability(p, d, 2) == pytest.approx(-math.expm1(math.log1p(-p) / d), rel=1e-12)
        for v in (1, 2):
            pi = ml.offset_line_probability(p, d, v)
            s = p * d / (d - 1)
            assert pi == pytest.approx(-math.expm1(math.log1p(-s) / d ** v), rel=1e-12)
            assert pi * (d - 1) / d == pytest.approx(p / d ** v, rel=2 * p)
            om = ml.omitted_line_probability(p, d, v)
            assert om <= 0 and abs(om) <= p * p / d ** (v - 1)


# ------------------------------------------------------------------------------ cutoff, dropped mass, budget
@pytest.mark.parametrize("d", (2, 3, 5))
def test_cutoff_keeps_the_light_lines_and_reports_the_rest(d):
    """
    A cutoff t keeps exactly the lines of the exact split that touch at most t detectors (an
    observable-only line touches none), and the dropped mass is p (q - 1) / q**v per dropped line
    without an offset and p / q**v with one, which at q = 2 is xtim's p / 2**v per pattern.
    """
    rng = np.random.default_rng(20 + d)
    n_det = 4
    for offset in (False, True):
        for v in (2, 3):
            rec = random_record(rng, d, 6, v, offset, 0.01)
            full, _ = ml._record_patterns(rec, n_det, d, None)
            for t in (0, 1, 2, 3):
                kept, n_dropped = ml._record_patterns(rec, n_det, d, t)
                want = [x for x in full if sum(1 for j in x if j < n_det) <= t]
                assert sorted(map(ml._key, kept)) == sorted(map(ml._key, want))
                assert n_dropped == len(full) - len(kept)
                assert len(full) <= ml._pattern_candidates(rec, n_det, d, None)
            form = ml._build(ml._Split(d, n_det, 2, [], [], [rec]), cutoff=1, erasure=False, max_lines=10 ** 6,
                             approximate=False)
            kept, n_dropped = ml._record_patterns(rec, n_det, d, 1)
            each = 0.01 / d ** v if offset else 0.01 * (d - 1) / d ** v
            assert form.dropped_mass == pytest.approx(n_dropped * each, rel=1e-12)
            assert form.record_kept == [len(kept)]


def rotating_circuit(d, rank2=True):
    """One qudit in |+>, T, a noise gate, T_INV, read in X: the X part of the noise rotates the axis."""
    c = sdim.Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("T", 0)
    if rank2:
        c.add_gate("N1", 0, prob=0.01)
    else:
        c.add_gate("N1", 0, prob=0.01, noise_channel="f")
    c.add_gate("T_INV", 0)
    c.add_gate("CNOT", 1, 0)
    c.add_gate("T", 0)
    c.add_gate("M_X", 1)
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    return c


@pytest.mark.parametrize("d", LARGE)
def test_budget_refuses_by_count_at_large_q(d):
    """
    At large q a rotating depolarizing gate has q**2 - 1 alternatives. The pattern and erasure
    forms refuse before enumerating them, naming the count and the forms that do not grow with q,
    and the first-order generator lines of the same model are built in no time.
    """
    circuit = rotating_circuit(d)
    with pytest.raises(ValueError, match=f"read {d * d - 1} channel alternatives"):
        ml.pattern_lines(circuit)
    with pytest.raises(ValueError, match="to_generator_lines"):
        ml.erasure_lines(circuit)
    lines = magic.model(circuit).to_generator_lines(approximate=True)
    assert len(lines.mechanisms) >= 1


def test_budget_on_candidate_lines_names_the_count():
    """A record of dimension v has (q**v - 1) / (q - 1) lines, and the refusal names the total."""
    d = 7
    rng = np.random.default_rng(5)
    rec = random_record(rng, d, 8, 4, False, 0.01)
    split = ml._Split(d, 8, 0, [], [], [rec])
    with pytest.raises(ValueError, match=f"needs {(d ** 4 - 1) // (d - 1)} lines"):
        ml._build(split, cutoff=None, erasure=False, max_lines=100, approximate=False)
    assert ml._build(split, cutoff=None, erasure=True, max_lines=100, approximate=False).num_clifford_faults == 1


# ------------------------------------------------------------------------------ records of real circuits
def _pauli_of(model, m, coefficients, d):
    """The Pauli ((qudit, x, z), ...) of one alternative of a one-gate mechanism."""
    qudits, coord_of_row, _ = ml._gate_layout(model, m)
    coords = [0] * (2 * len(qudits))
    for c, k in zip(coefficients, coord_of_row):
        coords[k] = (coords[k] + c) % d
    return tuple((nu, coords[2 * i], coords[2 * i + 1]) for i, nu in enumerate(qudits))


@pytest.mark.parametrize("d", SMALL)
def test_record_laws_are_the_statevector_laws(d):
    """
    Each Clifford record of a circuit with noise at every place has the law of the statevector
    when one of its alternatives is forced: the support of the oracle, shifted from the
    noiseless values, is the coset offset + W, and the law is flat on it. The alternatives of a
    record all have this law.
    """
    rng = np.random.default_rng(d)
    checked = 0
    for circ in oracle_circuits(d)[:4]:
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        an = model.analysis
        split = ml.split_records(model)
        for rec in rng.permutation(split.records)[:5]:
            want = set()
            for coeffs in itertools.product(range(d), repeat=rec.v):
                vec = dict(rec.offset)
                for a, w in zip(coeffs, rec.basis):
                    ml._add(vec, w, a, d)
                want.add(tuple((vec.get(j, 0) + int(an.reference[j])) % d for j in range(an.num_targets)))
            alts = {a.name: a for a in ml.alternatives(model, rec.mechanism)}
            for name in rec.alternatives[:2]:
                pauli = _pauli_of(model, rec.mechanism, alts[name].coefficients, d)
                gate = int(model.source_gate[int(model.source_ptr[rec.mechanism])])
                forced = [sv.Fault(int(model.noise_instruction[gate]), nu, x, z) for nu, x, z in pauli]
                law = sv.detector_law(circuit, forced, with_noise=False, reference="zero")
                support, flat = ref.law_support(law)
                assert flat and support == want, (circ.name, rec.index, name)
                checked += 1
    assert checked >= 20


@pytest.mark.parametrize("d", (3, 5))
def test_records_of_the_weighted_gates_are_the_statevector_laws(d):
    """
    The records of circuits with CCZ, CS, CH and TPP (section 16 of the note), whose axes carry
    weights, have the statevector's law for every alternative, and both line forms write them.
    """
    from .test_magic_gates import _magic_cases
    checked = 0
    for name, circuit in _magic_cases(d):
        model = magic.model(circuit, merge=False)
        an = model.analysis
        split = ml.split_records(model)
        assert split.records, name
        for rec in split.records:
            want = set()
            for coeffs in itertools.product(range(d), repeat=rec.v):
                vec = dict(rec.offset)
                for a, w in zip(coeffs, rec.basis):
                    ml._add(vec, w, a, d)
                want.add(tuple((vec.get(j, 0) + int(an.reference[j])) % d for j in range(an.num_targets)))
            alts = {a.name: a for a in ml.alternatives(model, rec.mechanism)}
            gate = int(model.source_gate[int(model.source_ptr[rec.mechanism])])
            for alt in rec.alternatives:
                pauli = _pauli_of(model, rec.mechanism, alts[alt].coefficients, d)
                forced = [sv.Fault(int(model.noise_instruction[gate]), nu, x, z) for nu, x, z in pauli]
                law = sv.detector_law(circuit, forced, with_noise=False, reference="zero")
                support, flat = ref.law_support(law)
                assert flat and support == want, (name, rec.index, alt)
                checked += 1
        assert ml.erasure_lines(circuit).num_clifford_faults == len(split.records)
        assert ml.pattern_lines(circuit, clifford_cutoff=None).text()
    assert checked >= 40


@pytest.mark.parametrize("d", SMALL)
def test_pattern_lines_of_circuits_are_exact_per_record(d):
    """On the records of real circuits, the exact split (no offset) and the offset split hold as above."""
    checked = {False: 0, True: 0}
    for circ in oracle_circuits(d)[:3] + [circuits.magic_protocol(d)]:
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        n_det = model.analysis.num_detectors
        for rec in ml.split_records(model).records[:12]:
            lines, _ = record_lines(rec, n_det, d)
            basis = span_basis(rec, d)
            if len(basis) > 3:
                continue
            got = product_law(lines, basis, d)
            if rec.has_offset:
                om = ml.omitted_line_probability(rec.probability, d, rec.v)
                got = product_law(lines + [(ml._combine(rec.basis, c, d), om)
                                           for c in ml._projective_points(rec.v, d)], basis, d)
            want = coset_law(rec.probability, rec.offset, rec.basis, basis, d, spread=rec.has_offset)
            assert np.max(np.abs(got - want)) < 1e-13
            checked[rec.has_offset] += 1
    assert checked[False] >= 3 and checked[True] >= 3


@pytest.mark.parametrize("d", SMALL)
def test_erasure_lines_are_the_records(d):
    """
    The erasure form writes each record's own law: its offset and the RREF basis of W, at the
    record's probability. Read back, offset + span(gens) is the statevector's support (above), and
    the Pauli lines are those of the pattern form.
    """
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    er = ml.erasure_lines(circuit)
    pl = ml.pattern_lines(circuit, clifford_cutoff=None)
    split = ml.split_records(magic.model(circuit, merge=False))
    assert er.num_clifford_faults == len(split.records) > 0
    # The pattern form joins the records of one channel with the same spread law (X and X^2 before a T).
    spread = {(r.mechanism, tuple(map(ml._key, r.basis)), ml._key(ml._normalized(r.offset, d))) for r in split.records}
    assert pl.num_clifford_faults == len(spread) < er.num_clifford_faults
    assert math.fsum(r.probability for r in pl.records) == pytest.approx(math.fsum(r.probability for r in er.records))
    n_det = er.dem.num_detectors
    text = er.text()
    for rec in er.records:
        body = (" " + ml._targets_sdim(rec.offset, n_det) if rec.offset else "")
        body += "".join(" | " + ml._targets_sdim(b, n_det) for b in rec.basis)
        assert f"ERASURE({rec.probability!r}){body} # clifford:f{rec.index}" in text
    pauli = [(ml._key(m.generators[0]), m.probability) for m, r in zip(pl.dem.mechanisms, pl.line_record) if r < 0]
    assert pauli == [(ml._key(m.generators[0]), m.probability) for m in er.dem.mechanisms]


@pytest.mark.parametrize("d", SMALL)
def test_text_at_odd_q_reads_back_as_an_sdim_model(d, tmp_path):
    """The text at q > 2 is sdim's DEM syntax: read_from_file gives the same lines, with the record tags as sources."""
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    form = ml.pattern_lines(circuit, clifford_cutoff=None)
    path = tmp_path / "lines.qdem"
    path.write_text(form.text())
    back = sdim.dem.DetectorErrorModel.read_from_file(path)
    assert len(back.mechanisms) == len(form.dem.mechanisms)
    for a, b in zip(sorted(back.mechanisms, key=lambda m: (m.source, ml._key(m.generators[0]))),
                    sorted(form.dem.mechanisms, key=lambda m: (m.source, ml._key(m.generators[0])))):
        assert a.generators == b.generators and a.probability == b.probability


# ------------------------------------------------------------------------------ independent split of a channel
@pytest.mark.parametrize("d", (2, 3, 5))
def test_solve_channel_recovers_independent_lines(d):
    """
    A channel that is a product of lines is split back into those lines exactly (section 21.6). A
    uniform law on the non-zero points of a subgroup gets sdim.dem's line probability, and a channel
    that is not a product gets None.
    """
    rng = np.random.default_rng(30 + d)
    basis = [{0: 1}, {1: 1, 3: 1}]
    for _ in range(4):
        lines = [(ml._combine(basis, c, d), float(rng.uniform(0.001, 0.05))) for c in ml._projective_points(2, d)]
        law = product_law(lines, basis, d)
        shifts = {}
        for c in itertools.product(range(d), repeat=2):
            if any(c):
                shifts[ml._key(ml._combine(basis, c, d))] = float(law[c])
        got = ml.solve_channel(shifts, d)
        assert got is not None
        want = {ml._key(v): p for v, p in lines}
        assert {ml._key(v): p for v, p in got} == pytest.approx(want, rel=1e-9)
    uniform = {ml._key(ml._combine(basis, c, d)): 0.01 for c in itertools.product(range(d), repeat=2) if any(c)}
    got = ml.solve_channel(uniform, d)
    assert {p for _, p in got} == {line_probability(0.01 * d * d, d, 2)}
    # Two disjoint shifts of 0.3 each: independent lines would also fire both together, so the
    # line of their sum would need a negative probability.
    disjoint = {ml._key({0: 1}): 0.3, ml._key({1: 1}): 0.3}
    assert ml.solve_channel(disjoint, d) is None


# ------------------------------------------------------------------------------ q = 2: Stim and xtim
def _stim_errors(dem):
    out = {}
    for inst in dem.flattened():
        if inst.type == "error":
            key = tuple(sorted(str(t) for t in inst.targets_copy()))
            p = inst.args_copy()[0]
            out[key] = out.get(key, 0.0) * (1 - p) + p * (1 - out.get(key, 0.0))
    return out


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "repetition_code:memory", "color_code:memory_xyz"])
def test_stim_text_of_clifford_circuits_is_stims_dem(task):
    """
    For Clifford circuits at q = 2 the text is Stim's DEM: the same error lines in the same order,
    each with Stim's probability to 1e-11. The difference is Stim's rounding: Stim computes
    0.5 - 0.5 (1 - 16 p / 15)**(1/8) in doubles, and sdim's line probabilities are correctly rounded.
    """
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    c = stim.Circuit.generated(task, distance=3, rounds=2, after_clifford_depolarization=0.001,
                               before_measure_flip_probability=0.002, after_reset_flip_probability=0.003,
                               before_round_data_depolarization=0.004)
    text = ml.detector_error_model_text(from_stim(str(c)))
    ours = stim.DetectorErrorModel(text)
    ref_dem = c.detector_error_model()
    a, b = _stim_errors(ours), _stim_errors(ref_dem)
    assert set(a) == set(b)
    assert max(abs(a[k] - b[k]) / b[k] for k in b) < 1e-11
    assert ours.num_detectors == ref_dem.num_detectors and ours.num_observables == ref_dem.num_observables
    order = [str(i.targets_copy()) for i in ref_dem.flattened() if i.type == "error"]
    assert order == [str(i.targets_copy()) for i in ours.flattened() if i.type == "error"]
    pm = pytest.importorskip("pymatching")
    pm.Matching.from_detector_error_model(ours)


def test_colliding_lines_of_a_table_and_a_subgroup_are_merged_as_stim_does():
    """
    The lines of a PAULI_CHANNEL_1 (a table) land on the vectors of the lines of the DEPOLARIZE1
    and the X_ERROR after it. Two independent lines on one vector flip it with probability
    p (1 - p') + p' (1 - p), which Stim gives to 1e-11. A plain sum of the two is off by 2 %.
    """
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    text = ("RX 0\nR 1\nCX 0 1\nPAULI_CHANNEL_1(0.01, 0.02, 0.03) 0\nDEPOLARIZE1(0.05) 0\nX_ERROR(0.04) 1\n"
            "CX 0 1\nMX 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n")
    ours = _stim_errors(stim.DetectorErrorModel(ml.detector_error_model_text(from_stim(text))))
    want = _stim_errors(stim.Circuit(text).detector_error_model())
    assert set(ours) == set(want) == {("D0",), ("D0", "D1"), ("D1",)}
    assert max(abs(ours[k] - want[k]) / want[k] for k in want) < 1e-11


@pytest.mark.parametrize("p,q", [(0.7, 0.2), (0.7, 0.9), (1.0, 1.0), (0.6, 0.5)])
def test_stim_export_combines_high_probability_flips_by_parity(p, q):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    text = (f"R 0\nX_ERROR({p}) 0\nM({q}) 0\nDETECTOR(3, 4) rec[-1]\n"
            "OBSERVABLE_INCLUDE(0) rec[-1]\n")
    circuit, info = from_stim(text, return_info=True)
    for fmt in ("stim", "xdem"):
        got = ml.detector_error_model_text(circuit, detector_coordinates=info.detector_coords, format=fmt)
        assert stim.DetectorErrorModel(got).approx_equals(stim.Circuit(text).detector_error_model(), atol=1e-14)
    plain = stim.Circuit(text.replace("DETECTOR(3, 4)", "DETECTOR")).detector_error_model()
    assert ml.detector_error_model(circuit).approx_equals(plain, atol=1e-14)


def test_high_flip_is_a_stim_error_not_a_uniform_sdim_line():
    from sdim.stim_io import from_stim

    circuit = from_stim("X_ERROR(1) 0\nM 0\nDETECTOR rec[-1]")
    assert ml.detector_error_model_text(circuit) == "error(1) D0\n"
    with pytest.raises(ValueError, match="no exact split"):
        ml.pattern_lines(circuit)
    with pytest.raises(ValueError, match="max_lines"):
        ml.detector_error_model_text(circuit, max_lines=0)
    tiny = "X_ERROR(1) 0\nX_ERROR(1e-20) 0\nX_ERROR(1) 0\nM 0\nDETECTOR rec[-1]"
    assert magic.read_xdem(ml.detector_error_model_text(tiny)).exact_law()[1] == pytest.approx(1e-20, abs=1e-33)


def test_high_flip_in_an_extended_file_keeps_its_probability():
    text = "R 0\nX_ERROR(0.7) 0\nT 0\nM 0\nDETECTOR rec[-1]"
    model = magic.read_xdem(ml.detector_error_model_text(text, format="xdem"))
    assert model.extended
    assert model.exact_law() == pytest.approx({0: 0.3, 1: 0.7})
    tiny = text.replace("X_ERROR(0.7) 0", "X_ERROR(1) 0\nX_ERROR(1e-20) 0\nX_ERROR(1) 0")
    model = magic.read_xdem(ml.detector_error_model_text(tiny, format="xdem"))
    assert model.exact_law()[1] == pytest.approx(1e-20, abs=1e-33)


def _xtim_cases():
    path = TESTDATA / "dem_lines.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())["synthetic"]


def assert_text_matches(got: str, want: str, rel: float = 1e-13, mask_names: bool = False) -> None:
    """
    The two texts are equal token for token, except numbers, which agree to `rel`.

    sdim evaluates the closed forms of section 21 with other roundings than xtim (and the omitted
    probability qW without xtim's cancellation), so the last digits of a probability can differ.
    With `mask_names`, the `loc=` and `alt=` fields are not compared.
    """
    import re

    number = re.compile(r"^-?\d+(\.\d+)?(e[-+]?\d+)?$")
    if mask_names:
        got = re.sub(r" loc=\S+ alt=\S+", " loc=* alt=*", got)
        want = re.sub(r" loc=\S+ alt=\S+", " loc=* alt=*", want)
    split = re.compile(r"([ ()=,|\n])")
    a, b = split.split(got), split.split(want)
    assert len(a) == len(b), (got, want)
    for x, y in zip(a, b):
        if x == y:
            continue
        assert number.match(x) and number.match(y), (x, y, got, want)
        assert float(x) == pytest.approx(float(y), rel=rel), (x, y)


@pytest.mark.parametrize("case", _xtim_cases(), ids=lambda c: c["name"])
def test_record_text_is_xtims_at_q2(case):
    """
    Given the law of a Clifford fault of an xtim circuit (offset and coin space, as xtim reports it
    in its erasure text), the pattern and erasure text are xtim's at every cutoff xtim was run with
    (`tests/testdata/xtim/make_dem_lines.py`): the same lines, order and headers, and numbers that
    agree to 1e-13 (sdim's qW has no cancellation, xtim's has, and the last digits differ).
    """
    n_det = case["detectors"]
    for rec_data in case["records"]:
        assert rec_data
    records = [ml.CliffordRecord(i, 0, r["p"], {t: 1 for t in r["offset"]}, [{t: 1 for t in g} for g in r["gens"]],
                                 tuple(r["alt"].split("|")), r["loc"]) for i, r in enumerate(case["records"])]
    for cutoff, want in case["texts"].items():
        cut = None if cutoff in ("inf", "erasure") else int(cutoff)
        split = ml._Split(2, n_det, case["observables"], [], [], records)
        if cutoff == "erasure":
            form = ml._build(split, cutoff=2, erasure=True, max_lines=10 ** 6, approximate=False)
        else:
            form = ml._build(split, cutoff=cut, erasure=False, max_lines=10 ** 6, approximate=False)
        assert_text_matches(form.text(), want)


# ------------------------------------------------------------------------------ canonical form, absorbed faults, reject list
def _canonical_cases():
    path = TESTDATA / "canonical.json"
    return json.loads(path.read_text())["cases"] if path.exists() else []


@pytest.mark.parametrize("case", _canonical_cases(), ids=lambda c: c["name"])
def test_canonical_report_is_xtims(case):
    """canonical_report on Stim text gives xtim's verdict and reason (`tests/testdata/xtim/make_canonical.py`)."""
    assert magic.canonical_report(case["circuit"]) == (case["canonical"], case["reason"])


def test_canonical_report_of_an_sdim_circuit_counts_its_operations():
    """
    On an sdim circuit each operation is an instruction. A Stim `M 0 1 2` is three sdim operations,
    so its last record is after the detector's: pass the Stim text to group them as xtim does.
    """
    from sdim.stim_io import from_stim

    same = "R 0 1 2\nX_ERROR(0.1) 0\nM 0 1 2\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    assert magic.canonical_report(same)[0] is False
    assert magic.canonical_report(from_stim(same)) == (True, None)
    noisy_t = "RX 0 1\nMX 0\nDETECTOR rec[-1]\nX_ERROR(0.1) 1\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    ok, reason = magic.canonical_report(from_stim(noisy_t, dimension=3))
    assert not ok and reason.startswith("noise N1 at operation")


def test_absorbed_faults_by_hand():
    """
    RX 0 1 then DEPOLARIZE2 at q = 3: the X faults on |+> change nothing, a subgroup of rank 2, so
    8 of the 80 alternatives are absorbed, each with 0.03 / 80. The X fault of a DEPOLARIZE1 right
    before an MX adds 2 alternatives of 0.01 / 8.
    """
    from sdim.stim_io import from_stim

    text = "RX 0 1\nDEPOLARIZE2(0.03) 0 1\nCX 0 1\nDEPOLARIZE1(0.01) 1\nMX 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
    n, mass = magic.absorbed_faults(from_stim(text, dimension=3))
    assert n == 10 and mass == pytest.approx(8 * 0.03 / 80 + 2 * 0.01 / 8, rel=1e-14)
    form = magic.pattern_lines(from_stim(text, dimension=3))
    assert (form.absorbed_faults, form.absorbed_mass) == (n, mass)


@pytest.mark.parametrize("d", SMALL)
def test_absorbed_alternatives_change_no_law(d):
    """
    By the statevector: forcing an absorbed alternative leaves every outcome at its noiseless
    value, also together with another fault, and the count is the number of alternatives with
    zero rows over the detectors, observables and axes.
    """
    rng = np.random.default_rng(40 + d)
    circ = circuits.magic_protocol(d)
    circuit, _ = noisy(circ, everywhere=True)
    analysis, faults = magic._analyze(circuit, True, noise=True)
    noise, row_ptr, row_tgt, row_val, shift = faults
    sizes = np.where(shift, 0, np.diff(row_ptr))
    count, mass, absorbed, live = 0, 0.0, [], []
    for i in range(len(noise.codes)):
        probes = range(int(noise.probe_start[i]), int(noise.probe_start[i + 1]))
        rows = [{int(t): int(v) for t, v in zip(row_tgt[row_ptr[k]:row_ptr[k + 1]], row_val[row_ptr[k]:row_ptr[k + 1]])}
                if sizes[k] else {} for k in probes]
        for c in itertools.product(range(d), repeat=len(rows)):
            if not any(c):
                continue
            total: dict = {}
            for row, a in zip(rows, c):
                ml._add(total, row, a, d)
            pauli = {}
            for k, a in zip(probes, c):
                nu, kind = int(noise.probe_qudit[k]), int(noise.probe_kind[k])
                x, z = pauli.get(nu, (0, 0))
                pauli[nu] = ((x + a) % d, z) if kind == 0 else (x, (z + a) % d)
            fault = [sv.Fault(int(noise.instruction[i]), nu, x, z) for nu, (x, z) in pauli.items()]
            (live if total else absorbed).append(fault)
            if not total:
                count += 1
                mass += float(noise.pi[i]) / d ** len(rows)
    assert magic.absorbed_faults(circuit) == (count, pytest.approx(mass, rel=1e-12))
    assert count > 0
    zero = tuple([0] * analysis.num_targets)
    for fault in [absorbed[i] for i in rng.permutation(len(absorbed))[:6]]:
        support, _ = ref.law_support(sv.detector_law(circuit, fault, with_noise=False, reference="zero"))
        assert support == {zero}
        other = live[int(rng.integers(len(live)))]
        both, _ = ref.law_support(sv.detector_law(circuit, sorted(fault + other, key=lambda f: f.after),
                                                  with_noise=False, reference="zero"))
        alone, _ = ref.law_support(sv.detector_law(circuit, other, with_noise=False, reference="zero"))
        assert both == alone


@pytest.mark.parametrize("d", LARGE)
def test_absorbed_faults_closed_form_at_large_q(d):
    """At large q the count is q**k - 1 for a kernel of dimension k, found without enumerating F_q."""
    c = sdim.Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("N2", 0, 1, prob=0.01)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M_X", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    n, mass = magic.absorbed_faults(c)
    assert n == d * d - 1
    assert mass == pytest.approx(0.01 / (1 - 1 / d ** 4) * (d * d - 1) / d ** 4, rel=1e-12)


@pytest.mark.parametrize("d", (3, 5))
def test_reject_list(d):
    """
    By default the result is xtim's for a circuit without expectation columns: the pattern lines,
    no flagged fault, and the records with their dropped mass. flag_unmodelled flags the records
    that the cutoff removes entirely and the lossy ones, and keep_mask drops the shots in which one
    of their detectors fired.
    """
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    plain = magic.detector_error_model_with_reject(circuit)
    form = magic.pattern_lines(circuit)
    assert plain.postselect_faults == [] and plain.reject_detectors == []
    assert plain.clifford_faults == form.num_clifford_faults and plain.clifford_dropped_mass == form.dropped_mass
    assert [m.generators for m in plain.dem.mechanisms] == [m.generators for m in form.dem.mechanisms]
    dets = np.zeros((4, plain.dem.num_detectors), dtype=np.int64)
    assert plain.keep_mask(dets).all()
    flagged = magic.detector_error_model_with_reject(circuit, clifford_cutoff=0, flag_unmodelled=True)
    nd = form.dem.num_detectors
    zero = ml.pattern_lines(circuit, clifford_cutoff=0)
    want = [PostselectFault([t for t in rec.support if t < nd], rec.probability)
            for i, rec in enumerate(zero.records) if not zero.record_kept[i] or ml._lossy_record(rec, nd)]
    assert flagged.postselect_faults == want and want
    assert flagged.reject_detectors == sorted({j for f in want for j in f.detectors})
    dets[1, flagged.reject_detectors[0]] = 1
    assert flagged.keep_mask(dets).tolist() == [True, False, True, True]
    with pytest.raises(ValueError, match="columns"):
        flagged.keep_mask(dets[:, :-1])


# ------------------------------------------------------------------------------ live comparison with xtim
def _parse_lines(text: str) -> list:
    """The lines of a DEM text as (head, probability, targets), comments as themselves."""
    out = []
    for line in text.splitlines():
        if line.startswith("error"):
            head, rest = line.split("(", 1)
            p, targets = rest.split(")", 1)
            out.append((head, float(p), targets.strip()))
        elif line.strip():
            out.append((line, None, None))
    return out


def _same_text(ours: str, theirs: str, rel: float = 1e-12) -> None:
    a, b = _parse_lines(ours), _parse_lines(theirs)
    assert len(a) == len(b), (ours, theirs)
    for x, y in zip(a, b):
        assert x[0] == y[0] and x[2] == y[2], (x, y)
        if x[1] is not None:
            assert x[1] == pytest.approx(y[1], rel=rel), (x, y)


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "repetition_code:memory"])
def test_live_clifford_text_is_xtims(task):
    """With SDIM_XTIM_PYTHON set: the text of a Clifford circuit at q = 2 is xtim's, line for line."""
    from . import _xtim
    from sdim.stim_io import from_stim

    stim = pytest.importorskip("stim")
    _xtim.require_xtim()
    c = stim.Circuit.generated(task, distance=3, rounds=2, after_clifford_depolarization=0.002,
                               before_measure_flip_probability=0.003)
    # Without coordinates: the text writes no `detector(...)` lines, and xtim writes none either then.
    lines = [line for line in str(c.flattened()).splitlines() if not line.startswith(("QUBIT_COORDS", "SHIFT_COORDS"))]
    text = "\n".join("DETECTOR " + line.split(")", 1)[1].strip() if line.startswith("DETECTOR(") else line
                     for line in lines) + "\n"
    _same_text(ml.detector_error_model_text(from_stim(text)), _xtim.xtim_dem_text(text))


def test_live_canonical_report_is_xtims():
    """With SDIM_XTIM_PYTHON set: canonical_report agrees with xtim's on the stored circuits, run live."""
    from . import _xtim

    _xtim.require_xtim()
    for case in _canonical_cases():
        got = _xtim.run_xtim("import xtim.xdem\n_out(list(xtim.xdem.canonical_report(_args['text'])))",
                             text=case["circuit"])
        assert magic.canonical_report(case["circuit"]) == tuple(got)


# ------------------------------------------------------------------------------ q = 2 circuits with T gates
def _circuit_cases():
    path = TESTDATA / "dem_lines.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [(c["name"], cut, c["circuit"], text) for c in data["synthetic"] + data["circuits"]
            for cut, text in c["texts"].items()]


@pytest.mark.parametrize("name, cutoff, circuit, want", _circuit_cases(), ids=lambda v: v if isinstance(v, str) and
                         "\n" not in v else None)
def test_circuit_text_is_xtims_at_q2(name, cutoff, circuit, want):
    """
    From the circuit itself at q = 2: the text at every cutoff and in the erasure form is xtim's,
    line for line with the same headers, apart from the names of the noise gate and of the
    alternative (`loc=`, `alt=`), which follow sdim's circuit, and with numbers that agree to 1e-13. This covers merged records, offsets, observables, and the Pauli part
    of a DEPOLARIZE2 between T gates, solved alone.
    """
    import re

    from sdim.stim_io import from_stim

    c = from_stim(circuit)
    if cutoff == "erasure":
        got = magic.detector_error_model_text(c, erasure=True)
    else:
        got = magic.detector_error_model_text(c, clifford_cutoff=None if cutoff == "inf" else int(cutoff))
    assert_text_matches(got, want, mask_names=True)


# ------------------------------------------------------------------------------ weights and mass of the alternatives
@pytest.mark.parametrize("d", SMALL)
def test_each_alternative_has_its_weight_and_the_mass_adds_up(d):
    """
    Each alternative of N1(p) has p / (q**2 - 1), and per noise gate the records, the plain shifts,
    the alternatives that change nothing and the Paulis on rows left out as gauge shifts add up to p.
    """
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    model = magic.model(circuit, merge=False)
    split = ml.split_records(model)
    checked = 0
    for m in range(model.num_mechanisms):
        if model.table(m) is not None:
            continue
        r = len(model.rows(m))
        alts = ml.alternatives(model, m)
        assert len(alts) == d ** r - 1 and len({a.coefficients for a in alts}) == len(alts)
        pi = float(model.probability[m])
        for a in alts:
            assert a.probability == pytest.approx(pi / d ** r, rel=1e-15)
        p = pi * (1 - d ** -2.0)                       # the N1 probability
        assert pi / d ** r * (d ** r - 1) / (d ** r - 1) == pytest.approx(p / (d * d - 1) * d ** (2 - r), rel=1e-13)
        records = sum(rec.probability for rec in split.records if rec.mechanism == m)
        shifts = 0.0
        trivial = 0.0
        for a in alts:
            law = model.law([(m, a.coefficients)])
            if not law.basis and not law.offset:
                trivial += a.probability
        for mech, table in zip(split.pauli, split.pauli_tables):
            if table is not None and mech.source == model.source(m):
                shifts += sum(table.values())
        if not any(rec.mechanism == m for rec in split.records) and not shifts:
            continue
        gauge = pi * (d ** (2 - r) - 1) / d ** 2        # Paulis on the left-out rows only
        assert records + shifts + trivial + gauge == pytest.approx(p, rel=1e-12), m
        checked += 1
    assert checked >= 3


def table_and_gauge_circuit(d, kind):
    """A rotating fault at large q: a one-row table before a T gate, or N1 on a fresh qudit whose Z row is a gauge shift."""
    if kind == "table":
        c = sdim.Circuit(2, d)
        c.add_gate("H", [0, 1])
        c.add_gate("T", 0)
        c.add_gate("N1", 0, pauli_probs={"X": 0.01})
        c.add_gate("T_INV", 0)
        c.add_gate("CNOT", 1, 0)
        c.add_gate("T", 0)
        c.add_gate("M_X", 1)
        c.add_gate("T_INV", 0)
        c.add_gate("M_X", 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        c.add_gate("DETECTOR", expr="rec[1]")
        return c
    c = sdim.Circuit(3, d)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("H", [1, 2])
    c.add_gate("T", [1, 2])
    c.add_gate("CNOT", 0, 1)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("T_INV", [1, 2])
    c.add_gate("M_X", [1, 2])
    c.add_gate("M", 0)
    for k in range(3):
        c.add_gate("DETECTOR", expr=f"rec[{k}]")
    return c


def test_rotating_alternatives_share_decoded_rows_only_within_one_split(monkeypatch):
    model = magic.model(table_and_gauge_circuit(5, "gauge"), merge=False)
    expected = [model.law([(0, alt.coefficients)]) for alt in ml.alternatives(model, 0)]
    reads = []
    original = type(model)._chain_row

    def counted(self, row):
        reads.append(row)
        return original(self, row)

    monkeypatch.setattr(type(model), "_chain_row", counted)
    for _ in range(2):
        reads.clear()
        records = ml.split_records(model).records
        assert reads == list(model.rows(0))
        assert [(r.offset, r.basis) for r in records] == [(law.offset, law.basis) for law in expected]


@pytest.mark.parametrize("d", LARGE)
def test_line_forms_at_large_q_with_a_table_and_a_left_out_row(d):
    """
    A one-row table before a T gate has one alternative at every q, and its forms are built at once.
    N1 on a fresh qudit has its Z row left out as a gauge shift, so it has q - 1 alternatives, not
    q**2 - 1, and the budget names that count before reading any of them.
    """
    import time

    start = time.perf_counter()
    form = magic.pattern_lines(table_and_gauge_circuit(d, "table"), clifford_cutoff=None)
    assert form.num_clifford_faults == 1 and form.num_lines == 1
    assert magic.erasure_lines(table_and_gauge_circuit(d, "table")).num_clifford_faults == 1
    with pytest.raises(ValueError, match=f"read {d - 1} channel alternatives"):
        magic.erasure_lines(table_and_gauge_circuit(d, "gauge"), max_lines=1000)
    clifford = sdim.Circuit(2, d)
    clifford.add_gate("H", 0)
    clifford.add_gate("CNOT", 0, 1)
    clifford.add_gate("N1", 0, prob=0.01)
    clifford.add_gate("CNOT_INV", 0, 1)
    clifford.add_gate("H_INV", 0)
    clifford.add_gate("M", [0, 1])
    clifford.add_gate("DETECTOR", expr="rec[0]")
    clifford.add_gate("DETECTOR", expr="rec[1]")
    with pytest.raises(ValueError, match=f"needs {d + 1} lines"):
        magic.pattern_lines(clifford, max_lines=1000)
    assert time.perf_counter() - start < 5


def test_left_out_row_names_the_first_pauli():
    """With the Z row of a fresh qudit left out, the alternatives are X^a, named X0^a: the first Pauli of each."""
    model = magic.model(table_and_gauge_circuit(5, "gauge"), merge=False)
    m = next(m for m in range(model.num_mechanisms) if len(model.rows(m)) == 1)
    assert [a.name for a in ml.alternatives(model, m)] == ["X0", "X0^2", "X0^3", "X0^4"]


# ------------------------------------------------------------------------------ accuracy
def test_solve_channel_keeps_small_lines_accurately():
    """
    Small probabilities keep their accuracy (the review case PAULI_CHANNEL_1(1e-9, 2e-9, 3e-9)), and
    lines far below the others are kept (PAULI_CHANNEL_1(1e-13, 2e-13, 0.01)), as in xtim.
    """
    from sdim.stim_io import from_stim

    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50
    for args in ("1e-9,2e-9,3e-9", "1e-13,2e-13,0.01"):
        px, py, pz = (float(a) for a in args.split(","))
        text = (f"R 0 1\nH 1\nCX 1 0\nPAULI_CHANNEL_1({args}) 0\nCX 1 0\nH 1\nM 0 1\n"
                "DETECTOR rec[-2]\nDETECTOR rec[-1]\n")
        out = magic.detector_error_model_text(from_stim(text))
        got = {line.split(")", 1)[1].strip(): float(line.split("(")[1].split(")")[0])
               for line in out.splitlines() if line.startswith("error")}
        # The disjoint law on the shifts D0 (X), D1 (Z) and D0 D1 (Y), solved exactly.
        P = {(1, 0): mpmath.mpf(px), (0, 1): mpmath.mpf(pz), (1, 1): mpmath.mpf(py)}
        L = {}
        for J in ((1, 0), (0, 1), (1, 1)):
            L[J] = mpmath.log(1 - 2 * sum(p for s, p in P.items() if (J[0] * s[0] + J[1] * s[1]) % 2))
        names = {(1, 0): "D0", (0, 1): "D1", (1, 1): "D0 D1"}
        for x, name in names.items():
            y = -sum((-1) ** ((J[0] * x[0] + J[1] * x[1]) % 2) * L[J] for J in L) / 2
            want = float((1 - mpmath.exp(y)) / 2)
            assert got[name] == pytest.approx(want, rel=1e-9 if want < 1e-12 else 1e-14), (args, name)


@pytest.mark.parametrize("d", (2, 3, 7) + LARGE)
def test_omitted_probability_has_no_cancellation(d):
    """(21.5) by its positive series agrees with 50-digit arithmetic, also at large q and small p."""
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 60
    for p in (1e-9, 1e-6, 1e-3, 0.05):
        for v in (1, 2, 3):
            P, Q = mpmath.mpf(p), mpmath.mpf(d)
            want = 1 - ((1 - P) / (1 - P * Q / (Q - 1)) ** ((Q - 1) / Q)) ** (Q ** (1 - v))
            assert ml.omitted_line_probability(p, d, v) == pytest.approx(float(want), rel=1e-13)


def test_guide_example_shows_the_text_it_writes():
    """The line forms example of docs/t-gates.md writes the text that the guide shows under it."""
    import re
    guide = (Path(__file__).resolve().parents[1] / "docs" / "t-gates.md").read_text(encoding="utf-8")
    code, shown = re.search(r"```python\n(from sdim import Circuit\nfrom sdim\.magic import erasure_lines, pattern_lines.*?)```"
                            r"\n\n[^\n]*\n\n```\n(.*?)```", guide, flags=re.S).groups()
    namespace: dict = {}
    exec(compile(code, "<docs/t-gates.md line forms>", "exec"), namespace)
    assert namespace["text"] == shown


def test_detector_coordinates_are_stims():
    """With the coordinates of `from_stim`, the declarations are those of Stim's flattened DEM."""
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.001)
    sc, info = from_stim(str(c), return_info=True)
    ours = magic.detector_error_model_text(sc, detector_coordinates=info.detector_coords)
    ref = str(c.detector_error_model().flattened())
    assert [x for x in ours.splitlines() if x.startswith("detector")] == \
        [x for x in ref.splitlines() if x.startswith("detector")]


def test_rotating_channel_of_plain_shifts_follows_stims_rule():
    """
    A channel whose every alternative is a plain shift is a Pauli channel even where it rotates an
    axis: with no exact split it is refused unless approximate_disjoint_errors, as at a place where
    it rotates nothing.
    """
    circ = circuits.compute_uncompute(3, 0)
    out = sdim.Circuit(circ.n, 3)
    for i, op in enumerate(circ.ops):
        out.add_gate(op[0], *op[1:]) if op[0] != "MUL" else out.add_gate("MUL", op[1], a=op[2])
        if i == 3:
            out.add_gate("N1", 1, pauli_probs={"X": 0.01})
    for det in circ.detectors:
        out.add_gate("DETECTOR", expr=" + ".join(f"{c % 3}*rec[{r}]" for r, c in det.items()))
    with pytest.raises(ValueError, match="plain shifts only"):
        magic.pattern_lines(out)
    assert magic.pattern_lines(out, approximate_disjoint_errors=True).approximate


def test_alternatives_of_one_coordinate_channels_are_named_by_their_pauli():
    """A phase channel applies Z^a and a flip channel X^a: their alternatives are Z0^a and X0^a, never Y."""
    c = sdim.Circuit(2, 3)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01, noise_channel="p")
    c.add_gate("N1", 0, prob=0.01, noise_channel="f")
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    model = magic.model(c, merge=False)
    names = {model.source(m).split("@")[0]: [a.name for a in ml.alternatives(model, m)]
             for m in range(model.num_mechanisms)}
    assert names == {"N1[p]": ["Z0", "Z0^2"], "N1[f]": ["X0", "X0^2"]}

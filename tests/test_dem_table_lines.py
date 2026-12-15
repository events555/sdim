"""
Tests of first-order lines for table mechanisms in sdim.dem.

`to_lines(approximate=True)` and `to_generator_lines(approximate=True)` turn a
table mechanism into one line per group of rows whose shifts span the same
line, with pi = min(1, q d / (d - 1)) for a group of total probability q.
These tests check:
  * a hand computation of pi, the grouping (equal shifts, s and a * s, rows
    that shift nothing) and the cap at 1,
  * against the exact law of tests/_law.py at d = 2, 3, 5, with every table
    scaled by t: the law of which line (or zero) the outcome lies on, and
    whether each detector or observable changes, agree to order t**2, and at
    d = 2 so does the whole law. At d > 2 the values within a line do not
    (one row X at d = 5 is off by 3t/4), and a table that is uniform on the
    non-zero multiples of one shift is copied exactly,
  * at d = 65537, 1000003 and 2147483629: at most one line per row, s and
    a * s grouped for a large unit a, no cost in d, the result marked,
  * the `approximate` mark through merge_lines, str, write_to_file and
    read_from_file, and the sampling refusal,
  * a model without tables gives the same text either way, and both methods
    still refuse a table without approximate=True.
"""

import itertools
import math
import time

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism, GeneratorLineModel, PauliTable

from . import _law as law

LARGE_PRIMES = [65537, 1000003, 2147483629]
SCALES = [1e-3, 1e-2, 1e-1]


def table_mechanism(rows, generators, scale=1.0, source=""):
    """A table mechanism with the given (coefficients, probability) rows, probabilities times `scale`."""
    table = PauliTable(len(generators), [c for c, _ in rows], [p * scale for _, p in rows])
    return ErrorMechanism(table.probability, [dict(g) for g in generators], source, table)


def base_model(d, t, with_rank_two=True):
    """
    Three detectors and one observable (target 3), every probability proportional to t.

    Mechanism A is a one-qudit table whose Z fault is invisible: X and XZ have equal shifts, Z
    shifts nothing, and (d > 2) X**2 is on the line of X. Mechanism B is a two-qudit table with
    rows on four lines, one invisible row, and (d > 2) twice the shift of another row. A
    subgroup line on the line of X, and optionally a rank-2 subgroup mechanism, are added too.
    """
    a_rows = [((1, 0), 1.0), ((1, 1), 0.5), ((0, 1), 0.8)]
    b_rows = [((1, 0, 0, 0), 0.6), ((0, 0, 1, 0), 0.4), ((1, 0, 1, 0), 0.3), ((0, 1, 0, 0), 0.2),
              ((0, 0, 0, 1), 0.5), ((0, 0, 1, 1), 0.1)]
    if d > 2:
        a_rows.append(((2, 0), 0.7))
        b_rows.append(((2, 0, 2, 0), 0.25))
    mechanisms = [
        table_mechanism(a_rows, [{0: 1, 3: 1}, {}], t, "A"),
        table_mechanism(b_rows, [{0: 1, 1: 1}, {}, {1: 1, 2: 1}, {2: 1}], t, "B"),
        ErrorMechanism(0.5 * t, [{0: 1, 3: 1}], "C"),
    ]
    if with_rank_two:
        mechanisms.append(ErrorMechanism(0.3 * t, [{1: 1}, {2: 1, 3: 1}], "D"))
    return DetectorErrorModel(d, 3, 1, mechanisms)


def projective_classes(d, n):
    """For each outcome of Z_d**n in C order, a class number: 0 for zero, else one per line through zero."""
    keys = {(): 0}
    classes = []
    for x in itertools.product(range(d), repeat=n):
        lead = next((v for v in x if v), 0)
        key = () if lead == 0 else tuple(v * pow(lead, -1, d) % d for v in x)
        classes.append(keys.setdefault(key, len(keys)))
    return np.array(classes)


def total_variation(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def changed(law_array, target):
    """P(target != 0) under a law of shape (d,) * n."""
    return 1.0 - float(np.take(law_array, 0, axis=target).sum())


# ----------------------------------------------------------- the rule itself


def test_hand_computation_of_pi():
    """X 0.01, X**2 0.02 and X**3 0.005 at d = 5 are one line with q = 0.035, so pi = 0.035 * 5 / 4 = 0.04375."""
    rows = [((1, 0), 0.01), ((2, 0), 0.02), ((3, 0), 0.005), ((0, 1), 0.1)]
    dem = DetectorErrorModel(5, 1, 0, [table_mechanism(rows, [{0: 1}, {}], source="N1@1:q0")])
    out = dem.to_lines(approximate=True)
    assert len(out.mechanisms) == 1
    line = out.mechanisms[0]
    assert line.generators == [{0: 1}] and line.source == "N1@1:q0"
    assert math.isclose(line.probability, 0.04375, rel_tol=1e-15)
    assert line.probability == math.fsum([0.01, 0.02, 0.005]) * 5 / 4
    # The line moves the detector with probability pi * (1 - 1/d) = q, as the table does.
    assert math.isclose(line.probability * 4 / 5, 0.035, rel_tol=1e-15)


def test_pi_is_capped_at_one():
    """X with probability 0.6 at d = 2 gives q d / (d - 1) = 1.2, so pi = 1."""
    dem = DetectorErrorModel(2, 1, 0, [table_mechanism([((1, 0), 0.6)], [{0: 1}, {}])])
    assert [m.probability for m in dem.to_lines(approximate=True).mechanisms] == [1.0]
    assert [m.probability for m in dem.to_generator_lines(approximate=True).mechanisms] == [1.0]


@pytest.mark.parametrize("d", [3, 5, 7])
def test_rows_are_grouped_by_the_line_of_their_shift(d):
    """Equal shifts, s and 2s, and rows that shift nothing: one line per group, in order of the first row."""
    rows = [((0, 0, 1, 0), 0.01),      # {1: 1, 2: 2}
            ((1, 0, 0, 0), 0.02),      # {0: 1}
            ((0, 1, 0, 0), 0.03),      # nothing
            ((0, 0, 2, 0), 0.04),      # {1: 2, 2: 4}, the line of the first row
            ((2, 0, 0, 0), 0.05),      # {0: 2}, the line of the second row
            ((0, 0, 1, 1), 0.06)]      # {1: 1, 2: 2}, the shift of the first row again
    gens = [{0: 1}, {}, {1: 1, 2: 2}, {}]
    dem = DetectorErrorModel(d, 3, 0, [table_mechanism(rows, gens, source="g")])
    expected = [({1: 1, 2: 2}, math.fsum([0.01, 0.04, 0.06]) * d / (d - 1), "g"),
                ({0: 1}, math.fsum([0.02, 0.05]) * d / (d - 1), "g")]
    for out in (dem.to_lines(approximate=True), dem.to_generator_lines(approximate=True)):
        assert out.approximate
        assert [(m.generators[0], m.probability, m.source) for m in out.mechanisms] == expected
    assert dem.to_generator_lines(approximate=True).line_mechanism == [0, 0]


def test_a_table_that_shifts_nothing_gives_no_line():
    dem = DetectorErrorModel(3, 1, 0, [table_mechanism([((0, 1), 0.2), ((0, 2), 0.1)], [{0: 1}, {}])])
    out = dem.to_lines(approximate=True)
    assert out.mechanisms == [] and out.approximate
    gen = dem.to_generator_lines(approximate=True)
    assert gen.mechanisms == [] and gen.line_mechanism == [] and gen.approximate


def test_table_lines_merge_with_subgroup_lines_in_to_lines():
    """A table line and a subgroup line on the same line of detector space merge as independent mechanisms."""
    d = 5
    dem = DetectorErrorModel(d, 2, 0, [table_mechanism([((1, 0), 0.02)], [{0: 1, 1: 3}, {}], source="T"),
                                       ErrorMechanism(0.1, [{0: 2, 1: 1}], "S")])
    out = dem.to_lines(approximate=True)
    assert len(out.mechanisms) == 1
    merged = out.mechanisms[0]
    assert merged.generators == [{0: 1, 1: 3}] and merged.source == "T+S"
    assert math.isclose(merged.probability, 1 - (1 - 0.02 * 5 / 4) * (1 - 0.1), rel_tol=1e-14)
    # to_generator_lines keeps the lines of different mechanisms apart, as for subgroup mechanisms.
    assert len(dem.to_generator_lines(approximate=True).mechanisms) == 2


def test_max_lines_per_mechanism_counts_the_lines_of_a_table():
    rows = [((1, 0), 0.01), ((0, 1), 0.02), ((1, 1), 0.03)]
    dem = DetectorErrorModel(3, 2, 0, [table_mechanism(rows, [{0: 1}, {1: 1}])])
    assert len(dem.to_lines(approximate=True, max_lines_per_mechanism=3).mechanisms) == 3
    with pytest.raises(ValueError, match="3 lines for one table mechanism"):
        dem.to_lines(approximate=True, max_lines_per_mechanism=2)


# ------------------------------------------------------------- first order


@pytest.mark.parametrize("d", [2, 3, 5])
def test_first_order_agreement_with_the_exact_law(d):
    """
    With every probability proportional to t, the law of the line model agrees with the exact law
    to order t**2 on what a line keeps: which line (or zero) the outcome is on, and whether each
    detector and the observable change. At d = 2 every line has one non-zero point, so the whole
    law agrees to order t**2.
    """
    classes = projective_classes(d, 4)
    class_tv, marginal_error, full_tv = [], [], []
    for t in SCALES:
        exact = base_model(d, t)
        lines = exact.to_lines(approximate=True)
        assert lines.approximate and all(m.rank == 1 for m in lines.mechanisms)
        p, q = law.dem_law(exact), law.dem_law(lines)
        assert math.isclose(p.sum(), 1.0, rel_tol=1e-12) and math.isclose(q.sum(), 1.0, rel_tol=1e-12)
        class_tv.append(total_variation(np.bincount(classes, weights=p.ravel()),
                                        np.bincount(classes, weights=q.ravel())))
        marginal_error.append(max(abs(changed(p, target) - changed(q, target)) for target in range(4)))
        full_tv.append(total_variation(p, q))
    # The rows of the base model add up to about 6, so second-order terms are up to about 18 t**2.
    # Measured: class distance / t**2 is 1.9, 3.7 and 5.4 at d = 2, 3 and 5, flat in t.
    for t, tv, error in zip(SCALES, class_tv, marginal_error):
        assert tv <= 10.0 * t * t, (t, tv)
        assert error <= 10.0 * t * t, (t, error)
    ratios = [tv / (t * t) for t, tv in zip(SCALES, class_tv)]
    assert max(ratios) < 1.5 * min(ratios), ratios
    # Divided by t, the error goes to zero like t.
    assert class_tv[0] / SCALES[0] < 1e-2 and class_tv[0] / SCALES[0] < class_tv[1] / SCALES[1] / 5
    if d == 2:
        for t, tv in zip(SCALES, full_tv):
            assert tv <= 10.0 * t * t, (t, tv)
    else:
        # The values within a line are uniform in the line model and not in the table, which is a
        # first-order difference: what a line cannot keep.
        assert full_tv[0] / SCALES[0] > 0.1


@pytest.mark.parametrize("d", [2, 3, 5])
def test_to_generator_lines_has_the_law_of_to_lines_without_rank_two_mechanisms(d):
    """Same grouping rule: with tables and rank-1 mechanisms only, both forms have one law."""
    exact = base_model(d, 0.01, with_rank_two=False)
    lines = exact.to_lines(approximate=True)
    gen = exact.to_generator_lines(approximate=True)
    assert isinstance(gen, GeneratorLineModel) and gen.approximate
    assert gen.line_mechanism[-1] == 2 and set(gen.line_mechanism) == {0, 1, 2}
    np.testing.assert_allclose(law.dem_law(gen), law.dem_law(lines), rtol=0, atol=1e-15)


def test_one_row_at_d_five_is_off_by_three_quarters_of_t():
    """X with probability t at d = 5: the line puts t/4 on each of 1, 2, 3 and 4, so the distance is 3t/4."""
    for t in SCALES:
        exact = DetectorErrorModel(5, 1, 0, [table_mechanism([((1, 0), t)], [{0: 1}, {}])])
        p, q = law.dem_law(exact), law.dem_law(exact.to_lines(approximate=True))
        assert np.allclose(p, [1 - t, t, 0, 0, 0], rtol=0, atol=1e-15)
        assert np.allclose(q, [1 - t, t / 4, t / 4, t / 4, t / 4], rtol=0, atol=1e-15)
        assert math.isclose(total_variation(p, q), 0.75 * t, rel_tol=1e-9)
        assert math.isclose(changed(p, 0), changed(q, 0), rel_tol=1e-12)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_a_table_uniform_on_one_line_is_copied_exactly(d):
    """Rows a * s for every unit a, each with t / (d - 1), plus an invisible row: the line has the same law."""
    for t in SCALES:
        rows = [((a, 0, 0, 0), t / (d - 1)) for a in range(1, d)] + [((0, 1, 0, 0), t / 3)]
        exact = DetectorErrorModel(d, 2, 1, [table_mechanism(rows, [{0: 1, 1: d - 1, 2: 1}, {}, {}, {1: 1}]),
                                             ErrorMechanism(t, [{1: 1, 2: 1}], "s")])
        lines = exact.to_lines(approximate=True)
        table_line = next(m for m in lines.mechanisms if m.source == "")
        assert math.isclose(table_line.probability, t * d / (d - 1), rel_tol=1e-13)
        np.testing.assert_allclose(law.dem_law(lines), law.dem_law(exact), rtol=0, atol=1e-15)


# ---------------------------------------------------------------- large d


def large_model(d, mechanisms=1):
    """Tables at large d: s and a * s for a large unit a, a row that shifts nothing, and two other lines."""
    a = 123456789 % d or 2
    rows = [((1, 0, 0, 0), 1e-3), ((a, 0, 0, 0), 2e-3), ((0, 1, 0, 0), 3e-3),
            ((0, 0, 1, 0), 4e-3), ((d - 1, 0, d - 1, 0), 5e-3), ((0, 0, 0, 7), 6e-3)]
    table = PauliTable(4, [c for c, _ in rows], [p for _, p in rows])
    mechs = []
    for i in range(mechanisms):
        gens = [{3 * i: 1, 3 * i + 1: d - 1}, {}, {3 * i + 1: 5, 3 * i + 2: 1}, {3 * i + 2: d - 2}]
        mechs.append(ErrorMechanism(table.probability, gens, f"N2@{i}", table))
    return DetectorErrorModel(d, 3 * mechanisms, 0, mechs)


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_lines(d):
    dem = large_model(d)
    rows = dem.mechanisms[0].table.num_alternatives
    start = time.perf_counter()
    lines = dem.to_lines(approximate=True)
    gen = dem.to_generator_lines(approximate=True)
    assert time.perf_counter() - start < 1.0
    for out in (lines, gen):
        assert out.approximate and len(out.mechanisms) <= rows
        # Rows 0 and 1 (s and a * s) share a line, row 2 shifts nothing, rows 3, 4 and 5 are lines of their own.
        assert len(out.mechanisms) == 4
        probabilities = sorted(m.probability for m in out.mechanisms)
        assert probabilities == sorted(q * d / (d - 1) for q in (math.fsum([1e-3, 2e-3]), 4e-3, 5e-3, 6e-3))
        for m in out.mechanisms:
            first = m.generators[0][min(m.generators[0])]
            assert first == 1 and all(0 < v < d for v in m.generators[0].values())
    assert lines.mechanisms[0].generators == [{0: 1, 1: d - 1}]
    assert gen.line_mechanism == [0, 0, 0, 0]


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_costs_the_rows_and_not_d(d):
    """Two thousand table mechanisms of six rows: at most one line per row, in well under a second at every d."""
    dem = large_model(d, mechanisms=2000)
    start = time.perf_counter()
    lines = dem.to_lines(approximate=True)
    gen = dem.to_generator_lines(approximate=True)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, elapsed
    assert len(lines.mechanisms) == len(gen.mechanisms) == 4 * 2000
    assert lines.approximate and gen.approximate


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_from_a_circuit(d):
    """pauli_probs with large exponents compile, and the lines of a gate group X and X**k together."""
    k = d - 3
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N1", 0, pauli_probs={"X": 1e-3, f"X{k}": 2e-3, "Z": 1e-2})
    c.add_gate("N2", 0, 1, pauli_probs={"X,X": 1e-3, f"X{k},X{k}": 1e-3, "Z,Z": 1e-3})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    start = time.perf_counter()
    out = dem.to_lines(approximate=True)
    assert time.perf_counter() - start < 1.0
    text = str(out).splitlines()
    assert text[3] == "APPROXIMATE"
    assert len(out.mechanisms) == 2
    assert [m.generators[0] for m in out.mechanisms] == [{0: 1}, {0: 1, 1: 1, 2: 1}]
    assert out.mechanisms[0].probability == 3e-3 * d / (d - 1)
    assert out.mechanisms[1].probability == 2e-3 * d / (d - 1)


# ------------------------------------------------------- the approximate mark


def test_the_mark_survives_merge_lines_str_and_files(tmp_path):
    dem = base_model(3, 0.01)
    out = dem.to_lines(approximate=True)
    assert out.approximate and not dem.approximate
    out.merge_lines()
    assert out.approximate
    text = str(out)
    assert text.splitlines()[:4] == ["DIMENSION 3", "DETECTORS 3", "OBSERVABLES 1", "APPROXIMATE"]
    path = tmp_path / "lines.dem"
    out.write_to_file(path)
    assert "# APPROXIMATE" in path.read_text(encoding="utf-8")
    read = DetectorErrorModel.read_from_file(path)
    assert read.approximate and read == out and str(read) == text
    # A generator model keeps it in its file too, without line_mechanism.
    gen = dem.to_generator_lines(approximate=True)
    gen.write_to_file(path)
    read = DetectorErrorModel.read_from_file(path)
    assert type(read) is DetectorErrorModel and read.approximate
    # Approximate models pass the mark on.
    assert read.to_lines().approximate and read.to_generator_lines().approximate


def test_read_from_file_checks_the_approximate_line(tmp_path):
    path = tmp_path / "x.dem"
    for text, message in (("DIMENSION 3\nAPPROXIMATE yes\n", "nothing after it"),
                          ("DIMENSION 3\nAPPROXIMATE\nAPPROXIMATE\n", "given twice"),
                          ("APPROXIMATE\nDIMENSION 3\n", "DIMENSION must come first")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            DetectorErrorModel.read_from_file(path)
    path.write_text("DIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\nAPPROXIMATE # a comment\nERROR(0.1) D0=1\n",
                    encoding="utf-8")
    assert DetectorErrorModel.read_from_file(path).approximate


def test_an_approximate_model_refuses_to_sample():
    out = base_model(3, 0.01).to_lines(approximate=True)
    with pytest.raises(ValueError, match="sample refuses an approximate DetectorErrorModel.*to_lines or to_generator"):
        out.sample(4, seed=1)
    with pytest.raises(ValueError, match="compile_sampler refuses an approximate DetectorErrorModel"):
        out.compile_sampler(seed=1)
    gen = base_model(3, 0.01, with_rank_two=False).to_generator_lines(approximate=True)
    with pytest.raises(ValueError, match="sample refuses an approximate GeneratorLineModel.*to_generator_lines was"):
        gen.sample(4, seed=1)
    # The mark is a plain attribute: clearing it samples the lines as they are.
    out.approximate = False
    det, obs = out.sample(4, seed=1)
    assert det.shape == (4, 3) and obs.shape == (4, 1)


# ------------------------------------------------------- models without tables


def table_free_circuit(d):
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
    c.add_gate("N1", 2, noise_channel="d", prob=0.02)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, prob=0.001)
    c.add_gate("M", [2, 0, 1])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_a_model_without_tables_gives_the_same_text_either_way(d):
    dem = DetectorErrorModel.from_circuit(table_free_circuit(d))
    for merge in (False, True):
        lines = [dem.to_lines(), dem.to_lines(approximate=True)]
        assert str(lines[0]) == str(lines[1]) and lines[0] == lines[1]
        assert not lines[0].approximate and not lines[1].approximate
        assert "APPROXIMATE" not in str(lines[0])
        gens = [dem.to_generator_lines(), dem.to_generator_lines(approximate=True)]
        assert str(gens[0]) == str(gens[1]) and gens[0] == gens[1]
        if merge:
            dem.merge_lines()
    # The rank-2 and rank-4 mechanisms make the generator model approximate, with or without the argument.
    assert gens[0].approximate and gens[1].approximate


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("d", [3] + LARGE_PRIMES)
def test_without_approximate_both_methods_refuse_a_table(d):
    dem = large_model(d) if d > 3 else base_model(3, 0.01)
    start = time.perf_counter()
    with pytest.raises(ValueError, match=r"^to_lines does not support table mechanisms.*approximate=True"):
        dem.to_lines()
    with pytest.raises(ValueError, match=r"^to_lines does not support table mechanisms.*approximate=True"):
        dem.to_lines(approximate=False)
    with pytest.raises(ValueError, match=r"^to_generator_lines does not support table mechanisms.*approximate=True"):
        dem.to_generator_lines()
    assert time.perf_counter() - start < 1.0


def test_approximate_is_keyword_only():
    dem = base_model(3, 0.01)
    with pytest.raises(TypeError):
        dem.to_lines(10, True)
    with pytest.raises(TypeError):
        dem.to_generator_lines(True)


def test_inconsistent_table_mechanisms_are_refused():
    table = PauliTable(2, [[1, 0]], [0.1])
    bad_probability = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.2, [{0: 1}, {}], "x", table)])
    bad_generators = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}], "x", table)])
    for dem, message in ((bad_probability, "its table sums to"), (bad_generators, "one generator per coordinate")):
        with pytest.raises(ValueError, match=message):
            dem.to_lines(approximate=True)
        with pytest.raises(ValueError, match=message):
            dem.to_generator_lines(approximate=True)

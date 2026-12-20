"""
Tests of the exact export `sdim.magic.MagicDetectorErrorModel` and of the first-order decoder
model `to_generator_lines` of `sdim.magic`.

The references are as follows:

- the `MagicModel` the export came from: equal laws through `MagicModel.law`, equal samples for
  one seed, at small and at large q;
- the text form read back: an equal object, the same text, equal laws and samples;
- `DetectorErrorModel.from_circuit(...).to_generator_lines` on circuits without T gates;
- the closed law of each mechanism (`MagicModel.law`) and the dense statevector oracle
  tests/_statevector.py at q = 3, 5, 7, for the claim that the support of every fault of a
  mechanism lies in the span of its lines.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

import sdim
from sdim import magic
from sdim.dem import DetectorErrorModel, ErrorMechanism, GeneratorLineModel
from sdim.magic import MagicDetectorErrorModel

from . import _magic_circuits as circuits
from . import _magic_sparse as sparse
from .test_magic_analysis import random_circuit
from .test_magic_model import noisy, noisy_memory, oracle_circuits, oracle_points

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ------------------------------------------------------------------------------ helpers
def noisy_models(d, seeds=range(3)):
    """Merged models of the fixed accepted circuits with random noise of every channel."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(100 * d % 9973 + seed)
        for circ in circuits.accepted_circuits(d):
            circuit, _ = noisy(circ, rng)
            out.append((circ.name, circuit, magic.model(circuit)))
    return out


def random_coefficients(rng, d, size):
    return [int(v) for v in rng.integers(d, size=size)]


def rank(rows, d):
    return len(sparse.row_reduce([dict(row) for row in rows], d))


def in_span(vector, rows, d):
    """Whether the sparse vector lies in the span of the sparse rows over F_q."""
    vector = {t: v % d for t, v in vector.items() if v % d}
    return not vector or rank(list(rows) + [vector], d) == rank(rows, d)


def lines_of(lines, m):
    """The generators of the lines that mechanism m gave."""
    return [mech.generators[0] for mech, source in zip(lines.mechanisms, lines.line_mechanism) if source == m]


def live_rotated(dem, m):
    """The axes with a non-empty row img that some row of mechanism m shifts."""
    return sorted({g for r in dem.rows(m) for g in dem.tau(r) if dem.img(g)})


def quadratic_offset(dem, T):
    """q = lam sum_g sigma_g T_g**2 / 2 img_g, the quadratic term of the offset (6.1)."""
    d = dem.dimension
    inv2 = (d + 1) // 2
    out: dict = {}
    for g, t in T.items():
        sparse.dict_add(out, dem.img(g), dem.lam * int(dem.axis_sign[g]) * t * t * inv2, d)
    return out


def support_generators(dem, m):
    """
    A_i, B_ii' and w_ik of a mechanism, from the arrays of the export, as section 6.6 of the note
    defines them: the offset of a fault c is sum_i c_i A_i + sum_(i <= i') c_i c_i' B_ii' up to
    scales of B, and its coin rows are sum_i c_i w_ik.
    """
    d = dem.dimension
    rows = [(dem.f(r), {g: t for g, t in dem.tau(r).items() if dem.img(g)}) for r in dem.rows(m)]
    out = []
    for f, tau in rows:
        a_row = dict(f)
        for g, t in tau.items():
            sparse.dict_add(a_row, dem.img(g), dem.lam * int(dem.axis_sign[g]) * t * int(dem.axis_phase[g]), d)
        out.append(a_row)
    for i in range(len(rows)):
        for j in range(i, len(rows)):
            b_row = {}
            for g, t in rows[i][1].items():
                sparse.dict_add(b_row, dem.img(g), int(dem.axis_sign[g]) * t * rows[j][1].get(g, 0), d)
            out.append(b_row)
    for _, tau in rows:
        columns = {}
        for g, t in tau.items():
            for k, y in dem.kappa(g).items():
                sparse.dict_add(columns.setdefault(k, {}), dem.img(g), int(dem.axis_sign[g]) * t * y, d)
        out.extend(columns.values())
    return [row for row in out if row]


def support_rank(dem, m):
    """The rank of the set of all outcomes of all faults of subgroup mechanism m, by enumerating F_q^r."""
    d = dem.dimension
    vectors = set()
    for c in itertools.product(range(d), repeat=len(dem.rows(m))):
        law = dem.law([(m, list(c))])
        for row in [law.offset] + law.basis:
            if row:
                vectors.add(tuple(sorted(row.items())))
    return rank([dict(v) for v in vectors], d)


def check_support_in_lines(dem, lines, m, coefficients, law):
    """The support of `law` (fault `coefficients` of mechanism m) lies in span(lines) + q and in span(lines)."""
    d = dem.dimension
    span = lines_of(lines, m)
    _, T = dem.fault(m, coefficients)
    shifted = dict(law.offset)
    sparse.dict_add(shifted, quadratic_offset(dem, T), -1, d)
    assert in_span(shifted, span, d), (m, coefficients)
    assert in_span(law.offset, span, d), (m, coefficients)
    assert all(in_span(row, span, d) for row in law.basis), (m, coefficients)


# ------------------------------------------------------------------------------ the export
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_export_has_the_laws_and_samples_of_the_model(d):
    """to_dem keeps every mechanism, row and axis, and law and sample agree with the model."""
    rng = np.random.default_rng(d % 1000)
    for name, _, model in noisy_models(d, seeds=range(2)):
        dem = model.to_dem()
        an = model.analysis
        assert isinstance(dem, MagicDetectorErrorModel) and dem.dimension == d and dem.lam == an.lam
        assert (dem.num_detectors, dem.num_observables, dem.num_axes, dem.num_gauge_columns) == (
            an.num_detectors, an.num_observables, an.num_axes, an.num_gauge_columns)
        assert dem.num_mechanisms == model.num_mechanisms and dem.num_rows == model.num_rows
        for g in range(an.num_axes):
            assert dem.img(g) == an.img(g) and dem.kappa(g) == an.kappa(g)
            assert int(dem.axis_phase[g]) == int(an.axis_phase[g]) % d
        for m in range(model.num_mechanisms):
            assert dem.source(m) == model.source(m) and dem.table(m) is model.table(m)
            assert [(dem.f(r), dem.tau(r)) for r in dem.rows(m)] == [(model.f(r), model.tau(r)) for r in model.rows(m)]
            for _ in range(3):
                faults = [(m, random_coefficients(rng, d, len(model.rows(m))))]
                assert dem.law(faults) == model.law(faults), (name, m)
        many = [(int(m), random_coefficients(rng, d, len(model.rows(int(m)))))
                for m in rng.integers(model.num_mechanisms, size=4)]
        assert dem.law(many) == model.law(many)
        assert dem.totals(many) == model.totals(many)
        for a, b in zip(model.sample(600, seed=11), dem.sample(600, seed=11)):
            assert np.array_equal(a, b), name
        assert magic.to_dem(model) == dem


@pytest.mark.parametrize("d", (3, 2147483629))
def test_export_of_a_circuit_and_sampler_of_an_export(d):
    """to_dem takes a circuit, compile_sampler takes an export, and both give the model's rows."""
    circuit = noisy_memory(d, 3, 4)
    dem = magic.to_dem(circuit)
    assert dem == magic.model(circuit).to_dem()
    assert magic.to_dem(circuit, merge=False) == magic.model(circuit, merge=False).to_dem()
    assert magic.to_dem(circuit, merge=False).num_mechanisms > dem.num_mechanisms
    for a, b in zip(magic.compile_sampler(circuit, seed=4).sample(700), magic.compile_sampler(dem, seed=4).sample(700)):
        assert np.array_equal(a, b)
    with pytest.raises(TypeError, match="to_dem takes a Circuit or a MagicModel"):
        magic.to_dem("circuit")


def test_export_keeps_axes_with_an_empty_img():
    """An axis that no detector sees stays in the export with its tau entries, and the laws do not read it."""
    d = 5
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    # A T gate on qudit 3 after its last measurement has an axis that no detector reads.
    circuit.add_gate("T", 3)
    model = magic.model(circuit)
    dem = model.to_dem()
    dead = [g for g in range(dem.num_axes) if not dem.img(g)]
    assert dead and dem.num_axes == model.analysis.num_axes
    assert dem == MagicDetectorErrorModel.from_text(str(dem))


# ------------------------------------------------------------------------------ the text form
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_text_form_reads_back_exactly(d, tmp_path):
    """Object to text to object is the identity, for merged and unmerged models with table mechanisms."""
    rng = np.random.default_rng(d % 997)
    tables = merged = 0
    for name, circuit, model in noisy_models(d, seeds=range(2)):
        for m in (model, magic.model(circuit, merge=False)):
            dem = m.to_dem()
            text = str(dem)
            back = MagicDetectorErrorModel.from_text(text)
            assert back == dem, name
            assert str(back) == text
            path = tmp_path / "model.qxdem"
            dem.write_to_file(path, comment="a test\nof two lines")
            assert MagicDetectorErrorModel.read_from_file(path) == dem
            for mech in range(dem.num_mechanisms):
                faults = [(mech, random_coefficients(rng, d, len(dem.rows(mech))))]
                assert back.law(faults) == m.law(faults)
            for a, b in zip(m.sample(300, seed=2), back.sample(300, seed=2)):
                assert np.array_equal(a, b)
            tables += int((dem.table_index >= 0).sum())
            merged += sum("+" in source for source in dem.sources)
    assert tables >= 5 and merged >= 1


@pytest.mark.parametrize("d", (3, 1000003))
def test_text_form_of_a_memory_with_labels(d):
    """A noisy memory at distance 5 with labels and many merged lines reads back exactly."""
    circuit = noisy_memory(d, 5, 4)
    dem = magic.to_dem(circuit)
    dem.detector_labels[1] = 'round "1"\n# not a comment'
    dem.observable_labels = ["logical X"] if dem.num_observables else []
    back = MagicDetectorErrorModel.from_text(str(dem))
    assert back == dem and back.detector_labels[1] == dem.detector_labels[1]
    assert sum("+" in source for source in dem.sources) >= 5


def small_text(d=5):
    return "\n".join([
        f"DIMENSION {d}", "DETECTORS 2", "OBSERVABLES 1", "AXES 2", "GAUGE 2",
        "AXIS A0 T 3 D0=1 L0=2 | K0=1",
        "AXIS A1 T_INV 0 | K1=4",
        "TABLE T0 2 0.01:1,0 0.02:2,3",
        "ERROR(0.1) D1=2 A0=1 | 0 # first",
        "ERROR[T0] D0=1 | A1=3",
        "ERROR(0.25)",
    ]) + "\n"


def test_sparse_text_does_not_build_names_for_all_columns():
    import tracemalloc

    text = (small_text().replace("DETECTORS 2", "DETECTORS 16384")
            .replace("OBSERVABLES 1", "OBSERVABLES 16384")
            .replace("D1=2", "D16383=2").replace("L0=2", "L16383=2"))
    dem = MagicDetectorErrorModel.from_text(text)
    tracemalloc.start()
    try:
        rendered = str(dem)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert rendered == text
    assert peak < 512 << 10  # Naming all 32,768 columns takes about 2 MiB.
    dem.f_target[0] = 16384
    assert str(dem) == text.replace("D16383=2", "L0=2")
    dem.f_target[0] = 32768
    with pytest.raises(IndexError, match="list index out of range"):
        str(dem)
    dem.f_target = np.array([1.5, 0.0])
    with pytest.raises(TypeError, match="list indices"):
        str(dem)


def test_text_form_by_hand():
    """A model written by hand: the parts land where the format says."""
    dem = MagicDetectorErrorModel.from_text(small_text())
    assert dem.axis_sign.tolist() == [1, -1] and dem.axis_phase.tolist() == [3, 0]
    assert dem.img(0) == {0: 1, 2: 2} and dem.img(1) == {} and dem.kappa(1) == {1: 4}
    assert [len(dem.rows(m)) for m in range(3)] == [2, 2, 0]
    assert dem.f(0) == {1: 2} and dem.tau(0) == {0: 1} and dem.f(1) == {} and dem.tau(1) == {}
    assert dem.tau(3) == {1: 3} and dem.table_index.tolist() == [-1, 0, -1]
    assert dem.probability.tolist() == [0.1, dem.tables[0].probability, 0.25]
    assert dem.sources == ["first", "", ""]
    assert str(MagicDetectorErrorModel.from_text(str(dem))) == str(dem)
    # Values are read mod q and repeated entries add up.
    other = MagicDetectorErrorModel.from_text(small_text().replace("D1=2 A0=1", "D1=1 A0=6 D1=1"))
    assert other == dem


def test_file_keeps_unicode_sources_and_reads_crlf(tmp_path):
    dem = MagicDetectorErrorModel.from_text(small_text().replace("# first", "# 步３"))
    path = tmp_path / "m.qxdem"
    dem.write_to_file(path, comment="段３")
    data = path.read_bytes()
    assert b"\r" not in data and data.endswith(("# 段３\n#\n" + str(dem)).encode("utf-8"))
    path.write_bytes(data.replace(b"\n", b"\r\n"))
    assert MagicDetectorErrorModel.read_from_file(path) == dem


@pytest.mark.parametrize("change, message", [
    (("ERROR(0.1)", "ERROR(0.١)"), "line 9: expected ERROR"),
    (("0.02:2,3", "2e-２:2,3"), "line 8: bad table row"),
    (("DIMENSION 5", "DIMENSION 9"), "not prime"),
    (("DIMENSION 5", "DIMENSION 2"), "outside 0 .. 1"),
    (("DETECTORS 2\n", ""), "DETECTORS must come before"),
    (("GAUGE 2", "GAUGE 2\nAXES 2"), "given twice"),
    (("AXIS A1 T_INV 0 | K1=4\n", ""), "declares 2 axes and has 1"),
    (("AXIS A1", "AXIS A3"), "axis order"),
    (("A1 T_INV", "A1 S"), "expected AXIS"),
    (("D0=1 L0=2 |", "D0=1 L0=2"), "expected AXIS"),
    (("K1=4", "K2=4"), "K2 is out of range"),
    (("D1=2 A0=1", "D2=1"), "D2 is out of range"),
    (("D1=2 A0=1", "A2=1"), "A2 is out of range"),
    (("D1=2 A0=1", "D1:2"), "bad entry"),
    (("D1=2 A0=1", "K0=1"), "bad entry"),
    (("ERROR(0.1)", "ERROR(1.5)"), "probability in"),
    (("ERROR[T0]", "ERROR[T1]"), "earlier TABLE"),
    (("ERROR[T0] D0=1 | A1=3", "ERROR[T0] D0=1"), "has 1 rows"),
    (("TABLE T0 2 0.01:1,0 0.02:2,3\n", ""), "earlier TABLE"),
    (("0.02:2,3", "0.02:2,7"), "outside 0 .. 4"),
    (("ERROR(0.25)", "ERROR(0.25)\nTABLE T1 2 0.1:1,1"), "before the first ERROR"),
    (("ERROR(0.25)", "BOGUS 1"), "unrecognized"),
    (("AXIS A0", 'DETECTOR D0 "a"b"\nAXIS A0'), "one JSON string literal"),
    (("AXIS A0", "DETECTOR D0 hello\nAXIS A0"), "one JSON string literal"),
    (("AXIS A0", "DETECTOR D0 123\nAXIS A0"), "one JSON string literal"),
    (("AXIS A0", "DETECTOR D0\nAXIS A0"), "one JSON string literal"),
    (("| 0 # first", "| | D1=2 # first"), "is empty"),
    (("ERROR(0.25)", "ERROR(0.25) |"), "is empty"),
    (("ERROR[T0] D0=1 | A1=3", "ERROR[T0] D0=1 |"), "is empty"),
])
def test_text_form_refuses_what_is_not_in_the_format(change, message):
    with pytest.raises(ValueError, match=message):
        MagicDetectorErrorModel.from_text(small_text().replace(*change))


def test_text_form_refuses_what_would_not_read_back():
    dem = MagicDetectorErrorModel.from_text(small_text())
    for source in ("two\nlines", " padded", "trailing\x0c"):
        dem.sources[0] = source
        with pytest.raises(ValueError, match="would not read back"):
            str(dem)
    dem.sources[0] = "a # b"
    assert MagicDetectorErrorModel.from_text(str(dem)) == dem
    dem.detector_labels[0] = '"quoted" # and \\ more'
    assert MagicDetectorErrorModel.from_text(str(dem)) == dem
    dem.detector_labels[0] = chr(0xD800) + chr(0xDC00)
    with pytest.raises(ValueError, match="surrogate"):
        str(dem)


def test_constructor_checks_the_arrays():
    """A model built by hand is checked before a sampler reads its arrays."""
    good = MagicDetectorErrorModel.from_text(small_text())

    def build(**change):
        parts = {f.name: getattr(good, f.name) for f in good.__dataclass_fields__.values()}
        parts.update(change)
        return MagicDetectorErrorModel(**parts)

    assert build() == good
    for change, error, message in [
        (dict(dimension=4), ValueError, "UNSUPPORTED_DIMENSION"),
        # A weight is a signed residue that keeps the rotation non-Clifford (section 16 of MAGIC.md):
        # 0 mod q and residues outside (-q/2, q/2] are refused, and other weights than +-1 are allowed.
        (dict(axis_sign=[1, 0]), ValueError, "axis_sign"),
        (dict(axis_sign=[1, 3]), ValueError, "axis_sign"),
        (dict(axis_phase=[3, 5]), ValueError, "axis_phase"),
        (dict(img_value=[1, 5]), ValueError, "residues"),
        (dict(img_target=[2, 0]), ValueError, "increasing order"),
        (dict(img_ptr=[0, 1, 3]), ValueError, "img_ptr"),
        (dict(tau_axis=[0, 2]), ValueError, "names axis 2"),
        (dict(probability=[0.1, good.probability[1], float("nan")]), ValueError, "in \\[0, 1\\]"),
        (dict(probability=[0.1, 0.5, 0.25]), ValueError, "table's total"),
        (dict(generator_ptr=[0, 2, 4, 5]), ValueError, "generator_ptr"),
        (dict(generator_ptr=[0, 2, 3, 4]), ValueError, "table has 2 coordinates"),
        (dict(table_index=[-1, 1, -1]), ValueError, "table_index"),
        (dict(f_value=[2.0, 1.0]), TypeError, "integers"),
        (dict(sources=["a", "b", "c", "d"]), ValueError, "sources has 4"),
        (dict(num_gauge_columns=-1), ValueError, "non-negative"),
    ]:
        with pytest.raises(error, match=message):
            build(**change)
    copy = build(sources=["first", "", "x"])
    assert copy != good and build() == good
    assert build(sources=["first"]).sources == ["first", "", ""]
    assert good != "not a model"
    with pytest.raises(IndexError):
        good.img(2)
    with pytest.raises(IndexError):
        good.source(3)


# ------------------------------------------------------------------------------ the decoder model
def check_plain_mechanisms(dem, lines, rng, coefficient_sets=2):
    """
    Every mechanism that rotates no live axis: its lines span exactly the span of its rows f, and
    the law of each of its faults is the plain shift sum_i c_i f_i, which lies on that span. A
    rank-1 mechanism is one line, the row scaled to a leading 1. Returns the number checked.
    """
    d = dem.dimension
    count = 0
    for m in range(dem.num_mechanisms):
        if live_rotated(dem, m):
            continue
        count += 1
        rows = [dem.f(r) for r in dem.rows(m)]
        span = lines_of(lines, m)
        nonzero = [row for row in rows if row]
        table = dem.table(m)
        if table is None:
            assert rank(span, d) == rank(nonzero, d) == rank(span + nonzero, d), m
            if len(nonzero) == 1:
                first = next(iter(nonzero[0].values()))
                assert span == [{t: v * pow(first, -1, d) % d for t, v in nonzero[0].items()}]
        patterns = ([list(map(int, row)) for row in table.coefficients] if table is not None
                    else [random_coefficients(rng, d, len(rows)) for _ in range(coefficient_sets)])
        shifts = []
        for c in patterns:
            law = dem.law([(m, c)])
            shift = {}
            for row, a in zip(rows, c):
                sparse.dict_add(shift, row, a, d)
            assert law.basis == [] and law.offset == dict(sorted(shift.items())), (m, c)
            assert in_span(shift, span, d)
            if shift:
                shifts.append(shift)
        if table is not None:
            # Each row of the table shifts along one line, and each line is the line of a row.
            assert all(any(rank([line, shift], d) == 1 for line in span) for shift in shifts), m
            assert all(any(rank([line, shift], d) == 1 for shift in shifts) for line in span), m
    return count


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_lines_are_exact_on_mechanisms_without_a_rotation(d):
    rng = np.random.default_rng(d % 991)
    total = 0
    for name, _, model in noisy_models(d, seeds=range(2)):
        dem = model.to_dem()
        lines = model.to_generator_lines(approximate=True)
        assert isinstance(lines, GeneratorLineModel)
        assert lines.mechanisms == dem.to_generator_lines(approximate=True).mechanisms
        assert lines.line_mechanism == dem.to_generator_lines(approximate=True).line_mechanism
        # The same as the detector error model of the rows f, for these mechanisms.
        plain = [m for m in range(dem.num_mechanisms) if not live_rotated(dem, m)]
        reference = DetectorErrorModel(d, dem.num_detectors, dem.num_observables, [
            ErrorMechanism(float(dem.probability[m]), [dem.f(r) for r in dem.rows(m)], dem.source(m), dem.table(m))
            for m in plain]).to_generator_lines(approximate=True)
        mine = [mech for mech, m in zip(lines.mechanisms, lines.line_mechanism) if m in set(plain)]
        assert mine == reference.mechanisms, name
        total += check_plain_mechanisms(dem, lines, rng)
    assert total >= 30


@pytest.mark.parametrize("d", SMALL + LARGE)
@pytest.mark.parametrize("merge", (True, False))
def test_lines_of_a_circuit_without_t_gates_are_those_of_sdim_dem(d, merge):
    """Without T gates the decoder model is the generator lines of the detector error model, line for line."""
    checked = 0
    for seed in range(200):
        rng = np.random.default_rng(3000 + seed)
        circ = random_circuit(d, 500 + seed, magic_gates=False)
        if not circ.detectors:
            continue
        circuit, _ = noisy(circ, rng)
        try:
            reference = DetectorErrorModel.from_circuit(circuit, merge=merge)
        except ValueError:
            continue
        model = magic.model(circuit, merge=merge)
        for approximate in (True, False):
            if not approximate and any(m.table is not None for m in reference.mechanisms):
                with pytest.raises(ValueError, match="table mechanisms"):
                    model.to_generator_lines()
                continue
            expect = reference.to_generator_lines(approximate=approximate)
            for got in (model.to_generator_lines(approximate=approximate),
                        model.to_dem().to_generator_lines(approximate=approximate)):
                assert got.mechanisms == expect.mechanisms and got.line_mechanism == expect.line_mechanism
                assert got.approximate == expect.approximate
                assert str(got) == str(expect)
        checked += 1
    assert checked >= 20
    circuit = noisy_memory(d, 5, 4, magic_layer=False)
    expect = DetectorErrorModel.from_circuit(circuit, merge=merge).to_generator_lines()
    assert str(magic.model(circuit, merge=merge).to_generator_lines()) == str(expect)


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_rotating_mechanisms_lie_in_their_lines(d):
    """
    For every mechanism that rotates a live axis, the support of the exact law of its faults lies
    in the span of its lines shifted by the quadratic offset, and in the span itself. At small q
    every coefficient of each single row is tried, so at q = 3 both c = 1 and c = 2, where
    c**2 = 1 and the offset is c A + B.
    """
    rng = np.random.default_rng(d % 983)
    rotating = coins = quadratic = 0
    models = [model for _, _, model in noisy_models(d, seeds=range(2))]
    models.append(magic.model(noisy_memory(d, 3, 4)))
    for model in models:
        dem = model.to_dem()
        lines = dem.to_generator_lines(approximate=True)
        assert lines.approximate
        for m in range(dem.num_mechanisms):
            if not live_rotated(dem, m):
                continue
            rotating += 1
            n_rows = len(dem.rows(m))
            if dem.table(m) is not None:
                # A table mechanism fires the rows of its table only.
                patterns = [list(map(int, row)) for row in dem.table(m).coefficients]
            else:
                patterns = [random_coefficients(rng, d, n_rows) for _ in range(4)]
                if d in SMALL:
                    patterns += [[c if j == i else 0 for j in range(n_rows)] for i in range(n_rows)
                                 for c in range(1, d)]
            for c in patterns:
                law = dem.law([(m, c)])
                check_support_in_lines(dem, lines, m, c, law)
                coins += bool(law.basis)
                _, T = dem.fault(m, c)
                quadratic += bool(quadratic_offset(dem, T))
        # The lines of a rotating subgroup mechanism span the vectors A, B and w of the note.
        for m in range(dem.num_mechanisms):
            if dem.table(m) is None and live_rotated(dem, m):
                span = lines_of(lines, m)
                gens = support_generators(dem, m)
                assert rank(span, d) == rank(gens, d) == rank(span + gens, d), m
    assert rotating >= 20 and coins >= 10 and quadratic >= 10


@pytest.mark.parametrize("d", SMALL)
def test_line_rank_is_the_rank_of_the_enumerated_supports(d):
    """
    The lines of a rotating subgroup mechanism span exactly the outcomes of its faults: the rank
    of its lines equals the rank of the set of all outcomes of all coefficient vectors. The
    smallest case is mechanism 1 of mid_measure(3) with noise everywhere: it rotates a live axis,
    its exact law is the zero shift for every c, and it has no line.
    """
    circuit, _ = noisy(circuits.mid_measure(d), everywhere=True)
    models = [magic.model(circuit, merge=False)] + [model for _, _, model in noisy_models(d, seeds=range(2))]
    checked = smaller = 0
    for model in models:
        dem = model.to_dem()
        lines = dem.to_generator_lines(approximate=True)
        for m in range(dem.num_mechanisms):
            if dem.table(m) is not None or not live_rotated(dem, m) or d ** len(dem.rows(m)) > 2500:
                continue
            span = lines_of(lines, m)
            expect = support_rank(dem, m)
            assert len(span) == rank(span, d) == expect, (m, len(span), expect)
            old = [dem.f(r) for r in dem.rows(m) if dem.f(r)] + [dem.img(g) for g in live_rotated(dem, m)]
            smaller += rank(old, d) > expect
            checked += 1
    assert checked >= 15 and smaller >= 3
    if d == 3:
        dem = models[0].to_dem()
        lines = dem.to_generator_lines(approximate=True)
        assert live_rotated(dem, 1) and support_rank(dem, 1) == 0 and lines_of(lines, 1) == []


@pytest.mark.parametrize("d", SMALL)
def test_rotating_mechanisms_lie_in_their_lines_by_the_statevector(d):
    """
    The same claim against the statevector: an N1 after every op, one mechanism per noise
    gate, and the fault X^a Z^b of its rows forced at that place. Every outcome of the oracle,
    minus the noiseless values, lies in the span of the mechanism's lines.
    """
    rng = np.random.default_rng(d)
    checked = 0
    for circ in oracle_circuits(d)[:4]:
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        lines = model.to_generator_lines()
        an = model.analysis
        dem = model.to_dem()
        candidates = [m for m in range(model.num_mechanisms) if live_rotated(dem, m)]
        for m in rng.permutation(candidates)[:6].tolist():
            rows = list(model.rows(m))
            gate = int(model.fault_gate[rows[0]])
            q = int(model.fault_qudit[rows[0]])
            assert all(int(model.fault_gate[r]) == gate and int(model.fault_qudit[r]) == q for r in rows)
            c = [int(v) for v in rng.integers(1, d, size=len(rows))]
            x = sum(a for r, a in zip(rows, c) if model.fault_kind[r] == 0) % d
            z = sum(a for r, a in zip(rows, c) if model.fault_kind[r] == 1) % d
            span = lines_of(lines, m)
            support = oracle_points(circuit, model, [(gate, ((q, x, z),))])
            for point in support:
                shift = {j: (v - int(an.reference[j])) % d for j, v in enumerate(point)}
                assert in_span(shift, span, d), (circ.name, m, c)
            # The span holds the quadratic offset, so the shifted claim holds too.
            _, T = model.fault(m, c)
            assert in_span(quadratic_offset(dem, T), span, d)
            checked += 1
    assert checked >= 8


def test_dead_axes_give_no_lines():
    """A fault that rotates only axes with an empty img is a plain shift, with the lines of its rows f."""
    d = 5
    circuit, _ = noisy(circuits.magic_protocol(d), everywhere=True)
    circuit.add_gate("T", 3)
    model = magic.model(circuit, merge=False)
    dem = model.to_dem()
    lines = dem.to_generator_lines()
    dead = {g for g in range(dem.num_axes) if not dem.img(g)}
    only_dead = [m for m in range(dem.num_mechanisms)
                 if any(dem.tau(r) for r in dem.rows(m)) and all(set(dem.tau(r)) <= dead for r in dem.rows(m))]
    assert only_dead
    for m in only_dead:
        assert rank(lines_of(lines, m), d) == rank([dem.f(r) for r in dem.rows(m) if dem.f(r)], d)


def table_circuit(d, before, key, p=0.01):
    """magic_protocol(d) with one N1 on qudit 0 of the table {key: p}, just before op `before`."""
    circ = circuits.magic_protocol(d)
    out = sdim.Circuit(circ.n, d)
    for i, op in enumerate(circ.ops):
        if i == before:
            out.add_gate("N1", 0, pauli_probs={key: p})
        out.add_gate(op[0], *op[1:])
    for det in circ.detectors:
        out.add_gate("DETECTOR", expr=" + ".join(f"{c % d}*rec[{r}]" for r, c in det.items()))
    return out


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_table_lines_follow_the_rows_the_table_fires(d):
    """
    A table that fires a Z before a CNOT, whose coordinate X rotates later axes, is a plain shift:
    it gets the line and the probability of sdim.dem. A table that fires an X before a T gets the
    line of its exact law, the shift of its offset, with the probability of sdim.dem as well.
    """
    for before, key in ((12, (0, 1)), (3, (1, 0))):
        model = magic.model(table_circuit(d, before, key))
        assert model.num_mechanisms == 1 and live_rotated(model.to_dem(), 0)
        law = model.law([(0, list(key))])
        assert law.basis == [] and law.offset
        lines = model.to_generator_lines(approximate=True)
        first = next(iter(law.offset.values()))
        assert [mech.generators[0] for mech in lines.mechanisms] == [
            {t: v * pow(first, -1, d) % d for t, v in law.offset.items()}]
        assert lines.mechanisms[0].probability == pytest.approx(0.01 * d / (d - 1), rel=1e-15)
        assert lines.line_mechanism == [0] and lines.approximate


def coset_points(law, d):
    """The points of offset + span(basis), as sorted item tuples."""
    out = set()
    for c in itertools.product(range(d), repeat=len(law.basis)):
        point = dict(law.offset)
        for row, a in zip(law.basis, c):
            sparse.dict_add(point, row, a, d)
        out.add(tuple(sorted(point.items())))
    return out


@pytest.mark.parametrize("d", SMALL)
def test_table_lines_have_the_exact_marginals(d):
    """
    For every line of a table mechanism, the probability that the line carries a non-zero shift,
    pi (1 - 1/q), against the exact probability that the mechanism's outcome is a non-zero point
    of the line. The two agree exactly when every row of the table is a point (a shift or an
    offset with no coins) or a coin line through 0. In every case each row's outcomes lie in the
    span of the lines.
    """
    rng = np.random.default_rng(d + 50)
    exact = rotating = 0
    for seed in range(6):
        for circ in circuits.accepted_circuits(d):
            circuit, _ = noisy(circ, rng, kinds=("t1", "t2"))
            model = magic.model(circuit)
            dem = model.to_dem()
            lines = dem.to_generator_lines(approximate=True)
            for m in range(dem.num_mechanisms):
                table = dem.table(m)
                if table is None:
                    continue
                span = lines_of(lines, m)
                probs = [mech.probability for mech, source in zip(lines.mechanisms, lines.line_mechanism)
                         if source == m]
                laws = [(float(p), dem.law([(m, list(map(int, row)))]))
                        for row, p in zip(table.coefficients, table.probabilities)]
                simple = True
                for _, law in laws:
                    assert in_span(law.offset, span, d) and all(in_span(b, span, d) for b in law.basis)
                    simple &= not law.basis or (not law.offset and len(law.basis) == 1)
                rotating += any(live_rotated(dem, m) and law.basis for _, law in laws)
                if not simple:
                    continue
                for line, pi in zip(span, probs):
                    points = {tuple(sorted({t: v * a % d for t, v in line.items()}.items())) for a in range(1, d)}
                    marginal = sum(p * len(coset_points(law, d) & points) / d ** len(law.basis) for p, law in laws)
                    assert pi * (1 - 1 / d) == pytest.approx(min(marginal, 1 - 1 / d), rel=1e-12), (m, line)
                    exact += 1
    assert exact >= 30 and rotating >= 3


def test_decoder_model_refuses_tables_and_sampling():
    d = 5
    rng = np.random.default_rng(3)
    circuit, _ = noisy(circuits.magic_protocol(d), rng, kinds=("t1", "t2"))
    model = magic.model(circuit)
    assert (model.table_index >= 0).any()
    with pytest.raises(ValueError, match="table mechanisms unless approximate=True"):
        model.to_generator_lines()
    lines = model.to_generator_lines(approximate=True)
    assert lines.approximate and all(len(mech.generators) == 1 for mech in lines.mechanisms)
    with pytest.raises(ValueError, match="approximate"):
        lines.sample(10, seed=1)
    # A decoder reads the lines again as rank-1 mechanisms, unchanged.
    again = lines.to_generator_lines(approximate=True)
    assert again.mechanisms == lines.mechanisms


@pytest.mark.parametrize("d", LARGE)
def test_large_d_export_and_lines_run_in_seconds(d):
    """No cost in q: export, text, parse and lines of a distance 9 memory have the sizes they have at q = 3."""
    sizes = {}
    for dim in (3, d):
        model = magic.model(noisy_memory(dim, 9, 9))
        start = time.perf_counter()
        dem = model.to_dem()
        text = str(dem)
        back = MagicDetectorErrorModel.from_text(text)
        lines = back.to_generator_lines()
        elapsed = time.perf_counter() - start
        assert back == dem
        sizes[dim] = (dem.num_mechanisms, len(dem.f_target), len(dem.tau_axis), len(lines.mechanisms),
                      sum(len(mech.generators[0]) for mech in lines.mechanisms), len(text.splitlines()))
    assert sizes[d] == sizes[3]
    assert elapsed < 30.0

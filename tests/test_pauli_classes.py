"""
Class keys of pauli_probs: X*, Z*, X*Z* on N1 and words such as Z*,Z* on N2.

A class key names the Paulis whose non-zero exponents sit exactly on its starred coordinates, and
its probability is spread uniformly over them.  These tests cover the key grammar, the stored
form and the circuit file round trip.
"""

import itertools
import math
import random
import re
import time

import numpy as np
import pytest

from sdim import Circuit
from sdim.circuit_io import read_circuit, write_circuit
from sdim.pauli_channel import (STAR, canonical_pauli_probs, format_pauli_key, is_class_table, parse_pauli_key,
                                pauli_table_sampler)

LARGE_DIMENSIONS = [65537, 1000003, 2147483629]

N1_CLASSES = {"X*": (STAR, 0), "Z*": (0, STAR), "X*Z*": (STAR, STAR)}


def _n2_class_words():
    """Every N2 class key as a string, with its tuple: 15 support patterns over (x1, z1, x2, z2)."""
    words = {}
    for mask in range(1, 16):
        exponents = tuple(STAR if mask >> j & 1 else 0 for j in range(4))
        words[format_pauli_key(exponents)] = exponents
    return words


N2_CLASSES = _n2_class_words()


@pytest.mark.parametrize("d", [2, 3, 5] + LARGE_DIMENSIONS)
def test_class_keys_parse_and_format(d):
    for word, exponents in N1_CLASSES.items():
        assert parse_pauli_key(word, d, 1) == exponents
        assert parse_pauli_key(exponents, d, 1) == exponents
        assert format_pauli_key(exponents) == word
    assert parse_pauli_key("X^*", d, 1) == (STAR, 0)
    assert parse_pauli_key("X^*Z^*", d, 1) == (STAR, STAR)
    assert len(N2_CLASSES) == 15
    for word, exponents in N2_CLASSES.items():
        assert parse_pauli_key(word, d, 2) == exponents
        assert parse_pauli_key(exponents, d, 2) == exponents
        assert format_pauli_key(exponents) == word
    assert N2_CLASSES["Z*,Z*"] == (0, STAR, 0, STAR)
    assert N2_CLASSES["X*,I"] == (STAR, 0, 0, 0)
    assert N2_CLASSES["X*Z*,X*Z*"] == (STAR,) * 4


REJECTED_CLASS_KEYS = [
    ("I*", 1, "puts * on I"),
    ("I^*", 1, "puts * on I"),
    ("I*,X*", 2, "puts * on I"),
    ("X*Z", 1, "mixes * with a fixed exponent"),
    ("XZ*", 1, "mixes * with a fixed exponent"),
    ("X2Z*", 1, "mixes * with a fixed exponent"),
    ("X*,Z", 2, "mixes a class word"),
    ("X2,Z*", 2, "mixes a class word"),
    (("*", 2), 1, "mixes '*' with a fixed exponent"),
    ((1, 0, 0, "*"), 2, "mixes '*' with a fixed exponent"),
    ("Z*X*", 1, "not a class word"),
    ("X**", 1, "not a class word"),
    ("*", 1, "not a class word"),
    ("x*", 1, "not a class word"),
    ("X*2", 1, "not a class word"),
    ("IX*", 1, "not a class word"),
    ("X* ", 1, "whitespace"),
    ("X*", 2, "has 1 word, but N2"),
    ("X*,X*", 1, "has 2 words, but N1"),
    (("**", 0), 1, "integers"),
    ((b"*", 0), 1, "integers"),
    ((0, 0), 1, "identity"),
]


@pytest.mark.parametrize("key,num_qudits,message", REJECTED_CLASS_KEYS)
def test_rejected_class_keys(key, num_qudits, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_pauli_key(key, 5, num_qudits)


def test_stored_form_of_a_class_table():
    # The keys sort as their 0 / 1 support patterns, and a zero entry is dropped.
    table = canonical_pauli_probs({"X*Z*": 0.25, "Z*": 0.5, ("*", 0): 0.125}, 7, 1)
    assert canonical_pauli_probs({"Z*": 0.5, "X*": 0.0}, 7, 1) == {(0, STAR): 0.5}
    assert list(table.items()) == [((0, STAR), 0.5), ((STAR, 0), 0.125), ((STAR, STAR), 0.25)]
    assert all(type(value) is float for value in table.values())
    assert canonical_pauli_probs(table, 7, 1) is table
    assert is_class_table(table) and not is_class_table({}) and not is_class_table({(1, 0): 0.5})
    two = canonical_pauli_probs({"Z*,Z*": 1e-3, "X*,I": 1e-4, "I,X*Z*": 2e-4, "X*Z*,X*Z*": 1e-5}, 3, 2)
    assert list(two) == [(0, 0, STAR, STAR), (0, STAR, 0, STAR), (STAR, 0, 0, 0), (STAR, STAR, STAR, STAR)]
    assert canonical_pauli_probs(two, 3, 2) is two
    # A sum of exactly 1 is allowed, and a sum above 1 is refused however small the excess.
    assert canonical_pauli_probs({"X*": 0.5, "Z*": 0.5}, 3, 1) == {(0, STAR): 0.5, (STAR, 0): 0.5}
    with pytest.raises(ValueError, match="more than 1"):
        canonical_pauli_probs({"X*": 1.0, "Z*": 5e-324}, 3, 1)


def test_stored_form_is_not_taken_from_a_bad_dict():
    # A dict that looks stored but is out of order, or mixes kinds, is read as a mapping again.
    out_of_order = {(STAR, 0): 0.1, (0, STAR): 0.2}
    table = canonical_pauli_probs(out_of_order, 5, 1)
    assert table is not out_of_order and list(table) == [(0, STAR), (STAR, 0)]
    with pytest.raises(ValueError, match="mixes the class key"):
        canonical_pauli_probs({(0, STAR): 0.1, (1, 0): 0.2}, 5, 1)
    with pytest.raises(ValueError, match="mixes the class key"):
        canonical_pauli_probs({(0, 1): 0.1, (STAR, 0): 0.2}, 5, 1)


@pytest.mark.parametrize("mapping,message", [
    ({"X*": 0.1, "X": 0.1}, "mixes the class key 'X*' with the Pauli key 'X'"),
    ({"X2": 0.1, "Z*": 0.1}, "mixes the class key 'Z*' with the Pauli key 'X2'"),
    ({"X*": 0.1, "X2": 0.0}, "mixes the class key"),
    ({"X*": 0.1, ("*", 0): 0.1}, "names the class X* twice"),
    ({"X*": -0.1}, "not negative"),
    ({"X*": float("nan")}, "finite"),
    ({"I*": 0.1}, "puts * on I"),
])
def test_rejected_class_tables(mapping, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        canonical_pauli_probs(mapping, 5, 1)
    with pytest.raises(ValueError, match=re.escape(message)):
        Circuit(1, 5).add_gate("N1", 0, pauli_probs=mapping)


def test_sampler_of_a_class_table():
    table = canonical_pauli_probs({"Z*,Z*": 0.25, "X*,I": 0.5}, 1000003, 2)
    sampler = pauli_table_sampler(table, 1000003, 2)
    assert sampler.uniform
    assert sampler.paulis == [(0, STAR, 0, STAR), (STAR, 0, 0, 0)]
    assert sampler.exponents.tolist() == [[0, 1, 0, 1], [1, 0, 0, 0]]
    assert sampler.total == 0.75
    assert sampler.pick(0.2) == 0 and sampler.pick(0.5) == 1 and sampler.pick(0.75) == -1
    assert not pauli_table_sampler({(1, 0): 0.5}, 3, 1).uniform


def _write(circuit, tmp_path, name):
    path = write_circuit(circuit, name, comment="class channels", directory=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        return path, f.read()


@pytest.mark.parametrize("d", [2, 3, 7] + LARGE_DIMENSIONS)
def test_class_tables_round_trip_through_files(tmp_path, d):
    rng = random.Random(d)
    words = list(N2_CLASSES)
    c = Circuit(3, d)
    c.add_gate("N1", [0, 1], pauli_probs={"X*": 1e-3, "Z*": rng.random() / 10, "X*Z*": 1 / 3 * 1e-4})
    c.add_gate("N2", 0, [1, 2], pauli_probs={word: rng.random() / 100 for word in rng.sample(words, 7)})
    c.add_gate("N1", 2, pauli_probs={"Z*": 1.0})
    c.add_gate("N1", 1, pauli_probs={(d - 1, 1): 0.5})
    c.add_gate("M", [0, 1, 2])
    path, text = _write(c, tmp_path, "first.chp")
    lines = text.splitlines()
    assert lines[3] == f'N1 0 pauli_probs="Z*:{c.operations[0].params["pauli_probs"][(0, STAR)]!r} X*:0.001 X*Z*:3.3333333333333335e-05"'
    assert lines[7] == 'N1 2 pauli_probs="Z*:1.0"'
    read = read_circuit(path)
    for op, back in zip(c.operations, read.operations, strict=True):
        assert (back.name, back.qudit_index, back.target_index) == (op.name, op.qudit_index, op.target_index)
        assert list(back.params) == list(op.params)
        if "pauli_probs" in op.params:
            original, copy = op.params["pauli_probs"], back.params["pauli_probs"]
            assert list(copy) == list(original)
            assert [repr(value) for value in copy.values()] == [repr(value) for value in original.values()]
            assert all(entry == 0 and type(entry) is int or entry == STAR for key in copy for entry in key) \
                or not is_class_table(copy)
    # The gates of one call, and gates read from one text, share one stored dict.
    assert read.operations[0].params["pauli_probs"] is read.operations[1].params["pauli_probs"]
    _, again = _write(read, tmp_path, "second.chp")
    assert again == text


def test_hand_written_class_tables(tmp_path):
    path = tmp_path / "hand.chp"
    path.write_text("\n".join([
        "#", "d 5",
        'N1 0 pauli_probs="X^*:1e-3 Z*:0.01 X^*Z^*:0"',
        'N2 0 1 pauli_probs="Z*,Z*:2e-3 X*,I:1e-4"',
    ]) + "\n")
    c = read_circuit(str(path))
    assert c.operations[0].params["pauli_probs"] == {(0, STAR): 0.01, (STAR, 0): 0.001}
    assert c.operations[1].params["pauli_probs"] == {(0, STAR, 0, STAR): 0.002, (STAR, 0, 0, 0): 1e-4}
    bad = tmp_path / "bad.chp"
    bad.write_text('#\nd 5\nN1 0 pauli_probs="X*:1e-3 X:1e-3"\n')
    with pytest.raises(ValueError, match="mixes the class key"):
        read_circuit(str(bad))


# --------------------------------------------------------------------------
# Simulators: the sampled Pauli of one gate against the exact class law

from sdim.program import NoiseModel, Program, SimulationOptions, simulate_frame, _NOISE_PAULI_CLASS  # noqa: E402,E501

from . import _law as law  # noqa: E402
from .test_pauli_simulators import (_bell_readout, _frame_detectors, _presampled_detectors,  # noqa: E402
                                    _tableau_readout)


def _class_law(d, table, width):
    """The law of the Bell readout under a class table: p_S / (q - 1)**|S| on each Pauli of class S."""
    expected = np.zeros((d,) * width)
    for key, p in table.items():
        columns = [j for j in range(width) if key[j] == STAR]
        for values in itertools.product(range(1, d), repeat=len(columns)):
            pauli = [0] * width
            for j, v in zip(columns, values):
                pauli[j] = v
            expected[tuple(pauli)] += p / (d - 1) ** len(columns)
    expected[(0,) * width] = 1.0 - math.fsum(table.values())
    return expected


def _random_class_table(gate, seed, total=0.6, entries=None):
    """Distinct class keys with unequal probabilities summing to total."""
    rng = np.random.default_rng([seed, len(gate)])
    words = list(N1_CLASSES) if gate == "N1" else list(N2_CLASSES)
    count = len(words) if entries is None else entries
    chosen = [words[i] for i in sorted(rng.choice(len(words), size=count, replace=False))]
    weights = rng.random(count) + 0.2
    weights *= total / weights.sum()
    return {word: float(w) for word, w in zip(chosen, weights)}


def _stored(circuit):
    return next(op.params["pauli_probs"] for op in circuit.operations if op.name in ("N1", "N2"))


# The tableau path is slower, so it runs at q up to 5 only.
@pytest.mark.parametrize("d,path", [(d, path) for d in (2, 3, 5, 7) for path in ("frame", "presampled", "tableau")
                                    if d < 7 or path != "tableau"])
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_sampled_class_law(d, gate, path):
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(d, gate, _random_class_table(gate, seed=d))
    expected = _class_law(d, _stored(circuit), width)
    run, shots = {"frame": (_frame_detectors, 200_000), "presampled": (_presampled_detectors, 200_000),
                  "tableau": (_tableau_readout, 20_000)}[path]
    detectors = run(circuit, shots, seed=21)
    result = law.chi_square_test(detectors, None, expected)
    assert result.passed, result
    if d > 2:
        # The same shots tell apart a law that is not uniform within a class: move 90% of the
        # probability of one Pauli to another of the same class.
        table = _stored(circuit)
        key = max(table, key=lambda k: table[k] / (d - 1) ** k.count(STAR))
        columns = [j for j in range(width) if key[j] == STAR]
        first = tuple(1 if j in columns else 0 for j in range(width))
        last = tuple(d - 1 if j in columns else 0 for j in range(width))
        wrong = expected.copy()
        shift = 0.9 * table[key] / (d - 1) ** len(columns)
        wrong[first] -= shift
        wrong[last] += shift
        assert not law.chi_square_test(detectors, None, wrong).passed


@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_single_shot_tableau_class_law(gate):
    d = 3
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(d, gate, _random_class_table(gate, seed=4))
    random.seed(5)
    np.random.seed(5)
    readout = []
    for _ in range(3000):
        values = [m.measurement_value for m in Program(circuit).simulate(shots=1)]
        row = []
        for q in range(0, circuit.num_qudits, 2):
            row += [-values[q + 1] % d, values[q]]
        readout.append(row)
    assert law.chi_square_test(np.array(readout), None, _class_law(d, _stored(circuit), width)).passed


@pytest.mark.parametrize("d", [2, 3, 5])
def test_error_mechanisms_enumerate_every_pauli_of_each_class(d):
    circuit = _bell_readout(d, "N2", {"I,Z*": 0.1, "X*Z*,X*": 0.2, "Z*,I": 0.3})
    table = _stored(circuit)
    listed = []
    for key in table:
        columns = [j for j in range(4) if key[j] == STAR]
        for values in itertools.product(range(1, d), repeat=len(columns)):
            pauli = [0] * 4
            for j, v in zip(columns, values):
                pauli[j] = v
            listed.append(pauli)
    shots = len(listed) + 3
    _, (detectors, _) = Program(circuit).simulate(shots=shots, building_error_mechanism=True,
                                                  raw_detector_output=True)
    rows = np.asarray(detectors).T.tolist()
    assert rows[:len(listed)] == listed
    assert rows[len(listed):] == [[0, 0, 0, 0]] * 3
    with pytest.raises(ValueError, match=r"class keys has \d+ Paulis"):
        Program(circuit).simulate(shots=len(listed) - 1, building_error_mechanism=True)


def test_error_mechanisms_refuse_a_large_class_before_building_it():
    circuit = _bell_readout(2147483629, "N1", {"X*Z*": 0.1})
    start = time.perf_counter()
    with pytest.raises(ValueError, match=f"has {2147483628 ** 2} Paulis.*DetectorErrorModel.from_circuit compiles"):
        Program(circuit).simulate(shots=10, building_error_mechanism=True)
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("q", LARGE_DIMENSIONS)
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_large_dimension_class_law(q, gate):
    """
    Class frequencies (binomial, through a chi-square over the classes) and the uniformity of the
    starred exponents on 1 .. q - 1 (ten equal bins), without a law over q**n outcomes.  At this q
    a starred exponent is never 0, so the support of a readout row is its class.
    """
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(q, gate, _random_class_table(gate, seed=q, total=0.8, entries=3 if gate == "N1" else 6))
    table = _stored(circuit)
    patterns = [(0,) * width] + [tuple(1 if entry == STAR else 0 for entry in key) for key in table]
    probabilities = [1.0 - math.fsum(table.values())] + list(table.values())
    start = time.perf_counter()
    runs = ((_frame_detectors, 200_000), (_presampled_detectors, 100_000), (_tableau_readout, 300))
    for run, shots in runs:
        detectors = run(circuit, shots, seed=17)
        assert detectors.shape == (shots, width)
        assert detectors.min() >= 0 and detectors.max() <= q - 1
        index = {pattern: i for i, pattern in enumerate(patterns)}
        found = [index.get(tuple(int(v != 0) for v in row), -1) for row in detectors.tolist()]
        assert -1 not in found, "a support outside the table"
        counts = np.bincount(found, minlength=len(patterns))
        expected = shots * np.array(probabilities)
        statistic = float(((counts - expected) ** 2 / expected).sum())
        assert law.chi_square_survival(statistic, len(patterns) - 1) > 1e-6, (run.__name__, counts, expected)
        starred = detectors[detectors != 0].astype(np.int64)
        bins = np.bincount((starred - 1) * 10 // (q - 1), minlength=10)
        assert bins.shape == (10,)
        if shots >= 100_000:
            statistic = float(((bins - starred.size / 10) ** 2 / (starred.size / 10)).sum())
            assert law.chi_square_survival(statistic, 9) > 1e-6, (run.__name__, bins)
            # Exponents near both ends of 1 .. q - 1 occur, so the draw is not reduced or truncated.
            assert starred.min() < q // 1000 and starred.max() > q - q // 1000
    assert time.perf_counter() - start < 30


def test_noise_model_class_rows_are_checked_before_the_kernel():
    circuit = _bell_readout(5, "N1", {"X*": 0.5})
    prog = Program(circuit)
    prog._tableau_noise_enabled = False
    prog._simulate_tableau(SimulationOptions(shots=1))
    reference = prog._results_to_array(prog.measurement_results)
    ir, _, info, model = Program._build_ir([circuit], 10, sample_noise=False)
    assert np.asarray(model.kind).tolist() == [_NOISE_PAULI_CLASS]
    assert np.asarray(model.table_exponents).tolist() == [[1, 0, 0, 0]]
    simulate_frame(ir, reference, 2, 5, 10, None, info, model)
    bad = NoiseModel(**dict(model.__dict__, table_exponents=np.array([[2, 0, 0, 0]])))
    with pytest.raises(ValueError, match="not support patterns"):
        simulate_frame(ir, reference, 2, 5, 10, None, info, bad)
    # The same row is a valid listed entry X^2 when the gate is of kind 5.
    listed = NoiseModel(**dict(model.__dict__, kind=np.array([5]), table_exponents=np.array([[2, 0, 0, 0]])))
    simulate_frame(ir, reference, 2, 5, 10, None, info, listed)


# --------------------------------------------------------------------------
# The detector error model: the exact split into subgroup mechanisms

from decimal import Decimal, localcontext  # noqa: E402
from fractions import Fraction  # noqa: E402

from sdim import magic  # noqa: E402
from sdim.dem import CLASS_SPLIT_TOLERANCE, DetectorErrorModel  # noqa: E402

from .test_magic_model import as_dem  # noqa: E402
from tests._streams import dem_chain_only, dem_default_only


def _class_key(mask, width):
    return format_pauli_key(tuple(STAR if mask >> j & 1 else 0 for j in range(width)))


def _channel_from_rates(pis, d, width):
    """
    The class channel of independent subgroup mechanisms with the rates pis = {mask: pi_T}, exactly.

    F(U) is the product of 1 - pi_T over the T that meet U, and the class probabilities follow by
    inverting F(U) = sum_S p_S c**|S and U| (c = -1/(q - 1)) one coordinate at a time, in
    fractions. They are not negative, since the channel is a product of channels.
    """
    full = (1 << width) - 1
    c = Fraction(-1, d - 1)
    a = []
    for u in range(full + 1):
        value = Fraction(1)
        for t, pi in pis.items():
            if t & u:
                value *= 1 - Fraction(pi)
        a.append(value)
    for j in range(width):
        bit = 1 << j
        for s in range(full + 1):
            if not s & bit:
                x, y = a[s], a[s | bit]
                a[s], a[s | bit] = (c * x - y) / (c - 1), (y - x) / (c - 1)
    assert all(value >= 0 for value in a)
    return {_class_key(s, width): float(a[s]) for s in range(1, full + 1) if a[s]}


def _random_rates(rng, width, zeros=0.3, scale=0.02):
    """Random rates pi_T in [0, scale), some of them 0, as fractions."""
    rates = {}
    for t in range(1, 1 << width):
        if rng.random() >= zeros:
            rates[t] = Fraction(int(rng.integers(1, 1000)), 1000) * Fraction(scale).limit_denominator(1000)
    return rates


def _small_circuit(d, n1, n2):
    """Two class N1 gates and one class N2 gate, read by two detectors and one observable."""
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("H", 1)
    c.add_gate("N1", [0, 1], pauli_probs=n1)
    c.add_gate("H_INV", 1)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, pauli_probs=n2)
    c.add_gate("M", [2, 0, 1])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("d", [3, 5, 7])
def test_dem_law_is_the_circuit_law(d):
    rng = np.random.default_rng(d)
    for trial in range(4 if d < 7 else 2):
        n1 = _channel_from_rates(_random_rates(rng, 2), d, 2)
        n2 = _channel_from_rates(_random_rates(rng, 4), d, 4)
        circuit = _small_circuit(d, n1, n2)
        exact = law.circuit_law(circuit)
        for merge in (False, True):
            dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
            assert np.abs(np.asarray(law.dem_law(dem)) - np.asarray(exact)).max() < 1e-12
            assert all(m.table is None for m in dem.mechanisms)


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("width", [2, 4])
def test_split_recovers_the_rates(d, width):
    """On a readout where every coordinate has its own detector, each rate comes back as one mechanism."""
    rng = np.random.default_rng([d, width])
    for _ in range(5):
        rates = _random_rates(rng, width)
        table = _channel_from_rates(rates, d, width)
        dem = DetectorErrorModel.from_circuit(_bell_readout(d, "N1" if width == 2 else "N2", table), merge=False)
        found = {m.source.split("[")[1].split("]")[0]: m.probability for m in dem.mechanisms}
        assert found.keys() == {_class_key(t, width) for t, pi in rates.items() if pi}
        for t, pi in rates.items():
            if pi:
                assert found[_class_key(t, width)] == pytest.approx(float(pi), rel=1e-12, abs=1e-15)
        if d <= 5:
            exact = law.circuit_law(_bell_readout(d, "N1" if width == 2 else "N2", table))
            assert np.abs(np.asarray(law.dem_law(dem)) - np.asarray(exact)).max() < 1e-12


@pytest.mark.parametrize("d", [3, 5])
def test_seeded_samples_follow_the_circuit_law(d):
    rng = np.random.default_rng(100 + d)
    circuit = _small_circuit(d, _channel_from_rates(_random_rates(rng, 2, zeros=0, scale=0.1), d, 2),
                             _channel_from_rates(_random_rates(rng, 4, zeros=0, scale=0.05), d, 4))
    exact = law.circuit_law(circuit)
    dem = DetectorErrorModel.from_circuit(circuit)
    detectors, observables = dem.sample(200_000, seed=7)
    assert law.chi_square_test(np.asarray(detectors), np.asarray(observables), exact).passed
    random.seed(8)
    np.random.seed(8)
    _, (det, obs) = Program(circuit).simulate(shots=200_001, raw_detector_output=True)
    assert law.chi_square_test(np.asarray(det).T, np.asarray(obs).T, exact).passed


# At q = 2 a class key names one Pauli: X* = X, Z* = Z, X*Z* = Y (up to phase). stim's
# PAULI_CHANNEL_2 arguments list IX, IY, ..., ZZ, first letter on the first target.
_STIM_LETTERS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}
_STIM_N2_ORDER = ["IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ"]


def _stim_readout(gate, table):
    """
    The stim circuit of _bell_readout at q = 2 with the channel as PAULI_CHANNEL_1 or 2.

    Qubit i is in a Bell pair with i + 1. After the noise, an X on i flips the record of i + 1 and a
    Z flips the record of i, so the detectors read (x, z) of each noisy qubit, the order of
    _bell_readout.
    """
    stim = pytest.importorskip("stim")
    stored = canonical_pauli_probs(table, 2, 1 if gate == "N1" else 2)
    if gate == "N1":
        args = [stored.get((STAR, 0), 0.0), stored.get((STAR, STAR), 0.0), stored.get((0, STAR), 0.0)]
        noise = f"PAULI_CHANNEL_1({', '.join(map(repr, args))}) 0"
        return stim.Circuit("R 0 1\nH 0\nCX 0 1\n" + noise + "\nCX 0 1\nH 0\nM 0 1\n"
                            "DETECTOR rec[-1]\nDETECTOR rec[-2]\n")
    args = []
    for name in _STIM_N2_ORDER:
        pauli = _STIM_LETTERS[name[0]] + _STIM_LETTERS[name[1]]
        args.append(stored.get(tuple(STAR if v else 0 for v in pauli), 0.0))
    noise = f"PAULI_CHANNEL_2({', '.join(map(repr, args))}) 0 2"
    return stim.Circuit("R 0 1 2 3\nH 0 2\nCX 0 1 2 3\n" + noise + "\nCX 0 1 2 3\nH 0 2\nM 0 1 2 3\n"
                        "DETECTOR rec[-3]\nDETECTOR rec[-4]\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n")


def _line_probabilities(dem):
    """{detectors hit: probability of the flip} of a q = 2 model in lines: a line {I, P} flips with pi / 2."""
    out = {}
    for m in dem.to_lines().mechanisms:
        (generator,) = m.generators
        out[tuple(sorted(generator))] = m.probability / 2
    return out


def test_d2_pauli_channel_1_is_stims_model():
    """stim splits PAULI_CHANNEL_1 exactly into independent X, Y and Z flips; the class split agrees."""
    rng = np.random.default_rng(2)
    for _ in range(10):
        table = _channel_from_rates(_random_rates(rng, 2, zeros=0.2, scale=0.05), 2, 2)
        ours = _line_probabilities(DetectorErrorModel.from_circuit(_bell_readout(2, "N1", table)))
        stim_dem = _stim_readout("N1", table).detector_error_model()
        theirs = {tuple(sorted(t.val for t in e.targets_copy())): e.args_copy()[0]
                  for e in stim_dem.flattened() if e.type == "error"}
        # Where the exact rate is 0, stim can leave a rounding remainder of order 1e-15.
        for key in ours.keys() | theirs.keys():
            assert ours.get(key, 0.0) == pytest.approx(theirs.get(key, 0.0), rel=1e-12, abs=1e-14), key


def test_d2_pauli_channel_2_matches_stim():
    """
    stim's DEM takes PAULI_CHANNEL_2 only with approximate_disjoint_errors, which keeps it to first
    order: it differs from the exact split by terms of order p**2. The class split is exact (the
    oracle), stim's sampler draws the exact channel, and stim's DEM agrees to first order.
    """
    rng = np.random.default_rng(3)
    for trial in range(3):
        table = _channel_from_rates(_random_rates(rng, 4, zeros=0.2, scale=0.02), 2, 4)
        circuit = _bell_readout(2, "N2", table)
        dem = DetectorErrorModel.from_circuit(circuit)
        exact = np.asarray(law.circuit_law(circuit))
        assert np.abs(np.asarray(law.dem_law(dem)) - exact).max() < 1e-14
        stim_circuit = _stim_readout("N2", table)
        theirs = {tuple(sorted(t.val for t in e.targets_copy())): e.args_copy()[0]
                  for e in stim_circuit.detector_error_model(approximate_disjoint_errors=True).flattened()
                  if e.type == "error"}
        ours = _line_probabilities(dem)
        total = math.fsum(table.values())
        for key in ours.keys() | theirs.keys():
            assert abs(ours.get(key, 0.0) - theirs.get(key, 0.0)) <= 2 * total ** 2, key
        detectors = stim_circuit.compile_detector_sampler(seed=40 + trial).sample(200_000).astype(np.int64)
        assert law.chi_square_test(detectors, None, exact).passed


def test_d2_channels_outside_the_subgroup_split_are_refused():
    """
    PAULI_CHANNEL_1(0.001, 0.002, 0.01) has stim's exact split into X, Y and Z flips, but no split
    into the subgroup mechanisms {I, X}, {I, Z} and {I, X, Y, Z}: Y would need more than X.
    """
    circuit = _bell_readout(2, "N1", {"X*": 0.001, "X*Z*": 0.002, "Z*": 0.01})
    with pytest.raises(ValueError, match=r"N1@2:q0 pauli_probs: .* It gives X\* the probability 1\.00e-03, but its "
                                         r"other parts, as independent mechanisms, already put 2\.01e-03 there"):
        DetectorErrorModel.from_circuit(circuit)
    # The same channel as a listed table compiles to an exact table mechanism.
    listed = _bell_readout(2, "N1", {"X": 0.001, "XZ": 0.002, "Z": 0.01})
    dem = DetectorErrorModel.from_circuit(listed)
    assert np.abs(np.asarray(law.dem_law(dem)) - np.asarray(law.circuit_law(circuit))).max() < 1e-15


# --------------------------------------------------------------------------
# Large q: exact laws of one gate, without enumeration

def _decimal_split(stored, d, width, digits=50):
    """log F(U) and lambda_T of a stored class table, in Decimal arithmetic with `digits` digits."""
    with localcontext() as context:
        context.prec = digits
        full = (1 << width) - 1
        c = Decimal(-1) / Decimal(d - 1)
        classes = [(sum(1 << j for j in range(width) if key[j] == STAR), Decimal(p)) for key, p in stored.items()]
        log_f = [Decimal(0)] * (full + 1)
        for u in range(1, full + 1):
            log_f[u] = (1 + sum(p * (c ** bin(mask & u).count("1") - 1) for mask, p in classes)).ln()
        rates = {}
        for t in range(1, full + 1):
            rates[t] = sum((-1) ** (bin(t).count("1") - bin(v).count("1")) * log_f[full ^ v]
                           for v in range(full + 1) if v & t == v)
        return log_f, rates


def _z_biased_depolarizing(d, eta, p=1e-3):
    """
    The N2 channel of total p whose Z-only Paulis (x1 = x2 = 0) each have eta times the rate of
    every other non-identity Pauli, as class keys: class S has (q - 1)**|S| Paulis of one rate.
    """
    n_z = (d - 1) ** 2 + 2 * (d - 1)
    n_other = d ** 4 - 1 - n_z
    other = p / (eta * n_z + n_other)
    table = {}
    for mask in range(1, 16):
        rate = eta * other if not mask & 0b0101 else other
        table[_class_key(mask, 4)] = rate * (d - 1) ** bin(mask).count("1")
    return table


def _split_of(dem, width):
    """{mask: pi_T} of the mechanisms of a Bell readout's model, read from their sources."""
    words = {_class_key(t, width): t for t in range(1, 1 << width)}
    return {words[m.source.split("[")[1].split("]")[0]]: m.probability for m in dem.mechanisms}


def _large_tables(q):
    rng = np.random.default_rng(q % 1000)
    return [("N1", _channel_from_rates(_random_rates(rng, 2, zeros=0.0), q, 2)),
            ("N1", _channel_from_rates({3: Fraction(1, 100)}, q, 2)),          # depolarizing
            ("N2", _channel_from_rates(_random_rates(rng, 4), q, 4)),
            ("N2", _z_biased_depolarizing(q, 1000)),
            ("N2", _channel_from_rates({0b0010: Fraction(1, 100), 0b1000: Fraction(1, 100),
                                        0b1111: Fraction(1, 1000)}, q, 4))]


@pytest.mark.parametrize("q", LARGE_DIMENSIONS)
def test_large_dimension_split_is_the_exact_law(q):
    """
    The Fourier transform of the gate's exact law is F(U); that of the model is the product of
    1 - pi_T over the T that meet U. They agree in log space for every U, to 1e-12 of the largest
    |log F(U)|, against log F(U) computed with 50 digits. Each pi_T agrees with the 50-digit
    split to 1e-13 of that scale, and a subgroup is in the model exactly when its 50-digit rate
    is above the rounding tolerance.
    """
    start = time.perf_counter()
    for gate, table in _large_tables(q):
        width = 2 if gate == "N1" else 4
        circuit = _bell_readout(q, gate, table)
        dem = DetectorErrorModel.from_circuit(circuit, merge=False)
        split = _split_of(dem, width)
        log_f, rates = _decimal_split(_stored(circuit), q, width)
        scale = max(-float(value) for value in log_f)
        for u in range(1, 1 << width):
            model = math.fsum(math.log1p(-pi) for t, pi in split.items() if t & u)
            assert abs(model - float(log_f[u])) <= 1e-12 * scale, (gate, u)
        for t, rate in rates.items():
            if abs(float(rate)) > 2 * CLASS_SPLIT_TOLERANCE * scale:
                assert t in split, (gate, t)
                exact = -math.expm1(-float(rate))
                assert abs(split[t] - exact) <= 1e-13 * scale, (gate, t)
            elif abs(float(rate)) < CLASS_SPLIT_TOLERANCE * scale / 2:
                assert t not in split, (gate, t)
    assert time.perf_counter() - start < 10


@dem_default_only
@pytest.mark.parametrize("q", LARGE_DIMENSIONS)
def test_large_dimension_dem_sample_has_the_class_frequencies(q):
    """
    The model's sampler, against the class probabilities of the table: at this q a sum of uniform
    draws is 0 with probability about 1/q, so the support of a shot is its class.
    """
    rates = {0b1010: Fraction(5, 100), 0b0011: Fraction(2, 100), 0b1000: Fraction(1, 10), 0b0010: Fraction(1, 10),
             0b1111: Fraction(2, 100)}
    circuit = _bell_readout(q, "N2", _channel_from_rates(rates, q, 4))
    stored = _stored(circuit)
    dem = DetectorErrorModel.from_circuit(circuit)
    shots = 400_000
    start = time.perf_counter()
    detectors, _ = dem.sample(shots, seed=13)
    detectors = np.asarray(detectors)
    patterns = (detectors != 0).astype(np.int64) @ np.array([1, 2, 4, 8])
    counts = np.bincount(patterns, minlength=16)
    expected = np.zeros(16)
    expected[0] = 1.0 - math.fsum(stored.values())
    for key, p in stored.items():
        expected[sum(1 << j for j in range(4) if key[j] == STAR)] = p
    assert (counts[expected == 0] == 0).all()
    used = expected > 0
    statistic = float(((counts[used] - shots * expected[used]) ** 2 / (shots * expected[used])).sum())
    assert law.chi_square_survival(statistic, int(used.sum()) - 1) > 1e-6, counts
    starred = detectors[detectors != 0].astype(np.int64)
    bins = np.bincount((starred - 1) * 10 // (q - 1), minlength=10)
    statistic = float(((bins - starred.size / 10) ** 2 / (starred.size / 10)).sum())
    assert law.chi_square_survival(statistic, 9) > 1e-6, bins
    assert time.perf_counter() - start < 10


@dem_chain_only
@pytest.mark.parametrize("q", LARGE_DIMENSIONS)
def test_large_dimension_dem_sample_has_the_class_frequencies_on_the_chain(q):
    """
    The model's sampler, against the class probabilities of the table: at this q a sum of uniform
    draws is 0 with probability about 1/q, so the support of a shot is its class.
    """
    rates = {0b1010: Fraction(5, 100), 0b0011: Fraction(2, 100), 0b1000: Fraction(1, 10), 0b0010: Fraction(1, 10),
             0b1111: Fraction(2, 100)}
    circuit = _bell_readout(q, "N2", _channel_from_rates(rates, q, 4))
    stored = _stored(circuit)
    dem = DetectorErrorModel.from_circuit(circuit)
    shots = 400_000
    start = time.perf_counter()
    detectors, _ = dem.sample(shots, seed=13)
    detectors = np.asarray(detectors)
    patterns = (detectors != 0).astype(np.int64) @ np.array([1, 2, 4, 8])
    counts = np.bincount(patterns, minlength=16)
    expected = np.zeros(16)
    expected[0] = 1.0 - math.fsum(stored.values())
    for key, p in stored.items():
        expected[sum(1 << j for j in range(4) if key[j] == STAR)] = p
    assert (counts[expected == 0] == 0).all()
    # The chi-square takes the cells expected 5 times or more. The others (supports that need a sum
    # of uniform draws to vanish, about 1/q of the time) are pooled, and their count is checked
    # against the Poisson tail of their total.
    used = shots * expected >= 5
    statistic = float(((counts[used] - shots * expected[used]) ** 2 / (shots * expected[used])).sum())
    assert law.chi_square_survival(statistic, int(used.sum()) - 1) > 1e-6, counts
    rare = shots * float(expected[~used & (expected > 0)].sum())
    seen = int(counts[~used].sum())
    below = math.fsum(math.exp(-rare) * rare ** i / math.factorial(i) for i in range(seen))
    assert 1.0 - below > 1e-6, (seen, rare)
    starred = detectors[detectors != 0].astype(np.int64)
    bins = np.bincount((starred - 1) * 10 // (q - 1), minlength=10)
    statistic = float(((bins - starred.size / 10) ** 2 / (starred.size / 10)).sum())
    assert law.chi_square_survival(statistic, 9) > 1e-6, bins
    assert time.perf_counter() - start < 10


BIASED_DIMENSIONS = [3, 5, 7, 101, 1000003]
BIASED_ETAS = [1, 3, 10, 100, 1000]


@pytest.mark.parametrize("d", BIASED_DIMENSIONS)
def test_z_biased_depolarizing_splits_at_every_bias(d):
    """
    The Z-biased two-qudit depolarizing channel has an exact split at every q and bias of this
    sweep (none gives a negative rate), and the split reproduces F(U) for every U. Where a law
    over q**4 outcomes fits, the model's law is the circuit's law.
    """
    for eta in BIASED_ETAS:
        circuit = _bell_readout(d, "N2", _z_biased_depolarizing(d, eta))
        dem = DetectorErrorModel.from_circuit(circuit, merge=False)
        split = _split_of(dem, 4)
        log_f, _ = _decimal_split(_stored(circuit), d, 4)
        scale = max(-float(value) for value in log_f)
        for u in range(1, 16):
            model = math.fsum(math.log1p(-pi) for t, pi in split.items() if t & u)
            assert abs(model - float(log_f[u])) <= 1e-12 * scale, (eta, u)
        if d <= 5:
            exact = np.asarray(law.circuit_law(circuit))
            assert np.abs(np.asarray(law.dem_law(dem)) - exact).max() < 1e-14


@pytest.mark.parametrize("d", [2, 3, 5, 1000003, 2147483629])
def test_negative_rates_raise_and_name_the_gate(d):
    """
    A Z-biased single-qudit channel with no Y-like part (X*Z* = 0) needs a negative rate on X*Z*
    at every q, and an N2 channel with only Z*,I and I,Z* and a strong X*,X* needs one too. The
    refusal names the gate and the class, and gives the weight that the other parts of the
    channel, as independent mechanisms, already put on that class.
    """
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N1", 1, pauli_probs={"X*": 1e-3, "Z*": 1e-2})
    c.add_gate("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-3]")
    with pytest.raises(ValueError, match=r"N1@4:q1 pauli_probs: this channel of class keys has no exact split .* "
                                         r"It gives X\*Z\* the probability 0, but its other parts, as independent "
                                         r"mechanisms, already put (\S+) there \(about p\(X\*\) p\(Z\*\)\), "
                                         r"and an independent X\*Z\* part can only add to that\. Give X\*Z\* at "
                                         r"least about .* list every Pauli in a pauli_probs table"):
        DetectorErrorModel.from_circuit(c)
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N2", 3, 0, pauli_probs={"Z*,I": 1e-3, "I,Z*": 1e-3, "X*,X*": 1e-2})
    c.add_gate("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match=r"N2@4:q3,q0 pauli_probs: .* no exact split .* already put"):
        DetectorErrorModel.from_circuit(c)


def _implied_in_refusal(table, d, num_qudits):
    """(class, weight given, weight the other parts put there) read from the refusal of the table."""
    with pytest.raises(ValueError) as caught:
        DetectorErrorModel.from_circuit(_bell_readout(d, "N1" if num_qudits == 1 else "N2", table))
    match = re.search(r"It gives (\S+) the probability (\S+), but its other parts, as independent mechanisms, "
                      r"already put (\S+) there", str(caught.value))
    assert match, str(caught.value)
    return match.group(1), float(match.group(2)), float(match.group(3))


@pytest.mark.parametrize("table,d,num_qudits,expected", [
    ({"X*": 1e-3, "Z*": 1e-2}, 5, 1, ("X*Z*", 0.0, 1.01e-05)),
    ({"X*": 1e-3, "Z*": 1e-2}, 2147483629, 1, ("X*Z*", 0.0, 1.01e-05)),
    ({"Z*,I": 1e-2, "I,Z*": 1e-2}, 5, 2, ("Z*,Z*", 0.0, 1.03e-04)),
    ({"X*Z*": 1e-3}, 2147483629, 1, ("X*", 0.0, 4.66e-13)),
    ({"Z*,I": 1e-3, "I,Z*": 1e-3, "X*,X*": 1e-2}, 5, 2, ("X*,I", 0.0, 2.5e-03)),
])
def test_refusal_gives_the_weight_the_other_parts_imply(table, d, num_qudits, expected):
    assert _implied_in_refusal(table, d, num_qudits) == expected


@pytest.mark.parametrize("d", [3, 5, 1000003])
def test_the_implied_weight_is_the_one_that_makes_the_channel_split(d):
    """
    The product of X* and Z* subgroups has an X*Z* weight of about p(X*) p(Z*). Without it, the
    refusal reports nearly that weight, and the channel with it splits into the two subgroups.
    """
    rates = {1: Fraction(3, 1000), 2: Fraction(7, 1000)}
    exact = _channel_from_rates(rates, d, 2)
    without = {key: p for key, p in exact.items() if key != "X*Z*"}
    _, given, implied = _implied_in_refusal(without, d, 1)
    assert given == 0.0 and implied == pytest.approx(exact["X*Z*"], rel=6e-3)
    dem = DetectorErrorModel.from_circuit(_bell_readout(d, "N1", exact), merge=False)
    assert _split_of(dem, 2).keys() == {1, 2}


@pytest.mark.parametrize("d,p", [(2, 0.5), (3, 0.9), (3, 1.0), (1000003, 1.0)])
def test_full_mixing_is_refused(d, p):
    """X* at (q - 1) / q is fully mixing on X (exactly 0.5 at q = 2), and above it the channel is beyond."""
    circuit = _bell_readout(d, "N1", {"X*": p})
    with pytest.raises(ValueError, match="N1@2:q0 pauli_probs: .* fully mixing on a subgroup"):
        DetectorErrorModel.from_circuit(circuit)


def test_just_below_full_mixing_is_split():
    """The float 2/3 is below 2/3 by about 3.7e-17, so X* at q = 3 is not quite fully mixing: pi_X rounds to 1."""
    assert Fraction(2 / 3) < Fraction(2, 3)
    dem = DetectorErrorModel.from_circuit(_bell_readout(3, "N1", {"X*": 2 / 3}), merge=False)
    assert _split_of(dem, 2) == {1: 1.0}


# --------------------------------------------------------------------------
# What the subgroup mechanisms of a split work with, unchanged

@pytest.mark.parametrize("q", [3] + LARGE_DIMENSIONS)
def test_split_mechanisms_work_everywhere_a_subgroup_mechanism_does(q, tmp_path):
    """Files round trip, lines need no approximate=True, and the T-free model of sdim.magic agrees."""
    rng = np.random.default_rng(q % 997)
    circuit = _small_circuit(q, _channel_from_rates(_random_rates(rng, 2, zeros=0), q, 2),
                             _channel_from_rates(_random_rates(rng, 4), q, 4))
    for merge in (False, True):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        assert dem.mechanisms and all(m.table is None for m in dem.mechanisms)
        assert any("[X*" in m.source or "[Z*" in m.source or "[I," in m.source for m in dem.mechanisms)
        path = tmp_path / f"model_{merge}.dem"
        dem.write_to_file(path)
        assert DetectorErrorModel.read_from_file(path) == dem
        # Subgroup mechanisms need no approximate=True, which only table mechanisms do.
        dem.to_generator_lines()
        model = magic.model(circuit, merge=merge)
        assert as_dem(model) == dem and str(as_dem(model)) == str(dem)
    if q == 3:
        assert not DetectorErrorModel.from_circuit(circuit).to_lines().approximate


def test_class_rows_share_one_split_per_table():
    """Gates of one add_gate call share their table, so the split runs once, and each gate gets its rows."""
    d = 1000003
    c = Circuit(6, d)
    c.add_gate("RESET", list(range(6)))
    c.add_gate("N1", list(range(6)), pauli_probs=_channel_from_rates({1: Fraction(1, 100), 2: Fraction(1, 50)}, d, 2))
    c.add_gate("M", list(range(6)))
    for q in range(6):
        c.add_gate("DETECTOR", expr=f"rec[{q - 6}]")
    dem = DetectorErrorModel.from_circuit(c, merge=False)
    # Only X* reaches a detector (Z* commutes with M), one mechanism per gate.
    assert [m.source for m in dem.mechanisms] == [f"N1[X*]@{6 + q}:q{q}" for q in range(6)]
    assert all(m.probability == pytest.approx(0.01, rel=1e-13) for m in dem.mechanisms)


def test_compile_cost_does_not_depend_on_d_and_is_near_linear():
    """
    The split costs a fixed number of terms per distinct table, and each row is an ordinary
    subgroup mechanism, so compiling a chain of class gates costs the same at q = 3 and at
    q = 2147483629, and 16 times the gates costs about 16 times the time.
    """
    def chain(num_gates, d):
        rates = {1: Fraction(1, 100), 2: Fraction(1, 200), 3: Fraction(1, 1000)}
        table = _channel_from_rates(rates, d, 2)
        two = _channel_from_rates({5: Fraction(1, 1000), 15: Fraction(1, 500)}, d, 4)
        c = Circuit(8, d)
        c.add_gate("RESET", list(range(8)))
        for i in range(num_gates):
            c.add_gate("CNOT", i % 8, (i + 3) % 8)
            c.add_gate("N1", i % 8, pauli_probs=table)
            c.add_gate("N2", i % 8, (i + 5) % 8, pauli_probs=two)
        c.add_gate("M", list(range(8)))
        for q in range(8):
            c.add_gate("DETECTOR", expr=f"rec[{q - 8}]")
        return c

    def seconds(circuit):
        return min(_timed(lambda: DetectorErrorModel.from_circuit(circuit)) for _ in range(3))

    small, large = chain(250, 3), chain(4000, 3)
    seconds(small)  # compiles the kernels
    times = {"small": seconds(small), "large": seconds(large), "large_d": seconds(chain(4000, 2147483629))}
    assert times["large"] < 40 * times["small"] + 0.05, times
    assert times["large_d"] < 3 * times["large"] + 0.05, times


def _timed(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


# --------------------------------------------------------------------------
# Near full mixing: F(U) close to 0, where a rounded x_U = F(U) - 1 would lose 2**-53 / F(U)

def test_near_full_mixing_tables_from_the_review():
    # Exact rates X 0.9999 and Z 0.001: a split exists, and a rounded x_U used to refuse it.
    circuit = _bell_readout(3, "N1", {"X*": 0.6661556, "Z*": 0.00022226666666666666, "X*Z*": 0.0004444})
    dem = DetectorErrorModel.from_circuit(circuit, merge=False)
    split = _split_of(dem, 2)
    assert split.keys() == {1, 2}
    assert split[1] == pytest.approx(0.9999, abs=1e-13) and split[2] == pytest.approx(0.001, rel=1e-10)
    assert np.abs(np.asarray(law.dem_law(dem)) - np.asarray(law.circuit_law(circuit))).max() < 1e-13
    # The exact rate of X*Z* is about -2.1e-12, beyond the tolerance (about 2.8e-13 here), and a
    # rounded x_U used to accept it with a spurious pi of 2.8e-10.
    circuit = _bell_readout(3, "N1", {"X*": 0.662222156, "Z*": 0.0022222226666666666, "X*Z*": 0.004444444})
    _, rates = _decimal_split(_stored(circuit), 3, 2)
    assert -3e-12 < float(rates[3]) < -1e-12
    with pytest.raises(ValueError, match=r"N1@2:q0 pauli_probs: .* It gives X\*Z\* the probability 4\.44e-03, "
                                         r"but its other parts"):
        DetectorErrorModel.from_circuit(circuit)


@pytest.mark.parametrize("d", [3, 5, 1000003, 2147483629])
@pytest.mark.parametrize("width", [2, 4])
def test_rates_near_one_against_the_exact_split(d, width):
    """
    One random rate pi_T in [0.99, 0.9999999] and up to two small ones, as fractions, rounded to a
    float table. The model is checked against the 50-digit split of that float table: each pi_T
    is within (1 - pi_T) 2**-47 L + 2**-52 of it (a rate keeps the absolute precision of L, the
    largest |log F(U)|), a subgroup is in the model exactly when its 50-digit rate is above the
    rounding tolerance, and a 50-digit rate below twice the tolerance means a refusal. At q = 3
    the model's law is the circuit's law.
    """
    rng = np.random.default_rng([d % 10007, width])
    gate = "N1" if width == 2 else "N2"
    checked = 0
    for _ in range(12):
        subgroups = rng.choice(np.arange(1, 1 << width), size=3, replace=False).tolist() if width == 4 else \
            rng.permutation([1, 2, 3]).tolist()
        gap = Fraction(10) ** -int(rng.integers(2, 8)) * Fraction(int(rng.integers(1, 10)), 10)
        rates = {subgroups[0]: 1 - gap}
        for t in subgroups[1:int(rng.integers(1, 4))]:
            rates[t] = Fraction(int(rng.integers(1, 200)), 10000)
        circuit = _bell_readout(d, gate, _channel_from_rates(rates, d, width))
        log_f, exact = _decimal_split(_stored(circuit), d, width)
        scale = max(-float(value) for value in log_f)
        lowest = min(float(rate) for rate in exact.values())
        if lowest < -2 * CLASS_SPLIT_TOLERANCE * scale:
            # The rounded weights moved the channel off the product form: it must be refused.
            with pytest.raises(ValueError, match="no exact split"):
                DetectorErrorModel.from_circuit(circuit)
            continue
        if lowest < -CLASS_SPLIT_TOLERANCE * scale / 2:
            continue  # within a factor 2 of the tolerance, where either answer is right
        dem = DetectorErrorModel.from_circuit(circuit, merge=False)
        split = _split_of(dem, width)
        for t, rate in exact.items():
            if abs(float(rate)) > 2 * CLASS_SPLIT_TOLERANCE * scale:
                assert t in split, t
                with localcontext() as context:
                    context.prec = 50
                    pi = float(1 - (-rate).exp())
                assert abs(split[t] - pi) <= (1 - pi) * 2.0 ** -47 * scale + 2.0 ** -52, (t, split[t], pi)
            elif abs(float(rate)) < CLASS_SPLIT_TOLERANCE * scale / 2:
                assert t not in split, t
        if d == 3:
            exact_law = np.asarray(law.circuit_law(circuit))
            assert np.abs(np.asarray(law.dem_law(dem)) - exact_law).max() < 1e-12
        checked += 1
    assert checked >= 8

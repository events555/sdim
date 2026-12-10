"""
Class keys of pauli_probs: X*, Z*, X*Z* on N1 and words such as Z*,Z* on N2.

A class key names the Paulis whose non-zero exponents sit exactly on its starred coordinates, and
its probability is spread uniformly over them.  These tests cover the key grammar, the stored
form and the circuit file round trip.
"""

import random
import re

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

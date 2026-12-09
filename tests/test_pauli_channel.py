"""
Tests for per-Pauli noise channels on N1 and N2 (pauli_probs): the key grammar of
sdim.pauli_channel, the form Circuit.add_gate stores, the .chp round trip, the old noise forms
writing the same files as before, every simulator path accepting the channel, and the guards of
the DEMs that do not support it yet.
"""

import fractions
import functools
import math
import operator
import random
import re
import types
from collections import OrderedDict

import numpy as np
import pytest

from sdim.circuit import Circuit
from sdim.circuit_io import read_circuit, write_circuit
from sdim.dem import DetectorErrorModel
from sdim.dem_legacy import DetectorErrorModel as LegacyDetectorErrorModel
from sdim.pauli_channel import canonical_pauli_probs, format_pauli_key, parse_pauli_key
from sdim.program import Program
from sdim.tableau.tableau_prime import ExtendedTableau

# The large primes of the plan's scaling requirement, and the largest dimension sdim accepts.
LARGE_PRIMES = [65537, 1000003, 2147483629, 2 ** 31 - 1]
DIMENSIONS = [2, 3, 5] + LARGE_PRIMES


def _spellings(exponent, letter):
    """Every way to write letter^exponent in one word, built from the grammar, not from format_pauli_key."""
    if exponent == 0:
        return [""]
    spellings = [f"{letter}{exponent}", f"{letter}^{exponent}"]
    if exponent == 1:
        spellings.append(letter)
    return spellings


def _words(a, b):
    """Every spelling of the one-qudit word X^a Z^b (I for the identity)."""
    if a == b == 0:
        return ["I"]
    return [x + z for x in _spellings(a, "X") for z in _spellings(b, "Z")]


def _sample_exponents(d, count, rng):
    """All exponents 0 to d - 1 for small d, else the edges and a random sample."""
    if d <= 7:
        return list(range(d))
    return sorted({0, 1, 2, d - 2, d - 1} | {rng.randrange(d) for _ in range(count)})


# --------------------------------------------------------------------------
# Key grammar


@pytest.mark.parametrize("d", DIMENSIONS)
def test_one_qudit_words_name_the_right_exponents(d):
    rng = random.Random(d)
    exponents = _sample_exponents(d, 6, rng)
    for a in exponents:
        for b in exponents:
            if a == b == 0:
                continue
            for word in _words(a, b):
                assert parse_pauli_key(word, d, 1) == (a, b), word
            assert parse_pauli_key((a, b), d, 1) == (a, b)
            assert parse_pauli_key(format_pauli_key((a, b)), d, 1) == (a, b)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_two_qudit_keys_name_the_right_exponents(d):
    rng = random.Random(d + 1)
    exponents = _sample_exponents(d, 2, rng)
    pairs = [(a, b) for a in exponents for b in exponents]
    for a1, b1 in pairs:
        for a2, b2 in pairs:
            expected = (a1, b1, a2, b2)
            if not any(expected):
                continue
            for first in _words(a1, b1):
                for second in _words(a2, b2):
                    assert parse_pauli_key(f"{first},{second}", d, 2) == expected
            assert parse_pauli_key(expected, d, 2) == expected
            assert parse_pauli_key(format_pauli_key(expected), d, 2) == expected


@pytest.mark.parametrize("d", [2, 3, 7, 11, 101, 65537, 2147483629])
def test_fast_and_slow_word_parsers_agree(d):
    """_parse_word reads valid words with a regular expression and hands the rest to the character loop."""
    from sdim.pauli_channel import _parse_word, _parse_word_slowly
    rng = random.Random(d)
    alphabet = ["X", "Z", "I", "^", "0", "1", "2", "9", "Y", "x", "z", "-", "_"] + [str(d - 1), str(d), str(d + 1)]
    for _ in range(4000):
        word = "".join(rng.choice(alphabet) for _ in range(rng.randrange(6)))
        try:
            expected = _parse_word_slowly(word, d, word)
        except ValueError as error:
            with pytest.raises(ValueError) as fast_error:
                _parse_word(word, d, word)
            assert str(fast_error.value) == str(error)
            continue
        assert _parse_word(word, d, word) == expected, word


def test_the_documented_examples():
    d = 5
    assert [parse_pauli_key(word, d, 1) for word in ["X", "X2", "Z", "Z3", "XZ", "X2Z", "XZ4", "X2Z3", "X^2Z"]] == [
        (1, 0), (2, 0), (0, 1), (0, 3), (1, 1), (2, 1), (1, 4), (2, 3), (2, 1)]
    assert parse_pauli_key("X^2Z^3", d, 1) == (2, 3)
    assert parse_pauli_key("X1Z1", d, 1) == (1, 1)
    assert [parse_pauli_key(key, d, 2) for key in ["Z,Z", "X2Z,I", "I,Z3"]] == [(0, 1, 0, 1), (2, 1, 0, 0), (0, 0, 0, 3)]
    # At d = 2 Y is XZ up to a phase, which a Pauli channel does not see.
    assert parse_pauli_key("XZ", 2, 1) == (1, 1)


def test_large_prime_exponents():
    for d in LARGE_PRIMES:
        assert parse_pauli_key(f"X{d - 1}Z", d, 1) == (d - 1, 1)
        assert parse_pauli_key(f"X^{d - 1}Z^{d - 2}", d, 1) == (d - 1, d - 2)
        assert parse_pauli_key(f"I,Z{d - 1}", d, 2) == (0, 0, 0, d - 1)
        assert parse_pauli_key((d - 1, 0, 0, d - 1), d, 2) == (d - 1, 0, 0, d - 1)
        assert format_pauli_key((d - 1, 1, 0, 0)) == f"X{d - 1}Z,I"


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_exponent_range_boundary_at_large_d(d, tmp_path):
    """Exponent d - 1 is the largest one, d is refused, and nothing here loops over the d residues."""
    top = d - 1
    accepted = {
        f"X{top}": (top, 0), f"Z^{top}": (0, top), f"X{top}Z{top}": (top, top), f"X^{top}Z": (top, 1),
        (top, top): (top, top),
    }
    for key, expected in accepted.items():
        assert parse_pauli_key(key, d, 1) == expected
    assert parse_pauli_key(f"X{top}Z{top},X{top}Z{top}", d, 2) == (top, top, top, top)
    assert parse_pauli_key((top, 0, 0, top), d, 2) == (top, 0, 0, top)
    for key in [f"X{d}", f"Z^{d}", f"XZ{d}", f"X{d + 1}", f"X{d * 10}", f"X{top}0"]:
        with pytest.raises(ValueError, match="not reduced mod d"):
            parse_pauli_key(key, d, 1)
    for key in [f"I,X{d}", f"Z{d},I"]:
        with pytest.raises(ValueError, match="not reduced mod d"):
            parse_pauli_key(key, d, 2)
    for key in [(d, 0), (0, d), (top, d)]:
        with pytest.raises(ValueError, match="not reduced mod d"):
            parse_pauli_key(key, d, 1)
    with pytest.raises(ValueError, match="not reduced mod d"):
        parse_pauli_key((0, 0, d, 0), d, 2)
    # Through add_gate and a circuit file.
    c = Circuit(2, d)
    c.add_gate("N1", [0, 1], pauli_probs={f"X{top}Z": 0.25, (1, top): 0.125, "Z": 0.5})
    c.add_gate("N2", 0, 1, pauli_probs={f"X{top},Z{top}": 0.5, (top, top, top, top): 2.0 ** -60})
    with pytest.raises(ValueError, match="not reduced mod d"):
        c.add_gate("N1", 0, pauli_probs={f"X{d}": 0.1})
    with pytest.raises(ValueError, match="not reduced mod d"):
        c.add_gate("N2", 0, 1, pauli_probs={(0, 0, 0, d): 0.1})
    assert c.operations[0].params["pauli_probs"] == {(0, 1): 0.5, (1, top): 0.125, (top, 1): 0.25}
    path, text = _write(c, tmp_path, "large.chp")
    assert text.splitlines()[3:] == [
        f'N1 0 pauli_probs="Z:0.5 XZ{top}:0.125 X{top}Z:0.25"',
        f'N1 1 pauli_probs="Z:0.5 XZ{top}:0.125 X{top}Z:0.25"',
        f'N2 0 1 pauli_probs="X{top},Z{top}:0.5 X{top}Z{top},X{top}Z{top}:{2.0 ** -60!r}"',
    ]
    read = read_circuit(path)
    assert [op.params for op in read.operations] == [op.params for op in c.operations]
    path_again, again = _write(read, tmp_path, "large_again.chp")
    assert again == text
    bad = tmp_path / "bad_large.chp"
    bad.write_text(f'#\nd {d}\nN1 0 pauli_probs="X{d}:0.1"\n')
    with pytest.raises(ValueError, match="not reduced mod d"):
        read_circuit(str(bad))


def test_results_are_python_ints():
    for key, n in [("X2Z", 1), ("I,Z3", 2), ((np.int64(2), np.uint8(1)), 1), ((np.int32(0), 0, np.int16(1), 0), 2)]:
        result = parse_pauli_key(key, 5, n)
        assert type(result) is tuple and all(type(value) is int for value in result), result
    assert parse_pauli_key("X", np.int64(3), 1) == (1, 0)


def test_format_pauli_key():
    assert format_pauli_key((1, 0)) == "X"
    assert format_pauli_key((2, 0)) == "X2"
    assert format_pauli_key((0, 1)) == "Z"
    assert format_pauli_key((2, 3)) == "X2Z3"
    assert format_pauli_key((0, 0, 0, 3)) == "I,Z3"
    assert format_pauli_key((1, 1, 1, 0)) == "XZ,X"
    assert format_pauli_key((0, 0)) == "I"
    assert format_pauli_key((np.int64(4), 0)) == "X4"
    for bad in [(1,), (1, 0, 0), (1, 0, 0, 0, 0), (-1, 0), (1.0, 0), (True, 0), ("1", 0)]:
        with pytest.raises(ValueError, match="Cannot write"):
            format_pauli_key(bad)


# Each entry: (key, d, num_qudits, a fragment of the message).
REJECTED_KEYS = [
    # String exponents of 0 or at least d, which are not reduced mod d, and leading zeros
    ("X0", 3, 1, "exponent 0"),
    ("Z0", 3, 1, "exponent 0"),
    ("X0Z", 3, 1, "exponent 0"),
    ("X^0", 3, 1, "exponent 0"),
    ("X00", 3, 1, "exponent 00"),
    ("X2", 2, 1, "not in 1 to d - 1 = 1"),
    ("X3", 3, 1, "not reduced mod d"),
    ("Z5", 5, 1, "not reduced mod d"),
    ("XZ7", 5, 1, "not reduced mod d"),
    ("I,X5", 5, 2, "not reduced mod d"),
    ("X1000003", 1000003, 1, "not reduced mod d"),
    ("X" + "9" * 5000, 1000003, 1, "not reduced mod d"),
    ("X01", 5, 1, "leading zero"),
    ("Z^02", 5, 1, "leading zero"),
    # Tuples of the wrong length or with entries outside 0 to d - 1
    ((1,), 3, 1, "has 1 exponents"),
    ((1, 0, 0), 3, 1, "has 3 exponents"),
    ((1, 0, 0, 0), 3, 1, "has 4 exponents"),
    ((), 3, 1, "has 0 exponents"),
    ((1, 0), 3, 2, "has 2 exponents"),
    ((1, 0, 0, 0, 0), 3, 2, "has 5 exponents"),
    ((3, 0), 3, 1, "not in 0 to d - 1 = 2"),
    ((-1, 0), 3, 1, "not reduced mod d"),
    ((0, 0, 0, 5), 5, 2, "not reduced mod d"),
    ((1000003, 0), 1000003, 1, "not reduced mod d"),
    ((1.0, 0), 3, 1, "integers"),
    ((True, 0), 3, 1, "integers"),
    ((np.bool_(True), 0), 3, 1, "integers"),
    (("1", 0), 3, 1, "integers"),
    ((None, 0), 3, 1, "integers"),
    # The identity
    ("I", 3, 1, "identity"),
    ("I,I", 3, 2, "identity"),
    ((0, 0), 3, 1, "identity"),
    ((0, 0, 0, 0), 3, 2, "identity"),
    # Letters in the wrong order, repeated, unknown, or combined with I
    ("ZX", 3, 1, "Z before X"),
    ("Z2X", 3, 1, "Z before X"),
    ("ZX2", 3, 1, "Z before X"),
    ("X,ZX", 3, 2, "Z before X"),
    ("XX", 3, 1, "repeats X"),
    ("X2X", 3, 1, "repeats X"),
    ("ZZ", 3, 1, "repeats Z"),
    ("XZZ", 3, 1, "repeats Z"),
    ("Y", 2, 1, "no Y"),
    ("XY", 2, 1, "no Y"),
    ("x", 3, 1, "upper case"),
    ("Xz", 3, 1, "upper case"),
    ("i,X", 3, 2, "upper case"),
    ("IX", 3, 1, "I stands alone"),
    ("XI", 3, 1, "I stands alone"),
    ("I2", 3, 1, "I stands alone"),
    ("II", 3, 1, "I stands alone"),
    ("X^", 3, 1, "caret that no exponent follows"),
    ("X^Z", 3, 1, "caret that no exponent follows"),
    ("X^^2", 3, 1, "caret that no exponent follows"),
    ("^2", 3, 1, "caret must follow"),
    ("2", 3, 1, "exponent must follow"),
    ("2X", 3, 1, "exponent must follow"),
    ("X-1", 3, 1, "holds '-'"),
    ("X+1", 3, 1, "holds '+'"),
    ("X1_0", 13, 1, "holds '_'"),
    ("X²", 3, 1, "holds"),        # a superscript 2, which str.isdigit accepts
    ("X١", 3, 1, "holds"),        # an Arabic-Indic 1, which int() accepts
    ("X*", 3, 1, "holds '*'"),
    ("X:", 3, 1, "holds ':'"),
    # Whitespace anywhere
    (" X", 3, 1, "whitespace"),
    ("X ", 3, 1, "whitespace"),
    ("X Z", 3, 1, "whitespace"),
    ("X, Z", 3, 2, "whitespace"),
    ("X,\tZ", 3, 2, "whitespace"),
    ("X\n", 3, 1, "whitespace"),
    ("X ", 3, 1, "whitespace"),
    # Empty words and keys
    ("", 3, 1, "empty word"),
    ("X,", 3, 2, "empty word"),
    (",Z", 3, 2, "empty word"),
    (",", 3, 2, "empty word"),
    # The number of words
    ("X", 3, 2, "has 1 word, but N2"),
    ("XZ", 3, 2, "has 1 word, but N2"),
    ("I", 3, 2, "has 1 word, but N2"),
    ("X,Z,I", 3, 2, "has 3 words, but N2"),
    ("X,Z", 3, 1, "has 2 words, but N1"),
    ("X,I", 3, 1, "has 2 words, but N1"),
    ("I,X", 3, 1, "has 2 words, but N1"),
    (",", 3, 1, "has 2 words, but N1"),
    # Keys of other types
    ([1, 0], 3, 1, "string such as"),
    (1, 3, 1, "string such as"),
    (None, 3, 1, "string such as"),
    (b"X", 3, 1, "string such as"),
    (frozenset({1}), 3, 1, "string such as"),
]


@pytest.mark.parametrize("key,d,num_qudits,message", REJECTED_KEYS)
def test_rejected_keys(key, d, num_qudits, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_pauli_key(key, d, num_qudits)


@pytest.mark.parametrize("d,num_qudits", [(1, 1), (0, 1), (2.0, 1), (True, 1), ("3", 1), (3, 0), (3, 3), (3, 1.0),
                                          (3, True), (3, None)])
def test_rejected_dimension_or_qudit_count(d, num_qudits):
    with pytest.raises(ValueError):
        parse_pauli_key("X", d, num_qudits)


def test_canonical_pauli_probs_on_its_own():
    assert canonical_pauli_probs({"Z": 0.5, "X2": 0.25, (1, 1): 0.0}, 3, 1) == {(0, 1): 0.5, (2, 0): 0.25}
    assert canonical_pauli_probs({}, 3, 2) == {}
    with pytest.raises(ValueError, match="^my table: Pauli key 'X3'"):
        canonical_pauli_probs({"X3": 0.1}, 3, 1, name="my table")
    with pytest.raises(ValueError, match="^my table sums to 1.5"):
        canonical_pauli_probs({"X": 0.75, "Z": 0.75}, 3, 1, name="my table")
    with pytest.raises(ValueError, match="^pauli_probs must be a mapping"):
        canonical_pauli_probs([("X", 0.1)], 3, 1)
    with pytest.raises(ValueError, match="dimension d must be an integer"):
        canonical_pauli_probs({}, 1, 1)


# --------------------------------------------------------------------------
# What add_gate stores


def test_stored_form_of_the_documented_example():
    c = Circuit(2, 5)
    c.add_gate("N1", 0, pauli_probs={"X": 1e-3, "X2": 1e-3, "Z": 1e-2, "X2Z": 5e-4})
    c.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4})
    n1, n2 = (op.params for op in c.operations)
    # Only pauli_probs: noise_channel and prob get no default.
    assert list(n1) == ["pauli_probs"] and list(n2) == ["pauli_probs"]
    # Sorted by exponents, compared as lists so that the order counts.
    assert list(n1["pauli_probs"].items()) == [((0, 1), 1e-2), ((1, 0), 1e-3), ((2, 0), 1e-3), ((2, 1), 5e-4)]
    assert list(n2["pauli_probs"].items()) == [((0, 0, 0, 3), 1e-4), ((0, 1, 0, 1), 2e-3), ((2, 1, 0, 0), 1e-4)]


def test_stored_form_types_and_dropped_zeros():
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs={"X2Z2": 0.5, "X": np.float32(0.25), (0, 1): fractions.Fraction(1, 8),
                                     "XZ": 0, "X2": np.float64(0.0), "Z2": -0.0, (1, 2): np.int64(0)})
    stored = c.operations[0].params["pauli_probs"]
    assert type(stored) is dict
    assert list(stored) == [(0, 1), (1, 0), (2, 2)]
    for key, value in stored.items():
        assert type(key) is tuple and all(type(entry) is int for entry in key)
        assert type(value) is float
    assert stored == {(0, 1): 0.125, (1, 0): float(np.float32(0.25)), (2, 2): 0.5}


def test_other_input_gives_a_new_dict_and_is_left_alone():
    for table in [{"Z": 0.25, "X": 0.5}, {(1, 0): 0.5, (0, 1): 0.25}, {(0, 1): 0.25, (1, 0): 0.5, (1, 1): 0.0},
                  {(0, 1): 0.25, (1, 0): np.float64(0.5)}, {(0, 1): 0.25, (np.int64(1), 0): 0.5}, {(0, 1): 1}]:
        original = dict(table)
        c = Circuit(1, 3)
        c.add_gate("N1", 0, pauli_probs=table)
        stored = c.operations[0].params["pauli_probs"]
        assert stored is not table and table == original
        assert all(type(value) is float for value in stored.values())
        assert all(type(entry) is int for key in stored for entry in key)


def test_a_stored_table_is_shared_across_calls():
    """A table already in the stored form is kept as it is, so the gates of many calls share one dict."""
    c = Circuit(3, 5)
    c.add_gate("N1", 0, pauli_probs={"X": 0.1, "Z2": 0.2})
    table = c.operations[0].params["pauli_probs"]
    c.add_gate("N1", [1, 2], pauli_probs=table)
    c.add_gate("NOISE1", 2, pauli_probs=table)
    assert all(op.params["pauli_probs"] is table for op in c.operations)
    assert c.operations[1].params is c.operations[2].params
    assert c.operations[0].params is not c.operations[1].params
    pair = {(0, 1, 0, 1): 0.5}
    c.add_gate("N2", 0, [1, 2], pauli_probs=pair)
    assert all(op.params["pauli_probs"] is pair for op in c.operations[4:])
    # The same dict at another dimension, or for the other gate, is checked again and copied or refused.
    other = Circuit(2, 3)
    other.add_gate("N1", 0, pauli_probs=table)
    with pytest.raises(ValueError, match="has 2 exponents"):
        other.add_gate("N2", 0, 1, pauli_probs=table)
    with pytest.raises(ValueError, match="not reduced mod d"):
        Circuit(1, 2).add_gate("N1", 0, pauli_probs=table)


def test_other_mappings_are_accepted():
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs=types.MappingProxyType({"Z": 0.5}))
    c.add_gate("N1", 0, pauli_probs=OrderedDict([("X", 0.25), ("Z", 0.25)]))
    assert [op.params["pauli_probs"] for op in c.operations] == [{(0, 1): 0.5}, {(0, 1): 0.25, (1, 0): 0.25}]
    assert all(type(op.params["pauli_probs"]) is dict for op in c.operations)


def test_empty_channel():
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={})
    c.add_gate("N2", 0, 1, pauli_probs={"X,I": 0.0, (0, 0, 1, 2): 0})
    assert [op.params for op in c.operations] == [{"pauli_probs": {}}, {"pauli_probs": {}}]


def test_pauli_probs_none_is_the_same_as_leaving_it_out():
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs=None)
    c.add_gate("N1", 0, prob=0.2, pauli_probs=None)
    c.add_gate("N2", 0, 1, pauli_probs=None)
    expected = Circuit(2, 3)
    expected.add_gate("N1", 0)
    expected.add_gate("N1", 0, prob=0.2)
    expected.add_gate("N2", 0, 1)
    assert [op.params for op in c.operations] == [op.params for op in expected.operations]
    assert [list(op.params) for op in c.operations] == [list(op.params) for op in expected.operations]


def test_gates_of_one_call_share_one_params_dict():
    c = Circuit(4, 3)
    c.add_gate("N1", [0, 1, 2], pauli_probs={"X": 0.1})
    c.add_gate("N2", 0, [1, 2, 3], pauli_probs={"X,Z": 0.1})
    c.add_gate("N2", [0, 1], [2, 3], pauli_probs={"X,Z": 0.1})
    c.add_gate("N1", 3, pauli_probs={"X": 0.1})
    ops = c.operations
    assert all(op.params is ops[0].params for op in ops[:3])
    assert all(op.params is ops[3].params for op in ops[3:6])
    assert ops[6].params is ops[7].params
    assert ops[8].params is not ops[0].params and ops[8].params == ops[0].params


def test_aliases_and_from_operation_list():
    c = Circuit(2, 3)
    c.add_gate("NOISE1", 0, pauli_probs={"X2": 0.3})
    c.add_gate("noise2", 0, 1, pauli_probs={"I,Z": 0.4})
    assert [op.name for op in c.operations] == ["N1", "N2"]
    copy = Circuit.from_operation_list(c.operations, 2, 3)
    assert [op.params for op in copy.operations] == [{"pauli_probs": {(2, 0): 0.3}}, {"pauli_probs": {(0, 0, 0, 1): 0.4}}]


def test_sum_of_exactly_one_is_allowed():
    c = Circuit(2, 2)
    c.add_gate("N1", 0, pauli_probs={"X": 0.5, "Z": 0.25, "XZ": 0.25})
    c.add_gate("N1", 0, pauli_probs={"Z": 1})
    c.add_gate("N1", 0, pauli_probs={"X": 0.7, "Z": 0.2, "XZ": 0.1})
    assert math.fsum(c.operations[0].params["pauli_probs"].values()) == 1.0
    assert c.operations[1].params["pauli_probs"] == {(0, 1): 1.0}


def test_sum_check_is_exact():
    """
    Ten entries of 0.1 and one of 2**-53: adding left to right gives exactly 1, but the exact sum of
    these floats is 1 + 1.5 * 2**-53.  The ten entries of 0.1 alone sum to 1 + 2**-54, which math.fsum
    rounds to 1.0, and they are refused too.
    """
    keys = sorted((x1, z1, x2, z2) for x1 in (0, 1) for z1 in (0, 1) for x2 in (0, 1) for z2 in (0, 1))[1:]
    tiny = 2.0 ** -53
    table = {key: 0.1 for key in keys[:10]}
    table[keys[-1]] = tiny
    assert functools.reduce(operator.add, table.values(), 0.0) == 1.0
    assert sum(map(fractions.Fraction, table.values())) > 1
    c = Circuit(2, 2)
    with pytest.raises(ValueError, match=r"N2 pauli_probs sums to 1\.0000000000000002, which is more than 1 by "):
        c.add_gate("N2", 0, 1, pauli_probs=table)
    del table[keys[-1]]
    assert math.fsum(table.values()) == 1.0 and sum(map(fractions.Fraction, table.values())) == 1 + fractions.Fraction(1, 2 ** 54)
    with pytest.raises(ValueError, match=r"N2 pauli_probs sums to 1\.0, which is more than 1 by 5\.551115123125783e-17"):
        c.add_gate("N2", 0, 1, pauli_probs=table)
    assert c.operations == []


@pytest.mark.parametrize("table", [
    {"X": 1.0, "Z": 5e-324},
    {"X": 0.5, "Z": 0.5000000000000001},
    {"X": 0.1, "Z": 0.2, "XZ": 0.7000000000000001},
])
def test_sum_above_one_by_less_than_half_an_ulp_is_refused(table):
    """math.fsum rounds each of these sums to 1.0, but each exceeds 1."""
    assert math.fsum(table.values()) == 1.0
    assert sum(map(fractions.Fraction, table.values())) > 1
    with pytest.raises(ValueError, match="which is more than 1 by"):
        canonical_pauli_probs(table, 3, 1)
    with pytest.raises(ValueError, match="which is more than 1 by"):
        Circuit(1, 3).add_gate("N1", 0, pauli_probs=table)
    # The same table in the stored form does not slip through the stored-form shortcut.
    stored = dict(sorted((parse_pauli_key(key, 3, 1), value) for key, value in table.items()))
    with pytest.raises(ValueError, match="which is more than 1 by"):
        canonical_pauli_probs(stored, 3, 1)


def test_sum_check_agrees_with_exact_fractions():
    """The table is accepted exactly when the exact sum of its floats is at most 1."""
    rng = random.Random(7)
    keys = [(a, b) for a in range(5) for b in range(5)][1:]
    for _ in range(3000):
        k = rng.randrange(1, 6)
        values = [rng.random() for _ in range(k)]
        scale = math.fsum(values)
        values = [v / scale for v in values]  # sums to 1 up to rounding, on either side
        for i in range(k):
            values[i] = rng.choice([values[i], math.nextafter(values[i], 0.0), math.nextafter(values[i], 1.0)])
        table = dict(zip(rng.sample(keys, k), values))
        exact_ok = sum(map(fractions.Fraction, values)) <= 1
        try:
            canonical_pauli_probs(table, 5, 1)
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == exact_ok, values
        # The stored-form shortcut decides the same way.
        stored = dict(sorted(table.items()))
        if exact_ok:
            assert canonical_pauli_probs(stored, 5, 1) is stored
        else:
            with pytest.raises(ValueError, match="which is more than 1 by"):
                canonical_pauli_probs(stored, 5, 1)


@pytest.mark.parametrize("gate,qudits,table,message", [
    ("N1", (0,), {"X": 0.6, "Z": 0.5}, "sums to 1.1"),
    ("N1", (0,), {"X": 1.5}, "sums to 1.5"),
    ("N1", (0,), {"X": -0.1}, "must be finite and not negative"),
    ("N1", (0,), {"X": -1e-300}, "must be finite and not negative"),
    ("N1", (0,), {"X": float("nan")}, "must be finite and not negative"),
    ("N1", (0,), {"X": float("inf")}, "must be finite and not negative"),
    ("N1", (0,), {"X": -float("inf")}, "must be finite and not negative"),
    ("N1", (0,), {"X": np.float64("nan")}, "must be finite and not negative"),
    ("N1", (0,), {"X": 10 ** 400}, "must be finite and not negative"),
    ("N1", (0,), {"X": "0.1"}, "not a real number"),
    ("N1", (0,), {"X": True}, "not a real number"),
    ("N1", (0,), {"X": None}, "not a real number"),
    ("N1", (0,), {"X": 0.1j}, "not a real number"),
    ("N1", (0,), {"X": [0.1]}, "not a real number"),
    ("N1", (0,), {"X": 0.1, (1, 0): 0.1}, "names the Pauli X twice, as 'X' and as \\(1, 0\\)"),
    ("N1", (0,), {"X": 0.1, "X1": 0.0}, "names the Pauli X twice"),
    ("N1", (0,), {"X^2Z": 0.1, "X2Z": 0.1}, "names the Pauli X2Z twice"),
    ("N1", (0,), {(2, 1): 0.1, (np.int64(2), 1): 0.1}, None),  # the same tuple: one dict key
    ("N2", (0, 1), {"X,I": 0.1, (1, 0, 0, 0): 0.1}, "names the Pauli X,I twice"),
    ("N2", (0, 1), {"I,Z": 0.1, "I,Z1": 0.1}, "names the Pauli I,Z twice"),
    ("N1", (0,), [("X", 0.1)], "must be a mapping"),
    ("N1", (0,), "X:0.1", "must be a mapping"),
    ("N1", (0,), {("X", 0.1)}, "must be a mapping"),
    ("N1", (0,), 0.1, "must be a mapping"),
    ("N1", (0,), {"X3": 0.1}, "N1 pauli_probs: Pauli key 'X3'"),
    ("N1", (0,), {"I": 0.1}, "N1 pauli_probs: Pauli key 'I' is the identity"),
    ("N2", (0, 1), {"X": 0.1}, "N2 pauli_probs: Pauli key 'X' has 1 word"),
    ("N1", (0,), {"X,Z": 0.1}, "N1 pauli_probs: Pauli key 'X,Z' has 2 words"),
])
def test_rejected_tables(gate, qudits, table, message):
    c = Circuit(2, 3)
    if message is None:
        c.add_gate(gate, *qudits, pauli_probs=table)  # NumPy and Python ints hash alike
        assert c.operations[0].params["pauli_probs"] == {(2, 1): 0.1}
        return
    with pytest.raises(ValueError, match=message):
        c.add_gate(gate, *qudits, pauli_probs=table)
    assert c.operations == []


@pytest.mark.parametrize("gate,qudits,others,conflicts", [
    ("N1", (0,), {"prob": 0.1}, "prob"),
    ("N1", (0,), {"noise_channel": "d"}, "noise_channel"),
    ("N1", (0,), {"channel": "f"}, "noise_channel"),
    ("N1", (0,), {"noise_channel": "p", "prob": 0.1}, "noise_channel or prob"),
    ("N2", (0, 1), {"prob": 0.1}, "prob"),
    ("N2", (0, 1), {"prob_dist": np.full(81, 1 / 81)}, "prob_dist"),
    ("N2", (0, 1), {"prob_dist": None}, "prob_dist"),
    ("N2", (0, 1), {"prob": None}, "prob"),
])
def test_pauli_probs_cannot_be_combined(gate, qudits, others, conflicts):
    c = Circuit(2, 3)
    with pytest.raises(ValueError, match=f"{gate} pauli_probs cannot be combined with {conflicts}\\."):
        c.add_gate(gate, *qudits, pauli_probs={"Z" if gate == "N1" else "Z,Z": 0.1}, **others)


def test_unknown_parameters_with_pauli_probs():
    c = Circuit(2, 3)
    with pytest.raises(ValueError, match="N1 does not take \\['prob_dist'\\]"):
        c.add_gate("N1", 0, pauli_probs={"Z": 0.1}, prob_dist=[1.0])
    with pytest.raises(ValueError, match="does not take \\['probability'\\]"):
        c.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 0.1}, probability=0.1)


def test_pauli_probs_on_other_gates_is_left_alone():
    """Gates without a parameter list keep any parameter, as before."""
    c = Circuit(1, 3)
    c.add_gate("H", 0, pauli_probs={"bad": 2})
    assert c.operations[0].params == {"pauli_probs": {"bad": 2}}


# --------------------------------------------------------------------------
# .chp round trip


def _random_table(d, num_qudits, size, rng):
    """A table of random keys (tuples and words mixed) and awkward floats that sum to at most 1."""
    values = [5e-324, 1e-300, 0.1 + 0.2, 1 / 3, 2.0 ** -40, 1e-5, 0.0123456789012345678]
    table = {}
    used = set()
    while len(table) < size:
        exponents = tuple(rng.randrange(d) for _ in range(2 * num_qudits))
        if not any(exponents) or exponents in used:
            continue
        used.add(exponents)
        key = exponents if rng.random() < 0.5 else format_pauli_key(exponents)
        table[key] = rng.choice(values) / (2 * size)
    return table


def _write(circuit, tmp_path, name):
    path = write_circuit(circuit, name, comment="pauli channels", directory=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        return path, f.read()


@pytest.mark.parametrize("d", DIMENSIONS)
def test_round_trip_is_exact(tmp_path, d):
    rng = random.Random(d)
    c = Circuit(3, d)
    c.add_gate("N1", [0, 1], pauli_probs=_random_table(d, 1, min(6, d * d - 1), rng))
    c.add_gate("N2", 0, [1, 2], pauli_probs=_random_table(d, 2, 7, rng))
    c.add_gate("N1", 2, pauli_probs={})
    c.add_gate("N2", 2, 0, pauli_probs={})
    c.add_gate("N1", 1, pauli_probs={(d - 1, d - 1): 1.0})
    c.add_gate("N1", 1, noise_channel="f", prob=0.25)
    c.add_gate("M", [0, 1, 2])
    path, text = _write(c, tmp_path, "first.chp")
    read = read_circuit(path)
    assert (read.dimension, read.num_qudits) == (d, 3)
    for op, back in zip(c.operations, read.operations, strict=True):
        assert (back.name, back.qudit_index, back.target_index) == (op.name, op.qudit_index, op.target_index)
        assert list(back.params) == list(op.params)
        if "pauli_probs" in op.params:
            original, copy = op.params["pauli_probs"], back.params["pauli_probs"]
            # The same keys in the same order, and the same floats bit for bit.
            assert list(copy) == list(original)
            assert [repr(value) for value in copy.values()] == [repr(value) for value in original.values()]
            assert all(type(value) is float for value in copy.values())
            assert all(type(entry) is int for key in copy for entry in key)
        else:
            assert back.params == op.params
    _, again = _write(read, tmp_path, "second.chp")
    assert again == text


def test_file_text_of_the_documented_example(tmp_path):
    c = Circuit(2, 5)
    c.add_gate("N1", 0, pauli_probs={"X": 1e-3, "X2": 1e-3, "Z": 1e-2, "X2Z": 5e-4})
    c.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4})
    c.add_gate("N1", 1, pauli_probs={})
    _, text = _write(c, tmp_path, "example.chp")
    assert text.splitlines()[3:] == [
        'N1 0 pauli_probs="Z:0.01 X:0.001 X2:0.001 X2Z:0.0005"',
        'N2 0 1 pauli_probs="I,Z3:0.0001 Z,Z:0.002 X2Z,I:0.0001"',
        'N1 1 pauli_probs=""',
    ]


def test_reads_hand_written_pauli_probs(tmp_path):
    path = tmp_path / "hand.chp"
    path.write_text("\n".join([
        "#", "d 5",
        'N1 0 pauli_probs="X2Z:0.0005 X^2:0.001   Z1:1e-2 X:1E-3 XZ:0"',
        "NOISE2 0 1 pauli_probs=Z,Z:2e-3",
        'N2 1 0 pauli_probs="I,Z^3:.0001 X2Z,I:1.e-4"',
        "N1 1 pauli_probs=None prob=0.2",
        'N1 1 pauli_probs=""',
        "",
    ]))
    c = read_circuit(str(path))
    assert [op.params for op in c.operations] == [
        {"pauli_probs": {(0, 1): 1e-2, (1, 0): 1e-3, (2, 0): 1e-3, (2, 1): 5e-4}},
        {"pauli_probs": {(0, 1, 0, 1): 2e-3}},
        {"pauli_probs": {(0, 0, 0, 3): 1e-4, (2, 1, 0, 0): 1e-4}},
        {"prob": 0.2, "noise_channel": "d"},
        {"pauli_probs": {}},
    ]
    _, text = _write(c, tmp_path, "rewritten.chp")
    assert text.splitlines()[3:] == [
        'N1 0 pauli_probs="Z:0.01 X:0.001 X2:0.001 X2Z:0.0005"',
        'NOISE2 0 1 pauli_probs="Z,Z:0.002"',
        'N2 1 0 pauli_probs="I,Z3:0.0001 X2Z,I:0.0001"',
        'N1 1 prob=0.2 noise_channel="d"',
        'N1 1 pauli_probs=""',
    ]


def test_read_parses_each_text_once_and_the_gates_share_it(tmp_path, monkeypatch):
    """Many gates with the same pauli_probs text cost one parse, and they share one stored dict."""
    import sdim.circuit_io as circuit_io
    calls = {"parse": 0, "canonical": 0}
    parse, canonical = circuit_io._parse_pauli_probs, circuit_io._canonical_pauli_probs

    def counted_parse(text):
        calls["parse"] += 1
        return parse(text)

    def counted_canonical(*args):
        calls["canonical"] += 1
        return canonical(*args)

    monkeypatch.setattr(circuit_io, "_parse_pauli_probs", counted_parse)
    monkeypatch.setattr(circuit_io, "_canonical_pauli_probs", counted_canonical)
    d = 2147483629
    n1 = f'pauli_probs="Z:0.01 X:0.001 X{d - 1}Z5:0.0005"'
    n2 = 'pauli_probs="I,Z3:0.0001 Z,Z:0.002"'
    gates = 3000
    lines = ["#", f"d {d}"]
    for i in range(gates):
        lines.append(f"N1 {i % 40} {n1}" if i % 3 else f"NOISE2 {i % 40} {40 + i % 7} {n2}")
    # The empty text is valid on both gates: one parse, then one check for each gate.
    lines += ['N1 0 pauli_probs=""', 'N2 0 1 pauli_probs=""', 'N1 1 pauli_probs=""']
    path = tmp_path / "many.chp"
    path.write_text("\n".join(lines) + "\n")
    c = read_circuit(str(path))
    assert len(c.operations) == gates + 3
    tables = {}
    for op in c.operations[:gates]:
        tables.setdefault(op.name, set()).add(id(op.params["pauli_probs"]))
    assert {name: len(ids) for name, ids in tables.items()} == {"N1": 1, "N2": 1}
    assert c.operations[1].params["pauli_probs"] == {(0, 1): 0.01, (1, 0): 0.001, (d - 1, 5): 0.0005}
    assert [op.params["pauli_probs"] for op in c.operations[gates:]] == [{}, {}, {}]
    assert c.operations[gates].params["pauli_probs"] is c.operations[gates + 2].params["pauli_probs"]
    assert calls == {"parse": 3, "canonical": 4}
    # Written again, the shared tables give the same lines.
    _, text = _write(c, tmp_path, "many_again.chp")
    assert text.splitlines()[3:5] == [f"NOISE2 0 40 {n2}", f"N1 1 {n1}"]


def test_write_formats_a_shared_table_once(tmp_path, monkeypatch):
    import sdim.circuit_io as circuit_io
    calls = []
    format_key = circuit_io._format_pauli_key
    monkeypatch.setattr(circuit_io, "_format_pauli_key", lambda key: calls.append(key) or format_key(key))
    d = 65537
    c = Circuit(50, d)
    c.add_gate("N1", list(range(50)), pauli_probs={"X": 0.1, f"Z{d - 1}": 0.2})
    table = c.operations[0].params["pauli_probs"]
    for q in range(49):
        c.add_gate("N1", q, pauli_probs=table)
    c.add_gate("N2", 0, 1, pauli_probs={"X,X": 0.3})
    _, text = _write(c, tmp_path, "shared.chp")
    assert len(calls) == 3
    assert text.splitlines()[3] == f'N1 0 pauli_probs="Z{d - 1}:0.2 X:0.1"'
    assert text.count(f'pauli_probs="Z{d - 1}:0.2 X:0.1"') == 99


@pytest.mark.parametrize("line,message", [
    ('N1 0 pauli_probs="X"', "entry 'X' is not word:probability"),
    ('N1 0 pauli_probs="X:"', "entry 'X:' is not word:probability"),
    ('N1 0 pauli_probs=":0.1"', "entry ':0.1' is not word:probability"),
    ('N1 0 pauli_probs="X:0.1:2"', "is not word:probability"),
    ('N1 0 pauli_probs="X:0.0_1"', "is not word:probability"),
    ('N1 0 pauli_probs="X:nan"', "is not word:probability"),
    ('N1 0 pauli_probs="X:inf"', "is not word:probability"),
    ('N1 0 pauli_probs="X:0x1p-3"', "is not word:probability"),
    ('N1 0 pauli_probs="X:1e"', "is not word:probability"),
    ('N1 0 pauli_probs="X,0.1"', "is not word:probability"),
    ('N1 0 pauli_probs="X:0.1 X:0.2"', "lists X twice"),
    ('N1 0 pauli_probs="X:0.1 X1:0.2"', "names the Pauli X twice"),
    ('N1 0 pauli_probs="X3:0.1"', "not reduced mod d"),
    ('N1 0 pauli_probs="ZX:0.1"', "Z before X"),
    ('N1 0 pauli_probs="X:-0.1"', "not negative"),
    ('N1 0 pauli_probs="X:0.6 Z:0.5"', "sums to 1.1"),
    ('N2 0 1 pauli_probs="X:0.1"', "has 1 word, but N2"),
    ('N1 0 pauli_probs="X:0.1" prob=0.1', "cannot be combined with prob"),
])
def test_read_rejects_bad_pauli_probs(tmp_path, line, message):
    path = tmp_path / "bad.chp"
    path.write_text("\n".join(["#", "d 3", line, ""]))
    with pytest.raises(ValueError, match=message) as error:
        read_circuit(str(path))
    assert "bad.chp: gate line" in str(error.value) and line in str(error.value)


OLD_FORMS_FILE = '''old forms
#
d 2 qudits=4
N1 0 noise_channel="d" prob=0.01
N1 1 noise_channel="d" prob=0.001
N1 2 noise_channel="d" prob=0.001
N1 0 noise_channel="f" prob=0.1
N1 1 noise_channel="p" prob=1e-05
NOISE1 2 prob=0.3333333333333333 noise_channel="f"
N1 3 prob=0.125 noise_channel="p"
N1 0 prob=0 noise_channel="d"
N2 0 1 prob=0.01
N2 1 2 prob=0.25
N2 1 3 prob=0.25
NOISE2 2 3 prob=0.30000000000000004
N2 0 2 prob_dist="[0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25]" prob=0.01
N2 1 3 prob_dist="[0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25]" prob=0.01
N2 3 0 prob_dist="[0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25]" prob=0.01
N2 0 3 prob_dist=None prob=0.01
N2 2 1 prob=0.5 prob_dist="[0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25]"
M 0
M 1
DETECTOR expr="rec[-1] - rec[-2]" label="d0"
'''


def _old_forms_circuit():
    dist = np.zeros(16)
    dist[0] = 0.5
    dist[5] = 0.25
    dist[15] = 0.25
    c = Circuit(4, 2)
    c.add_gate("N1", 0)
    c.add_gate("N1", [1, 2], noise_channel="d", prob=0.001)
    c.add_gate("N1", 0, noise_channel="f", prob=0.1)
    c.add_gate("N1", 1, noise_channel="p", prob=1e-5)
    c.add_gate("NOISE1", 2, channel="f", prob=np.float64(1 / 3))
    c.add_gate("N1", 3, prob=np.float32(0.125), noise_channel="p")
    c.add_gate("N1", 0, prob=0, noise_channel="d")
    c.add_gate("N2", 0, 1)
    c.add_gate("N2", 1, [2, 3], prob=0.25)
    c.add_gate("NOISE2", 2, 3, prob=0.1 + 0.2)
    c.add_gate("N2", 0, 2, prob_dist=dist)
    c.add_gate("N2", 1, 3, prob_dist=dist.tolist())
    c.add_gate("N2", 3, 0, prob_dist=dist.reshape(2, 2, 2, 2))
    c.add_gate("N2", 0, 3, prob_dist=None)
    c.add_gate("N2", 2, 1, prob=0.5, prob_dist=dist)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]", label="d0")
    return c


def test_old_noise_forms_write_the_same_file_as_before(tmp_path):
    """OLD_FORMS_FILE is what sdim 1.4.0 (before pauli_probs) writes for this circuit."""
    path = write_circuit(_old_forms_circuit(), "old_forms.chp", comment="old forms", directory=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        assert f.read() == OLD_FORMS_FILE
    _, again = _write(read_circuit(path), tmp_path, "again.chp")
    assert again.splitlines()[1:] == OLD_FORMS_FILE.splitlines()[1:]


def test_old_noise_forms_store_the_same_params():
    c = Circuit(2, 3)
    c.add_gate("N1", 0)
    c.add_gate("N1", 0, prob=0.2)
    c.add_gate("N1", 0, channel="p", prob=0.2)
    c.add_gate("N2", 0, 1)
    c.add_gate("N2", 0, 1, prob=0.3)
    assert [list(op.params.items()) for op in c.operations] == [
        [("noise_channel", "d"), ("prob", 0.01)],
        [("prob", 0.2), ("noise_channel", "d")],
        [("prob", 0.2), ("noise_channel", "p")],
        [("prob", 0.01)],
        [("prob", 0.3)],
    ]


# --------------------------------------------------------------------------
# Every simulator path runs pauli_probs gates. sdim.dem and sdim.dem_legacy do not read the tables
# yet and refuse them: without that guard, sdim.dem would treat N2 as no noise and other paths
# would raise KeyError('prob'). tests/test_pauli_simulators.py checks the sampled laws.


def _guarded_circuit(gate, noise_first=True, d=3):
    c = Circuit(3, d)
    if not noise_first:
        c.add_gate("N1", 2, prob=0.1)
        c.add_gate("N2", 1, 2, prob=0.1)
    if gate == "N1":
        c.add_gate("N1", [0, 1], pauli_probs={"X": 0.5})
    else:
        c.add_gate("N2", 0, 1, pauli_probs={"X,I": 0.5})
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


SIMULATOR_RUNS = {
    "tableau": lambda c: Program(c).simulate(shots=1),
    "force_tableau": lambda c: Program(c).simulate(shots=3, force_tableau=True),
    "record_tableau": lambda c: Program(c).simulate(shots=3, record_tableau=True),
    "frame": lambda c: Program(c).simulate(shots=20),
    "frame_raw": lambda c: Program(c).simulate(shots=20, raw_detector_output=True),
    # Enumerating error mechanisms needs a shot for each of the 8 + 80 events of the gates before.
    "error_mechanisms": lambda c: Program(c).simulate(shots=200, building_error_mechanism=True),
    "initial_tableau": lambda c: Program(c, tableau=_plus_state(c)).simulate(shots=5),
}


def _plus_state(circuit):
    """A tableau that is not a computational basis state, so the frame sampler uses the tableau."""
    tableau = ExtendedTableau(circuit.num_qudits, circuit.dimension)
    tableau.hadamard(0)
    return tableau


@pytest.mark.parametrize("gate", ["N1", "N2"])
@pytest.mark.parametrize("run", sorted(SIMULATOR_RUNS))
@pytest.mark.parametrize("noise_first", [True, False])
def test_simulators_run_pauli_probs(gate, run, noise_first):
    SIMULATOR_RUNS[run](_guarded_circuit(gate, noise_first))


@pytest.mark.parametrize("gate", ["N1", "N2"])
@pytest.mark.parametrize("noise_first", [True, False])
def test_dem_refuses_pauli_probs(gate, noise_first):
    with pytest.raises(ValueError, match=f"{gate} with pauli_probs is not supported by sdim.dem yet"):
        DetectorErrorModel.from_circuit(_guarded_circuit(gate, noise_first))


def test_dem_refuses_pauli_probs_after_a_prob_dist_gate():
    """
    After an N2 prob_dist, sdim.dem no longer checks the later noise gates itself and hands the
    whole circuit to Program._build_ir, which samples the pauli_probs gate like any other.  The
    prob_dist gate is then refused, so the DEM is never built.
    """
    c = Circuit(2, 2)
    c.add_gate("N2", 0, 1, prob_dist=np.full(16, 1 / 16))
    c.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 0.5})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="pauli_probs is not supported|prob_dist"):
        DetectorErrorModel.from_circuit(c)


@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_legacy_dem_refuses_pauli_probs(gate):
    with pytest.raises(ValueError, match=f"{gate} with pauli_probs is not supported by sdim.dem_legacy"):
        LegacyDetectorErrorModel.from_circuit(_guarded_circuit(gate))


@pytest.mark.parametrize("d", LARGE_PRIMES)
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_large_d_runs_and_dem_guard(d, gate):
    """The simulators run the channel at large d, and sdim.dem refuses before any work that depends on d."""
    for run in ("tableau", "force_tableau", "frame", "frame_raw", "initial_tableau"):
        SIMULATOR_RUNS[run](_guarded_circuit(gate, noise_first=False, d=d))
    with pytest.raises(ValueError, match=f"{gate} with pauli_probs is not supported by sdim.dem yet"):
        DetectorErrorModel.from_circuit(_guarded_circuit(gate, noise_first=False, d=d))


@pytest.mark.parametrize("run", sorted(SIMULATOR_RUNS))
def test_empty_channel_applies_nothing(run):
    """An empty table never applies a Pauli: every shot of every path measures 0."""
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={})
    c.add_gate("N2", 0, 1, pauli_probs={})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    if run == "initial_tableau":
        c.add_gate("H", 0)  # undoes the H of the initial state, so qudit 0 starts in |0> here
        c.operations.insert(0, c.operations.pop())
    result = SIMULATOR_RUNS[run](c)
    measurements = result[0] if isinstance(result, tuple) else result
    flat = []

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
        else:
            flat.append(x.measurement_value)

    walk(measurements)
    assert flat and set(flat) == {0}

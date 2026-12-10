"""
Pauli keys and probability tables of per-Pauli noise channels.

The noise gates N1 and N2 take `pauli_probs`, a mapping from Pauli keys to probabilities, one
entry per non-identity Pauli that the gate can apply.  This module reads those keys and turns a
mapping into the form that `Circuit.add_gate` stores.  It imports nothing else from sdim, so the
circuit, the simulators, `sdim.dem` and shepherd can all import it.

A one-qudit key names the Pauli X^a Z^b and a two-qudit key names X^a1 Z^b1 on the first qudit
times X^a2 Z^b2 on the second.  A key is written in one of two forms:

1. A string.  A word for one qudit is `X^a Z^b` without spaces: `X`, `X2`, `Z`, `Z3`, `XZ`, `X2Z`,
   `XZ4`, `X2Z3`.  An omitted exponent is 1, a letter with exponent 0 is left out, a caret before
   an exponent is allowed (`X^2Z`), and `I` alone is the identity on that qudit.  A two-qudit key
   is two words joined by a comma, such as `Z,Z`, `X2Z,I` or `I,Z3`.
2. A tuple of exponents: `(a, b)` for one qudit and `(a1, b1, a2, b2)` for two, which is the
   (x1, z1, x2, z2) order of N2's `prob_dist`.

Every key names one Pauli, and nothing is guessed: a key that could mean something else or that
leaves the range is refused with a ValueError (see `parse_pauli_key`).
"""

import bisect
import itertools
import math
import numbers
import re
from collections.abc import Mapping

import numpy as np

__all__ = ["parse_pauli_key", "format_pauli_key", "canonical_pauli_probs", "PauliTableSampler",
           "pauli_table_sampler"]

_DIGITS = "0123456789"
# A valid word other than I: X, then Z, each with an optional caret and exponent without a leading
# zero.  It also matches the empty string, which _parse_word refuses.  _parse_word uses it to read
# valid words fast and leaves every other word to _parse_word_slowly, which names the problem.
_WHITESPACE = re.compile(r"\s")
_WORD = re.compile(r"(X(?:\^?([1-9][0-9]*))?)?(Z(?:\^?([1-9][0-9]*))?)?", re.ASCII)


def _check_dimension_and_arity(d, num_qudits) -> int:
    """Returns d as a Python int after checking that d >= 2 and num_qudits is 1 or 2."""
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, numbers.Integral) or d < 2:
        raise ValueError(f"The dimension d must be an integer of at least 2, not {d!r}.")
    if (isinstance(num_qudits, (bool, np.bool_)) or not isinstance(num_qudits, numbers.Integral)
            or num_qudits not in (1, 2)):
        raise ValueError(f"A Pauli key acts on 1 qudit (N1) or 2 qudits (N2), not {num_qudits!r}.")
    return int(d)


def _exponent(text: str, letter: str, d: int, key) -> int:
    """The exponent written after a letter of a word, which must be 1 to d - 1 in plain decimal."""
    if text.strip("0") == "":
        raise ValueError(f"Pauli key {key!r} gives {letter} the exponent {text}. Exponents run from 1 to "
                         f"d - 1 = {d - 1}, and a letter with exponent 0 is left out.")
    if text[0] == "0":
        raise ValueError(f"Pauli key {key!r} writes the exponent {text} of {letter} with a leading zero.")
    # A longer digit string is too large, and int() refuses strings of more than 4300 digits.
    value = int(text) if len(text) <= len(str(d - 1)) else d
    if value >= d:
        raise ValueError(f"Pauli key {key!r} gives {letter} the exponent {text}, which is not in 1 to "
                         f"d - 1 = {d - 1}. Exponents are not reduced mod d.")
    return value


def _word_error(word: str, position: int, key) -> ValueError:
    """The error for the character of a word at position, which cannot start a letter group."""
    char = word[position]
    if char == "I":
        reason = "I stands alone, as the identity on its qudit, and does not combine with X or Z"
    elif char == "Y":
        reason = "there is no Y. Write X^a Z^b, for example XZ"
    elif char in "xyzi":
        reason = f"the letters are upper case, X, Z and I, not {char!r}"
    elif char in _DIGITS:
        reason = "an exponent must follow the letter X or Z"
    elif char == "^":
        reason = "a caret must follow the letter X or Z"
    else:
        reason = f"it holds {char!r}. A word uses only X, Z, I, the digits and ^"
    return ValueError(f"Pauli key {key!r} has the word {word!r}, and {reason}.")


def _parse_word(word: str, d: int, key) -> tuple:
    """The exponents (a, b) of one word X^a Z^b, or of I."""
    if word == "I":
        return 0, 0
    match = _WORD.fullmatch(word)
    if match is not None and word:
        x, a, z, b = match.groups()
        # A digit string longer than d - 1 is too large, and int() refuses more than 4300 digits.
        width = len(str(d - 1))
        if (a is None or len(a) <= width) and (b is None or len(b) <= width):
            a = (int(a) if a else 1) if x else 0
            b = (int(b) if b else 1) if z else 0
            if a < d and b < d:
                return a, b
    return _parse_word_slowly(word, d, key)


def _parse_word_slowly(word: str, d: int, key) -> tuple:
    """_parse_word one character at a time, which explains why a word is refused."""
    if word == "I":
        return 0, 0
    if not word:
        raise ValueError(f"Pauli key {key!r} has an empty word. Write I for the identity on a qudit.")
    exponents = {}
    position = 0
    while position < len(word):
        letter = word[position]
        if letter not in "XZ":
            raise _word_error(word, position, key)
        if letter in exponents:
            raise ValueError(f"Pauli key {key!r} has the word {word!r}, which repeats {letter}. "
                             "Write each letter once, as X^a Z^b.")
        if letter == "X" and exponents:
            raise ValueError(f"Pauli key {key!r} has the word {word!r}, with Z before X. "
                             "Write X first, as X^a Z^b, for example XZ.")
        position += 1
        caret = position < len(word) and word[position] == "^"
        if caret:
            position += 1
        end = position
        while end < len(word) and word[end] in _DIGITS:
            end += 1
        text = word[position:end]
        if caret and not text:
            raise ValueError(f"Pauli key {key!r} has the word {word!r}, with a caret that no exponent follows.")
        exponents[letter] = _exponent(text, letter, d, key) if text else 1
        position = end
    return exponents.get("X", 0), exponents.get("Z", 0)


def _parse_string_key(key: str, d: int, num_qudits: int) -> tuple:
    """The exponents of a string key (see parse_pauli_key)."""
    if _WHITESPACE.search(key) is not None:
        raise ValueError(f"Pauli key {key!r} holds whitespace. Write it without spaces, such as "
                         + ("'X2Z'." if num_qudits == 1 else "'X2Z,I'."))
    words = key.split(",")
    if len(words) != num_qudits:
        if num_qudits == 1:
            raise ValueError(f"Pauli key {key!r} has {len(words)} words, but N1 acts on one qudit. "
                             "Write one word such as 'X2Z'.")
        raise ValueError(f"Pauli key {key!r} has {len(words)} word{'s' if len(words) > 1 else ''}, but N2 "
                         "acts on two qudits. Write two words joined by a comma, such as 'X,I' or 'Z,Z'.")
    exponents = ()
    for word in words:
        exponents += _parse_word(word, d, key)
    return exponents


def _parse_tuple_key(key: tuple, d: int, num_qudits: int) -> tuple:
    """The exponents of a tuple key (see parse_pauli_key) as Python ints."""
    if len(key) != 2 * num_qudits:
        form = "(a, b) for N1" if num_qudits == 1 else "(a1, b1, a2, b2) for N2"
        raise ValueError(f"Pauli key {key!r} has {len(key)} exponents. A tuple key is {form}.")
    exponents = []
    for value in key:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
            raise ValueError(f"Pauli key {key!r} holds {value!r}. The exponents of a tuple key are integers.")
        value = int(value)
        if not 0 <= value < d:
            raise ValueError(f"Pauli key {key!r} holds the exponent {value}, which is not in 0 to "
                             f"d - 1 = {d - 1}. Exponents are not reduced mod d.")
        exponents.append(value)
    return tuple(exponents)


def parse_pauli_key(key, d, num_qudits) -> tuple:
    """
    Reads one Pauli key of an N1 or N2 `pauli_probs` mapping.

    The key is a string or a tuple of exponents, as the module docstring describes.  For one qudit
    the result is (a, b), the Pauli X^a Z^b.  For two qudits it is (a1, b1, a2, b2), the Pauli
    X^a1 Z^b1 on the first qudit times X^a2 Z^b2 on the second.  Every entry is a Python int in
    0 to d - 1, and at least one entry is non-zero.

    The function refuses a key rather than guess what it means.  It raises for:

    1. A string exponent of 0 (leave the letter out instead) or of at least d, and an exponent
       written with a leading zero.  Exponents are never reduced mod d.
    2. A tuple of the wrong length, and a tuple entry that is not an integer (bools included) or
       lies outside 0 to d - 1.
    3. The identity, written `I`, `I,I`, (0, 0) or (0, 0, 0, 0).
    4. A word with Z before X (`ZX`), a repeated letter (`XX`), a letter other than X, Z and I
       (`Y`, lower case), I combined with a letter (`IX`), a caret without an exponent, and an
       empty word.
    5. Whitespace anywhere in the key.
    6. A one-word key for two qudits, and a key of two or more words for one qudit.

    Args:
        key (str or tuple): The Pauli key.
        d (int): The qudit dimension, at least 2.  Any d is accepted, prime or not.
        num_qudits (int): 1 for an N1 key, 2 for an N2 key.

    Returns:
        tuple: The exponents (a, b) or (a1, b1, a2, b2) as Python ints.

    Raises:
        ValueError: If the key is not a valid key for this d and qudit count (see the list above),
            if it is neither a string nor a tuple, if d is not an integer of at least 2, or if
            num_qudits is not 1 or 2.
    """
    return _parse_key(key, _check_dimension_and_arity(d, num_qudits), num_qudits)


def _parse_key(key, d: int, num_qudits: int) -> tuple:
    """parse_pauli_key for a d and num_qudits that are already checked."""
    if isinstance(key, str):
        exponents = _parse_string_key(key, d, num_qudits)
    elif isinstance(key, tuple):
        exponents = _parse_tuple_key(key, d, num_qudits)
    else:
        raise ValueError(f"A Pauli key is a string such as 'X2Z' or a tuple of exponents, not {key!r}.")
    if not any(exponents):
        raise ValueError(f"Pauli key {key!r} is the identity. pauli_probs lists only non-identity Paulis, "
                         "and the identity has the remaining probability.")
    return exponents


def format_pauli_key(exponents) -> str:
    """
    Writes exponents as the shortest string key: (2, 1) as 'X2Z', (0, 0, 0, 3) as 'I,Z3'.

    The result reads back with `parse_pauli_key` as the same exponents whenever they are a valid
    key for the dimension, so the two functions are inverse to each other on valid keys.  The
    identity is written 'I' or 'I,I'.

    Args:
        exponents (tuple): (a, b) or (a1, b1, a2, b2), non-negative integers.

    Returns:
        str: One word per qudit, joined by a comma.  An exponent of 1 is left out, and so is a
            letter with exponent 0.

    Raises:
        ValueError: If there are not 2 or 4 exponents, or one is not a non-negative integer.
    """
    exponents = tuple(exponents)
    # type() first: the isinstance test against the numbers ABCs is slow.
    if len(exponents) not in (2, 4) or any(
            type(value) is not int and (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral))
            or value < 0 for value in exponents):
        raise ValueError(f"Cannot write {exponents!r} as a Pauli key: give (a, b) or (a1, b1, a2, b2), "
                         "non-negative integers.")
    words = []
    for a, b in zip(exponents[0::2], exponents[1::2]):
        word = ("X" if a == 1 else f"X{int(a)}" if a else "") + ("Z" if b == 1 else f"Z{int(b)}" if b else "")
        words.append(word or "I")
    return ",".join(words)


def _is_stored_form(pauli_probs, d: int, num_qudits: int) -> bool:
    """
    Whether pauli_probs is already a dict in the form that canonical_pauli_probs returns: exponent
    tuples of Python ints in 0 to d - 1, not all zero, in increasing order, each with a Python float
    in (0, 1], and an exact sum of at most 1.  The cost is linear in the number of entries.
    """
    if type(pauli_probs) is not dict:
        return False
    width = 2 * num_qudits
    previous = None
    for key, value in pauli_probs.items():
        if (type(key) is not tuple or len(key) != width or type(value) is not float
                or not 0.0 < value <= 1.0 or (previous is not None and key <= previous)):
            return False
        for entry in key:
            if type(entry) is not int or not 0 <= entry < d:
                return False
        if not any(key):
            return False
        previous = key
    return _excess_over_one(pauli_probs.values()) <= 0.0


def _excess_over_one(probabilities) -> float:
    """
    The sum of the probabilities minus 1, correctly rounded.  math.fsum adds the floats exactly
    before it rounds, and a positive difference of floats is at least 2**-1074, so the sign of the
    result is the sign of the exact excess.  math.fsum of the probabilities alone rounds an excess
    below half an ulp of 1 away and returns 1.0.
    """
    return math.fsum(itertools.chain(probabilities, (-1.0,)))


def canonical_pauli_probs(pauli_probs, d, num_qudits, name: str = "pauli_probs") -> dict:
    """
    Checks a `pauli_probs` mapping and returns it in the form that `Circuit.add_gate` stores.

    The entries are disjoint outcomes: the gate applies the Pauli of a key with the probability
    given for that key, and the identity otherwise.  Their sum, the probability that the gate applies
    a non-identity Pauli, must not exceed 1.  The check is exact: a sum of exactly 1 is allowed and
    any larger sum is refused, however small the excess (1.0 and 5e-324, say).

    The cost is linear in the number of entries and does not depend on d: nothing loops over the
    residues or lists the Paulis that the mapping leaves out.  A mapping that is already in the
    returned form is returned as it is, without a copy, so the gates that are given one table
    share it.

    Args:
        pauli_probs (Mapping): Pauli keys (see `parse_pauli_key`) to probabilities.  A probability
            is a real number (int, float, a NumPy scalar, Fraction), not text and not a bool.
        d (int): The qudit dimension, at least 2.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): What the error messages call the mapping, such as 'N1 pauli_probs'.

    Returns:
        dict: A dict that maps each exponent tuple (Python ints, see `parse_pauli_key`) to its
            probability as a Python float, with the keys in sorted order and the zero entries left
            out.  An empty dict is a channel that never applies a Pauli.  This is pauli_probs itself
            when it is already such a dict, and a new dict otherwise.

    Raises:
        ValueError: If pauli_probs is not a mapping, if a key is not valid (see `parse_pauli_key`),
            if two keys name the same Pauli (such as 'X' and (1, 0)), if a probability is not a
            real number or is negative, NaN or infinite, or if the probabilities sum to more than 1.
    """
    d = _check_dimension_and_arity(d, num_qudits)
    if _is_stored_form(pauli_probs, d, num_qudits):
        return pauli_probs
    if not isinstance(pauli_probs, Mapping):
        raise ValueError(f"{name} must be a mapping, such as a dict, from Pauli keys to probabilities, "
                         f"not {type(pauli_probs).__name__}.")
    keys = {}
    probabilities = {}
    for key, value in pauli_probs.items():
        try:
            exponents = _parse_key(key, d, num_qudits)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        if exponents in keys:
            raise ValueError(f"{name} names the Pauli {format_pauli_key(exponents)} twice, as {keys[exponents]!r} "
                             f"and as {key!r}.")
        keys[exponents] = key
        # type() first: the isinstance test against the numbers ABCs is slow.
        if type(value) is not float and (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)):
            raise ValueError(f"{name}[{key!r}] is {value!r}, which is not a real number.")
        try:
            probability = float(value)
        except OverflowError:
            probability = math.inf
        if not math.isfinite(probability) or probability < 0.0:
            raise ValueError(f"{name}[{key!r}] is {value!r}. A probability must be finite and not negative.")
        if probability != 0.0:
            probabilities[exponents] = probability
    excess = _excess_over_one(probabilities.values())
    if excess > 0.0:
        total = math.fsum(probabilities.values())
        raise ValueError(f"{name} sums to {total!r}, which is more than 1 by {excess!r}. The entries are disjoint "
                         "outcomes, and their sum is the probability that the gate applies a non-identity Pauli.")
    return {exponents: probabilities[exponents] for exponents in sorted(probabilities)}


class PauliTableSampler:
    """
    The sampling form of one `pauli_probs` table, built by `pauli_table_sampler`.

    The gate applies the Pauli of entry i with probability probabilities[i] and the identity with
    the remaining probability 1 - total.  One uniform draw u in [0, 1) picks the outcome: entry i
    for cumulative[i - 1] <= u < cumulative[i], and the identity for u >= total (see `pick`).
    A simulator that decides first whether the gate fires, with probability total, picks the entry
    with `conditional` instead.

    Every array holds one row per listed entry, so the memory is linear in the number of entries
    and does not depend on d.

    Attributes:
        num_qudits (int): 1 for N1, 2 for N2.
        key (tuple): The table's (exponents, probability) pairs in its order.  Two tables with
            equal content have equal keys, so the key can deduplicate tables by content.
        paulis (list): The exponent tuples (a, b) or (a1, b1, a2, b2) of the entries, as Python ints.
        exponents (np.ndarray): The same exponents as an int64 array of shape
            (entries, 2 * num_qudits).
        probabilities (np.ndarray): The entries' probabilities, float64.
        total (float): The exactly rounded sum of the probabilities (math.fsum), the probability
            that the gate applies a non-identity Pauli.  It is at most 1.
        cumulative (np.ndarray): Running sums of the probabilities, float64, non-decreasing and
            capped at total, with the last one equal to total.
        conditional (np.ndarray): cumulative / total with the last entry 1.0: the cumulative
            distribution of the entry given that the gate fires.
    """

    __slots__ = ("num_qudits", "key", "paulis", "exponents", "probabilities", "total", "cumulative",
                 "conditional", "_cumulative_list")

    def __init__(self, table: dict, num_qudits: int):
        """
        Builds the arrays of a table that is already in the stored form.

        The table is not checked here: `pauli_table_sampler` checks it first.  The cost is linear
        in the number of entries.

        Args:
            table (dict): A table as `canonical_pauli_probs` returns it, from exponent tuples to
                probabilities, in sorted key order.
            num_qudits (int): 1 for N1, 2 for N2.

        Returns:
            None

        Raises:
            ValueError: If a key does not have 2 * num_qudits exponents (from NumPy's reshape).
        """
        self.num_qudits = num_qudits
        self.key = tuple(table.items())
        self.paulis = list(table)
        width = 2 * num_qudits
        self.exponents = np.array(self.paulis, dtype=np.int64).reshape(len(self.paulis), width)
        self.probabilities = np.array(list(table.values()), dtype=np.float64)
        self.total = math.fsum(table.values())
        if self.paulis:
            cumulative = np.minimum(np.cumsum(self.probabilities), self.total)
            cumulative[-1] = self.total
            conditional = cumulative / self.total
            conditional[-1] = 1.0
        else:
            cumulative = conditional = np.zeros(0, dtype=np.float64)
        self.cumulative = cumulative
        self.conditional = conditional
        self._cumulative_list = cumulative.tolist()

    def __len__(self) -> int:
        return len(self.paulis)

    def pick(self, u: float) -> int:
        """
        The outcome of the uniform draw u in [0, 1): the index of the entry the gate applies, or
        -1 for the identity.  The cost is a binary search, logarithmic in the number of entries.

        Args:
            u (float): A uniform draw in [0, 1).

        Returns:
            int: The smallest i with u < cumulative[i], or -1 when u >= total.
        """
        if u >= self.total:
            return -1
        return bisect.bisect_right(self._cumulative_list, u)


def pauli_table_sampler(pauli_probs, d, num_qudits, name: str = "pauli_probs") -> PauliTableSampler:
    """
    Checks a `pauli_probs` table again and returns its sampling form.

    `Circuit.add_gate` stores the table without a copy when it is given one in the stored form,
    so the caller can still change it afterwards.  The check is therefore repeated here, with
    `canonical_pauli_probs`: a table that is no longer valid is refused, and one that left the
    stored form but is still a valid mapping is read as `add_gate` would read it.  The cost is
    linear in the number of entries and does not depend on d.

    Args:
        pauli_probs (Mapping): The table, normally params["pauli_probs"] of an N1 or N2 gate.
        d (int): The qudit dimension, at least 2.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): What the error messages call the table, such as 'N1 pauli_probs'.

    Returns:
        PauliTableSampler: The entries with their cumulative probabilities.

    Raises:
        ValueError: If the table is not valid for this d and qudit count (see
            `canonical_pauli_probs`), in particular if its exact sum exceeds 1.
    """
    table = canonical_pauli_probs(pauli_probs, d, num_qudits, name)
    return PauliTableSampler(table, num_qudits)

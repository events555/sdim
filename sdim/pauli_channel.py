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

A class key writes `*` in place of every exponent it has: `X*`, `Z*` and `X*Z*` on one qudit, and
words such as `Z*,Z*`, `X*,I` or `X*Z*,X*Z*` on two (a caret is allowed, `X^*`).  It names a class
of Paulis: those whose non-zero exponents sit exactly on the starred coordinates.  `X*` is the
class of X^a for a = 1 .. q - 1, and `X*Z*` the (q - 1)**2 Paulis X^a Z^b with a and b both
non-zero.  The probability of a class key is the total of its class, spread uniformly over the
Paulis in it.  As a tuple, a class key holds the string `*` on each starred coordinate and 0 on
the others, such as `("*", 0)` for `X*` or `(0, "*", 0, "*")` for `Z*,Z*`.  A class key does not
mix `*` with a fixed exponent (`X*Z` and `X*,Z` are refused), and one mapping holds either class
keys only or Pauli keys only (see `canonical_pauli_probs`).

Every key names one Pauli or one class, and nothing is guessed: a key that could mean something
else or that leaves the range is refused with a ValueError (see `parse_pauli_key`).
"""

import bisect
import itertools
import math
import numbers
import re
import sys
from collections.abc import Mapping

__all__ = ["parse_pauli_key", "format_pauli_key", "canonical_pauli_probs", "is_class_table", "PauliTableSampler",
           "pauli_table_sampler", "STAR"]


def _numpy_type(name: str):
    """
    numpy.<name>, or None while NumPy is not loaded (or still loading in another thread): until then
    no value is of a NumPy type.  A circuit's build reads its arguments this way, without loading NumPy.
    """
    np = sys.modules.get("numpy")
    return None if np is None else getattr(np, name, None)


def _is_bool(value) -> bool:
    """isinstance(value, (bool, numpy.bool_)), without loading NumPy (see _numpy_type)."""
    if isinstance(value, bool):
        return True
    numpy_bool = _numpy_type("bool_")
    return numpy_bool is not None and isinstance(value, numpy_bool)


_DIGITS = "0123456789"
# A valid word other than I: X, then Z, each with an optional caret and exponent without a leading
# zero.  It also matches the empty string, which _parse_word refuses.  _parse_word uses it to read
# valid words fast and leaves every other word to _parse_word_slowly, which names the problem.
class _LazyPattern:
    """
    A regular expression compiled at its first use, which then takes the place of this object
    under `name` in the module: a circuit that names no Pauli key never compiles it.
    """

    __slots__ = ("_name", "_args")

    def __init__(self, name: str, *args):
        self._name = name
        self._args = args

    def __getattr__(self, attribute):
        pattern = re.compile(*self._args)
        globals()[self._name] = pattern
        return getattr(pattern, attribute)


_WHITESPACE = _LazyPattern("_WHITESPACE", r"\s")
_WORD = _LazyPattern("_WORD", r"(X(?:\^?([1-9][0-9]*))?)?(Z(?:\^?([1-9][0-9]*))?)?", re.ASCII)
# A class word other than I: X* then Z*, each with an optional caret before the *.  It also matches
# the empty string, which _parse_class_word refuses.
_CLASS_WORD = _LazyPattern("_CLASS_WORD", r"(X\^?\*)?(Z\^?\*)?", re.ASCII)
# The entry of a class key on a starred coordinate, in strings and tuples alike.
STAR = "*"
# The class words other than I, with their entries (a, b): the eight non-empty strings that
# _CLASS_WORD matches, so _parse_class_word reads them without compiling it.
_CLASS_WORDS = {"X*": (STAR, 0), "X^*": (STAR, 0), "Z*": (0, STAR), "Z^*": (0, STAR), "X*Z*": (STAR, STAR),
                "X^*Z*": (STAR, STAR), "X*Z^*": (STAR, STAR), "X^*Z^*": (STAR, STAR)}


def _check_dimension_and_arity(d, num_qudits) -> int:
    """Returns d as a Python int after checking that d >= 2 and num_qudits is 1 or 2."""
    if type(d) is not int and (_is_bool(d) or not isinstance(d, numbers.Integral)) or d < 2:
        raise ValueError(f"The dimension d must be an integer of at least 2, not {d!r}.")
    if (type(num_qudits) is not int and (_is_bool(num_qudits) or not isinstance(num_qudits, numbers.Integral))
            or num_qudits not in (1, 2)):
        raise ValueError(f"A Pauli key acts on 1 qudit (N1) or 2 qudits (N2), not {num_qudits!r}.")
    return int(d)


def _exponent(text: str, letter: str, d: int, key) -> int:
    """The exponent written after a letter of a word, which must be 1 to q - 1 in plain decimal."""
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
    """The exponents (a, b) of one word X^a Z^b, of I, or of a class word such as X*Z* (see _parse_class_word)."""
    if word == "I":
        return 0, 0
    if STAR in word:
        return _parse_class_word(word, key)
    match = _WORD.fullmatch(word)
    if match is not None and word:
        x, a, z, b = match.groups()
        # A digit string longer than q - 1 is too large, and int() refuses more than 4300 digits.
        width = len(str(d - 1))
        if (a is None or len(a) <= width) and (b is None or len(b) <= width):
            a = (int(a) if a else 1) if x else 0
            b = (int(b) if b else 1) if z else 0
            if a < d and b < d:
                return a, b
    return _parse_word_slowly(word, d, key)


def _parse_class_word(word: str, key) -> tuple:
    """
    The entries (a, b) of a class word: STAR for a starred letter and 0 for a missing one.

    Raises:
        ValueError: If the word puts * on I, mixes * with a fixed exponent (X*Z, XZ*), or is not
            X*, Z* or X*Z* with optional carets.
    """
    entries = _CLASS_WORDS.get(word)
    if entries is not None:
        # A new tuple, as a match made one: tables share no key objects, and pickle as before.
        a, b = entries
        return a, b
    if word in ("I*", "I^*"):
        raise ValueError(f"Pauli key {key!r} has the word {word!r}, which puts * on I. * stands for the non-zero "
                         "exponents of X or Z, and I, the identity on its qudit, has none.")
    if re.fullmatch(r"(X(\^?(\*|[0-9]+))?)?(Z(\^?(\*|[0-9]+))?)?", word):
        raise ValueError(f"Pauli key {key!r} has the word {word!r}, which mixes * with a fixed exponent. A class "
                         "key puts * on every letter it has, such as X*Z* or X*, and names the Paulis whose "
                         "non-zero exponents sit exactly there.")
    raise ValueError(f"Pauli key {key!r} has the word {word!r}, which is not a class word. A class word is X*, "
                     "Z* or X*Z* (X first, a caret allowed, as in X^*), and I stands alone for no Pauli on its qudit.")


def _word_kind(exponents) -> int:
    """0 for the identity word, 1 for a class word, 2 for a word that names one Pauli."""
    if not any(exponents):
        return 0
    return 1 if STAR in exponents else 2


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
    # _WHITESPACE.search(key) is not None: \s of a str pattern is str.isspace, character by character.
    if any(map(str.isspace, key)):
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
    kinds = set()
    for word in words:
        entries = _parse_word(word, d, key)
        kinds.add(_word_kind(entries))
        exponents += entries
    if 1 in kinds and 2 in kinds:
        raise ValueError(f"Pauli key {key!r} mixes a class word with * and a word with fixed exponents. A class "
                         "key puts * on every letter it has, such as 'X*,Z*', or I on a qudit, such as 'X*,I'.")
    return exponents


def _parse_tuple_key(key: tuple, d: int, num_qudits: int) -> tuple:
    """The exponents of a tuple key (see parse_pauli_key) as Python ints."""
    if len(key) != 2 * num_qudits:
        form = "(a, b) for N1" if num_qudits == 1 else "(a1, b1, a2, b2) for N2"
        raise ValueError(f"Pauli key {key!r} has {len(key)} exponents. A tuple key is {form}.")
    exponents = []
    for value in key:
        if type(value) is str and value == STAR:
            exponents.append(STAR)
            continue
        if type(value) is not int and (_is_bool(value) or not isinstance(value, numbers.Integral)):
            raise ValueError(f"Pauli key {key!r} holds {value!r}. The exponents of a tuple key are integers, "
                             f"or '{STAR}' on every coordinate of a class key that is not 0.")
        value = int(value)
        if not 0 <= value < d:
            raise ValueError(f"Pauli key {key!r} holds the exponent {value}, which is not in 0 to "
                             f"d - 1 = {d - 1}. Exponents are not reduced mod d.")
        exponents.append(value)
    if STAR in exponents and any(value != 0 and value != STAR for value in exponents):
        raise ValueError(f"Pauli key {key!r} mixes '{STAR}' with a fixed exponent. A class key holds '{STAR}' on "
                         "each coordinate of its class and 0 on the others.")
    return tuple(exponents)


def parse_pauli_key(key, d, num_qudits) -> tuple:
    """
    Reads one Pauli key of an N1 or N2 `pauli_probs` mapping.

    The key is a string or a tuple of exponents, as the module docstring describes.  For one qudit
    the result is (a, b), the Pauli X^a Z^b.  For two qudits it is (a1, b1, a2, b2), the Pauli
    X^a1 Z^b1 on the first qudit times X^a2 Z^b2 on the second.  Every entry is a Python int in
    0 to q - 1, and at least one entry is non-zero.  For a class key (`X*`, `Z*,Z*`, ...) every
    entry is the string '*' (STAR) on a starred coordinate and the int 0 elsewhere, and at least
    one entry is '*'.

    The function refuses a key rather than guess what it means.  It raises for:

    1. A string exponent of 0 (leave the letter out instead) or of at least q, and an exponent
       written with a leading zero.  Exponents are never reduced mod q.
    2. A tuple of the wrong length, and a tuple entry that is not an integer (bools included) or
       lies outside 0 to q - 1.
    3. The identity, written `I`, `I,I`, (0, 0) or (0, 0, 0, 0).
    4. A word with Z before X (`ZX`), a repeated letter (`XX`), a letter other than X, Z and I
       (`Y`, lower case), I combined with a letter (`IX`), a caret without an exponent, and an
       empty word.
    5. Whitespace anywhere in the key.
    6. A one-word key for two qudits, and a key of two or more words for one qudit.
    7. A class key that puts * on I (`I*`), mixes * with a fixed exponent (`X*Z`, `X*,Z`,
       `("*", 2)`), or writes its letters in another way (`Z*X*`, `X**`, `*`).

    Args:
        key (str or tuple): The Pauli key.
        d (int): The qudit dimension, at least 2.  Any q is accepted, prime or not.
        num_qudits (int): 1 for an N1 key, 2 for an N2 key.

    Returns:
        tuple: The exponents (a, b) or (a1, b1, a2, b2) as Python ints, with '*' in place of the
            starred exponents of a class key.

    Raises:
        ValueError: If the key is not a valid key for this q and qudit count (see the list above),
            if it is neither a string nor a tuple, if q is not an integer of at least 2, or if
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
    Writes exponents as the shortest string key: (2, 1) as 'X2Z', (0, 0, 0, 3) as 'I,Z3', and
    a class key ('*', 0) as 'X*' or (0, '*', 0, '*') as 'Z*,Z*'.

    The result reads back with `parse_pauli_key` as the same exponents whenever they are a valid
    key for the dimension, so the two functions are inverse to each other on valid keys.  The
    identity is written 'I' or 'I,I'.

    Args:
        exponents (tuple): (a, b) or (a1, b1, a2, b2), non-negative integers or the string '*'.

    Returns:
        str: One word per qudit, joined by a comma.  An exponent of 1 is left out, and so is a
            letter with exponent 0.  A '*' entry is written after its letter, as in 'X*'.

    Raises:
        ValueError: If there are not 2 or 4 exponents, or one is neither a non-negative integer
            nor '*'.
    """
    exponents = tuple(exponents)
    # type() first: the isinstance test against the numbers ABCs is slow.
    if len(exponents) not in (2, 4) or any(
            not (type(value) is str and value == STAR)
            and (type(value) is not int and (_is_bool(value)
                                             or not isinstance(value, numbers.Integral)) or value < 0)
            for value in exponents):
        raise ValueError(f"Cannot write {exponents!r} as a Pauli key: give (a, b) or (a1, b1, a2, b2), "
                         f"non-negative integers or '{STAR}'.")
    words = []
    for a, b in zip(exponents[0::2], exponents[1::2]):
        word = _format_letter("X", a) + _format_letter("Z", b)
        words.append(word or "I")
    return ",".join(words)


def _format_letter(letter: str, exponent) -> str:
    """One letter of a word: '' for exponent 0, the letter alone for 1, and letter + exponent else."""
    if exponent == STAR:
        return letter + STAR
    return letter if exponent == 1 else f"{letter}{int(exponent)}" if exponent else ""


def _order(key: tuple) -> tuple:
    """
    The sort key of a stored key: the key itself, with 1 for a '*' entry.  Class keys therefore
    sort as their 0 / 1 support patterns, in the order the exponent tuples of single Paulis sort.
    """
    return tuple(1 if entry == STAR else entry for entry in key) if STAR in key else key


def is_class_table(pauli_probs) -> bool:
    """
    Whether a stored `pauli_probs` table (see `canonical_pauli_probs`) holds class keys.

    A stored table holds class keys only or Pauli keys only, so its first key tells.  An empty
    table holds neither and gives False.

    Args:
        pauli_probs (dict): A table in the stored form.

    Returns:
        bool: True if the first key holds '*'.
    """
    for key in pauli_probs:
        return STAR in key
    return False


def _is_stored_form(pauli_probs, d: int, num_qudits: int) -> bool:
    """
    Whether pauli_probs is already a dict in the form that canonical_pauli_probs returns: exponent
    tuples of Python ints in 0 to q - 1, not all zero, in increasing order, each with a Python float
    in (0, 1], and an exact sum of at most 1.  A table of class keys has tuples of 0 and '*' with at
    least one '*' instead, in the order of their support patterns (see _order).  The cost is
    linear in the number of entries.
    """
    if type(pauli_probs) is not dict:
        return False
    width = 2 * num_qudits
    previous = None
    classes = None
    for key, value in pauli_probs.items():
        if type(key) is not tuple or len(key) != width or type(value) is not float or not 0.0 < value <= 1.0:
            return False
        if classes is None:
            classes = STAR in key
        if classes:
            for entry in key:
                if not (entry == 0 and type(entry) is int) and not (type(entry) is str and entry == STAR):
                    return False
            if STAR not in key:
                return False
            order = _order(key)
        else:
            for entry in key:
                if type(entry) is not int or not 0 <= entry < d:
                    return False
            if not any(key):
                return False
            order = key
        if previous is not None and order <= previous:
            return False
        previous = order
    return _excess_over_one(pauli_probs.values()) <= 0.0


def _excess_over_one(probabilities) -> float:
    """
    The sum of the probabilities minus 1, correctly rounded.  math.fsum adds the floats exactly
    before it rounds, and a positive difference of floats is at least 2**-1074, so the sign of the
    result is the sign of the exact excess.  math.fsum of the probabilities alone rounds an excess
    below half an ulp of 1 away and returns 1.0.
    """
    return math.fsum(itertools.chain(probabilities, (-1.0,)))


# The tables that canonical_pauli_probs returned most recently, keyed by id(), so that Circuit.add_gate
# can take a table passed back in (the params["pauli_probs"] of a gate, say) without the check that
# is linear in its entries.  Each value holds (table, q, num_qudits, len(table)).  The reference to the
# table keeps it alive, so its id cannot be reused by another object while it is listed.  The listed
# tables are at most _VALIDATED_SIZE tables and at most _VALIDATED_ENTRIES entries in all, except that
# the newest table is always listed, whatever its size.  The oldest is dropped first, and a dropped
# table is checked in full the next time and listed again.  So the registry holds at most 2**16
# entries besides the newest table, whatever the number of circuits, and a table stays alive at most
# until newer tables push it out.  Circuit.add_gate reads it through _reuse_or_canonical.  A table
# changed in place is trusted there while its length is unchanged.
_VALIDATED_SIZE = 64
_VALIDATED_ENTRIES = 2 ** 16
_VALIDATED: dict = {}


# The sum of the listed tables' lengths, kept by _remember so that listing a table costs O(1).
_validated_entries = 0


def _remember(table: dict, d: int, num_qudits: int) -> None:
    """Lists a table that canonical_pauli_probs returns, dropping the oldest beyond the bounds."""
    global _validated_entries
    old = _VALIDATED.pop(id(table), None)
    _VALIDATED[id(table)] = (table, d, num_qudits, len(table))
    entries = _validated_entries + len(table) - (0 if old is None else old[3])
    if entries > _VALIDATED_ENTRIES:
        # Counted again before tables are dropped for their size, in case another thread changed
        # the registry meanwhile.
        entries = sum(entry[3] for entry in list(_VALIDATED.values()))
    while len(_VALIDATED) > 1 and (len(_VALIDATED) > _VALIDATED_SIZE or entries > _VALIDATED_ENTRIES):
        try:
            oldest = next(iter(_VALIDATED))
            entries -= _VALIDATED.pop(oldest)[3]
        except (KeyError, RuntimeError, StopIteration):
            # Another thread changed the registry at the same time.  The registry is a cache only.
            break
    _validated_entries = entries


# How canonical_pauli_probs maps a dict of string keys and float probabilities to its table, keyed
# by (q, num_qudits, the dict's items): the exponents of each entry of the table, in its order, and
# the position of the item that gives its probability.  _reuse_or_canonical reads it for a dict
# equal to one it checked before.  At most _RECIPES_SIZE dicts are kept, each of a few entries.
_RECIPES: dict = {}
_RECIPES_SIZE = 256
_RECIPE_ENTRIES = 64


def _reuse_or_canonical(pauli_probs, d: int, num_qudits: int, name: str) -> dict:
    """
    canonical_pauli_probs for Circuit.add_gate, which skips the check for a table that
    canonical_pauli_probs returned recently (one of the last _VALIDATED_SIZE distinct tables) and
    returns that table itself.  So passing a stored table back costs the same whatever its number
    of entries.  A table changed in place after it was returned is still trusted, and returned
    unchecked, as long as its number of entries is unchanged.  It is checked again once its length
    differs or once newer tables have pushed it out.  A copy, or any dict that
    canonical_pauli_probs did not return, is checked, except as follows.  canonical_pauli_probs
    itself, which sdim.dem uses to check the tables of a circuit, always checks.  A table changed in
    place can also hold its keys out of sorted order, and then params and the write_circuit text
    show them in that order (sdim.dem and the simulators put them in order again).  The registry
    holds at most 64 tables and at most 2**16 entries in all, besides the newest table.

    A non-empty dict whose keys are all str and whose probabilities are all float, of at most 64
    entries, equal item for item (in order) to such a dict checked before at the same q and
    num_qudits, passes the same checks.  Its table is then made from the earlier result: a new dict with new
    exponent tuples, equal to what canonical_pauli_probs returns for it, and listed as returned.
    So a channel written out again for every gate, such as {"X*": px, "X*Z*": py, "Z*": pz}, is
    checked once.  The cost is linear in its number of entries and does not grow with q.

    The native known-call path of Circuit.add_gate answers these two cases in C++ (while
    sdim.circuit._reuse_or_canonical is this function), reading and changing _VALIDATED,
    _RECIPES and _validated_entries as this function does, and calls it for every other case.
    """
    entry = _VALIDATED.get(id(pauli_probs))
    if (entry is not None and entry[0] is pauli_probs and entry[1] == d and entry[2] == num_qudits
            and entry[3] == len(pauli_probs)):
        return pauli_probs
    # An empty dict is already in the stored form, which canonical_pauli_probs returns itself.
    if type(pauli_probs) is not dict or not pauli_probs or len(pauli_probs) > _RECIPE_ENTRIES:
        return canonical_pauli_probs(pauli_probs, d, num_qudits, name)
    items = tuple(pauli_probs.items())
    for key, value in items:
        if type(key) is not str or type(value) is not float:
            return canonical_pauli_probs(pauli_probs, d, num_qudits, name)
    cache_key = (d, num_qudits, items)
    recipe = _RECIPES.get(cache_key)
    if recipe is not None:
        # New tuples, as canonical_pauli_probs makes for every call: a pickle of two gates' tables
        # shares no key between them.
        table = {(*exponents,): items[position][1] for exponents, position in recipe}
        _remember(table, d, num_qudits)
        return table
    table = canonical_pauli_probs(pauli_probs, d, num_qudits, name)
    if len(_RECIPES) >= _RECIPES_SIZE:
        _RECIPES.clear()
    checked_d = _check_dimension_and_arity(d, num_qudits)
    position = {_parse_key(key, checked_d, num_qudits): i for i, (key, _) in enumerate(items)}
    _RECIPES[cache_key] = tuple((exponents, position[exponents]) for exponents in table)
    return table


def canonical_pauli_probs(pauli_probs, d, num_qudits, name: str = "pauli_probs") -> dict:
    """
    Checks a `pauli_probs` mapping and returns it in the form that `Circuit.add_gate` stores.

    The entries are disjoint outcomes: the gate applies the Pauli of a key with the probability
    given for that key, and the identity otherwise.  Their sum, the probability that the gate applies
    a non-identity Pauli, must not exceed 1.  The check is exact: a sum of exactly 1 is allowed and
    any larger sum is refused, however small the excess (1.0 and 5e-324, say).

    A mapping of class keys (`X*`, `Z*,Z*`, see the module docstring) gives each class its total
    probability, spread uniformly over the Paulis of the class, and the same rules apply to these
    totals.  One mapping holds class keys only or Pauli keys only: a mapping that mixes them is
    refused, since its channel is not uniform on classes and has no exact split into independent
    subgroup mechanisms (see `sdim.dem`).  List every Pauli instead, which compiles to an exact
    table mechanism.

    The cost is linear in the number of entries and does not depend on q: nothing loops over the
    residues or lists the Paulis that the mapping leaves out, not even the Paulis of a class.  A
    mapping that is already in the returned form is returned as it is, without a copy, so the
    gates that are given one table share it.

    Args:
        pauli_probs (Mapping): Pauli keys (see `parse_pauli_key`) to probabilities.  A probability
            is a real number (int, float, a NumPy scalar, Fraction), not text and not a bool.
        d (int): The qudit dimension, at least 2.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): What the error messages call the mapping, such as 'N1 pauli_probs'.

    Returns:
        dict: A dict that maps each exponent tuple (Python ints, see `parse_pauli_key`) to its
            probability as a Python float, with the keys in sorted order and the zero entries left
            out.  An empty dict is a channel that never applies a Pauli.  The keys of a class table
            are tuples of 0 and '*', such as ('*', 0) for X*, sorted as their 0 / 1 support
            patterns: Z*, X*, X*Z* on N1.  This is pauli_probs itself when it is already such a
            dict, and a new dict otherwise.

    Raises:
        ValueError: If pauli_probs is not a mapping, if a key is not valid (see `parse_pauli_key`),
            if two keys name the same Pauli or class (such as 'X' and (1, 0)), if class keys and
            Pauli keys are mixed, if a probability is not a real number or is negative, NaN or
            infinite, or if the probabilities sum to more than 1.
    """
    d = _check_dimension_and_arity(d, num_qudits)
    if _is_stored_form(pauli_probs, d, num_qudits):
        _remember(pauli_probs, d, num_qudits)
        return pauli_probs
    if not isinstance(pauli_probs, Mapping):
        raise ValueError(f"{name} must be a mapping, such as a dict, from Pauli keys to probabilities, "
                         f"not {type(pauli_probs).__name__}.")
    keys = {}
    probabilities = {}
    first_class = first_pauli = None
    for key, value in pauli_probs.items():
        try:
            exponents = _parse_key(key, d, num_qudits)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        if exponents in keys:
            what = "class" if STAR in exponents else "Pauli"
            raise ValueError(f"{name} names the {what} {format_pauli_key(exponents)} twice, as {keys[exponents]!r} "
                             f"and as {key!r}.")
        keys[exponents] = key
        if STAR in exponents:
            first_class = key if first_class is None else first_class
        elif first_pauli is None:
            first_pauli = key
        if first_class is not None and first_pauli is not None:
            raise ValueError(f"{name} mixes the class key {first_class!r} with the Pauli key {first_pauli!r}. A "
                             "channel of class keys is uniform on each class, which the detector error model "
                             "splits exactly into independent mechanisms, and a mixed one has no such split. Give "
                             "class keys "
                             "only, or list every Pauli, which compiles to an exact table mechanism at small d.")
        # type() first: the isinstance test against the numbers ABCs is slow.
        if type(value) is not float and (_is_bool(value) or not isinstance(value, numbers.Real)):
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
    table = {exponents: probabilities[exponents] for exponents in sorted(probabilities, key=_order)}
    _remember(table, d, num_qudits)
    return table


class PauliTableSampler:
    """
    The sampling form of one `pauli_probs` table, built by `pauli_table_sampler`.

    The gate applies the Pauli of entry i with probability probabilities[i] and the identity with
    the remaining probability 1 - total.  One uniform draw u in [0, 1) picks the outcome: entry i
    for cumulative[i - 1] <= u < cumulative[i], and the identity for u >= total (see `pick`).
    A simulator that decides first whether the gate fires, with probability total, picks the entry
    with `conditional` instead.

    A table of class keys (uniform is True) picks a class the same way.  The simulator then draws
    each starred exponent uniformly from 1 .. q - 1, independently, which applies every Pauli of
    the class with the same probability.  For such a table, exponents holds the support pattern
    of each class: 1 on a starred coordinate and 0 elsewhere.

    Every array holds one row per listed entry, so the memory is linear in the number of entries
    and does not depend on q.

    Attributes:
        num_qudits (int): 1 for N1, 2 for N2.
        key (tuple): The table's (exponents, probability) pairs in its order.  Two tables with
            equal content have equal keys, so the key can deduplicate tables by content.
        paulis (list): The exponent tuples (a, b) or (a1, b1, a2, b2) of the entries, as Python
            ints, or the class keys, tuples of 0 and '*'.
        uniform (bool): True for a table of class keys.
        exponents (np.ndarray): The same exponents as an int64 array of shape
            (entries, 2 * num_qudits), or for a table of class keys their support patterns,
            1 for '*' and 0 for 0.
        probabilities (np.ndarray): The entries' probabilities, float64.
        total (float): The exactly rounded sum of the probabilities (math.fsum), the probability
            that the gate applies a non-identity Pauli.  It is at most 1.
        cumulative (np.ndarray): Running sums of the probabilities, float64, non-decreasing and
            capped at total, with the last one equal to total.
        conditional (np.ndarray): cumulative / total with the last entry 1.0: the cumulative
            distribution of the entry given that the gate fires.
    """

    __slots__ = ("num_qudits", "key", "paulis", "uniform", "exponents", "probabilities", "total", "cumulative",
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
        from ._tls import np
        self.num_qudits = num_qudits
        self.key = tuple(table.items())
        self.paulis = list(table)
        self.uniform = is_class_table(table)
        width = 2 * num_qudits
        rows = [_order(key) for key in self.paulis] if self.uniform else self.paulis
        self.exponents = np.array(rows, dtype=np.int64).reshape(len(self.paulis), width)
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
    linear in the number of entries and does not depend on q.

    Args:
        pauli_probs (Mapping): The table, normally params["pauli_probs"] of an N1 or N2 gate.
        d (int): The qudit dimension, at least 2.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): What the error messages call the table, such as 'N1 pauli_probs'.

    Returns:
        PauliTableSampler: The entries with their cumulative probabilities.

    Raises:
        ValueError: If the table is not valid for this q and qudit count (see
            `canonical_pauli_probs`), in particular if its exact sum exceeds 1.
    """
    table = canonical_pauli_probs(pauli_probs, d, num_qudits, name)
    return PauliTableSampler(table, num_qudits)

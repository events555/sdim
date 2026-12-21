from dataclasses import dataclass
import functools
import operator
import os
import re
import reprlib
import sys
import numpy as np
from . import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
from typing import Optional


# The __repr__ and __eq__ that @dataclass would make for these classes and their fields, made here
# from closures instead: @dataclass compiles the source of the methods it makes, which cost a
# circuit's first build (that imports this module and sdim.circuit) about a millisecond for the four
# classes.  The classes are dataclasses as before, with @dataclass(repr=False, eq=False) and, where
# they had the made one, an __init__ written out the same.
def _dataclass_repr(qualname: str, names: tuple):
    """The __repr__ of @dataclass: Class(field=value!r, ...), and '...' for a recursive one."""
    def __repr__(self):
        return f"{self.__class__.__qualname__}(" + ", ".join(
            [f"{name}={getattr(self, name)!r}" for name in names]) + ")"
    __repr__.__qualname__ = f"{qualname}.__repr__"
    return reprlib.recursive_repr()(__repr__)


if sys.version_info >= (3, 13):
    def _dataclass_eq(qualname: str, names: tuple):
        """The __eq__ of @dataclass from Python 3.13: self is other, else self.f == other.f and ... in order."""
        def __eq__(self, other):
            if self is other:
                return True
            if other.__class__ is self.__class__:
                result = True
                for name in names:
                    result = getattr(self, name) == getattr(other, name)
                    if not result:
                        return result
                return result
            return NotImplemented
        __eq__.__qualname__ = f"{qualname}.__eq__"
        return __eq__
else:
    def _dataclass_eq(qualname: str, names: tuple):
        """The __eq__ of @dataclass before Python 3.13: the tuples of the fields compared."""
        def __eq__(self, other):
            if other.__class__ is self.__class__:
                return tuple([getattr(self, name) for name in names]) == tuple([getattr(other, name) for name in names])
            return NotImplemented
        __eq__.__qualname__ = f"{qualname}.__eq__"
        return __eq__

# The non-Clifford gates, by name and by the id GateData gives them.  The stabilizer tableau, the
# Pauli frame simulator and sdim.dem cannot simulate them and raise _non_clifford_gate_error.
NON_CLIFFORD_GATES = ("T", "T_INV", "CS", "CS_INV", "CCZ", "CH", "TPP", "TPP_INV")
NON_CLIFFORD_GATE_IDS = (23, 24, 25, 26, 27, 28, 29, 30)
# Clifford gates that only sdim.magic runs: the P gate about a Pauli product (SPP, SPP_INV) and a
# Pauli controlled by a measurement record (FEEDBACK, written CNOT rec[-1] q).  The stabilizer
# simulators and sdim.dem refuse them like the non-Clifford gates.
MAGIC_ONLY_CLIFFORD_GATES = ("SPP", "SPP_INV", "FEEDBACK")
MAGIC_ONLY_CLIFFORD_GATE_IDS = (31, 32, 33)
# Annotations that every simulator skips, like DETECTOR and TICK: OUTPUT_QUBITS names a register of
# qudits (params "name" and "qudits") and DECISION marks one record as decision bit k (params "index"
# and "rec").  The tools that read them give them their meaning.
SKIPPED_ANNOTATIONS = ("OUTPUT_QUBITS", "DECISION")
SKIPPED_ANNOTATION_IDS = (34, 35)
# Every gate that the stabilizer simulators and sdim.dem refuse, by id.
_MAGIC_ONLY_GATE_IDS = NON_CLIFFORD_GATE_IDS + MAGIC_ONLY_CLIFFORD_GATE_IDS
# The gates that take a Pauli product (TPP, TPP_INV, SPP, SPP_INV) and the three-qudit gate.
PAULI_PRODUCT_GATES = ("TPP", "TPP_INV", "SPP", "SPP_INV")
# The Pauli that FEEDBACK applies, by the name of the gate it is written with, as a label (x, z)
# with x and z the exponents of X and Z in Weyl form; -1 stands for q - 1.
FEEDBACK_PAULIS = {"CNOT": (1, 0), "CNOT_INV": (-1, 0), "CZ": (0, 1), "CZ_INV": (0, -1), "CY": (1, 1)}
# The name of each Pauli of FEEDBACK, the value of its parameter "pauli".
FEEDBACK_PAULI_NAMES = {"CNOT": "X", "CNOT_INV": "X_INV", "CZ": "Z", "CZ_INV": "Z_INV", "CY": "Y"}
FEEDBACK_GATE_OF_PAULI = {pauli: gate for gate, pauli in FEEDBACK_PAULI_NAMES.items()}


def feedback_label(pauli: str, d: int) -> tuple:
    """
    The label (x, z) of the Pauli that a FEEDBACK gate applies once per unit of its record.

    Args:
        pauli (str): The value of the gate's "pauli" parameter: "X", "X_INV", "Z", "Z_INV" or "Y".
        d (int): The qudit dimension q.

    Returns:
        tuple: (x, z) with entries in [0, q).  The gate applies the Weyl operator of m (x, z) to its
            qudit, m being the recorded value.  Y is the Weyl operator of (1, 1), i X Z at q = 2.
    """
    x, z = FEEDBACK_PAULIS[FEEDBACK_GATE_OF_PAULI[pauli]]
    return x % d, z % d


def _non_clifford_gate_error(name: str, where: str, index: Optional[int] = None) -> ValueError:
    """
    The error that the stabilizer simulators and sdim.dem raise on a gate that only sdim.magic runs.

    Args:
        name (str): The gate's canonical name: T, T_INV, CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP,
            SPP_INV or FEEDBACK.
        where (str): The part of sdim that refuses the gate, for example "sdim.dem".
        index (int, optional): The position of the gate in the circuit's operations, or in the
            program's operations over all of its circuits.  Left out of the message when None.

    Returns:
        ValueError: The error to raise.  Its message names the gate and points to sdim.magic.  The
            message for T and T_INV is the one sdim has always given.
    """
    at = "" if index is None else f" (instruction {index})"
    if name in ("T", "T_INV"):
        return ValueError(f"{where} does not support {name}{at}: T and T_INV are not Clifford gates. "
                          "Use sdim.magic for circuits with T gates.")
    if name == "FEEDBACK":
        return ValueError(f"{where} does not support {name}{at}: a Pauli controlled by a measurement record "
                          "(such as CNOT rec[-1] q) runs in sdim.magic only. Use sdim.magic for such circuits.")
    if name in MAGIC_ONLY_CLIFFORD_GATES:
        return ValueError(f"{where} does not support {name}{at}: the P gate about a Pauli product runs in "
                          "sdim.magic only. Use sdim.magic for circuits with SPP gates.")
    return ValueError(f"{where} does not support {name}{at}: {name} is not a Clifford gate. "
                      "Use sdim.magic for circuits with non-Clifford gates.")


def _magic_gate_name(gate_id: int) -> str:
    """The canonical name of a gate that only sdim.magic runs, by its id."""
    return (NON_CLIFFORD_GATES + MAGIC_ONLY_CLIFFORD_GATES)[_MAGIC_ONLY_GATE_IDS.index(int(gate_id))]


# Bases of a Miller-Rabin test that is exact for every n < 3.18 * 10**23 (the first strong pseudoprime
# to all of them is 318665857834031151167461; Sorenson and Webster, 2015), far above the 2**31 that
# Circuit allows.
_MILLER_RABIN_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


@functools.lru_cache(maxsize=256)
def _is_odd_prime(n: int) -> bool:
    """
    Whether n is an odd prime, by a deterministic Miller-Rabin test.

    It costs 12 modular exponentiations, O(log(n)**3) bit operations, with no sieve and no table.
    Results are cached by n, since a circuit asks about its one dimension at every T it adds.
    """
    if n < 3 or n % 2 == 0:
        return False
    for p in _MILLER_RABIN_BASES:
        if n % p == 0:
            return n == p
    odd, twos = n - 1, 0
    while odd % 2 == 0:
        odd //= 2
        twos += 1
    for a in _MILLER_RABIN_BASES:
        x = pow(a, odd, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(twos - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _is_prime_dimension(n: int) -> bool:
    """Whether n is a prime, 2 included (see _is_odd_prime)."""
    return n == 2 or _is_odd_prime(n)


def _check_t_dimension(dimension: int, name: str = "T") -> None:
    """
    Raises unless T, T_INV and the other gates that only sdim.magic runs are defined at this
    dimension: a prime q, q = 2 included.

    The test costs O(log(q)**3) bit operations the first time for each q, then a cache lookup.

    Args:
        dimension (int): The qudit dimension q.
        name (str): The gate to name in the message. Defaults to "T".

    Raises:
        ValueError: If q is not prime.  The message names the gate and the dimension.
    """
    if not _is_prime_dimension(operator.index(dimension)):
        raise ValueError(f"{name} is defined only for d = 2 and the odd prime dimensions (d = 3, 5, 7, ...), "
                         f"not d = {dimension}. At composite d sdim has no {name} gate.")


def t_phase_order(d: int) -> int:
    """
    The order m of the roots of unity in the qudit T gate: 8 at q = 2, 9 at q = 3, q for every
    prime q >= 5.

    See t_phase_exponent for the convention.

    Args:
        d (int): The qudit dimension, a prime.

    Returns:
        int: 8 if d == 2, 9 if d == 3, else d.

    Raises:
        ValueError: If q is not prime.
        TypeError: If d is not an integer (NumPy integers are fine).
    """
    d = operator.index(d)
    _check_t_dimension(d)
    return 8 if d == 2 else 9 if d == 3 else d


def t_phase_exponent(k: int, d: int, inverse: bool = False) -> int:
    """
    The phase of the qudit T gate on |k>, as an integer: T|k> = exp(2 pi i e / m) |k>.

    This is the definition of sdim's T gate.  T is diagonal in the computational basis, and its
    phases are roots of unity of order m = t_phase_order(d):
        - q >= 5 prime: m = q and e = k^3 * 6^-1 mod q, so T = diag(w^(k^3 / 6)) with
          w = exp(2 pi i / q) and 1/6 taken mod q.
        - q = 3: 6 has no inverse mod 3, so m = 9 and e = k^3 mod 9, which is (0, 1, 8) for
          k = (0, 1, 2): T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9).  k^3 mod 9 depends only
          on k mod 3, since (k + 3)^3 = k^3 mod 9.
        - q = 2: m = 8 and e = k, so T = diag(1, exp(i pi / 4)), the qubit T gate (xtim's and
          Stim's convention), with T^2 = P = diag(1, i).
    T_INV is the inverse of T, with exponent -e mod m.

    With sdim's X|k> = |k + 1>, Z = diag(w^k) and P = diag(w^(k (k - 1) / 2)) (diag(1, i) at q = 2):
        - q >= 5: T^q = I, and T X T^dag = w^(1/6) X P Z.
        - q = 3: T^3 = Z and T^9 = I, and T X T^dag = xi X diag(1, w^-1, 1) = xi X (P Z)^-1.
          diag(1, w^-1, 1) = w^(k^2 + k) is Clifford.  Note the inverse of P Z here, where q >= 5
          has P Z itself.
        - q = 2: T^2 = P, T^8 = I, and T X T^dag = exp(i pi / 4) X P_INV.
        - T Z T^dag = Z.  So T maps every Pauli to a Clifford gate: T is in the third level of
          the Clifford hierarchy, and it is not Clifford.

    Other qudit T gates in the literature, up to a global phase:
        - Howard and Vala, "Qudit versions of the qubit pi-over-eight gate" (arXiv:1206.1598): for
          q >= 5, T is their U_v(z', gamma', eps') of Eq. (24) with z' = 2^-1, gamma' = 1 and
          eps' = -12^-1 mod q.  At q = 3, T is their Eq. (29), U_v = diag(1, zeta, zeta^8) with
          (z', gamma', eps') = (1, 2, 0).
        - Campbell, Anwar and Browne, "Magic state distillation in all prime dimensions using
          quantum Reed-Muller codes" (arXiv:1205.3104): their canonical M_d gate (Eqs. 6 and 7,
          with m = 1 for q >= 5 and m = 2 for q = 3) is T P^-1 Z^(-1/2) for q >= 5 and
          T^-1 P^-1 at q = 3.
        - Watson, Campbell, Anwar and Browne, "Qudit color codes and gauge color codes in all
          spatial dimensions" (arXiv:1503.08800): their T = diag(w^(k^3)) (Eq. 6) is T^6 for
          q >= 5, and their qutrit gate diag(gamma^(k^3)) with gamma = exp(2 pi i / 9) (Eq. 7) is
          T at q = 3.
    tests/test_t_gates.py checks each of these relations numerically at small q.

    It costs O(log q) multiplications mod q (one modular inverse), with no table over residues.

    Args:
        k (int): The basis state, any integer, NumPy integers included (only k mod q matters).
        d (int): The qudit dimension, a prime, NumPy integers included.
        inverse (bool): Give the phase of T_INV instead. Defaults to False.

    Returns:
        int: The exponent e, a Python int in [0, t_phase_order(d)).

    Raises:
        ValueError: If q is not prime.
        TypeError: If k or d is not an integer.
    """
    d = operator.index(d)
    _check_t_dimension(d)
    k = operator.index(k) % d
    if d == 2:
        return (-k) % 8 if inverse else k
    if d == 3:
        exponent = k * k * k % 9
        return (-exponent) % 9 if inverse else exponent
    exponent = k * k % d * k % d * pow(6, -1, d) % d
    return (-exponent) % d if inverse else exponent


def signed_t_weight(w: int, d: int) -> int:
    """
    The weight w of a rotation T^w as its signed residue in (-m/2, m/2], m = t_phase_order(d): T is
    +1, T_INV is -1.  sdim.magic stores the weight of every axis this way.

    Args:
        w (int): The weight, any integer.
        d (int): The qudit dimension, a prime.

    Returns:
        int: The signed residue.
    """
    order = t_phase_order(d)
    w %= order
    return w - order if 2 * w > order else w


def p_phase_order(d: int) -> int:
    """
    The order of the roots of unity in sdim's P gate: 4 at q = 2 (P = diag(1, i)), q at odd q.

    Args:
        d (int): The qudit dimension, a prime.

    Returns:
        int: 4 if d == 2, else d.
    """
    d = operator.index(d)
    return 4 if d == 2 else d


def p_phase_exponent(k: int, d: int) -> int:
    """
    The phase of sdim's P gate on |k>, as an integer: P|k> = exp(2 pi i e / m) |k> with
    m = p_phase_order(d).

    At odd q, e = k (k - 1) / 2 mod q (the integer triangular number of k mod q).  At q = 2,
    e = k mod 2, so P = diag(1, i), the S gate.  The SPP and CS gates use this phase.

    Args:
        k (int): The basis state (only k mod q matters).
        d (int): The qudit dimension, a prime.

    Returns:
        int: e in [0, p_phase_order(d)).
    """
    d = operator.index(d)
    k = operator.index(k) % d
    if d == 2:
        return k
    return k * (k - 1) // 2 % d


class PauliProduct(tuple):
    """
    A Pauli product of the TPP and SPP gates, in Weyl form: P = s W(u) with W(u) the tensor
    product of the Weyl operators W(x, z) = w^(x z / 2) X^x Z^z of its factors (i^(x z) X^x Z^z at
    q = 2, so Y = i X Z) and s = -1 for a negated product (q = 2 only), else 1.

    It is the tuple (factors, negated, text): factors a tuple of (qudit, x, z) in the order of
    the text, with x and z in [0, q) and (x, z) != (0, 0), negated a bool and text the canonical
    text form (see parse_pauli_product).
    """

    __slots__ = ()

    @property
    def factors(self) -> tuple:
        return self[0]

    @property
    def negated(self) -> bool:
        return self[1]

    @property
    def text(self) -> str:
        return self[2]


_FACTOR = re.compile(r"\s*(!?)\s*([XYZxyz])\s*([0-9]+)\s*(?:\^\s*([+-]?\s*[0-9]+))?\s*")


def _format_factor(qudit: int, x: int, z: int, d: int) -> str:
    def power(letter, e):
        return f"{letter}{qudit}" if e == 1 else f"{letter}{qudit}^{e}"
    if z == 0:
        return power("X", x)
    if x == 0:
        return power("Z", z)
    if x == z:
        return power("Y", x)
    return power("X", x) + "*" + power("Z", z)


@functools.lru_cache(maxsize=4096)
def _parse_pauli_text(text: str, d: int) -> PauliProduct:
    if not text.strip():
        raise ValueError("a Pauli product needs at least one factor, such as X0*Y1*Z2.")
    labels = {}
    order = []
    letters = {}
    negations = 0
    for part in text.split("*"):
        match = _FACTOR.fullmatch(part)
        if match is None:
            raise ValueError(f"{part.strip()!r} is not a factor of a Pauli product: write X, Y or Z, the qudit and "
                             "an optional power, such as X0, Z3^2 or Y1^-1.")
        bang, letter, qudit, exponent = match.groups()
        letter = letter.upper()
        qudit = int(qudit)
        if bang:
            if d != 2:
                raise ValueError(f"'!' negates a factor of a Pauli product at d = 2 only, not at d = {d}: -1 is not "
                                 "a power of w at odd d.")
            negations += 1
        e = 1 if exponent is None else int(exponent.replace(" ", ""))
        if e % d == 0:
            raise ValueError(f"the factor {part.strip()!r} is the identity at d = {d}: its power is 0 mod {d}.")
        e %= d
        x, z = {"X": (e, 0), "Z": (0, e), "Y": (e, e)}[letter]
        if qudit in labels:
            seen = letters[qudit]
            if d == 2 or letter == "Y" or "Y" in seen or letter in seen:
                raise ValueError(f"qudit {qudit} appears twice in the Pauli product {text.strip()!r}. A qudit takes "
                                 "one factor, or at odd d one X factor and one Z factor, which add up to X^x Z^z "
                                 "in Weyl form.")
            ox, oz = labels[qudit]
            labels[qudit] = (ox + x, oz + z)
            seen.add(letter)
        else:
            labels[qudit] = (x, z)
            letters[qudit] = {letter}
            order.append(qudit)
    factors = tuple((qudit, *labels[qudit]) for qudit in order)
    return _pauli_product(factors, negations % 2 == 1, d)


def _pauli_product(factors: tuple, negated: bool, d: int) -> PauliProduct:
    words = "*".join(_format_factor(qudit, x, z, d) for qudit, x, z in factors)
    return PauliProduct((factors, negated, ("!" if negated else "") + words))


def parse_pauli_product(pauli, d: int, num_qudits: Optional[int] = None) -> PauliProduct:
    """
    Reads the Pauli product of a TPP or SPP gate.

    The text form is the one of Stim's SPP targets: factors joined by '*', each a letter X, Y or
    Z, the qudit and an optional power, such as X0*Y1*Z2, X0^2*Z3^-1 or Y1^2.  Spaces around '*'
    are allowed.  The product is the Weyl operator of the summed label: X^a is the label (a, 0),
    Z^b is (0, b) and Y^c is (c, c), and P = W(u) with W(x, z) = w^(x z / 2) X^x Z^z (w the
    primitive q-th root, 1/2 taken mod q) and i^(x z) X^x Z^z at q = 2, where Y0 is Stim's Y.
    A power is taken mod q and must not be 0 mod q.  A qudit takes one factor, except that at
    odd q it may take one X factor and one Z factor, which add up to the label (a, b).  At q = 2
    a '!' before a factor negates the product, as in Stim and xtim (an even number of '!' cancel).

    The structured form is a sequence of (qudit, x, z) triples with (x, z) not (0, 0) mod q and
    distinct qudits.  It is the same product in Weyl form, without a sign.

    Args:
        pauli (str or sequence): The product.
        d (int): The qudit dimension, a prime.
        num_qudits (int, optional): When given, every qudit must be below it.

    Returns:
        PauliProduct: The factors in the order given, whether the product is negated, and the
            canonical text, which reads back to the same product.

    Raises:
        ValueError: For a malformed text, an empty product, a power 0 mod q, a qudit that
            appears twice (beyond one X and one Z factor at odd q), '!' at odd q, or a qudit out
            of range.
    """
    d = operator.index(d)
    if isinstance(pauli, PauliProduct):
        product = pauli
    elif isinstance(pauli, str):
        product = _parse_pauli_text(pauli, d)
    else:
        try:
            triples = [tuple(operator.index(v) for v in entry) for entry in pauli]
        except TypeError:
            raise ValueError(f"a Pauli product is a text such as 'X0*Y1*Z2' or a sequence of (qudit, x, z) "
                             f"triples, not {pauli!r}.") from None
        if not triples:
            raise ValueError("a Pauli product needs at least one factor, such as X0*Y1*Z2.")
        seen = set()
        factors = []
        for entry in triples:
            if len(entry) != 3:
                raise ValueError(f"a factor of a Pauli product is (qudit, x, z), not {entry!r}.")
            qudit, x, z = entry[0], entry[1] % d, entry[2] % d
            if qudit < 0:
                raise ValueError(f"a Pauli product names qudit {qudit}; qudits are counted from 0.")
            if (x, z) == (0, 0):
                raise ValueError(f"the factor {entry!r} of a Pauli product is the identity at d = {d}.")
            if qudit in seen:
                raise ValueError(f"qudit {qudit} appears twice in a Pauli product.")
            seen.add(qudit)
            factors.append((qudit, x, z))
        product = _pauli_product(tuple(factors), False, d)
    if num_qudits is not None:
        for qudit, _, _ in product.factors:
            if qudit >= num_qudits:
                raise ValueError(f"the Pauli product {product.text} names qudit {qudit}, but the circuit has "
                                 f"{num_qudits} qudits.")
    return product


@dataclass(init=False, repr=False, eq=False)
class Gate:
    """
    Represents a quantum gate.

    Attributes:
        name (str): The name of the gate.
        arg_count (int): The number of arguments (qudits) the gate operates on.
        gate_id (int): A unique identifier for the gate.
    """
    name: str
    arg_count: int
    gate_id: int
    defaults: Optional[dict] = None

    def __init__(self, name: str, arg_count: int, gate_id: int, defaults: Optional[dict] = None) -> None:
        self.name = name
        self.arg_count = arg_count
        self.gate_id = gate_id
        self.defaults = defaults

    __repr__ = _dataclass_repr("Gate", ("name", "arg_count", "gate_id", "defaults"))
    __eq__ = _dataclass_eq("Gate", ("name", "arg_count", "gate_id", "defaults"))

    def __str__(self):
        return f"{self.name} {self.gate_id}"

@dataclass(repr=False, eq=False)
class GateData:
    """
    Manages a collection of quantum gates and their aliases.

    This class handles the creation, storage, and retrieval of quantum gates
    and their associated data for a provided dimension.

    Attributes:
        gateMap (dict): A dictionary mapping gate names to Gate objects.
        aliasMap (dict): A dictionary mapping gate aliases to their primary names.
        num_gates (int): The total number of gates added.
        dimension (int): The dimension of the quantum system (default is 2 for qubits).
    """
    gateMap: dict 
    aliasMap: dict
    num_gates: int = 0
    dimension: int = 2

    __repr__ = _dataclass_repr("GateData", ("gateMap", "aliasMap", "num_gates", "dimension"))
    __eq__ = _dataclass_eq("GateData", ("gateMap", "aliasMap", "num_gates", "dimension"))

    def __init__(self, dimension=2):
        self.gateMap = {}
        self.aliasMap = {}
        self.dimension = dimension
        if type(self) is GateData and _DEFAULT_GATES:
            # The table below, which does not depend on the dimension, copied from the one built
            # at import: the same gates, ids, defaults and aliases in the same order.
            _copy_default_table(self)
            return
        self.add_gate_data_pauli(dimension)
        self.add_gate_hada(dimension)
        self.add_gate_controlled(dimension)
        self.add_gate_collapsing(dimension)
        self.add_gate_noise(dimension)
        self.add_gate_detectors(dimension)
        # MUL is registered after the detector gates so DETECTOR/LOGICAL_OBSERVABLE/TICK keep ids 19-21.
        self.add_gate_multiplication(dimension)
        # T and T_INV come next, so every gate above keeps its id (MUL stays 22).
        self.add_gate_magic(dimension)
        # The other gates that only sdim.magic runs come next (ids 25 to 33), then the annotations
        # OUTPUT_QUBITS and DECISION (34 and 35).
        self.add_gate_magic_more(dimension)
        self.add_gate_annotations_more(dimension)

    def __str__(self):
        return "\n".join(str(gate) for gate in self.gateMap.values())

    def add_gate(self, name, arg_count):
        gate_id = self.num_gates
        gate = Gate(name, arg_count, gate_id)
        self.gateMap[name] = gate
        self.num_gates += 1

    def add_gate_alias(self, name, list_alias):
        for alias in list_alias:
            self.aliasMap[alias] = name

    def add_gate_data_pauli(self, d):
        self.add_gate("I", 1)
        self.add_gate("X", 1)
        self.add_gate("X_INV", 1)
        self.add_gate("Z", 1)
        self.add_gate("Z_INV", 1)

    def add_gate_hada(self, d):
        self.add_gate("H", 1)
        self.add_gate_alias("H", ["R", "DFT"])
        self.add_gate("H_INV", 1)
        self.add_gate_alias("H_INV", ["R_INV", "DFT_INV", "H_DAG", "R_DAG", "DFT_DAG"])
        self.add_gate("P", 1)
        self.add_gate_alias("P", ["PHASE", "S"])
        self.add_gate("P_INV", 1)
        self.add_gate_alias("P_INV", ["PHASE_INV", "S_INV"])

    def add_gate_controlled(self, d):
        self.add_gate("CNOT", 2)
        self.add_gate_alias("CNOT", ["SUM", "CX", "C"])
        self.add_gate("CNOT_INV", 2)
        self.add_gate_alias("CNOT_INV", ["SUM_INV", "CX_INV", "C_INV"])
        self.add_gate("CZ", 2)
        self.add_gate("CZ_INV", 2)
        self.add_gate("SWAP", 2)

    def add_gate_collapsing(self, d):
        self.add_gate("M", 1)
        self.add_gate_alias("M", ["MEASURE", "COLLAPSE", "MZ"])
        self.add_gate("M_X", 1)
        self.add_gate_alias("M_X", ["MEASURE_X", "MX"])
        self.add_gate("RESET", 1)
        self.add_gate_alias("RESET", ["MR", "MEASURE_RESET", "MEASURE_R"])

    def add_gate_noise(self, d):
        self.add_gate("N1", 1)
        self.add_gate_alias("N1", ["NOISE1"])
        # Circuit.add_gate fills in the N1 and N2 defaults only for gates without pauli_probs,
        # which gives the whole channel.
        self.gateMap["N1"].defaults = {"noise_channel": "d", "prob": 0.01}

        self.add_gate("N2", 2)
        self.add_gate_alias("N2", ["NOISE2"])
        # N2 defaults to two-qudit depolarizing with probability prob.  A full prob_dist
        # over all q**4 Paulis can still be passed, but it is not built by default since
        # it gets too big quickly (10**24 floats at q = 1000003).
        self.gateMap["N2"].defaults = {"prob": 0.01}

    def add_gate_detectors(self, d):
        
        self.add_gate("DETECTOR", 0)
        self.add_gate_alias("DETECTOR", ["DETECT", "D"])
        self.gateMap["DETECTOR"].defaults = {"expr" : "0"}

        self.add_gate("LOGICAL_OBSERVABLE", 0)
        self.add_gate_alias("LOGICAL_OBSERVABLE", ["LO", "LOGICALOBSERVABLE", "OBSERVABLE"])
        self.gateMap["LOGICAL_OBSERVABLE"].defaults = {"expr" : "0"}

        self.add_gate("TICK", 0)

        

    def add_gate_multiplication(self, d):
        self.add_gate("MUL", 1)
        self.add_gate_alias("MUL", ["MULT", "MULTIPLY"])

    def add_gate_magic(self, d):
        """
        Registers the non-Clifford phase gates T (id 23) and T_INV (id 24, alias T_DAG).

        They are registered for every dimension so that gate ids do not depend on q, and no matrix
        is built.  `Circuit.add_gate` accepts them only for odd prime q (see t_phase_exponent for
        the definition), and the stabilizer simulators and `sdim.dem` refuse them.
        """
        self.add_gate("T", 1)
        self.add_gate("T_INV", 1)
        self.add_gate_alias("T_INV", ["T_DAG"])

    def add_gate_magic_more(self, d):
        """
        Registers the gates that only sdim.magic runs, after T_INV so that every other gate keeps
        its id: CS (25), CS_INV (26, alias CS_DAG), CCZ (27), CH (28), TPP (29), TPP_INV (30, alias
        TPP_DAG), SPP (31), SPP_INV (32, alias SPP_DAG) and FEEDBACK (33).

        CCZ takes its three qudits as params["qudits"], TPP and SPP their Pauli product as
        params["pauli"], and FEEDBACK (a Pauli controlled by a measurement record, which add_gate
        makes from CNOT rec[-1] q and the like) its qudit and params["rec"] and params["pauli"].
        `Circuit.add_gate` accepts them at every prime q, q = 2 included; the stabilizer
        simulators and `sdim.dem` refuse them.
        """
        self.add_gate("CS", 2)
        self.add_gate("CS_INV", 2)
        self.add_gate_alias("CS_INV", ["CS_DAG"])
        self.add_gate("CCZ", 3)
        self.add_gate("CH", 2)
        self.add_gate("TPP", 0)
        self.add_gate("TPP_INV", 0)
        self.add_gate_alias("TPP_INV", ["TPP_DAG"])
        self.add_gate("SPP", 0)
        self.add_gate("SPP_INV", 0)
        self.add_gate_alias("SPP_INV", ["SPP_DAG"])
        self.add_gate("FEEDBACK", 0)

    def add_gate_annotations_more(self, d):
        """
        Registers OUTPUT_QUBITS (34) and DECISION (35), annotations without qudits that every
        simulator skips, like DETECTOR and TICK.  OUTPUT_QUBITS names a register of qudits
        (params "name" and "qudits"), DECISION marks one measurement record as decision bit k
        (params "index" and "rec").
        """
        self.add_gate("OUTPUT_QUBITS", 0)
        self.add_gate("DECISION", 0)

    def get_gate_id(self, gate_name):
        if gate_name in self.gateMap:
            return self.gateMap[gate_name].gate_id
        elif gate_name in self.aliasMap:
            return self.gateMap[self.aliasMap[gate_name]].gate_id
        else:
            return None

    def get_gate_name(self, gate_id):
        for name, gate in self.gateMap.items():
            if gate.gate_id == gate_id:
                return name
        raise ValueError(f"Gate ID {gate_id} not found")

    def get_gate_matrix(self, gate_id):
        for _, gate in self.gateMap.items():
            if gate.gate_id == gate_id:
                return gate.unitary_matrix
        raise ValueError(f"Gate ID {gate_id} not found")


# GateData.get_gate_name as defined here.  The C++ known-call path of Circuit.add_gate (see
# native/src/circuit_append.cpp) finds names as it does, and only while GateData has this one.
_GET_GATE_NAME = GateData.get_gate_name
# GateData.get_gate_id as defined here.  The known calls of Circuit.add_gate (sdim.circuit._known_call
# and the C++ path) resolve names as it does, and are used only while GateData and the gate table
# have this one: daa2041 asked gate_data.get_gate_id for every instruction.
_GET_GATE_ID = GateData.get_gate_id


# The default gate table of GateData: (name, arg_count, defaults) in id order, and the aliases in
# the order they are registered.  Filled once at import from a GateData built gate by gate.
_DEFAULT_GATES: list = []
_DEFAULT_ALIASES: dict = {}


def _copy_default_table(gate_data: GateData) -> None:
    """
    Fills a new GateData with the default table, equal field for field and in the same order to
    the one its add_gate_* methods build (so the pickles are equal), with its own Gate objects
    and defaults dicts.  It costs about half as much, and the C++ version
    (sdim._native.gate_table_copy, see _first_copy_table) a fifth.
    """
    if _copy_table(gate_data, Gate, _DEFAULT_TEMPLATES, _DEFAULT_ALIASES, len(_DEFAULT_GATES)) is False:
        gate_map = gate_data.gateMap
        new = Gate.__new__
        for name, arg_count, gate_id, defaults in _DEFAULT_TEMPLATES:
            gate = new(Gate)
            gate.name = name
            gate.arg_count = arg_count
            gate.gate_id = gate_id
            gate.defaults = None if defaults is None else dict(defaults)
            gate_map[name] = gate
        gate_data.aliasMap.update(_DEFAULT_ALIASES)
        gate_data.num_gates = len(_DEFAULT_GATES)


def _first_copy_table(*args):
    """
    The first call of _copy_table: looks up sdim._native.gate_table_copy, which does what the
    Python code above does (the four fields of each gate in the same order), puts it or
    _no_copy_table in _copy_table, and runs it.  From Python 3.12 the C++ version also watches
    the dicts of the table it fills, so that sdim.Circuit.add_gate reuses the lookups of a call
    across such tables while none has changed (see native/src/circuit_append.cpp).  As in sdim.circuit._first_append_known, the
    extension is not loaded when SDIM_NO_NATIVE is set.
    """
    global _copy_table
    found = _no_copy_table
    if os.environ.get("SDIM_NO_NATIVE", "").strip().lower() not in ("1", "true", "yes", "on"):
        try:
            from . import _native
            found = _native.gate_table_copy
        except (ImportError, AttributeError):
            pass
    _copy_table = found
    return found(*args)


def _no_copy_table(*args) -> bool:
    return False


_copy_table = _first_copy_table
# _DEFAULT_GATES as (name, arg_count, gate_id, defaults), the fields of each Gate in their order: a
# tuple, set once (the C++ version keeps its lookups for one).
_DEFAULT_TEMPLATES: tuple = ()


def _record_default_table() -> None:
    global _DEFAULT_TEMPLATES
    reference = GateData()
    _DEFAULT_GATES[:] = [(gate.name, gate.arg_count, gate.defaults) for gate in reference.gateMap.values()]
    _DEFAULT_TEMPLATES = tuple((name, arg_count, gate_id, defaults)
                               for gate_id, (name, arg_count, defaults) in enumerate(_DEFAULT_GATES))
    _DEFAULT_ALIASES.update(reference.aliasMap)


_record_default_table()


def __getattr__(name):
    # sdim.gatedata.Tableau, which this module named without using it: loaded when asked, since
    # sdim.tableau.dataclasses costs a circuit's first build about a millisecond to import.
    if name == "Tableau":
        from .tableau.dataclasses import Tableau
        globals()["Tableau"] = Tableau
        return Tableau
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""
An exact statevector oracle for small qudit circuits.  Test support only: the sdim package does not
import it.

It reads an sdim `Circuit` (the same object the simulators and `sdim.dem` take) and returns exact
laws, not samples.  Each measurement splits the run into one branch per outcome, weighted by the
outcome's probability, and each noise gate splits it into one branch per Pauli it can apply.  The
branches are explored depth first, so memory holds one statevector per level of the branch tree.

What it supports:
    - every gate sdim has: I, X, X_INV, Z, Z_INV, H, H_INV, P, P_INV, CNOT, CNOT_INV, CZ, CZ_INV,
      SWAP, MUL (with a= or scalar=), the non-Clifford T, T_INV, CS, CS_INV, CCZ, CH, TPP and
      TPP_INV, and SPP and SPP_INV (at q = 2 too);
    - FEEDBACK, a Pauli controlled by a measurement record (CNOT rec[-1] q and the like): each
      branch knows its record, so it applies the Pauli to the power of the recorded value;
    - mid-circuit M, M_X and RESET, with sdim's semantics: M records the Z outcome; M_X applies
      H_INV, records the Z outcome and applies H, so the qudit is left in the matching X
      eigenstate; RESET measures Z without a record and moves the outcome back to |0>;
    - DETECTOR and LOGICAL_OBSERVABLE with sdim's semantics (see `detector_law`);
    - forced Pauli faults X^x Z^z at any location (see `Fault`);
    - the noise gates N1 ('d', 'f' and 'p' with prob) and N2 (prob, or an explicit prob_dist over
      the q**4 Paulis in sdim's (x1, z1, x2, z2) order).  They are enumerated exactly: each one
      branches into the Paulis it applies, with their probabilities, so the law is the exact
      mixture.  A circuit whose branch tree grows past `max_branches` leaves is refused with a
      ValueError, so this is for small circuits only.

The gate matrices below are written out here and do not come from sdim.  The answers depend only on
the Circuit container (gate names, qudits and parameters), not on sdim's tableau, frame simulator or
detector code.  Prime dimensions only (q = 2 included).

This is a small-q test tool and is dense by design: a state of n qudits holds q**n amplitudes and a
gate matrix q**2 (two-qudit: q**4) entries, and each measurement multiplies the work by up to q.
It is exempt from sdim's large-q scaling requirement, and it refuses by name instead of running
slowly: a ValueError that starts with "the statevector oracle is a small-d test tool" whenever a
state or a gate matrix would hold more than 2**22 entries (`MAX_ENTRIES`), and when the branch
tree has more than `max_branches` leaves.

The `Sim` class is a plain dense statevector: one tensor axis per qudit, gates applied by tensor
contraction.
"""

from __future__ import annotations

import functools
import itertools
import re
from collections import namedtuple

import numpy as np

# A forced Pauli fault: X^x Z^z on `qudit`, applied right after the instruction circuit.operations[after].
# after = -1 places it before the first instruction.  Several faults at one place apply in list order.
Fault = namedtuple("Fault", ["after", "qudit", "x", "z"])

_ONE_QUDIT = {"I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "MUL", "T", "T_INV"}
_TWO_QUDIT = {"CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "CS", "CS_INV", "CH"}
_PAULI_PRODUCT = {"TPP", "TPP_INV", "SPP", "SPP_INV"}
# The Pauli (x, z) of FEEDBACK per unit of its record, in Weyl form (Y = W(1, 1)); -1 is q - 1.
_FEEDBACK = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1), "Y": (1, 1)}
_NO_STATE = {"TICK", "DETECTOR", "LOGICAL_OBSERVABLE", "OUTPUT_QUBITS", "DECISION"}
_PRUNE = 1e-12            # outcome probabilities below this (relative to the branch) are dropped
MAX_ENTRIES = 2 ** 22     # largest statevector or gate matrix, in complex entries (64 MiB)


def _check_size(entries: int, what: str) -> None:
    """Refuses a dense object with more than MAX_ENTRIES entries, by name."""
    if entries > MAX_ENTRIES:
        raise ValueError(f"the statevector oracle is a small-d test tool: {what} would hold {entries} entries, "
                         f"above its limit of {MAX_ENTRIES} (2**22)")


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def t_phases(d: int) -> np.ndarray:
    """The diagonal of the qudit T gate (see t_matrix), as complex numbers t(k), k = 0 .. q - 1."""
    return np.diag(t_matrix(d)).copy()


def p_phases(d: int) -> np.ndarray:
    """The diagonal of sdim's P: w^(k (k - 1) / 2) at odd q, (1, i) at q = 2."""
    if d == 2:
        return np.array([1, 1j])
    k = np.arange(d)
    return np.exp(2j * np.pi * ((k * (k - 1) // 2) % d) / d)


def t_matrix(d: int) -> np.ndarray:
    """
    The qudit T gate, written out independently of sdim.unitary.

    q = 2: diag(1, exp(i pi / 4)).  q = 3: diag(1, xi, xi^-1) with xi = exp(2 pi i / 9).  q >= 5
    prime: diag(w^(k^3 * 6^-1 mod q)) with w = exp(2 pi i / q).

    Raises:
        ValueError: If q is not prime.
    """
    _check_size(d * d, f"the T matrix at d = {d}")
    if not _is_prime(d):
        raise ValueError(f"the oracle's T needs a prime dimension, not {d}")
    if d == 2:
        return np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)
    if d == 3:
        xi = np.exp(2j * np.pi / 9)
        return np.diag([1, xi, xi ** -1]).astype(complex)
    w = np.exp(2j * np.pi / d)
    inverse_six = pow(6, -1, d)
    return np.diag([w ** (k ** 3 * inverse_six % d) for k in range(d)]).astype(complex)


def gate_matrix(name: str, d: int, params: dict | None = None) -> np.ndarray:
    """
    The matrix of one sdim gate (by its canonical name) at prime dimension q.

    One-qudit gates are q x q.  Two-qudit gates are q^2 x q^2 in the basis |a, b> = |a> (x) |b>,
    with a the control (first) qudit: index a * q + b.

    Conventions (sdim's): X|k> = |k + 1>, Z = diag(w^k), H[j, k] = w^(j k) / sqrt(q),
    P = diag(w^(k (k - 1) / 2)) for odd q and diag(i^(k^2)) = diag(1, i) at q = 2, CNOT|a, b> = |a, b + a>,
    CZ = diag(w^(a b)), MUL|k> = |a k>, and each _INV gate is the inverse.

    Args:
        name (str): The canonical gate name (CircuitInstruction.name).
        d (int): The dimension, a prime.
        params (dict, optional): The gate's parameters (MUL's a or scalar).

    Returns:
        np.ndarray: The complex matrix.

    Raises:
        ValueError: For an unknown gate, a MUL scalar that is not invertible mod q, or a matrix above
            MAX_ENTRIES entries.
    """
    _check_size(d ** (4 if name in _TWO_QUDIT else 2), f"the {name} matrix at d = {d}")
    w = np.exp(2j * np.pi / d)
    k = np.arange(d)
    if name == "I":
        return np.eye(d, dtype=complex)
    if name in ("X", "X_INV"):
        shift = 1 if name == "X" else -1
        m = np.zeros((d, d), dtype=complex)
        m[(k + shift) % d, k] = 1
        return m
    if name in ("Z", "Z_INV"):
        return np.diag(w ** (k if name == "Z" else -k)).astype(complex)
    if name in ("H", "H_INV"):
        h = w ** np.outer(k, k) / np.sqrt(d)
        return h if name == "H" else h.conj().T
    if name in ("P", "P_INV"):
        if d == 2:
            p = np.diag([1, 1j])
        else:
            p = np.diag(w ** (k * (k - 1) // 2)).astype(complex)
        return p if name == "P" else p.conj().T
    if name == "MUL":
        a = (params or {}).get("a", (params or {}).get("scalar"))
        if a is None or int(a) % d == 0:
            raise ValueError(f"MUL needs a scalar invertible mod {d}, not {a!r}")
        m = np.zeros((d, d), dtype=complex)
        m[int(a) * k % d, k] = 1
        return m
    if name in ("T", "T_INV"):
        t = t_matrix(d)
        return t if name == "T" else t.conj().T
    a, b = np.divmod(np.arange(d * d), d)
    if name in ("CNOT", "CNOT_INV"):
        m = np.zeros((d * d, d * d), dtype=complex)
        m[a * d + (b + (a if name == "CNOT" else -a)) % d, a * d + b] = 1
        return m
    if name in ("CZ", "CZ_INV"):
        return np.diag(w ** ((a * b if name == "CZ" else -a * b) % d)).astype(complex)
    if name == "SWAP":
        m = np.zeros((d * d, d * d), dtype=complex)
        m[b * d + a, a * d + b] = 1
        return m
    if name in ("CS", "CS_INV"):
        # |a, b> -> |a> P^a |b>.
        phase = p_phases(d)[b] ** a
        return np.diag(phase if name == "CS" else phase.conj())
    if name == "CH":
        # T_Y CZ T_Y^dag with T_Y the T gate about Y = W(1, 1) on the target.
        t_y = np.kron(np.eye(d), _product_rotation("TPP", "Y0", d))
        return t_y @ gate_matrix("CZ", d) @ t_y.conj().T
    raise ValueError(f"the statevector oracle has no matrix for gate {name}")


def weyl(d: int, x: int, z: int) -> np.ndarray:
    """The Weyl operator W(x, z) = w^(x z / 2) X^x Z^z (i^(x z) X^x Z^z at q = 2) on one qudit."""
    phase = 1j ** (x * z % 4) if d == 2 else np.exp(2j * np.pi * (x * z * (d + 1) // 2 % d) / d)
    return phase * pauli_matrix(d, x, z)


def rotation_matrix(d: int, factors, n: int, phases, negated: bool = False) -> np.ndarray:
    """
    sum_j phases[j] Pi_j on n qudits, Pi_j the projector on the eigenspace w^j of the Weyl operator
    s W(u) of the factors (qudit, x, z) (s = -1 when negated).  phases = t_phases(d) gives the T gate
    about the product and p_phases(d) the P gate about it.
    """
    _check_size(d ** (2 * n), f"a rotation matrix of {n} qudits at d = {d}")
    singles = [np.eye(d, dtype=complex) for _ in range(n)]
    for qudit, x, z in factors:
        singles[qudit] = singles[qudit] @ weyl(d, x % d, z % d)
    w = np.ones((1, 1), dtype=complex)
    for single in singles:
        w = np.kron(w, single)
    if negated:
        w = -w
    out = np.zeros_like(w)
    power = np.eye(w.shape[0], dtype=complex)
    powers = []
    for _ in range(d):
        powers.append(power)
        power = power @ w
    omega = np.exp(2j * np.pi / d)
    for j in range(d):
        projector = sum(omega ** (-j * m % d) * powers[m] for m in range(d)) / d
        out += phases[j] * projector
    return out


@functools.lru_cache(maxsize=256)
def _product_rotation(name: str, text: str, d: int) -> np.ndarray:
    """The matrix of TPP, TPP_INV, SPP or SPP_INV about the stored product, on its own qudits in their order."""
    factors, negated = pauli_product(text, d)
    local = [(position, x, z) for position, (_, x, z) in enumerate(factors)]
    phases = t_phases(d) if name.startswith("TPP") else p_phases(d)
    u = rotation_matrix(d, local, len(local), phases, negated)
    u = u if name in ("TPP", "SPP") else u.conj().T
    u.flags.writeable = False
    return u


_FACTOR = re.compile(r"(!?)([XYZ])([0-9]+)(?:\^([+-]?[0-9]+))?")


def pauli_product(text: str, d: int):
    """
    The factors (qudit, x, z) and the sign of a Pauli product as sdim stores it ("X0*Y1^2*Z2",
    "X0*Z0^2" for the label (1, 2) on qudit 0, "!X0*Z1" negated at q = 2).
    """
    labels, order, negations = {}, [], 0
    for part in text.split("*"):
        match = _FACTOR.fullmatch(part)
        if match is None:
            raise ValueError(f"the oracle cannot read the factor {part!r} of {text!r}")
        bang, letter, qudit, power = match.groups()
        negations += bool(bang)
        e = int(power) if power else 1
        x, z = {"X": (e, 0), "Z": (0, e), "Y": (e, e)}[letter]
        qudit = int(qudit)
        if qudit not in labels:
            order.append(qudit)
            labels[qudit] = (0, 0)
        labels[qudit] = ((labels[qudit][0] + x) % d, (labels[qudit][1] + z) % d)
    return [(qudit, *labels[qudit]) for qudit in order], negations % 2 == 1


def pauli_matrix(d: int, x: int, z: int) -> np.ndarray:
    """X^x Z^z at dimension q (Z acts first)."""
    _check_size(d * d, f"a Pauli matrix at d = {d}")
    k = np.arange(d)
    m = np.zeros((d, d), dtype=complex)
    m[(k + x) % d, k] = np.exp(2j * np.pi * (z * k % d) / d)
    return m


class Sim:
    """
    A statevector of n qudits of dimension q, as a tensor of shape (q,) * n (axis i is qudit i).

    Gates are applied as matrices by tensor contraction, and `outcomes` gives the projective Z
    measurement of one qudit.
    """

    def __init__(self, d: int, n: int, psi: np.ndarray | None = None):
        self.d, self.n = d, n
        if psi is None:
            psi = np.zeros((d,) * n, dtype=complex)
            psi[(0,) * n] = 1
        self.psi = psi

    def one(self, u: np.ndarray, q: int) -> None:
        """Applies the d x d matrix u to qudit q."""
        self.psi = np.moveaxis(np.tensordot(u, self.psi, axes=([1], [q])), 0, q)

    def two(self, u: np.ndarray, q1: int, q2: int) -> None:
        """Applies the q^2 x q^2 matrix u to qudits (q1, q2), q1 being the first tensor factor."""
        d = self.d
        t = u.reshape(d, d, d, d)
        self.psi = np.moveaxis(np.tensordot(t, self.psi, axes=([2, 3], [q1, q2])), (0, 1), (q1, q2))

    def many(self, u: np.ndarray, qudits) -> None:
        """Applies the q^k x q^k matrix u to the k qudits, the first of them being the first tensor factor."""
        d, k = self.d, len(qudits)
        t = u.reshape((d,) * (2 * k))
        self.psi = np.moveaxis(np.tensordot(t, self.psi, axes=(list(range(k, 2 * k)), list(qudits))),
                               list(range(k)), list(qudits))

    def pauli(self, q: int, x: int, z: int) -> None:
        """Applies X^x Z^z to qudit q."""
        self.one(pauli_matrix(self.d, x, z), q)

    def probs(self) -> np.ndarray:
        """The Born probabilities of the computational basis, as a tensor of shape (q,) * n."""
        return np.abs(self.psi) ** 2

    def outcomes(self, q: int):
        """
        The Z outcomes of qudit q with probability at least _PRUNE, as (m, probability, projected state).

        The projected state is normalized and keeps qudit q in |m>.
        """
        moved = np.moveaxis(self.psi, q, 0)
        weights = np.sum(np.abs(moved.reshape(self.d, -1)) ** 2, axis=1)
        for m in range(self.d):
            p = float(weights[m])
            if p < _PRUNE:
                continue
            out = np.zeros_like(moved)
            out[m] = moved[m] / np.sqrt(p)
            yield m, p, np.moveaxis(out, 0, q)


def _qudit(index, n: int) -> int:
    if index is None or not -n <= index < n:
        raise ValueError(f"qudit index {index} is outside the circuit's {n} qudits")
    return index + n if index < 0 else index


def _noise_terms(instruction, d: int) -> list:
    """
    The Paulis a noise gate applies, as (probability, [(qudit position, x, z), ...]), zero probabilities left out.

    N1 'd': a uniformly random non-identity X^a Z^b with probability prob.  'f': X^a, a uniform in
    1..q-1, with probability prob.  'p': Z^b likewise.  N2 with prob: a uniformly random non-identity
    two-qudit Pauli; with prob_dist: entry i is the Pauli (x1, z1, x2, z2) at position i of
    itertools.product(range(d), repeat=4).
    """
    params = instruction.params or {}
    _check_size(d ** (2 if instruction.name == "N1" else 4), f"the Pauli list of {instruction.name} at d = {d}")
    if instruction.name == "N1":
        channel = params.get("noise_channel", params.get("channel", "d"))
        p = float(params.get("prob", 0.0))
        if channel == "d":
            paulis = [(x, z) for x in range(d) for z in range(d) if (x, z) != (0, 0)]
        elif channel == "f":
            paulis = [(x, 0) for x in range(1, d)]
        elif channel == "p":
            paulis = [(0, z) for z in range(1, d)]
        else:
            raise ValueError(f"N1 noise_channel {channel!r} is unknown to the oracle")
        terms = [(1.0 - p, [])] + [(p / len(paulis), [(0, x, z)]) for x, z in paulis]
    else:
        distribution = params.get("prob_dist")
        everything = list(itertools.product(range(d), repeat=4))
        if distribution is None:
            p = float(params.get("prob", 0.0))
            probabilities = [1.0 - p] + [p / (d ** 4 - 1)] * (d ** 4 - 1)
        else:
            probabilities = [float(v) for v in np.asarray(distribution, dtype=float).reshape(-1)]
            if len(probabilities) != d ** 4:
                raise ValueError(f"N2 prob_dist has {len(probabilities)} entries, not {d ** 4}")
            total = sum(probabilities)
            probabilities = [v / total for v in probabilities]
        terms = [(pr, [(0, x1, z1), (1, x2, z2)]) for pr, (x1, z1, x2, z2) in zip(probabilities, everything)]
    return [(pr, paulis) for pr, paulis in terms if pr > 0.0]


def _steps(circuit, faults, with_noise: bool) -> list:
    """
    The circuit as a list of steps for the branch explorer, with the faults inserted.

    A step is ("U1", q, u), ("U2", q1, q2, u), ("UK", qudits, u), ("M", q), ("MX", q), ("RESET", q),
    ("FEEDBACK", q, record, x, z) or ("NOISE", qudits, terms).  Gates that do not act on the state are
    left out.
    """
    d, n = circuit.dimension, circuit.num_qudits
    by_location = {}
    for fault in faults:
        after, qudit, x, z = fault
        if not -1 <= after < len(circuit.operations):
            raise ValueError(f"fault {fault} is placed after instruction {after}, but the circuit has "
                             f"{len(circuit.operations)}")
        by_location.setdefault(after, []).append((_qudit(qudit, n), int(x) % d, int(z) % d))
    steps = []

    def add_faults(location):
        for q, x, z in by_location.get(location, ()):
            if x or z:
                steps.append(("U1", q, pauli_matrix(d, x, z)))

    add_faults(-1)
    records = 0
    for i, instruction in enumerate(circuit.operations):
        name = instruction.name
        if name in _PAULI_PRODUCT:
            factors, _ = pauli_product(instruction.params["pauli"], d)
            qudits = [_qudit(qudit, n) for qudit, _, _ in factors]
            steps.append(("UK", qudits, _product_rotation(name, instruction.params["pauli"], d)))
        elif name == "CCZ":
            qudits = [_qudit(qudit, n) for qudit in instruction.params["qudits"]]
            a, rest = np.divmod(np.arange(d ** 3), d * d)
            b, c = np.divmod(rest, d)
            steps.append(("UK", qudits, np.diag(np.exp(2j * np.pi * (a * b * c % d) / d))))
        elif name == "FEEDBACK":
            k = int(instruction.params["rec"])
            if not -records <= k < records:
                raise ValueError(f"FEEDBACK at instruction {i} refers to rec[{k}] with {records} records before it")
            x, z = _FEEDBACK[instruction.params["pauli"]]
            steps.append(("FEEDBACK", _qudit(instruction.qudit_index, n), k + records if k < 0 else k, x % d, z % d))
        elif name in _ONE_QUDIT:
            if name != "I":
                steps.append(("U1", _qudit(instruction.qudit_index, n), gate_matrix(name, d, instruction.params)))
        elif name in _TWO_QUDIT:
            q1, q2 = _qudit(instruction.qudit_index, n), _qudit(instruction.target_index, n)
            if q1 == q2:
                raise ValueError(f"{name} at instruction {i} acts on qudit {q1} twice")
            steps.append(("U2", q1, q2, gate_matrix(name, d)))
        elif name == "M":
            steps.append(("M", _qudit(instruction.qudit_index, n)))
            records += 1
        elif name == "M_X":
            steps.append(("MX", _qudit(instruction.qudit_index, n)))
            records += 1
        elif name == "RESET":
            steps.append(("RESET", _qudit(instruction.qudit_index, n)))
        elif name in ("N1", "N2"):
            if with_noise:
                qudits = [_qudit(instruction.qudit_index, n)]
                if name == "N2":
                    qudits.append(_qudit(instruction.target_index, n))
                    if qudits[0] == qudits[1]:
                        raise ValueError(f"N2 at instruction {i} acts on qudit {qudits[0]} twice")
                steps.append(("NOISE", qudits, _noise_terms(instruction, d)))
        elif name not in _NO_STATE:
            raise ValueError(f"the statevector oracle does not know gate {name}")
        add_faults(i)
    return steps


def branches(circuit, faults=(), with_noise: bool = True, max_branches: int = 200_000):
    """
    Runs the circuit on |0...0> and yields every leaf of its branch tree.

    Args:
        circuit (sdim.Circuit): The circuit, at a prime dimension.
        faults (iterable of Fault or (after, qudit, x, z)): Forced Pauli faults (see `Fault`).
        with_noise (bool): Enumerate the N1 / N2 gates (True), or leave them out, as sdim's
            noiseless reference shot does (False).  Defaults to True.
        max_branches (int): Refuse circuits with more leaves than this.  Defaults to 200000.  The
            noise gates alone are checked before anything runs; measurement branches are counted
            as they happen.

    Yields:
        tuple: (probability, record, state) for each leaf: the probability of the branch, the
            tuple of its M and M_X outcomes in circuit order (RESET adds none), and the final
            statevector as a tensor of shape (q,) * n.

    Raises:
        ValueError: If the state or a two-qudit gate matrix has more than MAX_ENTRIES entries, q is
            not prime, the tree has more than max_branches leaves, a fault or gate is invalid, or
            the circuit holds a gate the oracle does not know.
    """
    d, n = circuit.dimension, circuit.num_qudits
    _check_size(d ** n, f"the state of {n} qudits at d = {d}")
    if any(op.name in _TWO_QUDIT for op in circuit.operations):
        _check_size(d ** 4, f"a two-qudit gate matrix at d = {d}")
    if not _is_prime(d):
        raise ValueError(f"the statevector oracle needs a prime dimension, not {d}")
    steps = _steps(circuit, faults, with_noise)
    # Every noise term of positive probability makes at least one leaf (some outcome of each later
    # measurement has probability at least 1/q), so this product is a lower bound on the leaves.
    # Refuse up front when it is already too many; measurement branching is counted as it happens.
    noise_terms = 1
    for step in steps:
        if step[0] == "NOISE":
            noise_terms *= len(step[2])
            if noise_terms > max_branches:
                raise ValueError(f"the circuit has more than {max_branches} branches; it is too large for the "
                                 "statevector oracle (raise max_branches, or use fewer measurements and noise gates)")
    h, h_inv = gate_matrix("H", d), gate_matrix("H_INV", d)
    stack = [(0, 1.0, (), Sim(d, n).psi)]
    leaves = 0
    while stack:
        position, weight, record, psi = stack.pop()
        sim = Sim(d, n, psi)
        while position < len(steps):
            step = steps[position]
            position += 1
            kind = step[0]
            if kind == "U1":
                sim.one(step[2], step[1])
                continue
            if kind == "U2":
                sim.two(step[3], step[1], step[2])
                continue
            if kind == "UK":
                sim.many(step[2], step[1])
                continue
            if kind == "FEEDBACK":
                m = record[step[2]]
                if m:
                    sim.one(weyl(d, step[3] * m % d, step[4] * m % d), step[1])
                continue
            children = []
            if kind == "NOISE":
                for probability, paulis in step[2]:
                    child = Sim(d, n, sim.psi)
                    for which, x, z in paulis:
                        if x or z:
                            child.pauli(step[1][which], x, z)
                    children.append((weight * probability, record, child.psi))
            else:
                q = step[1]
                if kind == "MX":
                    sim.one(h_inv, q)
                for m, probability, state in sim.outcomes(q):
                    child = Sim(d, n, state)
                    if kind == "MX":
                        child.one(h, q)
                    if kind == "RESET" and m:
                        child.psi = np.roll(child.psi, -m, axis=q)
                    children.append((weight * probability, record if kind == "RESET" else record + (m,), child.psi))
            for child in reversed(children[1:]):
                stack.append((position,) + child)
            weight, record, psi = children[0]
            sim = Sim(d, n, psi)
        leaves += 1
        if leaves > max_branches:
            raise ValueError(f"the circuit has more than {max_branches} branches; it is too large for the "
                             "statevector oracle (raise max_branches, or use fewer measurements and noise gates)")
        yield weight, record, sim.psi


def record_law(circuit, faults=(), with_noise: bool = True, max_branches: int = 200_000) -> dict:
    """
    The exact law of the measurement record: the M and M_X outcomes in circuit order.

    Args:
        circuit, faults, with_noise, max_branches: As for `branches`.

    Returns:
        dict: {record tuple: probability}, with every record of probability above 1e-12 (and the
            probabilities summing to 1 up to rounding).
    """
    law = {}
    for weight, record, _ in branches(circuit, faults, with_noise, max_branches):
        law[record] = law.get(record, 0.0) + weight
    return law


def reference_record(circuit) -> tuple:
    """
    The noiseless record the oracle measures detectors against: without noise gates or faults, the
    most likely record, the lexicographically smallest one among equally likely records.
    """
    law = record_law(circuit, with_noise=False)
    best = max(law.values())
    return min(record for record, p in law.items() if p >= best - 1e-9)


_RECORD_REFERENCE = re.compile(r"\brec\s*\[\s*([+-]?)\s*(\d+)\s*\]")
_REC_INDEXING = re.compile(r"\brec\s*\[")


def detectors(circuit) -> tuple:
    """
    The detectors and observables of a circuit, with their record references resolved.

    Records are the M and M_X outcomes, numbered from 0 in circuit order (RESET makes none).  In
    the expression of a DETECTOR or LOGICAL_OBSERVABLE with n records before it, rec[k] for k >= 0
    is record k and rec[-k] is record n - k; -n <= k < n is required, as in sdim.

    Returns:
        tuple: (detector functions, observable functions), each a list in circuit order of
            functions that map the full record (a sequence of ints) to the value mod q.

    Raises:
        ValueError: If an expression indexes rec with something other than an integer literal, or
            refers to a record that does not exist before it.
    """
    d = circuit.dimension
    seen = 0
    found = {"DETECTOR": [], "LOGICAL_OBSERVABLE": []}
    for instruction in circuit.operations:
        name = instruction.name
        if name in ("M", "M_X"):
            seen += 1
        elif name in found:
            source = str((instruction.params or {}).get("expr", "0"))
            for match in _REC_INDEXING.finditer(source):
                if not _RECORD_REFERENCE.match(source, match.start()):
                    raise ValueError(f"{name} {len(found[name])} indexes rec with a non-literal: {source!r}")

            def absolute(match, available=seen, label=f"{name} {len(found[name])}"):
                k = int(match.group(1) + match.group(2))
                if not -available <= k < available:
                    raise ValueError(f"{label} refers to rec[{k}] with {available} records before it")
                return f"rec[{k + available if k < 0 else k}]"

            resolved = _RECORD_REFERENCE.sub(absolute, source)
            function = eval("lambda rec: (" + resolved + ")", {})
            found[name].append(lambda record, f=function: int(f(record)) % d)
    return found["DETECTOR"], found["LOGICAL_OBSERVABLE"]


def detector_law(circuit, faults=(), with_noise: bool = True, reference=None,
                 max_branches: int = 200_000) -> np.ndarray:
    """
    The exact joint law of the detectors and observables, with the given forced faults.

    sdim evaluates each DETECTOR and LOGICAL_OBSERVABLE expression on the shifts of the records
    from the noiseless reference shot, (record - reference) mod q, and takes the result mod q.  The
    oracle does the same, against `reference_record(circuit)` unless a reference is given.  For
    expressions that are linear in the records and deterministic without noise (the ones sdim.dem
    accepts), every noiseless record gives the same law.

    Args:
        circuit (sdim.Circuit): The circuit.
        faults (iterable of Fault): Forced Pauli faults (see `Fault`).
        with_noise (bool): Enumerate N1 / N2 noise exactly (True) or leave it out. Defaults to True.
        reference (tuple, "zero" or None): The record the shifts are taken from.  None for
            `reference_record(circuit)`, "zero" for the raw outcomes.
        max_branches (int): As for `branches`.

    Returns:
        np.ndarray: Probabilities of shape (q,) * (num_detectors + num_observables), indexed by the
            detector values in circuit order, then the observable values in circuit order.

    Raises:
        ValueError: As `branches` and `detectors` do.
    """
    d = circuit.dimension
    dets, obs = detectors(circuit)
    functions = dets + obs
    law = record_law(circuit, faults, with_noise, max_branches)
    if reference is None:
        reference = reference_record(circuit)
    elif isinstance(reference, str) and reference == "zero":
        reference = (0,) * len(next(iter(law)))
    out = np.zeros((d,) * len(functions))
    for record, p in law.items():
        shift = [(v - r) % d for v, r in zip(record, reference)]
        out[tuple(f(shift) for f in functions)] += p
    return out


def flat_on_coset(law: np.ndarray, d: int, tol: float = 1e-9) -> tuple:
    """
    Tests whether a law over Z_q^m is uniform on a coset offset + S of a subgroup S.

    Args:
        law (np.ndarray): Probabilities of shape (q,) * m.
        d (int): The dimension, a prime.
        tol (float): Entries at most tol count as zero, and the non-zero entries must agree to 100 * tol.

    Returns:
        tuple: (True, offset, basis) when the law is uniform on a coset, where offset is the
            lexicographically smallest point of the support and basis is a list of vectors of S in
            reduced row echelon form over F_q (empty when the law is a point mass); otherwise
            (False, None, None).
    """
    support = [tuple(int(v) for v in point) for point in np.argwhere(law > tol)]
    if not support:
        return False, None, None
    values = np.array([law[point] for point in support])
    if values.max() - values.min() > 100 * tol:
        return False, None, None
    offset = support[0]
    rows = [[(a - b) % d for a, b in zip(point, offset)] for point in support[1:]]
    basis = _row_reduce(rows, d, len(offset))
    # The support lies in offset + span(basis), which has q^rank points, so they are equal when the sizes agree.
    if d ** len(basis) != len(support):
        return False, None, None
    return True, offset, [tuple(row) for row in basis]


def _row_reduce(rows: list, d: int, width: int) -> list:
    """Reduced row echelon form over F_q (q prime) of the rows, without zero rows."""
    rows = [list(r) for r in rows]
    basis = []
    pivot_row = 0
    for column in range(width):
        pivot = next((i for i in range(pivot_row, len(rows)) if rows[i][column] % d), None)
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        inverse = pow(rows[pivot_row][column], -1, d)
        rows[pivot_row] = [v * inverse % d for v in rows[pivot_row]]
        for i in range(len(rows)):
            if i != pivot_row and rows[i][column] % d:
                factor = rows[i][column]
                rows[i] = [(a - factor * b) % d for a, b in zip(rows[i], rows[pivot_row])]
        pivot_row += 1
    basis = rows[:pivot_row]
    return basis

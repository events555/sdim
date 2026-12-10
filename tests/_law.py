"""
Exact joint laws of detectors and observables, for tests.

This is a helper module, not a test file. It computes the probability of every
outcome vector in Z_d^(num_detectors + num_observables) of a small model in
two independent ways.

1. `dem_law` reads a `sdim.dem.DetectorErrorModel`. Each mechanism is turned
   into a list of (probability, shift) alternatives by `mechanism_alternatives`
   and the lists are convolved.
2. `circuit_law` reads a `sdim.Circuit` and does not import `sdim.dem`. Each
   noise gate is turned into a list of (probability, Pauli exponents)
   alternatives by `channel_alternatives`. Every Pauli is pushed through the
   rest of the circuit by `propagate_fault`, a small pure Python frame
   propagator that follows the frame rules of `sdim.program._frame_ops`, and
   the per-gate lists are convolved.

Both end in `law_from_alternatives`, which convolves independent
distributions on Z_d^n. Nothing here draws a sample.

A law is a dense float64 array of shape `(d,) * n`, with n = num_detectors +
num_observables. Axis k < num_detectors is detector k and axis
num_detectors + k is observable k, the target numbering of
`sdim.dem.ErrorMechanism`. `law[v]` is the probability of outcome vector v.
With n = 0 the law is the 0-dimensional array 1.0.

The other helpers compare laws: `total_variation`, `marginal`, and
`chi_square_test` for sampled detector and observable arrays.

## Scope: small d and small circuits only

This is a test tool for small d. It enumerates on purpose: every outcome in
Z_d^n, every element of a mechanism's subgroup, every Pauli of a channel, and
every fault through the rest of its circuit. That is what makes it an
independent check, and it is why tests at large q do not use the oracle.
They use checks that do not
enumerate: fixed-seed agreement between two implementations, exact laws of
single mechanisms, and conservation checks.

Everything too large is refused with a ValueError before memory is allocated
or a loop is entered. Every limit is checked from counts and arithmetic on d.
The limits are as follows:

    MAX_OUTCOMES = 4096            d**n, the size of a law. This allows
                                   n <= 12 at d = 2, 7 at d = 3, 5 at d = 5.
                                   Argument: max_outcomes.
    MAX_ALTERNATIVES = 65536       alternatives of one mechanism (d**rank) or
                                   Paulis of one channel. This allows N1 'd'
                                   up to d = 256, N1 'f' and 'p' up to
                                   d = 65537, and N2 with prob up to d = 16.
    MAX_PROPAGATION_STEPS = 10**7  gate steps of fault propagation in
                                   circuit_law and circuit_fault_table.
                                   Argument: max_steps.
    MAX_CONVOLUTION_WORK = 10**8   array entries touched by the convolutions,
                                   and steps spent listing mechanism
                                   alternatives. Argument: max_work.

Cost, with d the dimension, n the number of targets, M the number of
mechanisms or noise gates, A_m the alternatives of mechanism or gate m
(d**rank, or the Paulis of the channel), s_m <= min(A_m, d**n) its distinct
shifts, G the number of operations and R the non-zeros of the detector rows:

    dem_law      time   sum_m A_m * (n + 1)  +  sum_m s_m * d**n
                 memory d**n  +  max_m A_m * n
    circuit_law  time   G + R  +  sum_m A_m * (G_after_m + R + 16)  +  sum_m s_m * d**n
                 memory d**n  +  max_m A_m * n  +  G + R
    circuit_fault_table: the first two time terms of circuit_law, and
                 memory n * sum_m A_m  +  G + R

`G_after_m` is the number of operations after noise gate m, so the middle
term of circuit_law is quadratic in the circuit length. It is the quantity
`max_steps` bounds. The determinism check adds (qudits + measurements +
resets) faults to that term. Nothing depends on d except through d**n and
A_m. At the default limits a call takes a few seconds at most (a chain of
3000 N1 gates, 9 million steps, takes 0.4 s), and a fault table has at most
625000 entries.

## Table mechanisms

A table mechanism of a DEM and a noise gate with `pauli_probs` both list
their alternatives directly, one per row or entry, so their cost is the
number of listed entries. The places that read them carry a comment that
starts with "Table support": one in each function that lists alternatives,
plus the counts in `alternative_count` and `dem_law`.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np

# Largest number of outcomes d**n a law may have by default. One convolution
# costs at most d**n array rolls of d**n entries each.
MAX_OUTCOMES = 4096

# Largest number of alternatives one mechanism or one noise gate may have.
MAX_ALTERNATIVES = 1 << 16

# Largest number of gate steps circuit_law and circuit_fault_table may spend on
# propagation. Each fault walks the rest of the circuit, so the cost is the sum
# over noise gates of (alternatives x operations after the gate).
MAX_PROPAGATION_STEPS = 10 ** 7

# Steps charged to every fault on top of the operations it walks, for building
# its table entry. It bounds the number of faults by max_steps / 16.
_FAULT_OVERHEAD = 16

# Largest number of array entries law_from_alternatives may touch. One
# distribution costs (distinct shifts x d**n) entries.
MAX_CONVOLUTION_WORK = 10 ** 8

# The total of a complete list of alternatives may miss 1 by this much.
_TOTAL_TOLERANCE = 1e-9


# --------------------------------------------------------------------------
# Convolution

def _check_size(dimension: int, num_targets: int, max_outcomes: int) -> None:
    """
    Refuses laws that are too large to enumerate.

    Args:
        dimension (int): Qudit dimension d.
        num_targets (int): Number of detectors plus observables, n.
        max_outcomes (int): Largest allowed d**n.

    Raises:
        ValueError: If d < 2, n < 0 or d**n > max_outcomes.
    """
    if dimension < 2:
        raise ValueError(f"The dimension must be at least 2, not {dimension}.")
    if num_targets < 0:
        raise ValueError(f"The number of targets must not be negative, not {num_targets}.")
    if dimension ** num_targets > max_outcomes:
        raise ValueError(
            f"A law over {num_targets} targets at d = {dimension} has {dimension}**{num_targets} outcomes, "
            f"above the limit of {max_outcomes}. Use a smaller model or pass a larger max_outcomes."
        )


def _grouped(alternatives, dimension: int, num_targets: int) -> dict:
    """
    Adds up the probabilities of alternatives with the same shift.

    Args:
        alternatives: Iterable of (probability, shift) pairs. A shift is a
            sequence of num_targets integers, read mod d.
        dimension (int): Qudit dimension d.
        num_targets (int): Length of every shift.

    Returns:
        dict[tuple[int, ...], float]: Probability of each distinct shift,
            summed with math.fsum. Shifts of probability zero are dropped.

    Raises:
        ValueError: If a shift has the wrong length, a probability is
            negative or NaN, or the probabilities do not sum to 1.
    """
    parts = {}
    for probability, shift in alternatives:
        probability = float(probability)
        if not probability >= 0.0:
            raise ValueError(f"An alternative has probability {probability}, which is not a probability.")
        shift = tuple(int(v) % dimension for v in shift)
        if len(shift) != num_targets:
            raise ValueError(f"The shift {shift} has {len(shift)} entries instead of {num_targets}.")
        parts.setdefault(shift, []).append(probability)
    grouped = {shift: math.fsum(values) for shift, values in parts.items()}
    total = math.fsum(grouped.values())
    if abs(total - 1.0) > _TOTAL_TOLERANCE:
        raise ValueError(f"The alternatives of one distribution sum to {total!r} instead of 1.")
    return {shift: p for shift, p in grouped.items() if p > 0.0}


def law_from_alternatives(dimension: int, num_targets: int, distributions,
                          max_outcomes: int = MAX_OUTCOMES, max_work: int = MAX_CONVOLUTION_WORK) -> np.ndarray:
    """
    The law of a sum of independent random shifts in Z_d^n.

    Each distribution is a complete list of alternatives: exactly one of them
    happens, and the outcome vector moves by its shift. The distributions are
    independent, and the outcome is the sum mod d of the chosen shifts, so
    the law is the convolution of the distributions on the group Z_d^n.

    Args:
        dimension (int): Qudit dimension d.
        num_targets (int): Number of targets n.
        distributions: Iterable of lists of (probability, shift) pairs. Each
            list sums to 1, so the alternative "nothing happens" must be
            listed with a zero shift.
        max_outcomes (int): Largest allowed d**n.
        max_work (int): Largest number of array entries the convolutions may
            touch in total. A distribution with s distinct shifts costs
            s * d**n.

    Returns:
        np.ndarray: float64 array of shape (d,) * n that sums to 1.

    Raises:
        ValueError: If d**n > max_outcomes, the convolutions would touch more
            than max_work entries, or a distribution is not a probability
            distribution over shifts of length n.
    """
    dimension = int(dimension)
    num_targets = int(num_targets)
    _check_size(dimension, num_targets, max_outcomes)
    law = np.zeros((dimension,) * num_targets, dtype=np.float64)
    law[(0,) * num_targets] = 1.0
    axes = tuple(range(num_targets))
    work = 0
    for index, alternatives in enumerate(distributions):
        grouped = _grouped(alternatives, dimension, num_targets)
        if num_targets == 0:
            continue
        work += len(grouped) * law.size
        if work > max_work:
            raise ValueError(
                f"Convolving distribution {index} would bring the work to {work} array entries, above the "
                f"limit of {max_work}. The oracle is meant for small models. Pass a larger max_work to go on."
            )
        # np.roll by s moves the mass at v to v + s mod d.
        law = sum(p * np.roll(law, shift, axis=axes) for shift, p in grouped.items())
    return law


# --------------------------------------------------------------------------
# The law of a detector error model

def mechanism_alternatives(mechanism, dimension: int, num_targets: int) -> list:
    """
    The complete outcome distribution of one DEM mechanism.

    A subgroup mechanism with probability pi and generators g_1, ..., g_k
    does nothing with probability 1 - pi. With probability pi it adds
    a_1 g_1 + ... + a_k g_k mod d with each a_j uniform on Z_d, zero
    included, so each of the d**k coefficient tuples has probability
    pi / d**k.

    A table mechanism does nothing with probability 1 - pi too. Row
    (c_1, ..., c_k) of its table adds c_1 g_1 + ... + c_k g_k mod d with the
    probability of that row.

    Args:
        mechanism: A `sdim.dem.ErrorMechanism`. Its `probability`,
            `generators` (sparse dicts {target: coefficient}) and `table`
            (None, or an object with `num_coords`, `coefficients` and
            `probabilities`) are read.
        dimension (int): Qudit dimension d.
        num_targets (int): Number of detectors plus observables.

    Returns:
        list[tuple[float, tuple[int, ...]]]: (probability, shift) pairs that
            sum to 1. The first entry is the alternative "does not fire".

    Raises:
        ValueError: If the probability is outside [0, 1], a generator names a
            target outside 0 .. num_targets - 1, the mechanism has more
            than MAX_ALTERNATIVES alternatives, or a table does not have
            one coordinate per generator and rows of residues mod d.
    """
    pi = float(mechanism.probability)
    if not 0.0 <= pi <= 1.0:
        raise ValueError(f"The mechanism {mechanism.source!r} has probability {pi}, outside [0, 1].")
    generators = []
    for generator in mechanism.generators:
        dense = [0] * num_targets
        for target, coefficient in generator.items():
            if not 0 <= int(target) < num_targets:
                raise ValueError(f"The mechanism {mechanism.source!r} names target {target}, "
                                 f"but the model has {num_targets} targets.")
            dense[int(target)] = int(coefficient) % dimension
        generators.append(dense)

    zero = (0,) * num_targets
    alternatives = [(1.0 - pi, zero)]

    # Table support. A mechanism with a table fires with the table's total
    # probability and applies sum_j c_j g_j for the row (c_1, ..., c_k) with
    # that row's probability. The generators are positional, one per
    # coordinate. The non-firing entry above stays 1 - mechanism.probability,
    # so the sum check in law_from_alternatives catches a probability that
    # disagrees with the total of the rows.
    table = getattr(mechanism, "table", None)
    if table is not None:
        if len(generators) != int(table.num_coords):
            raise ValueError(f"The mechanism {mechanism.source!r} has {len(generators)} generators, but its table "
                             f"has {table.num_coords} coordinates.")
        rows = np.asarray(table.coefficients).tolist()
        probabilities = np.asarray(table.probabilities, dtype=np.float64).tolist()
        if len(rows) != len(probabilities):
            raise ValueError(f"The table of the mechanism {mechanism.source!r} has {len(rows)} rows and "
                             f"{len(probabilities)} probabilities.")
        if len(rows) > MAX_ALTERNATIVES:
            raise ValueError(f"The mechanism {mechanism.source!r} has {len(rows)} alternatives, "
                             f"above the limit of {MAX_ALTERNATIVES}.")
        for probability, row in zip(probabilities, rows):
            if len(row) != len(generators) or not all(0 <= int(c) < dimension for c in row):
                raise ValueError(f"The table of the mechanism {mechanism.source!r} has the row {row}, which is "
                                 f"not {len(generators)} residues mod {dimension}.")
            alternatives.append((probability, _combination(row, generators, dimension, num_targets)))
        return alternatives
    count = dimension ** len(generators)
    if count > MAX_ALTERNATIVES:
        raise ValueError(f"The mechanism {mechanism.source!r} has {dimension}**{len(generators)} alternatives, "
                         f"above the limit of {MAX_ALTERNATIVES}.")
    for coefficients in itertools.product(range(dimension), repeat=len(generators)):
        alternatives.append((pi / count, _combination(coefficients, generators, dimension, num_targets)))
    return alternatives


def _combination(coefficients, generators, dimension: int, num_targets: int) -> tuple:
    """
    The shift sum_j coefficients[j] * generators[j] mod d.

    Args:
        coefficients: One integer per generator.
        generators: Dense generators, each a list of num_targets integers.
        dimension (int): Qudit dimension d.
        num_targets (int): Length of each generator.

    Returns:
        tuple[int, ...]: The combined shift, reduced mod d.
    """
    return tuple(sum(c * g[t] for c, g in zip(coefficients, generators)) % dimension for t in range(num_targets))


def dem_law(dem, max_outcomes: int = MAX_OUTCOMES, max_work: int = MAX_CONVOLUTION_WORK) -> np.ndarray:
    """
    The exact law of a detector error model, by enumeration.

    The mechanisms are independent, so the law is the convolution of their
    outcome distributions. The DEM sampler is not used.

    Args:
        dem: A `sdim.dem.DetectorErrorModel`. Its `dimension`,
            `num_detectors`, `num_observables` and `mechanisms` are read.
        max_outcomes (int): Largest allowed number of outcomes
            d**(num_detectors + num_observables).
        max_work (int): Largest total work. Listing the alternatives of a
            rank k mechanism costs d**k * (n + 1) (rows * (n + 1) for a
            table mechanism), and convolving them costs
            (distinct shifts) * d**n.

    Returns:
        np.ndarray: The law, of shape (d,) * (num_detectors + num_observables).

    Raises:
        ValueError: If the law would have more than max_outcomes outcomes,
            the work would exceed max_work, or a mechanism is not valid (see
            `mechanism_alternatives`).
    """
    dimension = int(dem.dimension)
    num_targets = int(dem.num_detectors) + int(dem.num_observables)
    _check_size(dimension, num_targets, max_outcomes)
    # The cost of listing every alternative is known from the ranks alone, so it is checked first.
    # Table support: a table mechanism lists one alternative per row.
    listing = sum(dimension ** len(mechanism.generators) if getattr(mechanism, "table", None) is None
                  else len(mechanism.table.probabilities) for mechanism in dem.mechanisms) * (num_targets + 1)
    if listing > max_work:
        raise ValueError(
            f"Listing the alternatives of the {len(dem.mechanisms)} mechanisms costs {listing} steps, above the "
            f"limit of {max_work}. The oracle is meant for small models. Pass a larger max_work to go on."
        )
    return law_from_alternatives(
        dimension, num_targets,
        (mechanism_alternatives(mechanism, dimension, num_targets) for mechanism in dem.mechanisms),
        max_outcomes, max_work,
    )


# --------------------------------------------------------------------------
# The law of a circuit

# Canonical gate names with no effect on a Pauli frame.
_FRAME_NO_OPS = frozenset(["I", "X", "X_INV", "Z", "Z_INV", "TICK", "N1", "N2", "DETECTOR", "LOGICAL_OBSERVABLE"])

_TWO_QUDIT_GATES = frozenset(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "N2"])

_RECORD_INDEXING = re.compile(r"\brec\s*\[")
_RECORD_REFERENCE = re.compile(r"\brec\s*\[\s*([+-]?\s*\d+)\s*\]")


@dataclass
class _Op:
    """
    One circuit operation, as the propagator reads it.

    Attributes:
        name (str): Canonical gate name.
        a (int): First qudit, or -1.
        b (int): Second qudit, or -1.
        scalar (int): The multiplier of MUL mod d, else 0.
        records_before (int): Number of M and M_X records made before this operation.
    """
    name: str
    a: int
    b: int
    scalar: int
    records_before: int


@dataclass
class _Walk:
    """
    A circuit prepared for fault propagation.

    Attributes:
        dimension (int): Qudit dimension d.
        num_qudits (int): Number of qudits.
        ops (list[_Op]): The operations in circuit order.
        rows (list[dict[int, int]]): One sparse row {record: coefficient} per
            detector, followed by one per observable.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of observables.
    """
    dimension: int
    num_qudits: int
    ops: list
    rows: list
    num_detectors: int
    num_observables: int


def _qudit(index, num_qudits: int, name: str) -> int:
    """
    A qudit index with negative values counted from the end.

    Args:
        index: The index stored on the instruction.
        num_qudits (int): Number of qudits of the circuit.
        name (str): Gate name, for the error message.

    Returns:
        int: The index in 0 .. num_qudits - 1.

    Raises:
        ValueError: If the index is missing or out of range.
    """
    if index is None or not -num_qudits <= index < num_qudits:
        raise ValueError(f"{name} acts on qudit {index}, but the circuit has {num_qudits} qudits.")
    return int(index) % num_qudits


class _SparseRecords:
    """
    The record shifts a detector expression reads, stored sparsely.

    It stands for a list of `num_records` shifts that are zero except on a
    few records, and supports `rec[k]` with Python's index rules. Evaluating
    an expression on it costs time in the number of references, whatever the
    number of records.
    """

    def __init__(self, num_records: int, values: dict):
        """
        Args:
            num_records (int): Number of records before the detector.
            values (dict[int, int]): Shift of each non-zero record, by absolute index.
        """
        self.num_records = num_records
        self.values = values

    def __getitem__(self, k):
        """
        Args:
            k (int): Record index, negative values count from the end.

        Returns:
            int: The shift of that record.

        Raises:
            IndexError: If the record does not exist.
            TypeError: If k is not an integer.
        """
        if not isinstance(k, int):
            raise TypeError("rec indices must be integers")
        if not -self.num_records <= k < self.num_records:
            raise IndexError(k)
        return self.values.get(k % self.num_records, 0)


def _expression_row(source: str, num_records: int, dimension: int, name: str) -> dict:
    """
    The coefficients of a linear detector expression.

    The frame simulator evaluates a detector expression on the shifts of the
    measurement records, with `rec` indexed like a Python list of the records
    made so far, and reduces the value mod d. This function evaluates the
    expression the same way on the unit vector of each record it references
    and checks that it is linear with no constant term on a few more inputs.
    The cost is quadratic in the number of references and does not depend on
    the number of records.

    Args:
        source (str): The expression, for example "rec[-1] - rec[-2]".
        num_records (int): Number of M and M_X records before the detector.
        dimension (int): Qudit dimension d.
        name (str): Name of the detector, for error messages.

    Returns:
        dict[int, int]: Non-zero coefficient mod d of each record.

    Raises:
        ValueError: If the expression indexes rec with something other than an
            integer literal, refers to a record that does not exist, is not
            valid Python, cannot be evaluated (an unknown name, a value that
            is not an integer), has a constant term, or fails a linearity
            check.
    """
    referenced = []
    for match in _RECORD_INDEXING.finditer(source):
        reference = _RECORD_REFERENCE.match(source, match.start())
        if not reference:
            raise ValueError(f"{name} indexes rec with something other than an integer: {source!r}.")
        k = int(reference.group(1).replace(" ", "") or "0")
        if not -num_records <= k < num_records:
            raise ValueError(f"{name} refers to a record that does not exist: {source!r} "
                             f"with {num_records} records before it.")
        if k % num_records not in referenced:
            referenced.append(k % num_records)
    try:
        function = eval("lambda rec: (" + source + ")", {"__builtins__": {}})
    except SyntaxError as error:
        raise ValueError(f"{name} has an expression that is not valid Python: {source!r} ({error.msg}).") from None

    def value(values):
        try:
            return int(function(_SparseRecords(num_records, values))) % dimension
        except Exception as error:
            raise ValueError(f"{name} has an expression the oracle cannot evaluate: {source!r} "
                             f"({type(error).__name__}: {error}).") from None

    if value({}) != 0:
        raise ValueError(f"{name} has a constant term: {source!r}. The oracle needs a linear expression.")
    row = {}
    for r in referenced:
        coefficient = value({r: 1})
        if coefficient:
            row[r] = coefficient
    # Linearity checks on inputs that are not unit vectors.
    checks = [{r: 1 for r in referenced},
              {r: (3 * j + 2) % dimension for j, r in enumerate(referenced)},
              {r: (j * j + 1) % dimension for j, r in enumerate(referenced)}]
    for values in checks:
        if value(values) != sum(c * values[r] for r, c in row.items()) % dimension:
            raise ValueError(f"{name} is not linear in its records: {source!r}.")
    return row


def _walk(circuit) -> _Walk:
    """
    Prepares a circuit for fault propagation.

    Args:
        circuit: A `sdim.Circuit`.

    Returns:
        _Walk: The operations with resolved qudits and the record
            coefficients of every detector and observable.

    Raises:
        ValueError: If a gate is not known to the propagator, a qudit index is
            out of range, or a detector expression is not usable (see
            `_expression_row`).
    """
    dimension = int(circuit.dimension)
    num_qudits = int(circuit.num_qudits)
    ops = []
    detector_rows = []
    observable_rows = []
    records = 0
    for instruction in circuit.operations:
        name = instruction.name
        a = b = -1
        scalar = 0
        if name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            rows = detector_rows if name == "DETECTOR" else observable_rows
            rows.append(_expression_row(str(instruction.params["expr"]), records, dimension, f"{name} {len(rows)}"))
        elif name not in ("I", "TICK"):
            a = _qudit(instruction.qudit_index, num_qudits, name)
            if name in _TWO_QUDIT_GATES:
                b = _qudit(instruction.target_index, num_qudits, name)
            if name == "MUL":
                scalar = int(instruction.params.get("a", instruction.params.get("scalar"))) % dimension
                if math.gcd(scalar, dimension) != 1:
                    raise ValueError(f"MUL scalar {scalar} is not coprime with the dimension {dimension}.")
            elif name not in _FRAME_NO_OPS and name not in _FRAME_RULES:
                raise ValueError(f"The oracle does not know the gate {name}.")
        ops.append(_Op(name, a, b, scalar, records))
        if name in ("M", "M_X"):
            records += 1
    return _Walk(dimension, num_qudits, ops, detector_rows + observable_rows,
                 len(detector_rows), len(observable_rows))


# Frame rules of the unitary gates, written as in sdim.program._frame_ops.
# Each takes the X and Z frame lists, the two qudits and d, and updates in place.

def _h(x, z, a, b, d):
    """H: (x, z) -> (-z, x)."""
    x[a], z[a] = -z[a] % d, x[a]


def _h_inv(x, z, a, b, d):
    """H_INV: (x, z) -> (z, -x)."""
    x[a], z[a] = z[a], -x[a] % d


def _p(x, z, a, b, d):
    """P: z += x."""
    z[a] = (z[a] + x[a]) % d


def _p_inv(x, z, a, b, d):
    """P_INV: z -= x."""
    z[a] = (z[a] - x[a]) % d


def _cnot(x, z, a, b, d):
    """CNOT a b: x_b += x_a and z_a -= z_b."""
    x[b] = (x[b] + x[a]) % d
    z[a] = (z[a] - z[b]) % d


def _cnot_inv(x, z, a, b, d):
    """CNOT_INV a b: x_b -= x_a and z_a += z_b."""
    x[b] = (x[b] - x[a]) % d
    z[a] = (z[a] + z[b]) % d


def _cz(x, z, a, b, d):
    """CZ a b: z_b += x_a and z_a += x_b."""
    z[b] = (z[b] + x[a]) % d
    z[a] = (z[a] + x[b]) % d


def _cz_inv(x, z, a, b, d):
    """CZ_INV a b: z_b -= x_a and z_a -= x_b."""
    z[b] = (z[b] - x[a]) % d
    z[a] = (z[a] - x[b]) % d


def _swap(x, z, a, b, d):
    """SWAP a b: exchanges the frames of the two qudits."""
    x[a], x[b] = x[b], x[a]
    z[a], z[b] = z[b], z[a]


_FRAME_RULES = {
    "H": _h, "H_INV": _h_inv, "P": _p, "P_INV": _p_inv, "CNOT": _cnot, "CNOT_INV": _cnot_inv,
    "CZ": _cz, "CZ_INV": _cz_inv, "SWAP": _swap,
    # Handled in _propagate, listed here so _walk accepts them.
    "MUL": None, "M": None, "M_X": None, "RESET": None,
}


def _propagate(walk: _Walk, start: int, fault: dict) -> tuple:
    """
    Pushes a Pauli fault through operations start, start + 1, ... of a walk.

    Args:
        walk (_Walk): The prepared circuit.
        start (int): Index of the first operation the fault passes through.
        fault (dict[int, tuple[int, int]]): Exponents (x, z) of the fault on
            each qudit it acts on.

    Returns:
        tuple[int, ...]: Change of each detector, then of each observable, mod d.
    """
    d = walk.dimension
    x = [0] * walk.num_qudits
    z = [0] * walk.num_qudits
    for qudit, (fx, fz) in fault.items():
        x[qudit] = int(fx) % d
        z[qudit] = int(fz) % d
    shifts = {}
    for op in walk.ops[start:]:
        name = op.name
        if name in _FRAME_NO_OPS:
            continue
        a = op.a
        if name == "M":
            # The outcome moves by the X part. The Z part is then replaced by a fresh uniform
            # value in every shot, so the fault's Z part is forgotten.
            shifts[op.records_before] = x[a]
            z[a] = 0
        elif name == "M_X":
            # The outcome moves by the Z part, and the X part is replaced.
            shifts[op.records_before] = z[a]
            x[a] = 0
        elif name == "RESET":
            # A measurement with no record, followed by a correction back to |0>.
            x[a] = 0
            z[a] = 0
        elif name == "MUL":
            x[a] = x[a] * op.scalar % d
            z[a] = z[a] * pow(op.scalar, -1, d) % d
        else:
            _FRAME_RULES[name](x, z, a, op.b, d)
    return tuple(sum(c * shifts.get(r, 0) for r, c in row.items()) % d for row in walk.rows)


def propagate_fault(circuit, position: int, fault: dict) -> tuple:
    """
    The change of every detector and observable caused by one Pauli fault.

    The fault X^x Z^z on each listed qudit is inserted just before operation
    `position` of the circuit (so `position = k + 1` puts it right after
    operation k) and pushed through the remaining operations with the frame
    rules of `sdim.program`:

        H: (x, z) -> (-z, x)          H_INV: (x, z) -> (z, -x)
        P: z += x                     P_INV: z -= x
        CNOT a b: x_b += x_a, z_a -= z_b    (CNOT_INV with the signs swapped)
        CZ a b: z_b += x_a, z_a += x_b      (CZ_INV with minus signs)
        SWAP: exchanges the two qudits
        MUL by s: x *= s, z *= s^-1
        M: records x, then forgets z        M_X: records z, then forgets x
        RESET: forgets x and z, makes no record

    "Forgets" stands for the fresh uniform value the frame simulator writes
    there. It removes the fault's component, and it cannot reach a detector
    that is deterministic without noise. Pauli gates, TICK and noise gates do
    not move a frame. A detector changes by its expression evaluated on the
    record shifts, mod d.

    Args:
        circuit: A `sdim.Circuit`.
        position (int): Index into `circuit.operations` of the first operation
            the fault passes through, from 0 to len(circuit.operations).
        fault (dict[int, tuple[int, int]]): Exponents (x, z) for each qudit
            the fault acts on. Qudit indices are 0 .. num_qudits - 1.

    Returns:
        tuple[int, ...]: The change mod d of each detector, then of each
            observable.

    Raises:
        ValueError: If the position or a qudit is out of range, or the circuit
            cannot be read (see `circuit_law`).
    """
    walk = _walk(circuit)
    if not 0 <= position <= len(walk.ops):
        raise ValueError(f"The position {position} is outside 0 .. {len(walk.ops)}.")
    for qudit in fault:
        if not 0 <= qudit < walk.num_qudits:
            raise ValueError(f"The fault acts on qudit {qudit}, but the circuit has {walk.num_qudits} qudits.")
    return _propagate(walk, position, fault)


def channel_alternatives(instruction, dimension: int) -> list:
    """
    The non-identity Paulis one noise gate can apply, with their probabilities.

    These follow `sdim.program` (`_apply_sampled_pauli`, `_apply_lazy_noise`
    and the pre-sampled path of `Program._build_ir`):

        N1 'd', prob p: a uniformly random non-identity X^x Z^z, so each of
            the d**2 - 1 pairs (x, z) has probability p / (d**2 - 1).
        N1 'f', prob p: X^x with x uniform on 1 .. d - 1, each p / (d - 1).
        N1 'p', prob p: Z^z with z uniform on 1 .. d - 1, each p / (d - 1).
        N2, prob p: a uniformly random non-identity two-qudit Pauli, each of
            the d**4 - 1 tuples with probability p / (d**4 - 1).
        N2, prob_dist: entry i is the probability of the i-th tuple
            (x1, z1, x2, z2) in lexicographic order, z2 fastest. Entry 0 is
            the identity and is left out.
        N1 or N2, pauli_probs: each entry is one Pauli, (x, z) or
            (x1, z1, x2, z2), with its own probability.
        N1 or N2, pauli_probs of class keys: an entry ("*", 0) (X*) or
            (0, "*", 0, "*") (Z*,Z*) of probability p stands for the
            (d - 1)**k Paulis with a non-zero exponent on each of its k
            starred coordinates and 0 elsewhere, each with p / (d - 1)**k.

    The lists come in the order `Program.simulate(building_error_mechanism=True)`
    enumerates them: (x, z) with z fastest for N1 'd', and (x1, z1, x2, z2)
    with z2 fastest for N2. A class entry lists its Paulis with the last
    starred exponent fastest.

    Args:
        instruction: A noise `CircuitInstruction` (N1 or N2).
        dimension (int): Qudit dimension d.

    Returns:
        list[tuple[float, tuple[int, ...]]]: (probability, exponents) pairs.
            Exponents are (x, z) for N1 and (x1, z1, x2, z2) for N2. The
            identity is not listed. Its probability is 1 minus the total.

    Raises:
        ValueError: If the instruction is not N1 or N2, its parameters are not
            understood, or it has more than MAX_ALTERNATIVES alternatives.
    """
    name = instruction.name
    params = instruction.params or {}
    d = int(dimension)
    # The count is computed and checked before any list is built.
    count = _checked_alternative_count(instruction, d)

    # Table support. A gate with params["pauli_probs"] lists its entries
    # directly: one (probability, exponents) pair per entry, with exponents
    # (x, z) or (x1, z1, x2, z2). They are read from the exponent tuples the
    # circuit stores, without the product's parse_pauli_key, so that the
    # oracle stays independent of it. A class entry, a tuple of 0 and "*",
    # expands here into the Paulis of its class, each with an equal share of
    # its probability. This happens at small d only: alternative_count gives
    # the expanded count, so the refusal comes before any list is built.
    table = params.get("pauli_probs")
    if table is not None:
        width = 2 if name == "N1" else 4
        alternatives = []
        for key, probability in table.items():
            key = tuple(key)
            starred = [j for j, e in enumerate(key) if isinstance(e, str) and e == "*"]
            if starred:
                if len(key) != width or any(e != 0 for j, e in enumerate(key) if j not in starred):
                    raise ValueError(f"{name} pauli_probs has the class key {key}, which is not a tuple of "
                                     f"{width} entries 0 and '*'.")
                share = float(probability) / (d - 1) ** len(starred)
                for values in itertools.product(range(1, d), repeat=len(starred)):
                    exponents = [0] * width
                    for j, value in zip(starred, values):
                        exponents[j] = value
                    alternatives.append((share, tuple(exponents)))
                continue
            exponents = tuple(int(e) for e in key)
            if len(exponents) != width or not all(0 <= e < d for e in exponents) or not any(exponents):
                raise ValueError(f"{name} pauli_probs has the key {exponents}, which is not a non-identity "
                                 f"tuple of {width} exponents mod {d}.")
            alternatives.append((float(probability), exponents))
        return alternatives
    if name == "N1":
        channel = params.get("noise_channel", params.get("channel", "d"))
        p = float(params["prob"])
        if channel == "d":
            paulis = [(x, z) for x in range(d) for z in range(d)][1:]
        elif channel == "f":
            paulis = [(x, 0) for x in range(1, d)]
        else:
            paulis = [(0, z) for z in range(1, d)]
        return [(p / count, pauli) for pauli in paulis]
    distribution = params.get("prob_dist")
    if distribution is None:
        p = float(params["prob"])
        return [(p / count, pauli) for pauli in itertools.product(range(d), repeat=4) if any(pauli)]
    distribution = np.asarray(distribution, dtype=np.float64).reshape(-1)
    alternatives = []
    for index in np.flatnonzero(distribution[1:] > 0.0).tolist():
        rest, z2 = divmod(index + 1, d)
        rest, x2 = divmod(rest, d)
        x1, z1 = divmod(rest, d)
        alternatives.append((float(distribution[index + 1]), (x1, z1, x2, z2)))
    return alternatives


def _checked_alternative_count(instruction, dimension: int) -> int:
    """
    The number of Paulis of a noise gate, refused above MAX_ALTERNATIVES.

    Args:
        instruction: A noise `CircuitInstruction` (N1 or N2).
        dimension (int): Qudit dimension d.

    Returns:
        int: The count of `alternative_count`.

    Raises:
        ValueError: If the count exceeds MAX_ALTERNATIVES, or the gate is not
            understood (see `alternative_count`).
    """
    count = alternative_count(instruction, dimension)
    if count > MAX_ALTERNATIVES:
        raise ValueError(f"{instruction.name} at d = {dimension} has {count} alternatives, above the limit of "
                         f"{MAX_ALTERNATIVES}. The oracle enumerates every Pauli of a channel and is meant for "
                         "small d.")
    return count


def alternative_count(instruction, dimension: int) -> int:
    """
    The number of non-identity Paulis one noise gate can apply.

    The count comes from arithmetic on d, or from the entries the user wrote
    down for a prob_dist. No list of Paulis is built, so the cost does not
    grow with d.

    Args:
        instruction: A noise `CircuitInstruction` (N1 or N2).
        dimension (int): Qudit dimension d.

    Returns:
        int: d**2 - 1 for N1 'd', d - 1 for N1 'f' and 'p', d**4 - 1 for N2
            with prob, the number of positive non-identity entries for N2
            with prob_dist, and the number of entries for pauli_probs, where
            a class entry with k starred coordinates counts (d - 1)**k.

    Raises:
        ValueError: If the instruction is not N1 or N2, or its parameters are
            not understood.
    """
    name = instruction.name
    params = instruction.params or {}
    d = int(dimension)
    # Table support: a gate with params["pauli_probs"] counts its listed
    # entries, and a class entry the (d - 1)**k Paulis of its k starred
    # coordinates, with Python ints, so nothing is listed.
    if name in ("N1", "N2") and params.get("pauli_probs") is not None:
        return sum((d - 1) ** sum(1 for e in key if isinstance(e, str) and e == "*")
                   for key in params["pauli_probs"])
    if name == "N1":
        channel = params.get("noise_channel", params.get("channel", "d"))
        if channel == "d":
            return d * d - 1
        if channel in ("f", "p"):
            return d - 1
        raise ValueError(f"N1 noise_channel must be 'd', 'f' or 'p', not {channel!r}.")
    if name == "N2":
        distribution = params.get("prob_dist")
        if distribution is None:
            return d ** 4 - 1
        distribution = np.asarray(distribution, dtype=np.float64).reshape(-1)
        if distribution.shape[0] != d ** 4:
            raise ValueError(f"N2 prob_dist has length {distribution.shape[0]} instead of the required {d ** 4}.")
        return int(np.count_nonzero(distribution[1:] > 0.0))
    raise ValueError(f"{name} is not a noise gate.")


def _check_deterministic(walk: _Walk) -> None:
    """
    Checks that no detector or observable depends on a random frame value.

    The frame simulator starts every qudit with a uniform Z frame, writes a
    fresh uniform Z after M and RESET, and a fresh uniform X after M_X. A
    detector is deterministic without noise exactly when none of these values
    reaches it, which this function tests by propagating a unit of each.

    Args:
        walk (_Walk): The prepared circuit.

    Raises:
        ValueError: If a detector or observable is not deterministic.
    """
    sites = [(0, q, (0, 1), "the initial state") for q in range(walk.num_qudits)]
    for i, op in enumerate(walk.ops):
        if op.name in ("M", "RESET"):
            sites.append((i + 1, op.a, (0, 1), f"{op.name} (operation {i})"))
        elif op.name == "M_X":
            sites.append((i + 1, op.a, (1, 0), f"M_X (operation {i})"))
    for start, qudit, unit, where in sites:
        change = _propagate(walk, start, {qudit: unit})
        if any(change):
            target = next(t for t, v in enumerate(change) if v)
            kind, index = ("detector", target) if target < walk.num_detectors else \
                ("observable", target - walk.num_detectors)
            raise ValueError(f"The {kind} {index} is not deterministic without noise: it depends on the "
                             f"random frame of qudit {qudit} after {where}.")


def _check_propagation_steps(walk: _Walk, circuit, max_steps: int) -> None:
    """
    Refuses circuits whose fault propagation would take too many steps.

    Every fault walks the operations after its gate and then reads every
    detector row, so one fault inserted before operation i costs
    (operations from i on) + (non-zeros of the detector rows) + 16. The fixed
    16 stands for building the fault's table entry, and it bounds the number
    of faults, and so the memory of the table, when the noise sits at the end
    of the circuit. The total is
    summed over every Pauli of every noise gate and over the random frame
    values of the determinism check, from counts alone, before any fault is
    propagated. It grows with the square of the circuit length.

    Args:
        walk (_Walk): The prepared circuit.
        circuit: The `sdim.Circuit` it came from.
        max_steps (int): Largest allowed total.

    Raises:
        ValueError: If the total exceeds max_steps, a channel has more than
            MAX_ALTERNATIVES Paulis, or a noise gate is not understood (see
            `alternative_count`).
    """
    num_ops = len(walk.ops)
    row_entries = sum(len(row) for row in walk.rows)
    steps = walk.num_qudits * (num_ops + row_entries + _FAULT_OVERHEAD)
    for i, instruction in enumerate(circuit.operations):
        name = instruction.name
        if name in ("N1", "N2"):
            faults = _checked_alternative_count(instruction, walk.dimension)
        elif name in ("M", "M_X", "RESET"):
            faults = 1
        else:
            continue
        steps += faults * (num_ops - i - 1 + row_entries + _FAULT_OVERHEAD)
    if steps > max_steps:
        raise ValueError(
            f"Propagating every fault of this circuit takes {steps} steps, above the limit of {max_steps}. "
            "The oracle pushes each Pauli through the rest of the circuit, which is quadratic in the circuit "
            "length, and is meant for small circuits. Pass a larger max_steps to go on."
        )


def _fault_table(walk: _Walk, circuit, max_steps: int):
    """
    The entries of `circuit_fault_table` for a prepared circuit, one gate at a time.

    The step limit and the determinism check run when this function is
    called. The entries of each noise gate are built only when the returned
    iterator reaches it, so a caller that reads gate by gate holds one gate's
    alternatives at a time.

    Args:
        walk (_Walk): The prepared circuit.
        circuit: The `sdim.Circuit` it came from.
        max_steps (int): Largest allowed number of propagation steps.

    Returns:
        Iterator[tuple[int, list]]: See `circuit_fault_table`.

    Raises:
        ValueError: See `circuit_fault_table`.
    """
    _check_propagation_steps(walk, circuit, max_steps)
    _check_deterministic(walk)

    def gates():
        for i, instruction in enumerate(circuit.operations):
            if instruction.name not in ("N1", "N2"):
                continue
            op = walk.ops[i]
            entries = []
            for probability, exponents in channel_alternatives(instruction, walk.dimension):
                fault = {op.a: exponents[:2]}
                if instruction.name == "N2":
                    fault[op.b] = exponents[2:]
                entries.append((probability, exponents, _propagate(walk, i + 1, fault)))
            yield i, entries

    return gates()


def circuit_fault_table(circuit, max_steps: int = MAX_PROPAGATION_STEPS) -> list:
    """
    Every Pauli of every noise gate, with its probability and its effect.

    Each Pauli of each channel is pushed through the rest of the circuit on
    its own. Linearity of the frame rules is not used. The cost is the sum
    over noise gates of (alternatives x operations after the gate), which is
    quadratic in the circuit length, and it is checked against `max_steps`
    before the first fault is propagated. The table holds one entry per
    fault, at most max_steps / 16 of them.

    Args:
        circuit: A `sdim.Circuit` with RESET, Clifford gates, MUL, N1, N2, M,
            M_X, DETECTOR and LOGICAL_OBSERVABLE.
        max_steps (int): Largest allowed number of propagation steps.

    Returns:
        list[tuple[int, list[tuple[float, tuple, tuple]]]]: One entry per
            noise gate in circuit order: its index in `circuit.operations`
            and a list of (probability, exponents, shift) for each
            non-identity Pauli of its channel, in the order of
            `channel_alternatives`. A shift lists the change of each
            detector, then of each observable.

    Raises:
        ValueError: As for `circuit_law`, except for the limit on outcomes.
    """
    return list(_fault_table(_walk(circuit), circuit, max_steps))


def circuit_law(circuit, max_outcomes: int = MAX_OUTCOMES, max_steps: int = MAX_PROPAGATION_STEPS,
                max_work: int = MAX_CONVOLUTION_WORK) -> np.ndarray:
    """
    The exact law of a circuit's detectors and observables, without `sdim.dem`.

    Noise gates are independent. Each one applies at most one Pauli, so its
    outcome distribution is the list of its Paulis' detector changes with the
    channel's probabilities, plus "no change" with the remaining probability.
    The law is the convolution of these distributions.

    Args:
        circuit: A `sdim.Circuit` with RESET, Clifford gates, MUL, N1, N2, M,
            M_X, DETECTOR and LOGICAL_OBSERVABLE.
        max_outcomes (int): Largest allowed number of outcomes
            d**(num_detectors + num_observables).
        max_steps (int): Largest allowed number of propagation steps, the sum
            over noise gates of (alternatives x operations after the gate).
        max_work (int): Largest number of array entries the convolutions may
            touch (see `law_from_alternatives`).

    Returns:
        np.ndarray: The law, of shape (d,) * (num_detectors + num_observables).

    Raises:
        ValueError: If the law would have more than max_outcomes outcomes,
            the propagation would take more than max_steps steps, the
            convolutions would exceed max_work, a channel has more than
            MAX_ALTERNATIVES Paulis, a
            gate is unknown, a detector expression is not linear in its
            records or has a constant term, a detector or observable is not
            deterministic without noise, or a channel's probabilities sum to
            more than 1.
    """
    # The size is checked from a count of the instructions, before anything is prepared.
    _check_size(int(circuit.dimension),
                sum(1 for instruction in circuit.operations if instruction.name in ("DETECTOR", "LOGICAL_OBSERVABLE")),
                max_outcomes)
    walk = _walk(circuit)
    num_targets = walk.num_detectors + walk.num_observables
    zero = (0,) * num_targets

    def distributions():
        # One gate at a time, so only one gate's alternatives are held.
        for position, entries in _fault_table(walk, circuit, max_steps):
            total = math.fsum(probability for probability, _, _ in entries)
            if total > 1.0 + _TOTAL_TOLERANCE:
                raise ValueError(f"The noise gate at operation {position} has total probability {total!r}, "
                                 "above 1.")
            distribution = [(max(0.0, 1.0 - total), zero)]
            distribution.extend((probability, shift) for probability, _, shift in entries)
            yield distribution

    return law_from_alternatives(walk.dimension, num_targets, distributions(), max_outcomes, max_work)


# --------------------------------------------------------------------------
# Comparing laws

def total_variation(law_a, law_b) -> float:
    """
    The total variation distance between two laws.

    Args:
        law_a (np.ndarray): A law.
        law_b (np.ndarray): A law of the same shape.

    Returns:
        float: Half the sum of |law_a - law_b| over all outcomes, summed with
            math.fsum.

    Raises:
        ValueError: If the shapes differ.
    """
    law_a = np.asarray(law_a, dtype=np.float64)
    law_b = np.asarray(law_b, dtype=np.float64)
    if law_a.shape != law_b.shape:
        raise ValueError(f"The laws have different shapes: {law_a.shape} and {law_b.shape}.")
    return 0.5 * math.fsum(np.abs(law_a - law_b).ravel().tolist())


def marginal(law, targets) -> np.ndarray:
    """
    The marginal law of chosen targets.

    Args:
        law (np.ndarray): A law of shape (d,) * n.
        targets: Distinct target indices in 0 .. n - 1 (detector k is k,
            observable k is num_detectors + k). The result's axes follow the
            order given here.

    Returns:
        np.ndarray: The law of the chosen targets, of shape (d,) * len(targets).

    Raises:
        ValueError: If a target is out of range or listed twice.
    """
    law = np.asarray(law, dtype=np.float64)
    targets = [int(t) for t in targets]
    if len(set(targets)) != len(targets):
        raise ValueError(f"The targets {targets} repeat an entry.")
    for target in targets:
        if not 0 <= target < law.ndim:
            raise ValueError(f"The target {target} is outside 0 .. {law.ndim - 1}.")
    dropped = tuple(axis for axis in range(law.ndim) if axis not in targets)
    kept = law.sum(axis=dropped) if dropped else law
    # The kept axes are in increasing order. Move them into the requested order.
    order = sorted(targets)
    return np.transpose(kept, [order.index(t) for t in targets]) if targets else kept


def _upper_gamma_fraction(s: float, x: float) -> float:
    """
    The regularized upper incomplete gamma function Q(s, x).

    Uses the series for P(s, x) when x < s + 1 and Lentz's continued fraction
    for Q(s, x) otherwise (Numerical Recipes, section 6.2).

    Args:
        s (float): Shape, positive.
        x (float): Argument, not negative.

    Returns:
        float: Q(s, x) in [0, 1].
    """
    if x <= 0.0:
        return 1.0
    log_prefactor = -x + s * math.log(x) - math.lgamma(s)
    if x < s + 1.0:
        term = total = 1.0 / s
        k = s
        while abs(term) > abs(total) * 1e-16:
            k += 1.0
            term *= x / k
            total += term
        return max(0.0, 1.0 - total * math.exp(log_prefactor))
    tiny = 1e-300
    b = x + 1.0 - s
    c = 1.0 / tiny
    dd = 1.0 / b
    h = dd
    for i in range(1, 100000):
        an = -i * (i - s)
        b += 2.0
        dd = an * dd + b
        dd = tiny if abs(dd) < tiny else dd
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        dd = 1.0 / dd
        delta = dd * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return min(1.0, h * math.exp(log_prefactor))


def chi_square_survival(statistic: float, dof: int) -> float:
    """
    The probability that a chi-square variable exceeds a value.

    Args:
        statistic (float): The value, not negative.
        dof (int): Degrees of freedom, at least 1.

    Returns:
        float: P(X >= statistic) for X chi-square with `dof` degrees of freedom.

    Raises:
        ValueError: If dof < 1 or the statistic is negative or NaN.
    """
    if dof < 1:
        raise ValueError(f"A chi-square distribution needs at least 1 degree of freedom, not {dof}.")
    if not statistic >= 0.0:
        raise ValueError(f"A chi-square statistic is not negative, got {statistic}.")
    return _upper_gamma_fraction(0.5 * dof, 0.5 * statistic)


@dataclass
class ChiSquareResult:
    """
    The result of `chi_square_test`.

    Attributes:
        passed (bool): True when the samples are consistent with the law at
            the stated significance level.
        statistic (float): Pearson's chi-square statistic over the bins.
        dof (int): Degrees of freedom, the number of bins minus 1.
        p_value (float): Probability of a statistic at least this large under
            the law. 0.0 when a sample hit an outcome of probability zero,
            and 1.0 when there is a single bin.
        num_bins (int): Number of bins after pooling.
        impossible (int): Number of samples on outcomes the law gives
            probability zero.
    """
    passed: bool
    statistic: float
    dof: int
    p_value: float
    num_bins: int
    impossible: int


def chi_square_test(detectors, observables, law, significance: float = 1e-6,
                    min_expected: float = 20.0) -> ChiSquareResult:
    """
    Compares sampled detector and observable arrays with a law.

    Each shot is one outcome vector (its detectors, then its observables).
    Outcomes of probability zero form no bin: a single sample on one of them
    fails the test. Among the others, every outcome with expected count below
    `min_expected` is pooled into one bin. If that bin is still below
    `min_expected` it is merged with the smallest remaining bin. Pearson's
    statistic over the bins is compared with the chi-square distribution with
    (bins - 1) degrees of freedom.

    The test passes when the p-value is at least `significance`. The p-value
    comes from the chi-square limit, which is approximate in the far tail
    when bins have small expected counts. With bins of expected count 5, an
    exact binomial calculation gives a correct sampler a failure rate of up
    to about 7e-5 at the nominal level 1e-6. So the stated level is nominal,
    not exact. The default `min_expected` of 20 keeps the approximation
    closer, and a test that fixes the sampler's seed never changes its
    answer in any case.

    Args:
        detectors (np.ndarray): Integer array of shape (shots, num_detectors).
        observables (np.ndarray): Integer array of shape
            (shots, num_observables). None stands for no observables.
        law (np.ndarray): The expected law, of shape
            (d,) * (num_detectors + num_observables), with at least one target.
        significance (float): Nominal significance level of the test.
        min_expected (float): Smallest expected count of a bin.

    Returns:
        ChiSquareResult: The verdict with the statistic, the degrees of
            freedom and the p-value.

    Raises:
        ValueError: If an array is not 2-dimensional, the arrays do not
            match each other or the law's shape, a value is outside
            0 .. d - 1, there are no shots, or the law does not sum to 1.
    """
    law = np.asarray(law, dtype=np.float64)
    if law.ndim == 0:
        raise ValueError("The law has no targets, so there is nothing to compare.")
    dimension = law.shape[0]
    detectors = np.asarray(detectors)
    if detectors.ndim != 2:
        raise ValueError(f"The detector samples must have shape (shots, num_detectors), not {detectors.shape}.")
    shots = detectors.shape[0]
    columns = [detectors]
    if observables is not None:
        observables = np.asarray(observables)
        if observables.ndim != 2 or observables.shape[0] != shots:
            raise ValueError(f"The observable samples must have shape ({shots}, num_observables), "
                             f"not {observables.shape}.")
        columns.append(observables)
    samples = np.concatenate(columns, axis=1).astype(np.int64)
    if samples.shape[1] != law.ndim:
        raise ValueError(f"The samples have {samples.shape[1]} targets, but the law has {law.ndim}.")
    if shots == 0:
        raise ValueError("There are no shots to compare.")
    if samples.min() < 0 or samples.max() >= dimension:
        raise ValueError(f"A sampled value is outside 0 .. {dimension - 1}.")
    probabilities = law.ravel()
    if abs(math.fsum(probabilities.tolist()) - 1.0) > _TOTAL_TOLERANCE:
        raise ValueError("The law does not sum to 1.")

    counts = np.bincount(np.ravel_multi_index(samples.T, law.shape), minlength=probabilities.shape[0])
    impossible = int(counts[probabilities <= 0.0].sum())
    possible = probabilities > 0.0
    expected = probabilities[possible] * shots
    observed = counts[possible].astype(np.float64)

    small = expected < min_expected
    bin_expected = expected[~small].tolist()
    bin_observed = observed[~small].tolist()
    if small.any():
        pooled_expected = math.fsum(expected[small].tolist())
        pooled_observed = float(observed[small].sum())
        if pooled_expected < min_expected and bin_expected:
            smallest = min(range(len(bin_expected)), key=bin_expected.__getitem__)
            bin_expected[smallest] += pooled_expected
            bin_observed[smallest] += pooled_observed
        else:
            bin_expected.append(pooled_expected)
            bin_observed.append(pooled_observed)

    statistic = math.fsum((o - e) ** 2 / e for o, e in zip(bin_observed, bin_expected))
    dof = len(bin_expected) - 1
    if impossible:
        p_value = 0.0
    elif dof == 0:
        p_value = 1.0
    else:
        p_value = chi_square_survival(statistic, dof)
    return ChiSquareResult(passed=p_value >= significance, statistic=statistic, dof=dof, p_value=p_value,
                           num_bins=len(bin_expected), impossible=impossible)

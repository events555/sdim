"""
Line forms for decoders of noisy Clifford+T circuits: Clifford records, pattern lines and erasure lines.

A fault that reaches a T gate leaves a Clifford error. Twirled over the noiseless state, the law
of one alternative of its channel (one Pauli of the channel) is uniform on a coset `c + W` over
F_q (section 6 of `sdim/tableau/MAGIC.md`). This module writes such laws as lines that a decoder
reads, as xtim does at q = 2 (`clifford_cutoff`, `erasure=True`), at every prime q. Section 21 of
the note gives the definitions and their proofs.

- A Clifford record is one alternative, or several alternatives of one channel with the same law,
  whose coin space W is not zero.
- Its pattern lines are independent lines. Without an offset (c in W) they split the law
  exactly: one line per one-dimensional subspace of W, each with probability
  `1 - (1 - p) ** (q ** (1 - v))`. With an offset they hold the spread law, the record's law with
  its offset spread over the non-zero multiples of c (the record's law itself at q = 2), to first
  order: the exact split of the spread law also needs lines of W with a negative probability of
  order p**2, which the form omits and reports. At q > 2 the spread law and the record's law
  differ already at first order (by p (q - 2) / (q - 1) in total variation), because every line
  form is invariant under scaling a line, and so cannot hold more than the spread law.
- Its erasure line is the law itself: with probability p, the offset plus a uniform element of
  the span of the v generators.
- The other alternatives of a channel with a Clifford record are plain shifts. They are solved
  together into independent lines when they factor, and written as first-order lines otherwise.

The pattern form has (q**v - 1) / (q - 1) lines per record (q**v with an offset), and a mechanism
of rank r has q**r - 1 alternatives, so its size grows with q, and so does the size of the erasure
form, one line per record. Both count what they would read, in closed form, before they read it,
and refuse beyond a budget. The forms whose size does not depend on q are the first-order
generator lines (`to_generator_lines`) and the exact model itself (`MagicDetectorErrorModel`).
"""

from __future__ import annotations

import importlib
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .dem import DetectorErrorModel, ErrorMechanism, line_probability, merge_subgroup_probabilities

__all__ = ["CliffordRecord", "LineForm", "pattern_lines", "erasure_lines", "detector_error_model_text",
           "detector_error_model", "DEFAULT_MAX_LINES"]

DEFAULT_MAX_LINES = 1_000_000
_CUTOFF_MAX = 2 ** 31 - 1
# xtim's tolerances for an independent split: a Fourier coefficient at most this is over-mixing, and a
# line probability between -_NEGLIGIBLE and 0 is dropped.
_NEGLIGIBLE = 1e-12


# ------------------------------------------------------------------------------ sparse helpers
def _add(target: dict, source: dict, scale: int, d: int) -> None:
    """target += scale * source over F_q, in place."""
    scale %= d
    if not scale:
        return
    for t, y in source.items():
        y = (target.get(t, 0) + scale * y) % d
        if y:
            target[t] = y
        else:
            target.pop(t, None)


def _rref(rows, d: int) -> list:
    """The reduced row echelon form of sparse rows over F_q, pivots the smallest targets, ordered by pivot."""
    basis: dict = {}
    for row in rows:
        row = {t: y % d for t, y in row.items() if y % d}
        while row:
            pivot = min(row)
            vector = basis.get(pivot)
            if vector is None:
                inverse = pow(row[pivot], -1, d)
                basis[pivot] = {t: y * inverse % d for t, y in row.items()}
                break
            _add(row, vector, -row[pivot], d)
    for pivot in sorted(basis, reverse=True):
        row = basis[pivot]
        for t in [t for t in row if t != pivot and t in basis]:
            _add(row, basis[t], -row[t], d)
    return [dict(sorted(basis[p].items())) for p in sorted(basis)]


def _reduce(vector: dict, basis: list, d: int) -> dict:
    """vector reduced modulo a basis in reduced row echelon form: zero on every pivot."""
    out = dict(vector)
    for row in basis:
        pivot = min(row)
        if pivot in out:
            _add(out, row, -out[pivot], d)
    return out


def _normalized(vector: dict, d: int) -> dict:
    """The vector scaled so that its entry on its smallest target is 1."""
    if not vector:
        return {}
    first = vector[min(vector)]
    if first == 1:
        return dict(sorted(vector.items()))
    inverse = pow(first, -1, d)
    return {t: y * inverse % d for t, y in sorted(vector.items())}


def _key(vector: dict) -> tuple:
    return tuple(sorted(vector.items()))


# ------------------------------------------------------------------------------ probabilities
def _log_keep(x: float) -> float:
    """log(1 - x) for 0 <= x < 1, by the deterministic functions of `sdim._class_math`."""
    from . import _class_math

    return _class_math.log1p(-x) if x <= 0.5 else _class_math.log(1.0 - x)


def exact_line_probability(p: float, q: int, v: int) -> float:
    """
    The probability of each line of the exact split of `p` times the uniform law on a subspace of dimension v.

    1 - (1 - p) ** (q ** (1 - v)): the law is the subgroup mechanism of rank v of `sdim.dem`, so
    this is `sdim.dem.line_probability(p, q, v)`, which gives the same bits on every platform and
    is within a few ulps of the real number.
    """
    return line_probability(p, q, v)


def _spread(p: float, q: int) -> float:
    """p q / (q - 1): the probability of a subgroup line whose non-zero mass is p."""
    return p * 2.0 if q == 2 else p * q / (q - 1)


def offset_line_probability(p: float, q: int, v: int) -> float:
    """
    The probability of each pattern line of a law with an offset: 1 - (1 - p q / (q - 1)) ** (q ** -v).

    Equation (21.4) of `MAGIC.md`. At q = 2 the line flips its targets with half of it, xtim's
    `(1 - 2 x) ** (2 ** v) = 1 - 2 p`.

    Raises:
        ValueError: If p q / (q - 1) >= 1 - 1e-12 (the law mixes its offset direction fully).
    """
    s = _spread(p, q)
    if not 1.0 - s > _NEGLIGIBLE:
        raise ValueError(f"p = {p!r} mixes the offset direction fully at q = {q}: p q / (q - 1) = {s!r} is not "
                         "below 1, so the offset law has no split into lines")
    if s == 0.0:
        return 0.0
    from . import _class_math

    return _class_math.one_minus_exp(-(_log_keep(s) * (1 / q ** v)))


def omitted_line_probability(p: float, q: int, v: int) -> float:
    """
    The probability of each line of W that the exact split of the spread offset law needs and the pattern form omits.

    1 - ((1 - p) / (1 - p q / (q - 1)) ** ((q - 1) / q)) ** (q ** (1 - v)), equation (21.5) of
    `MAGIC.md`. It is never positive, and its size is p**2 / (2 (q - 1) q**(v - 1)) to leading
    order. At q = 2, half of it is xtim's `qW`. The exponent is summed as the positive series
    sum_(k >= 2) (p**k / k) ((q / (q - 1))**(k - 1) - 1), which has no cancellation.
    """
    s = _spread(p, q)
    if not 1.0 - s > _NEGLIGIBLE:
        raise ValueError(f"p = {p!r} mixes the offset direction fully at q = {q}: p q / (q - 1) = {s!r} is not below 1")
    if p == 0.0:
        return 0.0
    if s > 0.5:
        # Far from the small-p regime the closed form has no cancellation to speak of.
        rate = math.log1p(-p) - (q - 1) / q * math.log1p(-s)
    else:
        log_ratio = math.log1p(1.0 / (q - 1))           # log(q / (q - 1))
        rate, power, k = 0.0, p, 1
        while True:
            k += 1
            power *= p
            term = power / k * math.expm1((k - 1) * log_ratio)
            rate += term
            if term <= rate * 1e-17:
                break
    return -math.expm1(rate / q ** (v - 1))


# ------------------------------------------------------------------------------ alternatives
def _pauli_order_key(x: int, z: int) -> tuple:
    """The order of the one-qudit Paulis X^x Z^z: I, then x != 0 by (x, z), then x = 0 by z. At q = 2: I, X, Y, Z."""
    if x == 0 and z == 0:
        return (0, 0, 0)
    return (1, 0, x, z) if x else (1, 1, 0, z)


def _pauli_name(coords: tuple, qudits: tuple, d: int) -> str:
    """xtim's name of a Pauli on the qudits: X2*Y3 at q = 2, and X2^2*Z2*X3 with exponents at q > 2."""
    parts = []
    for k, nu in enumerate(qudits):
        x, z = coords[2 * k] % d, coords[2 * k + 1] % d
        if d == 2 and x and z:
            parts.append(f"Y{nu}")
            continue
        if x:
            parts.append(f"X{nu}" + (f"^{x}" if x != 1 else ""))
        if z:
            parts.append(f"Z{nu}" + (f"^{z}" if z != 1 else ""))
    return "*".join(parts) or "I"


@dataclass
class _Alternative:
    coefficients: tuple      # on the rows of the mechanism
    probability: float
    name: str


def _gate_layout(model, m: int):
    """
    The qudits, the coordinate of each row, and the coordinates of the gate, of mechanism m: or None.

    Available for a mechanism of one noise gate of a `MagicModel` (built with merge=False, or a gate
    that was not merged): the coordinates are X then Z on each qudit of the gate. The coordinates
    of the gate are those its channel can apply (X only for 'f', Z only for 'p'), its unit faults.
    """
    if not hasattr(model, "fault_kind") or not hasattr(model, "source_ptr"):
        return None
    from .dem import _PROBE_COUNT, _PROBE_KIND, _PROBE_QUDIT

    sp = model.source_ptr
    if int(sp[m + 1]) - int(sp[m]) != 1:
        return None
    gate = int(model.source_gate[int(sp[m])])
    q0, q1 = (int(x) for x in model.noise_qudits[gate])
    qudits = (q0,) if q1 < 0 else (q0, q1)
    coords = []
    for r in model.rows(m):
        nu, kind = int(model.fault_qudit[r]), int(model.fault_kind[r])
        if nu not in qudits:
            return None
        coords.append(2 * qudits.index(nu) + kind)
    code = int(model.noise_code[gate])
    probes = {2 * int(_PROBE_QUDIT[code, k]) + int(_PROBE_KIND[code, k]) for k in range(int(_PROBE_COUNT[code]))}
    return qudits, coords, probes


def count_alternatives(model, m: int) -> int:
    """The number of alternatives of mechanism m: its table rows, or q**r - 1 for a subgroup mechanism of rank r."""
    table = model.table(m)
    if table is not None:
        return len(table.probabilities)
    return model.dimension ** len(model.rows(m)) - 1


def alternatives(model, m: int) -> list:
    """
    The alternatives of mechanism m in xtim's order, as `_Alternative`s with distinct coefficients.

    A table mechanism has one alternative per row of its table. A subgroup mechanism of rank r and
    probability pi has q**r - 1 alternatives, each with probability pi / q**r: the Paulis of its gate
    in the order of `_pauli_order_key` (qudit 0 first), each mapped to its coefficients on the
    rows, the first Pauli of each coefficient vector naming it. The zero vector, a Pauli that only
    acts on rows the model left out as gauge shifts, is not an alternative.
    """
    d = model.dimension
    rows = model.rows(m)
    r = len(rows)
    table = model.table(m)
    layout = _gate_layout(model, m)
    if table is not None:
        out = []
        coefficients = table.coefficients.tolist()
        for k, p in enumerate(table.probabilities.tolist()):
            c = tuple(int(x) % d for x in coefficients[k])
            if layout is not None and len(c) == 2 * len(layout[0]):
                name = _pauli_name(c, layout[0], d)
            else:
                name = "row" + str(k)
            out.append(_Alternative(c, float(p), name))
        return out
    p_each = float(model.probability[m]) / d ** r
    if layout is None:
        out = []
        for c in itertools.product(range(d), repeat=r):
            if any(c):
                name = "*".join(f"r{i}" + (f"^{a}" if a != 1 else "") for i, a in enumerate(c) if a)
                out.append(_Alternative(tuple(c), p_each, name))
        return out
    qudits, coord_of_row, probes = layout
    out = []
    for c in itertools.product(range(d), repeat=r):
        if not any(c):
            continue
        coords = _first_pauli(c, coord_of_row, len(qudits), probes)
        key = tuple(_pauli_order_key(coords[2 * k], coords[2 * k + 1]) for k in range(len(qudits)))
        out.append((key, _Alternative(tuple(c), p_each, _pauli_name(coords, qudits, d))))
    out.sort(key=lambda item: item[0])
    return [alt for _, alt in out]


def channel_paulis(model, m: int):
    """
    Every Pauli of the channel of mechanism m, with its probability and its coefficients on the rows.

    Unlike `alternatives`, which merges the Paulis whose coefficients are equal, this lists each Pauli
    of the gate's channel once, in xtim's order: the Paulis that differ only on rows the model left
    out as gauge shifts are listed apart, and those that act only on such rows (all coefficients 0,
    absorbed) are listed too. A subgroup mechanism of probability pi over the k coordinates its gate
    can apply has the q**k - 1 Paulis of those coordinates, each with pi / q**k. A table mechanism
    has its rows.

    Returns:
        list or None: [(coords, probability, coefficients)], coords the X and Z exponents on each qudit
            of the gate, or None when m is not the mechanism of one noise gate (`_gate_layout`).
    """
    layout = _gate_layout(model, m)
    if layout is None:
        return None
    d = model.dimension
    qudits, coord_of_row, probes = layout
    table = model.table(m)
    out = []
    if table is not None:
        for coeffs, p in zip(table.coefficients.tolist(), table.probabilities.tolist()):
            c = tuple(int(x) % d for x in coeffs)
            if len(c) != 2 * len(qudits) or list(coord_of_row) != list(range(2 * len(qudits))):
                return None
            out.append((c, float(p), c))
        return out
    probes = sorted(probes)
    p_each = float(model.probability[m]) / d ** len(probes)
    keyed = []
    for values in itertools.product(range(d), repeat=len(probes)):
        if not any(values):
            continue
        coords = [0] * (2 * len(qudits))
        for k, a in zip(probes, values):
            coords[k] = a
        key = tuple(_pauli_order_key(coords[2 * i], coords[2 * i + 1]) for i in range(len(qudits)))
        keyed.append((key, (tuple(coords), p_each, tuple(coords[k] for k in coord_of_row))))
    keyed.sort(key=lambda item: item[0])
    return [item for _, item in keyed]


def _first_pauli(c: tuple, coord_of_row: list, n_qudits: int, probes=None) -> tuple:
    """
    The first Pauli, in the order of `_pauli_order_key` with qudit 0 first, whose coefficients on the rows are c.

    The coordinates of the rows are fixed by c. The other coordinates that the gate can apply (its
    unit faults left out as gauge shifts) are free, and those it cannot apply are 0. The order
    compares the qudits one after the other, so each qudit takes its own first Pauli: I when
    nothing is fixed, (x, 0) when only x is fixed (I when x = 0), and (1, z) when only z is fixed
    (I when z = 0), since the Paulis with x != 0 come before those with x = 0.
    """
    fixed = [None] * (2 * n_qudits)
    if probes is not None:
        for k in range(2 * n_qudits):
            if k not in probes:
                fixed[k] = 0
    for value, k in zip(c, coord_of_row):
        fixed[k] = value
    coords = []
    for k in range(n_qudits):
        x, z = fixed[2 * k], fixed[2 * k + 1]
        if x is None and z is None:
            coords += [0, 0]
        elif z is None:
            coords += [x, 0]
        elif x is None:
            coords += [1 if z else 0, z]
        else:
            coords += [x, z]
    return tuple(coords)


def _rotating(model) -> list:
    """Whether each mechanism has a row that rotates an axis with a non-empty row img."""
    try:
        from .magic import _mechanism_rows

        rows_of = _mechanism_rows(model)
        return [rows_of(m)[1] for m in range(model.num_mechanisms)]
    except Exception:  # a model whose axes are not in chain form: every row with a tau entry rotates
        tau_ptr = np.asarray(model.tau_ptr)
        gptr = np.asarray(model.generator_ptr)
        out = []
        for m in range(model.num_mechanisms):
            a, b = int(gptr[m]), int(gptr[m + 1])
            out.append(bool(tau_ptr[b] > tau_ptr[a]))
        return out


# ------------------------------------------------------------------------------ records
@dataclass
class CliffordRecord:
    """
    One Clifford record: the alternatives of one channel that share one law with a non-zero coin space.

    The law is: with probability `probability`, the detectors and observables are shifted by a
    point of `offset + span(basis)`, uniform on that coset, as residues mod q. `basis` is in
    reduced row echelon form (each vector's smallest target is its pivot, with entry 1, and no
    other vector has an entry there) and `offset` is zero on every pivot, so the law has one
    form. `offset` is empty when the coset is the subspace itself (c in W).

    Attributes:
        index (int): The record's number, `f<index>` in the text.
        mechanism (int): The mechanism of the model it came from.
        probability (float): The total probability of its alternatives.
        offset (dict): {target: value}, reduced modulo the basis.
        basis (list): The coin space W as dicts {target: value}, ordered by pivot.
        alternatives (tuple): The names of its alternatives, in xtim's order.
        source (str): The noise gate of the mechanism, as `MagicModel.source` names it.
    """

    index: int
    mechanism: int
    probability: float
    offset: dict
    basis: list
    alternatives: tuple
    source: str

    @property
    def v(self) -> int:
        """The dimension of the coin space W."""
        return len(self.basis)

    @property
    def has_offset(self) -> bool:
        """Whether the coset is not the subspace W (c not in W)."""
        return bool(self.offset)

    @property
    def support(self) -> list:
        """Every target the law can change: the targets of the offset and of the basis, in order."""
        out = set(self.offset)
        for row in self.basis:
            out.update(row)
        return sorted(out)


def _lossy_record(record: CliffordRecord, num_detectors: int) -> bool:
    """
    Whether the record's coin space holds a vector that is zero on every detector.

    Its basis is in reduced row echelon form with detectors first, so this is a basis vector whose
    pivot is an observable. Such a vector changes observables only, so given the syndrome the
    observables are a coin flip (section 14.2 of `MAGIC.md`).
    """
    return any(min(row) >= num_detectors for row in record.basis)


@dataclass
class _Split:
    """A model split into Pauli mechanisms and Clifford records."""

    dimension: int
    num_detectors: int
    num_observables: int
    pauli: list               # ErrorMechanism (subgroup or table), in mechanism order
    pauli_tables: list        # per Pauli mechanism from a rotating channel: (shift dict -> prob), else None
    records: list             # CliffordRecord
    detector_labels: list = field(default_factory=list)
    observable_labels: list = field(default_factory=list)
    # per Pauli mechanism from a rotating channel: whether the channel has no Clifford record, so that
    # its Pauli part is the whole channel and is treated as a Pauli channel (exact split or refusal)
    pauli_alone: list = field(default_factory=list)


def _law(model, m: int, coefficients: tuple):
    """The law of one fault of mechanism m (a `CosetLaw`)."""
    return model.law([(m, coefficients)])


def _alternative_laws(model, m, rows):
    """Decode the same sparse generator rows only once per rotating mechanism."""
    from .magic import MagicDetectorErrorModel, MagicModel, _law_chain

    alts = alternatives(model, m)
    if len(alts) < 2 or type(model) not in (MagicModel, MagicDetectorErrorModel):
        for alt in alts:
            yield alt, _law(model, m, alt.coefficients)
        return
    generators = [(model.f(r), model._chain_row(r)) for r in rows]
    d = model.dimension
    for alt in alts:
        if len(alt.coefficients) != len(generators):
            yield alt, _law(model, m, alt.coefficients)
            continue
        f, chain = {}, {}
        for (shift, increment), c in zip(generators, alt.coefficients):
            if c:
                _add(f, shift, c, d)
                _add(chain, increment, c, d)
        yield alt, _law_chain(model._axes, f, chain)


def split_records(model, *, max_alternatives: int = DEFAULT_MAX_LINES) -> _Split:
    """
    Splits the mechanisms of a model into Pauli mechanisms and Clifford records.

    A mechanism that rotates no axis with a non-empty row img is a Pauli mechanism and is kept as
    it is. The alternatives of every other mechanism are enumerated and their laws computed. An
    alternative whose coin space is zero is a plain shift: these are collected per mechanism into
    a table of disjoint shifts (its Pauli sub-channel). The others are Clifford records, one per
    distinct law of the mechanism, with the probabilities of the alternatives added in order.

    Raises:
        ValueError: If the rotating mechanisms have more than `max_alternatives` alternatives in
            all. The count is (q**r - 1) per subgroup mechanism of rank r, so the message names
            it and the forms that do not grow with q.
    """
    d = model.dimension
    an = model._axes
    rotating = _rotating(model)
    total = sum(count_alternatives(model, m) for m in range(model.num_mechanisms) if rotating[m])
    if total > max_alternatives:
        raise ValueError(f"the line forms of this model read {total} channel alternatives of its rotating mechanisms, "
                         f"above the budget {max_alternatives}. A mechanism of rank r has q**r - 1 alternatives "
                         f"(q = {d}), so this count grows with q. The forms whose size does not depend on q are the "
                         "first-order generator lines (to_generator_lines(approximate=True)) and the exact model "
                         "itself (MagicDetectorErrorModel and its qxdem text). Use one of them, or raise the budget")
    pauli, pauli_tables, records, pauli_alone = [], [], [], []
    for m in range(model.num_mechanisms):
        source = model.source(m)
        rows = model.rows(m)
        if not rotating[m]:
            table = model.table(m)
            gens = [model.f(r) for r in rows]
            if table is None:
                gens = [g for g in gens if g]
                if not gens:
                    continue
            pauli.append(ErrorMechanism(float(model.probability[m]), gens, source, table))
            pauli_tables.append(None)
            pauli_alone.append(True)
            continue
        shifts: dict = {}
        laws: dict = {}
        order = []
        for alt, law in _alternative_laws(model, m, rows):
            if not law.basis:
                if law.offset:
                    key = _key(law.offset)
                    shifts[key] = shifts.get(key, 0.0) + alt.probability
                continue
            key = (_key(law.offset), tuple(_key(b) for b in law.basis))
            entry = laws.get(key)
            if entry is None:
                laws[key] = entry = [0.0, [], law]
                order.append(key)
            entry[0] += alt.probability
            entry[1].append(alt.name)
        if shifts:
            pauli.append(ErrorMechanism(sum(shifts.values()), [dict(k) for k in shifts], source, None))
            pauli_tables.append(shifts)
            pauli_alone.append(not order)
        for key in order:
            p, names, law = laws[key]
            records.append(CliffordRecord(len(records), m, p, dict(law.offset), [dict(b) for b in law.basis],
                                          tuple(names), source))
    return _Split(d, int(an.num_detectors), int(an.num_observables), pauli, pauli_tables, records,
                  list(getattr(an, "detector_labels", [])), list(getattr(an, "observable_labels", [])), pauli_alone)


# ------------------------------------------------------------------------------ independent split of a channel
def _coordinates(vectors: list, d: int) -> tuple:
    """A basis of the span of the vectors (RREF) and the coordinates of each vector in it."""
    basis = _rref(vectors, d)
    coords = []
    for v in vectors:
        c = []
        for row in basis:
            c.append(v.get(min(row), 0) % d)
        coords.append(tuple(c))
    return basis, coords


def _combine(basis: list, c, d: int) -> dict:
    out: dict = {}
    for a, row in zip(c, basis):
        _add(out, row, int(a), d)
    return out


def _high_flip(shifts: dict) -> tuple | None:
    """A single binary flip above 1/2 is a Stim error but not a uniform subgroup line."""
    if len(shifts) == 1:
        key, p = next(iter(shifts.items()))
        if 0.5 < p <= 1.0:
            return key, p
    return None


def solve_channel(shifts: dict, d: int, max_size: int = 1 << 16):
    """
    The exact independent split of a channel of disjoint shifts into lines, or None.

    `shifts` maps a shift (a tuple of (target, value) items) to its probability, and the shift 0
    has the rest. The result lists (vector, pi): independent lines, each adding a uniform multiple
    of its vector with probability pi, whose product is the channel's law exactly (section 21.6 of
    `MAGIC.md`). A channel uniform on the non-zero points of a subgroup gets the lines of
    `sdim.dem.line_probability`. Any other channel is solved by the Fourier transform on the span
    of its shifts, as xtim does at q = 2 by the Walsh-Hadamard transform. None when no split
    exists: a characteristic value that is not a positive real (at most 1e-12), a solution that is
    not constant on the lines, or a line probability below -1e-12, as in xtim. Lines with
    -1e-12 <= pi <= 0 are dropped and every pi > 0 is kept, as in xtim. A span with more than
    `max_size` points is not solved (None).
    """
    items = [(dict(k), p) for k, p in shifts.items() if k and p > 0.0]
    if not items:
        return []
    basis, coords = _coordinates([v for v, _ in items], d)
    k = len(basis)
    size = d ** k
    total = sum(p for _, p in items)
    nonzero = {}
    for c, (_, p) in zip(coords, items):
        nonzero[c] = nonzero.get(c, 0.0) + p
    if len(nonzero) == size - 1 and len(set(nonzero.values())) == 1:
        pi = next(iter(nonzero.values())) * size
        if pi > 1.0:
            return None
        lp = line_probability(pi, d, k)
        out = []
        for c in _projective_points(k, d):
            out.append((_combine(basis, c, d), lp))
        return out
    if size > max_size:
        return None
    if d == 2 and size <= 4096:
        ys = _solve_q2(nonzero, k)
    else:
        ys = _solve_float(nonzero, k, d)
    if ys is None:
        return None
    out = []
    for c in _projective_points(k, d):
        pi = ys[c]
        if pi < -_NEGLIGIBLE:
            return None
        if pi > 0.0:
            out.append((_combine(basis, c, d), pi))
    return out


def _solve_q2(nonzero: dict, k: int):
    """
    Proposition 21.3 at q = 2 in 50-digit decimal arithmetic: {point: pi} for every point, or None.

    1 - chi(J) = 2 m(J), m(J) the mass of the shifts s with J . s odd, is a sum of the given
    probabilities, exact in decimal. The logarithms, the Walsh-Hadamard transform (21.6) and the
    exponentials are taken to 50 digits, so each pi is right to the last bit of its double, also
    for a line far smaller than the others, where the transform cancels.
    """
    from decimal import Decimal, localcontext

    points = [(sum(1 << i for i, x in enumerate(c) if x), Decimal(p)) for c, p in nonzero.items()]
    size = 1 << k
    with localcontext() as ctx:
        ctx.prec = 50
        logs = []
        for J in range(size):
            m = sum((p for s, p in points if bin(J & s).count("1") & 1), Decimal(0))
            chi = 1 - 2 * m
            if chi <= Decimal("1e-12"):
                return None
            logs.append(chi.ln())
        scale = Decimal(2) ** (1 - k)
        out = {}
        for c in itertools.product((0, 1), repeat=k):
            x = sum(1 << i for i, b in enumerate(c) if b)
            if not x:
                continue
            y = -scale * sum((-L if bin(J & x).count("1") & 1 else L) for J, L in enumerate(logs))
            out[c] = float(1 - y.exp())
    return out


def _solve_float(nonzero: dict, k: int, d: int):
    """
    Proposition 21.3 in floating point at q > 2: {point: pi} for every point, or None.

    chi(J) - 1 = sum_s P(s) (w^(J.s) - 1) is formed from the masses M(J, r) of the shifts with
    J . s = r, which a transform of additions of non-negative numbers gives, so the small values
    of 1 - chi keep their relative accuracy. Then L = log1p(chi - 1), the inverse transform (21.6)
    by the FFT, and pi = -expm1(Y). A line far smaller than the largest has an error relative to it.
    """
    M = np.zeros((d,) * k + (d,), dtype=np.float64)
    for c, p in nonzero.items():
        M[c + (0,)] += p
    for axis in range(k):
        Mi = np.moveaxis(M, axis, 0)
        new = np.zeros_like(Mi)
        for J in range(d):
            for s in range(d):
                new[J] += np.roll(Mi[s], (J * s) % d, axis=-1)
        M = np.moveaxis(new, 0, axis)
    r = np.arange(d)
    re = -(M @ (2.0 * np.sin(np.pi * r / d) ** 2))
    im = M @ np.sin(2.0 * np.pi * r / d)
    if np.max(np.abs(im)) > 1e-12 or np.min(1.0 + re) <= _NEGLIGIBLE:
        return None
    L = np.log1p(re)
    # chi(-J) = conj chi(J) = chi(J), so the sign of the exponent in (21.6) does not matter.
    Y = -(d ** (1 - k)) * np.fft.fftn(L)
    if np.max(np.abs(Y.imag)) > 1e-12:
        return None
    Y = Y.real
    out = {}
    for c in _projective_points(k, d):
        y = Y[c]
        for a in range(2, d):
            if abs(Y[tuple(a * x % d for x in c)] - y) > 1e-12:
                return None
        out[c] = -math.expm1(y)
    return out


def _projective_points(k: int, d: int):
    """The points of F_q^k other than 0 with leading non-zero coordinate 1, in lexicographic order."""
    for lead in range(k):
        for rest in itertools.product(range(d), repeat=k - lead - 1):
            yield (0,) * lead + (1,) + rest


def first_order_lines(shifts: dict, d: int) -> list:
    """
    The first-order lines of a channel of disjoint shifts: `sdim.dem`'s rule for a table.

    The shifts are grouped by the line they span. A group of total probability t becomes one line
    with pi = min(1, t q / (q - 1)), which moves along its line with probability t. At q = 2 this is
    the disjoint law with each shift an independent mechanism, as xtim and Stim write it.
    """
    groups: dict = {}
    order = []
    for k, p in shifts.items():
        if not k or not p > 0.0:
            continue
        line = _key(_normalized(dict(k), d))
        if line not in groups:
            groups[line] = 0.0
            order.append(line)
        groups[line] += p
    return [(dict(line), min(1.0, _spread(groups[line], d))) for line in order]


# ------------------------------------------------------------------------------ pattern lines of a record
def _pattern_candidates(record: CliffordRecord, num_detectors: int, d: int, cutoff) -> int:
    """The number of candidate pattern lines of a record under the cutoff, in closed form."""
    rg = sum(1 for b in record.basis if min(b) < num_detectors)
    kh = record.v - rg
    top = rg if cutoff is None else min(rg, cutoff)
    total = sum(math.comb(rg, s) * (d - 1) ** s for s in range(top + 1)) * d ** kh
    if record.has_offset:
        return total
    return (total - 1) // (d - 1)


def _record_patterns(record: CliffordRecord, num_detectors: int, d: int, cutoff):
    """
    The pattern lines of a record of weight at most the cutoff, sorted, and the number of candidates dropped.

    Without an offset the lines are the one-dimensional subspaces of W, each a vector scaled to a
    leading 1. With an offset they are the q**v lines spanned by c + w, w in W. The weight of a
    line is the number of detectors it touches. The basis vectors with a detector pivot set the
    weight from below (each is the only one with an entry on its pivot), so the enumeration skips
    every combination with more than `cutoff` of them.
    """
    g_rows = [b for b in record.basis if min(b) < num_detectors]
    h_rows = [b for b in record.basis if min(b) >= num_detectors]
    rg, kh = len(g_rows), len(h_rows)
    top = rg if cutoff is None else min(rg, cutoff)
    kept = []
    offset = record.offset
    units = range(1, d)

    def coefficients():
        # Every candidate once: all of them with an offset, the representatives with a leading 1
        # (in the order g_1, ..., h_1, ...) without one, so that the work is the candidate count.
        for size in range(top + 1):
            for support in itertools.combinations(range(rg), size):
                if offset:
                    for a in itertools.product(units, repeat=size):
                        for b in itertools.product(range(d), repeat=kh):
                            yield support, a, b
                elif size:
                    for rest in itertools.product(units, repeat=size - 1):
                        for b in itertools.product(range(d), repeat=kh):
                            yield support, (1,) + rest, b
                else:
                    for b in _projective_points(kh, d):
                        yield support, (), b

    for support, a_vals, b_vals in coefficients():
        vec = dict(offset)
        for i, a in zip(support, a_vals):
            _add(vec, g_rows[i], a, d)
        for row, b in zip(h_rows, b_vals):
            _add(vec, row, b, d)
        if cutoff is not None and sum(1 for t in vec if t < num_detectors) > cutoff:
            continue
        kept.append(_normalized(vec, d))
    kept.sort(key=lambda v: (tuple(v), tuple(v.values())))
    total = (d ** record.v if offset else (d ** record.v - 1) // (d - 1))
    return kept, total - len(kept)


@dataclass
class _RecordLines:
    record: CliffordRecord
    lines: list            # dicts
    probability: float     # pi of each line (sdim's convention)
    omitted: float         # pi_W of the omitted lines (offset only), else 0.0
    kept: int
    dropped: float         # first-order mass of the dropped lines


@dataclass
class LineForm:
    """
    A decoder model with Clifford records: Pauli lines plus the pattern or erasure lines of each record.

    The lines are rank-1 mechanisms of `sdim.dem`: each adds a uniform multiple of its vector with
    its probability. First come the lines of the Pauli mechanisms, merged by vector, then the kept
    lines of each record in record order. They are held as flat arrays: line i has the probability
    `line_probability[i]`, the entries `line_ptr[i]:line_ptr[i + 1]` of `line_target` and
    `line_value` (targets in increasing order, the first value 1), and the record `line_record[i]`,
    -1 for a Pauli line. `dem` builds them as a `DetectorErrorModel` when it is first read. In the
    erasure form the lines are the Pauli lines only, and `records` holds the erasure lines.

    Attributes:
        dimension (int), num_detectors (int), num_observables (int): The sizes.
        line_probability, line_ptr, line_target, line_value, line_record (np.ndarray): The lines.
        records (list): The `CliffordRecord`s.
        cutoff (int or None): The detector weight cutoff, None for every line (no cutoff).
        erasure (bool): Whether the records are erasure lines.
        record_probability (list): Per record, the probability of each of its lines (sdim's pi).
        record_omitted (list): Per record with an offset, pi_W of the omitted lines of W, else 0.
        record_kept (list): Per record, the number of lines kept.
        record_dropped (list): Per record, the first-order mass of the lines dropped by the cutoff.
        approximate (bool): Whether some Pauli channel was written as first-order lines.
        circuit (Circuit or None): The circuit it came from, for `absorbed_faults` and `absorbed_mass`.
    """

    dimension: int
    num_detectors: int
    num_observables: int
    line_probability: np.ndarray
    line_ptr: np.ndarray
    line_target: np.ndarray
    line_value: np.ndarray
    line_record: np.ndarray
    records: list
    cutoff: object
    erasure: bool
    record_probability: list
    record_omitted: list
    record_kept: list
    record_dropped: list
    approximate: bool = False
    circuit: object = field(default=None, repr=False, compare=False)
    detector_labels: list = field(default_factory=list, repr=False)
    observable_labels: list = field(default_factory=list, repr=False)
    _absorbed: tuple | None = field(default=None, repr=False, compare=False)
    _dem: object = field(default=None, repr=False, compare=False)

    @property
    def num_lines(self) -> int:
        """The number of lines."""
        return len(self.line_probability)

    def line(self, i: int) -> dict:
        """The vector of line i, {target: value}."""
        a, b = int(self.line_ptr[i]), int(self.line_ptr[i + 1])
        return dict(zip(self.line_target[a:b].tolist(), self.line_value[a:b].tolist()))

    @property
    def dem(self) -> DetectorErrorModel:
        """The lines as a `DetectorErrorModel` of rank-1 mechanisms, a record's lines named `clifford:f<id>`."""
        if self._dem is None:
            ptr, tgt, val = self.line_ptr.tolist(), self.line_target.tolist(), self.line_value.tolist()
            mechanisms = []
            for i, (pi, r) in enumerate(zip(self.line_probability.tolist(), self.line_record.tolist())):
                vec = dict(zip(tgt[ptr[i]:ptr[i + 1]], val[ptr[i]:ptr[i + 1]]))
                mechanisms.append(ErrorMechanism(pi, [vec], f"clifford:f{r}" if r >= 0 else ""))
            dem = DetectorErrorModel(self.dimension, self.num_detectors, self.num_observables, mechanisms,
                                     list(self.detector_labels), list(self.observable_labels))
            dem.approximate = bool(self.approximate)
            self._dem = dem
        return self._dem

    def _absorbed_report(self) -> tuple:
        if self._absorbed is None:
            if self.circuit is None:
                return (None, None)
            from ._magic_reject import absorbed_faults

            try:
                self._absorbed = absorbed_faults(self.circuit)
            except ValueError:
                return (None, None)
        return self._absorbed

    @property
    def absorbed_faults(self):
        """The channel alternatives of the circuit that change no law (`sdim.magic.absorbed_faults`), or None without a circuit."""
        return self._absorbed_report()[0]

    @property
    def absorbed_mass(self):
        """Their total probability, or None without a circuit."""
        return self._absorbed_report()[1]

    @property
    def num_clifford_faults(self) -> int:
        """The number of Clifford records (xtim's `clifford_faults`)."""
        return len(self.records)

    @property
    def dropped_mass(self) -> float:
        """The total first-order mass of the lines that the cutoff dropped (xtim's `clifford_dropped_mass`)."""
        return math.fsum(self.record_dropped) if not self.erasure else 0.0

    def text(self, detector_coordinates=None) -> str:
        """
        The text: Stim's DEM syntax with xtim's record lines at q = 2, sdim's DEM syntax at q > 2.

        Args:
            detector_coordinates: At q = 2, the coordinates of the detectors (a sequence with one
                tuple per detector, such as `StimInfo.detector_coords` of `sdim.stim_io.from_stim`,
                or a dict), written as Stim writes them: `detector(x, y, t) D<j>` after the error
                lines for every detector with coordinates. Defaults to None, no coordinates.
        """
        return _write_text(self, detector_coordinates)

    def __str__(self) -> str:
        return self.text()

    def to_stim(self):
        """The lines as a `stim.DetectorErrorModel` (q = 2, not the erasure form). Needs stim."""
        return self._to_stim(())

    def _to_stim(self, flips):
        if self.dimension != 2:
            raise ValueError(f"a stim.DetectorErrorModel holds qubit models only, and this model has q = {self.dimension}")
        if self.erasure:
            raise ValueError("the erasure form is not a Stim DEM: stim does not read erasure lines")
        try:
            stim = importlib.import_module("stim")   # optional: sdim itself does not depend on stim
        except ImportError as e:
            raise ImportError("to_stim needs stim (pip install stim); text() is the same model as Stim DEM text") from e
        return stim.DetectorErrorModel(_write_text(self, flips=flips) if flips else self.text())


def _pauli_lines(split: _Split, approximate: bool, flips: list | None = None) -> tuple:
    """
    The lines of the Pauli mechanisms, merged by vector: (probability, ptr, target, value, approximate).

    The lines are CSR rows with targets in increasing order and a leading value 1, in order of
    first appearance. A subgroup mechanism of rank k becomes its (q**k - 1) / (q - 1) exact lines,
    by the vectorized expansion of `DetectorErrorModel.to_lines`. A table
    mechanism of a channel without Clifford alternatives is solved exactly when it factors, and
    otherwise refused unless `approximate` (Stim's `approximate_disjoint_errors`), which gives its
    first-order lines. The Pauli sub-channel of a rotating channel is solved alone, and written as
    first-order lines when it does not factor, as xtim does. Only the Stim writer supplies
    `flips`, for binary errors that cannot be represented by a uniform line.
    """
    d = split.dimension
    used_first_order = False
    prob: list = []
    ptr: list = [0]
    tgt: list = []
    val: list = []
    plain = [m for m, t in zip(split.pauli, split.pauli_tables) if t is None and m.table is None]
    if plain:
        dem = DetectorErrorModel(d, split.num_detectors, split.num_observables, plain)
        arrays = dem._line_arrays(False)
        if arrays is None:
            for line in dem.to_lines().mechanisms:
                vec = _normalized({t: y % d for t, y in line.generators[0].items() if y % d}, d)
                if vec and line.probability > 0.0:
                    prob.append(float(line.probability))
                    tgt.extend(vec)
                    val.extend(vec.values())
                    ptr.append(len(tgt))
        else:
            probability, lptr, ltgt, lval = arrays
            prob = probability.tolist()
            ptr, tgt, val = lptr.tolist(), ltgt.tolist(), lval.tolist()
    extra = []
    alone_of = list(split.pauli_alone) + [True] * (len(split.pauli) - len(split.pauli_alone))
    for mech, shifts, alone in zip(split.pauli, split.pauli_tables, alone_of):
        if shifts is None and mech.table is None:
            continue
        table = shifts is None
        if table:
            shifts = {}
            coeffs = mech.table.coefficients.tolist()
            for row, p in zip(coeffs, mech.table.probabilities.tolist()):
                vec: dict = {}
                for g, c in zip(mech.generators, row):
                    _add(vec, g, int(c), d)
                if vec:
                    key = _key(vec)
                    shifts[key] = shifts.get(key, 0.0) + float(p)
        if d == 2 and alone and flips is not None:
            flip = _high_flip(shifts)
            if flip is not None:
                vec, p = flip
                flips.append((tuple(t for t, _ in vec), p))
                continue
        lines = solve_channel(shifts, d)
        if lines is None:
            if table and not approximate:
                raise ValueError(f"the Pauli channel {mech.source or '(unnamed)'} has no exact split into "
                                 "independent lines. Pass approximate_disjoint_errors=True for its first-order "
                                 "lines (each shift an independent line with its disjoint probability), as in "
                                 "Stim")
            if alone and not approximate:
                raise ValueError(f"the channel {mech.source or '(unnamed)'} changes the detectors and observables "
                                 "by plain shifts only, and they have no exact split into independent lines. Pass "
                                 "approximate_disjoint_errors=True for its first-order lines, as in Stim")
            lines = first_order_lines(shifts, d)
            used_first_order = True
        extra.extend(lines)
    if extra:
        index = {}
        for i in range(len(prob)):
            index[(tuple(tgt[ptr[i]:ptr[i + 1]]), tuple(val[ptr[i]:ptr[i + 1]]))] = i
        for vec, pi in extra:
            vec = _normalized({t: y % d for t, y in vec.items() if y % d}, d)
            if not vec or not pi > 0.0:
                continue
            key = (tuple(vec), tuple(vec.values()))
            i = index.get(key)
            if i is None:
                index[key] = len(prob)
                prob.append(pi)
                tgt.extend(key[0])
                val.extend(key[1])
                ptr.append(len(tgt))
            else:
                prob[i] = merge_subgroup_probabilities(prob[i], pi)
    return prob, ptr, tgt, val, used_first_order


def _check_cutoff(cutoff):
    """The cutoff as an int, or None for every line, no cutoff (None or math.inf)."""
    if cutoff is None:
        return None
    if isinstance(cutoff, bool):
        raise ValueError(f"clifford_cutoff must be None or math.inf (every line, no cutoff) or an int 0 <= t < 2**31, "
                         f"not {cutoff!r}")
    if isinstance(cutoff, float) and cutoff == math.inf:
        return None
    try:
        import operator

        t = operator.index(cutoff)
    except TypeError:
        raise ValueError(f"clifford_cutoff must be None or math.inf (every line, no cutoff) or an int 0 <= t < 2**31, "
                         f"not {cutoff!r}") from None
    if not 0 <= t <= _CUTOFF_MAX:
        raise ValueError(f"clifford_cutoff must be None or math.inf (every line, no cutoff) or an int 0 <= t < 2**31, "
                         f"not {cutoff!r}")
    return int(t)


def _spread_records(split: _Split) -> _Split:
    """
    The records of the pattern form: records of one mechanism whose spread laws are equal are one record.

    The pattern lines of a record hold the law with its offset spread over the non-zero multiples,
    U(F_q^* c + W) (section 21.3 of `MAGIC.md`). Two alternatives of one channel with the same W and
    offsets on the same line, such as X and X^2 before a T gate, have the same spread law. They are
    disjoint, so their mixture is that law with the sum of their probabilities, and they are one
    record of the pattern form. At q = 2 every offset is its own line and nothing changes.
    """
    d = split.dimension
    if d == 2:
        return split
    merged: dict = {}
    order = []
    for rec in split.records:
        key = (rec.mechanism, tuple(_key(b) for b in rec.basis), _key(_normalized(rec.offset, d)))
        if key in merged:
            first = merged[key]
            first.probability += rec.probability
            first.alternatives = first.alternatives + rec.alternatives
        else:
            merged[key] = CliffordRecord(len(order), rec.mechanism, rec.probability, _normalized(rec.offset, d),
                                         [dict(b) for b in rec.basis], tuple(rec.alternatives), rec.source)
            order.append(key)
    if len(order) == len(split.records):
        return split
    records = [merged[k] for k in order]
    return _Split(split.dimension, split.num_detectors, split.num_observables, split.pauli, split.pauli_tables,
                  records, split.detector_labels, split.observable_labels, split.pauli_alone)


def _pauli_line_bound(split: _Split, max_lines: int) -> tuple:
    """
    An upper bound on the Pauli lines, in closed form: (total, largest, its source).

    A Pauli mechanism whose shifts span a space of dimension k has at most (q**k - 1) / (q - 1)
    lines. The dimension is bounded by the number of generators (or of distinct shifts) first.
    Only when that bound is over the budget are the dimensions found by elimination, and nothing
    is expanded either way.
    """
    d = split.dimension

    def vectors(mech, shifts):
        if shifts is not None:
            return [dict(v) for v in shifts]
        return [g for g in mech.generators if g]

    def tally(exact: bool) -> tuple:
        total, largest, where = 0, 0, ""
        for mech, shifts in zip(split.pauli, split.pauli_tables):
            k = len(vectors(mech, shifts))
            if exact and k > 1:
                k = len(_rref(vectors(mech, shifts), d))
            n = (d ** k - 1) // (d - 1)
            total += n
            if n > largest:
                largest, where = n, mech.source
        return total, largest, where

    found = tally(False)
    return found if found[0] <= max_lines else tally(True)


def _refuse_budget(form: str, total: int, max_lines: int, d: int, detail: str):
    raise ValueError(f"the {form} needs {total} lines, above max_lines = {max_lines} (q = {d}). {detail} These "
                     "counts grow with q. The forms whose size does not depend on q are the first-order generator "
                     "lines (to_generator_lines(approximate=True)) and the exact model itself (MagicDetectorErrorModel "
                     "and its qxdem text). Use one of them, or a larger max_lines")


def _build(split: _Split, *, cutoff, erasure: bool, max_lines: int, approximate: bool, flips=None) -> LineForm:
    d = split.dimension
    nd = split.num_detectors
    record_lines = []
    pauli_total, pauli_largest, pauli_where = _pauli_line_bound(split, max_lines)
    if not erasure:
        split = _spread_records(split)
        counts = [_pattern_candidates(rec, nd, d, cutoff) for rec in split.records]
    else:
        counts = [1] * len(split.records)
    total = sum(counts) + pauli_total
    if total > max_lines:
        detail = (f"The Pauli mechanisms have up to {pauli_total} lines, at most (q**k - 1) / (q - 1) for a span of "
                  f"dimension k, the largest up to {pauli_largest} ({pauli_where or 'unnamed'}).")
        if counts and not erasure:
            worst = max(range(len(counts)), key=counts.__getitem__)
            rec = split.records[worst]
            detail += (f" The records have {sum(counts)} candidate lines: (q**v - 1) / (q - 1) for a record of "
                       f"dimension v, or q**v with an offset, the largest f{rec.index} ({rec.source}, v = {rec.v}) "
                       f"with {counts[worst]}. A finite clifford_cutoff lowers that count.")
        elif counts:
            detail += f" The records add {len(counts)} erasure lines."
        _refuse_budget("erasure form" if erasure else "pattern-line form", total, max_lines, d, detail)
    *pauli_lines, used_first_order = _pauli_lines(split, approximate, flips)
    if not erasure:
        for rec in split.records:
            lines, n_dropped = _record_patterns(rec, nd, d, cutoff)
            if rec.has_offset:
                pi = offset_line_probability(rec.probability, d, rec.v)
                omitted = omitted_line_probability(rec.probability, d, rec.v)
                mass_each = rec.probability / d ** rec.v
            else:
                pi = exact_line_probability(rec.probability, d, rec.v)
                omitted = 0.0
                mass_each = rec.probability * (d - 1) / d ** rec.v
            record_lines.append(_RecordLines(rec, lines, pi, omitted, len(lines), mass_each * n_dropped))
    prob, ptr, tgt, val = pauli_lines[0], pauli_lines[1], pauli_lines[2], pauli_lines[3]
    record = [-1] * len(prob)
    for rl in record_lines:
        for vec in rl.lines:
            prob.append(rl.probability)
            tgt.extend(vec)
            val.extend(vec.values())
            ptr.append(len(tgt))
            record.append(rl.record.index)
    arrays = (np.array(prob, dtype=np.float64), np.array(ptr, dtype=np.int64), np.array(tgt, dtype=np.int64),
              np.array(val, dtype=np.int64), np.array(record, dtype=np.int64))
    common = dict(approximate=bool(used_first_order), detector_labels=list(split.detector_labels),
                  observable_labels=list(split.observable_labels))
    if erasure:
        n = len(split.records)
        return LineForm(d, nd, split.num_observables, *arrays, list(split.records), cutoff, True,
                        [rec.probability for rec in split.records], [0.0] * n, [1] * n, [0.0] * n, **common)
    return LineForm(d, nd, split.num_observables, *arrays, list(split.records), cutoff, False,
                    [rl.probability for rl in record_lines], [rl.omitted for rl in record_lines],
                    [rl.kept for rl in record_lines], [rl.dropped for rl in record_lines], **common)


# ------------------------------------------------------------------------------ text
def _g17(x: float) -> str:
    """xtim's number format, %.17g ("0" for zero)."""
    if x == 0.0:
        return "0"
    return "%.17g" % x


def _targets_stim(vec: dict, nd: int) -> str:
    return " ".join(f"D{t}" if t < nd else f"L{t - nd}" for t in sorted(vec))


def _targets_sdim(vec: dict, nd: int) -> str:
    return " ".join((f"D{t}={y}" if t < nd else f"L{t - nd}={y}") for t, y in sorted(vec.items()))


def _coordinate_text(values) -> str:
    return ", ".join(str(int(x)) if float(x).is_integer() else repr(float(x)) for x in values)


def _write_text(form: LineForm, detector_coordinates=None, *, flips=()) -> str:
    d = form.dimension
    nd = form.num_detectors
    no = form.num_observables
    out = []
    stim = d == 2
    if not stim:
        out += [f"DIMENSION {d}", f"DETECTORS {nd}", f"OBSERVABLES {no}"]
        if form.approximate:
            out.append("APPROXIMATE")
    records = form.records
    if records:
        cut = "inf" if form.cutoff is None else str(form.cutoff)
        mode = " mode=erasure" if form.erasure else ""
        out.append(f"# clifford faults={len(records)} cutoff={cut} dropped_mass={_g17(form.dropped_mass)}{mode}")
    ptr, tgt, val = form.line_ptr.tolist(), form.line_target.tolist(), form.line_value.tolist()
    prob, rec_of = form.line_probability.tolist(), form.line_record.tolist()
    names = [f"D{t}" for t in range(nd)] + [f"L{k}" for k in range(no)]
    touched = np.zeros(nd + no, dtype=bool)
    touched[form.line_target] = True
    by_record: dict = {}
    pauli = []
    for i, r in enumerate(rec_of):
        if r < 0:
            pauli.append(i)
        else:
            by_record.setdefault(r, []).append(i)
    if stim:
        errors = [(tuple(tgt[ptr[i]:ptr[i + 1]]), prob[i]) for i in pauli]
        if flips:
            # Flip p > 1/2 is a certain flip XOR a uniform line with pi = 2(1 - p).
            # Keep the parity separate so two certain flips cancel even beside a tiny error.
            merged = dict(errors)
            inverted = set()
            for key, p in flips:
                inverted.symmetric_difference_update((key,))
                merged[key] = merge_subgroup_probabilities(merged.get(key, 0.0), 2 * (1 - p))
            errors = [(key, pi) for key, pi in merged.items() if pi or key in inverted]
            for key, _ in flips:
                if merged[key] or key in inverted:
                    touched[list(key)] = True
        errors.sort()
        heads: dict = {}
        name = names.__getitem__
        for key, pi in errors:
            p = 1 - pi / 2 if flips and key in inverted else pi / 2
            head = heads.get(p)
            if head is None:
                head = heads[p] = f"error({_g17(p)}) "
            out.append(head + " ".join(map(name, key)))
    else:
        for i in pauli:
            out.append(f"ERROR({prob[i]!r}) " + " ".join([f"{names[t]}={y}" for t, y in
                                                          zip(tgt[ptr[i]:ptr[i + 1]], val[ptr[i]:ptr[i + 1]])]))
    for k, rec in enumerate(records):
        support = ",".join(names[t] for t in rec.support)
        head = f"# clifford f{rec.index}: p={_g17(rec.probability)} v={rec.v} offset={int(rec.has_offset)}"
        if rec.has_offset and not form.erasure:
            omitted = form.record_omitted[k] / 2 if stim else form.record_omitted[k]
            head += f" qW={_g17(omitted)}"
        head += (f" support={support} loc={rec.source} alt={'|'.join(rec.alternatives)} "
                 f"kept={form.record_kept[k]} dropped={_g17(0.0 if form.erasure else form.record_dropped[k])}")
        out.append(head)
        if form.erasure:
            parts = [rec.offset] + list(rec.basis)
            touched[rec.support] = True
            write = _targets_stim if stim else _targets_sdim
            body = (" " + write(parts[0], nd) if parts[0] else "") + "".join(" | " + write(g, nd) for g in parts[1:])
            if stim:
                out.append(f"erasure[clifford:f{rec.index}]({_g17(rec.probability)}){body}")
            else:
                out.append(f"ERASURE({rec.probability!r}){body} # clifford:f{rec.index}")
            continue
        pi = form.record_probability[k]
        for i in by_record.get(rec.index, []):
            pairs = list(zip(tgt[ptr[i]:ptr[i + 1]], val[ptr[i]:ptr[i + 1]]))
            if stim:
                out.append(f"error[clifford:f{rec.index}]({_g17(pi / 2)}) " + " ".join(names[t] for t, _ in pairs))
            else:
                out.append(f"ERROR({pi!r}) " + " ".join(f"{names[t]}={y}" for t, y in pairs)
                           + f" # clifford:f{rec.index}")
    if stim:
        coords = {}
        if detector_coordinates is not None:
            items = detector_coordinates.items() if isinstance(detector_coordinates, dict) else \
                enumerate(detector_coordinates)
            coords = {int(j): tuple(c) for j, c in items if c is not None and len(tuple(c))}
        for j in range(nd):
            if j in coords:
                out.append(f"detector({_coordinate_text(coords[j])}) D{j}")
            elif not touched[j]:
                out.append(f"detector D{j}")
        for k in np.flatnonzero(~touched[nd:]).tolist():
            out.append(f"logical_observable L{k}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------ entry points
def _model_of(source):
    """The model and the circuit (or None) of a source: a circuit, a `MagicModel` or a `MagicDetectorErrorModel`."""
    from .circuit import Circuit

    if isinstance(source, Circuit):
        from . import magic

        # A circuit that sdim.dem takes has no gate of sdim.magic, so its faults rotate nothing: its
        # detector error model gives the same lines, without the per-mechanism work of sdim.magic.
        try:
            return _CliffordModel(DetectorErrorModel.from_circuit(source, merge=False)), source
        except ValueError:
            pass
        return magic.model(source, merge=False), source
    if isinstance(source, DetectorErrorModel):
        return _CliffordModel(source), None
    return source, None


class _CliffordModel:
    """A `DetectorErrorModel` seen as a model whose mechanisms rotate nothing."""

    def __init__(self, dem: DetectorErrorModel):
        self.dem = dem
        self.dimension = dem.dimension
        self.num_mechanisms = len(dem.mechanisms)
        self._axes = self
        self.num_detectors = dem.num_detectors
        self.num_observables = dem.num_observables
        self.detector_labels = list(dem.detector_labels)
        self.observable_labels = list(dem.observable_labels)


def _split_of(source, max_alternatives: int) -> tuple:
    model, circuit = _model_of(source)
    if isinstance(model, _CliffordModel):
        dem = model.dem
        split = _Split(dem.dimension, dem.num_detectors, dem.num_observables, list(dem.mechanisms),
                       [None] * len(dem.mechanisms), [], list(dem.detector_labels), list(dem.observable_labels))
        return split, model, circuit
    return split_records(model, max_alternatives=max_alternatives), model, circuit


def pattern_lines(source, *, clifford_cutoff=2, max_lines: int = DEFAULT_MAX_LINES,
                  approximate_disjoint_errors: bool = False) -> LineForm:
    """
    The pattern-line decoder model of a noisy circuit or model, xtim's `clifford_cutoff` form, at every prime q.

    Every Clifford record (an alternative whose law has a non-zero coin space W, see
    `CliffordRecord`) becomes independent lines at one closed-form probability (section 21 of
    `MAGIC.md`):

    - without an offset, one line per one-dimensional subspace of W, each with probability
      `1 - (1 - p) ** (q ** (1 - v))`. These lines have the record's law exactly.
    - with an offset c, one line per line spanned by c + w, w in W (q**v lines), each with
      probability `1 - (1 - p q / (q - 1)) ** (q ** -v)`. They hold the spread law (the record's
      law with its offset spread over the non-zero multiples of c, which is the record's law at
      q = 2) to first order: its exact split also needs lines of W at a negative probability of
      order p**2 (`record_omitted`). At q > 2 the spread law differs from the record's law at first
      order, by p (q - 2) / (q - 1) in total variation, and no line form can hold more, since every
      line form is invariant under scaling a line. These are xtim's lines and `qW` at q = 2.

    A line is kept when it touches at most `clifford_cutoff` detectors (observables do not count).
    The first-order mass of the dropped lines is reported (`dropped_mass`, and per record). The
    Pauli mechanisms keep their exact lines, as `DetectorErrorModel.to_lines` gives them, and the
    other alternatives of a channel with a Clifford record are solved alone (`solve_channel`).

    The form has (q**v - 1) / (q - 1) lines per record, or q**v with an offset, and a mechanism of
    rank r has q**r - 1 alternatives, so it grows with q. It counts the alternatives, the Pauli
    lines and the candidate lines in closed form first, and refuses beyond `max_lines` (one budget
    for the whole form, where xtim caps v at 12 for the full split and each fault at 2**12
    candidates), naming the counts. The forms whose size does not depend on q are the first-order
    generator lines (`to_generator_lines`) and the exact model itself (`MagicDetectorErrorModel`).
    A record whose offset law mixes fully (p q / (q - 1) >= 1) is refused whatever
    `approximate_disjoint_errors` says, where xtim writes it as its disjoint law.

    Args:
        source: A noisy `Circuit`, a `MagicModel`, a `MagicDetectorErrorModel` or a
            `DetectorErrorModel` (no records). A circuit is modelled with merge=False, one
            mechanism per noise gate, so that each channel keeps its own records as in xtim.
        clifford_cutoff: The largest detector weight of a kept line, an int >= 0, or None or
            math.inf for every line (no cutoff). Defaults to 2.
        max_lines (int): The budget of alternatives read and of candidate lines.
        approximate_disjoint_errors (bool): Write a Pauli channel with no exact split as
            first-order lines instead of refusing, as in Stim.

    Returns:
        LineForm: The lines and the records.

    Raises:
        ValueError: For a cutoff that is not valid, over the budget, for a Pauli channel with no
            exact split unless `approximate_disjoint_errors`, and for a record whose offset law
            mixes fully (p q / (q - 1) >= 1).
    """
    cutoff = _check_cutoff(clifford_cutoff)
    split, model, circuit = _split_of(source, max_lines)
    form = _build(split, cutoff=cutoff, erasure=False, max_lines=max_lines, approximate=approximate_disjoint_errors)
    _attach_absorbed(form, model, circuit)
    return form


def erasure_lines(source, *, clifford_cutoff=2, max_lines: int = DEFAULT_MAX_LINES,
                  approximate_disjoint_errors: bool = False) -> LineForm:
    """
    The erasure decoder model: one exact line per Clifford record, xtim's `erasure=True` form.

    Each record is written as `erasure[clifford:f<id>](p) <offset> | <gen 1> | ... | <gen v>` at
    q = 2: with probability p, the offset plus a uniform element of the span of the v generators.
    Nothing is enumerated, so a record costs its v generators whatever q is. The Pauli lines are
    those of `pattern_lines`. The number of records is at most the number of alternatives of the
    rotating mechanisms, q**r - 1 for one of rank r, and `max_lines` bounds that count.
    `clifford_cutoff` does not apply to erasure lines. It is checked and written in the summary
    line, as xtim does.
    """
    cutoff = _check_cutoff(clifford_cutoff)
    split, model, circuit = _split_of(source, max_lines)
    form = _build(split, cutoff=cutoff, erasure=True, max_lines=max_lines, approximate=approximate_disjoint_errors)
    _attach_absorbed(form, model, circuit)
    return form


def _attach_absorbed(form: LineForm, model, circuit) -> None:
    """Keeps the circuit, so that the absorbed faults are counted when they are asked for."""
    form.circuit = circuit


def _export_lines(source, cutoff, erasure, max_lines, approximate) -> tuple:
    cutoff = _check_cutoff(cutoff)
    split, _, _ = _split_of(source, max_lines)
    flips = []
    form = _build(split, cutoff=cutoff, erasure=erasure, max_lines=max_lines, approximate=approximate, flips=flips)
    return form, flips


def detector_error_model_text(source, *, clifford_cutoff=2, erasure: bool = False,
                              approximate_disjoint_errors: bool = False, max_lines: int = DEFAULT_MAX_LINES,
                              detector_coordinates=None, format: str = "stim", require_canonical: bool = False,
                              provenance: bool = False, stim_info=None) -> str:
    """
    xtim's `detector_error_model_text` at every prime q: Stim's DEM text at q = 2, sdim's at q > 2.

    At q = 2 the text is the one xtim writes: the summary `# clifford faults=N cutoff=t
    dropped_mass=m` when the model has Clifford records, the Pauli lines as Stim prints them
    (`error(p) D.. L..`, merged by targets and sorted), then per record a `# clifford f<id>: p=..
    v=.. offset=.. [qW=..] support=.. loc=.. alt=.. kept=.. dropped=..` line and its
    `error[clifford:f<id>](p)` lines, then a `detector D<j>` line for each detector and a
    `logical_observable L<k>` line for each observable that no line touches, or with its
    coordinates when `detector_coordinates` gives them. Probabilities are printed with %.17g and
    are flip probabilities: half of sdim's line probability, or the probability itself for a
    single binary shift above 1/2, which only the export can hold. Compared with xtim's text, the lines,
    their order and the headers are the same, the names in `loc=` and `alt=` follow sdim's circuit,
    and the probabilities agree to a few ulps (sdim's and xtim's evaluations of the closed forms
    round differently in the last digit). Stim and pymatching read it unless `erasure` is set.

    At q > 2 the text is sdim's DEM syntax: the lines as `ERROR(pi) D0=1 ...` with sdim's line
    probability, the record headers as comments and `# clifford:f<id>` as the source of a record's
    lines, which `DetectorErrorModel.read_from_file` reads. Erasure lines are written
    `ERASURE(p) <offset> | <gen 1> | ...`. Neither `read_from_file` nor any decoder reads them, as
    no tool reads xtim's own erasure lines.

    `format="xdem"` (q = 2 only) writes xtim's xdem file of the circuit (section 23 of `MAGIC.md`,
    `sdim._magic_xdem.xdem_from_circuit`): the plain text above when no line of the circuit has an
    `x` field, and otherwise the `xdem 1` header, the `# xdem absorbed` comment, one axis per T gate
    and the lines with their `x`, `rot` and `late` fields. xtim's `XdemSampler` reads it, and every
    set of its lines has sdim's law. With it, `require_canonical=True` refuses a circuit that is not
    in canonical single-stage form, and `provenance=True` appends xtim's `# provenance` comments.
    Neither option is taken with `format="stim"`, and `erasure` and an explicit cutoff are refused
    on an extended file, as in xtim. The source may also be Stim text, read with `from_stim`, as
    xtim's `Circuit(text).detector_error_model_text` reads it. Its `StimInfo`, or `stim_info` for a
    circuit that `from_stim` made, lets the provenance name the flip of a noisy measurement as xtim
    does (`M rec<k> flip`).

    See `pattern_lines` and `erasure_lines` for the other arguments.
    """
    if isinstance(source, str):
        from .stim_io import from_stim

        source, info = from_stim(source, return_info=True)
        if stim_info is None:
            stim_info = info
    if not isinstance(erasure, bool):
        raise ValueError(f"erasure must be a bool, not {erasure!r}")
    if format not in ("stim", "xdem"):
        raise ValueError(f'format must be "stim" or "xdem", not {format!r}')
    if format == "stim" and (require_canonical or provenance):
        raise ValueError('require_canonical=True and provenance=True are format="xdem" options')
    if format == "xdem":
        from .circuit import Circuit
        from ._magic_xdem import provenance_text, xdem_from_circuit

        if not isinstance(source, Circuit):
            raise ValueError('format="xdem" writes the file of a circuit: pass the Circuit')
        xdem, prov = xdem_from_circuit(source, require_canonical=require_canonical, provenance=provenance,
                                       approximate_disjoint_errors=approximate_disjoint_errors, stim_info=stim_info)
        if xdem is not None:
            if erasure:
                raise ValueError('erasure=True is not an option of an extended xdem file (an xdem line is a fault)')
            if clifford_cutoff != 2:
                raise ValueError("clifford_cutoff is not an option of an extended xdem file: nothing is cut")
            return xdem.to_text() + (provenance_text(prov) if prov else "")
    form, flips = _export_lines(source, clifford_cutoff, erasure, max_lines, approximate_disjoint_errors)
    return _write_text(form, detector_coordinates, flips=flips)


def detector_error_model(source, *, clifford_cutoff=2, approximate_disjoint_errors: bool = False,
                         max_lines: int = DEFAULT_MAX_LINES):
    """
    xtim's `detector_error_model`: the text of `detector_error_model_text` as a `stim.DetectorErrorModel` (q = 2).

    A stim object drops the `#` comments, so the dropped mass is read from `pattern_lines` or
    `detector_error_model_with_reject`. At q > 2 use `pattern_lines(...).dem`, the same lines as
    an sdim `DetectorErrorModel`.

    Raises:
        ValueError: At q > 2, and as `pattern_lines` raises.
        ImportError: If stim is not installed.
    """
    form, flips = _export_lines(source, clifford_cutoff, False, max_lines, approximate_disjoint_errors)
    return form._to_stim(flips)

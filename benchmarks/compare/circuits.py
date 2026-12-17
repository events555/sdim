"""
One description of the memory circuits that the comparison runs, and its writers.

Every tool in the comparison runs the same circuits. They are generated here once, as a list of
`Op`s in a small tool-neutral form, and each tool's adapter translates that list into the tool's
own format. This module needs only the Python standard library (and NumPy for
`detector_values`), so every tool's virtual environment can import it.

Circuits
--------
`Spec` names a circuit: a Z-basis memory experiment of a CSS code at qudit dimension q and distance d (`Spec.d` and `Spec.L`).

* ``family="repetition"``: the distance-d repetition code (bit-flip code), checks Z_i Z_{i+1}^-1.
* ``family="surface"``, ``rotated=True``: the rotated surface code, d*d data qudits, d*d - 1 checks.
* ``family="surface"``, ``rotated=False``: the unrotated (planar) surface code, d*d + (d-1)*(d-1)
  data qudits, 2 d (d - 1) checks.

The data starts in |0...0>. Each of `rounds` rounds measures every check into an ancilla: a Z
check with SUM gates from the data to the ancilla (CX, or CX_INV for a coefficient -1), an X
check with H on the ancilla, SUM gates from the ancilla to the data, H_INV and a Z measurement.
Ancillas are measured and reset at the end of each round. A final round measures the data. The
detectors are the Z checks of round 0, the change of every check between consecutive rounds, and
the Z checks recomputed from the final data against their last outcome. The one observable is
the logical Z.

At q > 2 the checks need signs so that X and Z checks commute: Z checks have coefficient +1 on
every qudit, and X checks have +1 and -1 arranged so that every overlap with a Z check sums to 0
mod q (see `_rotated_layout`, `_unrotated_layout`). At q = 2 the signs vanish and these are the
usual circuits. The four CX layers of a surface-code round follow orders that keep the circuit
distance at d (see `ROTATED_X_ORDER`).

``fresh_ancillas=True`` gives every round its own ancillas instead of resetting them, and starts
each qudit in |0> with an R right before its first use. No qudit is touched after its measurement
then, so every measurement could move to the end of the circuit: that is the form a simulator
without mid-circuit measurement or reset can run.

Noise
-----
``noise="dep"`` places noise where stim's generated circuits do with
``after_clifford_depolarization = before_round_data_depolarization = before_measure_flip_probability
= after_reset_flip_probability = p``: DEP1(p) on the data at the start of each round and after
every H and H_INV, DEP2(p) on both qudits after every CX and CX_INV, XERR(p) after every R and
before every M. ``noise="dep1"`` replaces each DEP2(p) by DEP1(p) on each of the two qudits, which
a tool with single-qudit noise only can run. ``noise="biased"`` replaces every DEP1(p) (and both
DEP1 of "dep1") by PAULI1(px, py, pz) with pz = p eta / (1 + eta) and px = py = p / (2 (1 + eta)),
where eta = `bias` = pz / (px + py), and keeps the XERR(p) flips on R and M. ``noise="none"``
leaves the circuit noiseless.

Operations
----------
==================  ==================  ========================================================
Name                Targets             Meaning
==================  ==================  ========================================================
R                   qudits              Reset to |0>.
M                   qudits              Z-basis measurement; appends one record per target.
H, H_INV            qudits              Fourier gate X -> Z, Z -> X^-1, and its inverse.
CX, CX_INV          c0, t0, c1, t1 ...  SUM |c, t> -> |c, t + c> and |c, t - c>, on the pairs.
DEP1(p)             qudits              With probability p one of the q^2 - 1 non-identity Paulis.
DEP2(p)             qudit pairs         With probability p one of the q^4 - 1 non-identity Paulis.
XERR(p)             qudits              With probability p, X^a with a uniform in 1 .. q - 1.
PAULI1(px, py, pz)  qudits              X^a (a != 0) with total px, X^a Z^b (a, b != 0) with total
                                        py, Z^b (b != 0) with total pz, uniform in each class.
TICK                                    Layer boundary.
DETECTOR            terms               Sum of coefficient * record mod q.
OBSERVABLE          terms, index        The same, for logical observable `index`.
==================  ==================  ========================================================

At q = 2, DEP1, DEP2, XERR and PAULI1 are stim's DEPOLARIZE1, DEPOLARIZE2, X_ERROR and
PAULI_CHANNEL_1 (X*Z* is Y up to a phase), and CX_INV and H_INV equal CX and H.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

FAMILIES = ("repetition", "surface")
NOISE_MODELS = ("dep", "dep1", "biased", "none")

ONE_QUDIT_GATES = ("R", "M", "H", "H_INV")
TWO_QUDIT_GATES = ("CX", "CX_INV")
ONE_QUDIT_NOISE = ("DEP1", "XERR", "PAULI1")
TWO_QUDIT_NOISE = ("DEP2",)
ANNOTATIONS = ("TICK", "DETECTOR", "OBSERVABLE")
OP_NAMES = ONE_QUDIT_GATES + TWO_QUDIT_GATES + ONE_QUDIT_NOISE + TWO_QUDIT_NOISE + ANNOTATIONS


@dataclass(frozen=True)
class Op:
    """
    One operation of a `MemoryCircuit`.

    Attributes:
        name (str): One of `OP_NAMES`.
        targets (tuple[int, ...]): The qudits. Two-qudit operations list their pairs one after the
            other: (c0, t0, c1, t1, ...).
        args (tuple[float, ...]): (p,) for DEP1, DEP2 and XERR, (px, py, pz) for PAULI1, () else.
        terms (tuple[tuple[int, int], ...]): For DETECTOR and OBSERVABLE, the (absolute record
            index, signed coefficient) pairs whose sum mod q is the value. Records count the M
            targets only, in circuit order, from 0.
        index (int): The observable index of an OBSERVABLE, 0 for every other operation.
    """
    name: str
    targets: tuple[int, ...] = ()
    args: tuple[float, ...] = ()
    terms: tuple[tuple[int, int], ...] = ()
    index: int = 0


@dataclass(frozen=True)
class Spec:
    """
    The name of one memory circuit.

    Attributes:
        family (str): "repetition" or "surface".
        L (int): The code distance, at least 2.
        d (int): The qudit dimension, a prime below 2**31 (2 for qubits).
        rounds (int or None): Rounds of check measurements, None for L.
        rotated (bool): Rotated or unrotated surface code. Ignored for the repetition code.
        noise (str): One of `NOISE_MODELS`.
        p (float): The noise strength.
        bias (float): eta = pz / (px + py) of the "biased" model.
        fresh_ancillas (bool): A new set of ancillas in every round instead of resets.
    """
    family: str
    L: int
    d: int = 2
    rounds: int | None = None
    rotated: bool = True
    noise: str = "dep"
    p: float = 0.001
    bias: float = 10.0
    fresh_ancillas: bool = False

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, not {self.family!r}")
        if self.noise not in NOISE_MODELS:
            raise ValueError(f"noise must be one of {NOISE_MODELS}, not {self.noise!r}")
        if self.L < 2:
            raise ValueError(f"L must be at least 2, not {self.L}")
        if self.d < 2 or self.d >= 2 ** 31:
            raise ValueError(f"d must be in 2 .. 2**31 - 1, not {self.d}")
        if self.rounds is not None and self.rounds < 1:
            raise ValueError(f"rounds must be at least 1, not {self.rounds}")
        if not 0 <= self.p <= 1:
            raise ValueError(f"p must be in [0, 1], not {self.p}")
        if self.bias <= 0:
            raise ValueError(f"bias must be positive, not {self.bias}")
        if self.family == "repetition" and not self.rotated:
            # One name per circuit: the repetition code has no unrotated form.
            object.__setattr__(self, "rotated", True)

    @property
    def num_rounds(self) -> int:
        """The number of rounds, `rounds` or L."""
        return self.L if self.rounds is None else self.rounds

    @property
    def code(self) -> str:
        """"repetition", "rotated" or "unrotated"."""
        if self.family == "repetition":
            return "repetition"
        return "rotated" if self.rotated else "unrotated"

    def key(self) -> str:
        """A short readable id, such as "rotated-L5-r5-d2-dep-p0.001"."""
        noise = self.noise if self.noise != "biased" else f"biased{self.bias:g}"
        text = f"{self.code}-L{self.L}-r{self.num_rounds}-d{self.d}-{noise}"
        if self.noise != "none":
            text += f"-p{self.p:g}"
        if self.fresh_ancillas:
            text += "-fresh"
        return text

    def to_dict(self) -> dict:
        """The fields as a JSON-ready dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Spec":
        """The inverse of `to_dict`. Unknown keys raise TypeError."""
        return cls(**data)

    def replace(self, **changes) -> "Spec":
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def pauli1_rates(self) -> tuple[float, float, float]:
        """(px, py, pz) of the biased model's PAULI1."""
        pz = self.p * self.bias / (1 + self.bias)
        px = py = self.p / (2 * (1 + self.bias))
        return px, py, pz


@dataclass
class MemoryCircuit:
    """
    A generated circuit.

    Attributes:
        spec (Spec): What it is.
        num_qudits (int): Qudits 0 .. num_qudits - 1.
        ops (list[Op]): The operations in order.
        record_qudit (list[int]): The qudit that record k measures.
        num_detectors (int): The number of DETECTOR operations.
        num_observables (int): The number of observables.
        data (list[int]): The data qudits.
        ancillas (list[list[int]]): The ancillas measured in each round.
    """
    spec: Spec
    num_qudits: int
    ops: list[Op]
    record_qudit: list[int]
    num_detectors: int
    num_observables: int
    data: list[int] = field(default_factory=list)
    ancillas: list[list[int]] = field(default_factory=list)

    @property
    def d(self) -> int:
        """The qudit dimension."""
        return self.spec.d

    @property
    def num_records(self) -> int:
        """The number of measurement records."""
        return len(self.record_qudit)

    def counts(self) -> dict[str, int]:
        """Number of operations of each name, one per target (per pair for two-qudit ones)."""
        out: dict[str, int] = {}
        for op in self.ops:
            width = 2 if op.name in TWO_QUDIT_GATES + TWO_QUDIT_NOISE else 1
            n = max(1, len(op.targets) // width)
            out[op.name] = out.get(op.name, 0) + n
        return out

    def detectors(self) -> list[tuple[tuple[int, int], ...]]:
        """The terms of every detector, in order."""
        return [op.terms for op in self.ops if op.name == "DETECTOR"]

    def observables(self) -> list[tuple[tuple[int, int], ...]]:
        """The terms of every observable, by index. An index may be given by several ops."""
        out: list[list[tuple[int, int]]] = [[] for _ in range(self.num_observables)]
        for op in self.ops:
            if op.name == "OBSERVABLE":
                out[op.index].extend(op.terms)
        return [tuple(terms) for terms in out]


# --------------------------------------------------------------------------------------------
# Code layouts
#
# A layout lists, for each check, its ancilla's interactions as (data index, coefficient, layer),
# where data indices count the data qudits from 0 and `layer` is the CX layer (0 .. layers - 1)
# of the interaction. Each data qudit takes part in at most one interaction per layer.


@dataclass
class _Layout:
    num_data: int
    z_checks: list[list[tuple[int, int, int]]]
    x_checks: list[list[tuple[int, int, int]]]
    logical_z: list[tuple[int, int]]
    layers: int


# The CX orders of a surface-code check, by layer: the corner (rotated) or side (unrotated) that
# the ancilla touches in each of the four layers. An X-type error on an X-check ancilla between
# layers 1 and 2 spreads to the last two data qudits, the "hook". These orders put the hook across
# the logical X, so it does not shorten the circuit distance, and touch every shared pair of an X
# and a Z check X-first on both or Z-first on both, so the checks are measured as commuting
# operators at every q.
ROTATED_X_ORDER = ("SE", "SW", "NE", "NW")
ROTATED_Z_ORDER = ("SE", "NE", "SW", "NW")
UNROTATED_X_ORDER = ("S", "E", "W", "N")
UNROTATED_Z_ORDER = ("S", "W", "E", "N")


def _repetition_layout(L: int) -> _Layout:
    # Check i reads x_i - x_{i+1}: CX from data i in layer 0, CX_INV from data i + 1 in layer 1.
    z_checks = [[(i, 1, 0), (i + 1, -1, 1)] for i in range(L - 1)]
    return _Layout(L, z_checks, [], [(0, 1)], 2)


def _rotated_layout(L: int) -> _Layout:
    """
    Data at (r, c), 0 <= r, c < d. Face (r, c) has the corners NW (r, c), NE (r, c + 1),
    SW (r + 1, c) and SE (r + 1, c + 1). The bulk faces are 0 <= r, c <= d - 2, X-type when r + c is
    even. The weight-two faces sit on the top and bottom rows of faces (r = -1, d - 1) for X and on
    the left and right columns (c = -1, d - 1) for Z, wherever the parity gives them that type.

    Z checks have +1 everywhere. X checks have NW = SE = +1 and NE = SW = -1, so every edge they
    share with a Z check sums to 0. The logical Z is Z on the top row, coefficient +1, which meets
    every X check on an edge (NW, NE) or (SW, SE) and therefore commutes with it.
    """
    index = {(r, c): r * L + c for r in range(L) for c in range(L)}
    offsets = {"NW": (0, 0), "NE": (0, 1), "SW": (1, 0), "SE": (1, 1)}
    x_coeff = {"NW": 1, "NE": -1, "SW": -1, "SE": 1}
    z_checks, x_checks = [], []
    for r in range(-1, L):
        for c in range(-1, L):
            is_x = (r + c) % 2 == 0
            bulk = 0 <= r <= L - 2 and 0 <= c <= L - 2
            top_bottom = r in (-1, L - 1) and 0 <= c <= L - 2
            left_right = c in (-1, L - 1) and 0 <= r <= L - 2
            if not (bulk or (top_bottom and is_x) or (left_right and not is_x)):
                continue
            order = ROTATED_X_ORDER if is_x else ROTATED_Z_ORDER
            terms = []
            for layer, corner in enumerate(order):
                dr, dc = offsets[corner]
                q = index.get((r + dr, c + dc))
                if q is not None:
                    terms.append((q, x_coeff[corner] if is_x else 1, layer))
            (x_checks if is_x else z_checks).append(terms)
    logical_z = [(index[(0, c)], 1) for c in range(L)]
    return _Layout(L * L, z_checks, x_checks, logical_z, 4)


def _unrotated_layout(L: int) -> _Layout:
    """
    Grid (i, j), 0 <= i, j <= 2 d - 2. Data where i + j is even, Z checks at (even i, odd j), X
    checks at (odd i, even j), each on its neighbours N (i - 1, j), S (i + 1, j), W (i, j - 1) and
    E (i, j + 1).

    Z checks have +1 everywhere. X checks have N = S = +1 and W = E = -1. A Z check and an X check
    share two data qudits, one a vertical neighbour of the X check and one a horizontal one, so
    the shared coefficients sum to 0. The logical Z runs down column 0 with alternating signs
    +1, -1, ..., which cancels on the N and S neighbours of every X check of that column.
    """
    n = 2 * L - 1
    index = {}
    for i in range(n):
        for j in range(n):
            if (i + j) % 2 == 0:
                index[(i, j)] = len(index)
    offsets = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
    x_coeff = {"N": 1, "S": 1, "W": -1, "E": -1}
    z_checks, x_checks = [], []
    for i in range(n):
        for j in range(n):
            if (i + j) % 2 == 0:
                continue
            is_x = i % 2 == 1
            order = UNROTATED_X_ORDER if is_x else UNROTATED_Z_ORDER
            terms = []
            for layer, side in enumerate(order):
                di, dj = offsets[side]
                q = index.get((i + di, j + dj))
                if q is not None:
                    terms.append((q, x_coeff[side] if is_x else 1, layer))
            (x_checks if is_x else z_checks).append(terms)
    logical_z = [(index[(i, 0)], 1 if (i // 2) % 2 == 0 else -1) for i in range(0, n, 2)]
    return _Layout(len(index), z_checks, x_checks, logical_z, 4)


def layout(spec: Spec) -> _Layout:
    """The check layout of `spec`'s code."""
    if spec.family == "repetition":
        return _repetition_layout(spec.L)
    return _rotated_layout(spec.L) if spec.rotated else _unrotated_layout(spec.L)


def check_matrices(spec: Spec) -> tuple[list[dict[int, int]], list[dict[int, int]], dict[int, int]]:
    """
    The Z checks, X checks and logical Z of `spec`'s code, each as {data index: coefficient}.

    Args:
        spec (Spec): The circuit; only the family, L and rotated matter.

    Returns:
        tuple: (z_checks, x_checks, logical_z).
    """
    lay = layout(spec)
    z = [{q: c for q, c, _ in terms} for terms in lay.z_checks]
    x = [{q: c for q, c, _ in terms} for terms in lay.x_checks]
    return z, x, dict(lay.logical_z)


# --------------------------------------------------------------------------------------------
# The circuit


class _Builder:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.ops: list[Op] = []
        self.record_qudit: list[int] = []
        self.num_detectors = 0

    def gate(self, name: str, targets) -> None:
        targets = tuple(targets)
        if targets:
            self.ops.append(Op(name, targets))

    def noise(self, name: str, targets, args) -> None:
        targets = tuple(targets)
        if targets and self.spec.noise != "none" and any(args):
            self.ops.append(Op(name, targets, tuple(float(a) for a in args)))

    def single_noise(self, targets) -> None:
        """The model's one-qudit gate noise: DEP1(p), or PAULI1 for "biased"."""
        if self.spec.noise == "biased":
            self.noise("PAULI1", targets, self.spec.pauli1_rates())
        else:
            self.noise("DEP1", targets, (self.spec.p,))

    def pair_noise(self, pairs) -> None:
        """The model's noise after a layer of two-qudit gates, on the flattened pairs."""
        if self.spec.noise == "dep":
            self.noise("DEP2", pairs, (self.spec.p,))
        else:
            self.single_noise(pairs)

    def flip(self, targets) -> None:
        self.noise("XERR", targets, (self.spec.p,))

    def reset(self, targets) -> None:
        self.gate("R", targets)
        self.flip(targets)

    def measure(self, targets) -> list[int]:
        """Flip, measure, and return the record index of each target."""
        targets = list(targets)
        self.flip(targets)
        self.gate("M", targets)
        first = len(self.record_qudit)
        self.record_qudit.extend(targets)
        return list(range(first, first + len(targets)))

    def detector(self, terms) -> None:
        self.ops.append(Op("DETECTOR", terms=tuple(terms)))
        self.num_detectors += 1


def build(spec: Spec) -> MemoryCircuit:
    """
    The memory circuit that `spec` names.

    Args:
        spec (Spec): The circuit.

    Returns:
        MemoryCircuit: Its operations and bookkeeping.
    """
    lay = layout(spec)
    rounds = spec.num_rounds
    nd = lay.num_data
    nz, nx = len(lay.z_checks), len(lay.x_checks)
    na = nz + nx
    data = list(range(nd))

    def ancillas_of(r: int) -> list[int]:
        base = nd + (r * na if spec.fresh_ancillas else 0)
        return list(range(base, base + na))

    num_qudits = nd + na * (rounds if spec.fresh_ancillas else 1)
    b = _Builder(spec)
    b.reset(data + ([] if spec.fresh_ancillas else ancillas_of(0)))
    b.ops.append(Op("TICK"))

    previous: list[int] = []   # record index of each check in the previous round
    all_ancillas = []
    for r in range(rounds):
        anc = ancillas_of(r)
        all_ancillas.append(anc)
        z_anc, x_anc = anc[:nz], anc[nz:]
        if spec.fresh_ancillas:
            b.reset(anc)
        b.single_noise(data)
        b.gate("H", x_anc)
        b.single_noise(x_anc)
        b.ops.append(Op("TICK"))
        for layer in range(lay.layers):
            plus, minus = [], []
            for a, terms in zip(z_anc, lay.z_checks):
                for q, c, l in terms:
                    if l == layer:
                        (plus if c % spec.d == 1 else minus).extend((data[q], a))
            for a, terms in zip(x_anc, lay.x_checks):
                for q, c, l in terms:
                    if l == layer:
                        (plus if c % spec.d == 1 else minus).extend((a, data[q]))
            b.gate("CX", plus)
            b.gate("CX_INV", minus)
            b.pair_noise(plus + minus)
            b.ops.append(Op("TICK"))
        b.gate("H_INV", x_anc)
        b.single_noise(x_anc)
        b.ops.append(Op("TICK"))
        records = b.measure(anc)
        if not spec.fresh_ancillas and r < rounds - 1:
            b.reset(anc)
        for k in range(na):
            if r == 0:
                if k < nz:
                    b.detector([(records[k], 1)])
            else:
                b.detector([(records[k], 1), (previous[k], -1)])
        previous = records
        b.ops.append(Op("TICK"))

    final = b.measure(data)
    for k, terms in enumerate(lay.z_checks):
        b.detector([(final[q], c) for q, c, _ in terms] + [(previous[k], -1)])
    b.ops.append(Op("OBSERVABLE", terms=tuple((final[q], c) for q, c in lay.logical_z), index=0))
    return MemoryCircuit(spec, num_qudits, b.ops, b.record_qudit, b.num_detectors, 1,
                         data, all_ancillas)


# --------------------------------------------------------------------------------------------
# Writers that need no tool


def signed(c: int, d: int) -> int:
    """The representative of c mod q in (-q/2, q/2]."""
    c %= d
    return c - d if c > d // 2 else c


def record_expression(terms, num_records: int, d: int) -> str:
    """
    sdim's expression for a detector or observable, such as "rec[-1] - rec[-5]".

    Args:
        terms: (absolute record index, coefficient) pairs.
        num_records (int): Records before the annotation.
        d (int): The dimension; coefficients are reduced mod q to their signed representative.

    Returns:
        str: The expression, "0" for no non-zero terms.
    """
    parts = []
    for rec, c in terms:
        s = signed(c, d)
        if s == 0:
            continue
        ref = f"rec[{rec - num_records}]"
        parts.append(("-" if s < 0 else "+", ref if abs(s) == 1 else f"{abs(s)}*{ref}"))
    if not parts:
        return "0"
    text = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sign, body in parts[1:]:
        text += f" {sign} {body}"
    return text


_STIM_NAMES = {
    "R": "R", "M": "M", "H": "H", "H_INV": "H", "CX": "CX", "CX_INV": "CX",
    "DEP1": "DEPOLARIZE1", "DEP2": "DEPOLARIZE2", "XERR": "X_ERROR", "PAULI1": "PAULI_CHANNEL_1",
    "TICK": "TICK", "DETECTOR": "DETECTOR", "OBSERVABLE": "OBSERVABLE_INCLUDE",
}


def stim_instructions(circuit: MemoryCircuit) -> list[tuple[str, tuple[int, ...], tuple[float, ...], tuple[int, ...]]]:
    """
    The stim instructions of a q = 2 circuit, one per `Op`, as (name, qubit targets, args,
    lookbacks).

    Lookbacks are the negative record offsets of a DETECTOR or OBSERVABLE_INCLUDE, in the order
    of the terms, with the terms of even coefficient left out. The args of OBSERVABLE_INCLUDE
    hold its index. An adapter compares this list with what the tool parsed from `to_stim_text`.

    Raises:
        ValueError: If q is not 2.
    """
    if circuit.d != 2:
        raise ValueError(f"stim circuits are qubit circuits; this one has d = {circuit.d}")
    out = []
    num_records = 0
    for op in circuit.ops:
        name = _STIM_NAMES[op.name]
        if op.name in ("DETECTOR", "OBSERVABLE"):
            looks = tuple(rec - num_records for rec, c in op.terms if c % 2)
            args = (float(op.index),) if op.name == "OBSERVABLE" else ()
            out.append((name, (), args, looks))
            continue
        out.append((name, op.targets, op.args, ()))
        if op.name == "M":
            num_records += len(op.targets)
    return out


def _number(x: float) -> str:
    return repr(float(x)) if x != int(x) else str(int(x))


def to_stim_text(circuit: MemoryCircuit) -> str:
    """
    The circuit in stim's text format, which stim and xtim read. Only for q = 2.

    Raises:
        ValueError: If q is not 2.
    """
    lines = []
    for name, targets, args, looks in stim_instructions(circuit):
        if name == "OBSERVABLE_INCLUDE":
            head = f"{name}({int(args[0])})"
        elif args:
            head = f"{name}({','.join(_number(a) for a in args)})"
        else:
            head = name
        if looks:
            lines.append(head + " " + " ".join(f"rec[{k}]" for k in looks))
        elif targets:
            lines.append(head + " " + " ".join(map(str, targets)))
        else:
            lines.append(head)
    return "\n".join(lines) + "\n"


def detector_values(circuit: MemoryCircuit, records, dtype=None):
    """
    Detector and observable values from measurement records, mod q.

    For a tool that returns measurement outcomes only: records[:, k] is record k of each shot.

    Args:
        circuit (MemoryCircuit): The circuit the records come from.
        records (numpy.ndarray): Shape (shots, num_records), integer values in [0, q).
        dtype: Output dtype, int64 when None.

    Returns:
        tuple: (detectors, observables), integer arrays of shape (shots, num_detectors) and
            (shots, num_observables).
    """
    import numpy as np
    records = np.asarray(records)
    d = circuit.d
    shots = records.shape[0]
    out = []
    for groups in (circuit.detectors(), circuit.observables()):
        values = np.zeros((shots, len(groups)), dtype=np.int64)
        for k, terms in enumerate(groups):
            acc = np.zeros(shots, dtype=np.int64)
            for rec, c in terms:
                # |signed c| <= q / 2 and records < 2**31, so each product fits in int64 before %.
                acc = (acc + signed(c, d) * records[:, rec].astype(np.int64)) % d
            values[:, k] = acc
        out.append(values if dtype is None else values.astype(dtype))
    return out[0], out[1]

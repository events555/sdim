"""
Stim circuit text in and out of sdim.

`from_stim` reads the circuit language of Stim, with the extra instructions of xtim (`T`, `T_DAG`, `CS`,
`CS_DAG`, `CCZ`, `CH`, `TPP`, `TPP_DAG`, `OUTPUT_QUBITS`, `DECISION`), into an sdim `Circuit` at q = 2.
`to_stim` writes an sdim circuit at q = 2 as Stim text. Together they let one circuit run in sdim, Stim
and xtim.

## What the reader does

Every instruction becomes sdim gates that act as the same operator, up to a global phase, and give
the same measurement records in the same order:

- Each Clifford gate of Stim becomes a product of sdim's `H`, `P`, `P_INV`, `X`, `Z`, `CNOT`, `CZ` and
  `SWAP` (at q = 2 sdim's `P` is `S = diag(1, i)`). The table `ONE_QUBIT` and `TWO_QUBIT` below was
  found by a breadth-first search and is checked against `stim.Tableau` by the tests, signs included.
- `M`, `MX` and `MY` measure Z, X and Y. `MY` is `P_INV`, `M_X`, `P`. An inverted target `!q` is the
  same measurement between two Paulis that anticommute with the measured one (`X M X` for `M`), which
  flips the record and leaves the state as Stim leaves it.
- A noisy measurement `M(p)`, and every Pauli-product measurement (`MPP`, `MXX`, `MYY`, `MZZ`), go
  through one ancilla qubit: the ancilla is reset, the measured Pauli is copied onto it by basis
  changes and CNOT gates, a flip `N1(f, p)` acts on it, and the ancilla is measured. This measures the
  same Pauli with the same post-measurement state, and the flip changes the record only, as Stim's
  `M(p)` does. The ancilla is the last qubit of the circuit and is used again by every such
  instruction. The circuit remembers it, see "Repeating and joining the circuits".
- `R`, `RX`, `RY` are `RESET` followed by a basis change. `MR`, `MRX`, `MRY` measure and then reset.
  `MPAD` measures the reset ancilla, after an `X` for the value 1.
- `X_ERROR`, `Z_ERROR`, `DEPOLARIZE1` and `DEPOLARIZE2` are `N1` with `noise_channel` `'f'`, `'p'`,
  `'d'` and `N2` with `prob`, which at q = 2 are the same channels. `Y_ERROR` is a flip between `P_INV`
  and `P` (`S X S^dag = Y`). `PAULI_CHANNEL_1`, `PAULI_CHANNEL_2` and an `E` / `ELSE_CORRELATED_ERROR`
  chain of several alternatives on at most two qubits are `pauli_probs` tables (a chain's alternatives
  are disjoint, the k-th with probability `p_k prod_{j<k} (1 - p_j)`). A lone `E` on one qubit is an
  `X_ERROR`, `Y_ERROR` or `Z_ERROR`, and on two or more qubits a flip of the reset ancilla followed by
  controlled Paulis from it, which applies the product exactly when the flip fires. At q = 2 a flip
  probability above 1/2 is a one-entry Pauli table, so it stays noise and the detection events are
  Stim's. Paulis that an `E` or `MPP` product names on one qubit multiply, as in Stim; an
  anti-Hermitian `MPP` product is refused, and a product equal to +-I gives a constant record. These forms
  compile to subgroup mechanisms. A chain of several alternatives on three or more qubits has no exact
  sdim noise gate and is refused.
- `TPP P` and `SPP P` (and `_DAG`) are sdim's gates `TPP`, `SPP` (and `_INV`) about the same product,
  `!` included, so `to_stim` writes them back as they were read and `sdim.magic` names them in its
  refusals.
- `DETECTOR`, `OBSERVABLE_INCLUDE`, `DECISION` and Pauli feedback keep their records as Stim writes
  them, `rec[-k]` counted back from the place of the instruction. Each detector is written where it
  stands. The observables are written at the end, observable k as the sum of every record any of its
  `OBSERVABLE_INCLUDE(k)` lines lists (a record listed twice cancels at q = 2), and an observable no
  line touches is written as `0`.
- `REPEAT` blocks are unrolled. Coordinates (`QUBIT_COORDS`, `SHIFT_COORDS`, the arguments of
  `DETECTOR`) go to the `StimInfo` that `from_stim(..., return_info=True)` returns. xtim's
  `OUTPUT_QUBITS` and `DECISION` become sdim's annotations of the same names and are also listed in the
  `StimInfo`, there with the decision's record as an absolute index. `TICK` is kept.
- `I_ERROR` and `II_ERROR` have no effect. Their probabilities and qubits are checked, and the qubits
  count as qubits of the circuit, as in Stim.
- A tag, as in `H[tag] 0`, has no effect in Stim. The reader checks it and leaves it out, so
  `to_stim` does not write it. A tag with which Tsim writes a gate that isn't Clifford is refused:
  `T` on `S`, `S_DAG`, `SPP` and `SPP_DAG`, and on these and `I` a tag that starts with `R_X(`, `R_Y(`,
  `R_Z(`, `R_PAULI(` or `U3(`. Write a T gate as `T`, `T_DAG`, `TPP` or `TPP_DAG`.

Refused by name, with a `ValueError` that gives the line: `sweep[k]` targets, heralded noise, `IF`
blocks, `INPUT_QUBITS`, `PAULI_EXPECTATION`, Pauli targets of `OBSERVABLE_INCLUDE`, a measurement-record
control on anything but a Pauli feedback gate, and an `ELSE_CORRELATED_ERROR` chain on more than two
qubits.

Malformed text is refused with its line: a zero-count or unclosed `REPEAT` block, an unmatched `}`,
numeric arguments on argument-free Stim gates, a noise instruction without its probability, a
probability outside [0, 1], noise above full mixing, and a qubit index above Stim's largest, 16777215.
Text that would run until memory ends is refused too: `REPEAT` blocks that unroll to more than
`MAX_INSTRUCTIONS` instructions and an observable index of `MAX_OBSERVABLES` or more. Both are
variables of this module, so a program that needs more can raise them.

At an odd prime q, `from_stim(text, dimension=q)` reads the instructions that have a qudit meaning in
sdim: `H`, `S` / `S_DAG` (sdim's `P`, `P_INV`), `CX` / `CNOT`, `CZ`, `SWAP`, `X`, `Z`, `I`, `M`, `MX`, `R`,
`RX`, `MR`, `MRX`, `X_ERROR` and `Z_ERROR` (flip and phase noise), `DEPOLARIZE1`, `DEPOLARIZE2`, `T`, `T_DAG`,
`CS`, `CS_DAG`, `CCZ`, `CH`, `DETECTOR`, `OBSERVABLE_INCLUDE` (each record with coefficient 1), `REPEAT`,
coordinates and `TICK`. Other instructions are qubit gates and are refused at odd q, and so are inverted
records `!`, which are a qubit notion. An X-basis measurement through the ancilla uses `H_INV` before
the copy and `H` after it, so it gives `M_X`'s record and leaves the state as `M_X` does.

Cost: linear in the unrolled instructions and their targets.

## Repeating and joining the circuits

Every record is counted back from its own line, so `c * n`, `c1 + c2`, `+=`, `*=` and
`Program.append_circuit` keep the detectors, observables, decisions and feedback of each copy on that
copy's own records.

The observables differ from those of the joined text. Every copy brings its own, so
`from_stim(text) * 2` with one `OBSERVABLE_INCLUDE(0)` has two observables, while Stim adds both lines to
observable 0. Write a `REPEAT` block or join the texts to get one observable.

The circuit remembers its ancilla. When another circuit that it is joined to has data on that qubit,
the ancilla moves to a new last qubit. This holds for `+`, `+=`, `Program.append_circuit` and the
segments of `sdim.magic.BranchedCircuit`, and copies, pickles, `c * n`, `without_noise`, `scale_noise`
and shepherd's noise models keep the mark. Two circuits lose it:

- One in which you have added a gate on the ancilla's qubit, or removed one. The number of operations
  on the qubit tells. The qubit is data from then on and stays where it is, also in the instructions
  that the reader wrote.
- One that was written to a file, with `write_circuit` or as `to_stim` text, and read again.
"""
from __future__ import annotations

import math
import re
import warnings
from fractions import Fraction
from dataclasses import dataclass, field
from pathlib import Path

from . import _ancilla
from .circuit import Circuit

__all__ = ["StimInfo", "from_stim", "read_stim", "to_stim"]

# Exact decompositions of Stim's Clifford gates into sdim gates at q = 2, in the order they act.
# Found by breadth-first search over words of sdim gates and checked against stim.Tableau, signs
# included (tests/test_stim_io.py). One-qubit entries act on qubit 0, two-qubit entries name their
# qubits as (0,) or (0, 1) in the order of the Stim gate's targets.
ONE_QUBIT = {
    "I": (),
    "X": (("X", 0),),
    "Y": (("X", 0), ("Z", 0)),
    "Z": (("Z", 0),),
    "H": (("H", 0),),
    "H_XY": (("P_INV", 0), ("X", 0)),
    "H_YZ": (("P_INV", 0), ("H", 0), ("P", 0)),
    "H_NXY": (("P", 0), ("X", 0)),
    "H_NXZ": (("H", 0), ("X", 0), ("Z", 0)),
    "H_NYZ": (("P", 0), ("H", 0), ("P_INV", 0)),
    "S": (("P", 0),),
    "S_DAG": (("P_INV", 0),),
    "SQRT_X": (("H", 0), ("P", 0), ("H", 0)),
    "SQRT_X_DAG": (("H", 0), ("P_INV", 0), ("H", 0)),
    "SQRT_Y": (("H", 0), ("X", 0)),
    "SQRT_Y_DAG": (("H", 0), ("Z", 0)),
    "C_XYZ": (("P_INV", 0), ("H", 0)),
    "C_ZYX": (("H", 0), ("P", 0)),
    "C_NXYZ": (("P_INV", 0), ("H", 0), ("Z", 0)),
    "C_XNYZ": (("P", 0), ("H", 0)),
    "C_XYNZ": (("P", 0), ("H", 0), ("Z", 0)),
    "C_NZYX": (("H", 0), ("P", 0), ("X", 0)),
    "C_ZNYX": (("H", 0), ("P_INV", 0)),
    "C_ZYNX": (("H", 0), ("P_INV", 0), ("X", 0)),
}
TWO_QUBIT = {
    "CX": (("CNOT", (0, 1)),),
    "CY": (("P", (0,)), ("CZ", (0, 1)), ("CNOT", (0, 1))),
    "CZ": (("CZ", (0, 1)),),
    "XCX": (("H", (0,)), ("CNOT", (0, 1)), ("H", (0,))),
    "XCY": (("H", (0,)), ("P", (0,)), ("CZ", (0, 1)), ("CNOT", (0, 1)), ("H", (0,))),
    "XCZ": (("CNOT", (1, 0)),),
    "YCX": (("P_INV", (0,)), ("H", (0,)), ("CNOT", (0, 1)), ("H", (0,)), ("P", (0,))),
    "YCY": (("H", (0,)), ("P", (0,)), ("H", (0,)), ("CNOT", (0, 1)), ("H", (0,)), ("CNOT", (1, 0)), ("P", (0,))),
    "YCZ": (("P_INV", (0,)), ("CNOT", (1, 0)), ("P", (0,))),
    "SWAP": (("SWAP", (0, 1)),),
    "ISWAP": (("P", (0,)), ("P", (1,)), ("CZ", (0, 1)), ("SWAP", (0, 1))),
    "ISWAP_DAG": (("P_INV", (0,)), ("P_INV", (1,)), ("CZ", (0, 1)), ("SWAP", (0, 1))),
    "SQRT_XX": (("P_INV", (0,)), ("CNOT", (0, 1)), ("H", (0,)), ("P_INV", (0,)), ("CNOT", (0, 1))),
    "SQRT_XX_DAG": (("P", (0,)), ("CNOT", (0, 1)), ("H", (0,)), ("P", (0,)), ("CNOT", (0, 1))),
    "SQRT_YY": (("P", (0,)), ("CNOT", (1, 0)), ("Z", (0,)), ("H", (1,)), ("CNOT", (1, 0)), ("P", (0,))),
    "SQRT_YY_DAG": (("P", (0,)), ("Z", (1,)), ("CNOT", (1, 0)), ("H", (1,)), ("CNOT", (1, 0)), ("P_INV", (0,))),
    "SQRT_ZZ": (("P", (0,)), ("P", (1,)), ("CZ", (0, 1))),
    "SQRT_ZZ_DAG": (("P_INV", (0,)), ("P_INV", (1,)), ("CZ", (0, 1))),
    "CXSWAP": (("CNOT", (0, 1)), ("SWAP", (0, 1))),
    "SWAPCX": (("CNOT", (0, 1)), ("CNOT", (1, 0))),
    "CZSWAP": (("CZ", (0, 1)), ("SWAP", (0, 1))),
    "SWAPCZ": (("CZ", (0, 1)), ("SWAP", (0, 1))),
    "II": (),
}
_ALIASES = {
    "CNOT": "CX", "ZCX": "CX", "ZCY": "CY", "ZCZ": "CZ", "H_XZ": "H", "SQRT_Z": "S", "SQRT_Z_DAG": "S_DAG",
    "MZ": "M", "RZ": "R", "MRZ": "MR", "T_DAG": "T_INV", "CS_DAG": "CS_INV", "TPP_DAG": "TPP_INV",
    "SPP_DAG": "SPP_INV", "CORRELATED_ERROR": "E",
}
# The non-Clifford gates of xtim, written as the sdim gates of the same name.
_MAGIC_ONE = {"T": "T", "T_INV": "T_INV"}
_MAGIC_TWO = {"CS": "CS", "CS_INV": "CS_INV", "CH": "CH"}
# Instructions with a qudit meaning at odd q (see the module docstring).
_QUDIT_OK = {"H", "S", "S_DAG", "CX", "CZ", "SWAP", "X", "Z", "I", "M", "MX", "R", "RX", "MR", "MRX", "X_ERROR",
             "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "T", "T_INV", "CS", "CS_INV", "CCZ", "CH", "DETECTOR",
             "OBSERVABLE_INCLUDE", "REPEAT", "QUBIT_COORDS", "SHIFT_COORDS", "TICK", "I_ERROR", "II_ERROR"}
_REFUSED = {
    "HERALDED_ERASE": "heralded noise has no sdim noise gate",
    "HERALDED_PAULI_CHANNEL_1": "heralded noise has no sdim noise gate",
    "INPUT_QUBITS": "sdim circuits start in |0...0>",
    "PAULI_EXPECTATION": "sdim has no expectation columns",
    "IF": "sdim circuits have no IF blocks",
    "ELSE": "sdim circuits have no IF blocks",
}
# Stim's largest qubit index, and the sizes above which text is refused (module docstring).
_MAX_QUBIT = 2 ** 24 - 1
MAX_INSTRUCTIONS = 10 ** 8
MAX_OBSERVABLES = 10 ** 6
_PAULI_FACTOR = re.compile(r"(!?)([XYZ])(\d+)$")
_REC = re.compile(r"rec\[(-\d+)\]$")
_NO_ARGUMENTS = (ONE_QUBIT.keys() | TWO_QUBIT.keys() | _MAGIC_ONE.keys() | _MAGIC_TWO.keys()
                 | {"R", "RX", "RY", "CCZ", "TPP", "TPP_INV", "SPP", "SPP_INV", "TICK", "OUTPUT_QUBITS"})
_ONE_PROBABILITY = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
_MEASUREMENTS = {"M", "MX", "MY", "MR", "MRX", "MRY", "MPP", "MXX", "MYY", "MZZ", "MPAD"}
# A name with a tag right after it, NAME[tag], and a backslash in a tag that starts none of Stim's escapes.
_TAGGED = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\[([^\]]*)(\]?)")
_BAD_ESCAPE = re.compile(r"(?:[^\\]|\\[BCnr])*\\(?![BCnr])")
# The tags with which Tsim writes a gate that isn't Clifford on one of these, and what sdim reads for T.
_T_NAMES = {"S": "T", "S_DAG": "T_DAG", "SPP": "TPP", "SPP_INV": "TPP_DAG"}
_ROTATION_TAGS = ("R_X(", "R_Y(", "R_Z(", "R_PAULI(", "U3(")
_INSTRUCTION = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s*(.*)$")

# Products of one-qubit Paulis: _TIMES[(a, b)] = (k, c) with a b = i^k c, for a, b, c in I, X, Y, Z.
_TIMES = {}
for _a in "IXYZ":
    for _b in "IXYZ":
        if _a == "I" or _b == "I":
            _TIMES[(_a, _b)] = (0, _b if _a == "I" else _a)
        elif _a == _b:
            _TIMES[(_a, _b)] = (0, "I")
        else:
            _c = ({"X", "Y", "Z"} - {_a, _b}).pop()
            _TIMES[(_a, _b)] = (1 if (_a, _b) in (("X", "Y"), ("Y", "Z"), ("Z", "X")) else 3, _c)


def _multiply(factors):
    """The product of factors [(negated, letter, qubit)] in order, as (phase k, [(letter, qubit)]) with
    the product i^k times the listed Paulis (identity factors dropped, qubits in first-seen order).
    A negated factor adds 2 to k."""
    k, letters = 0, {}
    for negated, letter, q in factors:
        k += 2 * negated
        step, letters[q] = _TIMES[(letters.get(q, "I"), letter)]
        k += step
    return k % 4, [(letter, q) for q, letter in letters.items() if letter != "I"]



@dataclass
class StimInfo:
    """
    What a Stim circuit holds besides the sdim circuit.

    Attributes:
        num_qubits (int): The qubits of the Stim circuit. The sdim circuit has one more, the ancilla,
            when `ancilla` is not None.
        ancilla (int or None): The sdim qubit used by noisy and Pauli-product measurements, `MPAD`
            and correlated errors on three or more qubits.
        qubit_coords (dict): Qubit -> its coordinates (a tuple of floats), `SHIFT_COORDS` applied.
        detector_coords (list): The coordinates of each detector, in order, `SHIFT_COORDS` applied.
        output_qubits (dict): Register name -> its qubits, from xtim's `OUTPUT_QUBITS`.
        decisions (dict): Decision index k -> the absolute record index of xtim's `DECISION(k)`.
        num_measurements (int): The measurement records.
        num_detectors (int): The detectors.
        num_observables (int): The observables.
    """
    num_qubits: int = 0
    ancilla: int | None = None
    qubit_coords: dict = field(default_factory=dict)
    detector_coords: list = field(default_factory=list)
    output_qubits: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    num_measurements: int = 0
    num_detectors: int = 0
    num_observables: int = 0


class _Reader:
    """One pass over the unrolled instructions, collecting sdim ops."""

    def __init__(self, dimension: int):
        self.d = dimension
        self.ops = []                 # (name, control, target, params)
        self.max_qubit = -1
        self.uses_ancilla = False
        self.records = 0
        self.observables = {}         # k -> {record: coefficient}
        self.shift = []
        self.chain = []
        self.chain_line = 0
        self.info = StimInfo()

    # -- helpers -----------------------------------------------------------------------------
    def fail(self, line_no: int, message: str):
        raise ValueError(f"line {line_no}: {message}")

    def qubit(self, token: str, line_no: int) -> int:
        if not (token.isdigit() and token.isascii()):
            self.fail(line_no, f"expected a qubit index, got {token!r}")
        q = int(token) if len(token) < 1000 else _MAX_QUBIT + 1
        if q > self.max_qubit:
            if q > _MAX_QUBIT:
                self.fail(line_no, f"the qubit index {token[:40]} is above {_MAX_QUBIT}, the largest that Stim reads")
            self.max_qubit = q
        return q

    def emit(self, _gate, control=None, target=None, **params):
        # Don't retain an empty dict per gate while unrolling a REPEAT.
        self.ops.append((_gate, control, target, params or None))

    def ancilla(self):
        self.uses_ancilla = True
        return "ANC"

    def coords(self, args):
        values = list(args)
        for i, s in enumerate(self.shift[:len(values)]):
            values[i] += s
        return tuple(values)

    # Basis changes taking the Pauli `letter` on qubit q to Z, and back. At odd q, H_INV takes the
    # eigenvector of X with eigenvalue w^k to |k>, so that M after it gives the record of M_X, and H
    # undoes it (H is not its own inverse there: H^2 negates).
    def to_z(self, letter, q):
        if letter == "X":
            self.emit("H" if self.d == 2 else "H_INV", q)
        elif letter == "Y":
            self.emit("P_INV", q)
            self.emit("H", q)

    def from_z(self, letter, q):
        if letter == "X":
            self.emit("H", q)
        elif letter == "Y":
            self.emit("H", q)
            self.emit("P", q)

    def measure_product(self, factors, p, inverted):
        """Measures the product of factors [(letter, qubit)] onto the ancilla, with flip probability p."""
        a = self.ancilla()
        self.emit("RESET", a)
        for letter, q in factors:
            self.to_z(letter, q)
            self.emit("CNOT", q, a)
            self.from_z(letter, q)
        if inverted:
            self.emit("X", a)
        self.flip(a, "f", p)
        self.emit("M", a)
        self.records += 1

    def measure_one(self, letter, q, p, inverted):
        if p:
            self.measure_product([(letter, q)], p, inverted)
            return
        flip = {"Z": "X", "X": "Z", "Y": "Z"}[letter]
        if inverted:
            self.emit(flip, q)
        if letter == "Z":
            self.emit("M", q)
        elif letter == "X":
            self.emit("M_X", q)
        else:
            self.emit("P_INV", q)
            self.emit("M_X", q)
            self.emit("P", q)
        if inverted:
            self.emit(flip, q)
        self.records += 1

    def reset(self, letter, q):
        self.emit("RESET", q)
        if letter == "X":
            self.emit("H", q)
        elif letter == "Y":
            self.emit("H", q)
            self.emit("P", q)

    def _rotation_word(self, name, word, line_no):
        """Keep the original word unless an index needs decimal normalization."""
        parts = word.split("*")
        qubits = set()
        changed = False
        for i, part in enumerate(parts):
            match = _PAULI_FACTOR.fullmatch(part)
            if match is None:
                self.fail(line_no, f"expected a Pauli target such as X3 or !Z1, got {part!r}")
            index = match[3]
            q = int(index)
            qubits.add(q)
            if q > self.max_qubit:
                self.max_qubit = q
            if len(index) > 1 and index[0] == "0":
                parts[i] = f"{match[1]}{match[2]}{q}"
                changed = True
        # A malformed factor takes precedence over a duplicate.
        if len(qubits) != len(parts):
            self.fail(line_no, "a Pauli product names one qubit twice")
        self.emit(name, pauli="*".join(parts) if changed else word)

    def rotation(self, name, factors, line_no):
        """TPP / SPP: sdim's gate of the same name about the product of factors [(negated, letter, qubit)]."""
        qubits = [q for _, _, q in factors]
        if len(set(qubits)) != len(qubits):
            self.fail(line_no, "a Pauli product names one qubit twice")
        self.emit(name, pauli="*".join(f"{'!' if n else ''}{letter}{q}" for n, letter, q in factors))

    # -- instructions --------------------------------------------------------------------------
    def products(self, targets, line_no):
        """Splits Pauli-product targets (`X0*!Y1 Z2`) into products of (negated, letter, qubit)."""
        joined = " ".join(targets).replace(" * ", "*").replace("* ", "*").replace(" *", "*")
        products = []
        for word in joined.split():
            factors = []
            for part in word.split("*"):
                m = _PAULI_FACTOR.match(part)
                if m is None:
                    self.fail(line_no, f"expected a Pauli target such as X3 or !Z1, got {part!r}")
                inverted, letter, index = m.groups()
                q = int(index)
                if q > self.max_qubit:
                    self.max_qubit = q
                factors.append((1 if inverted else 0, letter, q))
            products.append(factors)
        return products

    def flush_chain(self):
        """Writes the pending E / ELSE_CORRELATED_ERROR chain as one noise channel."""
        chain, line_no = self.chain, self.chain_line
        self.chain = []
        support = sorted({q for _, factors in chain for _, _, q in factors})
        if len(chain) == 1:
            p, factors = chain[0]
            if not p:
                return
            if len(factors) == 1:
                self.pauli_error(factors[0][1], factors[0][2], p)
                return
            a = self.ancilla()
            self.emit("RESET", a)
            self.flip(a, "f", p)
            for _, letter, q in factors:
                if letter in ("Z", "Y"):
                    self.emit("CZ", a, q)
                if letter in ("X", "Y"):
                    self.emit("CNOT", a, q)
            return
        if len(support) > 2:
            self.fail(line_no, "an ELSE_CORRELATED_ERROR chain on more than two qubits is refused: its "
                               "alternatives are disjoint, and sdim's noise gates act on at most two qudits")
        words = {"X": "X", "Y": "XZ", "Z": "Z"}
        table = {}
        none_yet = 1.0
        for p, factors in chain:
            letters = {q: words[letter] for _, letter, q in factors}
            key = ",".join(letters.get(q, "I") for q in support)
            if p and any(letters.values()):
                table[key] = table.get(key, 0.0) + p * none_yet
            none_yet *= 1 - p
        if not table:
            return
        # p_k prod_{j<k} (1 - p_j) sums to at most 1 in exact arithmetic, but its rounded terms can
        # exceed 1 by an ulp: take that back from the largest entry, a step at a time.
        if sum(map(Fraction, table.values())) > 1 + Fraction(1, 10 ** 12):
            self.fail(line_no, f"the alternatives of this chain sum to {math.fsum(table.values())}, more than 1")
        big = max(table, key=table.get)
        while sum(map(Fraction, table.values())) > 1:
            table[big] = math.nextafter(table[big], 0.0)
        if len(support) == 1:
            self.emit("N1", support[0], pauli_probs=table)
        else:
            self.emit("N2", support[0], support[1], pauli_probs=table)

    def flip(self, q, channel, p):
        """X (channel 'f') or Z ('p') on qubit q with probability p. At q = 2 a probability above 1/2,
        beyond the full mixing of sdim's channel, is a one-entry Pauli table: it stays noise, so the
        noiseless values, and the detection events measured from them, are Stim's."""
        if self.d == 2 and p > 0.5:
            self.emit("N1", q, pauli_probs={"X" if channel == "f" else "Z": p})
        elif p:
            self.emit("N1", q, noise_channel=channel, prob=p)

    def pauli_error(self, letter, q, p):
        """The Pauli `letter` on qubit q with probability p, as a subgroup mechanism."""
        if letter == "X":
            self.flip(q, "f", p)
        elif letter == "Z":
            self.flip(q, "p", p)
        else:
            # S X S^dag = Y, so a flip between P_INV and P is a Y error.
            self.emit("P_INV", q)
            self.flip(q, "f", p)
            self.emit("P", q)

    def instruction(self, name, args, target_text, line_no):
        targets = target_text.split()
        d = self.d
        name = _ALIASES.get(name, name)
        if self.chain and name != "ELSE_CORRELATED_ERROR":
            self.flush_chain()
        if name in ("E", "ELSE_CORRELATED_ERROR"):
            if len(args) != 1:
                self.fail(line_no, f"{name} takes one probability")
            if not 0 <= args[0] <= 1:
                self.fail(line_no, f"{name}: a probability must lie in [0, 1], not {args[0]}")
            if name == "ELSE_CORRELATED_ERROR" and not self.chain:
                self.fail(line_no, "ELSE_CORRELATED_ERROR must follow E or another ELSE_CORRELATED_ERROR")
            factors = [f for product in self.products(targets, line_no) for f in product]
            if any(n for n, _, _ in factors):
                self.fail(line_no, f"{name} takes no inverted targets")
            # Paulis on one qubit multiply, as in Stim; the phase of an error does not matter.
            factors = [(0, letter, q) for letter, q in _multiply(factors)[1]]
            if name == "E":
                self.chain_line = line_no
            self.chain.append((args[0], factors))
            return
        if name in _REFUSED:
            self.fail(line_no, f"{name} is refused: {_REFUSED[name]}")
        # Skip the token scan when the prefix is absent. Embedded matches are not targets.
        if "sweep[" in target_text and any(t.startswith("sweep[") for t in targets):
            self.fail(line_no, f"{name}: sweep[k] targets are refused (sdim has no sweep bits)")
        if d != 2 and name not in _QUDIT_OK:
            self.fail(line_no, f"{name} is a qubit instruction: at d = {d} sdim reads only the instructions "
                               "with a qudit meaning (see sdim.stim_io)")
        if args and name in _NO_ARGUMENTS:
            self.fail(line_no, f"{name} takes no arguments")
        if name == "TICK":
            self.emit("TICK")
            return
        if name in ("QUBIT_COORDS",):
            for t in targets:
                self.info.qubit_coords[self.qubit(t, line_no)] = self.coords(args)
            return
        if name == "SHIFT_COORDS":
            if len(self.shift) < len(args):
                self.shift += [0.0] * (len(args) - len(self.shift))
            for i, a in enumerate(args):
                self.shift[i] += a
            return
        if name == "DETECTOR":
            if type(target_text) is str and len(targets) <= 2 and type(d) is int and d >= 2:
                # Keep both the mapping and the last key live through emit and coords
                # if a record callback returns anything other than a plain int.
                terms = None
                first = None
                for t in targets:
                    k = self.record(t, line_no)
                    if terms is None and type(k) is int:
                        if first is None:
                            first = k
                        continue
                    if terms is None:
                        terms = {} if first is None else {first: 1}
                    terms[k] = terms.get(k, 0) + 1
                if terms is not None:
                    self.emit("DETECTOR", expr=_expression(terms, d))
                elif not targets:
                    self.emit("DETECTOR", expr="0")
                elif len(targets) == 1:
                    self.emit("DETECTOR", expr=f"rec[{k}]")
                elif first == k:
                    self.emit("DETECTOR", expr="0" if d == 2 else f"2*rec[{k}]")
                elif first < k:
                    self.emit("DETECTOR", expr=f"rec[{first}] + rec[{k}]")
                else:
                    self.emit("DETECTOR", expr=f"rec[{k}] + rec[{first}]")
            else:
                terms = {}
                for t in targets:
                    k = self.record(t, line_no)
                    terms[k] = terms.get(k, 0) + 1
                self.emit("DETECTOR", expr=_expression(terms, d))
            self.info.detector_coords.append(self.coords(args))
            self.info.num_detectors += 1
            return
        if name == "OBSERVABLE_INCLUDE":
            if len(args) != 1 or args[0] < 0 or not args[0].is_integer():
                self.fail(line_no, "OBSERVABLE_INCLUDE takes one non-negative integer index")
            if args[0] >= MAX_OBSERVABLES:
                self.fail(line_no, f"the observable index {args[0]:.0f} makes more than {MAX_OBSERVABLES} "
                                   "observables; raise sdim.stim_io.MAX_OBSERVABLES to read it")
            obs = self.observables.setdefault(int(args[0]), {})
            for t in targets:
                if not t.startswith("rec["):
                    self.fail(line_no, "OBSERVABLE_INCLUDE with Pauli targets is refused: sdim observables "
                                       "read measurement records")
                k = self.records + self.record(t, line_no)
                obs[k] = obs.get(k, 0) + 1
            return
        if name == "OUTPUT_QUBITS":
            if not targets:
                self.fail(line_no, "OUTPUT_QUBITS needs a register name")
            qudits = [self.qubit(t, line_no) for t in targets[1:]]
            self.info.output_qubits[targets[0]] = qudits
            self.emit("OUTPUT_QUBITS", name=targets[0], qudits=qudits)
            return
        if name == "DECISION":
            if len(args) != 1 or len(targets) != 1 or args[0] < 0 or not args[0].is_integer():
                self.fail(line_no, "DECISION(k) takes a non-negative integer k and one record")
            record = self.record(targets[0], line_no)
            self.info.decisions[int(args[0])] = self.records + record
            self.emit("DECISION", index=int(args[0]), rec=record)
            return
        if name in ("I_ERROR", "II_ERROR"):
            for a in args:
                if not 0 <= a <= 1:
                    self.fail(line_no, f"{name}: a probability must lie in [0, 1], not {a}")
            if sum(args) > 1.0000001:       # Stim's tolerance
                self.fail(line_no, f"{name} probabilities sum to {sum(args)}, more than 1")
            # Read for their checks, and so that a qubit named only here is still a qubit.
            if name == "I_ERROR":
                for t in targets:
                    self.qubit(t, line_no)
            else:
                self.pairs(targets, line_no, name)
            return
        if name in ONE_QUBIT or name in TWO_QUBIT:
            if "rec[" in target_text and any(t.startswith("rec[") for t in targets):
                if name in ("CX", "CY", "CZ"):
                    self.feedback(name, targets, line_no)
                    return
                self.fail(line_no, f"{name} with a measurement-record control is refused: only Pauli "
                                   "feedback (CX, CY, CZ rec[-k] q) is supported")
            if name in ONE_QUBIT:
                word = ONE_QUBIT[name]
                if d != 2:
                    word = {"S": (("P", 0),), "S_DAG": (("P_INV", 0),)}.get(name, word)
                for t in targets:
                    q = self.qubit(t, line_no)
                    for g, _ in word:
                        self.emit(g, q)
            else:
                pairs = self.pairs(targets, line_no, name)
                for a, b in pairs:
                    qs = (a, b)
                    for g, idx in TWO_QUBIT[name]:
                        if len(idx) == 1:
                            self.emit(g, qs[idx[0]])
                        else:
                            self.emit(g, qs[idx[0]], qs[idx[1]])
            return
        if name in _MAGIC_ONE:
            for t in targets:
                self.emit(_MAGIC_ONE[name], self.qubit(t, line_no))
            return
        if name in _MAGIC_TWO:
            for a, b in self.pairs(targets, line_no, name):
                self.emit(_MAGIC_TWO[name], a, b)
            return
        if name == "CCZ":
            qs = [self.qubit(t, line_no) for t in targets]
            if len(qs) % 3:
                self.fail(line_no, "CCZ takes qubits in threes")
            for i in range(0, len(qs), 3):
                if len(set(qs[i:i + 3])) < 3:
                    self.fail(line_no, f"CCZ acts on three different qubits, not {qs[i:i + 3]}")
                self.emit("CCZ", qs[i], [qs[i + 1], qs[i + 2]])
            return
        if name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
            if len(targets) == 1 and type(targets[0]) is str and targets[0].isascii():
                self._rotation_word(name, targets[0], line_no)
                return
            for factors in self.products(targets, line_no):
                self.rotation(name, factors, line_no)
            return
        if name in _ONE_PROBABILITY and len(args) != 1:
            self.fail(line_no, f"{name} takes one probability, not {len(args)}")
        if name in _MEASUREMENTS and len(args) > 1:
            self.fail(line_no, f"{name} takes at most one probability (the flip of its record), not {len(args)}")
        if args and (name in _ONE_PROBABILITY or name in _MEASUREMENTS or name.startswith("PAULI_CHANNEL")):
            for a in args:
                if not 0 <= a <= 1:
                    self.fail(line_no, f"{name}: a probability must lie in [0, 1], not {args}")
        p = args[0] if args else 0.0
        if name in ("M", "MX", "MY", "MR", "MRX", "MRY"):
            letter = {"M": "Z", "MX": "X", "MY": "Y", "MR": "Z", "MRX": "X", "MRY": "Y"}[name]
            for t in targets:
                inverted = t.startswith("!")
                if inverted and self.d != 2:
                    self.fail(line_no, f"{name} {t}: an inverted record '!' is a qubit notion (1 - x) and is refused "
                                       "at odd q")
                q = self.qubit(t[1:] if inverted else t, line_no)
                self.measure_one(letter, q, p, inverted)
                if name.startswith("MR"):
                    self.reset(letter, q)
            return
        if name in ("R", "RX", "RY"):
            letter = {"R": "Z", "RX": "X", "RY": "Y"}[name]
            for t in targets:
                self.reset(letter, self.qubit(t, line_no))
            return
        if name in ("MPP", "MXX", "MYY", "MZZ"):
            if name == "MPP":
                products = self.products(targets, line_no)
            else:
                letter = name[1]
                products = []
                for a, b in self.pairs([t.lstrip("!") for t in targets], line_no, name):
                    products.append([(0, letter, a), (0, letter, b)])
                inv = [t.startswith("!") for t in targets]
                for i, prod in enumerate(products):
                    prod[0] = (int(inv[2 * i]) ^ int(inv[2 * i + 1]), prod[0][1], prod[0][2])
            for factors in products:
                # Paulis on one qubit multiply, as in Stim. The product must be Hermitian, +-P.
                k, paulis = _multiply(factors)
                if k % 2:
                    self.fail(line_no, f"{name}: the product is anti-Hermitian (i times a Pauli), so it is not "
                                       "an observable")
                negated = k // 2
                if not paulis:
                    # The product is +-I: its record is the constant `negated`, as MPAD writes it.
                    a = self.ancilla()
                    self.emit("RESET", a)
                    if negated:
                        self.emit("X", a)
                    self.flip(a, "f", p)
                    self.emit("M", a)
                    self.records += 1
                    continue
                self.measure_product(paulis, p, negated)
            return
        if name == "MPAD":
            for t in targets:
                if t not in ("0", "1"):
                    self.fail(line_no, "MPAD takes the values 0 and 1")
                a = self.ancilla()
                self.emit("RESET", a)
                if t == "1":
                    self.emit("X", a)
                self.flip(a, "f", p)
                self.emit("M", a)
                self.records += 1
            return
        if name in ("X_ERROR", "Z_ERROR", "Y_ERROR", "DEPOLARIZE1"):
            # The qubits are read even at p = 0, so that a qubit named only here is still a qubit.
            qs = [self.qubit(t, line_no) for t in targets]
            if name == "DEPOLARIZE1" and p > 1 - 1 / d ** 2:
                self.fail(line_no, f"DEPOLARIZE1({p}) is above full mixing (1 - 1/q^2 = {1 - 1 / d ** 2})")
            if name != "DEPOLARIZE1" and d != 2 and p > 1 - 1 / d:
                self.fail(line_no, f"{name}({p}) is above full mixing at q = {d} (1 - 1/q); only q = 2 reads "
                                   "a flip probability above it")
            if p == 0:
                return
            for q in qs:
                if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
                    self.pauli_error(name[0], q, p)
                else:
                    self.emit("N1", q, noise_channel="d", prob=p)
            return
        if name == "DEPOLARIZE2":
            pairs = self.pairs(targets, line_no, name)
            if p > 1 - 1 / d ** 4:
                self.fail(line_no, f"DEPOLARIZE2({p}) is above full mixing (1 - 1/q^4 = {1 - 1 / d ** 4})")
            if p == 0:
                return
            for a, b in pairs:
                self.emit("N2", a, b, prob=p)
            return
        if name == "PAULI_CHANNEL_1":
            if len(args) != 3:
                self.fail(line_no, "PAULI_CHANNEL_1 takes three probabilities")
            if sum(args) > 1 + 1e-12:
                self.fail(line_no, f"PAULI_CHANNEL_1 probabilities sum to {sum(args)}, more than 1")
            table = {k: v for k, v in zip(("X", "XZ", "Z"), args) if v}
            qs = [self.qubit(t, line_no) for t in targets]
            if table:
                for q in qs:
                    self.emit("N1", q, pauli_probs=dict(table))
            return
        if name == "PAULI_CHANNEL_2":
            if len(args) != 15:
                self.fail(line_no, "PAULI_CHANNEL_2 takes fifteen probabilities")
            words = ("I", "X", "XZ", "Z")
            keys = [f"{a},{b}" for a in words for b in words][1:]
            if sum(args) > 1 + 1e-12:
                self.fail(line_no, f"PAULI_CHANNEL_2 probabilities sum to {sum(args)}, more than 1")
            table = {k: v for k, v in zip(keys, args) if v}
            pairs = self.pairs(targets, line_no, name)
            if table:
                for a, b in pairs:
                    self.emit("N2", a, b, pauli_probs=dict(table))
            return
        self.fail(line_no, f"unknown or unsupported instruction {name}")

    def pairs(self, targets, line_no, name):
        qs = [self.qubit(t, line_no) for t in targets]
        if len(qs) % 2:
            self.fail(line_no, f"{name} takes qubits in pairs")
        out = []
        for i in range(0, len(qs), 2):
            if qs[i] == qs[i + 1]:
                self.fail(line_no, f"{name} acts on qubit {qs[i]} twice")
            out.append((qs[i], qs[i + 1]))
        return out

    def record(self, token, line_no):
        """The lookback k < 0 of a target rec[k], a record that exists here."""
        if (type(token) is str and token.startswith("rec[-") and token[-1] == "]"
                and (digits := token[5:-1]).isdecimal()):
            k = -int(digits)
        else:
            m = _REC.match(token)
            if m is None:
                self.fail(line_no, f"expected a measurement record rec[-k], got {token!r}")
            k = int(m.group(1))
        if k >= 0 or -k > self.records:
            self.fail(line_no, f"{token} refers to a record that does not exist ({self.records} so far)")
        return k

    def feedback(self, name, targets, line_no):
        if len(targets) % 2:
            self.fail(line_no, f"{name} takes targets in pairs")
        for i in range(0, len(targets), 2):
            control, target = targets[i], targets[i + 1]
            if control.startswith("rec[") and target.startswith("rec["):
                self.fail(line_no, f"{name} between two records is refused")
            if target.startswith("rec["):
                if name != "CZ":
                    self.fail(line_no, f"{name} with the record as target is refused")
                control, target = target, control
            if not control.startswith("rec["):
                q, t = self.qubit(control, line_no), self.qubit(target, line_no)
                if q == t:
                    self.fail(line_no, f"{name} acts on qubit {q} twice")
                for g, idx in TWO_QUBIT[name]:
                    qs = (q, t)
                    self.emit(g, qs[idx[0]], *([qs[idx[1]]] if len(idx) == 2 else []))
                continue
            k = self.record(control, line_no)
            self.emit("_FEEDBACK", self.qubit(target, line_no), None, pauli=name[1], record=k)


def _expression(terms: dict, d: int) -> str:
    """An sdim expression for sum_k c_k rec[k], or '0'."""
    parts = []
    for k in sorted(terms):
        c = terms[k] % d
        if c:
            parts.append(f"rec[{k}]" if c == 1 else f"{c}*rec[{k}]")
    return " + ".join(parts) if parts else "0"


def _parse_args(text: str | None, line_no: int):
    if text is None:
        return []
    try:
        # Stim treats empty fields in parentheses as zero, including the one in ().
        if "," not in text:
            return [float(text) if text.strip() else 0.0]
        return [float(x) if x.strip() else 0.0 for x in text.split(",")]
    except ValueError:
        raise ValueError(f"line {line_no}: bad arguments ({text})") from None


def _without_tag(line: str, line_no: int) -> str:
    """The line without the tag of its instruction, NAME[tag](...) as NAME(...). A tag can hold a '#'."""
    match = _TAGGED.match(line)
    if match is None:
        return line
    name, tag, closed = match.groups()
    if not closed:
        raise ValueError(f"line {line_no}: the tag of {name} has no closing ']'")
    if _BAD_ESCAPE.match(tag):
        raise ValueError(f"line {line_no}: the tag of {name} has a backslash that is none of \\B, \\C, \\n and \\r")
    rest = line[match.end():]
    if rest and rest[0] not in " \t(#":
        raise ValueError(f"line {line_no}: expected a space after the tag of {name}, got {rest[0]!r}")
    gate = _ALIASES.get(name.upper(), name.upper())
    if tag == "T" and gate in _T_NAMES:
        raise ValueError(f"line {line_no}: {name}[T] stands for a gate that isn't Clifford, "
                         f"write {_T_NAMES[gate]} for it")
    if tag.startswith(_ROTATION_TAGS) and (gate == "I" or gate in _T_NAMES):
        raise ValueError(f"line {line_no}: {name}[{tag}] stands for a gate that isn't Clifford, and sdim reads no "
                         "instruction for it")
    return name + rest


def _lines(text: str):
    """(line number, instruction text) with REPEAT blocks unrolled."""
    raw = []
    for no, line in enumerate(text.splitlines(), start=1):
        if "[" in line:
            line = _without_tag(line, no)
        s = line.split("#", 1)[0].strip()
        if s:
            raw.append((no, s))

    # Without braces there are no blocks to validate or unroll.
    if type(text) is str and "{" not in text and "}" not in text:
        return iter(raw)

    def block(i, opened):
        # `opened` is the line number of the REPEAT whose body this is, or None at the top level.
        # Returns the nodes, the next position and the number of instructions once unrolled.
        out, size = [], 0
        while i < len(raw):
            no, s = raw[i]
            if s == "}":
                if opened is None:
                    raise ValueError(f"line {no}: unmatched '}}'")
                return out, i + 1, max(size, 1)
            m = re.match(r"REPEAT\s+(\d+)\s*\{$", s)
            if m:
                count = int(m.group(1)) if len(m.group(1)) < 1000 else 10 ** 1000
                if count == 0:
                    raise ValueError(f"line {no}: REPEAT count must be positive")
                body, i, unrolled = block(i + 1, no)
                size += count * unrolled
                if size > MAX_INSTRUCTIONS:
                    raise ValueError(f"line {no}: the REPEAT blocks unroll to more than {MAX_INSTRUCTIONS} "
                                     "instructions; raise sdim.stim_io.MAX_INSTRUCTIONS to read them")
                out.append(("REPEAT", count, body, no))
                continue
            if s.startswith("IF") and s.endswith("{"):
                raise ValueError(f"line {no}: IF blocks are refused: sdim circuits have no IF blocks")
            if s.endswith("{"):
                raise ValueError(f"line {no}: unknown block {s!r}")
            out.append((no, s))
            size += 1
            i += 1
        if opened is not None:
            raise ValueError(f"line {opened}: REPEAT block is not closed by '}}'")
        return out, i, size

    try:
        tree, _, _ = block(0, None)
    except RecursionError:
        raise ValueError("REPEAT blocks are nested too deep to read") from None

    def walk(nodes):
        for node in nodes:
            if node[0] == "REPEAT":
                _, count, body, _ = node
                for _ in range(count):
                    yield from walk(body)
            else:
                yield node

    return walk(tree)


def from_stim(text: str, dimension: int = 2, *, return_info: bool = False):
    """
    Reads Stim circuit text, with xtim's extra instructions, into an sdim Circuit.

    See the module docstring for what each instruction becomes. Every instruction becomes sdim gates
    that act as the same operator up to a global phase and give the same records in the same order, so
    detectors, observables and their laws are those of the Stim circuit.

    Args:
        text (str): The circuit text.
        dimension (int): The qudit dimension, 2 by default. At an odd prime only the instructions with
            a qudit meaning are read (module docstring).
        return_info (bool): Also return a `StimInfo` with coordinates, `OUTPUT_QUBITS`, `DECISION`s and
            the ancilla.

    Returns:
        Circuit, or (Circuit, StimInfo) with `return_info`.

    Raises:
        ValueError: If the dimension is not a prime, and for a refused or malformed instruction, with
            its line number.
    """
    from .gatedata import _is_prime_dimension

    if isinstance(dimension, bool) or not _is_prime_dimension(int(dimension)):
        raise ValueError(f"from_stim reads a circuit at a prime dimension q (2, 3, 5, ...), not {dimension!r}")
    reader = _Reader(int(dimension))
    # Flat strings need no numbered line buffer. Keep block validation and
    # custom splitlines callbacks eager on the original route.
    flat = type(text) is str and "{" not in text and "}" not in text
    lines = enumerate(text.splitlines(), start=1) if flat else _lines(text)
    no = 0
    try:
        for no, s in lines:
            if flat:
                if "[" in s:
                    s = _without_tag(s, no)
                if "#" in s:
                    s = s.split("#", 1)[0]
                s = s.strip()
                if not s:
                    continue
            # An ASCII identifier followed by a space or end of line is the
            # complete name. Keep attached arguments and unusual syntax on the
            # general grammar, which also accepts targets without a separator.
            if type(s) is str and "(" not in s:
                name, _, rest = s.partition(" ")
                if name.isascii() and name.isidentifier():
                    reader.instruction(name.upper(), [], rest, no)
                    continue
            m = _INSTRUCTION.match(s)
            if m is None:
                raise ValueError(f"line {no}: cannot read {s!r}")
            name, args, rest = m.groups()
            reader.instruction(name.upper(), _parse_args(args, no), rest, no)
    except ValueError as error:
        # A few errors come from conversions and gate checks that do not know the line.
        if str(error).startswith("line "):
            raise
        raise ValueError(f"line {no}: {error}") from error
    if reader.chain:
        reader.flush_chain()
    n_stim = reader.max_qubit + 1
    for qs in reader.info.output_qubits.values():
        n_stim = max([n_stim] + [q + 1 for q in qs])
    ancilla = n_stim if reader.uses_ancilla else None
    circuit = Circuit(max(n_stim + (1 if reader.uses_ancilla else 0), 1), int(dimension))
    ancilla_uses = 0
    for name, control, target, params in reader.ops:
        ancilla_uses += control == "ANC" or target == "ANC"
        if control == "ANC":
            control = ancilla
        if target == "ANC":
            target = ancilla
        if name == "_FEEDBACK":
            _add_feedback(circuit, control, params["pauli"], params["record"])
        elif name == "CCZ":
            circuit.add_gate("CCZ", [control] + list(target))
        elif params is None:
            if target is not None:
                circuit.add_gate(name, control, target)
            elif control is not None:
                circuit.add_gate(name, control)
            else:
                circuit.add_gate(name)
        elif target is None and control is None:
            circuit.add_gate(name, **params)
        elif target is None:
            circuit.add_gate(name, control, **params)
        else:
            circuit.add_gate(name, control, target, **params)
    for k in range(max(reader.observables, default=-1) + 1):
        # Collected by absolute index, since the lines stand at different places.
        terms = {record - reader.records: c for record, c in reader.observables.get(k, {}).items()}
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=_expression(terms, int(dimension)))
    info = reader.info
    info.num_qubits = n_stim
    info.ancilla = ancilla
    if ancilla is not None:
        _ancilla.mark(circuit, ancilla, ancilla_uses)
    info.num_measurements = reader.records
    info.num_observables = max(reader.observables, default=-1) + 1
    return (circuit, info) if return_info else circuit


def _add_feedback(circuit: Circuit, qubit: int, pauli: str, record: int) -> None:
    """Pauli feedback `C<pauli> rec[k] qubit`, k < 0 counting back from the gate."""
    name = {"X": "CNOT", "Z": "CZ", "Y": "CY"}[pauli]
    try:
        circuit.add_gate(name, f"rec[{record}]", qubit)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Pauli feedback {name} rec[{record}] {qubit}: this sdim has no record-controlled "
                         f"gates ({error})") from None


def read_stim(path, dimension: int = 2, *, return_info: bool = False):
    """
    Reads a Stim circuit file (UTF-8) with `from_stim`.

    Args:
        path (str or Path): The file.
        dimension (int): As `from_stim`.
        return_info (bool): As `from_stim`.

    Returns:
        As `from_stim`.
    """
    return from_stim(Path(path).read_text(encoding="utf-8"), dimension, return_info=return_info)


_ONE_OUT = {"H": "H", "H_INV": "H", "P": "S", "P_INV": "S_DAG", "X": "X", "X_INV": "X", "Z": "Z", "Z_INV": "Z",
            "M": "M", "M_X": "MX", "RESET": "R", "T": "T", "T_INV": "T_DAG"}
_TWO_OUT = {"CNOT": "CX", "CNOT_INV": "CX", "CZ": "CZ", "CZ_INV": "CZ", "SWAP": "SWAP", "CS": "CS",
            "CS_INV": "CS_DAG", "CH": "CH"}


def _format_probability(p: float) -> str:
    return repr(float(p))


def _coords_text(coords) -> str:
    """Coordinates as Stim writes them: integral values without a decimal point."""
    return ", ".join(str(int(x)) if float(x).is_integer() else repr(float(x)) for x in coords)


def to_stim(circuit: Circuit, info: StimInfo | None = None) -> str:
    """
    Writes an sdim circuit at q = 2 as Stim text, with xtim's names for the non-Clifford gates.

    Each sdim gate becomes the Stim gate of the same operator: `P` is `S`, `M_X` is `MX`, `RESET` is
    `R`, `T_INV` is `T_DAG`, `CNOT_INV`, `CZ_INV`, `X_INV`, `Z_INV` and `H_INV` are their own inverses at
    q = 2, and `MUL` (only the identity at q = 2) is left out. `CCZ`, `CS`, `CH`, `TPP`, `SPP` and their
    inverses keep xtim's and Stim's names, and a record-controlled Pauli is `CX`, `CZ` or `CY rec[-k] q`. `N1` and `N2` become `X_ERROR`,
    `Z_ERROR`, `DEPOLARIZE1`, `DEPOLARIZE2`, `PAULI_CHANNEL_1` or `PAULI_CHANNEL_2` with the same law.
    Each detector and observable becomes `DETECTOR` or `OBSERVABLE_INCLUDE` over the records with an odd
    coefficient. Observables are written at the end of the text, which Stim reads the same way.

    An sdim circuit holds no coordinates, so without `info` the text has no `QUBIT_COORDS` and its
    detectors have none. With the `StimInfo` that `from_stim(text, return_info=True)` returned, the
    qubit coordinates come first as `QUBIT_COORDS` and each detector carries its coordinates, with
    `SHIFT_COORDS` already applied, so Stim reads the same coordinates as from the original text.
    A circuit that was joined or repeated after it was read has more detectors than its `info`. Those
    after the last one of `info` are written without coordinates, with a UserWarning.

    Args:
        circuit (Circuit): A circuit of dimension 2.
        info (StimInfo, optional): The coordinates to write. Defaults to None, no coordinates.

    Returns:
        str: The Stim text, one instruction per line.

    Raises:
        ValueError: If q is not 2, or for a gate with no Stim form (`N2` with `prob_dist` other than a
            Pauli channel is written as `PAULI_CHANNEL_2`, so every noise gate has one).
    """
    from ._random import unread_draws
    from .program import Program
    from .dem import _detector_coefficients

    if int(circuit.dimension) != 2:
        raise ValueError(f"to_stim writes circuits of dimension 2, not {circuit.dimension}")
    n = circuit.num_qudits
    _, _, detector_info = Program._build_ir([_without_magic(circuit)], 1, rng=unread_draws())
    dets, obs, _, _ = _detector_coefficients(detector_info, 2)
    lines = []
    if info is not None:
        for qubit in sorted(info.qubit_coords):
            lines.append(f"QUBIT_COORDS({_coords_text(info.qubit_coords[qubit])}) {qubit}")
    det_coords = list(info.detector_coords) if info is not None else []
    if any(det_coords) and len(dets) > len(det_coords):
        warnings.warn(f"to_stim: the circuit has {len(dets)} detectors and info describes {len(det_coords)}. "
                      "The detectors after those are written without coordinates.", UserWarning, stacklevel=2)
    records = 0
    det_i = 0
    for instr in circuit.operations:
        name = instr.name
        q = instr.qudit_index
        t = instr.target_index
        if q is not None and q < 0:
            q += n
        if t is not None and not isinstance(t, (list, tuple)) and t < 0:
            t += n
        params = instr.params or {}
        if name in ("I", "MUL"):
            continue
        if name == "TICK":
            lines.append("TICK")
        elif name == "DETECTOR":
            coeffs = dets[det_i]
            coords = det_coords[det_i] if det_i < len(det_coords) and det_coords[det_i] else None
            det_i += 1
            targets = " ".join(f"rec[{k - records}]" for k in sorted(coeffs) if coeffs[k] % 2)
            head = f"DETECTOR({_coords_text(coords)})" if coords else "DETECTOR"
            lines.append(f"{head} {targets}".rstrip())
        elif name == "LOGICAL_OBSERVABLE":
            continue
        elif name in _ONE_OUT:
            lines.append(f"{_ONE_OUT[name]} {q}")
            if name in ("M", "M_X"):
                records += 1
        elif name in _TWO_OUT:
            lines.append(f"{_TWO_OUT[name]} {q} {t}")
        elif name == "CCZ":
            lines.append("CCZ " + " ".join(str(int(x) % n) for x in params["qudits"]))
        elif name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
            lines.append(f"{name.replace('_INV', '_DAG')} {params['pauli']}")
        elif name == "OUTPUT_QUBITS":
            lines.append(f"OUTPUT_QUBITS {params['name']} " + " ".join(str(int(x) % n) for x in params["qudits"]))
        elif name == "DECISION":
            k = int(params["rec"])
            lines.append(f"DECISION({int(params['index'])}) rec[{k if k < 0 else k - records}]")
        elif name == "FEEDBACK":
            k = int(params["rec"])
            rel = k if k < 0 else k - records
            gate = {"X": "CX", "X_INV": "CX", "Z": "CZ", "Z_INV": "CZ", "Y": "CY"}[params["pauli"]]
            lines.append(f"{gate} rec[{rel}] {q}")
        elif name == "N1":
            lines.append(_noise1(params, q))
        elif name == "N2":
            lines.append(_noise2(params, q, t))
        else:
            raise ValueError(f"to_stim: {name} has no Stim form")
    for k, coeffs in enumerate(obs):
        targets = " ".join(f"rec[{k2 - records}]" for k2 in sorted(coeffs) if coeffs[k2] % 2)
        lines.append(f"OBSERVABLE_INCLUDE({k}) {targets}".rstrip())
    return "\n".join(lines) + "\n"


def _without_magic(circuit: Circuit) -> Circuit:
    """The circuit without its non-Clifford gates, for reading the detector expressions."""
    from . import gatedata
    import copy

    # Gates that only sdim.magic runs add no records, so leaving them out keeps every record index.
    magic_only = getattr(gatedata, "_MAGIC_ONLY_GATE_IDS", gatedata.NON_CLIFFORD_GATE_IDS)
    out = copy.copy(circuit)
    out.operations = [op for op in circuit.operations if op.gate_id not in magic_only]
    return out


def _noise1(params: dict, q: int) -> str:
    table = params.get("pauli_probs")
    if table is None:
        channel = params.get("noise_channel", params.get("channel", "d"))
        p = _format_probability(params.get("prob", 0.01))
        return {"d": f"DEPOLARIZE1({p}) {q}", "f": f"X_ERROR({p}) {q}", "p": f"Z_ERROR({p}) {q}"}[channel]
    px = py = pz = 0.0
    for key, value in table.items():
        a, b = (1 if key[0] else 0), (1 if key[1] else 0)
        if (a, b) == (1, 0):
            px += value
        elif (a, b) == (1, 1):
            py += value
        elif (a, b) == (0, 1):
            pz += value
    return f"PAULI_CHANNEL_1({_format_probability(px)}, {_format_probability(py)}, {_format_probability(pz)}) {q}"


def _noise2(params: dict, a: int, b: int) -> str:
    table = params.get("pauli_probs")
    if table is None and params.get("prob_dist") is None:
        return f"DEPOLARIZE2({_format_probability(params.get('prob', 0.01))}) {a} {b}"
    probs = [0.0] * 16
    if table is not None:
        items = table.items()
    else:
        dist = params["prob_dist"]
        items = []
        for idx, value in enumerate(dist):
            x1, z1, x2, z2 = (idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
            items.append(((x1, z1, x2, z2), value))
    order = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}   # I, X, Y, Z
    for key, value in items:
        bits = tuple(1 if k else 0 for k in key)
        index = 4 * order[bits[0:2]] + order[bits[2:4]]
        if index:
            probs[index] += value
    return f"PAULI_CHANNEL_2({', '.join(_format_probability(p) for p in probs[1:])}) {a} {b}"


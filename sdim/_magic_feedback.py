"""
Paulis controlled by measurement records in `sdim.magic` (section 18 of `sdim/tableau/MAGIC.md`).

A record-controlled Pauli applies X^(c m) or Z^(c m) to a qudit, with m the value of an earlier
record in Z_q and c a fixed power: xtim's `CX rec[-k] q` and `CZ rec[-k] q` at q = 2, and their
qudit versions at every q. `CY rec[-k] q` applies both. In the normal form of section 1.4 of the
note the record is a fresh qudit in the computational basis, and the Pauli is a coherent CNOT^c or
CZ^c from that qudit. The backward sweep follows it as a read of the record: every target with a
component on the controlled qudit gains a read of the record, which the sweep applies when it
reaches the measurement (the M rule of event 1 of section 5.1). `_magic_kernel` does this with one
map per record that some feedback reads (op codes `_FEEDBACK_X` and `_FEEDBACK_Z`).

The front end is `Circuit.add_gate("CNOT", "rec[-1]", q)` and the like (`CNOT_INV`, `CZ`,
`CZ_INV`, `CY`), the gate `FEEDBACK`, with the controlled qudit as `qudit_index` and the parameters
`rec` (k < 0 counts back from the records before the gate, k >= 0 is the absolute record k, as in
DETECTOR expressions) and `pauli`. `sdim.gatedata.feedback_label` gives the Weyl label (x, z) that
the gate applies once per unit of the record. `read` turns one such instruction into sweep ops, and
`splice` puts them into the op list of `_Sweep`.
"""

from __future__ import annotations

import numpy as np

_M, _M_X = 14, 15
_FEEDBACK_X_OP, _FEEDBACK_Z_OP = 1001, 1002
# The gate id of FEEDBACK in sdim.gatedata.
FEEDBACK_GATE_ID = 33


def read(instr, records_before: int, n_qudits: int, d: int) -> list:
    """
    The ops of one record-controlled Pauli: (op code, record, controlled qudit, power) per op.

    A label (x, z) gives an X op of power x and a Z op of power z. The Weyl operator of m (x, z)
    is X^(m x) Z^(m z) times a phase that depends on m only. That phase acts on the record qudit
    of the normal form, which is only a control and is measured in its computational basis, so it
    changes no law (section 18 of the note).

    Args:
        instr: The FEEDBACK instruction.
        records_before (int): The number of M and M_X records before it.
        n_qudits (int): The number of qudits. A negative qudit counts back from the end.
        d (int): The prime dimension.

    Raises:
        ValueError: If the record is not in the circuit, as for a DETECTOR that reads a missing record,
            or the Pauli is not one that FEEDBACK applies.
        IndexError: If the qudit is not in the circuit.
    """
    from .gatedata import feedback_label

    params = instr.params or {}
    record = params.get("rec")
    if isinstance(record, bool) or not isinstance(record, (int, np.integer)):
        raise ValueError(f"FEEDBACK needs an integer record rec[k], not {record!r}")
    record = int(record)
    absolute = records_before + record if record < 0 else record
    if not 0 <= absolute < records_before:
        if records_before == 0:
            available = "no measurement (M or M_X) comes before it"
        else:
            available = (f"only {records_before} measurement{'s' if records_before != 1 else ''} (M or M_X) "
                         f"{'come' if records_before != 1 else 'comes'} before it")
        raise ValueError(f"FEEDBACK refers to rec[{record}], but {available}.")
    pauli = params.get("pauli")
    try:
        x, z = feedback_label(pauli, d)
    except KeyError:
        raise ValueError(f"FEEDBACK applies X, X_INV, Z, Z_INV or Y, not {pauli!r}") from None
    q = instr.qudit_index
    if q is None or not -n_qudits <= q < n_qudits:
        raise IndexError(f"FEEDBACK acts on qudit {q}, but the circuit has {n_qudits} qudits")
    q = int(q) % n_qudits
    ops = []
    if x:
        ops.append((_FEEDBACK_X_OP, absolute, q, x))
    if z:
        ops.append((_FEEDBACK_Z_OP, absolute, q, z))
    return ops


def insert_ops(columns, before, values):
    """Insert ops in circuit order, sharing the same placement across the six IR columns."""
    size = len(columns[0]) + len(before)
    # Equal positions are consecutive rotations of the same decomposition.
    at = np.asarray(before, dtype=np.int64) + np.arange(len(before), dtype=np.int64)
    kept = np.ones(size, dtype=bool)
    kept[at] = False
    result = []
    for column, value in zip(columns, values, strict=True):
        out = np.empty(size, dtype=np.int64)
        out[kept] = column
        out[at] = value
        result.append(out)
    return tuple(result)


def splice(gid, qa, qb, mul_a, mul_inv, instruction, feedback, d: int) -> tuple:
    """
    Puts the ops of the record-controlled Paulis into the op list of `_Sweep`.

    Args:
        gid, qa, qb, mul_a, mul_inv, instruction: The op list, T gates included.
        feedback (list): Per record-controlled Pauli, (position in the op list, instruction
            index, ops of `read`), in circuit order. The position counts the ops before it.
        d (int): The prime dimension.

    Returns:
        tuple: The arrays (gid, qa, qb, mul_a, mul_inv, instruction) with the feedback ops in place.
            A feedback op has the controlled qudit in qa, the slot of its record in qb and its power
            in mul_a. The M or M_X op of a record that some feedback reads has its slot in qb.
    """
    slot_of: dict = {}
    at, fields = [], []
    for position, index, ops in feedback:
        for op, record, q, power in ops:
            slot = slot_of.setdefault(record, len(slot_of))
            at.append(position)
            fields.append((op, q, slot, power, 1, index))
    if not at:
        return gid, qa, qb, mul_a, mul_inv, instruction
    gid, qa, qb, mul_a, mul_inv, instruction = insert_ops(
        (gid, qa, qb, mul_a, mul_inv, instruction), at, zip(*fields))
    meas = np.flatnonzero((gid == _M) | (gid == _M_X))
    for record, slot in slot_of.items():
        qb[meas[record]] = slot
    return gid, qa, qb, mul_a, mul_inv, instruction

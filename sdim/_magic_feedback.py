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

The front end that puts these instructions into a `Circuit` belongs to `sdim.gatedata` and
`Circuit.add_gate`. This module reads them, as instructions whose gate id is `FEEDBACK_X`,
`FEEDBACK_Y` or `FEEDBACK_Z`, with the controlled qudit as `qudit_index` and, in `params`, the
record as `record` (a negative offset, -1 for the latest record, as in `rec[-1]`) and the power
`power` (default 1). `splice` puts their ops into the op list of `_Sweep`.
"""

from __future__ import annotations

import numpy as np

_M, _M_X = 14, 15
_FEEDBACK_X_OP, _FEEDBACK_Z_OP = 1001, 1002
# Gate ids of the record-controlled Paulis, as `_Sweep` reads them. FEEDBACK_Y applies both.
FEEDBACK_X, FEEDBACK_Z, FEEDBACK_Y = 1001, 1002, 1003
FEEDBACK_GATE_IDS = (FEEDBACK_X, FEEDBACK_Z, FEEDBACK_Y)


def is_feedback(instr) -> bool:
    """Whether an instruction is a Pauli controlled by a record."""
    return instr.gate_id in FEEDBACK_GATE_IDS


def read(instr, records_before: int, n_qudits: int, d: int) -> list:
    """
    The ops of one record-controlled Pauli: (op code, record, controlled qudit, power) per op.

    Args:
        instr: The instruction.
        records_before (int): The number of M and M_X records before it.
        n_qudits (int): The number of qudits. A negative qudit counts back from the end.
        d (int): The prime dimension.

    Raises:
        IndexError: If the record or the qudit is not in the circuit.
        TypeError: If the record or the power is not an integer.
    """
    params = instr.params or {}
    record = params.get("record")
    power = params.get("power", 1)
    if isinstance(record, bool) or not isinstance(record, (int, np.integer)):
        raise TypeError(f"a record-controlled Pauli needs an integer record offset, not {record!r}")
    if isinstance(power, bool) or not isinstance(power, (int, np.integer)):
        raise TypeError(f"a record-controlled Pauli needs an integer power, not {power!r}")
    if not -records_before <= int(record) < 0:
        raise IndexError(f"a record-controlled Pauli reads rec[{int(record)}], but {records_before} records come "
                         "before it")
    q = instr.qudit_index
    if q is None or not -n_qudits <= q < n_qudits:
        raise IndexError(f"a record-controlled Pauli acts on qudit {q}, but the circuit has {n_qudits} qudits")
    q = int(q) % n_qudits
    absolute = records_before + int(record)
    power = int(power) % d
    kinds = {FEEDBACK_X: (_FEEDBACK_X_OP,), FEEDBACK_Z: (_FEEDBACK_Z_OP,),
             FEEDBACK_Y: (_FEEDBACK_X_OP, _FEEDBACK_Z_OP)}[instr.gate_id]
    return [(op, absolute, q, power) for op in kinds]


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
    cols = [np.array(c, dtype=np.int64) for c in zip(*fields)]
    at = np.array(at, dtype=np.int64)
    gid, qa, qb, mul_a, mul_inv, instruction = (np.insert(a, at, c) for a, c in
                                                 zip((gid, qa, qb, mul_a, mul_inv, instruction), cols))
    meas = np.flatnonzero((gid == _M) | (gid == _M_X))
    for record, slot in slot_of.items():
        qb[meas[record]] = slot
    return gid, qa, qb, mul_a, mul_inv, instruction

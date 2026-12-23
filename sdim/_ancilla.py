"""
The ancilla of a circuit that sdim.stim_io.from_stim read, and where it goes when circuits are joined.

`from_stim` measures through one ancilla qudit, the qudit after the last one of its text. In a circuit
that is joined to a wider one this index can be a data qudit. So such a circuit carries two private
attributes, which no other circuit has:

- `_ancilla`, the index of the ancilla.
- `_ancilla_uses`, a tuple (uses, length): how many operations acted on it when the mark was set, and the
  length of `operations` then, or None where that is not known.

An operation that a user adds on the qudit, or takes away from it, changes the number of uses. The qudit
is data from then on and never moves. Every use that `from_stim` writes starts with a RESET of the
ancilla, so joined circuits can share one.
"""
from __future__ import annotations


def _named_qudits(op, q: int) -> tuple:
    """The qudits that an instruction names in its parameters."""
    params = op.params
    if not params:
        return ()
    if op.name in ("CCZ", "OUTPUT_QUBITS"):
        return tuple(params["qudits"])
    if op.name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
        from .gatedata import parse_pauli_product
        return tuple(qudit for qudit, _, _ in parse_pauli_product(params["pauli"], q)[0])
    return ()


def uses(operations, index: int, num_qudits: int, q: int) -> int:
    """How many operations act on qudit `index` of a circuit of num_qudits qudits (or name it)."""
    places = (index, index - num_qudits)        # the same qudit, counted from the end
    count = 0
    for op in operations:
        if op.qudit_index in places or op.target_index in places:
            count += 1
        elif op.qudit_index is None and op.params and any(k in places for k in _named_qudits(op, q)):
            count += 1
    return count


def mark(circuit, index: int, count: int | None = None) -> None:
    """Marks qudit `index` as the ancilla, with the operations that act on it now as its uses."""
    length = None
    if count is None:
        operations = circuit.operations
        count, length = uses(operations, index, circuit.num_qudits, circuit.dimension), len(operations)
    circuit._ancilla, circuit._ancilla_uses = index, (count, length)


def unmark(circuit) -> None:
    circuit.__dict__.pop("_ancilla", None)
    circuit.__dict__.pop("_ancilla_uses", None)


def ancilla_of(circuit, grown: bool = False):
    """
    The index of the circuit's ancilla, or None if it has none or a user's operation acts on it.

    With `grown`, a circuit whose length is still the one noted with its mark is not read again, so
    that a loop of `+=` stays linear. An instruction that was exchanged for another one in
    between is then not noticed.
    """
    fields = getattr(circuit, "__dict__", {})
    index = fields.get("_ancilla")
    if index is None:
        return None
    count, length = fields["_ancilla_uses"]
    operations = circuit.operations
    if grown and length == len(operations):
        return index
    return index if uses(operations, index, circuit.num_qudits, circuit.dimension) == count else None


def carry(source, target) -> None:
    """Marks the ancilla of `target`, a copy of `source` with other noise, if `source` has one."""
    index = ancilla_of(source)
    if index is not None:
        mark(target, index)


def _moved(operations, ancilla, place, width) -> dict:
    """
    {position: instruction} for the operations that change: those on `ancilla` move to `place`, and
    with `width` a negative index becomes the qudit it means among `width` qudits.
    """
    from .circuit import CircuitInstruction, _own_index

    def new_index(index, takes_width):
        if index is None:
            return None
        if index == ancilla:
            return place
        return _own_index(index, width) if index < 0 and takes_width else index

    moved, made = {}, {}
    for at, op in enumerate(operations):
        q, t = op.qudit_index, op.target_index
        new_q, new_t = new_index(q, width is not None), new_index(t, width is not None)
        if new_q != q or new_t != t:
            # An instruction that a repeated circuit holds many times stays one instruction.
            new = made.get(id(op))
            if new is None:
                new = made[id(op)] = CircuitInstruction(op.gate_data, op.gate_name, new_q, new_t, params=op.params)
            moved[at] = new
    return moved


def place(circuits, strict: int, width: int = 0, grown: bool = False):
    """
    Where the ancilla goes when the circuits run one after another on the same qudits.

    The largest ancilla index of the circuits is kept if it is free, and all ancillas move there.
    Otherwise all move to a new last qudit. The index is not free if an operation of a circuit acts on
    it, other than on its own ancilla, or if a circuit has it among its data qudits: a circuit without
    an ancilla of its own there with more qudits, or with just as many for the first `strict`
    circuits, to which the others are added.

    Args:
        circuits: The circuits.
        strict (int): See above.
        width (int): A number of qudits that the joined circuit has at least.
        grown (bool): The first circuit is the target of a `+=` (see `ancilla_of`).

    Returns:
        (index, uses, num_qudits, moved), with a dict {position: new instruction} per circuit in
        moved, or None if no circuit has an ancilla.
    """
    if not any("_ancilla" in getattr(c, "__dict__", ()) for c in circuits):
        return None
    marks = [ancilla_of(c, grown and i == 0) for i, c in enumerate(circuits)]
    if all(m is None for m in marks):
        return None
    total = max(width, *(c.num_qudits for c in circuits))
    index = max(m for m in marks if m is not None)
    count, free = 0, True
    for i, (c, m) in enumerate(zip(circuits, marks)):
        known = 0 if m is None else c._ancilla_uses[0]
        count += known
        if m != index and c.num_qudits > index + (i >= strict):
            free = False
        elif not (grown and i == 0 and m == index and total == c.num_qudits
                  and c._ancilla_uses[1] == len(c.operations)):
            free = uses(c.operations, index, total, c.dimension) == (known if m == index else 0)
        if not free:
            break
    if free:
        moved = [_moved(c.operations, m, index, None) if m is not None and m != index else {}
                 for c, m in zip(circuits, marks)]
    else:
        count = sum(c._ancilla_uses[0] for c, m in zip(circuits, marks) if m is not None)
        # The new qudit is no longer among those that a negative index counts.
        moved = [_moved(c.operations, m, total, total) for c, m in zip(circuits, marks)]
        index, total = total, total + 1
    return index, count, total, moved


def settle(joined, placed, starts) -> None:
    """Puts the moved instructions of `place` into the joined circuit, circuit k from starts[k] on, and marks it."""
    index, count, _, moved = placed
    operations = joined.operations
    for start, changes in zip(starts, moved):
        for at, op in changes.items():
            operations[start + at] = op
    joined._ancilla, joined._ancilla_uses = index, (count, len(operations))


def replaced(circuit, placed, k: int):
    """Circuit k of `place` with its moved instructions, a marked copy, or the circuit itself without any."""
    index, _, num_qudits, moved = placed
    if not moved[k]:
        return circuit
    from .circuit import Circuit
    operations = list(circuit.operations)
    for at, op in moved[k].items():
        operations[at] = op
    marked = ancilla_of(circuit) is not None
    # Without an ancilla only negative indices have changed, and the new last qudit is not the circuit's.
    new = Circuit(num_qudits if marked else num_qudits - 1, circuit.dimension, operations, circuit.gate_data)
    if marked:
        mark(new, index, circuit._ancilla_uses[0])
    return new

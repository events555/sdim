from .gatedata import (GateData, NON_CLIFFORD_GATES, MAGIC_ONLY_CLIFFORD_GATES, PAULI_PRODUCT_GATES, FEEDBACK_PAULIS,
                       FEEDBACK_PAULI_NAMES, FEEDBACK_GATE_OF_PAULI, _check_t_dimension, _GET_GATE_ID, _GET_GATE_NAME,
                       _dataclass_eq, _dataclass_repr, parse_pauli_product)
from .pauli_channel import _is_bool, _numpy_type, _reuse_or_canonical
from dataclasses import dataclass
from typing import Union, Optional, List
from contextlib import contextmanager
from itertools import compress, repeat
from array import array
from bisect import bisect_right
from _thread import RLock, get_ident
import math
import os
import re
import struct
import sys
import operator

# Keyword parameters accepted by gates that take any.  Catches typos such as probability=0.1,
# which would otherwise be stored silently while the default prob is used.
_GATE_PARAMS = {
    "N1": {"noise_channel", "prob", "pauli_probs"},
    "N2": {"prob", "prob_dist", "pauli_probs"},
    "MUL": {"a", "scalar"},
    "CCZ": {"qudits"},
    "TPP": {"pauli"},
    "TPP_INV": {"pauli"},
    "SPP": {"pauli"},
    "SPP_INV": {"pauli"},
    "FEEDBACK": {"rec", "pauli"},
    "OUTPUT_QUBITS": {"name", "qudits"},
    "DECISION": {"index", "rec"},
}
# The gates that only sdim.magic runs (see sdim.gatedata): their checks read the dimension or
# their parameters, so add_gate never remembers their calls (see _remember_call).
_MAGIC_GATES = frozenset(NON_CLIFFORD_GATES + MAGIC_ONLY_CLIFFORD_GATES)
# OUTPUT_QUBITS and DECISION: annotations with parameters that every simulator skips.
_SKIPPED_ANNOTATIONS = frozenset(("OUTPUT_QUBITS", "DECISION"))
# A measurement record as a control: rec[k], with k >= 0 the record k and k < 0 counting back
# from the records before the gate, as in a DETECTOR expression.
_RECORD = re.compile(r"\s*rec\s*\[\s*([+-]?\s*[0-9]+)\s*\]\s*")


def _record_index(text: str):
    """The k of a control or target written rec[k], or None for any other text."""
    match = _RECORD.fullmatch(text)
    return None if match is None else int(match.group(1).replace(" ", ""))


def _magic_instruction_text(gate_id, qudit, target, params):
    """
    How str(Circuit) writes an instruction of CCZ, TPP, TPP_INV, SPP, SPP_INV or FEEDBACK, whose
    qudits are in their parameters: the id, then the three qudits of a CCZ, the Pauli product of a
    TPP or SPP, or the qudit and rec[k] of a FEEDBACK.  None for every other gate, whose line is
    "id qudit target" as it has always been.
    """
    if gate_id == 27 and type(params) is dict and "qudits" in params:
        return f"{gate_id} " + " ".join(str(q) for q in params["qudits"])
    if 29 <= gate_id <= 32 and type(params) is dict and "pauli" in params:
        return f"{gate_id} {params['pauli']}"
    if gate_id == 33 and type(params) is dict and "rec" in params:
        return f"{gate_id} {qudit} rec[{params['rec']}]"
    if gate_id == 34 and type(params) is dict and "qudits" in params:
        return f"{gate_id} {params['name']} " + " ".join(str(q) for q in params["qudits"])
    if gate_id == 35 and type(params) is dict and "rec" in params:
        return f"{gate_id} {params['index']} rec[{params['rec']}]"
    return None

_index = operator.index


def _qudit_list(qudits, name: str, _index=operator.index):
    """
    The control or target argument of add_gate (one qudit index, or an iterable of them, but
    not None) as a list of Python ints.

    NumPy integers become Python ints: the simulators' index arithmetic overflows an int8 index
    on 128 or more qudits, and turns a uint64 one into a float under NumPy 1.x.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if type(qudits) is not list:
        # A single qudit index.  NumPy integers come from indexing arrays and from random generators.
        integer = _numpy_type("integer")
        if isinstance(qudits, int) or integer is not None and isinstance(qudits, integer):
            return [_index(qudits)]
        # An iterator can only be read once, and the check below reads the entries again.
        qudits = list(qudits)
    try:
        # add_gate("M", [q]) is common enough for its own case.
        return [_index(qudits[0])] if len(qudits) == 1 else [*map(_index, qudits)]
    except TypeError:
        # Stored as is, None was later read as the last qudit.  (`None in qudits` compares with ==,
        # which raises for a NumPy array entry.)
        if any(q is None for q in qudits):
            raise ValueError(f"The {name} list holds None; give a qudit index for each entry.") from None
        raise


def _bulk_qudit_list(qudits, name: str):
    """
    The control or target argument of add_gates as a list of Python ints, or None for None.

    A one-dimensional NumPy integer array is converted in one step.  Everything else goes through
    _qudit_list, so the result and the errors are those of add_gate.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if qudits is None:
        return None
    kind = type(qudits)
    if kind is int:
        return [qudits]
    if kind is list:
        try:
            return [*map(_index, qudits)]
        except TypeError:
            pass                # _qudit_list raises the error, outside this block
        return _qudit_list(qudits, name)
    ndarray = _numpy_type("ndarray")
    if ndarray is not None and isinstance(qudits, ndarray) and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


def _exact_array_qudit_list(qudits, name: str):
    """
    The control or target argument of add_gate (not an int, a list or None) as a list of Python
    ints.

    A one-dimensional integer array of type numpy.ndarray itself is converted in one step.  Its
    subclasses (masked arrays, ...) and everything else go through _qudit_list, entry by entry, so
    the result and the errors are those of _qudit_list.

    Raises:
        ValueError: If a list holds None.
        TypeError: If an index is not an integer.
    """
    if type(qudits) is _numpy_type("ndarray") and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


# What Circuit._check_gate made of the add_gate and add_gates calls seen so far, in any circuit
# (see _known_call and _remember_call).  The key is (gate name, control is None, target is None,
# parameter names...), and the entry (upper-case name, primary name, gate id, gate table's name,
# arg count, the tuples of parameter values that passed or None).  The gate table's name is not
# used: get_gate_name is asked again, as a table may give two gates one id.
_KNOWN_CALLS = {}
_KNOWN_LIMIT = 4096
# The types of the N1 and N2 parameter values remembered: _check_gate reads them with == and
# float(), which these types answer the same way for equal values, whatever their types.
_KNOWN_VALUE_TYPES = frozenset((str, int, float, bool))
# In place of the values of an entry for N1 or N2 given pauli_probs alone (see _known_call): a
# string, told from a set and None by its type, here and in native/src/circuit_append.cpp.
_PAULI_PROBS = "pauli_probs"



def _first_append_known(*args):
    """
    The first call of _append_known: looks up the C++ version of the known-call path
    (sdim._native.append_known, see native/src/circuit_append.cpp), puts it or _no_append_known
    in _append_known, and runs it.  The extension is not loaded when SDIM_NO_NATIVE is set, as in
    sdim._backend, and `import sdim` does not load it.
    """
    global _append_known
    found = _no_append_known
    if os.environ.get("SDIM_NO_NATIVE", "").strip().lower() not in ("1", "true", "yes", "on"):
        try:
            from . import _native
            _native.circuit_append_configure(_KNOWN_CALLS, GateData, Circuit, _OperationStore, globals(),
                                             _GET_GATE_NAME, _GET_GATE_ID)
            found = _native.append_known
            _native.store_configure(_EMPTY)
            _NATIVE_STORE[0] = _native
        except (ImportError, AttributeError):
            pass
    _append_known = found
    return found(*args)


def _no_append_known(circuit, gate_name, control, target, kwargs) -> bool:
    return False


# append_known(circuit, gate_name, control, target, kwargs): appends to circuit (a Circuit whose
# operations are an open _OperationStore, with _make_instructions unchanged) the row of a call
# that _known_call accepts, with qudits given as ints or non-empty lists of ints, exactly as the
# Python path does, and returns True; returns False, having changed nothing, for any other call.
# The C++ version when the extension is loaded, _no_append_known otherwise.
_append_known = _first_append_known


def _lookups_replaced(gate_data):
    """
    Whether get_gate_id or get_gate_name of this GateData is not sdim.gatedata's: replaced on
    GateData or set on the table.  daa2041 asked both once per instruction (in
    CircuitInstruction.__post_init__), so add_gate then makes the instructions one by one, as it
    does for a subclass of GateData.
    """
    return (GateData.get_gate_id is not _GET_GATE_ID or GateData.get_gate_name is not _GET_GATE_NAME
            or "get_gate_id" in gate_data.__dict__ or "get_gate_name" in gate_data.__dict__)


def _known_call(gate_data, key, kwargs, dimension):
    """
    What _check_gate and the lookups after it give for a call with this key (whose first item is
    the gate name) and kwargs on this gate table, if _KNOWN_CALLS holds the call: the parameters
    (kwargs with the gate's defaults filled in as _check_gate fills them), the gate name in upper
    case, the gate id and the gate table's name of the gate.  None for a call to check in full,
    kwargs then unchanged.

    An entry holds when the gate table still resolves the name to the same gate (alias, id, arg
    count and name) with sdim.gatedata's get_gate_id and get_gate_name (one replaced on GateData or
    on the table is asked by the full path, for every instruction: see _lookups_replaced), and, for N1 and N2, whose checks read the
    parameter values, when a call with equal values (of the types in _KNOWN_VALUE_TYPES) has
    passed.  _check_gate looks at nothing
    else: the other gates' checks read only the names of the parameters, and the key holds those.
    An N1 or N2 call with pauli_probs alone (_PAULI_PROBS in place of the values) stores what
    _reuse_or_canonical makes of a dict given there at the circuit's dimension, as _check_gate
    does, which raises its errors.
    The objects returned are those the full path gives, so that pickles are equal: a new
    upper-case string, the gate's own id, and the name from get_gate_name (the key of the first
    gate of the table with the id).
    """
    entry = _KNOWN_CALLS.get(key)
    if entry is None or type(gate_data) is not GateData or _lookups_replaced(gate_data):
        return None
    upper, primary, gate_id, name, arg_count, values = entry
    gate_map = gate_data.gateMap
    gate = gate_map.get(primary)
    if (gate is None or gate.gate_id != gate_id or gate.arg_count != arg_count
            or gate_data.aliasMap.get(upper, upper) != primary or (upper != primary and upper in gate_map)):
        return None
    if type(values) is str:
        pauli_probs = kwargs.get("pauli_probs")
        if len(kwargs) != 1 or type(pauli_probs) is not dict:
            return None
        kwargs["pauli_probs"] = _reuse_or_canonical(pauli_probs, dimension, arg_count, f"{primary} pauli_probs")
        return kwargs, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)
    defaults = gate.defaults
    if values is not None:
        params = kwargs
        if defaults:
            for item in defaults:
                if item not in params:
                    if params is kwargs:
                        params = kwargs.copy()
                    params[item] = defaults[item]
        given = (*params.values(),)
        try:
            if given not in values:
                return None
        except TypeError:
            return None
        for value in given:
            if type(value) not in _KNOWN_VALUE_TYPES:
                return None
        return params, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)
    if defaults:
        for item, value in defaults.items():
            kwargs.setdefault(item, value)
    return kwargs, key[0].upper(), gate.gate_id, gate_data.get_gate_name(gate.gate_id)


def _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, name) -> None:
    """
    Records in _KNOWN_CALLS what _check_gate made of a call that passed it, `before` being its
    parameters as given and kwargs as _check_gate left them.  Only for a call where _check_gate
    added the gate's defaults and changed nothing else, on a GateData, and not for T, T_INV and
    MUL, whose checks read the dimension; for N1 and N2 only with parameter values of the types
    in _KNOWN_VALUE_TYPES (not a prob_dist, whose checks read the dimension), or with a dict given
    as pauli_probs alone (see _known_call).
    """
    if (type(gate_data) is not GateData or primary_name in _MAGIC_GATES or primary_name in _SKIPPED_ANNOTATIONS
            or primary_name == "MUL"):
        return
    gate = gate_data.gateMap.get(primary_name)
    if gate is None or gate.gate_id != gate_id:
        return
    head = (gate_name_upper, primary_name, gate_id, name, gate.arg_count)
    if primary_name in ("N1", "N2") and len(before) == 1 and before[0][0] == "pauli_probs":
        if type(before[0][1]) is dict and len(kwargs) == 1 and "pauli_probs" in kwargs:
            entry = (*head, _PAULI_PROBS)
        else:
            return
    else:
        expected = dict(before)
        if gate.defaults:
            for item, value in gate.defaults.items():
                expected.setdefault(item, value)
        items = tuple(kwargs.items())
        if (len(items) != len(expected)
                or any(a[0] != b[0] or a[1] is not b[1] for a, b in zip(expected.items(), items))):
            return
        if primary_name in _GATE_PARAMS:
            values = (*kwargs.values(),)
            if not all(type(value) in _KNOWN_VALUE_TYPES for value in values):
                return
            entry = _KNOWN_CALLS.get(key)
            if entry is None or entry[:5] != head or type(entry[5]) is not set or len(entry[5]) >= _KNOWN_LIMIT:
                entry = (*head, set())
            entry[5].add(values)
        else:
            entry = (*head, None)
    if len(_KNOWN_CALLS) >= _KNOWN_LIMIT and key not in _KNOWN_CALLS:
        _KNOWN_CALLS.clear()
    _KNOWN_CALLS[key] = entry

@dataclass(init=False, repr=False, eq=False)
class CircuitInstruction:
    """
    Represents a single instruction in a quantum circuit.

    This class encapsulates the details of a quantum gate operation,
    including the gate type, target qudit(s), and associated metadata.

    Attributes:
        gate_data (GateData): Contains information about available gates.
        gate_name (str): The name of the gate.
        qudit_index (int, optional): The index of the primary qudit the gate acts on.
        target_index (int, optional): The index of the target qudit for two-qudit gates.
        gate_id (int): The unique identifier for the gate.
        name (str): The canonical name of the gate.
        params (dict, optional): Additional parameters for specific gates (e.g. noise gates)

    Raises:
        ValueError: If the specified gate is not found in gate_data.
    """
    gate_data: GateData
    gate_name: str
    qudit_index: int = None
    target_index: int = None
    gate_id: int = None
    name: str = None
    params: Optional[dict] = None

    # The methods @dataclass made (see sdim.gatedata._dataclass_repr).
    def __init__(self, gate_data: GateData, gate_name: str, qudit_index: int = None, target_index: int = None,
                 gate_id: int = None, name: str = None, params: Optional[dict] = None) -> None:
        self.gate_data = gate_data
        self.gate_name = gate_name
        self.qudit_index = qudit_index
        self.target_index = target_index
        self.gate_id = gate_id
        self.name = name
        self.params = params
        self.__post_init__()

    __repr__ = _dataclass_repr("CircuitInstruction", ("gate_data", "gate_name", "qudit_index", "target_index",
                                                      "gate_id", "name", "params"))
    __eq__ = _dataclass_eq("CircuitInstruction", ("gate_data", "gate_name", "qudit_index", "target_index",
                                                  "gate_id", "name", "params"))

    def __post_init__(self):
        self.gate_id = self.gate_data.get_gate_id(self.gate_name)
        if self.gate_id is None:
            raise ValueError(f"Gate {self.gate_name} not found")
        self.name = self.gate_data.get_gate_name(self.gate_id)

    def __str__(self):
        if self.gate_id is not None and self.gate_id >= 27:
            text = _magic_instruction_text(self.gate_id, self.qudit_index, self.target_index, self.params)
            if text is not None:
                return text
        return f"{self.gate_id} {self.qudit_index} {self.target_index}"



def _own_index(index, num_qudits: int):
    """The index of a gate of a circuit of num_qudits qudits, counted from 0 (None stays None)."""
    if index is None or 0 <= index < num_qudits:
        return index
    if not -num_qudits <= index < 0:
        raise IndexError(f"a gate acts on qudit {index}, but the circuit has {num_qudits} qudits")
    return index + num_qudits


def _own_operations(circuit) -> list:
    """
    The instructions of the circuit, to put into one with more qudits. A negative index counts back
    from the width of the circuit that holds the gate, so it becomes the index of the qudit it means
    in this circuit.
    """
    n = circuit.num_qudits
    out = []
    for op in circuit.operations:
        if op.name not in ("DETECTOR", "LOGICAL_OBSERVABLE", "TICK"):
            q, t = _own_index(op.qudit_index, n), _own_index(op.target_index, n)
            if q != op.qudit_index or t != op.target_index:
                op = CircuitInstruction(op.gate_data, op.gate_name, q, t, params=op.params)
        out.append(op)
    return out


# sdim._backend.make_instructions, once _make_instructions has imported it.
_NATIVE_INSTRUCTIONS = [None]


def _new_instructions(head: tuple, gate_name_upper: str, controls, targets, params) -> list:
    """
    The instructions of one add_gate call, one per qudit or pair of qudits.

    Each instance is made without __init__, and its fields are set in the order of
    CircuitInstruction's __init__, so it equals, pickle for pickle, the one
    CircuitInstruction(gate_data, gate_name_upper, c, t, params=params) makes.  All of them share
    gate_name_upper and params.

    Args:
        head (tuple): (gate_data, gate_id, name) of the gate, name being the gate table's object.
        gate_name_upper (str): The gate name in upper case.
        controls (sequence): The qudit of each instruction (None for a gate without qudits).
        targets (sequence or None): The target of each instruction, as long as controls, or None
            for none.
        params (dict): The parameters.

    Returns:
        list: The new CircuitInstructions.
    """
    if not controls:
        return []
    gate_data, gate_id, name = head
    cls = CircuitInstruction
    # sdim._native makes the same instances, in the same way, without the interpreter loop.  sdim._backend
    # is imported on first use: `import sdim` loads neither it nor the extension.
    native = _NATIVE_INSTRUCTIONS[0]
    if native is None:
        from ._backend import make_instructions as native
        _NATIVE_INSTRUCTIONS[0] = native
    made = native(cls, gate_data, gate_name_upper, controls, targets, gate_id, name, params)
    if made is not None:
        return made
    # The first instance is filled before the others are allocated.  Each instance that is allocated
    # shrinks the room that the class's shared attribute keys have for new names, and when about 24
    # empty instances exist before any attribute is set, the names do not fit: every instance then
    # holds its own dict, two to three times as large, and the class keeps doing so.
    first = cls.__new__(cls)
    first.gate_data = gate_data
    first.gate_name = gate_name_upper
    first.qudit_index = controls[0]
    first.target_index = None if targets is None else targets[0]
    first.gate_id = gate_id
    first.name = name
    first.params = params
    # The others are allocated in C, with no Python call per instance; the loop fills them in (and
    # sets the first one again, to the same values).
    instructions = [first]
    instructions.extend(map(cls.__new__, repeat(cls, len(controls) - 1)))
    if targets is None:
        for instruction, c in zip(instructions, controls):
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = None
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
    else:
        for instruction, c, t in zip(instructions, controls, targets):
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = t
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
    return instructions


# What add_gate and add_gates call to make instructions.  While it is this function, they append
# to the circuit's _OperationStore instead, as long as the circuit has one.
_make_instructions = _new_instructions


_BACKEND = []


def _backend_module():
    """sdim._backend, imported on first use (it imports this module)."""
    if not _BACKEND:
        from . import _backend
        _BACKEND.append(_backend)
    return _BACKEND[0]


# One row of an _OperationStore, the StoreRow of native/src/circuit_store.hpp: gate, head, end, param,
# kind, body.
_ROW = struct.Struct("=iiqqii")
# The same for NumPy, which `import sdim` does not load.
_ROW_TYPE = [("gate", "i4"), ("head", "i4"), ("end", "i8"), ("param", "i8"), ("kind", "i4"), ("body", "i4")]
_INT64 = struct.Struct("=q")
_NO_OPERAND = bytes(8)
_ZEROS = [[0] * n for n in range(64)]
_LOOP_GATE, _NO_GATE = -1, -2
_NO_PARAMS = -1
_ODD_ROW = 4
_ABSOLUTE_TERMS = 16
_MAX_ROWS = 2 ** 31 - 1
_ONLY_INT = {int}

# sdim._native once _first_append_known has configured it, for the store's appends and reads: they are
# then single C++ calls, which other threads' native appends cannot come between.
_NATIVE_STORE = [None]
# Held while _OperationStore._params gives a row its dict. A fork releases it in the child.
_PARAMS_LOCK = RLock()


# The params of every call without any, in what the compile passes read (see _OperationStore._pass_params).
_EMPTY = {}


def _terms_params(head: tuple, pairs) -> dict:
    """
    The params of a call whose parameter is a sum of records, `pairs` listing record, coefficient,
    ...: the head's fixed values, and in the place of None the sum as text for "expr" (as
    sdim.stim_io writes it) or the record's number for any other name.
    """
    made = {}
    for key, value in zip(head[4], head[5]):
        if value is None:
            if key == "expr":
                value = " + ".join([f"rec[{k}]" if c == 1 else f"{c}*rec[{k}]"
                                    for k, c in zip(pairs[::2], pairs[1::2])]) or "0"
            else:
                value = pairs[0]
        made[key] = value
    return made


class _Blocks:
    """
    `_OperationStore.blocks`: one tuple per call, (qudits, targets, gate id, kind, params, gate_data,
    upper-case gate name, gate table's name), as a sequence whose items can be replaced.  A tuple read
    here is kept, and the store reads the call from it from then on, so its lists can be changed.
    """
    __slots__ = ("store",)

    def __init__(self, store):
        self.store = store

    def __len__(self):
        return self.store.count()

    def _index(self, index):
        index, count = operator.index(index), self.store.count()
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise IndexError("block index out of range")
        return index

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.store._keep(i) for i in range(*index.indices(self.store.count()))]
        return self.store._keep(self._index(index))

    def __setitem__(self, index, block):
        self.store._keep(self._index(index), block)


class _Calls:
    """The calls start to stop of a store, for _block_instructions: iterating gives their tuples."""
    __slots__ = ("store", "start", "stop")

    def __init__(self, store, start, stop):
        self.store, self.start, self.stop = store, start, stop

    def __iter__(self):
        return iter(self.store._tuples(self.start, self.stop))


class _OperationStore:
    """
    The operations of a circuit that add_gate and add_gates have built, held in a few arrays, with one
    row per call, until code reads `Circuit.operations`, which then makes the CircuitInstructions, once
    (see materialize).  native/circuit-store.md describes the arrays, native/src/circuit_store.hpp
    reads and fills them from C++.

    `rows` (32 bytes per row, _ROW), `qudits` and `targets` (int64 per operation) are bytearrays.
    `heads` lists what calls share, (gate_data, gate id, gate table's name, gate name, parameter names,
    fixed values), and `params` the values of parameters, or the dict of a row once it has been handed out.
    `terms` holds sums of measurement records as numbers, for calls made from a text rather than by
    add_gate: pairs (record, coefficient) of int64, block t ending at pair term_ends[t].
    `odd` holds the tuple of each call that the arrays cannot hold (see _append_block).  Without
    sdim._native, appends go to the list `pending` as tuples, and _pack moves them to the arrays.

    `blocks` gives the calls as the tuples add_gate made of them, (qudits, targets, gate id, kind,
    params, gate_data, upper-case gate name, gate table's name): the call's lists of qudit and target
    indices (qudits is (None,) and targets None where the gate has none), kind telling whether its
    operations have a qudit (1) and a target (2), and the objects they all share.

    The compile passes read the operations as arrays (see block_arrays, made when first asked and
    kept until the next append), and read an instruction only where they need one (__getitem__).
    """
    __slots__ = ("rows", "qudits", "targets", "heads", "params", "odd", "pending", "terms", "term_ends", "folded", "open_loops", "item_size",
                 "lock", "readers", "closed", "made", "taken", "_cache", "_derived", "_known_heads")

    def __init__(self, blocks=()):
        self.rows = bytearray()
        self.qudits = bytearray()
        self.targets = bytearray()
        self.heads = []
        self.params = []
        self.odd = {}
        self.pending = []
        self.terms = bytearray()
        self.term_ends = bytearray()
        # Whether a row is a loop (see _unfold), and the rows of the loops that are not closed yet.
        self.folded = False
        self.open_loops = []
        self.item_size = 8
        # Held while the list is made (see materialize): an append that sees `closed` set waits
        # for it, then adds itself to the list if the list was made without it (see late).
        self.lock = RLock()
        self.readers = 0
        self.closed = False
        self.made = None
        self.taken = 0
        self._cache = None
        # What instructions_at and subset made from the arrays in _cache, kept as long as they are.
        self._derived = {}
        self._known_heads = {}      # _append_block's index of heads
        for block in blocks:
            self._append_block(block)

    blocks = property(_Blocks)

    def count(self) -> int:
        """The number of calls: the rows, with the loops written out."""
        if self.folded:
            self._unfold()
        return (len(self.rows) >> 5) + len(self.pending)

    def _packed(self) -> int:
        """count(), once every call is in the arrays."""
        if self.pending:
            self._pack()
        if self.folded:
            self._unfold()
        return len(self.rows) >> 5

    def __enter__(self):
        # Only a racing native append needs to come back through Python for the lock.
        self.lock.acquire()
        self.readers += 1

    def __exit__(self, *exc_info):
        self.readers -= 1
        self.lock.release()

    def append(self, block) -> None:
        # A Program holds the same lock from its first read through cache publication.
        with self.lock:
            self._append_block(block)
            if self.closed:
                self.late()

    def _append_block(self, block) -> None:
        """
        Appends the tuple of a call (see `blocks`): as a plain row if its tuple can be made again from
        one, else as an odd row that keeps it (indices outside int64 or not exact ints, ...).  The C++
        store_append does the same.
        """
        native = _NATIVE_STORE[0]
        if native is None:
            if (len(self.rows) >> 5) + len(self.pending) >= _MAX_ROWS:
                raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
            self.pending.append(block)
            return
        if self.pending:
            self._pack()        # appended before the extension was loaded
        native.store_append(self, block)

    def _pack(self) -> None:
        """Moves the calls in `pending` to the arrays, with the params dicts they have."""
        with self.lock:
            pending = self.pending
            count = len(pending)
            blocks = pending[:count]
            first = len(self.rows) >> 5
            end = _ROW.unpack_from(self.rows, 32 * first - 32)[2] if first else 0
            columns = self._pack_plain(blocks, end)
            if columns is None:
                columns = self._pack_each(blocks, first, end)
            rows, qudits, targets, params = columns
            self._extend("qudits", 8 * end, qudits)
            self._extend("targets", 8 * end, targets)
            self.params += params
            rows = self.rows + rows
            # No other thread runs between these two, so that a fork copies all of it or nothing.
            self.rows = rows
            del pending[:count]

    def _head(self, block) -> int:
        """The index in `heads` of the head of a plain call, whose params are a dict of the call's own."""
        _, _, gate_id, _, _, gate_data, gate_name, name = block
        key = (id(gate_data), gate_id, id(name), gate_name)
        head = self._known_heads.get(key)
        if head is None:
            head = len(self.heads)
            self.heads.append((gate_data, gate_id, name, gate_name, (), ()))
            self._known_heads[key] = head
        return head

    def _pack_plain(self, blocks, end):
        """(rows, qudits, targets, params) of calls that are all plain (see _plain_columns), else None."""
        qudits, targets, params, rows = [], [], [], []
        known, slot = {}, len(self.params)
        for block in blocks:
            if type(block) is not tuple or len(block) != 8:
                return None
            controls, block_targets, gate_id, kind, values, gate_data, gate_name, name = block
            # A call like one of this kind before needs only the checks of its qudits and params.
            key = (gate_id, kind, gate_name, id(gate_data), id(name), type(gate_id), type(kind), type(gate_name))
            head = known.get(key)
            if head is None:
                if self._plain_columns(block) is None:
                    return None
                head = known[key] = self._head(block)
            if type(values) is not dict:
                return None
            if kind:
                n = len(controls)
                if type(controls) is not list or not n:
                    return None
                qudits += controls
                if kind == 3:
                    if type(block_targets) is not list or len(block_targets) != n:
                        return None
                    targets += block_targets
                elif block_targets is not None:
                    return None
                else:
                    targets += _ZEROS[n] if n < 64 else [0] * n
                end += n
            else:
                if controls != (None,) or type(controls) is not tuple or block_targets is not None:
                    return None
                qudits.append(0)
                targets.append(0)
                end += 1
            params.append(values)
            rows.append(_ROW.pack(gate_id, head, end, slot, kind, 0))
            slot += 1
        if not _ONLY_INT.issuperset(map(type, qudits)) or not _ONLY_INT.issuperset(map(type, targets)):
            return None
        try:
            return b"".join(rows), array("q", qudits), array("q", targets), params
        except OverflowError:
            return None

    def _pack_each(self, blocks, row, end):
        """The same for any calls, one by one; the tuples of those the arrays cannot hold go to `odd`."""
        rows, qudits, targets, params = [], bytearray(), bytearray(), []
        for row, block in enumerate(blocks, row):
            plain = self._plain_columns(block)
            if plain is None:
                self.odd[row] = block
                rows.append(_ROW.pack(_NO_GATE, 0, end, _NO_PARAMS, _ODD_ROW, 0))
                continue
            qudits += plain[0]
            targets += plain[1]
            end += len(plain[0]) if block[3] else 1
            rows.append(_ROW.pack(block[2], self._head(block), end, len(self.params) + len(params), block[3], 0))
            params.append(block[4])
        return b"".join(rows), qudits, targets, params

    @staticmethod
    def _plain_columns(block):
        """The int64 arrays of the qudits and targets of a plain row (see _append_block), else None."""
        if type(block) is not tuple or len(block) != 8:
            return None
        controls, targets, gate_id, kind, params, _, gate_name, name = block
        if (type(gate_id) is not int or not 0 <= gate_id < 2 ** 31 or type(kind) is not int or type(params) is not dict
                or type(name) is not str or type(gate_name) is not str or gate_name.upper() != gate_name):
            return None
        if kind == 0:
            if targets is None and type(controls) is tuple and controls == (None,):
                return _NO_OPERAND, _NO_OPERAND
            return None
        if kind not in (1, 3) or type(controls) is not list or not _ONLY_INT.issuperset(map(type, controls)) or not controls:
            return None
        if kind == 1:
            if targets is not None:
                return None
        elif (type(targets) is not list or len(targets) != len(controls)
                or not _ONLY_INT.issuperset(map(type, targets))):
            return None
        try:
            return array("q", controls), bytes(8 * len(controls)) if kind == 1 else array("q", targets)
        except OverflowError:
            return None

    def _open_loop(self, repetitions: int) -> None:
        """Starts a loop around the rows appended until _close_loop. Loops nest."""
        if not 0 <= repetitions < 2 ** 63:
            raise ValueError("a loop repeats at least 0 and less than 2**63 times")
        with self.lock:
            if self.pending:
                self._pack()
            count = len(self.rows) >> 5
            if count >= _MAX_ROWS:
                raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
            end = _ROW.unpack_from(self.rows, 32 * count - 32)[2] if count else 0
            self._extend("rows", 32 * count, _ROW.pack(_LOOP_GATE, 0, end, repetitions, 0, 0))
            self.open_loops.append(count)
            self.folded = True

    def _extend(self, name: str, size: int, more) -> None:
        """
        Adds `more` to the first `size` bytes of a buffer.  Bytes past them are what an append that failed
        has left.  A buffer that something views cannot change its size: a copy takes its place.
        """
        buffer = getattr(self, name)
        if len(buffer) != size:
            buffer = buffer[:size]
        try:
            buffer += more
        except BufferError:
            buffer = buffer + more
        setattr(self, name, buffer)

    def _append_terms(self, head: tuple, qudits, records, coefs, q: int, before: int) -> None:
        """
        StoreWriter::terms_row (qudits None) and record_row of native/src/circuit_store.hpp: appends a
        call whose parameter is the sum of coefs[i] * rec[records[i]] mod q, or one record.  The records
        are lookbacks, and `before` is the number of records before the call, not read inside a loop.
        """
        with self.lock:
            if self.pending:
                self._pack()
            inside = bool(self.open_loops)
            sums = {}
            for record, coef in zip(records, coefs):
                if record >= 0 or not inside and before + record < 0:
                    raise ValueError(f"rec[{record}] is not one of the {before} records before it")
                record += 0 if inside else before
                sums[record] = (sums.get(record, 0) + coef) % q
            pairs = [x for record in sorted(sums) if sums[record] for x in (record, sums[record])]
            count = len(self.rows) >> 5
            if count >= _MAX_ROWS:
                raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
            end = _ROW.unpack_from(self.rows, 32 * count - 32)[2] if count else 0
            ends = len(self.term_ends) >> 3
            last = _INT64.unpack_from(self.term_ends, 8 * ends - 8)[0] if ends else 0
            if head not in self.heads:
                self.heads.append(head)
            values = [0] if qudits is None else qudits
            values = array("q", values)
            self._extend("terms", 16 * last, array("q", pairs))
            self._extend("term_ends", 8 * ends, _INT64.pack(last + len(pairs) // 2))
            self._extend("qudits", 8 * end, values)
            self._extend("targets", 8 * end, bytes(8 * len(values)))
            self._extend("rows", 32 * count, _ROW.pack(head[1], self.heads.index(head), end + len(values), -2 - ends,
                                                       _ABSOLUTE_TERMS | (qudits is not None), 0))

    def _close_loop(self) -> None:
        with self.lock:
            if not self.open_loops:
                raise ValueError("no loop is open")
            if self.pending:
                self._pack()
            at = self.open_loops.pop()
            gate, head, end, param, kind, _ = _ROW.unpack_from(self.rows, 32 * at)
            _ROW.pack_into(self.rows, 32 * at, gate, head, end, param, kind, (len(self.rows) >> 5) - at - 1)

    def _unfold(self) -> None:
        """
        Writes the loops out, each round with rows and params dicts of its own, for the code that reads
        the calls one by one.  Raises without a change for a loop that is still open and for more rows
        or operations than a store can hold.
        """
        from ._tls import np
        with self:
            if not self.folded:
                return
            if self.open_loops:
                raise ValueError("a loop of the circuit is not closed")
            if self.pending:
                self._pack()
            rows = np.frombuffer(bytes(self.rows), dtype=_ROW_TYPE)
            gates, ends = rows["gate"].tolist(), rows["end"].tolist()
            repetitions, bodies = rows["param"].tolist(), rows["body"].tolist()
            # The rows in the order they run: per loop that is not finished its last row, its
            # repetitions and the pieces of its body, the first entry being the circuit itself.
            stack = [(len(gates) - 1, 1, [], [0, 0])]
            row = 0
            while True:
                while len(stack) > 1 and row > stack[-1][0]:
                    _, times, pieces, (number, operands) = stack.pop()
                    outer = stack[-1]
                    outer[3][0] += times * number
                    outer[3][1] += times * operands
                    if outer[3][0] > _MAX_ROWS or outer[3][1] >= 2 ** 60:
                        raise OverflowError("the loops of the circuit hold too many operations to write them out")
                    if times and number:
                        body = np.concatenate(pieces)
                        outer[2].append(np.tile(body, times) if times > 1 else body)
                if row >= len(gates):
                    break
                if gates[row] == _LOOP_GATE:
                    stack.append((row + bodies[row], repetitions[row], [], [0, 0]))
                    row += 1
                    continue
                first, last = row, min(stack[-1][0] + 1, len(gates))
                while row < last and gates[row] != _LOOP_GATE:
                    row += 1
                stack[-1][2].append(np.arange(first, row))
                stack[-1][3][0] += row - first
                stack[-1][3][1] += ends[row - 1] - (ends[first - 1] if first else 0)
            pieces = stack[0][2]
            order = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)
            starts = np.concatenate(([0], rows["end"][:-1]))
            counts = (rows["end"] - starts)[order]
            new = rows[order]
            new["end"] = np.cumsum(counts)
            # Entry k of the new operands is entry k + shift of the old ones, with one shift per row.
            entries = np.repeat(starts[order] - (new["end"] - counts), counts)
            entries += np.arange(len(entries))
            qudits = bytearray(np.frombuffer(bytes(self.qudits), dtype=np.int64)[entries].tobytes())
            targets = bytearray(np.frombuffer(bytes(self.targets), dtype=np.int64)[entries].tobytes())
            params, odd = self.params[:], {}
            seen = set()
            slots, kinds = new["param"], new["kind"]
            for at in np.flatnonzero(kinds & _ODD_ROW).tolist():
                old = int(order[at])
                block = self.odd[old]
                if old in seen:
                    # A round has lists and a dict of its own, as the calls written out would.
                    block = (*(list(x) if type(x) is list else x for x in block[:4]),
                             dict(block[4]) if type(block[4]) is dict else block[4], *block[5:])
                seen.add(old)
                odd[at] = block
            # A params value that is a dict already belongs to one row: later rounds get copies.
            dicts = [slot for slot, value in enumerate(params) if type(value) is dict]
            if dicts:
                seen.clear()
                for at in np.flatnonzero(np.isin(slots, dicts) & (kinds & _ODD_ROW == 0)).tolist():
                    slot = int(slots[at])
                    if slot in seen:
                        slots[at] = len(params)
                        params.append(dict(params[slot]))
                    seen.add(slot)
            terms, term_ends = self._absolute_terms(new, counts, odd)
            self.terms, self.term_ends = terms, term_ends
            self.rows, self.qudits, self.targets = bytearray(new.tobytes()), qudits, targets
            self.params, self.odd, self.folded = params, odd, False
            self._cache, self._derived = None, {}

    def _absolute_terms(self, rows, counts, odd):
        """
        (terms, term_ends) for the rows of loops written out: each row marked _ABSOLUTE_TERMS gets a block
        of its own, with every lookback replaced by the number of the record it means there.
        """
        from ._tls import np
        at = np.flatnonzero((rows["kind"] & _ABSOLUTE_TERMS != 0) & (rows["param"] <= -2) & (rows["kind"] & _ODD_ROW == 0))
        if not len(at):
            return self.terms, self.term_ends
        # M and M_X leave one record per qudit, and no other gate does (RESET, which MR names, does not).
        measured = np.where((rows["gate"] == 14) | (rows["gate"] == 15), counts, 0)
        for row, block in odd.items():
            measured[row] = len(block[0]) if block[2] in (14, 15) else 0
        before = np.cumsum(measured)[at]
        pairs = np.frombuffer(bytes(self.terms), dtype=np.int64).reshape(-1, 2)
        ends = np.frombuffer(bytes(self.term_ends), dtype=np.int64)
        blocks = -2 - rows["param"][at]
        starts = np.concatenate(([0], ends[:-1]))[blocks]
        sizes = ends[blocks] - starts
        new_ends = np.cumsum(sizes)
        entries = np.repeat(starts - (new_ends - sizes), sizes) + np.arange(new_ends[-1])
        new = pairs[entries]
        records = new[:, 0]
        records += np.where(records < 0, np.repeat(before, sizes), 0)
        if (records < 0).any():
            raise ValueError("a sum of records in a loop looks back past the first record of the circuit")
        # Blocks of rows without the mark stay in front.
        rows["param"][at] = -2 - len(ends) - np.arange(len(at))
        base = len(pairs)
        return self.terms + new.tobytes(), self.term_ends + (new_ends + base).astype(np.int64).tobytes()

    def _params(self, row: int) -> dict:
        """The params dict of a plain row: made when first asked, and the same one from then on."""
        native = _NATIVE_STORE[0]
        if native is not None:
            return native.store_params(self, row)
        with _PARAMS_LOCK:
            gate, head, end, slot, kind, body = _ROW.unpack_from(self.rows, 32 * row)
            if slot == _NO_PARAMS:
                made = {}
            elif slot <= -2:
                block = -2 - slot
                start = _INT64.unpack_from(self.term_ends, 8 * block - 8)[0] if block else 0
                stop, = _INT64.unpack_from(self.term_ends, 8 * block)
                made = _terms_params(self.heads[head], array("q", self.terms[16 * start:16 * stop]))
            else:
                made = self.params[slot]
                if type(made) is dict:
                    return made
                keys = self.heads[head][4]
                made = dict(zip(keys, made)) if type(made) is tuple else {keys[0]: made}
            self.params.append(made)
            _ROW.pack_into(self.rows, 32 * row, gate, head, end, len(self.params) - 1, kind, body)
            return made

    def _pass_params(self, count: int) -> list:
        """
        The params of the first `count` calls for the compile passes, which only read them: the dicts of
        _params, but the one dict _EMPTY for the calls without parameters.  Not for a store with odd rows.
        """
        native = _NATIVE_STORE[0]
        if native is not None:
            return native.store_params_list(self, count)
        slots = [row[3] for row in _ROW.iter_unpack(bytes(self.rows[:32 * count]))]
        return [_EMPTY if slot == _NO_PARAMS else self._params(row) for row, slot in enumerate(slots)]

    def _tuples(self, start: int = 0, stop: int | None = None) -> list:
        """The calls start to stop as in `blocks`, but the arrays stay in charge: the lists are copies."""
        count = self.count()
        stop = count if stop is None else min(stop, count)
        if not self.rows:
            return self.pending[start:stop]
        self._packed()
        native = _NATIVE_STORE[0]
        if native is not None:
            return native.store_tuples(self, start, max(start, stop))
        made = []
        at = _ROW.unpack_from(self.rows, 32 * start - 32)[2] if start else 0
        for row in range(start, stop):
            gate_id, head, end, _, kind, _ = _ROW.unpack_from(self.rows, 32 * row)
            if kind & _ODD_ROW:
                made.append(self.odd[row])
            else:
                gate_data, gate_id, name, gate_name, _, _ = self.heads[head]
                made.append((array("q", self.qudits[8 * at:8 * end]).tolist() if kind & 1 else (None,),
                             array("q", self.targets[8 * at:8 * end]).tolist() if kind & 2 else None,
                             gate_id, kind & 3, self._params(row), gate_data, gate_name.upper(), name))
            at = end
        return made

    def _keep(self, row: int, block=None):
        """The tuple of a call, or `block` in its place, which the store reads the call from from now on."""
        if block is None:
            self._packed()
            block = self.odd.get(row)
            if block is not None:
                return block
            block, = self._tuples(row, row + 1)
        self._packed()
        self.odd[row] = block
        gate, head, end, param, kind, body = _ROW.unpack_from(self.rows, 32 * row)
        _ROW.pack_into(self.rows, 32 * row, gate, head, end, param, kind | _ODD_ROW, body)
        return block

    def flat(self):
        """What sdim._native's readers of a whole store take: the store, or its tuples where it has odd rows."""
        self._packed()
        return self._tuples() if self.odd or _NATIVE_STORE[0] is None else self

    def params_list(self, count: int) -> list:
        """The params of the first `count` calls, as the compile passes read them (see _pass_params)."""
        cache = self._cache
        if cache is not None and cache[1] is not None and cache[0] >= count and not self.folded and not self.odd:
            return cache[1][3][:count]
        self._packed()
        odd = self.odd
        if not odd:
            return self._pass_params(count)
        return [odd[row][4] if row in odd else self._params(row) for row in range(count)]

    def prefix(self, count: int) -> "_OperationStore":
        """A store of the first `count` calls, sharing the objects they hold but no array."""
        self._packed()
        store = _OperationStore()
        store.rows = self.rows[:32 * count]
        end = _ROW.unpack_from(self.rows, 32 * count - 32)[2] if count else 0
        store.qudits, store.targets = self.qudits[:8 * end], self.targets[:8 * end]
        store.heads, store.params = self.heads[:], self.params[:]
        store.terms, store.term_ends = self.terms[:], self.term_ends[:]
        store.odd = {row: block for row, block in self.odd.items() if row < count}
        return store

    def late(self) -> None:
        # The list has been made, or is being made: the calls it was made without go to it, in
        # their order, by whichever of their appends gets here first.
        with self.lock:
            count = self.count()
            # No list yet when a fork left materialize unfinished: the next read makes it whole.
            if count > self.taken and self.made is not None:
                self.made.extend(_block_instructions(_Calls(self, self.taken, count)))
                self.taken = count

    def materialize(self, fields: dict) -> list:
        """
        Puts the list of instructions in fields["operations"] (a circuit's __dict__), in place of
        this store, and returns it.  Appends from then on go to the list.  When another thread
        has done so already, returns what is there.
        """
        with self.lock:
            # Not `closed`: a fork may have copied this store closed by a thread it left behind,
            # before that thread made the list (see _after_fork_in_child).
            if self.made is None:
                # Closed before the calls are counted: an append after that adds itself with late.
                self.closed = True
                try:
                    count = self.count()
                except BaseException:
                    self.closed = False     # loops that cannot be written out
                    raise
                made = _block_instructions(_Calls(self, 0, count))
                self.made, self.taken = made, count
                fields["operations"] = made
            return fields.get("operations")

    def instructions(self) -> list:
        """The CircuitInstructions, made as add_gate would have made them, sharing what it shares."""
        return _block_instructions(_Calls(self, 0, self.count()))

    def block_arrays(self):
        """
        (ends, gate ids, kinds) of the blocks as int64 arrays (each block's operations ending at
        its end, from the end of the one before), the params of each block (a list), the number of
        operations, and (qudits, targets) of the operations as int64 arrays (0 where there is
        none).  None if an index does not fit in int64.  Kept until the next append.
        """
        count = self._packed()
        cache = self._cache
        if cache is not None and cache[0] == count:
            return cache[1]
        native = _backend_module()._native()
        if native is not None:
            # The loop below in one pass.  An append by another thread may add a call to it.
            if self.odd or _NATIVE_STORE[0] is None:
                result = native.store_block_arrays(self._tuples(0, count), count)
            else:
                result = native.store_arrays(self)
                count = len(result[3])
            self._cache = (count, result)
            self._derived = {}
            return result
        if not self.odd:
            from ._tls import np
            rows = np.frombuffer(bytes(self.rows[:32 * count]), dtype=_ROW_TYPE)
            ends = rows["end"].copy()
            size = int(ends[-1]) if count else 0
            result = (ends, rows["gate"].astype(np.int64), (rows["kind"] & 3).astype(np.int64),
                      self._pass_params(count), size,
                      np.frombuffer(self.qudits[:8 * size], dtype=np.int64).copy(),
                      np.frombuffer(self.targets[:8 * size], dtype=np.int64).copy(), ends.tolist())
            self._cache = (count, result)
            self._derived = {}
            return result
        blocks = self._tuples(0, count)
        qudits, targets, counts = array("q"), array("q"), array("q")
        gate_ids, kinds, params = array("q"), array("q"), []
        try:
            for block in blocks:
                controls, block_targets, gate_id, kind = block[:4]
                n = len(controls)
                counts.append(n)
                gate_ids.append(gate_id)
                kinds.append(kind)
                params.append(block[4])
                if kind & 1:
                    qudits.extend(controls)
                else:
                    qudits.append(0)
                if kind & 2:
                    targets.extend(block_targets)
                else:
                    targets.frombytes(bytes(8 * n))
        except (OverflowError, TypeError):
            result = None
        else:
            from ._tls import np
            ends = np.cumsum(np.frombuffer(counts, dtype=np.int64)) if count else np.zeros(0, dtype=np.int64)
            result = (ends, np.array(gate_ids, dtype=np.int64), np.array(kinds, dtype=np.int64), params,
                      int(ends[-1]) if count else 0, np.array(qudits, dtype=np.int64),
                      np.array(targets, dtype=np.int64), ends.tolist())
        self._cache = (count, result)
        self._derived = {}
        return result

    def _arrays(self):
        result = self.block_arrays()
        if result is None:
            raise OverflowError("a qudit index of the circuit does not fit in int64")
        return result

    def __len__(self):
        arrays = self.block_arrays()
        if arrays is not None:
            return arrays[4]
        # An index outside int64: count without the arrays, so callers can fall back to the list.
        return sum(len(block[0]) for block in self._tuples())

    def _instruction(self, index: int, block: int, ends):
        gate_id, head, end, _, kind, _ = _ROW.unpack_from(self.rows, 32 * block)
        if kind & _ODD_ROW:
            controls, targets, gate_id, kind, params, gate_data, gate_name, name = self.odd[block]
            offset = index - (ends[block - 1] if block else 0)
        else:
            gate_data, gate_id, name, gate_name, _, _ = self.heads[head]
            gate_name, params = gate_name.upper(), self._params(block)
            # The end of the call, in `ends` and in the arrays: an odd row can hold another number of
            # entries there than its tuple does.
            offset = 8 * (index - ends[block] + end)
            controls = _INT64.unpack_from(self.qudits, offset) if kind & 1 else None
            targets = _INT64.unpack_from(self.targets, offset) if kind & 2 else None
            offset = 0
        instruction = CircuitInstruction.__new__(CircuitInstruction)
        instruction.gate_data = gate_data
        instruction.gate_name = gate_name
        instruction.qudit_index = controls[offset] if kind & 1 else None
        instruction.target_index = targets[offset] if kind & 2 else None
        instruction.gate_id = gate_id
        instruction.name = name
        instruction.params = params
        return instruction

    def __getitem__(self, index):
        """
        A new CircuitInstruction equal to the one at index of the list the store would make,
        sharing its objects (params and the others).  For the compile passes that read a few.
        """
        arrays = self._arrays()
        size, ends = arrays[4], arrays[7]
        index = operator.index(index)
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError("operation index out of range")
        return self._instruction(index, bisect_right(ends, index), ends)

    def __iter__(self):
        return iter(self.instructions())

    def fields(self):
        """
        (gate ids, qudit indices, target indices, qudit is None, target is None) of the
        operations as new NumPy arrays, as `sdim._backend.instruction_fields` reads a list.
        """
        arrays = self._arrays()
        cache = self._cache
        if cache[1] is not arrays or len(cache) == 2:
            ends, gate_ids, kinds, _, size, qudits, targets, _ = arrays
            from ._backend import _native
            native = _native()
            columns = None if native is None else native.store_fields(ends, gate_ids, kinds, qudits, targets)
            if columns is None:
                from ._tls import np
                counts = np.diff(ends, prepend=0)
                columns = (np.repeat(gate_ids, counts), qudits, targets, np.repeat((kinds & 1) == 0, counts),
                           np.repeat((kinds & 2) == 0, counts))
            elif cache[1] is not arrays:
                return columns      # new arrays already
            if cache[1] is arrays:
                self._cache = (*cache, columns)
        else:
            columns = cache[2]
        return tuple(column.copy() for column in columns)

    def heads_at(self, positions) -> list:
        """
        For each of `positions` (valid indices, increasing), the first CircuitInstruction of its
        block, made once per block while the arrays are kept.  Every operation of a block has the
        gate id, name, params and gate data of its first, so a pass that reads only those reads it
        in place of the operation's own.
        """
        from ._tls import np
        arrays = self._arrays()
        ends = arrays[7]
        heads = self._derived.setdefault("heads", {})
        made = []
        for block in np.searchsorted(arrays[0], positions, side="right").tolist():
            head = heads.get(block)
            if head is None:
                head = heads[block] = self._instruction(ends[block - 1] if block else 0, block, ends)
            made.append(head)
        return made

    def instructions_at(self, positions) -> list:
        """
        CircuitInstructions equal to those at positions (a list of valid indices, increasing),
        made a whole block at a time where positions holds all of one.  Each is made once while the
        arrays are kept (until the next append), and given again to later calls: the compile
        passes only read them, as they read the instructions of a circuit's list.
        """
        ends = self._arrays()[7]
        known = self._derived.setdefault("instructions", {})
        made = list(map(known.get, positions))
        if None not in made:
            return made
        made = []
        at, count = 0, len(positions)
        while at < count:
            index = positions[at]
            block = bisect_right(ends, index)
            start = ends[block - 1] if block else 0
            last = at + ends[block] - 1 - start
            if index == start and last < count and positions[last] == ends[block] - 1:
                made.extend(_block_instructions(_Calls(self, block, block + 1)))
                at = last + 1
            else:
                made.append(self._instruction(index, block, ends))
                at += 1
        known.update(zip(positions, made))
        return made

    def subset(self, keep) -> "_OperationStore":
        """
        A store of the operations where `keep` (a bool array over the operations) is true, in
        order, each sharing its block's objects as here.  The store for a mask is kept with the
        arrays (until the next append) and given again while nothing has made its list.
        """
        ends, gate_ids, kinds, params, _, qudits, targets, _ = self._arrays()
        subsets = self._derived.setdefault("subsets", {})
        key = keep.tobytes()
        store = subsets.get(key)
        if store is not None and not store.closed:
            return store
        from ._tls import np
        starts = np.concatenate(([0], ends[:-1])) if len(ends) else ends
        counts = np.add.reduceat(keep.astype(np.int64), starts) if len(ends) else ends
        kept = np.flatnonzero(counts)
        new_ends = np.cumsum(counts[kept])
        if self.odd:
            blocks = self._tuples(0, len(ends))
            new = []
            for block, start, count, size in zip(kept.tolist(), starts[kept].tolist(), counts[kept].tolist(),
                                                 (ends - starts)[kept].tolist()):
                if count == size:
                    new.append(blocks[block])
                else:
                    controls, block_targets, *rest = blocks[block]
                    mask = keep[start:start + size].tolist()
                    new.append((list(compress(controls, mask)),
                                None if block_targets is None else list(compress(block_targets, mask)), *rest))
            store = _OperationStore(new)
            # The rows made of tuples would hand out dicts of their own.
            for row, block in enumerate(new):
                store._keep(row, block)
        else:
            store = _OperationStore()
            rows = np.frombuffer(bytes(self.rows[:32 * len(ends)]), dtype=_ROW_TYPE)[kept]
            rows["end"] = new_ends
            store.rows = bytearray(rows.tobytes())
            store.qudits, store.targets = bytearray(qudits[keep].tobytes()), bytearray(targets[keep].tobytes())
            store.heads, store.params = self.heads[:], self.params[:]
            store.terms, store.term_ends = self.terms[:], self.term_ends[:]
        # Its arrays, read off these ones.
        store._cache = (len(kept), (new_ends, gate_ids[kept], kinds[kept], [params[block] for block in kept.tolist()],
                                   int(new_ends[-1]) if len(kept) else 0, qudits[keep], targets[keep],
                                   new_ends.tolist()))
        if len(subsets) < 4 or key in subsets:
            subsets[key] = store
        return store

    def params_at(self, positions) -> list:
        """The params object of the operations at positions (an int64 array of valid indices)."""
        from ._tls import np
        ends, _, _, params, _, _, _, _ = self._arrays()
        blocks = np.searchsorted(ends, positions, side="right").tolist()
        return [params[block] for block in blocks]

    def __str__(self):
        lines = []
        count = self.count()
        if self.rows and not self.pending and not self.odd:
            rows = list(_ROW.iter_unpack(bytes(self.rows[:32 * count])))
            end = rows[-1][2] if rows else 0
            qudits = array("q", bytes(self.qudits[:8 * end])).tolist()
            targets = array("q", bytes(self.targets[:8 * end])).tolist()
            start = 0
            for row, (gate_id, _, end, _, kind, _) in enumerate(rows):
                if gate_id >= 27:
                    params = self._params(row)
                    text = [_magic_instruction_text(gate_id, qudits[i] if kind & 1 else None,
                                                    targets[i] if kind & 2 else None, params) for i in range(start, end)]
                    if None not in text:
                        lines.extend(text)
                        start = end
                        continue
                if not kind & 1:
                    lines.append(f"{gate_id} None None")
                elif kind & 2:
                    lines.extend([f"{gate_id} {c} {t}" for c, t in zip(qudits[start:end], targets[start:end])])
                else:
                    lines.extend([f"{gate_id} {c} None" for c in qudits[start:end]])
                start = end
            return "\n".join(lines)
        for controls, targets, gate_id, kind, params, *_ in self._tuples():
            if type(gate_id) is int and gate_id >= 27:
                text = [_magic_instruction_text(gate_id, c, t, params)
                        for c, t in zip(controls, repeat(None) if targets is None else targets)]
                if None not in text:
                    lines.extend(text)
                    continue
            if not kind & 1:
                lines.append(f"{gate_id} None None")
            elif kind & 2:
                lines.extend(f"{gate_id} {c} {t}" for c, t in zip(controls, targets))
            else:
                lines.extend(f"{gate_id} {c} None" for c in controls)
        return "\n".join(lines)


def _block_instructions(blocks) -> list:
    """The CircuitInstructions of calls, given as _Calls or as the tuples of a store's `blocks`, in order."""
    if type(blocks) is _Calls and _NATIVE_STORE[0] is not None and not blocks.store.pending and not blocks.store.odd:
        made = _NATIVE_STORE[0].store_instructions(blocks.store, CircuitInstruction, blocks.start, blocks.stop)
        if made is not None:
            return made
    made = []
    for controls, targets, gate_id, kind, params, gate_data, gate_name, name in blocks:
        made.extend(_new_instructions((gate_data, gate_id, name), gate_name, controls, targets, params))
    return made


def operations_of(circuit):
    """
    The operations of a circuit as they are held: the list of `Circuit.operations`, or an
    _OperationStore when that list has not been made yet (reading it would make it).
    """
    return circuit.__dict__.get("operations")


# Attribute lookups can re-enter here.  A fork releases it in the child (see _after_fork_in_child).
_RUN_LOCK_MADE = RLock()


def _run_lock_of(circuit):
    """
    circuit._run_lock, made here once for a Circuit that has none: one made without __post_init__
    or __setstate__ (with object.__new__, or by a subclass whose __init__ does not call Circuit's),
    which daa2041 ran as any other.  As __post_init__ makes it: the store's lock, else a new one.
    """
    try:
        return circuit._run_lock
    except AttributeError:
        pass
    with _RUN_LOCK_MADE:
        try:
            return circuit._run_lock
        except AttributeError:
            operations = circuit.__dict__.get("operations")
            lock = operations.lock if type(operations) is _OperationStore else RLock()
            object.__setattr__(circuit, "_run_lock", lock)
            return lock


@dataclass(init=False, repr=False, eq=False)
class Circuit:
    """
    Represents a quantum circuit.

    This class encapsulates the structure and operations of a quantum circuit,
    including the number of qudits, their dimension, and the sequence of gate operations.

    Attributes:
        num_qudits (int): The number of qudits in the circuit.
        dimension (int): The dimension of each qudit (default is 2 for qubits).
        operations (list): A list of CircuitInstruction objects representing the circuit operations.
        gate_data (GateData): Contains information about available gates.

    Raises:
        ValueError: If num_qudits is less than 1, or dimension is less than 2 or at least 2**31.
        TypeError: If num_qudits or dimension is not an integer (floats and bools are not).
    """
    # Keep synchronization out of vars(), as well as out of pickles and copies.
    __slots__ = ("_run_lock", "__dict__", "__weakref__")

    num_qudits: int
    dimension: int = 2
    operations: list = None
    gate_data: GateData = None

    # The methods @dataclass made (see sdim.gatedata._dataclass_repr).
    def __init__(self, num_qudits: int, dimension: int = 2, operations: list = None, gate_data: GateData = None) -> None:
        self.num_qudits = num_qudits
        self.dimension = dimension
        self.operations = operations
        self.gate_data = gate_data
        self.__post_init__()

    __repr__ = _dataclass_repr("Circuit", ("num_qudits", "dimension", "operations", "gate_data"))
    __eq__ = _dataclass_eq("Circuit", ("num_qudits", "dimension", "operations", "gate_data"))

    def __post_init__(self):
        """
        Performs post-initialization checks and setups.
        """
        if self.num_qudits < 1:
            raise ValueError("Number of qudits must be greater than 0")
        if self.dimension < 2:
            raise ValueError("Dimension must be greater than 1")
        if self.dimension >= 2 ** 31:
            # Products of two values mod q must fit in int64 throughout the simulators.
            raise ValueError("Dimension must be less than 2**31")
        # Store Python ints: a NumPy dimension breaks pow(a, -1, d) and overflows in products.
        if type(self.num_qudits) is not int or type(self.dimension) is not int:
            # Floats have no __index__; bools have one, but are not sizes either.
            for name in ("num_qudits", "dimension"):
                value = getattr(self, name)
                if _is_bool(value) or not hasattr(value, "__index__"):
                    raise TypeError(f"{name} must be an integer, not {value!r}")
                setattr(self, name, operator.index(value))
        fields = self.__dict__
        if not fields["operations"]:
            fields["operations"] = _OperationStore()
        operations = fields["operations"]
        self._run_lock = operations.lock if type(operations) is _OperationStore else RLock()
        self.gate_data = self.gate_data or GateData(self.dimension)

    def __getstate__(self):
        # The pickle holds the list of instructions, as it always has.
        self.operations
        return self.__dict__

    def __setstate__(self, state):
        # Interned names, as pickle sets them without a __setstate__ (a loaded circuit pickles again
        # to the bytes it did at daa2041, whose Circuit had none).
        self.__dict__.update((sys.intern(k) if type(k) is str else k, v) for k, v in state.items())
        self._run_lock = RLock()
    
    def add_gate(self, gate_name: str, control: Union[int, List[int], None] = None, target: Union[int, List[int], None] = None, **kwargs):
        """
        Adds gate operation(s) to the circuit.

        A one-qudit gate takes only control, and a list there adds the gate to each qudit.  The
        non-Clifford gates T and T_INV (see sdim.gatedata.t_phase_exponent) need an odd prime q;
        the stabilizer simulators and sdim.dem refuse them, and sdim.magic handles them.  A
        two-qudit gate (CNOT, CNOT_INV, CZ, CZ_INV, SWAP, N2) takes both control and target.  When
        one of them is a list, the other qudit is paired with each entry; two lists of the same
        length are paired up in order.  DETECTOR, LOGICAL_OBSERVABLE and TICK take no qudits.
        Qudit indices are stored as Python ints, NumPy integers included.

        Args:
            gate_name (str): The name of the gate to add.
            control (int or List[int], or None, optional): The index or indices of the control qudit(s), or of the qudit(s) of a one-qudit gate.  Only DETECTOR, LOGICAL_OBSERVABLE and TICK are given without one.
            target (int, List[int], or None, optional): The index or indices of the target qudit(s).  Only for two-qudit gates.

        Optional parameters:
            noise_channel (str): Channel type for N1.  Valid channels are "f", "p", and "d" for flip errors, phase errors, and depolarizing noise, respectively.  Defaults to "d", except with pauli_probs.  The older key `channel` is still accepted.
            prob (float): Error probability for N1, and for N2 when no prob_dist is given.  For N2 it is two-qudit depolarizing: with probability prob, a uniformly random non-identity two-qudit Pauli is applied.  Defaults to 0.01, except with pauli_probs.
            prob_dist (List[float]): Probability distribution for a general two-qudit Pauli channel on N2, used instead of prob.  An n-qudit Pauli channel applies powers of Pauli X and Pauli Z to n distinct qudits, which can be written as a tuple of powers (x_1, z_1,   x_2, z_2,   ...,  x_n, z_n).  The j-th entry in the distribution is the probability that the channel applies an n-qudit Pauli corresponding to the j-th tuple in lexicographic order of n-qudit tuples of Pauli powers.  It has q**4 entries, so it is only practical for small q.  sdim.dem.DetectorErrorModel.from_circuit reads one of at most 10**7 entries and keeps its non-zero entries as a table mechanism; pauli_probs gives the same channel at any q.
            pauli_probs (Mapping): A general Pauli channel for N1 or N2, with one probability per Pauli.  It replaces noise_channel and prob on N1 and prob and prob_dist on N2, which cannot be given with it, and those parameters then get no default.  Each key names one non-identity Pauli, or one class of Paulis (a class key, see below).  For N1 a key is a word X^a Z^b such as "X", "X2", "Z3", "XZ", "X2Z" or "X^2Z" (an omitted exponent is 1), or the tuple of exponents (a, b).  For N2 it is two words joined by a comma, with I for the identity on one qudit, such as "Z,Z", "X2Z,I" or "I,Z3", or the tuple (a1, b1, a2, b2) in the (x1, z1, x2, z2) order of prob_dist.  Exponents run from 1 to q - 1 in words and from 0 to q - 1 in tuples, and are never reduced mod q.  sdim.pauli_channel.parse_pauli_key reads the keys and lists the ones it refuses.  A class key writes * in place of the exponents: "X*", "Z*" and "X*Z*" for N1, and two such words or I for N2, such as "Z*,Z*", "X*,I" or "X*Z*,X*Z*" (a caret is allowed, "X^*").  It names the Paulis whose non-zero exponents sit exactly on its starred letters, and its probability is their total, spread uniformly over them: "X*" with probability p applies X^a with probability p / (q - 1) for each a in 1 .. q - 1, and "X*Z*" gives each of its (q - 1)**2 Paulis p / (q - 1)**2.  Its tuple form holds the string "*" on each starred coordinate and 0 on the others, such as ("*", 0) for "X*" and (0, "*", 0, "*") for "Z*,Z*".  A class key cannot mix * with a fixed exponent ("X*Z", "X*,Z") or put * on I, and one mapping holds class keys only or Pauli keys only, since a mixed channel is not uniform on classes.  Class keys are the form of a biased channel at large q: a class costs one entry whatever q is.  sdim.dem.DetectorErrorModel.from_circuit splits a channel of class keys exactly into independent subgroup mechanisms and raises a ValueError that names the gate when no such split exists (a negative rate).  A table that lists every Pauli compiles to an exact table mechanism instead, at small q.  The entries are disjoint outcomes: the gate applies the Pauli of a key with the probability given for it and the identity otherwise.  The probabilities must be finite and not negative, and their exact sum, the probability that the gate applies a non-identity Pauli, must not exceed 1 (a sum above 1 by even 5e-324 is refused).  Two keys for the same Pauli, such as "X" and (1, 0), are refused.  The gate stores the channel as params["pauli_probs"], a dict that maps each Pauli's exponent tuple (a, b) or (a1, b1, a2, b2), as Python ints, to its probability as a Python float, with the keys in sorted order and the zero entries left out.  The keys of class entries are their tuples of 0 and "*", sorted as their 0 / 1 support patterns (Z*, X*, X*Z* for N1).  params holds no other key, and all the gates of one call share it.  When pauli_probs is already such a dict (the params["pauli_probs"] of another gate, say), the gate stores that dict itself, so gates of several calls share one table, as they share a flat prob_dist.  Such a dict that sdim stored recently is not checked again, so passing it back costs the same whatever its number of entries.  Do not change it afterwards: a table changed in place with its number of entries unchanged is still trusted by later add_gate calls and is not checked again by them.  sdim.dem.DetectorErrorModel.from_circuit still checks every stored table.  Such a change can also leave the keys out of sorted order in params and in the write_circuit text.  Otherwise the gate stores a new dict.  The cost is linear in the number of entries and does not grow with q.  pauli_probs=None is the same as leaving it out.  sdim.dem.DetectorErrorModel.from_circuit compiles a table of Pauli keys into a table mechanism, and a table of class keys into its exact split into at most 3 (N1) or 15 (N2) subgroup mechanisms.  Program.simulate runs them on every path: the gate fires with the sum of the entries and then applies each listed Pauli with its share of that sum.  A class entry is picked the same way, and then each starred exponent is drawn uniformly from 1 .. q - 1, exactly at every q below 2**31, at a cost that does not depend on q.  sdim.dem_legacy does not support them and raises a ValueError for them.
            a (int): The scalar of MUL, which maps |j> to |a j mod q>.  Required.  It must be an integer coprime to the dimension q; only a mod q matters, so negative values and values of at least q are fine.  scalar is another name for it.

        Returns:
            None: The operation(s) are appended to this circuit in place.

        Raises:
            ValueError: If the input combination is invalid: a two-qudit gate without both a control
                and a target, a one-qudit gate without a qudit or with a target, the same qudit
                twice, None in a list of qudits, an unknown parameter, an invalid parameter value
                (such as a MUL scalar that is not an integer coprime to q or an invalid pauli_probs),
                or pauli_probs together with another parameter of the channel.  Also for T or T_INV
                (alias T_DAG) unless q is an odd prime.
            TypeError: If a qudit index is not an integer.
        """
        if _append_known(self, gate_name, control, target, kwargs):
            return
        if (type(control) is str or type(target) is str) and self._takes_text(gate_name):
            # A measurement record (CNOT rec[-1] 3) or a Pauli product (TPP X0*Y1).
            self._add_text_gate(gate_name, control, target, kwargs)
            return
        fields = self.__dict__
        operations = fields.get("operations")
        # Lists of Python ints for uniform processing (see _qudit_list).  A list is converted here,
        # and handed to _qudit_list only when that fails, for its error.  A one-dimensional NumPy
        # integer array is converted in one step (see _exact_array_qudit_list), to the same ints.
        if control is None:
            has_control = False
        else:
            has_control = True
            if type(control) is int:
                control = [control]
            elif type(control) is list:
                try:
                    converted = [*map(_index, control)]
                except TypeError:
                    # _qudit_list raises the error, outside this block: inside it, the error would
                    # carry this one as its __context__ and print the traceback twice.
                    converted = None
                if converted is None and any(type(c) is str for c in control) and self._takes_text(gate_name):
                    self._add_text_gate(gate_name, control, target, kwargs)
                    return
                control = _qudit_list(control, "control") if converted is None else converted
            else:
                control = _exact_array_qudit_list(control, "control")
        if target is None:
            has_target = False
        else:
            has_target = True
            if type(target) is int:
                target = [target]
            elif type(target) is list:
                try:
                    converted = [*map(_index, target)]
                except TypeError:
                    converted = None
                if converted is None and any(type(t) is str for t in target) and self._takes_text(gate_name):
                    self._add_text_gate(gate_name, control, target, kwargs)
                    return
                target = _qudit_list(target, "target") if converted is None else converted
            else:
                target = _exact_array_qudit_list(target, "target")

        gate_data = fields["gate_data"]
        if type(operations) is _OperationStore and type(gate_name) is str and type(self) is Circuit:
            # A call like one checked before (see _known_call) skips _check_gate.
            key = (gate_name, control is None, target is None, *kwargs)
            known = _known_call(gate_data, key, kwargs, self.dimension) if _make_instructions is _new_instructions else None
            if known is not None:
                kwargs, gate_name_upper, gate_id, name = known
                if not has_control:
                    control = (None,)
                elif has_target:
                    if len(control) == 1:
                        control = control * len(target)
                    elif len(target) == 1:
                        target = target * len(control)
                    elif len(control) != len(target):
                        raise ValueError("Invalid combination of control and target qubits")
                    if any(map(operator.eq, control, target)):
                        raise ValueError(f"{name} needs two different qudits.")
                if control:
                    operations.append((control, target, gate_id, (control[0] is not None) | (target is not None) << 1,
                                       kwargs, gate_data, gate_name_upper, name))
                return
            before = tuple(kwargs.items())
        else:
            key = None
        gate_name_upper, primary_name = self._check_gate(gate_name, has_control, has_target, kwargs)
        if primary_name == "CCZ" and has_control:
            # CCZ a b c: the qudits in groups of three, one gate per group (see _add_ccz).
            self._add_ccz(gate_name, control)
            return

        if not has_control:
            if not has_target:
                # DETECTOR, LOGICAL_OBSERVABLE and TICK: one instruction without qudits.
                control = (None,)
            else:
                # A target without a control.  The arity check has refused every known gate of
                # one or two qudits, so this fails as it always has, on len(None).
                len(control)
        elif has_target:
            # Generate all combinations of control and target qubits
            if len(control) == 1:
                control = control * len(target)
            elif len(target) == 1:
                target = target * len(control)
            elif len(control) != len(target):
                raise ValueError("Invalid combination of control and target qubits")

            if any(map(operator.eq, control, target)):
                raise ValueError(f"{primary_name} needs two different qudits.")

        if type(gate_data) is not GateData or _lookups_replaced(gate_data):
            # A subclass, or a replaced get_gate_id or get_gate_name, may answer in its own way,
            # every time, and the instructions made before one of them raises stay in the circuit.
            for c, t in zip(control, repeat(None) if target is None else target):
                with _run_lock_of(self):
                    self.operations.append(CircuitInstruction(self.gate_data, gate_name_upper, c, t, params=kwargs))
            return
        if not control:
            return
        # What CircuitInstruction.__post_init__ looks up, the same for every instruction of the call.
        gate_id = gate_data.get_gate_id(gate_name_upper)
        if gate_id is None:
            raise ValueError(f"Gate {gate_name_upper} not found")
        head = (gate_data, gate_id, gate_data.get_gate_name(gate_id))
        if key is not None:
            _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, head[2])
        if type(operations) is _OperationStore and _make_instructions is _new_instructions:
            operations.append((control, target, gate_id, (control[0] is not None) | (target is not None) << 1,
                               kwargs, gate_data, gate_name_upper, head[2]))
            return
        if len(control) == 1:
            # One instruction (DETECTOR, TICK, M on one qudit, ...): no list to make.
            gate_data, gate_id, name = head
            instruction = CircuitInstruction.__new__(CircuitInstruction)
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = control[0]
            instruction.target_index = None if target is None else target[0]
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = kwargs
            with _run_lock_of(self):
                self.operations.append(instruction)
        else:
            with _run_lock_of(self):
                self.operations.extend(_make_instructions(head, gate_name_upper, control, target, kwargs))

    def _check_gate(self, gate_name, has_control: bool, has_target: bool, kwargs: dict):
        """
        The checks of add_gate that do not look at the qudit indices, run once per call.

        Fills in the parameter defaults and stores the canonical form of a pauli_probs table in
        kwargs, in place.

        Args:
            gate_name (str): The gate name as given.
            has_control (bool): Whether a control qudit (or list of them) is given.
            has_target (bool): Whether a target qudit (or list of them) is given.
            kwargs (dict): The gate parameters, changed in place.

        Returns:
            tuple: The gate name in upper case and the primary name it resolves to.

        Raises:
            ValueError: As add_gate, for the arity of the gate, T or T_INV at a dimension that is
                not an odd prime, and unknown or invalid parameters.
        """
        gate_name_upper = gate_name.upper()
        primary_name = self.gate_data.aliasMap.get(gate_name_upper, gate_name_upper)
        gate = self.gate_data.gateMap.get(primary_name)

        # A missing qudit used to be stored as None, which the frame sampler read as the last
        # qudit and the tableau could not apply.  A target given to a one-qudit gate was silently
        # ignored.
        if gate and gate.arg_count == 1:
            if has_target:
                raise ValueError(f"{primary_name} acts on one qudit and takes no target; "
                                 "to apply it to several qudits, give them as a list.")
            if not has_control:
                raise ValueError(f"{primary_name} acts on one qudit: give its qudit, or a list of qudits.")
        elif gate and gate.arg_count == 2 and not (has_control and has_target):
            raise ValueError(f"{primary_name} acts on two qudits: give both a control and a target qudit.")

        # T, T_INV and the other gates that only sdim.magic runs exist only for prime q, q = 2
        # included (see sdim.gatedata.t_phase_exponent).
        if primary_name in _MAGIC_GATES:
            _check_t_dimension(self.dimension, primary_name)
            if gate and gate.arg_count != 1 and primary_name in _GATE_PARAMS:
                self._check_magic_gate(primary_name, has_control, has_target, kwargs)
        elif primary_name in _SKIPPED_ANNOTATIONS:
            self._check_annotation(primary_name, has_control, has_target, kwargs)

        # Gates other than N1, N2 and MUL (H, CNOT, M, TICK, DETECTOR, ...): of the code below, only
        # the defaults apply to them.
        if primary_name not in _GATE_PARAMS:
            if gate and gate.defaults:
                for key, value in gate.defaults.items():
                    kwargs.setdefault(key, value)
            return gate_name_upper, primary_name

        # Accept the older N1 parameter name.  This has to happen before the defaults are filled in,
        # otherwise the default noise_channel would shadow it.
        if primary_name == "N1" and "channel" in kwargs and "noise_channel" not in kwargs:
            kwargs["noise_channel"] = kwargs.pop("channel")

        # pauli_probs gives the whole channel of N1 or N2, so the defaults of the other channel
        # parameters are not filled in, and giving one of them too is an error.
        pauli_probs = None
        if "pauli_probs" in kwargs and primary_name in ("N1", "N2"):
            if kwargs["pauli_probs"] is None:
                del kwargs["pauli_probs"]
            else:
                pauli_probs = kwargs["pauli_probs"]
                others = sorted(_GATE_PARAMS[primary_name] - {"pauli_probs"})
                conflicts = [key for key in others if key in kwargs]
                if conflicts:
                    raise ValueError(f"{primary_name} pauli_probs cannot be combined with {' or '.join(conflicts)}. "
                                     f"pauli_probs gives the whole channel, so leave out {' and '.join(others)}.")

        if gate and gate.defaults and pauli_probs is None:
            for key, value in gate.defaults.items():
                kwargs.setdefault(key, value)

        allowed = _GATE_PARAMS.get(primary_name)
        if allowed is not None and set(kwargs) - allowed:
            raise ValueError(f"{primary_name} does not take {sorted(set(kwargs) - allowed)}; "
                             f"its parameters are {sorted(allowed)}.")

        if pauli_probs is not None:
            # The stored form described in the docstring, which the simulators and sdim.dem read.
            kwargs["pauli_probs"] = _reuse_or_canonical(pauli_probs, self.dimension, gate.arg_count,
                                                        f"{primary_name} pauli_probs")
        elif primary_name == "N1":
            if kwargs["noise_channel"] not in ("d", "f", "p"):
                raise ValueError(f"N1 noise_channel must be 'd', 'f' or 'p', not {kwargs['noise_channel']!r}.")
            if not 0.0 <= float(kwargs["prob"]) <= 1.0:
                raise ValueError(f"N1 prob must be between 0 and 1, not {kwargs['prob']}.")
        elif primary_name == "N2" and kwargs.get("prob_dist") is None:
            if not 0.0 <= float(kwargs["prob"]) <= 1.0:
                raise ValueError(f"N2 prob must be between 0 and 1, not {kwargs['prob']}.")
        elif primary_name == "N2":
            # Same checks (and messages) as the simulators.  A (q, q, q, q) array is accepted and
            # stored flat, in the (x1, z1, x2, z2) lexicographic order the simulators use.
            from .program import _prob_dist_cdf
            from ._tls import np
            dist = np.asarray(kwargs["prob_dist"], dtype=float)
            if dist.ndim != 1:
                # Flat inputs are stored as given, so gates sharing one distribution keep sharing it.
                kwargs["prob_dist"] = dist = dist.reshape(-1)
            _prob_dist_cdf(dist, self.dimension)
        elif primary_name == "MUL":
            # The simulators read the scalar as int(a) % q and need it to be invertible mod q.
            scalar = kwargs.get("a", kwargs.get("scalar"))
            if scalar is None:
                raise ValueError("MUL needs its scalar, as a= (or scalar=).")
            try:
                value = int(scalar)
            except (TypeError, ValueError, OverflowError):
                value = None
            # int() would truncate 2.5 to 2.  Text such as "2" is fine, the simulators call int() too.
            if value is None or (not isinstance(scalar, str) and value != scalar):
                raise ValueError(f"MUL scalar must be an integer, not {scalar!r}.")
            if math.gcd(value % self.dimension, self.dimension) != 1:
                raise ValueError(f"MUL scalar {scalar} is not coprime with the dimension {self.dimension}.")

        return gate_name_upper, primary_name

    def _check_magic_gate(self, primary_name: str, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """
        The checks of _check_gate for CCZ, TPP, TPP_INV, SPP, SPP_INV and FEEDBACK, whose qudits or
        Pauli product are parameters.  Stores the parameters in their canonical form, in place:
        a CCZ's "qudits" as a tuple of three distinct ints in [0, num_qudits), a Pauli product as
        its canonical text (sdim.gatedata.parse_pauli_product), and a FEEDBACK's "rec" as an int.

        Raises:
            ValueError: For qudits given in the wrong place, a missing or unknown parameter, or an
                invalid value.
        """
        allowed = _GATE_PARAMS[primary_name]
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"{primary_name} does not take {sorted(unknown)}; its parameters are {sorted(allowed)}.")
        missing = sorted(allowed - set(kwargs))
        if primary_name == "CCZ":
            if has_target or (has_control and kwargs) or (not has_control and not kwargs):
                raise ValueError("CCZ acts on three qudits: give them as a list, add_gate('CCZ', [a, b, c]) (a list of "
                                 "3 k qudits adds k gates), or as qudits=(a, b, c).")
            if not has_control:
                try:
                    qudits = tuple(map(_index, kwargs["qudits"]))
                except TypeError:
                    raise ValueError(f"CCZ qudits must be three qudit indices, not {kwargs['qudits']!r}.") from None
                n = self.num_qudits
                if len(qudits) != 3 or any(not -n <= q < n for q in qudits):
                    raise ValueError(f"CCZ qudits must be three qudit indices of the circuit's {n} qudits, "
                                     f"not {kwargs['qudits']!r}.")
                qudits = tuple(q + n if q < 0 else q for q in qudits)
                if len(set(qudits)) != 3:
                    raise ValueError(f"CCZ needs three different qudits, not {qudits}.")
                kwargs["qudits"] = qudits
            return
        if primary_name == "FEEDBACK":
            if not has_control or has_target or missing:
                raise ValueError("FEEDBACK is a Pauli controlled by a measurement record: write it as "
                                 "add_gate('CNOT', 'rec[-1]', qudit) (or CNOT_INV, CZ, CZ_INV, CY), or give its qudit "
                                 "with rec= and pauli= ('X', 'X_INV', 'Z', 'Z_INV' or 'Y').")
            record = kwargs["rec"]
            if _is_bool(record) or not hasattr(record, "__index__"):
                raise ValueError(f"FEEDBACK rec must be an integer record index, not {record!r}.")
            kwargs["rec"] = _index(record)
            if kwargs["pauli"] not in FEEDBACK_GATE_OF_PAULI:
                raise ValueError(f"FEEDBACK pauli must be one of {sorted(FEEDBACK_GATE_OF_PAULI)}, "
                                 f"not {kwargs['pauli']!r}.")
            return
        # TPP, TPP_INV, SPP, SPP_INV
        if has_control or has_target or missing:
            raise ValueError(f"{primary_name} acts on the qudits of its Pauli product: give the product, as in "
                             f"add_gate('{primary_name}', 'X0*Y1*Z2') or add_gate('{primary_name}', pauli='X0*Y1*Z2').")
        kwargs["pauli"] = parse_pauli_product(kwargs["pauli"], self.dimension, self.num_qudits).text

    def _check_annotation(self, primary_name: str, has_control: bool, has_target: bool, kwargs: dict) -> None:
        """
        The checks of OUTPUT_QUBITS (params "name", a word, and "qudits", distinct qudits of the
        circuit, stored as a tuple of ints in [0, num_qudits)) and DECISION (params "index", a
        non-negative int, and "rec", a record index or the text rec[k], stored as an int).

        Raises:
            ValueError: For qudits given as arguments, a missing or unknown parameter, or an
                invalid value.
        """
        allowed = _GATE_PARAMS[primary_name]
        if has_control or has_target or set(kwargs) != allowed:
            raise ValueError(f"{primary_name} is an annotation without qudit arguments; give its parameters "
                             f"{sorted(allowed)}, as in " + ("add_gate('OUTPUT_QUBITS', name='out', qudits=[0, 1])."
                                                            if primary_name == "OUTPUT_QUBITS" else
                                                            "add_gate('DECISION', index=0, rec=-1)."))
        if primary_name == "OUTPUT_QUBITS":
            name = kwargs["name"]
            if type(name) is not str or not name or any(c.isspace() for c in name):
                raise ValueError(f"OUTPUT_QUBITS name must be a word without spaces, not {name!r}.")
            try:
                qudits = kwargs["qudits"]
                integer = _numpy_type("integer")
                single = isinstance(qudits, int) or (integer is not None and isinstance(qudits, integer))
                qudits = tuple(map(_index, [qudits] if single else qudits))
            except TypeError:
                raise ValueError(f"OUTPUT_QUBITS qudits must be qudit indices, not {kwargs['qudits']!r}.") from None
            n = self.num_qudits
            if any(not -n <= q < n for q in qudits):
                raise ValueError(f"OUTPUT_QUBITS qudits must be qudits of the circuit's {n} qudits, not {qudits}.")
            qudits = tuple(q + n if q < 0 else q for q in qudits)
            if len(set(qudits)) != len(qudits):
                raise ValueError(f"OUTPUT_QUBITS names a qudit twice: {qudits}.")
            kwargs["qudits"] = qudits
            return
        index, record = kwargs["index"], kwargs["rec"]
        if _is_bool(index) or not hasattr(index, "__index__") or _index(index) < 0:
            raise ValueError(f"DECISION index must be a non-negative integer, not {index!r}.")
        kwargs["index"] = _index(index)
        if type(record) is str:
            parsed = _record_index(record)
            if parsed is None:
                raise ValueError(f"DECISION rec must be a record index or rec[k], not {record!r}.")
            record = parsed
        elif _is_bool(record) or not hasattr(record, "__index__"):
            raise ValueError(f"DECISION rec must be a record index or rec[k], not {record!r}.")
        kwargs["rec"] = _index(record)

    def _add_ccz(self, gate_name: str, qudits: list) -> None:
        """Adds CCZ on each group of three of the qudits, in order, as add_gate('CCZ', qudits=group)."""
        if len(qudits) % 3:
            raise ValueError(f"CCZ acts on three qudits, and {len(qudits)} qudits do not split into groups of three.")
        for i in range(0, len(qudits), 3):
            self.add_gate(gate_name, qudits=tuple(qudits[i:i + 3]))

    def _takes_text(self, gate_name) -> bool:
        """
        Whether the gate takes text in place of qudits: a Pauli product (TPP, TPP_INV, SPP,
        SPP_INV) or a measurement record (CNOT, CNOT_INV, CZ, CZ_INV, CY).  Any other gate given
        text raises the TypeError of a qudit index that is not an integer, as it always has.
        """
        if type(gate_name) is not str:
            return False
        name_upper = gate_name.upper()
        primary = self.gate_data.aliasMap.get(name_upper, name_upper)
        return primary in PAULI_PRODUCT_GATES or primary in FEEDBACK_PAULIS or name_upper in FEEDBACK_PAULIS

    def _add_text_gate(self, gate_name: str, control, target, kwargs: dict) -> None:
        """
        Adds a gate whose control or target is given as text: a Pauli product of TPP, TPP_INV, SPP
        or SPP_INV (add_gate('TPP', 'X0*Y1'), or a list of products, one gate each), or a
        measurement record rec[k] that controls a Pauli (add_gate('CNOT', 'rec[-1]', 3)).

        A record control makes a FEEDBACK gate on the target qudit: CNOT (alias CX) applies X^m,
        CNOT_INV X^-m, CZ Z^m, CZ_INV Z^-m and CY the Weyl operator Y^m, with m the recorded value in
        Z_q.  CZ and CZ_INV take the record on either side.  Records and qudits pair up as the
        qudits of a two-qudit gate do: one with each entry of a list, or two lists in order.

        Raises:
            ValueError: For text that is neither, a record on the wrong side, a gate that takes no
                record, or a mix of records and qudits on one side.
        """
        name_upper = gate_name.upper() if type(gate_name) is str else gate_name
        primary = self.gate_data.aliasMap.get(name_upper, name_upper)
        if primary in PAULI_PRODUCT_GATES:
            if target is not None or "pauli" in kwargs:
                raise ValueError(f"{primary} takes one Pauli product: add_gate('{primary}', 'X0*Y1*Z2').")
            products = [control] if type(control) is str else list(control)
            if not products or any(type(p) is not str for p in products):
                raise ValueError(f"{primary} takes Pauli products as text, such as 'X0*Y1*Z2', not {control!r}.")
            for product in products:
                self.add_gate(gate_name, pauli=product, **kwargs)
            return

        def side(value, what):
            # (records, qudits) of one side: a list of record indices or of ints, or None.
            if value is None:
                return None, None
            items = [value] if type(value) is str or not isinstance(value, (list, tuple)) else list(value)
            if any(type(v) is str for v in items):
                records = [_record_index(v) if type(v) is str else None for v in items]
                if None in records:
                    bad = next(v for v, r in zip(items, records) if r is None)
                    if type(bad) is str:
                        raise TypeError(f"{primary} {what} {bad!r} is neither a qudit index nor a measurement record "
                                        "rec[k] such as rec[-1].")
                    raise ValueError(f"{primary} {what} {bad!r}: records and qudits cannot be mixed on one side.")
                return records, None
            return None, value

        control_records, control_qudits = side(control, "control")
        target_records, target_qudits = side(target, "target")
        if primary not in FEEDBACK_PAULIS and name_upper not in FEEDBACK_PAULIS:
            raise ValueError(f"{primary} takes qudit indices, not {control if control_records or control_qudits is None else target!r}. "
                             "A measurement record controls CNOT, CNOT_INV, CZ, CZ_INV and CY only "
                             "(add_gate('CNOT', 'rec[-1]', 3)), and text names the Pauli product of TPP and SPP.")
        pauli_gate = primary if primary in FEEDBACK_PAULIS else name_upper
        if kwargs:
            raise ValueError(f"{pauli_gate} with a measurement record takes no parameters, not {sorted(kwargs)}.")
        if control_records is not None and target_records is not None:
            raise ValueError(f"{pauli_gate} takes one measurement record and one qudit, not two records.")
        if target_records is not None:
            if pauli_gate not in ("CZ", "CZ_INV"):
                raise ValueError(f"{pauli_gate} takes its measurement record as the control: "
                                 f"add_gate('{pauli_gate}', 'rec[-1]', qudit).")
            records, qudits = target_records, control_qudits
        else:
            records, qudits = control_records, target_qudits
        if qudits is None:
            raise ValueError(f"{pauli_gate} with a measurement record needs the qudit it acts on: "
                             f"add_gate('{pauli_gate}', 'rec[-1]', qudit).")
        qudits = _qudit_list(qudits, "target")
        if len(records) == 1:
            records = records * len(qudits)
        elif len(qudits) == 1:
            qudits = qudits * len(records)
        elif len(records) != len(qudits):
            raise ValueError("Invalid combination of control and target qubits")
        pauli = FEEDBACK_PAULI_NAMES[pauli_gate]
        start = 0
        while start < len(records):
            end = start + 1
            while end < len(records) and records[end] == records[start]:
                end += 1
            self.add_gate("FEEDBACK", qudits[start:end], rec=records[start], pauli=pauli)
            start = end

    @contextmanager
    def building(self):
        """
        Yields this circuit without changing the process-wide garbage collector.

        The block is optional: gates are appended immediately, just as outside it.

        Example:
            circuit = Circuit(3, 3)
            with circuit.building():
                for _ in range(1000):
                    circuit.add_gate("CNOT", 0, [1, 2])

        Returns:
            contextlib.AbstractContextManager: A context manager whose value is this circuit.
        """
        yield self

    def add_gates(self, gate_name: str, control=None, target=None, **kwargs):
        """
        Adds many gates of one kind in one call.  The bulk form of add_gate.

        The arguments mean what they mean for add_gate, and the operations appended are equal,
        one for one, to those add_gate(gate_name, control, target, **kwargs) appends.  The
        difference is the cost per gate.  The gate name and the parameters are checked once, by
        Circuit.add_gate on a scratch circuit, and the instructions are then copied from that one
        checked instruction.  The qudit indices are checked for every gate.

        All instructions of one call share one params dict, as they do for add_gate with a list.

        Args:
            gate_name (str): The name of the gate to add.
            control (int, iterable of int, or None): The control qudits, or the qudits of a
                one-qudit gate.  A one-dimensional NumPy integer array is read directly.
            target (int, iterable of int, or None): The target qudits of a two-qudit gate.  One
                qudit on either side is paired with each entry of the other, and two lists of the
                same length are paired up in order.
            **kwargs: The gate parameters, as for add_gate.

        Returns:
            None: The operations are appended to this circuit in place.

        Raises:
            ValueError: In the cases where add_gate raises it, with the same message: an unknown
                gate, a missing or surplus qudit argument, an unknown or invalid parameter, lists
                that cannot be paired, the same qudit twice in a pair, or None in a list of qudits.
            TypeError: If a qudit index is not an integer.
        """
        if _append_known(self, gate_name, control, target, kwargs):
            return
        if ((type(control) is str or type(target) is str
                or (type(control) is list and any(type(c) is str for c in control))
                or (type(target) is list and any(type(t) is str for t in target)))
                and self._takes_text(gate_name)):
            # A measurement record or a Pauli product: add_gate makes these gates.
            self.add_gate(gate_name, control, target, **kwargs)
            return
        fields = self.__dict__
        operations = fields.get("operations")
        controls = _bulk_qudit_list(control, "control")
        targets = _bulk_qudit_list(target, "target")
        if (controls is not None and not controls) or (targets is not None and not targets):
            # An empty list adds nothing.  add_gate still checks the rest of the call.
            self.add_gate(gate_name, controls, targets, **kwargs)
            return

        gate_data = fields["gate_data"]
        key = None
        if type(operations) is _OperationStore and type(gate_name) is str and type(self) is Circuit:
            # A call like one checked before (see _known_call) skips _check_gate.
            key = (gate_name, controls is None, targets is None, *kwargs)
            known = _known_call(gate_data, key, kwargs, self.dimension) if _make_instructions is _new_instructions else None
            if known is not None:
                kwargs, gate_name_upper, gate_id, name = known
                if controls is None:
                    controls = (None,)
                elif targets is not None:
                    if len(controls) == 1:
                        controls = controls * len(targets)
                    elif len(targets) == 1:
                        targets = targets * len(controls)
                    elif len(controls) != len(targets):
                        raise ValueError("Invalid combination of control and target qubits")
                    if any(map(operator.eq, controls, targets)):
                        raise ValueError(f"{name} needs two different qudits.")
                operations.append((controls, targets, gate_id, (controls[0] is not None) | (targets is not None) << 1,
                                   kwargs, gate_data, gate_name_upper, name))
                return
            before = tuple(kwargs.items())

        name_upper = gate_name.upper()
        if gate_data.aliasMap.get(name_upper, name_upper) == "CCZ" and controls is not None:
            # One gate per group of three qudits, each with its own parameters (see add_gate).
            self.add_gate(gate_name, controls, targets, **kwargs)
            return
        if gate_data.aliasMap.get(name_upper, name_upper) not in gate_data.gateMap:
            # An unknown gate.  add_gate reports a pairing or repeated-qudit error before it
            # reports the name, and adds nothing when there are no qudits, so it decides.
            self.add_gate(gate_name, controls, targets, **kwargs)
            return

        if type(gate_data) is GateData:
            # The checks of add_gate, run once, with its errors: of the qudits it only looks at
            # whether they are given (a pair of distinct ones is checked below).
            has_control, has_target = controls is not None, targets is not None
            gate_name_upper, primary_name = self._check_gate(gate_name, has_control, has_target, kwargs)
            if has_target and not has_control:
                len(None)       # add_gate's TypeError for a target without a control
            gate_id = gate_data.get_gate_id(gate_name_upper)
            if gate_id is None:
                raise ValueError(f"Gate {gate_name_upper} not found")
            head = (gate_data, gate_id, gate_data.get_gate_name(gate_id))
            params = kwargs
            if key is not None:
                _remember_call(key, before, kwargs, gate_data, gate_name_upper, primary_name, gate_id, head[2])
        else:
            # The existing checks, run once.  Qudits 0 and 1 stand in for the real ones: add_gate
            # looks at a qudit only to tell whether it is given and whether a pair repeats one.
            probe = Circuit(2, self.dimension, None, gate_data)
            probe.add_gate(gate_name, None if controls is None else 0,
                           None if targets is None else 1, **kwargs)
            template = probe.operations[0]
            head = (template.gate_data, template.gate_id, template.name)
            gate_name_upper, params = template.gate_name, template.params

        if controls is None:
            # A gate without qudits (DETECTOR, LOGICAL_OBSERVABLE, TICK).  add_gate refuses a
            # target without a control, so the checks above have already raised in that case.
            controls = (None,)
        elif targets is not None:
            if len(controls) == 1:
                controls = controls * len(targets)
            elif len(targets) == 1:
                targets = targets * len(controls)
            elif len(controls) != len(targets):
                raise ValueError("Invalid combination of control and target qubits")
            if any(map(operator.eq, controls, targets)):
                raise ValueError(f"{head[2]} needs two different qudits.")

        if type(operations) is _OperationStore and _make_instructions is _new_instructions:
            operations.append((controls, targets, head[1], (controls[0] is not None) | (targets is not None) << 1,
                               params, head[0], gate_name_upper, head[2]))
            return
        if controls[0] is not None and targets is None:
            targets = [None] * len(controls)
        # The fields in add_gate's order, so the pickles are those of the instructions it makes.
        with _run_lock_of(self):
            self.operations.extend(_make_instructions(head, gate_name_upper, controls, targets, params))

    def without_noise(self) -> "Circuit":
        """
        A copy of the circuit without its noise gates (`N1`, `N2`), as Stim's and xtim's
        `Circuit.without_noise`. The other instructions are kept in order.

        Returns:
            Circuit: A new circuit of the same dimension and qudit count.
        """
        from ._magic_tools import without_noise
        return without_noise(self)

    def copy(self) -> "Circuit":
        """
        A new circuit with the same qudits, dimension, gate data and instructions, as xtim's and
        Stim's `Circuit.copy`. Adding gates to either circuit leaves the other unchanged.

        Returns:
            Circuit: The copy.
        """
        return Circuit(self.num_qudits, self.dimension, list(self.operations), self.gate_data)

    def __mul__(self, repetitions:int):
        """
        Replicates the circuit by the specified number of times.

        Args:
            repetitions (int): The number of times to replicate the circuit.

        Returns:
            Circuit: A new Circuit object with the replicated operations and this circuit's gate data
                (no operations for repetitions <= 0, as for lists).  This circuit is unchanged.
        """
        return Circuit(self.num_qudits, self.dimension, self.operations * repetitions, self.gate_data)
    
    __rmul__ = __mul__

    def __imul__(self, repetitions:int):
        """
        Replicates the circuit in place.

        Args:
            repetitions (int): The number of times to replicate the circuit.

        Returns:
            Circuit: This Circuit object, with its operations replicated.
        """
        self.operations *= repetitions
        return self
    
    def __add__(self, other):
        """
        Adds two Circuit objects together.

        Args:
            other (Circuit): The Circuit object to add to this one.

        Returns:
            Circuit: A new Circuit object with combined operations.

        Raises:
            ValueError: If the dimensions of the two circuits don't match.
        """
        if self.dimension != other.dimension:
            raise ValueError("Cannot add circuits with different dimensions")

        new_num_qudits = max(self.num_qudits, other.num_qudits)
        new_circuit = Circuit(new_num_qudits, self.dimension)
        
        # Copy operations from self
        new_circuit.operations = list(self.operations)
        
        # Append operations from other
        new_circuit.operations.extend(other.operations)

        return new_circuit

    def __iadd__(self, other):
        """
        In-place addition of another Circuit object.

        Args:
            other (Circuit): The Circuit object to add to this one.

        Returns:
            Circuit: The modified Circuit object with combined operations.

        Raises:
            ValueError: If the dimensions of the two circuits don't match.
        """
        if self.dimension != other.dimension:
            raise ValueError("Cannot add circuits with different dimensions")

        self.num_qudits = max(self.num_qudits, other.num_qudits)
        
        # Append operations from other
        self.operations.extend(other.operations)

        return self
    
    def __str__(self):
        """
        Returns a string representation of the circuit.

        Returns:
            str: A string representation of all operations in the circuit.
        """
        operations = self.__dict__.get("operations")
        if type(operations) is _OperationStore:
            return str(operations)
        return "\n".join(str(op) for op in operations)
    
    def print_gateData(self):
        """
        Prints the gate data associated with this circuit.
        """
        print(self.gate_data)
    
    @classmethod
    def from_operation_list(cls, operation_list, num_qudits, dimension):
        """
        Creates a Circuit object from a list of operations.

        Args:
            operation_list (list): A list of operations, either as tuples (gate name, qudits) or
                CircuitInstructions, which keep their parameters.
            num_qudits (int): The number of qudits in the circuit.
            dimension (int): The dimension of each qudit.

        Returns:
            Circuit: A new Circuit object with the specified operations.

        Raises:
            ValueError: If an unsupported operation type is encountered.
        """
        circuit = cls(num_qudits, dimension)
        for op in operation_list:
            if isinstance(op, tuple):  # If the operation is a tuple (gate, qudits)
                gate_name = op[0]
                qudits = op[1]
                if len(qudits) == 1:
                    circuit.add_gate(gate_name, qudits[0])
                elif len(qudits) == 2:
                    circuit.add_gate(gate_name, qudits[0], qudits[1])
                else:
                    raise ValueError(f"Unsupported number of qudits for gate {gate_name}")
            elif isinstance(op, CircuitInstruction):  # If the operation is a CircuitInstruction
                # With its parameters: MUL's scalar, a noise gate's prob, a detector's expression.
                circuit.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
            else:
                raise ValueError(f"Unsupported operation type: {type(op)}")
        return circuit


def _get_operations(self) -> list:
    fields = self.__dict__
    operations = fields.get("operations")
    if type(operations) is _OperationStore:
        operations = operations.materialize(fields)
    return operations


def _set_operations(self, operations) -> None:
    self.__dict__["operations"] = operations


# The list of CircuitInstructions.  add_gate and add_gates keep a new circuit's operations in an
# _OperationStore, and the list is made from it when it is first read: from then on the list is
# the circuit's, and changes to it are the circuit's changes, as for any list.
def _del_operations(self) -> None:
    try:
        del self.__dict__["operations"]
    except KeyError:
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'operations'") from None


Circuit.operations = property(_get_operations, _set_operations, _del_operations, doc=Circuit.__doc__ and
                              "list: The CircuitInstructions of the circuit, in order.")


# A forked child has only the thread that called fork, so a lock that another thread held at the
# fork stays held in the child, and the child's next call on that object would wait forever
# (daa2041 had no locks).  At a fork, _before_fork finds the locks of the objects that the other
# threads' sdim frames hold in local variables (every frame that holds one of these locks holds
# its object or circuits there) or that the modules of their frames hold, and the child releases
# those held by a thread it does not have.  Nothing is recorded or checked outside a fork.
_SDIM_DIRECTORY = os.path.dirname(os.path.abspath(__file__)) + os.sep
_FORK_MODULE_LOCKS = [_RUN_LOCK_MADE, _PARAMS_LOCK]   # and sdim.program's
_FORK_FOUND = {}                        # forking thread's ident -> the locks found at its fork
# Looked up at each fork, not kept: the fork handlers live as long as the interpreter, and what this
# module holds would keep sdim.program's globals (and the native objects of its caches) past the
# clearing of modules at exit.
_PROGRAM_MODULE = __name__.rpartition(".")[0] + ".program"


def _fork_locks_of(value, found: list, nested: bool = False, programs=None) -> None:
    """
    Appends the locks of a store, a circuit, a short list or tuple of them, or a Program.  An entry
    is a lock, or (lock, repair, object): repair(object) runs in the child if the lock was held.
    """
    cls = type(value)
    if cls is _OperationStore:
        found.append(value.lock)
    elif issubclass(cls, Circuit):
        try:
            found.append(_RUN_LOCK_SLOT.__get__(value))
        except AttributeError:
            pass
        operations = object.__getattribute__(value, "__dict__").get("operations")
        if type(operations) is _OperationStore:
            found.append(operations.lock)
    elif cls is list or cls is tuple:
        if not nested and len(value) <= 64:
            for item in value:
                _fork_locks_of(item, found, True)
    elif programs is not None:
        programs(value, found)      # sdim.program._fork_program_locks


_RUN_LOCK_SLOT = Circuit.__dict__["_run_lock"]


def _before_fork() -> None:
    found, namespaces, me = [], set(), get_ident()
    programs = getattr(sys.modules.get(_PROGRAM_MODULE), "_fork_program_locks", None)
    try:
        frames = list(sys._current_frames().items())
    except Exception:
        frames = []
    for ident, frame in frames:
        while ident != me and frame is not None:
            try:
                # Only sdim's locals: before Python 3.13, f_locals keeps a copy alive with the frame.
                values = list(frame.f_locals.values()) if frame.f_code.co_filename.startswith(_SDIM_DIRECTORY) else []
                namespace = frame.f_globals
                if id(namespace) not in namespaces:
                    namespaces.add(id(namespace))
                    values.extend(namespace.values())
                frame = frame.f_back
            except Exception:
                break
            for value in values:
                try:
                    _fork_locks_of(value, found, False, programs)
                except Exception:
                    pass    # an object that cannot be read here is left as it is
    _FORK_FOUND[me] = found


def _after_fork_in_parent() -> None:
    _FORK_FOUND.pop(get_ident(), None)


def _after_fork_in_child() -> None:
    found = _FORK_FOUND.pop(get_ident(), ())
    _FORK_FOUND.clear()
    held = set()
    for entry in (*_FORK_MODULE_LOCKS, *found):
        lock = entry[0] if type(entry) is tuple else entry
        if id(lock) in held:
            continue
        if lock.acquire(False):
            lock.release()          # free, or held by this thread, which releases it itself
        else:
            lock._at_fork_reinit()  # held by a thread the child does not have
            held.add(id(lock))
    for entry in found:
        if type(entry) is tuple and id(entry[0]) in held:
            try:
                entry[1](entry[2])  # the object of a call that does not finish in the child
            except Exception:
                pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork_in_parent,
                        after_in_child=_after_fork_in_child)

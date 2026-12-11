from .gatedata import GateData, NON_CLIFFORD_GATES, _check_t_dimension
from .pauli_channel import _reuse_or_canonical
from dataclasses import dataclass
from typing import Union, Optional, List
from contextlib import contextmanager
from itertools import repeat
import gc
import math
import numpy as np
import operator

# Keyword parameters accepted by gates that take any.  Catches typos such as probability=0.1,
# which would otherwise be stored silently while the default prob is used.
_GATE_PARAMS = {
    "N1": {"noise_channel", "prob", "pauli_probs"},
    "N2": {"prob", "prob_dist", "pauli_probs"},
    "MUL": {"a", "scalar"},
}

# A single qudit index.  NumPy integers come from indexing arrays and from random generators.
_INTEGER_TYPES = (int, np.integer)

_index = operator.index


# Parameter values that the check cache of Circuit.add_gate compares (see _remember_check).
_SCALAR_TYPES = frozenset((str, int, float, bool))

# The most parameter sets remembered per gate and qudit form; later ones are checked every time.
_MAX_REMEMBERED = 64

# The check cache of Circuit.add_gate (see _remember_check), keyed by (gate name as given,
# control given, target given, id of the gate table).  Each entry holds its gate table, so the
# id is not reused while the entry exists.  Cleared when it reaches _MAX_CHECKED entries.
_CHECKED = {}
_MAX_CHECKED = 1024

# Tells a name missing from a gate table from one stored with the value None.
_MISSING = object()


def _remember_check(key: tuple, entry: tuple, items: tuple) -> None:
    """
    Records in _CHECKED that a call of add_gate passed _check_gate.

    The entry holds what the checks and the instructions were read from: the gate table, the
    dimension, the number of gates, the alias of the name (or None), the Gate objects the name
    resolves to, the gate id, the arity and the defaults (a copy).  add_gate looks these up
    again on every call, and uses the entry only when all of them are the same, so a gate table
    changed in place (a gate or an alias added or replaced, new defaults or arity) is checked
    again.

    For a gate without checked parameters, the call's parameters do not matter.  For N1, N2 and
    MUL, the cache remembers the parameters as given (name, order and value) when they are all of
    _SCALAR_TYPES and hold neither pauli_probs nor prob_dist, whose checks read more than a value
    and change kwargs in more ways than add_gate repeats.  A later call whose parameters are equal
    (==, so 1, 1.0 and True match, as do equal NumPy scalars) passes the same checks, which
    compare values only.  Other parameters are not remembered, so such calls are checked every
    time.

    Args:
        key (tuple): (gate name as given, control given, target given, id of the gate table).
        entry (tuple): (gate_data, dimension, number of gates, alias, gate, primary gate,
            gate_id, arg_count of the primary gate, a copy of its defaults or None, None, primary
            name, (gate_data, gate_id, name) the start of each instruction).  The None is
            replaced by the remembered parameters of a gate with checked parameters.
        items (tuple): The parameters as given, before _check_gate changed them.
    """
    cache = _CHECKED
    if key not in cache and len(cache) >= _MAX_CHECKED:
        cache.clear()
    if entry[10] not in _GATE_PARAMS:
        cache[key] = entry
        return
    if any(type(value) not in _SCALAR_TYPES or name in ("pauli_probs", "prob_dist")
           for name, value in items):
        return
    known = cache.get(key)
    try:
        same = (known is not None and known[0] is entry[0] and known[4] is entry[4]
                and known[5] is entry[5] and known[1:4] == entry[1:4]
                and known[6:9] == entry[6:9])
    except (TypeError, ValueError):
        # Defaults that do not compare (NumPy arrays).
        same = False
    if not same:
        known = cache[key] = entry[:9] + ({},) + entry[10:]
    seen = known[9]
    if len(seen) < _MAX_REMEMBERED:
        seen[items] = True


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
        if isinstance(qudits, _INTEGER_TYPES):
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
    if type(qudits) is int:
        return [qudits]
    if isinstance(qudits, np.ndarray) and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


@dataclass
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

    def __post_init__(self):
        self.gate_id = self.gate_data.get_gate_id(self.gate_name)
        if self.gate_id is None:
            raise ValueError(f"Gate {self.gate_name} not found")
        self.name = self.gate_data.get_gate_name(self.gate_id)

    def __str__(self):
        return f"{self.gate_id} {self.qudit_index} {self.target_index}"



def _make_instructions(head: tuple, gate_name_upper: str, controls, targets, params) -> list:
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
        targets (sequence or None): The target of each instruction, or None for none.
        params (dict): The parameters.

    Returns:
        list: The new CircuitInstructions.
    """
    gate_data, gate_id, name = head
    cls = CircuitInstruction
    new = cls.__new__
    instructions = []
    append = instructions.append
    if targets is None:
        for c in controls:
            instruction = new(cls)
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = None
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
            append(instruction)
    else:
        for c, t in zip(controls, targets):
            instruction = new(cls)
            instruction.gate_data = gate_data
            instruction.gate_name = gate_name_upper
            instruction.qudit_index = c
            instruction.target_index = t
            instruction.gate_id = gate_id
            instruction.name = name
            instruction.params = params
            append(instruction)
    return instructions


@dataclass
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
    num_qudits: int
    dimension: int = 2
    operations: list = None
    gate_data: GateData = None

    def __post_init__(self):
        """
        Performs post-initialization checks and setups.
        """
        if self.num_qudits < 1:
            raise ValueError("Number of qudits must be greater than 0")
        if self.dimension < 2:
            raise ValueError("Dimension must be greater than 1")
        if self.dimension >= 2 ** 31:
            # Products of two values mod d must fit in int64 throughout the simulators.
            raise ValueError("Dimension must be less than 2**31")
        # Store Python ints: a NumPy dimension breaks pow(a, -1, d) and overflows in products.
        if type(self.num_qudits) is not int or type(self.dimension) is not int:
            # Floats have no __index__; bools have one, but are not sizes either.
            for name in ("num_qudits", "dimension"):
                value = getattr(self, name)
                if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
                    raise TypeError(f"{name} must be an integer, not {value!r}")
                setattr(self, name, operator.index(value))
        self.operations = self.operations or []
        self.gate_data = self.gate_data or GateData(self.dimension)
    
    def add_gate(self, gate_name: str, control: Union[int, List[int], None] = None, target: Union[int, List[int], None] = None, **kwargs):
        """
        Adds gate operation(s) to the circuit.

        A one-qudit gate takes only control, and a list there adds the gate to each qudit.  The
        non-Clifford gates T and T_INV (see sdim.gatedata.t_phase_exponent) need an odd prime d;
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
            prob_dist (List[float]): Probability distribution for a general two-qudit Pauli channel on N2, used instead of prob.  An n-qudit Pauli channel applies powers of Pauli X and Pauli Z to n distinct qudits, which can be written as a tuple of powers (x_1, z_1,   x_2, z_2,   ...,  x_n, z_n).  The j-th entry in the distribution is the probability that the channel applies an n-qudit Pauli corresponding to the j-th tuple in lexicographic order of n-qudit tuples of Pauli powers.  It has d**4 entries, so it is only practical for small d.  sdim.dem.DetectorErrorModel.from_circuit reads one of at most 10**7 entries and keeps its non-zero entries as a table mechanism; pauli_probs gives the same channel at any d.
            pauli_probs (Mapping): A general Pauli channel for N1 or N2, with one probability per Pauli.  It replaces noise_channel and prob on N1 and prob and prob_dist on N2, which cannot be given with it, and those parameters then get no default.  Each key names one non-identity Pauli, or one class of Paulis (a class key, see below).  For N1 a key is a word X^a Z^b such as "X", "X2", "Z3", "XZ", "X2Z" or "X^2Z" (an omitted exponent is 1), or the tuple of exponents (a, b).  For N2 it is two words joined by a comma, with I for the identity on one qudit, such as "Z,Z", "X2Z,I" or "I,Z3", or the tuple (a1, b1, a2, b2) in the (x1, z1, x2, z2) order of prob_dist.  Exponents run from 1 to d - 1 in words and from 0 to d - 1 in tuples, and are never reduced mod d.  sdim.pauli_channel.parse_pauli_key reads the keys and lists the ones it refuses.  A class key writes * in place of the exponents: "X*", "Z*" and "X*Z*" for N1, and two such words or I for N2, such as "Z*,Z*", "X*,I" or "X*Z*,X*Z*" (a caret is allowed, "X^*").  It names the Paulis whose non-zero exponents sit exactly on its starred letters, and its probability is their total, spread uniformly over them: "X*" with probability p applies X^a with probability p / (d - 1) for each a in 1 .. d - 1, and "X*Z*" gives each of its (d - 1)**2 Paulis p / (d - 1)**2.  Its tuple form holds the string "*" on each starred coordinate and 0 on the others, such as ("*", 0) for "X*" and (0, "*", 0, "*") for "Z*,Z*".  A class key cannot mix * with a fixed exponent ("X*Z", "X*,Z") or put * on I, and one mapping holds class keys only or Pauli keys only, since a mixed channel is not uniform on classes.  Class keys are the form of a biased channel at large d: a class costs one entry whatever d is.  sdim.dem.DetectorErrorModel.from_circuit splits a channel of class keys exactly into independent subgroup mechanisms and raises a ValueError that names the gate when no such split exists (a negative rate).  A table that lists every Pauli compiles to an exact table mechanism instead, at small d.  The entries are disjoint outcomes: the gate applies the Pauli of a key with the probability given for it and the identity otherwise.  The probabilities must be finite and not negative, and their exact sum, the probability that the gate applies a non-identity Pauli, must not exceed 1 (a sum above 1 by even 5e-324 is refused).  Two keys for the same Pauli, such as "X" and (1, 0), are refused.  The gate stores the channel as params["pauli_probs"], a dict that maps each Pauli's exponent tuple (a, b) or (a1, b1, a2, b2), as Python ints, to its probability as a Python float, with the keys in sorted order and the zero entries left out.  The keys of class entries are their tuples of 0 and "*", sorted as their 0 / 1 support patterns (Z*, X*, X*Z* for N1).  params holds no other key, and all the gates of one call share it.  When pauli_probs is already such a dict (the params["pauli_probs"] of another gate, say), the gate stores that dict itself, so gates of several calls share one table, as they share a flat prob_dist.  Such a dict that sdim stored recently is not checked again, so passing it back costs the same whatever its number of entries.  Do not change it afterwards: a table changed in place with its number of entries unchanged is still trusted by later add_gate calls and is not checked again by them.  sdim.dem.DetectorErrorModel.from_circuit still checks every stored table.  Such a change can also leave the keys out of sorted order in params and in the write_circuit text.  Otherwise the gate stores a new dict.  The cost is linear in the number of entries and does not grow with d.  pauli_probs=None is the same as leaving it out.  sdim.dem.DetectorErrorModel.from_circuit compiles a table of Pauli keys into a table mechanism, and a table of class keys into its exact split into at most 3 (N1) or 15 (N2) subgroup mechanisms.  Program.simulate runs them on every path: the gate fires with the sum of the entries and then applies each listed Pauli with its share of that sum.  A class entry is picked the same way, and then each starred exponent is drawn uniformly from 1 .. d - 1, exactly at every d below 2**31, at a cost that does not depend on d.  sdim.dem_legacy does not support them and raises a ValueError for them.
            a (int): The scalar of MUL, which maps |j> to |a j mod d>.  Required.  It must be an integer coprime to the dimension d; only a mod d matters, so negative values and values of at least d are fine.  scalar is another name for it.

        Returns:
            None: The operation(s) are appended to this circuit in place.

        Raises:
            ValueError: If the input combination is invalid: a two-qudit gate without both a control
                and a target, a one-qudit gate without a qudit or with a target, the same qudit
                twice, None in a list of qudits, an unknown parameter, an invalid parameter value
                (such as a MUL scalar that is not an integer coprime to d or an invalid pauli_probs),
                or pauli_probs together with another parameter of the channel.  Also for T or T_INV
                (alias T_DAG) unless d is an odd prime.
            TypeError: If a qudit index is not an integer.
        """
        fields = self.__dict__
        # Lists of Python ints for uniform processing (see _qudit_list).  A list is converted here,
        # and handed to _qudit_list only when that fails, for its error.  A one-dimensional NumPy
        # integer array is converted in one step (see _bulk_qudit_list), to the same ints.
        if control is None:
            has_control = False
        else:
            has_control = True
            if type(control) is int:
                control = [control]
            elif type(control) is list:
                try:
                    control = [*map(_index, control)]
                except TypeError:
                    control = _qudit_list(control, "control")
            else:
                control = _bulk_qudit_list(control, "control")
        if target is None:
            has_target = False
        else:
            has_target = True
            if type(target) is int:
                target = [target]
            elif type(target) is list:
                try:
                    target = [*map(_index, target)]
                except TypeError:
                    target = _qudit_list(target, "target")
            else:
                target = _bulk_qudit_list(target, "target")

        # _check_gate passes a call exactly when it passed an earlier one with the same gate name
        # and the same qudit arguments given, at the same dimension, with the gate table's
        # entries for the name unchanged (see _remember_check), and, for a gate with checked
        # parameters (N1, N2, MUL), with parameters equal in name, order and value.  Such a call
        # reuses the earlier result, and only the changes _check_gate makes to kwargs are made
        # again.  Only a GateData itself is read this way: a subclass may answer get_gate_id and
        # get_gate_name in its own way, so its instructions are made by CircuitInstruction.
        gate_data = fields["gate_data"]
        if type(gate_name) is str and type(gate_data) is GateData:
            known = _CHECKED.get((gate_name, has_control, has_target, id(gate_data)))
        else:
            known = None
        if known is not None:
            (known_data, dimension, gate_count, known_alias, known_gate, checked, gate_id, arg_count,
             known_defaults, seen, primary_name, head) = known
            # A new upper-case string per call, as before: pickles do not share it between calls.
            gate_name_upper = gate_name.upper()
            gate_map = gate_data.gateMap
            alias = gate_data.aliasMap.get(gate_name_upper)
            # The lookup of CircuitInstruction.__post_init__: a primary name first, then an alias.
            gate = gate_map.get(gate_name_upper, _MISSING)
            if gate is _MISSING:
                gate = gate_map.get(alias)
            defaults = checked.defaults
            try:
                unchanged = (known_data is gate_data and known_gate is gate and alias == known_alias
                             and dimension == fields["dimension"] and gate_count == len(gate_map)
                             and (checked is gate if alias is None else gate_map.get(alias) is checked)
                             and gate.gate_id == gate_id and checked.arg_count == arg_count
                             and defaults == known_defaults)
            except (TypeError, ValueError):
                # Defaults that do not compare (NumPy arrays).
                unchanged = False
            if not unchanged:
                known = None
            elif seen is not None:
                try:
                    if tuple(kwargs.items()) not in seen:
                        known = None
                except TypeError:
                    # An unhashable parameter (a pauli_probs table, a prob_dist array).
                    known = None
                else:
                    if known is not None and "channel" in kwargs and "noise_channel" not in kwargs \
                            and primary_name == "N1":
                        kwargs["noise_channel"] = kwargs.pop("channel")
        if known is not None:
            if defaults:
                for key, value in defaults.items():
                    kwargs.setdefault(key, value)
        else:
            items = tuple(kwargs.items())
            gate_name_upper, primary_name = self._check_gate(gate_name, has_control, has_target, kwargs)
            head = None
            if type(gate_data) is GateData:
                gate_map = gate_data.gateMap
                alias = gate_data.aliasMap.get(gate_name_upper)
                gate = gate_map[gate_name_upper] if gate_name_upper in gate_map else gate_map.get(alias)
                if gate is not None:
                    try:
                        # The name object of the gate table, as get_gate_name returns it (pickles
                        # share it).
                        head = (gate_data, gate.gate_id, gate_data.get_gate_name(gate.gate_id))
                    except ValueError:
                        # No gate has the id: CircuitInstruction raises, as it always has.
                        pass
                checked = gate_map.get(primary_name)
                if head is not None and checked is not None and type(gate_name) is str \
                        and (checked.defaults is None or type(checked.defaults) is dict):
                    defaults = checked.defaults
                    _remember_check((gate_name, has_control, has_target, id(gate_data)), (
                        gate_data, self.dimension, len(gate_map), alias, gate, checked,
                        gate.gate_id, checked.arg_count, None if defaults is None else dict(defaults),
                        None, primary_name, head), items)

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

        if head is None:
            # A gate table that is not a GateData itself, or an unknown gate, for which
            # CircuitInstruction raises unless there is no instruction to make.
            self.operations.extend([CircuitInstruction(gate_data, gate_name_upper, c, t, params=kwargs)
                                    for c, t in zip(control, repeat(None) if target is None else target)])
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
            self.operations.append(instruction)
        else:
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

        # T and T_INV exist only for odd prime d (see sdim.gatedata.t_phase_exponent).
        if primary_name in NON_CLIFFORD_GATES:
            _check_t_dimension(self.dimension, primary_name)

        # Gates without parameters (H, CNOT, M, TICK, ...) given none: nothing below applies.
        if not kwargs and primary_name not in _GATE_PARAMS and not (gate and gate.defaults):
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
            # Same checks (and messages) as the simulators.  A (d, d, d, d) array is accepted and
            # stored flat, in the (x1, z1, x2, z2) lexicographic order the simulators use.
            from .program import _prob_dist_cdf
            dist = np.asarray(kwargs["prob_dist"], dtype=float)
            if dist.ndim != 1:
                # Flat inputs are stored as given, so gates sharing one distribution keep sharing it.
                kwargs["prob_dist"] = dist = dist.reshape(-1)
            _prob_dist_cdf(dist, self.dimension)
        elif primary_name == "MUL":
            # The simulators read the scalar as int(a) % d and need it to be invertible mod d.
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

    @contextmanager
    def building(self):
        """
        Pauses the cyclic garbage collector while a circuit is built, for faster building.

        Each instruction is one object that the collector tracks.  Over a large circuit its full
        collections, each a pass over every tracked object of the process, take longer than
        add_gate itself: a surface code memory circuit of 10**5 instructions builds two to three
        times as fast inside the block.  Reference counting still frees everything that is not in a
        reference cycle, and the next collection after the block finds the cycles made in it.

        The pause is process-wide, as gc.disable() is.  On exit the collector is enabled again if
        it was enabled on entry, also when the block raises, so a gc.disable() issued by another
        thread meanwhile is undone.  Blocks can be nested.  The circuit is complete at every
        point: the block only changes when the collector runs.

        Example:
            circuit = Circuit(3, 3)
            with circuit.building():
                for _ in range(1000):
                    circuit.add_gate("CNOT", 0, [1, 2])

        Returns:
            contextlib.AbstractContextManager: A context manager whose value is this circuit.
        """
        collecting = gc.isenabled()
        gc.disable()
        try:
            yield self
        finally:
            if collecting:
                gc.enable()

    def add_gates(self, gate_name: str, control=None, target=None, **kwargs):
        """
        Adds many gates of one kind in one call.  The bulk form of add_gate.

        The arguments mean what they mean for add_gate, and the operations appended are equal,
        one for one, to those add_gate(gate_name, control, target, **kwargs) appends.  Both
        check the gate name and the parameters once per call and every qudit index, and cost
        O(1) per gate whatever the dimension.  add_gates also reads a one-dimensional NumPy
        integer array in one step.

        All instructions of one call share one params dict, as they do for add_gate with a list.

        The instructions of one call are appended together, in one step.  When a call adds more
        than 16 gates, the cyclic garbage collector is switched off while their instructions are
        created, because the loop allocates one object per gate and no reference cycle.  The
        switch is process-wide.  On return the collector is enabled again if it was enabled at
        the call, so a gc.disable() issued by another thread during the call is undone.  To keep
        it off across many calls, build inside Circuit.building().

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
        controls = _bulk_qudit_list(control, "control")
        targets = _bulk_qudit_list(target, "target")
        if (controls is None or len(controls) <= 16) and (targets is None or len(targets) <= 16) \
                or not gc.isenabled():
            self.add_gate(gate_name, controls, targets, **kwargs)
            return
        # The cyclic garbage collector runs every few hundred allocations and finds nothing to
        # free here (one object per gate, no reference cycle).  Over a large circuit, its full
        # collections take longer than add_gate itself.
        gc.disable()
        try:
            self.add_gate(gate_name, controls, targets, **kwargs)
        finally:
            gc.enable()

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
        return "\n".join(str(op) for op in self.operations)
    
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

"""
Circuit.add_gate and Circuit.add_gates against the code that built circuits before they made the
instructions of a call in one loop, kept below as the reference: add_gate as it made every
instruction with CircuitInstruction's constructor, add_gates as it copied one checked instruction,
pauli_probs checked again on every call, and the gate table built gate by gate.

The same calls, valid or not, go to one circuit through each.  The two circuits must agree
operation by operation (gate names, ids, qudits, parameters and order), raise the same errors and
pickle to the same bytes.  So do the memory circuits of the benchmark comparison, built by its sdim
adapter with each.
"""

import math
import operator
import os
import pickle
import sys

import numpy as np
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit
from sdim.circuit import CircuitInstruction, _GATE_PARAMS
from sdim.gatedata import NON_CLIFFORD_GATES, _check_t_dimension
from sdim.pauli_channel import _VALIDATED, canonical_pauli_probs
from sdim.program import _prob_dist_cdf

DIMENSIONS = (2, 3, 5, 7, 65537, 1000003, 2147483629)

_INTEGER_TYPES = (int, np.integer)


def _qudit_list(qudits, name: str, _index=operator.index):
    """sdim.circuit._qudit_list as it was."""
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
    """sdim.circuit._bulk_qudit_list as it was."""
    if qudits is None:
        return None
    if type(qudits) is int:
        return [qudits]
    if isinstance(qudits, np.ndarray) and qudits.ndim == 1 and qudits.dtype.kind in "iu":
        return qudits.tolist()
    return _qudit_list(qudits, name)


def _reuse_or_canonical(pauli_probs, d: int, num_qudits: int, name: str) -> dict:
    """sdim.pauli_channel._reuse_or_canonical as it was: every dict it did not return is checked."""
    entry = _VALIDATED.get(id(pauli_probs))
    if (entry is not None and entry[0] is pauli_probs and entry[1] == d and entry[2] == num_qudits
            and entry[3] == len(pauli_probs)):
        return pauli_probs
    return canonical_pauli_probs(pauli_probs, d, num_qudits, name)


def reference_add_gate(self, gate_name, control=None, target=None, **kwargs):
    """Circuit.add_gate as it was, every instruction made by CircuitInstruction's constructor."""
    # Lists of Python ints for uniform processing (see _qudit_list)
    if type(control) is int:
        control = [control]
    elif control is not None:
        control = _qudit_list(control, "control")
    if type(target) is int:
        target = [target]
    elif target is not None:
        target = _qudit_list(target, "target")

    gate_name_upper = gate_name.upper()
    primary_name = self.gate_data.aliasMap.get(gate_name_upper, gate_name_upper)
    gate = self.gate_data.gateMap.get(primary_name)

    # A missing qudit used to be stored as None, which the frame sampler read as the last
    # qudit and the tableau could not apply.  A target given to a one-qudit gate was silently
    # ignored.
    if gate and gate.arg_count == 1:
        if target is not None:
            raise ValueError(f"{primary_name} acts on one qudit and takes no target; "
                             "to apply it to several qudits, give them as a list.")
        if control is None:
            raise ValueError(f"{primary_name} acts on one qudit: give its qudit, or a list of qudits.")
    elif gate and gate.arg_count == 2 and (control is None or target is None):
        raise ValueError(f"{primary_name} acts on two qudits: give both a control and a target qudit.")

    # T and T_INV exist only for odd prime d (see sdim.gatedata.t_phase_exponent).
    if primary_name in NON_CLIFFORD_GATES:
        _check_t_dimension(self.dimension, primary_name)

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

    if control is None and target is None: # Detectors only
        self.operations.append(CircuitInstruction(self.gate_data, gate_name_upper, None, None, params=kwargs))
        return
    elif target is None:
        for c in control:
            self.operations.append(CircuitInstruction(self.gate_data, gate_name_upper, c, None, params=kwargs))
        return

    # Generate all combinations of control and target qubits
    qubit_pairs = []
    if len(control) == 1:
        qubit_pairs = [(control[0], t) for t in target]
    elif len(target) == 1:
        qubit_pairs = [(c, target[0]) for c in control]
    elif len(control) == len(target):
        qubit_pairs = list(zip(control, target))
    else:
        raise ValueError("Invalid combination of control and target qubits")

    if any(c == t for c, t in qubit_pairs):
        raise ValueError(f"{primary_name} needs two different qudits.")

    # Add instructions for all qubit pairs
    for c, t in qubit_pairs:
        self.operations.append(CircuitInstruction(self.gate_data, gate_name_upper, c, t, params=kwargs))
    return


def reference_add_gates(self, gate_name, control=None, target=None, **kwargs):
    """Circuit.add_gates as it was, without its pause of the garbage collector."""
    controls = _bulk_qudit_list(control, "control")
    targets = _bulk_qudit_list(target, "target")
    if (controls is not None and not controls) or (targets is not None and not targets):
        # An empty list adds nothing.  add_gate still checks the rest of the call.
        reference_add_gate(self, gate_name, controls, targets, **kwargs)
        return

    name_upper = gate_name.upper()
    if self.gate_data.aliasMap.get(name_upper, name_upper) not in self.gate_data.gateMap:
        # An unknown gate.  add_gate reports a pairing or repeated-qudit error before it
        # reports the name, and adds nothing when there are no qudits, so it decides.
        reference_add_gate(self, gate_name, controls, targets, **kwargs)
        return

    # The existing checks, run once.  Qudits 0 and 1 stand in for the real ones: add_gate
    # looks at a qudit only to tell whether it is given and whether a pair repeats one.
    probe = Circuit(2, self.dimension, None, self.gate_data)
    reference_add_gate(probe, gate_name, None if controls is None else 0,
                       None if targets is None else 1, **kwargs)
    template = probe.operations[0]

    if controls is None:
        # A gate without qudits (DETECTOR, LOGICAL_OBSERVABLE, TICK).  add_gate refuses a
        # target without a control, so the probe has already raised in that case.
        self.operations.append(template)
        return
    if targets is None:
        targets = [None] * len(controls)
    else:
        if len(controls) == 1:
            controls = controls * len(targets)
        elif len(targets) == 1:
            targets = targets * len(controls)
        elif len(controls) != len(targets):
            raise ValueError("Invalid combination of control and target qubits")
        if any(map(operator.eq, controls, targets)):
            raise ValueError(f"{template.name} needs two different qudits.")

    base = template.__dict__
    new = CircuitInstruction.__new__
    operations = []
    append = operations.append
    for c, t in zip(controls, targets):
        instruction = new(CircuitInstruction)
        fields = base.copy()
        fields["qudit_index"] = c
        fields["target_index"] = t
        instruction.__dict__ = fields
        append(instruction)
    self.operations.extend(operations)


def _reference_circuit(monkeypatch, num_qudits: int, d: int) -> Circuit:
    """A circuit whose gate table is built gate by gate, as every table was."""
    with monkeypatch.context() as m:
        m.setattr(gatedata, "_DEFAULT_GATES", [])
        return Circuit(num_qudits, d)


def _fields(op):
    """Every field of an instruction but its gate table, with the types of the qudit indices."""
    return (op.gate_name, op.name, op.gate_id, op.qudit_index, type(op.qudit_index), op.target_index,
            type(op.target_index), pickle.dumps(op.params), list(vars(op)))


def _assert_same(got: Circuit, want: Circuit):
    assert len(got.operations) == len(want.operations)
    for k, (a, b) in enumerate(zip(got.operations, want.operations)):
        assert _fields(a) == _fields(b), f"operation {k}"
        assert type(a) is CircuitInstruction and a.gate_data is got.gate_data
    assert pickle.dumps(got) == pickle.dumps(want)
    assert str(got) == str(want)


class _Iterator:
    """Qudits to give as a new iterator on every call, which can be read only once."""

    def __init__(self, qudits):
        self.qudits = qudits


class _Previous:
    """The pauli_probs table the circuit stored last, to pass back."""


def _argument(value, last_table):
    if isinstance(value, _Iterator):
        return iter(value.qudits)
    if isinstance(value, _Previous):
        return last_table
    return value


def _qudits(rng, qudits: list):
    """The qudits in one of the forms add_gate takes, now and then one it refuses."""
    form = int(rng.integers(24))
    if len(qudits) == 1 and form < 4:
        return (qudits[0], np.int64(qudits[0]), np.uint8(qudits[0]), [qudits[0]])[form]
    if form < 6 or form > 15:
        return list(qudits)
    if form == 6:
        return [np.int32(q) if i % 2 else q for i, q in enumerate(qudits)]
    if form == 7:
        return tuple(qudits)
    if form == 8:
        return np.array(qudits, dtype=(np.int64, np.int32, np.uint16)[int(rng.integers(3))])
    if form == 9:
        return _Iterator(list(qudits))
    if form == 10:
        return range(qudits[0], qudits[0] + len(qudits))
    if form == 11:
        return []
    if form == 12:
        return np.ma.masked_array(qudits, mask=[i == 0 for i in range(len(qudits))])
    if form == 13:
        return qudits[:-1] + [None]
    if form == 14:
        return qudits[:-1] + [float(qudits[-1])]
    return np.array([qudits], dtype=np.int64)


def _pauli_probs(rng, d: int, num_qudits: int):
    if num_qudits == 1:
        tables = [{"X": 0.01, "Z": 0.02}, {"X*": 0.01, "X*Z*": 0.003, "Z*": 0.02},
                  {(1, 0): 0.01, (0, 1): 0.005}, {"Z": 0.01, "X2": 0.01}, {"X*": 0.01, "Z": 0.01},
                  {"X": 0.6, "Z": 0.6}, {}, {"X": np.float64(0.25)}, {"XZ": 1}, _Previous(), None]
    else:
        tables = [{"Z,Z": 0.01, "X,I": 0.02}, {"X*,I": 0.01, "Z*,Z*": 0.002}, {(1, 0, 0, 1): 0.01},
                  {"X*,Z": 0.01}, {"I,X": 0.25, "X2Z,I": 0.125}, _Previous()]
    return tables[int(rng.integers(len(tables)))]


def _random_calls(rng, d: int, n_calls: int, num_qudits: int = 8) -> list:
    """Random add_gate calls (name, args, kwargs) of every kind of gate and argument, some refused."""
    one = ("I", "X", "x_inv", "Z", "Z_INV", "H", "h", "R", "DFT_DAG", "H_INV", "P", "S", "P_INV", "M", "MZ",
           "measure", "M_X", "MX", "RESET", "MR", "T", "T_INV", "t_dag")
    two = ("CNOT", "CX", "sum", "C", "CNOT_INV", "CX_INV", "CZ", "CZ_INV", "SWAP")
    calls = []
    for _ in range(n_calls):
        kind = int(rng.integers(20))
        qudits = [int(q) for q in rng.choice(num_qudits, size=int(rng.integers(1, num_qudits)), replace=False)]
        half = max(len(qudits) // 2, 1)
        if len(qudits) < 2:
            qudits = [qudits[0], (qudits[0] + 1) % num_qudits]
        controls, targets = qudits[:half], qudits[half:2 * half]
        if kind < 5:
            calls.append((str(rng.choice(one)), (_qudits(rng, qudits),), {}))
        elif kind < 9:
            shape = int(rng.integers(4))
            if shape == 0:
                controls = controls[:1]
            elif shape == 1:
                targets = targets[:1]
            elif shape == 2 and len(targets) > 1:
                targets = targets[:-1]
            calls.append((str(rng.choice(two)), (_qudits(rng, controls), _qudits(rng, targets)), {}))
        elif kind < 12:
            kwargs = {}
            for key, values in (("noise_channel", ("d", "f", "p", "x")), ("channel", ("f",)),
                                ("prob", (0.0, 0.05, 1.0, 1.5, np.float32(0.125))),
                                ("pauli_probs", (None, 0)), ("probability", (0.1,))):
                if rng.integers(4) == 0:
                    kwargs[key] = values[int(rng.integers(len(values)))]
            if kwargs.get("pauli_probs", None) == 0:
                kwargs["pauli_probs"] = _pauli_probs(rng, d, 1)
            if "pauli_probs" in kwargs and rng.integers(2):
                kwargs = {"pauli_probs": kwargs["pauli_probs"]}
            calls.append((str(rng.choice(("N1", "NOISE1", "n1"))), (_qudits(rng, qudits),), kwargs))
        elif kind < 14:
            option = int(rng.integers(5))
            if option == 0:
                kwargs = {}
            elif option == 1:
                kwargs = {"prob": float(rng.random() / 10)}
            elif option == 2 and d <= 5:
                dist = rng.random(d ** 4)
                dist[0] = 0.0
                dist *= 0.05 / dist.sum()
                # The identity takes the rest, now and then too little of it.
                dist[0] = 0.95 if rng.integers(4) else 0.5
                kwargs = {"prob_dist": dist.reshape((d,) * 4) if rng.integers(2) else dist}
            elif option == 3:
                kwargs = {"pauli_probs": _pauli_probs(rng, d, 2)}
            else:
                kwargs = {"pauli_probs": _pauli_probs(rng, d, 2), "prob": 0.01}
            calls.append(("N2", (_qudits(rng, controls), _qudits(rng, targets)), kwargs))
        elif kind == 14 and d > 2:
            scalar = (2, d - 1, d, 2.5, "2", 3 + 2 * d, None)[int(rng.integers(7))]
            kwargs = {} if scalar is None else {("a", "scalar")[int(rng.integers(2))]: scalar}
            calls.append((str(rng.choice(("MUL", "mult"))), (_qudits(rng, qudits),), kwargs))
        elif kind < 17:
            name = str(rng.choice(("DETECTOR", "D", "LOGICAL_OBSERVABLE", "LO", "TICK")))
            kwargs = {} if rng.integers(3) else {"expr": f"rec[-1] - rec[-{1 + int(rng.integers(3))}]"}
            args = (_qudits(rng, qudits[:1]),) if rng.integers(12) == 0 else ()
            calls.append((name, args, kwargs))
        elif kind == 17:
            calls.append(("H", (_qudits(rng, qudits),), {"tag": int(rng.integers(3))}))
        elif kind == 18:
            calls.append(("FOO", (_qudits(rng, qudits),) if rng.integers(2) else (), {}))
        else:
            # A missing or surplus qudit argument.
            name = str(rng.choice(one[:12] + two[:3] + ("TICK",)))
            calls.append((name, (None, _qudits(rng, qudits[:1])) if rng.integers(2) else (), {}))
    return calls


def _call(circuit, add, call, state: dict):
    """Makes the call through add on the circuit; returns its error as (type, message), or None."""
    name, args, kwargs = call
    last_table = state.get("table")
    before = len(circuit.operations)
    try:
        add(circuit, name, *(_argument(a, last_table) for a in args),
            **{key: _argument(value, last_table) for key, value in kwargs.items()})
    except Exception as error:
        return type(error), str(error)
    if "pauli_probs" in kwargs and len(circuit.operations) > before:
        state["table"] = circuit.operations[-1].params.get("pauli_probs")
    return None


@pytest.mark.parametrize("method", ("add_gate", "add_gates"))
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("q", DIMENSIONS)
def test_random_calls_build_what_the_earlier_code_built(monkeypatch, q, seed, method):
    calls = _random_calls(np.random.default_rng([q, seed]), q, 150)
    got = Circuit(8, q)
    want = _reference_circuit(monkeypatch, 8, q)
    reference = {"add_gate": reference_add_gate, "add_gates": reference_add_gates}[method]
    got_state, want_state = {}, {}
    # The two in turn, call by call, so that a table passed back is known to both as stored.
    for k, call in enumerate(calls):
        want_error = _call(want, reference, call, want_state)
        assert _call(got, getattr(Circuit, method), call, got_state) == want_error, f"call {k}: {call}"
        assert len(got.operations) == len(want.operations), f"call {k}: {call}"
    _assert_same(got, want)


def _comparison_modules():
    """The comparison's circuits module and its sdim adapter."""
    compare = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "compare")
    if not os.path.isdir(compare):
        pytest.skip("benchmarks/compare is not in this checkout")
    sys.path[:0] = [os.path.join(compare, "adapters"), compare]
    try:
        import circuits
        import sdim_adapter
    finally:
        del sys.path[:2]
    return circuits, sdim_adapter


def _built_both_ways(monkeypatch, spec):
    circuits, adapter = _comparison_modules()
    ir = circuits.build(spec)
    got = adapter.to_sdim(ir)
    with monkeypatch.context() as m:
        m.setattr(gatedata, "_DEFAULT_GATES", [])
        m.setattr(Circuit, "add_gate", reference_add_gate)
        m.setattr(Circuit, "add_gates", reference_add_gates)
        want = adapter.to_sdim(ir)
    return got, want


@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_comparison_circuits_build_what_the_earlier_code_built(monkeypatch, q):
    circuits, _ = _comparison_modules()
    for family in circuits.FAMILIES:
        for rotated in (True,) if family == "repetition" else (True, False):
            for noise in circuits.NOISE_MODELS:
                for fresh in (False, True):
                    spec = circuits.Spec(family, 3, d=q, rotated=rotated, noise=noise, p=0.001, fresh_ancillas=fresh)
                    _assert_same(*_built_both_ways(monkeypatch, spec))


@pytest.mark.parametrize("q", (2, 3))
def test_the_largest_comparison_circuit_builds_what_the_earlier_code_built(monkeypatch, q):
    circuits, _ = _comparison_modules()
    got, want = _built_both_ways(monkeypatch, circuits.Spec("surface", 21, d=q, noise="dep", p=0.001))
    assert len(got.operations) > 10 ** 5
    _assert_same(got, want)

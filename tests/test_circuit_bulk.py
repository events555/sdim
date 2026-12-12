"""Circuit.add_gates, the bulk form of add_gate: same operations, same errors."""

import copy
import gc
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import sdim
import sdim.circuit as circuit_module
from sdim import Circuit
from sdim.circuit import CircuitInstruction
from sdim.gatedata import GateData

LARGE = (65537, 1000003, 2147483629)


def _ops(circuit):
    """Every field of every instruction, with the types of the qudit indices."""
    return [(op.gate_name, op.name, op.gate_id, op.qudit_index, type(op.qudit_index),
             op.target_index, type(op.target_index),
             [(key, type(value), value) for key, value in op.params.items()])
            for op in circuit.operations]


def _both(d, name, *args, **kwargs):
    """The circuits add_gate and add_gates build from one call."""
    one, bulk = Circuit(6, d), Circuit(6, d)
    one.add_gate(name, *args, **kwargs)
    bulk.add_gates(name, *args, **kwargs)
    return one, bulk


CALLS = [
    ("H", ([0, 1, 2],), {}),
    ("h", (3,), {}),
    ("X", (np.arange(5),), {}),
    ("Z", (np.array([4, 2], dtype=np.uint8),), {}),
    ("P", ([1, 3],), {}),                  # passed as an iterator
    ("M", ([np.int64(2), 1],), {}),
    ("RESET", ((0, 5),), {}),
    ("I", ([],), {}),
    ("CNOT", ([0, 1, 2], [3, 4, 5]), {}),
    ("SUM", (0, [1, 2, 3]), {}),
    ("CNOT_INV", ([1, 2, 3], 0), {}),
    ("CZ", (np.array([0, 1]), np.array([2, 3])), {}),
    ("SWAP", (2, 3), {}),
    ("CNOT", ([], []), {}),
    ("CNOT", ([], [4]), {}),
    ("N1", ([0, 1, 2],), {}),
    ("N1", ([0, 1],), {"channel": "f", "prob": 0.25}),
    ("NOISE1", ([0, 1],), {"noise_channel": "p", "prob": 0}),
    ("N2", ([0, 1], [2, 3]), {"prob": 0.125}),
    ("MUL", ([0, 1, 2],), {"a": 2}),
    ("MULT", ([0, 1],), {"scalar": -1}),
    ("DETECTOR", (), {"expr": "rec[-1]"}),
    ("D", (), {}),
    ("LOGICAL_OBSERVABLE", (), {"expr": "rec[-1] + 2*rec[-2]", "label": "x"}),
    ("TICK", (), {}),
    ("TICK", ([0, 1],), {}),
    ("NOT_A_GATE", ([],), {}),               # no qudits, so add_gate never looks the name up
    ("NOT_A_GATE", ([], [3]), {}),
    ("N1", ([0, 1],), {"prob": 1}),          # an int stays an int
    ("N1", ([0, 1],), {"prob": np.float64(0.25), "noise_channel": "f"}),
]


@pytest.mark.parametrize("d", (2, 3, 5) + LARGE)
@pytest.mark.parametrize("name, args, kwargs", CALLS)
def test_add_gates_equals_add_gate(d, name, args, kwargs):
    if name.startswith("MUL") and d == 2:
        kwargs = {key: 1 for key in kwargs}
    one, bulk = Circuit(6, d), Circuit(6, d)
    # An iterator can be read once, so each circuit gets its own.
    one.add_gate(name, *(iter(a) if type(a) is list and name == "P" else a for a in args), **kwargs)
    bulk.add_gates(name, *(iter(a) if type(a) is list and name == "P" else a for a in args), **kwargs)
    assert _ops(bulk) == _ops(one)
    for op in bulk.operations:
        assert op.gate_data is bulk.gate_data


def test_add_gates_prob_dist():
    d = 2
    dist = np.zeros(d ** 4)
    dist[0], dist[5] = 0.75, 0.25
    one, bulk = _both(d, "N2", [0, 1], [2, 3], prob_dist=dist.reshape(d, d, d, d))
    assert len(bulk.operations) == 2
    for a, b in zip(one.operations, bulk.operations):
        assert (a.name, a.qudit_index, a.target_index) == (b.name, b.qudit_index, b.target_index)
        assert a.params.keys() == b.params.keys()
        np.testing.assert_array_equal(a.params["prob_dist"], b.params["prob_dist"])
        assert b.params["prob_dist"].shape == (d ** 4,)


def test_add_gates_shares_params_like_add_gate():
    one, bulk = _both(3, "N1", [0, 1, 2], prob=0.5)
    assert all(op.params is one.operations[0].params for op in one.operations)
    assert all(op.params is bulk.operations[0].params for op in bulk.operations)
    kwargs = {"prob": 0.5}
    c = Circuit(3, 3)
    c.add_gates("N1", [0, 1], **kwargs)
    assert kwargs == {"prob": 0.5} and c.operations[0].params is not kwargs


def test_add_gates_appends_after_existing_operations():
    c = Circuit(4, 3)
    c.add_gate("H", 0)
    c.add_gates("CNOT", [0, 1], [2, 3])
    c.add_gates("M", [0, 1, 2, 3])
    assert [(op.name, op.qudit_index, op.target_index) for op in c.operations] == [
        ("H", 0, None), ("CNOT", 0, 2), ("CNOT", 1, 3),
        ("M", 0, None), ("M", 1, None), ("M", 2, None), ("M", 3, None)]


BAD = [
    ("NOT_A_GATE", ([0, 1],), {}),
    ("NOT_A_GATE", ([0], [1]), {}),
    ("NOT_A_GATE", (), {}),
    ("H", (), {}),
    ("H", ([0, 1], [2, 3]), {}),
    ("H", (None, [1, 2]), {}),
    ("CNOT", ([0, 1],), {}),
    ("CNOT", (None, [0, 1]), {}),
    ("CNOT", ([0, 1, 2], [3, 4]), {}),
    ("CNOT", ([0, 1, 2], [3, 1, 2]), {}),
    ("CNOT", (2, [0, 1, 2]), {}),
    ("SWAP", (1, 1), {}),
    ("N2", ([0, 0], [1, 0]), {}),
    ("H", ([0, None, 2],), {}),
    ("CNOT", ([0, 1], [None, 2]), {}),
    ("H", ([0, 1.5],), {}),
    ("H", (["a"],), {}),
    ("H", ([[0]],), {}),
    ("CNOT", (None, [1.5]), {}),
    ("H", (np.array([0.0, 1.0]),), {}),
    ("CNOT", ([0, 1], [2, "x"]), {}),
    ("TICK", (None, [1, 2]), {}),
    ("N1", ([0, 1],), {"probability": 0.1}),
    ("N1", ([0, 1],), {"noise_channel": "x"}),
    ("N1", ([0, 1],), {"prob": 1.5}),
    ("N1", ([],), {"prob": 1.5}),
    ("N2", ([0, 1], [2, 3]), {"prob": -0.1}),
    ("N2", ([0, 1], [2, 3]), {"noise_channel": "d"}),
    ("N2", ([0, 1], [2, 3]), {"prob_dist": [0.5, 0.5]}),
    ("MUL", ([0, 1],), {}),
    ("MUL", ([0, 1],), {"a": 2.5}),
    ("MUL", ([0, 1],), {"a": 0}),
    ("MUL", ([0, 1],), {"a": 2, "b": 3}),
    # Two things wrong: the error is the one add_gate reports first.
    ("NOT_A_GATE", (0, 0), {}),
    ("NOT_A_GATE", ([0, 1], [1, 2, 3]), {}),
    ("NOT_A_GATE", ([0, 1], [2, 1]), {"prob": 2.0}),
    ("NOT_A_GATE", ([0, None],), {}),
    ("CNOT", ([0, 0, 1], [0, 1]), {}),
    ("N2", ([1, 2], [1, 2, 3]), {"prob": 2.0}),
    ("N1", ([0, None],), {"prob": 2.0}),
]


@pytest.mark.parametrize("d", (3, 2147483629))
@pytest.mark.parametrize("name, args, kwargs", BAD)
def test_add_gates_refuses_what_add_gate_refuses(d, name, args, kwargs):
    one, bulk = Circuit(6, d), Circuit(6, d)
    bulk.add_gate("H", 0)
    with pytest.raises((ValueError, TypeError)) as expected:
        one.add_gate(name, *args, **kwargs)
    with pytest.raises(type(expected.value)) as got:
        bulk.add_gates(name, *args, **kwargs)
    assert str(got.value) == str(expected.value)
    assert len(bulk.operations) == 1          # nothing was appended


def test_add_gates_leaves_the_collector_as_it_found_it():
    c = Circuit(4, 3)
    assert gc.isenabled()
    c.add_gates("H", [0, 1, 2])
    assert gc.isenabled()
    with pytest.raises(ValueError):
        c.add_gates("CNOT", [0, 1], [0, 2])
    assert gc.isenabled()
    gc.disable()
    try:
        c.add_gates("H", [0, 1, 2])
        assert not gc.isenabled()
    finally:
        gc.enable()


@pytest.mark.parametrize("d", LARGE)
def test_add_gates_cost_is_per_gate(d):
    """A million gates in about a second, at any dimension: no per-gate lookups."""
    n = 1_000_000
    controls = np.arange(n) % 7
    c = Circuit(14, d)
    start = time.perf_counter()
    c.add_gates("CNOT", controls, controls + 7)
    elapsed = time.perf_counter() - start
    assert len(c.operations) == n
    assert (c.operations[-1].qudit_index, c.operations[-1].target_index) == ((n - 1) % 7, (n - 1) % 7 + 7)
    assert elapsed < 10


def _reference(circuit, calls_ops):
    """
    The circuit's instructions made again one at a time by CircuitInstruction's constructor, the
    way add_gate made each of them before it made them in one loop per call: one upper-case name
    per call, shared by the instructions of that call only.
    """
    reference, start = [], 0
    for name, count in calls_ops:
        upper = name.upper()
        reference += [CircuitInstruction(circuit.gate_data, upper, op.qudit_index, op.target_index, params=op.params)
                      for op in circuit.operations[start:start + count]]
        start += count
    return reference


def _random_calls(rng, d, n_calls, num_qudits=8):
    """Random add_gate calls (name, args, kwargs) of every gate kind add_gate takes at d."""
    one = ["I", "X", "X_INV", "Z", "Z_INV", "H", "h", "R", "H_INV", "P", "S_INV", "M", "MZ", "M_X", "RESET", "MR"]
    two = ["CNOT", "CX", "SUM", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
    calls = []
    for _ in range(n_calls):
        kind = rng.integers(8)
        qudits = [int(q) for q in rng.choice(num_qudits, size=int(rng.integers(1, num_qudits)), replace=False)]
        if kind <= 2:
            arg = qudits if rng.integers(3) else np.array(qudits, dtype=np.int64)
            calls.append((str(rng.choice(one)), (arg if len(qudits) > 1 else qudits[0],), {}))
        elif kind <= 4:
            half = len(qudits) // 2
            if half == 0:
                calls.append((str(rng.choice(two)), (0, 1 + int(rng.integers(num_qudits - 1))), {}))
            else:
                calls.append((str(rng.choice(two)), (qudits[:half], qudits[half:2 * half]), {}))
        elif kind == 5:
            calls.append(("N1", (qudits,), {"noise_channel": str(rng.choice(["d", "f", "p"])),
                                            "prob": float(rng.random() / 10)}))
        elif kind == 6:
            half = max(len(qudits) // 2, 1)
            if len(qudits) < 2:
                qudits = [0, 1]
            calls.append(("N2", (qudits[:half], qudits[half:2 * half]), {"prob": float(rng.random() / 10)}))
        else:
            calls.append((str(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE", "TICK"])), (),
                          {} if rng.integers(2) else {"expr": f"rec[-1] - rec[-{1 + int(rng.integers(3))}]"}))
    return calls


@pytest.mark.parametrize("d", (2, 3, 5, 7) + LARGE)
@pytest.mark.parametrize("seed", range(4))
def test_instructions_equal_the_constructor_s(d, seed):
    """Field for field, in the same order, with the same shared objects: the pickles are equal."""
    rng = np.random.default_rng(seed)
    calls = _random_calls(rng, d, 120)
    if d > 2:
        calls.append(("MUL", ([0, 1, 2],), {"a": 2}))
    for method in ("add_gate", "add_gates"):
        c = Circuit(8, d)
        calls_ops = []
        for name, args, kwargs in calls:
            before = len(c.operations)
            getattr(c, method)(name, *args, **kwargs)
            calls_ops.append((name, len(c.operations) - before))
        reference = _reference(c, calls_ops)
        assert len(reference) == len(c.operations) > 0
        for got, want in zip(c.operations, reference):
            assert type(got) is CircuitInstruction
            assert list(vars(got).items()) == list(vars(want).items())
            assert got.name is want.name and got.gate_data is c.gate_data
        assert pickle.dumps(c.operations) == pickle.dumps(reference)
        assert str(c) == "\n".join(map(str, reference))
        # The same calls with no read of the operations in between.
        unread = Circuit(8, d)
        for name, args, kwargs in calls:
            getattr(unread, method)(name, *args, **kwargs)
        assert pickle.dumps(unread) == pickle.dumps(c)


def test_large_calls_leave_the_collector_as_they_found_it():
    c = Circuit(64, 3)
    c.add_gate("H", list(range(64)))
    assert gc.isenabled()
    gc.disable()
    try:
        c.add_gate("CNOT", list(range(32)), list(range(32, 64)))
        assert not gc.isenabled()
    finally:
        gc.enable()
    assert len(c.operations) == 96


@pytest.mark.parametrize("method", ("add_gate", "add_gates"))
@pytest.mark.parametrize("name, args", [("CNOT", (None, [1.5])), ("H", ([0, 1.5],)), ("H", (["a"],)), ("H", ([[0]],))])
def test_an_index_that_is_not_an_integer_is_refused_without_a_context(method, name, args):
    # An error raised inside an except block carries the earlier one as its __context__, and the
    # traceback then prints twice.
    with pytest.raises(TypeError) as refused:
        getattr(Circuit(3, 3), method)(name, *args)
    assert refused.value.__context__ is None


_INSTRUCTION_SIZES = """
import json, sys
from sdim import Circuit
from sdim.circuit import CircuitInstruction

c = Circuit(100, 2)
if sys.argv[1] == "constructor":
    operations = [CircuitInstruction(c.gate_data, "H", q, params={}) for q in range(41)]
else:
    c.add_gate("H", list(range(40)))
    c.add_gate("H", 40)
    operations = c.operations
print(json.dumps([sys.getsizeof(vars(op)) for op in operations]))
"""


def test_a_large_first_call_leaves_the_instructions_as_small_as_the_constructor_s():
    """
    Allocating about 24 instances of CircuitInstruction before any has its fields set uses up the
    room of the class's shared attribute keys.  Every instance then holds its own, larger __dict__,
    for the rest of the process.  The damage is process-wide, so each side runs in a fresh process.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))

    def sizes(how):
        out = subprocess.run([sys.executable, "-c", _INSTRUCTION_SIZES, how], env=env, capture_output=True,
                             text=True, timeout=600)
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout)

    reference = sizes("constructor")
    assert len(reference) == 41
    # The 40 instructions of the first call, then one of a later call.
    assert sizes("add_gate") == reference


def test_a_held_operations_list_sees_every_gate():
    c = Circuit(3, 3)
    c.add_gate("H", [0, 1])
    ops = c.operations
    c.add_gate("CNOT", 0, [1, 2])
    assert len(ops) == 4 and ops is c.operations
    del ops
    c.add_gate("M", 2)
    copied = copy.copy(c)
    assert copied.operations is c.operations and len(c.operations) == 5
    c.operations = []
    c.add_gate("X", 0)
    assert [op.name for op in c.operations] == ["X"]
    c.operations += c.operations
    assert len(c.operations) == 2


def test_checks_follow_the_dimension_and_the_gate_data():
    c = Circuit(2, 3)
    c.add_gate("T", 0)
    c.dimension = 4
    with pytest.raises(ValueError, match="odd prime"):
        c.add_gate("T", 0)
    c.dimension, c.gate_data = 3, GateData(3)
    c.add_gate("T", 1)
    assert c.operations[-1].gate_data is c.gate_data is not c.operations[0].gate_data
    c.gate_data.add_gate_alias("T", ["FOO"])
    c.add_gate("foo", 0)
    assert c.operations[-1].name == "T" and c.operations[-1].gate_name == "FOO"
    with pytest.raises(AttributeError):
        c.add_gate(None, 0)


def _names(circuit):
    return [(op.name, op.gate_id) for op in circuit.operations]


def test_an_alias_redefined_in_place_is_looked_up_again():
    gd = GateData(3)
    c = Circuit(2, 3, None, gd)
    c.add_gate("MX", 0)
    gd.add_gate_alias("X", ["MX"])
    c.add_gate("MX", 0)
    gd.add_gate("MX", 1)
    c.add_gate("MX", 0)
    assert _names(c) == [("M_X", 15), ("X", 1), ("MX", gd.num_gates - 1)]


def test_a_gate_replaced_or_renumbered_in_place_is_looked_up_again():
    gd = GateData(3)
    c = Circuit(2, 3, None, gd)
    c.add_gate("H", 0)
    gd.gateMap["H"].gate_id = 7
    c.add_gate("H", 0)
    gd.add_gate("H", 1)
    c.add_gate("H", 0)
    assert _names(c) == [("H", 5), ("H", 7), ("H", gd.num_gates - 1)]


def test_new_defaults_are_used_and_checked():
    c = Circuit(2, 3)
    c.add_gate("DETECTOR")
    c.gate_data.gateMap["DETECTOR"].defaults = {"expr": "1"}
    c.add_gate("DETECTOR")
    c.add_gate("N1", 0)
    c.gate_data.gateMap["N1"].defaults["prob"] = 0.5
    c.add_gate("N1", 0)
    assert [op.params for op in c.operations] == [
        {"expr": "0"}, {"expr": "1"}, {"noise_channel": "d", "prob": 0.01}, {"noise_channel": "d", "prob": 0.5}]
    c.add_gate("N1", 0, prob=0.1)
    c.gate_data.gateMap["N1"].defaults = {"noise_channel": "x", "prob": 0.0}
    with pytest.raises(ValueError, match="N1 noise_channel must be 'd', 'f' or 'p', not 'x'"):
        c.add_gate("N1", 0, prob=0.1)


def test_a_new_arity_is_checked():
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    c.gate_data.gateMap["H"].arg_count = 2
    with pytest.raises(ValueError, match="H acts on two qudits"):
        c.add_gate("H", 0)


def test_a_gate_data_subclass_answers_for_its_gates():
    class Custom(GateData):
        def get_gate_name(self, gate_id):
            return "custom_" + super().get_gate_name(gate_id)

        def get_gate_id(self, gate_name):
            return 0 if gate_name == "FOO" else super().get_gate_id(gate_name)

    c = Circuit(3, 3, None, Custom(3))
    for _ in range(2):
        c.add_gate("H", 0)
    c.add_gate("H", [0, 1])
    c.add_gates("H", list(range(3)) * 7)
    c.add_gate("FOO", 2)
    assert [op.name for op in c.operations] == ["custom_H"] * 25 + ["custom_I"]


def test_only_add_gates_switches_the_collector(monkeypatch):
    import sdim.circuit as circuit_module
    calls = []

    class Spy:
        isenabled = staticmethod(gc.isenabled)

        @staticmethod
        def disable():
            calls.append("disable")

        @staticmethod
        def enable():
            calls.append("enable")

    monkeypatch.setattr(circuit_module, "gc", Spy)
    c = Circuit(40, 3)
    c.add_gate("H", list(range(40)))
    c.add_gate("CNOT", 0, list(range(1, 40)))
    assert calls == []
    c.add_gates("CNOT", 0, list(range(1, 40)))
    assert calls == (["disable", "enable"] if gc.isenabled() else ["disable"])


def test_the_name_is_the_first_gate_table_entry_with_the_id():
    for change in ("entry", "id"):
        c = Circuit(6, 3)
        c.add_gate("H", 0)
        gate_map = c.gate_data.gateMap
        if change == "entry":
            gate_map["I"] = gate_map["H"]
        else:
            gate_map["I"].gate_id = gate_map["H"].gate_id
        c.add_gate("H", 1)
        c.add_gates("H", [2, 3])
        assert [op.name for op in c.operations] == ["H", "I", "I", "I"]


def test_a_gate_without_an_id_is_not_found():
    from sdim.gatedata import Gate
    c = Circuit(6, 3)
    c.gate_data.gateMap["FOO"] = Gate("FOO", 1, None)
    for method in ("add_gate", "add_gates"):
        with pytest.raises(ValueError, match="^Gate FOO not found$"):
            getattr(c, method)("foo", [1, 2])
        getattr(c, method)("FOO", [])
    assert c.operations == []


def test_add_gates_does_not_call_an_overridden_add_gate_for_a_known_gate():
    calls = []

    class Noisy(Circuit):
        def add_gate(self, gate_name, control=None, target=None, **kwargs):
            calls.append(gate_name)
            super().add_gate(gate_name, control, target, **kwargs)
            if gate_name == "H":
                super().add_gate("N1", control, prob=0.1)

    c = Noisy(40, 3)
    c.add_gates("H", range(30))
    c.add_gates("CNOT", 0, [1, 2])
    c.add_gates("DETECTOR")
    assert len(c.operations) == 33 and calls == []
    # An empty list and an unknown gate are left to add_gate, as they always were.
    c.add_gates("H", [])
    with pytest.raises(ValueError, match="Gate FOO not found"):
        c.add_gates("foo", [1])
    assert calls == ["H", "foo"] and len(c.operations) == 33


def test_a_circuit_does_not_keep_its_gate_table_alive():
    import weakref
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    c.add_gates("CNOT", 0, [1, 2])
    table = weakref.ref(c.gate_data)
    del c
    gc.collect()
    assert table() is None


def test_add_gate_reads_an_array_subclass_entry_by_entry():
    # Only a plain ndarray is converted in one step; a masked entry is refused, not stored as None.
    masked = np.ma.masked_array([0, 1, 2], mask=[0, 1, 0])
    c = Circuit(4, 3)
    with pytest.raises(TypeError, match="only integer scalar arrays"):
        c.add_gate("H", masked)
    with pytest.raises(TypeError, match="only integer scalar arrays"):
        c.add_gate("CNOT", 0, masked)
    assert c.operations == []
    c.add_gate("H", np.ma.masked_array([0, 1, 2], mask=[0, 0, 0]))
    assert [op.qudit_index for op in c.operations] == [0, 1, 2]
    assert all(type(op.qudit_index) is int for op in c.operations)


def test_a_gate_table_subclass_that_raises_keeps_the_earlier_instructions():
    class Failing(GateData):
        calls = 0

        def get_gate_id(self, gate_name):
            Failing.calls += 1
            if Failing.calls == 3:
                raise RuntimeError("no more")
            return super().get_gate_id(gate_name)

    c = Circuit(4, 3, None, Failing(3))
    with pytest.raises(RuntimeError, match="no more"):
        c.add_gate("H", [0, 1, 2, 3])
    assert [op.qudit_index for op in c.operations] == [0, 1]


def test_operations_is_a_plain_attribute():
    assert Circuit.operations is None
    for method in ("add_gate", "add_gates"):
        c = Circuit(3, 3)
        getattr(c, method)("H", [0, 1])
        getattr(c, method)("DETECTOR", expr="rec[-1]")
        assert list(vars(c)) == ["num_qudits", "dimension", "operations", "gate_data"]
        assert vars(c)["operations"] is c.operations and len(c.operations) == 3
        del c.operations
        assert c.operations is None


def test_threads_keep_every_call_whole():
    """Calls from several threads while another reads the operations: no gate lost, no call split."""
    c = Circuit(8, 3)
    calls, threads_count = 1500, 4
    stop = threading.Event()

    def add(q):
        for _ in range(calls):
            c.add_gates("H", [q] * 3)

    def read():
        while not stop.is_set():
            len(c.operations)

    interval = sys.getswitchinterval()
    assert gc.isenabled()
    sys.setswitchinterval(1e-6)
    try:
        reader = threading.Thread(target=read)
        reader.start()
        adders = [threading.Thread(target=add, args=(q,)) for q in range(threads_count)]
        for thread in adders:
            thread.start()
        for thread in adders:
            thread.join()
        stop.set()
        reader.join()
        # The calls overlap, and the last one to end switches the collector back on.
        collecting = gc.isenabled()
    finally:
        sys.setswitchinterval(interval)
        gc.enable()
    assert collecting
    qudits = [op.qudit_index for op in c.operations]
    assert len(qudits) == 3 * calls * threads_count
    assert all(qudits[i] == qudits[i + 1] == qudits[i + 2] for i in range(0, len(qudits), 3))


def test_a_pause_that_begins_inside_another_and_ends_after_it_switches_the_collector_back_on(monkeypatch):
    """
    One thread builds inside Circuit.building(), and another thread's add_gates call begins while
    the block is open and ends after it.  The collector stays off until the call ends, and is then
    switched back on.  Each reading the collector on its own, the call read it as off, switched
    it off once more after the block had switched it on, and left it off.
    """
    import sdim.circuit as circuit_module
    worker_paused, block_ended = threading.Event(), threading.Event()
    make_instructions = circuit_module._make_instructions

    def hold_the_worker():
        if threading.current_thread() is worker:
            worker_paused.set()
            block_ended.wait(10)

    class Collector:
        isenabled = staticmethod(gc.isenabled)
        enable = staticmethod(gc.enable)

        @staticmethod
        def disable():
            hold_the_worker()
            gc.disable()

    def held_make_instructions(*args):
        hold_the_worker()
        return make_instructions(*args)

    def add():
        try:
            c.add_gates("H", [0, 1, 2])
        finally:
            worker_paused.set()

    monkeypatch.setattr(circuit_module, "gc", Collector)
    monkeypatch.setattr(circuit_module, "_make_instructions", held_make_instructions)
    c = Circuit(3, 3)
    worker = threading.Thread(target=add)
    assert gc.isenabled()
    try:
        with c.building():
            worker.start()
            assert worker_paused.wait(10)
        collecting_after_the_block = gc.isenabled()
        block_ended.set()
        worker.join(10)
        collecting = gc.isenabled()
    finally:
        block_ended.set()
        gc.enable()
    assert not collecting_after_the_block
    assert collecting and len(c.operations) == 3


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
def test_a_child_forked_while_another_thread_pauses_the_collector_can_build():
    import os
    import warnings
    import sdim.circuit as circuit_module
    holding, release = threading.Event(), threading.Event()

    def hold():
        with circuit_module._pause_lock:
            holding.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert holding.wait(10)
        with warnings.catch_warnings():
            # Python 3.12 warns that a child of a process with threads may deadlock.
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            code = 1
            try:
                signal.alarm(10)       # the default action ends the child, should it wait forever
                c = Circuit(3, 3)
                with c.building():
                    c.add_gates("H", [0, 1, 2])
                code = 0 if len(c.operations) == 3 and gc.isenabled() else 3
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
    finally:
        release.set()
        holder.join()
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.parametrize("initially_enabled", (True, False))
def test_an_interrupted_read_keeps_the_gates_added(monkeypatch, initially_enabled):
    """An exception while generated operations are read keeps those already appended."""
    class InterruptedRead(Exception):
        pass

    was_enabled = gc.isenabled()
    (gc.enable if initially_enabled else gc.disable)()
    try:
        circuit = Circuit(5, 2)
        circuit.add_gates("X", [4])
        make_instructions = circuit_module._make_instructions

        def interrupted_read(*args):
            instructions = make_instructions(*args)

            def read():
                yield from instructions[:2]
                raise InterruptedRead

            return read()

        monkeypatch.setattr(circuit_module, "_make_instructions", interrupted_read)
        with pytest.raises(InterruptedRead):
            circuit.add_gates("H", [0, 1, 2, 3])

        assert [(op.gate_name, op.qudit_index) for op in circuit.operations] == [
            ("X", 4), ("H", 0), ("H", 1),
        ]
        assert gc.isenabled() is initially_enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()


def test_building_pauses_the_collector_and_restores_it():
    c = Circuit(2, 3)
    assert gc.isenabled()
    with c.building() as built:
        assert built is c and not gc.isenabled()
        with c.building():
            c.add_gate("CNOT", 0, [1, 1])
        assert not gc.isenabled()
    assert gc.isenabled() and len(c.operations) == 2
    with pytest.raises(ValueError):
        with c.building():
            c.add_gate("CNOT", 0, 0)
    assert gc.isenabled()
    gc.disable()
    try:
        with c.building():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()

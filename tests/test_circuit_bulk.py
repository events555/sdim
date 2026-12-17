"""Circuit.add_gates, the bulk form of add_gate: same operations, same errors."""

import copy
import gc
import json
import os
import pickle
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
    """Enabled after a call and after a refused call, and still disabled when the caller disabled it."""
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


@pytest.mark.parametrize("initially_enabled", (True, False))
def test_interrupted_bulk_allocation_leaves_gc_under_caller_control(monkeypatch, initially_enabled):
    c = Circuit(4, 3)
    original = gc.isenabled()

    def interrupt(*args):
        assert gc.isenabled() is initially_enabled
        # A caller (or another thread) may change its mind during the build.
        (gc.disable if initially_enabled else gc.enable)()
        raise KeyboardInterrupt

    try:
        (gc.enable if initially_enabled else gc.disable)()
        monkeypatch.setattr(circuit_module, "_make_instructions", interrupt)
        with pytest.raises(KeyboardInterrupt):
            c.add_gates("H", [0, 1, 2])
        assert gc.isenabled() is not initially_enabled
        assert c.operations == []
    finally:
        (gc.enable if original else gc.disable)()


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
    """Random add_gate calls (name, args, kwargs) of every gate kind add_gate takes at q."""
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
        out = subprocess.run([sys.executable, "-P", "-c", _INSTRUCTION_SIZES, how], env=env, capture_output=True,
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


def test_circuit_builders_do_not_switch_the_collector(monkeypatch):
    def unexpected_switch():
        pytest.fail("circuit construction changed the process-wide GC policy")

    c = Circuit(40, 3)
    with monkeypatch.context() as m:
        m.setattr(gc, "disable", unexpected_switch)
        m.setattr(gc, "enable", unexpected_switch)
        with c.building() as built:
            assert built is c
            with built.building():
                built.add_gate("H", list(range(40)))
                built.add_gates("CNOT", 0, list(range(1, 40)))
    assert len(c.operations) == 79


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


def test_operations_reads_as_a_plain_attribute():
    # The operations are kept as arrays until they are read, and then as the list read.
    assert isinstance(Circuit.operations, property)
    for method in ("add_gate", "add_gates"):
        c = Circuit(3, 3)
        getattr(c, method)("H", [0, 1])
        getattr(c, method)("DETECTOR", expr="rec[-1]")
        assert list(vars(c)) == ["num_qudits", "dimension", "operations", "gate_data"]
        operations = c.operations
        assert vars(c)["operations"] is operations is c.operations and len(operations) == 3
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
    finally:
        sys.setswitchinterval(interval)
    qudits = [op.qudit_index for op in c.operations]
    assert len(qudits) == 3 * calls * threads_count
    assert all(qudits[i] == qudits[i + 1] == qudits[i + 2] for i in range(0, len(qudits), 3))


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


def test_interrupted_building_block_keeps_the_callers_gc_change():
    original = gc.isenabled()
    try:
        gc.enable()
        with pytest.raises(KeyboardInterrupt), Circuit(2, 3).building():
            gc.disable()
            raise KeyboardInterrupt
        assert not gc.isenabled()
    finally:
        (gc.enable if original else gc.disable)()


def _list_built(build):
    """The circuit `build` makes, kept as a list of instructions from the start."""
    real = circuit_module._make_instructions
    circuit_module._make_instructions = lambda *args: real(*args)
    try:
        return build()
    finally:
        circuit_module._make_instructions = real


def _mixed_circuit():
    c = Circuit(4, 3)
    c.add_gates("H", [0, 1, 2])
    c.add_gate("CNOT", 0, 1)
    c.add_gates("CZ", [1, 2], [2, 3])
    c.add_gate("N1", [0, 3], prob=0.1)
    c.add_gates("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
    c.add_gate("TICK")
    c.add_gates("R", [3])
    c.add_gate("OBSERVABLE", expr="rec[-3]", index=0)
    return c


def test_reading_the_operations_gives_what_a_list_kept_circuit_holds():
    stored, listed = _mixed_circuit(), _list_built(_mixed_circuit)
    assert type(circuit_module.operations_of(stored)) is circuit_module._OperationStore
    assert type(circuit_module.operations_of(listed)) is list
    assert str(stored) == str(listed)
    assert pickle.dumps(stored) == pickle.dumps(listed)
    assert pickle.dumps(copy.deepcopy(_mixed_circuit())) == pickle.dumps(copy.deepcopy(listed))
    assert repr(stored) == repr(listed) and stored == listed
    assert _ops(stored) == _ops(listed)


def test_the_store_reads_single_operations_without_making_the_list():
    stored, listed = _mixed_circuit(), _list_built(_mixed_circuit)
    store = circuit_module.operations_of(stored)
    assert len(store) == len(listed.operations)
    for index in range(-len(store), len(store)):
        assert store[index] == listed.operations[index]
    with pytest.raises(IndexError):
        store[len(store)]
    assert [op.gate_id for op in store] == [op.gate_id for op in listed.operations]
    assert circuit_module.operations_of(stored) is store


def test_appends_after_the_operations_are_read_go_to_the_list():
    stored, listed = _mixed_circuit(), _list_built(_mixed_circuit)
    operations = stored.operations
    for c in (stored, listed):
        c.add_gates("H", [1, 2])
        c.add_gate("M", 1)
    assert stored.operations is operations and _ops(stored) == _ops(listed)
    assert pickle.dumps(stored) == pickle.dumps(listed)


def test_compiled_outputs_do_not_read_the_operations():
    from sdim import Program
    from sdim._backend import _native
    from sdim.dem import DetectorErrorModel

    def build():
        c = Circuit(3, 2)
        c.add_gates("RESET", [0, 1, 2])
        c.add_gates("CNOT", [0, 2], [1, 1])
        c.add_gate("N1", [0, 1, 2], prob=0.05)
        c.add_gates("M", [1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c

    stored, listed = build(), _list_built(build)
    assert type(circuit_module.operations_of(listed)) is list
    outputs = []
    for c in (stored, listed):
        np.random.seed(1)
        outputs.append((pickle.dumps(Program(c).sample_detectors(40)), str(DetectorErrorModel.from_circuit(c))))
    assert outputs[0] == outputs[1]
    if _native() is not None:
        assert type(circuit_module.operations_of(stored)) is circuit_module._OperationStore


# The known-call path: a call like one that _check_gate has passed skips it (see
# sdim.circuit._known_call), in C++ when the extension is loaded (sdim._native.append_known).

_PAULI_TABLES = {
    "N1": [{"X": 0.1}, {"X": 0.1, "Z": 0.05}, {"Y": 0.2}, {"X*": 0.1, "Z*": 0.2}, {(1, 0): 0.25},
           {"X": 1.5}, {"Q": 0.1}, {"X": "0.1"}, {}, [("X", 0.1)], {"X,X": 0.1}],
    "N2": [{"X,X": 0.01}, {"Z,I": 0.2, "X,Z": 0.1}, {"Z*,Z*": 0.1}, {(1, 0, 0, 1): 0.3}, {"X": 0.1},
           {"X,X": 0.7, "Z,Z": 0.7}, {}],
}


def _random_call(rng, n):
    """A random add_gate or add_gates call on n qudits, often one that raises."""
    q = lambda: int(rng.integers(n))
    def qudits():
        kind = rng.integers(6)
        if kind == 0:
            return q()
        if kind == 1:
            return []
        if kind == 2:
            return np.array([q() for _ in range(rng.integers(1, 4))])
        if kind == 3:
            return [q(), True] if rng.random() < 0.3 else [q()]
        return [q() for _ in range(rng.integers(1, 5))]
    gate = rng.choice(["H", "h", "R", "DFT", "H_INV", "X", "M", "m", "RESET", "CNOT", "cnot", "CNOT_INV", "CZ",
                       "SWAP", "N1", "n1", "N2", "TICK", "DETECTOR", "LOGICAL_OBSERVABLE", "FOO", "MUL"])
    gate = gate if rng.random() < 0.05 else str(gate)       # mostly str, sometimes numpy.str_
    upper = gate.upper()
    control = None if upper in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE") and rng.random() < 0.9 else qudits()
    target = qudits() if upper in ("CNOT", "CNOT_INV", "CZ", "SWAP", "N2") and rng.random() < 0.9 else None
    if rng.random() < 0.05:
        control, target = target, control
    kwargs = {}
    if upper in ("N1", "N2") and rng.random() < 0.4:
        # pauli_probs, mostly valid, as a new dict, a shared one or not a dict.
        tables = _PAULI_TABLES[upper]
        table = tables[rng.integers(len(tables))]
        kwargs["pauli_probs"] = table if rng.random() < 0.5 or not isinstance(table, dict) else dict(table)
        if rng.random() < 0.05:
            kwargs["prob"] = 0.1
    elif upper == "N1":
        for key, values in (("noise_channel", ["d", "f", "p", "x"]), ("prob", [0.001, 0.25, 1, True, 2.0, "0.5"])):
            if rng.random() < 0.6:
                kwargs[key] = values[rng.integers(len(values))]
    elif upper == "N2" and rng.random() < 0.7:
        kwargs["prob"] = [0.01, 0.5, 1.5][rng.integers(3)]
    elif upper in ("DETECTOR", "LOGICAL_OBSERVABLE") and rng.random() < 0.8:
        kwargs["expr"] = ["rec[-1]", "rec[-1] - rec[-2]", "0"][rng.integers(3)]
    elif upper == "MUL":
        kwargs["a"] = 2
    if rng.random() < 0.05:
        kwargs["bogus"] = 1
    return ("add_gates" if rng.random() < 0.6 else "add_gate"), gate, control, target, kwargs


def _run_calls(calls, d, n):
    circuit, outcomes = Circuit(n, d), []
    for i, (method, gate, control, target, kwargs) in enumerate(calls):
        if i == len(calls) // 2:
            circuit = pickle.loads(pickle.dumps(circuit))       # a gate table with its own strings
        try:
            getattr(circuit, method)(gate, control, target, **kwargs)
            outcomes.append(None)
        except Exception as error:      # noqa: BLE001 - the error is what is compared
            outcomes.append((type(error), str(error)))
    return outcomes, pickle.dumps(circuit), _ops(circuit)


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_known_calls_give_what_the_full_checks_give(d, monkeypatch):
    """Native, Python and uncached paths append the same blocks and raise the same errors."""
    rng = np.random.default_rng(d)
    calls = [_random_call(rng, 6) for _ in range(400)]
    circuit_module._KNOWN_CALLS.clear()
    first = _run_calls(calls, d, 6)            # fills _KNOWN_CALLS
    assert len(circuit_module._KNOWN_CALLS) > 20
    hits = []
    append = circuit_module._append_known
    monkeypatch.setattr(circuit_module, "_append_known", lambda *args: hits.append(append(*args)) or hits[-1])
    native = _run_calls(calls, d, 6)           # the C++ path, when the extension is loaded
    from sdim._backend import _native
    if _native() is not None:
        assert append is _native().append_known and sum(hits) > 50     # ints and lists of ints only
    with monkeypatch.context() as m:
        m.setattr(circuit_module, "_append_known", circuit_module._no_append_known)
        python = _run_calls(calls, d, 6)
        m.setattr(circuit_module, "_known_call", lambda *args: None)
        full = _run_calls(calls, d, 6)
    assert sum(outcome is None for outcome in full[0]) > 100
    assert first == native == python == full


def test_a_changed_gate_table_is_checked_again():
    for append in (None, circuit_module._no_append_known):
        with pytest.MonkeyPatch.context() as m:
            if append is not None:
                m.setattr(circuit_module, "_append_known", append)
            c = Circuit(4, 3)
            c.add_gates("R", [0, 1])
            c.add_gate("N1", 0, prob=0.5)
            c.gate_data.aliasMap["R"] = "X"
            c.add_gates("R", [0, 1])
            c.gate_data.gateMap["N1"].defaults = {"noise_channel": "f", "prob": 0.5}
            c.add_gate("N1", 0, prob=0.5)
            c.gate_data.gateMap["M"].arg_count = 2
            with pytest.raises(ValueError, match="acts on two qudits"):
                c.add_gates("M", [0])
            with pytest.raises(ValueError, match="N1 prob must be between 0 and 1"):
                c.add_gate("N1", 0, prob=1.5)
            assert [(op.name, op.params) for op in c.operations] == [
                ("H", {}), ("H", {}), ("N1", {"prob": 0.5, "noise_channel": "d"}), ("X", {}), ("X", {}),
                ("N1", {"prob": 0.5, "noise_channel": "f"})]


def _on_both_paths(scenario):
    """What scenario gives with the C++ known path and gate table copy, and with the Python ones."""
    import sdim.gatedata as gatedata
    native = scenario()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(circuit_module, "_append_known", circuit_module._no_append_known)
        m.setattr(gatedata, "_copy_table", gatedata._no_copy_table)
        python = scenario()
    assert native == python
    return native


def _built(*circuits):
    return [(pickle.dumps(c), _ops(c)) for c in circuits]


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_known_calls_on_many_gate_tables_give_what_the_python_path_gives(d):
    """Calls on fresh circuits (copies of the default gate table), more than the C++ path keeps."""
    def scenario():
        rng = np.random.default_rng(d)
        calls = [_random_call(rng, 5) for _ in range(300)]
        circuits = [Circuit(5, d) for _ in range(12)]
        outcomes = []
        for i, (method, gate, control, target, kwargs) in enumerate(calls):
            if i % 50 == 25:
                circuits.append(Circuit(5, d))
                del circuits[int(rng.integers(len(circuits) - 1))]
            try:
                getattr(circuits[int(rng.integers(len(circuits)))], method)(gate, control, target, **kwargs)
                outcomes.append(None)
            except Exception as error:      # noqa: BLE001 - the error is what is compared
                outcomes.append((type(error), str(error)))
        return outcomes, _built(*circuits)
    outcomes, built = _on_both_paths(scenario)
    assert sum(outcome is None for outcome in outcomes) > 100


@pytest.mark.parametrize("d", [2, 3, 7, 2147483629])
def test_a_change_to_one_gate_table_leaves_the_others_as_they_are(d):
    def scenario():
        out = []
        for change in range(7):
            a, b = Circuit(3, d), Circuit(3, d)
            for c in (a, b):
                c.add_gates("R", [0, 1])
                c.add_gate("N1", 0, prob=0.5)
                c.add_gates("N1", [0, 1], pauli_probs={"X": 0.1})
                c.add_gate("M", 1)
            table = a.gate_data
            if change == 0:
                table.aliasMap["R"] = "X"
            elif change == 1:
                table.gateMap["H"].gate_id = 7
            elif change == 2:
                table.gateMap["N1"].defaults["noise_channel"] = "f"
            elif change == 3:
                table.gateMap["N1"].arg_count = 2
            elif change == 4:
                table.gateMap = dict(table.gateMap, R=table.gateMap["X"])
            elif change == 5:
                table.gateMap["I"] = table.gateMap.pop("I")
                table.gateMap["M"].gate_id = 0
            else:
                circuit_module._KNOWN_CALLS.clear()
            for c in (b, a):
                for method, args, kwargs in (("add_gates", ("R", [0, 1]), {}), ("add_gate", ("N1", 0), {"prob": 0.5}),
                                             ("add_gates", ("N1", [0, 1]), {"pauli_probs": {"X": 0.1}}),
                                             ("add_gate", ("M", 1), {}), ("add_gate", ("H", 2), {})):
                    try:
                        getattr(c, method)(*args, **kwargs)
                        out.append(None)
                    except ValueError as error:
                        out.append(str(error))
            out.append(_built(a, b))
        return out
    out = _on_both_paths(scenario)
    assert out[5:10] == [None] * 5 and out[10][1][1] != out[10][0][1]


def test_a_change_to_the_default_table_is_seen_by_new_gate_tables_only(monkeypatch):
    import sdim.gatedata as gatedata
    def scenario():
        old = Circuit(2, 3)
        old.add_gates("N1", [0, 1])
        old.add_gates("N1", [0, 1])
        defaults = gatedata._DEFAULT_TEMPLATES[old.gate_data.gateMap["N1"].gate_id][3]
        with pytest.MonkeyPatch.context() as m:
            m.setitem(defaults, "prob", 0.25)
            new = Circuit(2, 3)
            for _ in range(2):
                new.add_gates("N1", [0, 1])
                old.add_gates("N1", [0, 1])
        return _built(old, new)
    (old, new) = _on_both_paths(scenario)
    assert [op[-1] for op in old[1]] == [[("noise_channel", str, "d"), ("prob", float, 0.01)]] * 8
    assert [op[-1][1][2] for op in new[1]] == [0.25] * 4


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_pauli_tables_and_their_registry_match_the_python_path(d):
    """
    Channels written out again, stored tables passed back (as they are or changed in place) and a
    small registry that drops tables: the C++ known path leaves the circuits and the registries of
    sdim.pauli_channel as _reuse_or_canonical leaves them.
    """
    import sdim.pauli_channel as pauli_channel
    sources = {"N1": [{"X*": 0.001, "Z*": 0.01}, {"X*": 0.1, "X*Z*": 0.05, "Z*": 0.2}, {"X": 0.1, "Z": 0.05},
                      {"Y": 0.2}, {"X": 0.1, "Z": 1.5}],
               "N2": [{"X*,Z*": 0.01, "Z*,X*": 0.02}, {"X,X": 0.01}, {"Z,I": 0.2, "X,Z": 0.1}]}

    def scenario():
        with pytest.MonkeyPatch.context() as m:
            m.setattr(pauli_channel, "_VALIDATED", {})
            m.setattr(pauli_channel, "_RECIPES", {})
            m.setattr(pauli_channel, "_validated_entries", 0)
            m.setattr(pauli_channel, "_VALIDATED_SIZE", 6)
            m.setattr(pauli_channel, "_VALIDATED_ENTRIES", 9)
            rng = np.random.default_rng(d + 1)
            circuits = [Circuit(3, d) for _ in range(3)]
            # Tables are taken from the registry: reading circuit.operations would end the build.
            seen, outcomes, states = [], [], []
            for _ in range(250):
                gate = ["N1", "N2"][rng.integers(2)]
                kind = rng.integers(5)
                if kind < 2 or not seen:
                    table = dict(sources[gate][rng.integers(len(sources[gate]))])
                else:
                    table = seen[rng.integers(len(seen))]
                    gate = "N1" if len(next(iter(table))) == 2 else "N2"
                    if kind == 3:
                        table[next(iter(table))] = 0.125
                    elif kind == 4 and len(table) > 1:
                        del table[next(reversed(table))]
                c = circuits[rng.integers(len(circuits))]
                try:
                    if gate == "N1":
                        c.add_gates(gate, [0, 1], pauli_probs=table)
                    else:
                        c.add_gates(gate, [0], [1], pauli_probs=table)
                    outcomes.append(None)
                except Exception as e:
                    outcomes.append((type(e), str(e)))
                for entry in pauli_channel._VALIDATED.values():
                    if not any(entry[0] is t for t in seen):
                        seen.append(entry[0])
                index = {id(t): i for i, t in enumerate(seen)}
                states.append((pauli_channel._validated_entries,
                               [(index[id(e[0])], e[1], e[2], e[3]) for e in pauli_channel._VALIDATED.values()],
                               list(pauli_channel._RECIPES)))
            return _built(*circuits), outcomes, states

    _on_both_paths(scenario)


def _gate_change_scenario(change, d):
    """Calls on fresh circuits (pristine copies) and on one changed circuit, before and after a
    change that no watched dict sees: a gate's __dict__ replaced or its class changed, or
    GateData.get_gate_name replaced (on the class or the circuit's gate table)."""
    from sdim.gatedata import Gate, GateData

    class IdGate(Gate):
        @property
        def gate_id(self):
            return self.__dict__["gate_id"]

        @gate_id.setter
        def gate_id(self, value):
            self.__dict__["gate_id"] = value

    def scenario():
        out, kept = [], []
        changed, other = Circuit(3, d), Circuit(3, d)
        calls = (("add_gates", ("H", [0, 1])), ("add_gate", ("M", 2)), ("add_gates", ("N1", [0, 1])),
                 ("add_gate", ("CNOT", 0, 1)), ("add_gate", ("H", 2)))
        for c in (changed, other):
            for method, args in calls:
                getattr(c, method)(*args)
        gate_map = changed.gate_data.gateMap
        h_id = gate_map["H"].gate_id
        with pytest.MonkeyPatch.context() as m:
            if change in ("dict", "dict dropped"):
                # The first gate (I) takes the id of H, and M acts on two qudits.
                first = next(iter(gate_map.values()))
                kept.append(first.__dict__)
                first.__dict__ = dict(first.__dict__, gate_id=h_id)
                kept.append(gate_map["M"].__dict__)
                gate_map["M"].__dict__ = dict(gate_map["M"].__dict__, arg_count=2)
                if change == "dict dropped":
                    kept.clear()
            elif change == "dict of the gate":
                kept.append(gate_map["N1"].__dict__)
                gate_map["N1"].__dict__ = dict(gate_map["N1"].__dict__, defaults={"prob": 0.25, "noise_channel": "f"})
            elif change == "class":
                for gate in gate_map.values():
                    gate.__class__ = IdGate
                next(iter(gate_map.values())).__dict__["gate_id"] = h_id
            elif change == "class of one":
                first = next(iter(gate_map.values()))
                first.__class__ = IdGate
                first.__dict__["gate_id"] = h_id
            elif change == "get_gate_name":
                m.setattr(GateData, "get_gate_name", lambda self, gate_id: "renamed")
            else:
                changed.gate_data.get_gate_name = lambda gate_id: "renamed"
            for c in (other, changed, Circuit(3, d)):
                for method, args in calls * 2:
                    try:
                        getattr(c, method)(*args)
                        out.append(None)
                    except ValueError as error:
                        out.append(str(error))
                out.append(_ops(c))     # the gate table holds local objects, which do not pickle
        return out
    return scenario


@pytest.mark.parametrize("change", ["dict", "dict dropped", "dict of the gate", "class", "class of one",
                                    "get_gate_name", "get_gate_name of the table"])
@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_a_gate_table_change_no_watched_dict_sees_is_checked_again(change, d):
    out = _on_both_paths(_gate_change_scenario(change, d))
    # The change shows: the calls on the changed circuit (after the other's 10 and its record)
    # differ from those on a fresh one.
    assert out[11:22] != out[22:33]


@pytest.mark.parametrize("where", ["GateData", "the table"])
@pytest.mark.parametrize("d", [2, 3, 65537])
def test_a_get_gate_id_replaced_after_known_calls_is_asked(where, d):
    """daa2041 asked gate_data.get_gate_id for every add_gate and add_gates: one replaced on GateData
    or on the gate table is asked after the same calls were made (and kept), and only while it is."""
    from sdim.gatedata import GateData

    def scenario():
        c = Circuit(2, d)
        for _ in range(3):
            c.add_gate("H", 0)
            c.add_gates("H", [0, 1])
        original = GateData.get_gate_id
        with pytest.MonkeyPatch.context() as m:
            if where == "GateData":
                m.setattr(GateData, "get_gate_id", lambda self, name: original(self, "X" if name == "H" else name))
            else:
                c.gate_data.get_gate_id = lambda name: original(c.gate_data, "X" if name == "H" else name)
            try:
                c.add_gate("H", 0)
                c.add_gates("H", [0, 1])
                c.add_gate("R", 1)
            finally:
                c.gate_data.__dict__.pop("get_gate_id", None)
        c.add_gate("H", 1)
        return _ops(c)[9:]

    x_id, h_id = GateData(d).get_gate_id("X"), GateData(d).get_gate_id("H")
    ops = _on_both_paths(scenario)
    assert [op[:3] for op in ops] == [("H", "X", x_id)] * 3 + [("R", "H", h_id), ("H", "H", h_id)]


def test_missing_run_lock_can_be_created_reentrantly(tmp_path):
    script = """
from sdim import Circuit
import sdim.circuit as module

other = Circuit(1, 2)
other.operations
del other._run_lock
module._append_known = module._no_append_known

class ReentrantCircuit(Circuit):
    def __getattribute__(self, name):
        if name == "_run_lock":
            state = object.__getattribute__(self, "__dict__")
            state["lookups"] += 1
            if state["lookups"] == 2:
                other.add_gate("H", 0)
        return super().__getattribute__(name)

instance = ReentrantCircuit(1, 2)
instance.operations
del instance._run_lock
instance.lookups = 0
instance.add_gate("H", 0)
assert len(instance.operations) == len(other.operations) == 1
"""
    proc = subprocess.run([sys.executable, "-P", "-c", script], cwd=tmp_path,
                          capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
                    reason="requires os.fork and os.register_at_fork")
def test_missing_run_lock_after_another_thread_forks(tmp_path):
    script = """
import os
import signal
import threading
import warnings
from sdim import Circuit
import sdim.circuit as module

instance = Circuit(1, 2)
instance.operations
del instance._run_lock
module._append_known = module._no_append_known
ready = threading.Event()
release = threading.Event()

def hold_lock():
    with module._RUN_LOCK_MADE:
        ready.set()
        release.wait()

thread = threading.Thread(target=hold_lock)
thread.start()
assert ready.wait(5)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    pid = os.fork()
if pid == 0:
    signal.alarm(3)
    instance.add_gate("H", 0)
    os._exit(0)
release.set()
thread.join()
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0, status
"""
    proc = subprocess.run([sys.executable, "-P", "-c", script], cwd=tmp_path,
                          capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


# The scripts run the calls of their forked child once before the fork, so that with an empty numba
# cache the child does not compile JIT kernels under its alarm (tens of seconds on a loaded machine).
# The child still has 60 s, and the script 240 s for its waits.
def _fork_script_passes(tmp_path, script):
    proc = subprocess.run([sys.executable, "-P", "-c", script], cwd=tmp_path,
                          capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr


_FORK_THEN_CHECK = """
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    pid = os.fork()
if pid == 0:
    signal.alarm(60)
    blocking[0] = False
    check()
    os._exit(0)
release.set()
thread.join()
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0, status
"""


@pytest.mark.skipif(not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
                    reason="requires os.fork and os.register_at_fork")
@pytest.mark.parametrize("materialized", [False, True])
def test_fork_while_another_thread_runs_a_program(tmp_path, materialized):
    # The thread holds the program's and the circuit's locks in simulate's gate loop (show_gate runs
    # it with and without sdim._native).  The child reaches them through an object that fork does
    # not look into, so only the thread's sdim frames show them.
    _fork_script_passes(tmp_path, f"""
import os
import signal
import threading
import types
import warnings
from sdim import Circuit, Program

entered, release, blocking = threading.Event(), threading.Event(), [True]


class Blocking(Program):
    def apply_gate(self, instruction):
        if blocking[0]:
            entered.set()
            release.wait()
        return super().apply_gate(instruction)


def build():
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    return circuit


# The child's calls run first on another circuit: with an empty numba cache, the child would
# compile their kernels within its alarm.
Program(build()).simulate()
Program(build()).sample_measurements(4)
held = types.SimpleNamespace(circuit=build())
if {materialized}:
    held.circuit.operations
held.program = Blocking(held.circuit)
thread = threading.Thread(target=held.program.simulate, kwargs={{"show_gate": True}})
thread.start()
assert entered.wait(60)


def check():
    held.circuit.add_gate("X", 0)
    held.program.simulate()
    Program(held.circuit).sample_measurements(4)
    assert [op.gate_name for op in held.circuit.operations] == ["H", "CNOT", "M", "M", "X"]
""" + _FORK_THEN_CHECK)


@pytest.mark.skipif(not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
                    reason="requires os.fork and os.register_at_fork")
def test_fork_while_another_thread_makes_the_operations_list(tmp_path):
    # The store is closed but its list not made yet: the child makes the list when it reads it.
    _fork_script_passes(tmp_path, """
import os
import signal
import threading
import types
import warnings
from sdim import Circuit
import sdim.circuit as module

entered, release, blocking = threading.Event(), threading.Event(), [True]
held = types.SimpleNamespace(circuit=Circuit(2, 2))
held.circuit.add_gate("H", 0)
held.circuit.add_gate("CNOT", 0, 1)
held.circuit.add_gate("M", [0, 1])
make = module._block_instructions


def slow(blocks):
    if blocking[0]:
        entered.set()
        release.wait()
    return make(blocks)


module._block_instructions = slow
thread = threading.Thread(target=lambda: held.circuit.operations)
thread.start()
assert entered.wait(60)


def check():
    held.circuit.add_gate("X", 1)
    assert [op.gate_name for op in held.circuit.operations] == ["H", "CNOT", "M", "M", "X"]
""" + _FORK_THEN_CHECK)


@pytest.mark.skipif(not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
                    reason="requires os.fork and os.register_at_fork")
@pytest.mark.parametrize("kind", ["circuit", "program"])
def test_fork_while_another_thread_holds_a_lock_of_a_module_global(tmp_path, kind):
    _fork_script_passes(tmp_path, f"""
import os
import signal
import threading
import warnings
from sdim import Circuit, Program
import sdim.circuit as module

warm = Circuit(1, 2)
warm.add_gate("H", 0)
Program(warm).simulate()        # the child's simulate, first on another circuit
circuit = Circuit(1, 2)
circuit.operations
program = Program(circuit)
if hasattr(module, "_no_append_known"):
    module._append_known = module._no_append_known
lock = circuit._run_lock if "{kind}" == "circuit" else program._lock
entered, release, blocking = threading.Event(), threading.Event(), [True]


def hold():
    with lock:
        entered.set()
        release.wait()


thread = threading.Thread(target=hold)
thread.start()
assert entered.wait(60)


def check():
    circuit.add_gate("H", 0)
    program.simulate()
""" + _FORK_THEN_CHECK)


@pytest.mark.skipif(not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
                    reason="requires os.fork and os.register_at_fork")
def test_fork_while_another_thread_runs_a_pending_reference_shot(tmp_path):
    # The thread has taken the program's pending reference shot and not set its results yet: in the
    # child the program is as between calls, and gives the seeded results of a fresh one.
    _fork_script_passes(tmp_path, """
import contextlib
import copy
import os
import random
import signal
import threading
import warnings
import numpy as np
from sdim import Circuit, Program
import sdim.program as module

entered, release, blocking = threading.Event(), threading.Event(), [False]


def build():
    circuit = Circuit(3, 3)
    for q in range(3):
        circuit.add_gate("H", q)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.2)
    circuit.add_gate("M", [0, 1, 2])
    return circuit


Program(build()).simulate()     # the child's simulate, first on another circuit
circuit = build()
program = Program(circuit)
for _ in range(5):      # a later call keeps a frame cache and leaves its reference shot pending
    program.sample_measurements(10)
    if program.__dict__["_pending_reference"] is not None:
        break
assert program.__dict__["_pending_reference"] is not None
draws = module.private_draws


@contextlib.contextmanager
def slow(rng):
    if blocking[0]:
        entered.set()
        release.wait()
    with draws(rng):
        yield


module.private_draws = slow
blocking[0] = True
thread = threading.Thread(target=lambda: program.measurement_results)
thread.start()
assert entered.wait(60)


def check():
    fresh = Program(copy.deepcopy(circuit))
    for seed in (1, 2):
        random.seed(seed)
        np.random.seed(seed)
        ours = program.sample_measurements(20)
        random.seed(seed)
        np.random.seed(seed)
        assert np.array_equal(ours, fresh.sample_measurements(20))
    program.simulate()
    assert len(program.measurement_results) == 3
""" + _FORK_THEN_CHECK)

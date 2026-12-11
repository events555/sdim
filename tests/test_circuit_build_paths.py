"""
Circuit building: the circuits of the benchmark comparison, and the cache of checked calls.

Every memory circuit of benchmarks/compare/circuits.py is built twice: by the comparison's sdim
adapter, whose add_gates and add_gate calls are recorded and made into instructions when the
operations are read, and one instruction at a time by CircuitInstruction's constructor, the way
add_gate made them before it recorded calls.  The two must agree operation by operation, in
their pickles and in their text.
"""

import os
import pickle
import sys

import pytest

from sdim import Circuit
from sdim.circuit import CircuitInstruction
from sdim.pauli_channel import _reuse_or_canonical

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(os.path.dirname(HERE), "benchmarks", "compare")
if not os.path.isdir(COMPARE):
    pytest.skip("benchmarks/compare is not in this checkout", allow_module_level=True)
sys.path.insert(0, os.path.join(COMPARE, "adapters"))
sys.path.insert(0, COMPARE)
try:
    from circuits import FAMILIES, NOISE_MODELS, Spec, build, record_expression
    from sdim_adapter import to_sdim
finally:
    del sys.path[:2]

LARGE = (65537, 1000003, 2147483629)


def _reference(ir):
    """
    The circuit of the IR made one instruction at a time with CircuitInstruction's constructor.

    One gate name and one params dict per IR operation, shared by that operation's instructions,
    as one add_gate call shares them.  The params are written out here as add_gate stores them.
    """
    d = ir.d
    circuit = Circuit(ir.num_qudits, d)
    gate_data = circuit.gate_data
    names = {"R": "RESET", "M": "M", "H": "H", "H_INV": "H_INV", "CX": "CNOT", "CX_INV": "CNOT_INV",
             "DEP1": "N1", "XERR": "N1", "PAULI1": "N1", "DEP2": "N2", "TICK": "TICK",
             "DETECTOR": "DETECTOR", "OBSERVABLE": "LOGICAL_OBSERVABLE"}
    ops, records = [], 0
    for op in ir.ops:
        name = names[op.name].upper()
        t = list(op.targets)
        pairs = [(q, None) for q in t]
        if op.name in ("CX", "CX_INV", "DEP2"):
            pairs = list(zip(t[0::2], t[1::2]))
        if op.name == "DEP1":
            params = {"noise_channel": "d", "prob": op.args[0]}
        elif op.name == "XERR":
            params = {"noise_channel": "f", "prob": op.args[0]}
        elif op.name == "PAULI1":
            probs = {k: v for k, v in zip(("X*", "X*Z*", "Z*"), op.args) if v}
            params = {"pauli_probs": _reuse_or_canonical(probs, d, 1, "N1 pauli_probs")}
        elif op.name == "DEP2":
            params = {"prob": op.args[0]}
        elif op.name in ("DETECTOR", "OBSERVABLE"):
            params = {"expr": record_expression(op.terms, records, d)}
            pairs = [(None, None)]
        elif op.name == "TICK":
            params = {}
            pairs = [(None, None)]
        else:
            params = {}
        if op.name == "M":
            records += len(t)
        ops += [CircuitInstruction(gate_data, name, c, q, params=params) for c, q in pairs]
    circuit.operations = ops
    return circuit


SPECS = [(family, rotated, noise, fresh)
         for family in FAMILIES for rotated in ((True,) if family == "repetition" else (True, False))
         for noise in NOISE_MODELS for fresh in (False, True)]


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
@pytest.mark.parametrize("family, rotated, noise, fresh", SPECS)
def test_comparison_circuits_equal_the_constructor_s(q, family, rotated, noise, fresh):
    for distance in (2, 3):
        ir = build(Spec(family, distance, d=q, rotated=rotated, noise=noise, p=0.001,
                        fresh_ancillas=fresh))
        got = to_sdim(ir)
        assert "_pending" in vars(got)
        want = _reference(ir)
        # The pickle of the recorded circuit is taken first, before anything reads the operations.
        assert pickle.dumps(got) == pickle.dumps(want)
        assert len(got.operations) == len(want.operations) > 0
        for a, b in zip(got.operations, want.operations):
            assert list(vars(a).items()) == list(vars(b).items())
            assert type(a.qudit_index) is type(b.qudit_index)
            assert type(a.target_index) is type(b.target_index)
        assert str(got) == str(want)
        assert got == want


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_a_larger_comparison_circuit_equals_the_constructor_s(q):
    ir = build(Spec("surface", 7, d=q, noise="biased", p=0.001))
    got, want = to_sdim(ir), _reference(ir)
    assert pickle.dumps(got) == pickle.dumps(want)
    assert str(got) == str(want)


def _params(circuit):
    return [list(op.params.items()) for op in circuit.operations]


def _types(circuit):
    return [[type(v) for v in op.params.values()] for op in circuit.operations]


def test_equal_parameters_reuse_the_check_and_keep_their_own_values():
    c = Circuit(4, 3)
    c.add_gates("N1", [0, 1], prob=1)
    c.add_gates("N1", [2], prob=True)
    c.add_gates("N1", [3], prob=1.0)
    assert _params(c) == [[("prob", 1), ("noise_channel", "d")]] * 4
    assert _types(c) == [[int, str]] * 2 + [[bool, str], [float, str]]
    assert len(vars(c)["_checked"]["N1", True, False][5]) == 1


def test_the_older_channel_name_is_renamed_on_every_call():
    c = Circuit(2, 3)
    for _ in range(3):
        c.add_gate("N1", 0, channel="f", prob=0.25)
    fresh = Circuit(2, 3)
    fresh.add_gate("N1", 0, channel="f", prob=0.25)
    assert _params(c) == _params(fresh) * 3 == [[("prob", 0.25), ("noise_channel", "f")]] * 3


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_refused_parameters_are_refused_every_time(q):
    c = Circuit(4, q)
    c.add_gate("N1", 0, prob=0.5)
    for _ in range(2):
        with pytest.raises(ValueError, match="between 0 and 1"):
            c.add_gate("N1", 0, prob=1.5)
        with pytest.raises(ValueError, match="noise_channel"):
            c.add_gate("N1", 0, prob=0.5, noise_channel="x")
        with pytest.raises(ValueError, match="does not take"):
            c.add_gate("N1", 0, prob=0.5, probability=0.1)
    assert len(c.operations) == 1


def test_mul_is_checked_again_at_a_new_dimension():
    c = Circuit(2, 5)
    c.add_gate("MUL", 0, a=3)
    c.add_gate("MUL", 0, a=3)
    c.dimension = 3
    with pytest.raises(ValueError, match="coprime"):
        c.add_gate("MUL", 0, a=3)


def test_unhashable_parameters_are_checked_every_time():
    c = Circuit(4, 2)
    dist = [0.0] * 16
    dist[0], dist[5] = 0.75, 0.25
    c.add_gate("N2", 0, 1, prob_dist=dist)
    with pytest.raises(ValueError):
        c.add_gate("N2", 0, 1, prob_dist=dist[:8])
    c.add_gate("N1", 0, pauli_probs={"X": 0.25})
    with pytest.raises(ValueError):
        c.add_gate("N1", 0, pauli_probs={"X": 1.25})
    c.add_gate("N1", 0, pauli_probs=None, prob=0.5)
    c.add_gate("N1", 0, pauli_probs=None, prob=0.5)
    assert [list(op.params) for op in c.operations[-2:]] == [["prob", "noise_channel"]] * 2


def test_the_cache_is_not_pickled():
    c = Circuit(2, 3)
    c.add_gate("N1", 0, prob=0.5)
    c.add_gate("H", 1)
    assert "_checked" in vars(c)
    copied = pickle.loads(pickle.dumps(c))
    assert "_checked" not in vars(copied) and copied == c
    fresh = Circuit(2, 3, list(c.operations), c.gate_data)
    assert pickle.dumps(c) == pickle.dumps(fresh)


def test_add_gate_reads_a_numpy_array_as_add_gates_does():
    np = pytest.importorskip("numpy")
    for qudits in (np.arange(4), np.array([3, 1], dtype=np.uint8), np.array([2**40], dtype=np.uint64)):
        one, bulk = Circuit(8, 3), Circuit(8, 3)
        one.add_gate("M", qudits)
        bulk.add_gates("M", qudits)
        assert [op.qudit_index for op in one.operations] == [int(q) for q in qudits]
        assert all(type(op.qudit_index) is int for op in one.operations)
        assert pickle.dumps(one) == pickle.dumps(bulk)


def test_add_gates_is_add_gate_under_its_own_name():
    assert Circuit.add_gates.__name__ == "add_gates"
    assert Circuit.add_gates.__qualname__ == "Circuit.add_gates"
    assert Circuit.add_gates.__code__.co_name == "add_gates"
    assert "bulk form" in Circuit.add_gates.__doc__
    assert Circuit.add_gates.__code__.co_code == Circuit.add_gate.__code__.co_code


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_the_default_gate_table_equals_the_one_built_gate_by_gate(monkeypatch, q):
    import sdim.gatedata as gatedata
    copied = gatedata.GateData(q)
    monkeypatch.setattr(gatedata, "_DEFAULT_GATES", [])
    built = gatedata.GateData(q)
    assert pickle.dumps(copied) == pickle.dumps(built) and copied == built
    assert list(vars(copied).items()) == list(vars(built).items())
    for a, b in zip(copied.gateMap.values(), built.gateMap.values()):
        assert list(vars(a).items()) == list(vars(b).items())
    # Each table has its own gates and defaults, which a caller may change.
    other = gatedata.GateData(q)
    assert other.gateMap["N1"] is not copied.gateMap["N1"]
    assert other.gateMap["N1"].defaults is not copied.gateMap["N1"].defaults
    other.gateMap["N1"].defaults["prob"] = 0.5
    assert gatedata.GateData(q).gateMap["N1"].defaults["prob"] == 0.01

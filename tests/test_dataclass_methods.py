"""
Gate, GateData, CircuitInstruction, Circuit and sdim.program's DetectorResults, NoiseModel,
_FrameRun, _FramePlan and SimulationOptions write out the methods that @dataclass made for them
(see sdim.gatedata._dataclass_repr): the same fields, signatures, reprs, comparisons and hash as a
class that @dataclass makes them for, on this Python.
"""

import dataclasses
import inspect
from typing import Optional

import pytest

from sdim.circuit import Circuit, CircuitInstruction
from sdim.gatedata import Gate, GateData
from sdim.program import DetectorResults, NoiseModel, SimulationOptions, _FramePlan, _FrameRun

PROGRAM_CLASSES = [DetectorResults, NoiseModel, _FrameRun, _FramePlan, SimulationOptions]


def _reference(cls):
    """A plain @dataclass with the fields of cls (names, types and defaults), named like it."""
    namespace = {"__annotations__": {}, "__qualname__": cls.__qualname__, "__module__": cls.__module__}
    for field in dataclasses.fields(cls):
        namespace["__annotations__"][field.name] = field.type
        if field.default is not dataclasses.MISSING:
            namespace[field.name] = field.default
    return dataclasses.dataclass(type(cls.__name__, (), namespace))


def _copy_fields(obj, cls):
    """An instance of cls (made without __init__) with the fields of obj."""
    other = object.__new__(cls)
    for field in dataclasses.fields(obj):
        object.__setattr__(other, field.name, getattr(obj, field.name))
    return other


@pytest.mark.parametrize("cls", [Gate, GateData, CircuitInstruction, Circuit] + PROGRAM_CLASSES)
def test_the_classes_are_dataclasses_with_the_made_signature_and_hash(cls):
    reference = _reference(cls)
    assert dataclasses.is_dataclass(cls)
    assert [(f.name, f.type, f.default) for f in dataclasses.fields(cls)] == \
        [(f.name, f.type, f.default) for f in dataclasses.fields(reference)]
    assert cls.__match_args__ == reference.__match_args__
    assert cls.__hash__ is None
    if cls is not GateData:      # GateData has its own __init__
        assert inspect.signature(cls.__init__) == inspect.signature(reference.__init__)
        assert cls.__init__.__annotations__ == reference.__init__.__annotations__
        assert cls.__init__.__qualname__ == f"{cls.__qualname__}.__init__"
    assert cls.__repr__.__qualname__ == f"{cls.__qualname__}.__repr__"
    assert cls.__eq__.__qualname__ == f"{cls.__qualname__}.__eq__"


def _samples():
    data = GateData(3)
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.25)
    circuit.add_gate("M", [0, 1])
    other = Circuit(2, 3)
    other.add_gate("H", 1)
    gates = [Gate("X", 1, 1), Gate("N1", 1, 17, {"prob": 0.0}), Gate("X", 1, 2), Gate("Y", 2, 1, None)]
    instructions = [CircuitInstruction(data, "H", 0), CircuitInstruction(data, "CNOT", 0, 1),
                    CircuitInstruction(data, "N1", 1, params={"prob": float("nan")}),
                    CircuitInstruction(data, "H", 1)]
    return [gates, [data, GateData(3), GateData(5)], instructions, [circuit, other, Circuit(2, 3), Circuit(3)]]


def test_reprs_and_comparisons_are_those_of_made_dataclasses():
    for group in _samples():
        cls = type(group[0])
        reference = _reference(cls)
        for a in group:
            ra = _copy_fields(a, reference)
            assert repr(a) == repr(ra)
            assert (a == 3) == (ra == 3) and (a != "x") == (ra != "x")
            for b in group:
                rb = _copy_fields(b, reference)
                assert (a == b) == (ra == rb), (a, b)
                assert (a != b) == (ra != rb), (a, b)
            assert a.__eq__(object()) is NotImplemented


def test_a_recursive_repr_shows_dots():
    gate = Gate("X", 1, 1)
    gate.defaults = {"self": gate}
    reference = _copy_fields(gate, _reference(Gate))
    reference.defaults = {"self": reference}
    assert repr(gate) == repr(reference) == "Gate(name='X', arg_count=1, gate_id=1, defaults={'self': ...})"


def test_replace_and_asdict_work_as_before():
    gate = Gate("X", 1, 1, {"a": 1})
    assert dataclasses.replace(gate, gate_id=4) == Gate("X", 1, 4, {"a": 1})
    assert dataclasses.asdict(gate) == {"name": "X", "arg_count": 1, "gate_id": 1, "defaults": {"a": 1}}
    instruction = CircuitInstruction(GateData(2), "CNOT", 0, 1)
    assert dataclasses.replace(instruction, target_index=2).target_index == 2
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    copy = dataclasses.replace(circuit, num_qudits=3)
    assert copy.num_qudits == 3 and copy.dimension == 3 and len(copy.operations) == 1


@pytest.mark.parametrize("cls", PROGRAM_CLASSES)
def test_program_classes_repr_and_compare_as_made_dataclasses(cls):
    reference = _reference(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    values = [list(range(len(names))), [str(i) for i in range(len(names))], [None] * len(names),
              list(range(len(names) - 1)) + [7]]
    objects = [cls(*v) for v in values]
    references = [reference(*v) for v in values]
    for a, ra in zip(objects, references):
        assert repr(a) == repr(ra)
        for b, rb in zip(objects, references):
            assert (a == b) == (ra == rb) and (a != b) == (rb != ra)
        assert a.__eq__(object()) is NotImplemented
    if cls is SimulationOptions:
        assert repr(SimulationOptions()) == repr(reference())

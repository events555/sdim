"""
The cached validation of `Program.simulate` and `sample_measurements(method="tableau")` on a circuit
whose operations are still in its store: the record-reference check is kept between calls while no
detector's params dict has changed (a dict watcher counts the changes, Python 3.12 and later).

Every kind of change to a detector's params dict between calls, an append, and a circuit whose
operations list was made and then changed, give what the uncached check gives: the same results
under the same seed, or the same error.
"""

import random

import numpy as np
import pytest

from sdim import Program, _backend
from sdim.circuit import Circuit, operations_of


def _circuit():
    c = Circuit(5, 2)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    for r in range(3):
        c.add_gate("CNOT", 0, 3)
        c.add_gate("CNOT", 1, 3)
        c.add_gate("CNOT", 1, 4)
        c.add_gate("CNOT", 2, 4)
        c.add_gate("M", [3, 4])
        c.add_gate("DETECTOR", expr="rec[-2]" if r == 0 else "rec[-2] - rec[-4]")
        c.add_gate("DETECTOR", expr="rec[-1]" if r == 0 else "rec[-1] - rec[-3]")
        c.add_gate("RESET", [3, 4])
    c.add_gate("M", [0, 1, 2])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _is_store(circuit) -> bool:
    return type(operations_of(circuit)).__name__ == "_OperationStore"


def _detector_params(circuit):
    """
    The params dicts of the DETECTOR blocks, as the store holds them (without making the list), or
    of the DETECTOR instructions where the operations are a list already (without the extension).
    """
    if _is_store(circuit):
        return [block[4] for block in operations_of(circuit).blocks if block[2] == 19]
    return [op.params for op in circuit.operations if op.gate_id == 19]


def _run(circuit, form):
    random.seed(7)
    np.random.seed(7)
    try:
        if form == "simulate":
            return "ok", [(r.qudit_index, r.deterministic, r.measurement_value)
                          for r in Program(circuit).simulate(shots=1)]
        return "ok", Program(circuit).sample_measurements(1, method="tableau").tolist()
    except Exception as error:
        return type(error), str(error)


def _uncached(circuit, form):
    """What the call gives with the store's kept checks dropped, so it validates from scratch."""
    if _is_store(circuit):
        for key in ("record_excess", "detector_events"):
            operations_of(circuit)._derived.pop(key, None)
    return _run(circuit, form)


def _watching():
    native = _backend._native()
    return native is not None and native.params_event_count() is not None


_CHANGES = {
    "out of range": lambda d: d.__setitem__("expr", "rec[-999]"),
    "another valid expression": lambda d: d.__setitem__("expr", "rec[-1] + rec[-2]"),
    "same text, new object": lambda d: d.__setitem__("expr", "".join(["rec[-", "2]"])),
    "deleted": lambda d: d.pop("expr"),
    "cleared": lambda d: d.clear(),
    "updated": lambda d: d.update(expr="rec[-50]"),
    "not a str": lambda d: d.__setitem__("expr", 5),
    "setdefault on a new key": lambda d: d.setdefault("label", "x"),
}


@pytest.mark.parametrize("form", ["simulate", "array"])
@pytest.mark.parametrize("change", sorted(_CHANGES))
def test_a_changed_params_dict_is_seen(change, form):
    circuit = _circuit()
    first = _run(circuit, form)
    assert first[0] == "ok"
    assert _run(circuit, form) == first   # the kept check
    params = _detector_params(circuit)[3]
    original = dict(params)
    _CHANGES[change](params)
    got = _run(circuit, form)
    assert got == _uncached(circuit, form)
    assert _run(circuit, form) == got     # and again, from whatever the change left kept
    if change in ("out of range", "updated"):
        assert got[0] is ValueError
    params.clear()
    params.update(original)
    assert _run(circuit, form) == first
    assert _run(circuit, form) == first


def test_a_change_between_two_programs_on_one_circuit():
    circuit = _circuit()
    program = Program(circuit)
    program.simulate(shots=1)
    _detector_params(circuit)[0]["expr"] = "rec[-3]"   # no measurement before it
    with pytest.raises(ValueError):
        program.simulate(shots=1)
    _detector_params(circuit)[0]["expr"] = "rec[-2]"
    program.simulate(shots=1)


def test_a_change_through_an_instruction_of_the_store():
    circuit = _circuit()
    if not _is_store(circuit):
        pytest.skip("the operations are a list here")
    _run(circuit, "simulate")
    store = operations_of(circuit)
    position = next(i for i in range(len(store)) if store[i].gate_id == 19)
    store[position].params["expr"] = "rec[-77]"
    assert _run(circuit, "simulate")[0] is ValueError


def test_an_append_is_seen():
    circuit = _circuit()
    _run(circuit, "simulate")
    circuit.add_gate("DETECTOR", expr="rec[-40]")
    got = _run(circuit, "simulate")
    assert got[0] is ValueError and got == _uncached(circuit, "simulate")
    other = _circuit()
    _run(other, "simulate")
    other.add_gate("M", 3)
    other.add_gate("DETECTOR", expr="rec[-1]")
    assert _run(other, "simulate") == _uncached(other, "simulate") and _run(other, "simulate")[0] == "ok"


def test_a_made_list_is_checked_every_call():
    circuit = _circuit()
    _run(circuit, "simulate")
    detectors = [op for op in circuit.operations if op.gate_id == 19]   # makes the list
    detectors[2].params["expr"] = "rec[-30]"
    assert _run(circuit, "simulate")[0] is ValueError
    detectors[2].params["expr"] = "rec[-2]"
    assert _run(circuit, "simulate")[0] == "ok"


def test_the_kept_check_is_used():
    if not _watching():
        pytest.skip("no dict watcher here (Python 3.11 or no extension)")
    circuit = _circuit()
    _run(circuit, "simulate")
    _run(circuit, "simulate")
    assert _is_store(circuit) and operations_of(circuit)._derived.get("detector_events") is not None

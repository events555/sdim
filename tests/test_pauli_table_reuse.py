"""
A pauli_probs table that sdim stored is accepted again without the check that is linear in its
entries (sdim.pauli_channel._VALIDATED), and every other table is still checked.
"""
import itertools
import random

import numpy as np
import pytest

import sdim.pauli_channel as pauli_channel
from sdim.circuit import Circuit
from sdim.circuit_io import read_circuit, write_circuit
from sdim.dem import DetectorErrorModel
from sdim.pauli_channel import _reuse_or_canonical, canonical_pauli_probs
from sdim.program import Program


def _full_table(d):
    return {key: 1e-4 for key in itertools.product(range(d), repeat=4) if any(key)}


def _stored(d=5):
    circuit = Circuit(2, d)
    circuit.add_gate("N2", 0, 1, pauli_probs=_full_table(d))
    return circuit, circuit.operations[-1].params["pauli_probs"]


def _count_checks(monkeypatch):
    calls = []
    original = pauli_channel._is_stored_form

    def counting(*args):
        calls.append(args[0])
        return original(*args)
    monkeypatch.setattr(pauli_channel, "_is_stored_form", counting)
    return calls


def test_stored_table_takes_the_fast_path(monkeypatch):
    circuit, stored = _stored()
    assert len(stored) == 624
    calls = _count_checks(monkeypatch)
    circuit.add_gate("N2", 0, 1, pauli_probs=stored)
    circuit.add_gates("N2", [0, 1], [1, 0], pauli_probs=stored)
    assert calls == []
    for op in circuit.operations[1:]:
        assert op.params["pauli_probs"] is stored
        assert op.params == circuit.operations[0].params


def test_equal_dict_and_mutated_copy_are_checked(monkeypatch):
    circuit, stored = _stored()
    calls = _count_checks(monkeypatch)
    equal = dict(stored)
    circuit.add_gate("N2", 0, 1, pauli_probs=equal)
    assert len(calls) == 1 and calls[0] is equal
    assert circuit.operations[-1].params["pauli_probs"] is equal
    mutated = dict(stored)
    mutated[(0, 0, 0, 1)] = 2.0
    with pytest.raises(ValueError, match="not be|sums to|between|probability"):
        circuit.add_gate("N2", 0, 1, pauli_probs=mutated)


def test_errors_unchanged_for_tables_sdim_did_not_produce():
    circuit = Circuit(2, 5)
    with pytest.raises(ValueError, match="N1 pauli_probs sums to"):
        circuit.add_gate("N1", 0, pauli_probs={"X": 0.6, "Z": 0.6})
    with pytest.raises(ValueError, match="N2 pauli_probs must be a mapping"):
        circuit.add_gate("N2", 0, 1, pauli_probs=[0.1])
    # A table stored for d = 5 and N2 is checked again for another d or arity.
    _, stored = _stored(5)
    with pytest.raises(ValueError):
        Circuit(2, 3).add_gate("N2", 0, 1, pauli_probs=stored)
    with pytest.raises(ValueError):
        Circuit(2, 5).add_gate("N1", 0, pauli_probs=stored)


def test_documented_behaviour_of_a_table_changed_in_place(monkeypatch):
    _, stored = _stored()
    calls = _count_checks(monkeypatch)
    # Same length: still trusted, returned unchecked.
    key = next(iter(stored))
    stored[key] = 2.0
    circuit = Circuit(2, 5)
    circuit.add_gate("N2", 0, 1, pauli_probs=stored)
    assert circuit.operations[-1].params["pauli_probs"] is stored
    assert calls == []
    # canonical_pauli_probs, which sdim.dem uses, still checks it and refuses it.
    with pytest.raises(ValueError, match="sums to"):
        canonical_pauli_probs(stored, 5, 2)
    with pytest.raises(ValueError, match="sums to"):
        DetectorErrorModel.from_circuit(circuit)
    # Different length: add_gate checks it again, and refuses it.
    calls.clear()
    del stored[(4, 4, 4, 4)]
    with pytest.raises(ValueError, match="N2 pauli_probs sums to"):
        circuit.add_gate("N2", 0, 1, pauli_probs=stored)
    assert len(calls) == 1


def test_registry_is_bounded_and_rechecks_evicted_tables(monkeypatch):
    first = canonical_pauli_probs({"X": 0.1}, 3, 1)
    for i in range(2 * pauli_channel._VALIDATED_SIZE):
        canonical_pauli_probs({"Z": 0.001 * (i + 1)}, 3, 1)
    assert len(pauli_channel._VALIDATED) <= pauli_channel._VALIDATED_SIZE
    assert id(first) not in pauli_channel._VALIDATED
    calls = _count_checks(monkeypatch)
    assert _reuse_or_canonical(first, 3, 1, "pauli_probs") is first
    assert len(calls) == 1


def _noisy_circuit(table):
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N2", 0, 1, pauli_probs=table)
    circuit.add_gate("N1", 0, pauli_probs={"X": 0.05, "Z2": 0.03})
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", [0])
    circuit.add_gate("DETECTOR", [1])
    return circuit


def test_dem_samples_and_text_unchanged():
    table = {"X,X": 0.04, "Z,I": 0.02, "X2Z,Z": 0.03}
    fresh = _noisy_circuit(table)
    stored = fresh.operations[2].params["pauli_probs"]
    reused = _noisy_circuit(stored)
    # A hand-built equal dict, which goes through the full check.
    rebuilt = _noisy_circuit(dict(stored))
    assert write_circuit(fresh) == write_circuit(reused) == write_circuit(rebuilt)
    assert write_circuit(read_circuit(write_circuit(reused))) == write_circuit(reused)
    dems = [DetectorErrorModel.from_circuit(c) for c in (fresh, reused, rebuilt)]
    assert dems[0] == dems[1] == dems[2]
    samples = []
    for c in (fresh, reused, rebuilt):
        random.seed(7)
        np.random.seed(7)
        samples.append(repr(Program(c).simulate(shots=50)))
    assert samples[0] == samples[1] == samples[2]


def test_registry_is_bounded_in_entries():
    big = [canonical_pauli_probs({key: 1e-6 for key in itertools.product(range(7), repeat=4) if any(key)}, 7, 2)
           for _ in range(40)]
    entries = sum(entry[3] for entry in pauli_channel._VALIDATED.values())
    newest = len(big[-1])
    assert entries <= pauli_channel._VALIDATED_ENTRIES + newest
    assert sum(1 for table in big if id(table) in pauli_channel._VALIDATED) < 40
    assert id(big[-1]) in pauli_channel._VALIDATED
    # A single table above the bound is still listed while it is the newest.
    huge = {key: 1e-9 for key in itertools.product(range(17), repeat=4) if any(key)}
    assert len(huge) > pauli_channel._VALIDATED_ENTRIES
    assert canonical_pauli_probs(huge, 17, 2) is huge
    assert list(pauli_channel._VALIDATED) == [id(huge)]
    assert _reuse_or_canonical(huge, 17, 2, "pauli_probs") is huge

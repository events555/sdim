"""
Tests of the bit-packed tableau loop (`sdim.tableau.tableau_bits`), which `TableauRunner` runs at
d = 2 without noise: on random circuits and surface code memory circuits it must give the outcomes,
the draws from `random`, the final tableau and the X counts of the int64 compiled loop.
"""

import copy
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.tableau import tableau_runner
from sdim.tableau.tableau_optimized import JIT_ENABLED
from sdim.tableau.tableau_runner import TableauRunner, _count_x_kernel

from .test_tableau_runner import build_circuit, memory_circuit

pytestmark = pytest.mark.skipif(not JIT_ENABLED, reason="the compiled loop needs numba's JIT")

ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")


def _run(circuit, bits: bool, seed: int, monkeypatch):
    """One shot of the compiled loop on a copy of the circuit's initial tableau: (records, tableau, xcount, state)."""
    program = Program(circuit)
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions, False, 1)
    assert runner is not None
    tableau = copy.deepcopy(program.initial_tableau)
    monkeypatch.setattr(tableau_runner, "_BIT_ROWS", bits)
    random.seed(seed)
    records = [(r.qudit_index, r.deterministic, r.measurement_value)
               for _, r in runner.run(tableau, program.apply_gate, False)]
    return records, tableau, runner._last_xcount.copy(), random.getstate()


def _assert_same(circuit, seed, monkeypatch):
    a = _run(circuit, False, seed, monkeypatch)
    b = _run(circuit, True, seed, monkeypatch)
    assert a[0] == b[0]
    assert a[3] == b[3]
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(a[1], name), getattr(b[1], name), err_msg=name)
    fresh = np.zeros(b[1].num_qudits, dtype=np.int64)
    _count_x_kernel(b[1].x_block, fresh)
    assert b[2].tolist() == fresh.tolist()


@pytest.mark.parametrize("n", [2, 3, 7, 63, 64, 65, 130])
def test_random_circuits(n, monkeypatch):
    for seed in range(12):
        _assert_same(build_circuit(2, n, 100 + (10 * n) % 300, 7000 + 31 * n + seed, noise=False), seed, monkeypatch)


def test_measurement_heavy_circuits(monkeypatch):
    """Many random and deterministic measurements, M_X and RESET, with CZ and SWAP between them."""
    for seed in range(30):
        rng = random.Random(seed)
        n = rng.choice([4, 9, 70])
        c = Circuit(n, 2)
        for _ in range(300):
            r = rng.random()
            a, b = rng.sample(range(n), 2)
            if r < 0.25:
                c.add_gate(rng.choice(["CNOT", "CZ", "SWAP", "CNOT_INV", "CZ_INV"]), a, b)
            elif r < 0.55:
                c.add_gate(rng.choice(["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV"]), a)
            else:
                c.add_gate(rng.choice(["M", "M_X", "RESET"]), a)
        _assert_same(c, seed, monkeypatch)


@pytest.mark.parametrize("data, rounds", [(4, 6), (5, 5), (9, 4)])
def test_memory_circuits(data, rounds, monkeypatch):
    circuit = memory_circuit(2, data, rounds)
    circuit.operations = [op for op in circuit.operations if op.gate_id not in (17, 18)]
    _assert_same(circuit, 1, monkeypatch)

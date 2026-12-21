"""
The frame setup reads the pauli_probs tables of a circuit held as a store natively, through
sdim.program._TableRows (see _store_build_ir): the noise model is the one the Python build makes,
and a table that pauli_table_sampler refuses is refused, even after a table of equal keys by ==
was read in an earlier build.
"""

import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import program as P
from sdim._backend import native_available

pytestmark = pytest.mark.skipif(not native_available(), reason="the native store build needs sdim._native")

_FIELDS = ("kind", "mode", "log_q", "cdf_offset", "cdf_data", "table_offset", "table_size", "table_cdf",
           "table_exponents")


def _circuit(q, tables, n2):
    c = Circuit(2, q)
    for r in range(3):
        for table in tables:
            c.add_gates("N1", [0, 1], prob=0.01)
            c.add_gates("N1", [0, 1], pauli_probs=dict(table))
        c.add_gates("N2", [0], [1], pauli_probs={"X,X": 0.01, "Z,I": 0.02} if r and n2 else {})
        c.add_gates("M", [0, 1])
    return c


def _models(make):
    native = P._store_build_ir(make(), 2, make().dimension, True, 1)
    assert native is not None
    listed = make()
    listed.operations           # its instructions made: the Python build reads them
    python = P._program_ir._build_ir([listed], 1, sample_noise=False)
    return native[3], python[3]


@pytest.mark.parametrize("n2", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("tables", [
    [{}],
    [{"X": 0.0}],
    [{}, {"Z": 0.0, "X": 0.0}],
    [{"X*": 0.01, "X*Z*": 0.001, "Z*": 0.1}],
    [{"X": 0.01, "Z": 0.02}, {}, {"X*": 0.03}],
])
def test_native_and_python_builds_make_the_same_noise_model(q, tables, n2):
    # Without n2 the tables of the first three cases are all empty: their gates still point at
    # table offset 0, as in the Python build.
    native, python = _models(lambda: _circuit(q, tables, n2))
    for name in _FIELDS:
        a, b = np.asarray(getattr(native, name)), np.asarray(getattr(python, name))
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), name


def test_a_table_changed_in_place_to_a_key_of_bools_is_refused_after_a_cached_build():
    c = Circuit(1, 2)
    table = {(1, 0): 0.1}
    for _ in range(70):         # enough gates for the fused native setup
        c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    random.seed(1)
    np.random.seed(1)
    Program(c).sample_measurements(100)
    # (True, 0) == (1, 0), but pauli_table_sampler refuses a key that holds a bool.
    table.clear()
    table[(True, 0)] = 0.1
    with pytest.raises(ValueError, match="holds True"):
        Program(c).sample_measurements(100)


def test_equal_tables_do_not_elide_callback_results_or_errors():
    c = Circuit(2, 3)
    for i in range(3):
        c.add_gate("N1", i % 2, pauli_probs={(1, 0): 0.125})
        c.add_gate("H", i % 2)

    offsets = iter(range(3))

    def table_row(table, num_qudits):
        return P._NOISE_PAULI_TABLE, 2, -0.5, next(offsets), 1

    result = P._store_ir(c, 2, 3, table_row)
    assert result is not None
    np.testing.assert_array_equal(result[7], [0, 1, 2])
    offsets = iter([0])
    with pytest.raises(StopIteration):
        P._store_ir(c, 2, 3, table_row)


def test_fused_setup_propagates_a_replaced_table_callback_error(monkeypatch):
    c = Circuit(2, 3)
    for i in range(70):
        c.add_gate("N1", i % 2, pauli_probs={(1, 0): 0.125})
        c.add_gate("H", i % 2)
    c.add_gate("M", [0, 1])
    original = P._TableRows.__call__
    calls = 0

    def table_row(self, table, num_qudits):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second table")
        return original(self, table, num_qudits)

    monkeypatch.setattr(P._TableRows, "__call__", table_row)
    with pytest.raises(RuntimeError, match="second table"):
        Program(c)._fused_reference(1)

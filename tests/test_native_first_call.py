"""
The first-call shortcuts against what they replace: sdim._native's store_block_arrays against the
Python loop of _OperationStore.block_arrays, the store's heads_at against instructions_at, the
copies of ExtendedTableau against those made through __reduce_ex__, and frame samplers that take
the states of `random` only when they keep a cache, on random circuits at q = 2, 3, 5, 7, 65537
and 2147483629.
"""

import copy
import copyreg
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _backend
from sdim.program import _open_store
from sdim.tableau.tableau_prime import ExtendedTableau

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
ONE = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def _random_circuit(q, seed, length=120):
    rng = random.Random(seed)
    n = rng.randint(2, 7)
    c = Circuit(n, q)
    measured = 0
    for _ in range(length):
        r = rng.random()
        if r < 0.35:
            gate = rng.choice(ONE)
            targets = rng.sample(range(-n, n), rng.randint(1, 2)) if rng.random() < 0.3 else rng.randrange(-n, n)
            c.add_gate(gate, targets)
            if gate in ("M", "M_X"):
                measured += 1 if isinstance(targets, int) else len(targets)
        elif r < 0.6:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        elif r < 0.7:
            c.add_gate("N1", rng.randrange(n), prob=rng.choice([0.0, 0.01, 0.2, 1.0]),
                       noise_channel=rng.choice("dfp"))
        elif r < 0.78:
            a, b = rng.sample(range(n), 2)
            c.add_gate("N2", a, b, prob=rng.choice([0.0, 0.02, 0.5]))
        elif r < 0.83 and q > 2:
            c.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, min(q, 1000)))
        elif r < 0.93 and measured:
            c.add_gate(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE"]), expr=f"rec[-{rng.randint(1, measured)}]")
        else:
            c.add_gate("TICK")
    return c


def _python_arrays(store, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(_backend, "_native_module", False)
        store._cache = None
        return store.block_arrays()


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_block_arrays_match_the_python_loop(q, monkeypatch):
    for seed in range(8):
        store = _open_store(_random_circuit(q, seed))
        store._cache = None
        native = store.block_arrays()
        python = _python_arrays(store, monkeypatch)
        assert len(native) == len(python)
        for a, b in zip(native, python):
            if isinstance(a, np.ndarray):
                assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
            else:
                assert type(a) is type(b) and a == b
                if type(a) is list:
                    assert all(x is y for x, y in zip(a, b))


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_block_arrays_give_none_where_the_python_loop_does(monkeypatch):
    for bad in (2 ** 63, -(2 ** 63) - 1):
        store = _open_store(_random_circuit(3, 1, length=10))
        controls, targets, gate_id, kind = store.blocks[0][:4]
        store.blocks[0] = ((bad,) * len(controls), targets, gate_id, kind) + tuple(store.blocks[0][4:])
        store._cache = None
        assert store.block_arrays() is None
        assert _python_arrays(store, monkeypatch) is None


@pytest.mark.parametrize("q", DIMENSIONS)
def test_heads_share_what_the_compile_reads_with_the_operations(q):
    for seed in range(6):
        circuit = _random_circuit(q, 100 + seed)
        store = _open_store(circuit)
        positions = list(range(0, len(store), 3))
        heads = store.heads_at(positions)
        operations = store.instructions_at(positions)
        for head, operation in zip(heads, operations):
            assert head.gate_id == operation.gate_id and head.name == operation.name
            assert head.params is operation.params


def _sample(circuit, seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        result = [np.asarray(a) for a in Program(circuit).sample_detectors(shots=7)]
    except Exception as error:
        result = (type(error), str(error))
    return result, random.getstate(), np.random.get_state()[1].tobytes()


@pytest.mark.parametrize("q", DIMENSIONS)
def test_frame_compile_matches_the_python_path(q, monkeypatch):
    for seed in range(4):
        circuit = _random_circuit(q, 200 + seed)
        native = _sample(circuit, seed)
        again = _sample(circuit, seed)          # the call that keeps a cache
        cached = _sample(circuit, seed)         # the call that uses it
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native_module", False)
            python = _sample(_random_circuit(q, 200 + seed), seed)
        for other in (again, cached, python):
            assert other[1:] == native[1:]
            if isinstance(native[0], tuple):
                assert other[0] == native[0]
            else:
                assert len(other[0]) == len(native[0])
                for a, b in zip(native[0], other[0]):
                    assert a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _tableau(q, seed):
    rng = np.random.default_rng(seed)
    tableau = ExtendedTableau(3, q)
    for name in ("x_block", "z_block", "destab_x_block", "destab_z_block"):
        getattr(tableau, name)[...] = rng.integers(0, min(q, 2 ** 31), size=getattr(tableau, name).shape)
    tableau._fast_params()
    return tableau


def _reduced(tableau, memo):
    return copy._reconstruct(tableau, memo, *tableau.__reduce_ex__(4))


@pytest.mark.parametrize("q", [2, 65537])
def test_tableau_copies_match_those_made_by_reduce(q):
    tableau = _tableau(q, q)
    shared = [tableau]
    memo_a, memo_b = {}, {}
    a = copy.deepcopy(shared, memo_a)
    b = [_reduced(tableau, memo_b)]
    assert vars(a[0]).keys() == vars(b[0]).keys()
    assert "_fast_key" not in vars(a[0]) and "_fast_key" not in vars(copy.copy(tableau))
    for key, value in vars(a[0]).items():
        if isinstance(value, np.ndarray):
            assert value.dtype == vars(b[0])[key].dtype
            np.testing.assert_array_equal(value, vars(b[0])[key])
            assert not np.shares_memory(value, vars(tableau)[key])
        else:
            assert value == vars(b[0])[key]
    assert memo_a[id(tableau)] is a[0]
    # A shallow copy shares the arrays, as copy.copy does through __reduce_ex__.
    assert copy.copy(tableau).x_block is tableau.x_block
    # The same tableau twice in a structure is copied once.
    pair = copy.deepcopy([tableau, tableau])
    assert pair[0] is pair[1]


def test_tableau_copies_follow_copyreg_and_subclasses(monkeypatch):
    tableau = _tableau(3, 0)
    calls = []

    def reduce(t):
        calls.append(t)
        return ExtendedTableau, (t.num_qudits, t.dimension)

    monkeypatch.setitem(copyreg.dispatch_table, ExtendedTableau, reduce)
    fresh = copy.deepcopy(tableau)
    assert calls == [tableau] and not fresh.x_block.any()

    class Sub(ExtendedTableau):
        pass

    monkeypatch.delitem(copyreg.dispatch_table, ExtendedTableau)
    sub = Sub(2, 3)
    sub.x_block[0, 0] = 1
    copied = copy.deepcopy(sub)
    assert type(copied) is Sub and copied.x_block[0, 0] == 1


def test_overlapping_arrays_still_refuse_the_fast_path():
    tableau = ExtendedTableau(2, 3)
    if tableau._check_fast_params(tableau._arrays()) is None:
        pytest.skip("the numba kernels are off")
    tableau.z_block = tableau.x_block[:]
    assert tableau._check_fast_params(tableau._arrays()) is None
    tableau.z_block = tableau.x_block
    assert tableau._check_fast_params(tableau._arrays()) is None

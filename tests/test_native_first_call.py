"""
The first-call shortcuts against what they replace: sdim._native's store_block_arrays against the
Python loop of _OperationStore.block_arrays, the store's heads_at against instructions_at, the
copies of ExtendedTableau against those made through __reduce_ex__, and frame samplers that take
the states of `random` only when they keep a cache, on random circuits at q = 2, 3, 5, 7, 65537
and 2147483629.
"""

import copy
import copyreg
import functools
import random
from types import SimpleNamespace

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


def _ir_circuit(q, seed, noise=True, plain=False):
    """
    Noise of every kind, MUL, detectors and observables (enough for a batch on some seeds); with
    plain, no noise tables and no MUL.
    """
    rng = random.Random(seed)
    n = rng.randint(2, 6)
    c = _Noiseless(n, q) if not noise else Circuit(n, q)
    measured = 0
    rounds = rng.choice([2, 6, 60])
    for _ in range(rounds):
        for k in range(n):
            r = rng.random()
            if r < 0.4:
                c.add_gate("N1", k, prob=rng.choice([0.0, 0.001, 0.25, 1.0, 1, 0]), noise_channel=rng.choice("dfp"))
            elif r < 0.5:
                c.add_gate("N1", k, prob=0.01, channel=rng.choice("dfp"))
            elif r < 0.55 and q <= 5 and not plain:
                c.add_gate("N1", k, pauli_probs={"X": 0.01, "Z": 0.02})
            elif r < 0.6:
                c.add_gate(rng.choice(ONE[:9]), rng.randrange(0 if plain else -n, n))
        a, b = rng.sample(range(n), 2)
        if rng.random() < 0.7:
            c.add_gate("N2", a, b, prob=rng.choice([0.0, 0.02, 0.5]))
        elif rng.random() < 0.3 and q <= 3 and not plain:
            c.add_gate("N2", a, b, prob_dist=[1.0 / q ** 4] * q ** 4)
        else:
            c.add_gate("N2", a, b)
        c.add_gate("CNOT", a, b)
        if q > 2 and rng.random() < 0.3 and not plain:
            c.add_gate("MUL", rng.randrange(-n, n), a=rng.choice([1, q - 1, q + 1, 2 ** 70 + 1 if q == 2 else q * 2 ** 70 + 1]))
        c.add_gate(rng.choice(["M", "M_X"]), list(range(n)))
        measured += n
        for k in range(n):
            label = {"label": rng.choice(["", "x", 5])} if rng.random() < 0.2 else {}
            kind = rng.choice(["DETECTOR"] * 5 + ["LOGICAL_OBSERVABLE"])
            expr = rng.choice([f"rec[-{k + 1}]", f"rec[-{k + 1}] - rec[-{min(measured, k + 1 + n)}]", f"rec[{k}]"])
            c.add_gate(kind, expr=expr, **label)
        if rng.random() < 0.3:
            c.add_gate("RESET", list(range(n)))
    return c


class _Noiseless(Circuit):
    def add_gate(self, name, *args, **kwargs):
        if name not in ("N1", "N2"):
            return super().add_gate(name, *args, **kwargs)


def _break(circuit, rng):
    """Changes one params dict of the circuit into something the build refuses or reads differently."""
    store = _open_store(circuit)
    blocks = [b for b in store.blocks if b[2] in (17, 18, 19, 20, 22)]
    block = rng.choice(blocks)
    params = block[4]
    gid = block[2]
    if gid == 17:
        change = rng.choice([("noise_channel", "q"), ("noise_channel", None), ("prob", "0.5"), ("prob", np.float64(0.1)),
                             ("prob", True), ("prob", 10 ** 400), ("pauli_probs", None)])
    elif gid == 18:
        change = rng.choice([("prob", "x"), ("prob", 2 ** 80), ("prob_dist", None), ("prob_dist", [1.0])])
    elif gid == 22:
        change = rng.choice([("a", circuit.dimension), ("a", None), ("a", 2.0), ("a", True)])
    else:
        change = rng.choice([("expr", "rec[-1000]"), ("expr", "rec[0] + rec[-1]"), ("label", 7)])
        if rng.random() < 0.2:
            params.pop("expr", None)
            return
    params[change[0]] = change[1]


def _build(circuit, sample_noise=False):
    program = Program(circuit)
    try:
        if sample_noise:
            ir, noise, info = Program._build_ir([circuit], 3)
            noise = SimpleNamespace(shape=noise.shape, dtype=noise.dtype)
        else:
            ir, _, info, noise = Program._build_ir(program.circuits, 3, sample_noise=False,
                                                   num_qudits=circuit.num_qudits)
    except Exception as error:
        return (type(error), str(error))
    groups = getattr(info, "_groups", None)
    return (ir.dtype, ir.tobytes(), info.detector_data, [type(x) for e in info.detector_data for x in e],
            info.detector_functions, info.total_measurements, info.num_detector_events, info.num_logical_operators,
            None if groups is None else [(f, r.tobytes(), a.tobytes()) for f, r, a in groups[0]] + [groups[1].tobytes()],
            [(v.dtype, v.shape, v.tobytes()) if isinstance(v, np.ndarray) else v for v in vars(noise).values()])


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_ir_matches_the_python_build(q, monkeypatch):
    import sdim.program as program_module
    rng = random.Random(q)
    for seed in range(18):
        circuit = _ir_circuit(q, 1000 * q + seed)
        for _ in range((seed % 3 == 2) + (seed % 6 == 5)):
            _break(circuit, rng)     # twice: the first of two errors in circuit order
        noiseless = _ir_circuit(q, 1000 * q + seed, noise=False)
        native = _build(circuit), _build(noiseless, True), _build(circuit, True)
        with monkeypatch.context() as m:
            m.setattr(program_module, "_store_ir", lambda *args: None)
            python = _build(circuit), _build(noiseless, True), _build(circuit, True)
        assert native[0] == python[0]
        assert native[1] == python[1]
        assert native[2][:2] == python[2][:2]


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("mixed", [False, True])
def test_fused_table_rows_and_chain_probabilities_match_listed_gates(q, mixed):
    from sdim import program as program_module

    def circuit():
        c = Circuit(2, q)
        for _ in range(24):
            c.add_gate("N1", 0, pauli_probs={})
            c.add_gate("N1", 1, prob=0.01)
            c.add_gate("N2", 0, 1, pauli_probs={"X,X": 0.01, "Z,I": 0.02} if mixed else {})
        c.add_gate("M", [0, 1])
        return c

    fused = Program(circuit())._fused_reference(1)
    assert fused is not None
    listed = circuit()
    listed.operations  # Materialize instructions for the independent Python build.
    expected = program_module._program_ir._build_ir([listed], 1, sample_noise=False)[3]
    # The strict option of assert_array_equal needs NumPy 1.24, and sdim supports 1.23.
    pairs = [(getattr(fused[3], field), getattr(expected, field))
             for field in ("table_offset", "table_size", "table_cdf", "table_exponents", "table_probs")]
    pairs.append((fused[5][-1]["table_probs"], expected.table_probs))
    for got, want in pairs:
        assert (got.dtype, got.shape) == (want.dtype, want.shape)
        np.testing.assert_array_equal(got, want)


def _detector_program(groups, rows, q):
    import sdim.program as program_module
    program = program_module._DetectorProgram.__new__(program_module._DetectorProgram)
    program._from_groups(*groups, rows, q)
    linear = {k: None if v is None else [(a.dtype, a.shape, a.flags.c_contiguous, a.tobytes()) for a in v]
              for k, v in program.linear.items()}
    return linear, program.other


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_linear_groups_match_the_numpy_gather(q, monkeypatch):
    """_DetectorProgram._from_groups: the rows of native.linear_groups are those NumPy gathers."""
    native = _backend._native()
    taken = []

    def linear_groups(*args):
        made = native.linear_groups(*args)
        taken.append(made is not None)
        return made

    rng = random.Random(7 * q)
    expressions = ["rec[-1]", "rec[-1] - rec[-2]", f"{q + 2}*rec[-3] + rec[-1] + 1", "rec[0]",
                   "rec[-1] * rec[-2]", "(rec[-2] + 1) ** 2"]
    for seed in range(8):
        c = Circuit(4, q)
        for _ in range(80):
            c.add_gate("M", [0, 1, 2, 3])
            for _ in range(4):
                c.add_gate(rng.choice(["DETECTOR"] * 4 + ["LOGICAL_OBSERVABLE"]),
                           expr=rng.choice(expressions[:1 + seed % 6]))
        _, _, info, _ = Program._build_ir([c], 3, sample_noise=False, num_qudits=c.num_qudits)
        groups = info._groups
        rows = np.array(rng.sample(range(10 ** 6), info.total_measurements), dtype=np.int64)
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native", lambda: SimpleNamespace(linear_groups=linear_groups))
            made = _detector_program(groups, rows, q)
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native", lambda: None)
            gathered = _detector_program(groups, rows, q)
        assert made == gathered
        assert taken.pop() is True
        assert _detector_program(groups, rows.astype(np.int32), q) == gathered   # NumPy alone for int32 rows
        assert not taken


def _frame_run(circuit, seed, shots):
    random.seed(seed)
    np.random.seed(seed)
    program = Program(circuit)
    try:
        result = [np.asarray(a) for a in program.sample_detectors(shots=shots, dtype="auto")]
    except Exception as error:
        result = (type(error), str(error))
    else:
        result = [(a.dtype, a.shape, a.tobytes()) for a in result]
    records = [[[(m.qudit_index, m.deterministic, m.measurement_value) for m in r] for r in rounds]
               for rounds in (program.measurement_results or [])]
    tableau = program.stabilizer_tableau
    arrays = None if tableau is None else [a.tobytes() for a in tableau._arrays()]
    initial = program.initial_tableau
    initial = (type(initial), initial.num_qudits, initial.dimension, [a.tobytes() for a in initial._arrays()])
    return result, random.getstate(), np.random.get_state()[1].tobytes(), records, arrays, initial


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_fused_reference_matches_the_generic_frame_path(q, monkeypatch):
    import sdim.program as program_module
    hits = []
    fused = program_module.Program._fused_reference

    def spy(self, shots):
        result = fused(self, shots)
        hits.append(result is not None)
        return result

    monkeypatch.setattr(program_module.Program, "_fused_reference", spy)
    rng = random.Random(7 * q)
    for seed in range(14):
        circuit = _ir_circuit(q, 3000 * q + seed, plain=seed % 3 != 2)
        if seed % 4 == 3:
            _break(circuit, rng)
        shots = rng.choice([1, 9, 300])
        native = _frame_run(circuit, seed, shots)
        with monkeypatch.context() as m:
            m.setattr(program_module, "_NATIVE_FUSED_PREP", False)
            stepwise = _frame_run(circuit, seed, shots)
        with monkeypatch.context() as m:
            m.setattr(program_module, "_FUSED_FRAME", False)
            m.setattr(program_module.Program, "_fused_reference", lambda self, shots: None)
            generic = _frame_run(circuit, seed, shots)
        assert native == generic
        assert stepwise == generic
    assert any(hits)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_fused_prep_plan_matches_prepare_frame_on_ir_columns(q, monkeypatch):
    """frame_reference_prep makes the plan from the IR's rows as store_ir makes them, without an IR
    array: the same arrays, gate ids and use of Z as prepare_frame on the IR's columns, and the same
    runner program, number of measuring operations and store_ir columns as the separate calls."""
    import sdim.program as program_module
    native = _backend._native()
    monkeypatch.setattr(program_module, "_SHARE_FRAME_CACHES", False)
    seen = {}

    def spy(name):
        real = getattr(native, name)

        def call(*args, **kwargs):
            result = real(*args, **kwargs)
            seen[name] = (args, result)
            return result
        return call

    def arrays(values):
        return [(a.dtype, a.shape, a.tobytes()) if isinstance(a, np.ndarray) else a for a in values]

    checked = 0
    for seed in range(8):
        circuit = _ir_circuit(q, 7000 * q + seed, plain=seed % 2 == 0)
        seen.clear()
        with monkeypatch.context() as m:
            m.setattr(native, "frame_reference_prep", spy("frame_reference_prep"))
            m.setattr(native, "prepare_frame", spy("prepare_frame"))
            m.setattr(native, "store_runner_program", spy("store_runner_program"))
            m.setattr(native, "store_ir", spy("store_ir"))
            Program(circuit).sample_detectors(3)
            with monkeypatch.context() as step:
                step.setattr(program_module, "_NATIVE_FUSED_PREP", False)
                Program(circuit).sample_detectors(3)
        if seen.get("frame_reference_prep", (None, None))[1] is None:
            continue
        program, measuring, fast, gate_ids, plan, z_used = seen["frame_reference_prep"][1]
        columns, expected = seen["prepare_frame"]
        assert arrays([gate_ids]) == arrays([columns[0]])
        assert arrays(plan) == arrays(expected)
        assert z_used == bool(expected[5].any() or expected[6].any())
        separate = seen["store_runner_program"][1]
        assert arrays([program]) == arrays([separate])
        codes = separate[:, 0]
        runner = program_module._sdim_module("tableau.tableau_runner")
        assert measuring == int(np.count_nonzero((codes == runner._MEASURE) | (codes == runner._MEASURE_X)
                                                 | (codes == runner._RESET)))
        ir = seen["store_ir"][1]
        assert fast[0] is None and len(fast) == len(ir)
        assert arrays(fast[1:]) == arrays(ir[1:])
        checked += 1
    assert checked


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_fused_frame_reads_mul_after_probability_callback(monkeypatch):
    import sdim.program as program

    c = Circuit(2, 5)
    c.add_gate("H", [0, 1] * 35)
    c.add_gate("N1", 1, prob=0.01)
    c.add_gate("I", 0)
    c.add_gate("H", 1)
    c.add_gate("M", [0, 1])
    _, ids, _, params, *_ = _open_store(c).block_arrays()
    mode = program._event_probability_mode

    def change_gate(p):
        ids[3] = 22
        params[3] = {"a": 2}
        return mode(p)

    monkeypatch.setattr(program, "_event_probability_mode", change_gate)
    plan = Program(c)._fused_reference(1)[4]
    ids[3] = 5
    assert plan.gate_ids[-5:].tolist() == [5, 17, 22, 14, 14]
    assert (plan.op[-3], plan.pa[-3], plan.pb[-3]) == (22, 2, 3)


def _tableau_state(program):
    tableau = program.stabilizer_tableau
    return [(key, (value.dtype, value.shape, value.tobytes()) if isinstance(value, np.ndarray) else
             value if key != "_fast_key" else len(value)) for key, value in vars(tableau).items()]


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_lazy_reference_matches_the_dense_reference(monkeypatch):
    import sdim.program as program_module
    import sdim.tableau.tableau_runner as runner
    lazy_seen = []
    fused = program_module.Program._fused_reference

    def spy(self, shots):
        result = fused(self, shots)
        lazy_seen.append("_lazy_tableau" in self.__dict__)
        return result

    monkeypatch.setattr(program_module.Program, "_fused_reference", spy)
    monkeypatch.setattr(program_module, "_SHARE_FRAME_CACHES", False)
    outcome = runner.measurement_outcome
    rng = random.Random(41)
    wrapped_seen = []
    for seed in range(24):
        circuit = _ir_circuit(2, 5000 + seed, plain=seed % 3 != 2)
        shots = rng.choice([1, 9, 300])
        fail_at = rng.choice([None, None, 0, 1, 3])
        # The stock draw runs the lazy or the dense reference shot; a wrapped one (counting, raising
        # at fail_at) is not stock, so it runs the gate loop whatever _LAZY_REFERENCE says.
        for wrapped in (False, True):
            runs = []
            for lazy in (True, False):
                draws = [0]
                taken = len(lazy_seen)

                def draw(d):
                    if draws[0] == fail_at:
                        raise RuntimeError("draw")
                    draws[0] += 1
                    return outcome(d)

                with monkeypatch.context() as m:
                    m.setattr(program_module, "_LAZY_REFERENCE", lazy)
                    if wrapped:
                        m.setattr(runner, "measurement_outcome", draw)
                    random.seed(seed)
                    np.random.seed(seed)
                    program = Program(circuit)
                    try:
                        result = [(a.dtype, a.shape, a.tobytes())
                                  for a in map(np.asarray, program.sample_detectors(shots=shots, dtype="auto"))]
                    except Exception as error:
                        result = (type(error), str(error))
                    records = [[[(r.qudit_index, r.deterministic, r.measurement_value) for r in s] for s in rounds]
                               for rounds in program.measurement_results]
                    runs.append((result, random.getstate(), records, _tableau_state(program), draws[0]))
                assert not (wrapped and any(lazy_seen[taken:]))
                if wrapped:
                    wrapped_seen.extend(lazy_seen[taken:])
            assert runs[0] == runs[1]
    assert sum(lazy_seen) > 5 and lazy_seen.count(False) >= sum(lazy_seen)
    assert wrapped_seen     # the wrapped draws reached _fused_reference, which took neither shot


_EXTRA_EXPRESSIONS = ["rec[-1] * rec[-2]", "2 * rec[-1] + 3", "(rec[-1] - rec[-2]) % 2", "rec[-1] ** 2",
                      "rec[-2] + rec[-2]", "-rec[-1]", "rec[-1] + 10 ** 30", "0", "rec[-3] if True else 0"]


def _detector_circuit(q, seed):
    circuit = _ir_circuit(q, seed, plain=True)
    rng = random.Random(seed)
    for _ in range(rng.randrange(4)):
        circuit.add_gate(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE"]), expr=rng.choice(_EXTRA_EXPRESSIONS),
                         **({"label": "e"} if rng.random() < 0.5 else {}))
    return circuit


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_frame_sum_checks_each_occurrence_before_gathering():
    import sdim.program as program

    expr = "rec[-2] + rec[-1]"
    source, args, needed, shift = program._record_template(expr)
    templates = {expr: (source, tuple(args), needed, shift)}
    functions = {(source, 2): program._compile_detector(source, 2)}
    forms = {(source, 2): program._linear_form(source, 2)}
    params = [{"expr": expr}, {"expr": expr}]

    def i64(*values):
        return np.array(values, dtype=np.int64)

    def rows(seen, measurements):
        return _backend._native().frame_sum_rows(i64(1, 2), i64(19, 20), params, i64(0, 1), seen,
                                                 templates, functions, forms, 2, measurements)

    assert rows(i64(1, 3), i64(0, 2, 3)) is None
    assert rows(i64(2, 3), i64(0, 2)) is None
    out = rows(i64(2, 3), i64(0, 2, 3))
    assert out[2].tolist() == [0, 1, 1, 2]
    assert [part[1].tolist() for part in out[-1]] == [[0, 2], [2, 3]]


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_frame_sum_batch_preserves_entries_and_mutable_expressions(monkeypatch):
    import sdim.program as program

    def circuit():
        c = Circuit(3, 2)
        for i in range(130):
            c.add_gate("M", [0, 1, 2])
            c.add_gate("DETECTOR", expr="rec[-2] + rec[-1]", label=i)
            c.add_gate("LOGICAL_OBSERVABLE" if i % 7 == 0 else "DETECTOR", expr="rec[0]")
        return c

    def build(c):
        return Program(c)._fused_reference(1)[2]

    _frame_run(circuit(), 41, 1)
    c = circuit()
    fast = build(c)
    assert type(vars(fast)["detector_data"]) is program._PendingEntries
    assert "_linear" in vars(fast)
    with monkeypatch.context() as m:
        m.setattr(program, "_NATIVE_FRAME_DETECTORS", False)
        slow = build(c)
    params = _open_store(c).block_arrays()[3][1]
    params["expr"] = "rec[-1] + rec[-1]"
    params["label"] = "edited"
    assert fast.detector_data == slow.detector_data
    assert fast.detector_functions == slow.detector_functions
    assert build(c).detector_data[0][2] == [2]
    assert fast.detector_data[0][2] == [1, 2]
    params["expr"] = "rec[-4]"
    with pytest.raises(ValueError, match="DETECTOR 0"):
        Program(c).sample_detectors(1)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_nonbinary_detector_batches_skip_the_binary_sum_scan(monkeypatch):
    def unexpected(*args):
        pytest.fail("nonbinary batch attempted the binary sum scan")

    monkeypatch.setattr(_backend._native(), "frame_sum_rows", unexpected)
    c = Circuit(3, 3)
    for _ in range(32):
        c.add_gate("M", [0, 1, 2])
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    det, _ = Program(c).sample_detectors(1)
    np.testing.assert_array_equal(det, np.zeros((1, 32), dtype=np.int64))


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("expr", ["rec[-2] + rec[-1]", "rec[-1] - rec[-2]", "rec[-1] + rec[-1]", "rec[-1] + 1"])
def test_frame_sum_rows_match_grouped_and_eager_builds(expr, monkeypatch):
    import sdim.program as program

    def circuit():
        c = Circuit(3, 2)
        for _ in range(16):
            c.add_gate("H", 0)
            c.add_gate("N1", [0, 1], prob=0.2)
            c.add_gate("M", [0, 1, 2])
            c.add_gate("DETECTOR", expr=expr)
            c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1] + rec[0]")
        return c

    cold = _frame_run(circuit(), 73, 17)
    warm = _frame_run(circuit(), 73, 17)
    assert isinstance(warm[0], list)
    monkeypatch.setattr(program, "_NATIVE_FRAME_DETECTORS", False)
    assert warm == cold == _frame_run(circuit(), 73, 17)
    monkeypatch.setattr(program, "_BATCH_MIN_DETECTORS", 1)
    assert warm == _frame_run(circuit(), 73, 17)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_frame_detectors_match_the_python_build(q, monkeypatch):
    import sdim.program as program_module
    made = []
    init = program_module._DetectorProgram.__init__

    def spy(self, info, rows, dimension):
        prepared = "_linear" in getattr(info, "__dict__", {})
        init(self, info, rows, dimension)
        linear = [None if v is None else [(a.dtype, a.tobytes()) for a in v] for v in self.linear.values()]
        made.append((prepared, info.detector_data, info.detector_functions, info.num_detector_events,
                     info.num_logical_operators, info.total_measurements, linear, self.other))

    monkeypatch.setattr(program_module._DetectorProgram, "__init__", spy)
    hits = 0
    for seed in range(10):
        shots = 1 + seed * 7
        # The first run fills the template and function caches that the native pass reads.
        runs = [_frame_run(_detector_circuit(q, 500 * q + seed), seed, shots) for _ in range(2)]
        with monkeypatch.context() as m:
            m.setattr(program_module, "_NATIVE_FRAME_DETECTORS", False)
            runs.append(_frame_run(_detector_circuit(q, 500 * q + seed), seed, shots))
        assert runs[1] == runs[2] == runs[0]
        assert len(made) == 3
        assert made[1][1:] == made[2][1:]
        assert not made[2][0]
        if made[1][0]:
            hits += 1
            assert not (made[1][-1][False] or made[1][-1][True])
        made.clear()
    assert hits


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_fresh_tableau_matches_deepcopy(q, monkeypatch):
    from sdim.program import _fresh_tableau
    tableau = _tableau(q, q + 1)
    tableau.extra = "kept"
    fresh, deep = _fresh_tableau(tableau), copy.deepcopy(tableau)
    if fresh is None:
        assert deep._fast_params() is None
        return
    assert type(fresh) is ExtendedTableau
    assert vars(fresh).keys() - {"_fast_key"} == vars(deep).keys()
    for key, value in vars(deep).items():
        if isinstance(value, np.ndarray):
            got = vars(fresh)[key]
            assert got.dtype == value.dtype and got.tobytes() == value.tobytes()
            assert got.flags.c_contiguous and got.flags.writeable
            assert not np.shares_memory(got, vars(tableau)[key])
        else:
            assert vars(fresh)[key] == value
    assert type(fresh) is ExtendedTableau
    assert all(a is b for a, b in zip(fresh._fast_key[:6], fresh._arrays()))
    assert fresh._fast_key[6:8] == (q, 3) and fresh._fast_key[8] == deep._fast_params()
    # Anything deepcopy might copy differently is left to it.
    tableau.extra = [1]
    assert _fresh_tableau(tableau) is None
    del tableau.extra
    tableau.z_block = np.asfortranarray(tableau.z_block)
    assert _fresh_tableau(tableau) is None
    tableau.z_block = tableau.x_block
    assert _fresh_tableau(tableau) is None

    class Sub(ExtendedTableau):
        pass

    assert _fresh_tableau(Sub(2, q)) is None
    with monkeypatch.context() as m:
        m.setattr("sdim.tableau.tableau_prime.JIT_ENABLED", False)
        assert _fresh_tableau(ExtendedTableau(2, q)) is None
    monkeypatch.setitem(copyreg.dispatch_table, ExtendedTableau, lambda t: (ExtendedTableau, (1, q)))
    assert _fresh_tableau(ExtendedTableau(2, q)) is None


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3])
def test_packed_layout_matches_the_python_draw_list(q, monkeypatch):
    from sdim import frame_packed
    checked = []
    make = frame_packed.PackedFrameShots._make_layout

    def spy(self, stream):
        make(self, stream)
        python = SimpleNamespace()
        num_slots = frame_packed.PackedFrameShots._draw_arrays(python, stream.plan)
        assert num_slots == self.num_slots
        for name in ("live_qudits", "live_slots", "fill_slot", "draw_fill", "draw_arg", "draw_op"):
            a, b = getattr(self, name), getattr(python, name)
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name
        checked.append(1)

    monkeypatch.setattr(frame_packed.PackedFrameShots, "_make_layout", spy)
    monkeypatch.setattr(frame_packed, "packing_pays", lambda stream: True)    # either kernel gives the same values
    monkeypatch.setattr("sdim.program._NATIVE_PACKED_SETUP", False)
    for seed in range(12):
        _frame_run(_ir_circuit(q, 5000 + seed), seed, 300)
    assert checked



def _packed_run(circuit, seed, shots, how):
    random.seed(seed)
    np.random.seed(seed)
    program = Program(circuit)
    kind, bit_packed, chunk = how
    try:
        if kind == "measurements":
            result = [program.sample_measurements(shots, dtype="auto", bit_packed=bit_packed, chunk_size=chunk)]
        else:
            result = list(program.sample_detectors(shots, dtype="auto", bit_packed=bit_packed, chunk_size=chunk))
    except (ValueError, TypeError, IndexError) as error:
        return type(error), str(error)
    return [(a.dtype, a.shape, a.tobytes()) for a in result], random.getstate(), np.random.get_state()[1].tobytes()


def _state(obj):
    # events and order are scratch that the kernels write before they read: their contents are not compared.
    return {k: (v.dtype, v.shape, None if k in ("events", "order") else v.tobytes(), v.flags.c_contiguous,
                v.flags.writeable) if isinstance(v, np.ndarray) else v
            for k, v in vars(obj).items() if k not in ("stream", "reference")}


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3])
def test_native_packed_setup_matches_the_python_setup(q, monkeypatch):
    import sdim.program as program_module
    from sdim import frame_packed
    setup = frame_packed.native_setup
    made = []

    def spy(stream, reference, program, widths):
        memo = dict(stream.memo)
        out = setup(stream, reference, program, widths)
        if out:
            packed, targets = out
            # What the Python set-up makes of the same stream, with the memo the native call started from.
            stream.memo, kept = memo, stream.memo
            assert frame_packed.packing_pays(stream)
            python = frame_packed.PackedFrameShots(stream, reference)
            # The native call bounds the expected events instead of computing them, so it may not
            # have cached them; the rest of the memo is the same.
            stream.memo.pop("_expected_events", None)
            assert stream.memo == {k: v for k, v in kept.items() if k != "_expected_events"}
            stream.memo = kept
            assert packed.stream is stream and packed.reference is reference
            assert _state(packed) == _state(python)
            assert list(vars(packed)) == list(vars(python))
            if program is None:
                assert targets is None
            else:
                for target, logical, width in zip(targets, (False, True), widths):
                    expected = frame_packed.PackedTargets(program.linear[logical], width, q)
                    assert _state(target) == _state(expected)
                    assert list(vars(target)) == list(vars(expected))
        made.append(out)
        return out

    monkeypatch.setattr(frame_packed, "native_setup", spy)
    rng = random.Random(11 * q)
    for seed in range(16):
        circuit = _detector_circuit(q, 7000 * q + seed) if seed % 4 else _ir_circuit(q, 7000 * q + seed)
        how = (rng.choice(["detectors", "measurements"]), q == 2 and rng.random() < 0.5,
               rng.choice([None, 64, 1000]))
        shots = rng.choice([0, 1, 63, 300, 5000])
        native = _packed_run(circuit, seed, shots, how)
        with monkeypatch.context() as m:
            m.setattr(program_module, "_NATIVE_PACKED_SETUP", False)
            python = _packed_run(circuit, seed, shots, how)
        assert native == python
    assert any(made)


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_packed_run_matches_the_python_loop(monkeypatch):
    from sdim import frame_packed
    # _drawer and _run_native implement the sequential noise stream only.
    monkeypatch.setattr("sdim.frame_chain.ENABLED", False)
    calls = []
    run_native = frame_packed.PackedFrameShots._run_native

    def spy(self, *args):
        calls.append(1)
        return run_native(self, *args)

    monkeypatch.setattr(frame_packed.PackedFrameShots, "_run_native", spy)
    drawers = []
    drawer = frame_packed.PackedFrameShots._drawer

    def drawer_spy(self):
        made = drawer(self)
        drawers.append(made is not None)
        return made

    monkeypatch.setattr(frame_packed.PackedFrameShots, "_drawer", drawer_spy)
    rng = random.Random(29)
    for seed in range(24):
        circuit = _detector_circuit(2, 9100 + seed) if seed % 3 else _ir_circuit(2, 9100 + seed)
        how = (rng.choice(["detectors", "measurements"]), rng.random() < 0.5, rng.choice([None, 64, 1000]))
        shots = rng.choice([1, 63, 300, 5000, 40000])
        del calls[:]
        native = _packed_run(circuit, seed, shots, how)
        assert not calls        # packed_run2 ran every pass
        with monkeypatch.context() as m:
            m.setattr(frame_packed, "_NATIVE_RUN", False)
            python = _packed_run(circuit, seed, shots, how)
        assert native == python
    assert sum(drawers) > 20


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_packed_chain_keeps_draws_when_direct_construction_declines(monkeypatch):
    from sdim import frame_chain

    monkeypatch.setattr(frame_chain, "ENABLED", True)
    native = _backend._native()
    make = native.packed_draw2_from
    built = []

    def checked(*args):
        drawer = make(*args)
        built.append(drawer)
        return drawer

    def sample():
        circuit = Circuit(3, 2)
        circuit.add_gate("N1", [0, 1, 2], pauli_probs={"X*": 0.02, "Z*": 0.04})
        circuit.add_gate("M", [0, 1, 2])
        return _packed_run(circuit, 29, 513, ("measurements", True, 64))

    monkeypatch.setattr(native, "packed_draw2_from", checked)
    direct = sample()
    assert built and all(drawer is not None and drawer.chain_only and drawer.chain for drawer in built)
    with pytest.raises(ValueError, match="chain-only"):
        built[0].draw(64, 0, 64, 0, 64, 64, np.zeros(3, np.int64), np.ones(4, np.uint64),
                      np.zeros((1, 1), np.uint64), np.zeros(192, np.int64))
    monkeypatch.setattr(native, "packed_draw2_from", lambda *args: make(*args[:5]))
    assert sample() == direct
    monkeypatch.setattr(native, "packed_draw2_from", lambda *args: None)
    assert sample() == direct


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_packed_chain_matches_the_numba_loop(monkeypatch):
    from sdim import frame_chain

    monkeypatch.setattr(frame_chain, "ENABLED", True)
    native = _backend._native()
    run = native.packed_run2
    calls = []

    def traced(*args):
        done = run(*args)
        calls.append(done)
        return done

    monkeypatch.setattr(native, "packed_run2", traced)
    c = Circuit(2, 2)
    c.add_gate("H", 0)
    c.add_gate("N2", 0, 1, prob=0.03)
    c.add_gate("M", [0, 1])
    c.add_gate("RESET", 0)
    for packed in (False, True):
        how = ("measurements", packed, 257)
        calls.clear()
        actual = _packed_run(c, 71, 8193, how)
        assert calls and all(calls)
        assert isinstance(actual[0], list)
        with _backend._without_native():
            expected = _packed_run(c, 71, 8193, how)
        assert actual == expected


def _forked_runs(packed, drawer, state, python=True, **plan):
    """packed_run2 and (with python) _run_native of `drawer` on copies of `packed` from the noise state `state`,
    with `plan`'s arrays replaced: (what packed_run2 returned, its records and noise state, those of _run_native)."""
    from sdim import frame_packed
    out = []
    for native in (True, False)[:1 + python]:
        stream = copy.copy(packed.stream)
        stream.next_hit, stream.rng = state[0].copy(), state[1].copy()
        stream.plan = copy.copy(stream.plan)
        for name, value in plan.items():
            setattr(stream.plan, name, value)
        fork = copy.copy(packed)
        fork.stream = stream
        for name in ("xl", "xh", "zl", "zh", "fill_lo", "fill_hi", "events", "order", "starts"):
            if isinstance(getattr(packed, name, None), np.ndarray):
                setattr(fork, name, getattr(packed, name).copy())
        shots = stream.plan.shots
        rec = np.zeros((packed.num_records, (shots + 63) >> 6), dtype=np.uint64)
        if native:
            done = frame_packed._PACKED_RUN2[0](drawer, fork, 0, shots, rec)
        else:
            fork._run_native(drawer, 0, shots, rec, np.zeros((1, 1), dtype=np.uint64))
        out.append((rec.tobytes(), stream.next_hit.tobytes(), stream.rng.tobytes()))
    return done, out[0], out[-1]


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_packed_run_keeps_compact_ops_only_for_the_same_arrays(monkeypatch):
    from sdim import frame_packed
    monkeypatch.setattr("sdim.frame_chain.ENABLED", False)
    seen = {}
    drawer = frame_packed.PackedFrameShots._drawer

    def drawer_spy(self):
        made = drawer(self)
        if made is not None and self.stream.position == 0 and id(self) not in seen:
            seen[id(self)] = (self, made, (self.stream.next_hit.copy(), self.stream.rng.copy()))
        return made

    monkeypatch.setattr(frame_packed.PackedFrameShots, "_drawer", drawer_spy)
    for seed in range(12):
        _packed_run(_ir_circuit(2, 9300 + seed), seed, [63, 300, 5000][seed % 3], ("detectors", False, None))
    permuted = marked = 0
    for packed, made, state in seen.values():
        plan = packed.stream.plan
        # The kept ops (the same arrays: made at the latest by the second run of them), then the ops
        # of equal copies, which a first run only marks.
        done, native, python = _forked_runs(packed, made, state)
        size = made._apply_ops_size()
        assert isinstance(size, int)
        assert done is True and native == python
        done, native, python = _forked_runs(packed, made, state)
        assert done is True and native == python and made._apply_ops_size() == size
        copies = {name: getattr(plan, name).copy() for name in ("op", "qa", "qb", "pa", "zf")}
        done, native, python = _forked_runs(packed, made, state, **copies)
        # A first run of new arrays makes their ops only if it spans several super-blocks.
        first = size if plan.shots > packed.super_block else None
        assert done is True and native == python and made._apply_ops_size() == first
        marked += first is None
        done, native, python = _forked_runs(packed, made, state, **copies)
        assert done is True and native == python and made._apply_ops_size() == size
        # Noise kinds that do not rise with the op: the arrays themselves are followed, also on a
        # second run of them.
        noise = np.flatnonzero((plan.op == 17) | (plan.op == 18))
        if len(noise) > 1:
            pa = plan.pa.copy()
            pa[noise] = pa[noise[::-1]]
            for _ in range(2):
                done, native, python = _forked_runs(packed, made, state, pa=pa)
                assert done is True and native == python and made._apply_ops_size() is None
            permuted += 1
        # A qudit or a record out of range: nothing runs or changes, on a first run (the per-op
        # checks) and on a second (the bounds of the compact ops).
        for name, gates, bound in (("qa", (5, 18), packed.xl.shape[0]), ("pa", (14, 16), packed.num_records)):
            at = np.flatnonzero((plan.op >= gates[0]) & (plan.op <= gates[1]))
            if len(at):
                bad = getattr(plan, name).copy()
                bad[at[-1]] = bound
                for _ in range(2):
                    done, native, _ = _forked_runs(packed, made, state, python=False, **{name: bad})
                    assert done is None
                    assert native == (bytes(len(native[0])), state[0].tobytes(), state[1].tobytes())
    assert len(seen) > 8 and permuted > 4 and marked > 4


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q, lazy", [(2, True), (2, False), (3, False)])
def test_fused_reference_draws_with_getrandbits_as_with_draw(q, lazy, monkeypatch):
    # The reference shot of an uncached call reads the stock generator's getrandbits in the native
    # code: the same results, records, tableau and generator state as with draw(d).
    import sdim.program as program_module
    import sdim.tableau.tableau_runner as runner
    stock, inside, seen = runner.stock_getrandbits, [False], []
    fused = program_module.Program._fused_reference

    def spy(self, shots):
        inside[0] = True
        try:
            return fused(self, shots)
        finally:
            inside[0] = False

    def stock_spy(draw):
        bits = stock(draw)
        if inside[0]:
            seen.append(bits is not None)
        return bits

    monkeypatch.setattr(program_module.Program, "_fused_reference", spy)
    monkeypatch.setattr(runner, "stock_getrandbits", stock_spy)
    monkeypatch.setattr(program_module, "_LAZY_REFERENCE", lazy)
    monkeypatch.setattr(program_module, "_SHARE_FRAME_CACHES", False)
    rng = random.Random(53 * q + lazy)
    drew = 0
    for seed in range(20):
        make = _detector_circuit if seed % 2 else functools.partial(_ir_circuit, plain=True)
        circuit = make(q, 6000 * q + seed)
        shots = rng.choice([1, 9, 300])
        random.seed(seed)
        start = random.getstate()
        fast = _frame_run(circuit, seed, shots)
        with monkeypatch.context() as m:
            m.setattr(runner, "stock_getrandbits", lambda draw: None)
            slow = _frame_run(circuit, seed, shots)
        assert fast == slow
        drew += fast[1] != start
    assert drew > 10 and sum(seen) > 4 and all(seen)


def test_stock_getrandbits_reads_this_threads_generator():
    import threading
    from sdim.tableau._draws import measurement_outcome, private_draws, stock_getrandbits

    class Odd(random.Random):
        def getrandbits(self, k):
            return 0

    def bits():
        made = stock_getrandbits(measurement_outcome)
        return None if made is None else made.__self__

    private, odd, other = random.Random(1), Odd(2), []
    assert bits() is random.choice.__self__
    with private_draws(private):
        assert bits() is private
        thread = threading.Thread(target=lambda: other.append(bits()))
        thread.start()
        thread.join()
        with private_draws(odd):
            assert bits() is None
        assert bits() is private
    assert other == [random.choice.__self__]
    assert bits() is random.choice.__self__
    assert stock_getrandbits(lambda d: 0) is None


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3])
def test_fused_detector_entries_are_made_when_read(q, monkeypatch):
    # An uncached frame call leaves the entries of a native detector batch unmade; the first read
    # (or a copy) makes the eager build's list, which every later read and the copy share.
    import sdim.program as program_module
    fused, infos = program_module.Program._fused_reference, []

    def spy(self, shots):
        out = fused(self, shots)
        if out is not None:
            infos.append(out[2])
        return out

    monkeypatch.setattr(program_module.Program, "_fused_reference", spy)
    monkeypatch.setattr(program_module, "_SHARE_FRAME_CACHES", False)
    pending = 0
    for seed in range(30):
        circuit = _ir_circuit(q, 7000 * q + seed, plain=True)
        infos.clear()
        with monkeypatch.context() as m:
            m.setattr(program_module, "_BATCH_MIN_DETECTORS", 1)   # a batch for every circuit
            _frame_run(circuit, seed, 3)
        eager = Program._build_ir([circuit], 3, sample_noise=False, num_qudits=circuit.num_qudits)[2]
        for info in infos:
            pending += type(vars(info)["detector_data"]) is program_module._PendingEntries
            copied = copy.copy(info)
            assert type(vars(info)["detector_data"]) is list
            assert copied.detector_data is info.detector_data is info.detector_data
            assert info.detector_data == eager.detector_data
            assert ([type(x) for e in info.detector_data for x in e]
                    == [type(x) for e in eager.detector_data for x in e])
    assert pending >= 10


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_fresh_default_tableau_is_the_copy_of_the_default(q):
    import sdim.program as program_module
    for n in (1, 2, 5, 17):
        made = program_module._fresh_default_tableau(n, q)
        copied = program_module._fresh_tableau(program_module._default_tableau(n, q))
        assert list(vars(made)) == list(vars(copied))
        for key, value in vars(copied).items():
            other = vars(made)[key]
            if isinstance(value, np.ndarray):
                assert (other.dtype, other.shape, other.tobytes()) == (value.dtype, value.shape, value.tobytes())
                assert other.flags.c_contiguous and other.flags.writeable
            elif key == "_fast_key":
                assert other[6:] == value[6:]
                assert other[:6] == made._arrays() and len(set(map(id, other[:6]))) == 6
            else:
                assert other == value


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("rate", [0.0, 5e-324, 2.2250738585072014e-308, 1e-305, 1e-300, 1e-9, 0.37, 2.5, 1e6, 1e300,
                                  float("inf"), float("nan")])
@pytest.mark.parametrize("q", [2, 3])
def test_native_packed_sizes_match_the_python_sizes(q, rate):
    from sdim import frame_packed
    rng = np.random.default_rng(int(q * 1000 + (rate if rate == rate and rate < 1e9 else 7) * 10))
    for count, n, records, shots, block in [(0, 0, 0, 0, 64), (40, 5, 9, 1, 64), (300, 40, 200, 5000, 4096),
                                            (5, 3000, 1, 70000, 128), (2000, 2, 400000, 9, 64)]:
        op = rng.integers(0, 20, count).astype(np.int64)
        plan = SimpleNamespace(op=op, zf=rng.integers(0, 4, count).astype(np.int64),
                               z_live0=rng.random(n) < 0.3, pa=rng.integers(0, 9, count).astype(np.int64),
                               dimension=q, n_qudits=n, num_records=records, shots=shots,
                               noise_ops=np.flatnonzero((op == 17) | (op == 18)), measurement_rows=None)
        stream = SimpleNamespace(plan=plan, block=block, memo={"_expected_events": rate})
        native = frame_packed.native_setup(stream, None, None, (0, 0))
        stream.memo = {"_expected_events": rate}
        if not frame_packed.packing_pays(stream):
            assert native is False
            continue
        assert _state(native[0]) == _state(frame_packed.PackedFrameShots(stream, None))

def _dem(circuit):
    from sdim.dem import DetectorErrorModel
    try:
        dem = DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False)
    except Exception as error:
        return (type(error), str(error))
    return (dem.dimension, dem.num_detectors, dem.num_observables, dem.detector_labels, dem.observable_labels,
            [(m.probability, m.generators, m.source, repr(m.table) if m.table is not None else None)
             for m in dem.mechanisms])


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("merge", [True, False])
def test_fresh_dem_from_blocks(merge, monkeypatch):
    import sdim.dem as dem
    c = Circuit(1, 2)
    for p in (0.01, 0.02):
        c.add_gate("N1", 0, noise_channel="f", prob=p)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    model = dem.DetectorErrorModel.from_circuit(c, merge=merge)
    assert _open_store(c)._cache is None
    monkeypatch.setattr(dem, "_SHARE_COMPILES", False)
    assert model == dem.DetectorErrorModel.from_circuit(c, merge=merge)


def test_fresh_dem_refuses_magic_before_noise_errors(monkeypatch):
    import sdim.dem as dem
    c = Circuit(1, 3)
    c.add_gate("N1", 0, noise_channel="f", prob=0.9)
    c.add_gate("T", 0)
    got = _dem(c)
    assert got[0] is ValueError and "sdim.magic" in got[1]
    monkeypatch.setattr(dem, "_SHARE_COMPILES", False)
    assert got == _dem(c)


def test_fresh_dem_fallback_does_not_repeat_parameter_callbacks(monkeypatch):
    import sdim.dem as dem
    events = []

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            events.append("key")
            return str.__eq__(self, other)

    class Probability(float):
        __hash__ = None

        def __float__(self):
            events.append("prob")
            return 0.01 * events.count("prob")

    class Expr(str):
        pass

    def extract():
        table = {("*", 0): 0.01}
        c = Circuit(1, 2)
        c.add_gate("N1", 0, pauli_probs=table)
        table["*", 0] = Probability(0.01)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", **{Key("expr"): Expr("rec[-1]")})
        events.clear()
        model = dem.DetectorErrorModel.from_circuit(c)
        return model.mechanisms[0].probability, events.copy()

    fresh = extract()
    monkeypatch.setattr(dem, "_SHARE_COMPILES", False)
    assert fresh == extract()


def _dem_circuit(q, seed):
    """
    A circuit with a DEM: Z-basis states only (no H), so every Z measurement is deterministic and
    every detector of records is too; noise of every kind with small probabilities.
    """
    rng = random.Random(seed)
    n = rng.randint(2, 6)
    c = Circuit(n, q)
    measured = 0
    plain = rng.random() < 0.7
    for _ in range(rng.choice([1, 3, 12, 40])):
        for k in range(n):
            r = rng.random()
            if r < 0.4:
                c.add_gate("N1", k, prob=rng.choice([0.0, 0.001, 0.01, 0.3]), noise_channel=rng.choice("dfp"))
            elif r < 0.5 and q <= 5 and not plain:
                c.add_gate("N1", k, pauli_probs={"X": 0.01, "Z": 0.02})
            elif r < 0.7:
                c.add_gate(rng.choice(["I", "X", "X_INV", "Z", "Z_INV"]), rng.randrange(0 if plain else -n, n))
        a, b = rng.sample(range(n), 2)
        if rng.random() < 0.7:
            c.add_gate("N2", a, b, prob=rng.choice([0.0, 0.002, 0.05]))
        elif rng.random() < 0.3 and q <= 3 and not plain:
            c.add_gate("N2", a, b, prob_dist=[1.0 / q ** 4] * q ** 4)
        c.add_gate(rng.choice(["CNOT", "CNOT_INV", "CZ", "SWAP"]), a, b)
        if q > 2 and rng.random() < 0.3 and not plain:
            c.add_gate("MUL", a, a=rng.choice([1, q - 1]))
        c.add_gate("M", list(range(n)))
        measured += n
        for k in range(n):
            kind = rng.choice(["DETECTOR"] * 5 + ["LOGICAL_OBSERVABLE"])
            label = {"label": rng.choice(["", "x", 5])} if rng.random() < 0.2 else {}
            expr = rng.choice([f"rec[-{k + 1}]", f"rec[-{k + 1}] - rec[-{min(measured, k + 1 + n)}]", f"rec[{k}]",
                               f"2 * rec[-{k + 1}] + rec[-1] - rec[-1]", f"rec[-{k + 1}] + rec[-{k + 1}]"])
            c.add_gate(kind, expr=expr, **label)
        if rng.random() < 0.3:
            c.add_gate("RESET", list(range(n)))
    return c


def _bad_detector(circuit, rng):
    """Adds a detector that is not affine, or that has a constant term, labelled or not."""
    label = {"label": rng.choice(["bad", 3])} if rng.random() < 0.5 else {}
    circuit.add_gate(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE"]),
                     expr=rng.choice(["rec[-1] * rec[-2]", "rec[-1] + 1"]), **label)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_store_dem_compile_matches_the_generic_build(q, monkeypatch):
    """
    The fused native compile (_store_compiled), the store split (_store_split) and the generic
    build give the same model or error, with the verdicts on the detectors unknown, read without
    compiling them (_linear_terms) or known.
    """
    import sdim.dem as dem_module
    import sdim.program as program_module
    hits = []
    fused = dem_module._store_compiled

    def spy(*args):
        result = fused(*args)
        hits.append(result is not None)
        return result

    def cold():
        dem_module._KNOWN_FORMS.clear()
        dem_module._STORE_TERMS.clear()
        program_module._DETECTOR_CACHES[:] = [None, {}, {}]

    monkeypatch.setattr(dem_module, "_store_compiled", spy)
    monkeypatch.setattr(dem_module, "_SHARE_COMPILES", False)
    rng = random.Random(11 * q)
    for seed in range(24):
        circuit = _dem_circuit(q, 7000 * q + seed)
        if seed % 7 == 6:
            _break(circuit, rng)
        if seed % 5 == 1:
            _bad_detector(circuit, rng)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
        cold()
        first, again = _dem(circuit), _dem(circuit)     # the second with the verdicts known
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_LINEAR_DECIDERS", None)
            cold()
            compiled = _dem(circuit), _dem(circuit)
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_store_compiled", lambda *args: None)
            split = _dem(circuit)
            m.setattr(dem_module, "_store_split", lambda *args: None)
            generic = _dem(circuit)
        assert first == generic
        assert again == generic
        assert compiled == (generic, generic)
        assert split == generic
    assert any(hits)
    assert not all(hits)


def _linear_source(rng, negative):
    """A detector expression that _LINEAR_SOURCE matches, mostly with references of one sign."""
    def space():
        return rng.choice(["", "", " ", "  "])

    def literal():
        return str(rng.choice([0, 1, 2, 3, 7, 10, 2 ** 64 + 1, rng.randint(0, 99)]))

    def term():
        sign = negative if rng.random() < 0.95 else not negative
        k = rng.randint(1, 6)
        ref = (f"rec{space()}[{space()}{'-' if sign else rng.choice(['', '+'])}{space()}"
               f"{k if sign else k - 1}{space()}]")
        r = rng.random()
        if r < 0.2:
            return f"{literal()}{space()}*{space()}{ref}"
        if r < 0.4:
            return f"{ref}{space()}*{space()}{literal()}"
        return ref

    parts = [space() + rng.choice(["", "", "-"]) + space() + term()]
    for _ in range(rng.randint(0, 4)):
        parts.append(f"{space()}{rng.choice('+-')}{space()}{term()}")
    return "".join(parts) + space()


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_linear_detectors_read_without_compiling_match_their_verdicts(q, monkeypatch):
    """
    _linear_terms gives what the store resolver makes of a plain linear detector from its compiled
    function's verdict, and a model built cold (nothing compiled) is the one built from the verdicts,
    errors (references out of range) included.
    """
    import sdim.dem as dem_module
    import sdim.program as program_module
    from sdim.dem import DetectorErrorModel
    monkeypatch.setattr(dem_module, "_SHARE_COMPILES", False)
    rng = random.Random(q)

    def cold():
        dem_module._KNOWN_FORMS.clear()
        dem_module._STORE_TERMS.clear()
        program_module._DETECTOR_CACHES[:] = [None, {}, {}]

    def build(circuit):
        try:
            return str(DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False))
        except Exception as error:
            return (type(error), str(error))

    linear = 0
    for _ in range(150):
        negative = rng.random() < 0.7
        sources = [_linear_source(rng, negative) for _ in range(rng.randint(1, 4))]
        assert all(dem_module._LINEAR_SOURCE.fullmatch(s) for s in sources)
        c = Circuit(2, q)
        for _ in range(rng.choice([6, 7, 8, 8, 3])):
            c.add_gate("N1", 0, noise_channel=rng.choice("dfp"), prob=0.01)
            c.add_gate("M", 0)
        for s in sources:
            c.add_gate(rng.choice(["DETECTOR", "DETECTOR", "LOGICAL_OBSERVABLE"]), expr=s)
        cold()
        fast = build(c)
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_LINEAR_DECIDERS", None)
            cold()
            assert build(c) == fast
            # With the verdicts known, the resolver reads each expression from them.
            resolve = dem_module._store_resolver(q)
            for s in sources:
                expected = resolve(s)
                if expected is not None:
                    linear += 1
                    assert dem_module._linear_terms(s, q) == expected, s
    assert linear > 100
    for s in ["rec[-1] + 1", "rec[-1]*rec[-2]", "01*rec[-1]", "rec[-1]\t+ rec[-2]", "+rec[-1]", "rec[-1] - -rec[-2]",
              "rec[\u0661]", "2**rec[-1]", "rec[i]", "rec[-1] -", "(rec[-1])"]:
        assert not dem_module._LINEAR_SOURCE.fullmatch(s), s


def _random_model(q, rng):
    """A model with every kind of mechanism `_sampler_arrays` meets: any probability, empty generators, any coefficients."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    nd, no = rng.randint(0, 9), rng.randint(0, 3)
    n = nd + no
    probs = [0.0, -0.0, -0.25, 1.0, 1.5, 5e-324, 0.5, 1e-3, 1 - 2 ** -53, 0.125, 0.126]
    mechs = []
    for k in range(rng.randint(0, 40)):
        p = rng.choice(probs) if rng.random() < 0.4 else rng.random() * rng.choice([1, 1e-2, 1e-5])
        gens = []
        for _ in range(rng.randint(0, 3)):
            size = rng.randint(0, min(n, 3)) if n else 0
            gens.append({t: rng.choice([rng.randrange(-3 * q, 3 * q), rng.randrange(-2 ** 62, 2 ** 62), 0])
                         for t in rng.sample(range(n), size)})
        mechs.append(ErrorMechanism(p, gens, f"m{k}"))
    return DetectorErrorModel(q, nd, no, mechs)


def _sampler_outcome(dem):
    import sdim.dem as dem_module
    from sdim.fault_count import _probabilities_and_entries
    flat = []
    try:
        cost, args = dem_module._sampler_arrays(dem, flat)
    except Exception as error:  # noqa: BLE001 - the error itself is compared
        return type(error), str(error)
    if len(flat[0]) == 3:
        flat[0] = _probabilities_and_entries(flat[0])

    def key(value):
        if isinstance(value, np.ndarray):
            return value.dtype.str, value.shape, value.flags.c_contiguous, value.tobytes()
        if isinstance(value, (tuple, list)):
            return tuple(map(key, value))
        return type(value), value

    return float(cost).hex(), key(args), key(flat)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_sampler_plan_matches_the_python_path(q, monkeypatch):
    """dem_sampler_plan gives _sampler_arrays' arrays byte for byte, the rows of the sampler, and Python's errors."""
    import sdim.dem as dem_module
    from sdim.dem import ErrorMechanism
    rng = random.Random(q)
    native_runs = 0
    for case in range(250):
        dem = _random_model(q, rng)
        kind = rng.random()
        if dem.mechanisms and kind < 0.15:
            # Each of these is refused by the native plan, and _sampler_arrays then raises or packs it itself.
            m = rng.choice(dem.mechanisms)
            change = rng.choice(["nan", "target", "negative", "float", "bool", "numpy", "big", "tuple"])
            if change == "nan":
                m.probability = float("nan")
            elif change == "float":
                m.probability = 1 if rng.random() < 0.5 else np.float64(0.25)
            elif m.generators and m.generators[0] and change in ("target", "negative", "bool", "numpy", "big"):
                t = next(iter(m.generators[0]))
                if change == "target":
                    m.generators[0][dem.num_detectors + dem.num_observables + rng.randint(0, 2)] = 1
                elif change == "negative":
                    m.generators[0][-1] = 1
                elif change == "bool":
                    m.generators[0][t] = True
                elif change == "numpy":
                    m.generators[0][t] = np.int64(2)
                else:
                    m.generators[0][t] = 1 << 70
            elif change == "tuple":
                m.generators = tuple(m.generators)
        native = _sampler_outcome(dem)
        native_runs += dem_module._native_sampler_plan(dem, q) is not None if dem.mechanisms else 0
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_native_sampler_plan", lambda *args: None)
            python = _sampler_outcome(dem)
            assert native == python, case
            if isinstance(native[0], str) and dem.mechanisms and case % 5 == 0:
                expected = dem.compile_sampler(case, dtype="auto").sample(300)
        if isinstance(native[0], str) and dem.mechanisms and case % 5 == 0:
            got = dem.compile_sampler(case, dtype="auto").sample(300)
            assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(got, expected))
    assert native_runs > 150
    # A model with a table mechanism, and a model holding something other than a list, take the Python path.
    from sdim.dem import DetectorErrorModel
    dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.1, [{0: 1}], "a")])
    assert dem_module._native_sampler_plan(dem, q) is not None
    dem.mechanisms = tuple(dem.mechanisms)
    assert dem_module._native_sampler_plan(dem, q) is None


def _sampler_calls(sampler, rng, q, total):
    """The results of a random sequence of calls of every kind on a compiled sampler, as bytes."""
    out = []
    done = 0
    while done < total:
        shots = rng.choice([0, 1, 2, 5, 31, 32, 33, 255, 256, 300, 700])
        kind = rng.random()
        if kind < 0.1:
            det, obs, fired = sampler.sample(shots, return_fired=True)
            again = sampler.apply_fired(fired)
            out.append([fired.mechanism_index.tobytes(), fired.offsets.tobytes(), fired.coefficients.tobytes(),
                        again[0].tobytes(), again[1].tobytes()])
        elif kind < 0.2 and q == 2:
            det, obs = sampler.sample(shots, bit_packed=True)
        elif kind < 0.25:
            det, obs, discarded = sampler.sample(shots, postselect=np.zeros(sampler.num_detectors, dtype=bool))
            out.append(discarded)
        elif kind < 0.3:
            try:
                det, obs = sampler.sample_with_fault_count(rng.randint(0, 3), min(shots, 40))[:2]
            except ValueError as error:
                out.append(str(error))
                done += shots
                continue
        else:
            det, obs = sampler.sample(shots)
        out.append((det.dtype.str, det.shape, det.flags.c_contiguous, det.flags.writeable, det.tobytes(),
                    obs.dtype.str, obs.shape, obs.tobytes()))
        done += shots
    return out


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_sampler_core_matches_the_python_path(q, monkeypatch):
    """
    A sampler packed by sdim._native's DemSamplerCore has the arrays of `_sampler_arrays` (made on
    demand), and gives the rows, fired lists and fault-count draws of the sampler that
    `_sampler_arrays` packs, under every kind of seed and dtype, with the same errors.
    """
    import sdim.dem as dem_module
    rng = random.Random(1000 + q)
    cores = 0
    for case in range(120):
        dem = _random_model(q, rng)
        if case % 4 == 0 and dem.mechanisms:
            m = rng.choice(dem.mechanisms)
            m.probability = rng.choice([float("nan"), 1, 0.5])
        seed = rng.choice([case, 2 ** 64 - 1 - case, -1, 2 ** 64, [case, 3], np.random.SeedSequence(case), True])
        dtype = rng.choice(["auto", np.int64, np.uint8, np.int16, "int32"])

        def run():
            try:
                sampler = dem.compile_sampler(seed, dtype=dtype)
            except Exception as error:  # noqa: BLE001 - the error itself is compared
                return type(error), str(error)
            return sampler, _sampler_calls(sampler, random.Random(case), q, 1500)

        got = run()
        if not isinstance(got[0], type):
            sampler = dem.compile_sampler(seed, dtype=dtype)
            if sampler._core is not None:
                cores += 1
                flat = []
                plan = dem_module._native_sampler_plan(dem, q, flat)
                assert _sampler_outcome_of(sampler._arrays, sampler._flat()) == _sampler_outcome_of(plan, flat)
                assert sampler._arrays is sampler._arrays and sampler._flat() is sampler._flat()
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_native_sampler_core", lambda *args: None)
            m.setattr(dem_module, "_native_compiled_sampler", lambda *args: None)
            expected = run()
        if isinstance(got[0], type):
            assert got == expected, case
        else:
            assert expected[0]._core is None
            assert got[1] == expected[1], case
    assert cores > 40


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_native_made_sampler_is_the_one_init_makes(q, monkeypatch):
    """
    compile_sampler's sampler made by sdim._native's dem_sampler_new in one call has the attributes
    __init__ sets, in the same order and with equal values, and the same rows, fired lists and
    fault-count draws, with the same errors.
    """
    import sdim.dem as dem_module
    rng = random.Random(3000 + q)
    made = 0
    for case in range(100):
        dem = _random_model(q, rng)
        if case % 5 == 0 and dem.mechanisms:
            rng.choice(dem.mechanisms).probability = rng.choice([float("nan"), 1, 0.0, 0.5])
        seed = rng.choice([case, 2 ** 64 - 1 - case, 0, 2 ** 64 - 1])
        dtype = rng.choice(["auto", np.int64, np.uint8, np.int16, "int32", np.float64])
        try:
            got = dem.compile_sampler(seed, dtype=dtype)
        except Exception as error:  # noqa: BLE001 - the error itself is compared
            got = (type(error), str(error))
        try:
            expected = dem_module.CompiledDemSampler(dem, seed, dtype)
        except Exception as error:  # noqa: BLE001
            expected = (type(error), str(error))
        if isinstance(expected, tuple):
            assert got == expected, case
            continue
        if dem_module._native_compiled_sampler(dem, seed, dtype) is not None:
            made += 1
        a, b = vars(got), vars(expected)
        assert list(a) == list(b), case
        for name in a:
            x, y = a[name], b[name]
            if name == "_core":
                assert (x is None) == (y is None) and (x is None or x.key == y.key)
            elif name == "_stream":
                assert type(x) is type(y) and list(vars(x)) == list(vars(y)) and x._key == y._key
                assert x._ahead == y._ahead and x._kept[0] == y._kept[0] and x._kept[1].shape == y._kept[1].shape
            elif name in ("_lock", "_made_lock"):
                assert type(x) is type(y) and x is not y and not x.locked() and a["_lock"] is not a["_made_lock"]
            else:
                assert _value_key(x) == _value_key(y), (case, name)
        assert _sampler_calls(got, random.Random(case), q, 1500) == _sampler_calls(expected, random.Random(case), q,
                                                                                    1500), case
    assert made > 40


def _value_key(value):
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.flags.c_contiguous, value.tobytes()
    if isinstance(value, (tuple, list)):
        return type(value), tuple(map(_value_key, value))
    return type(value), value


def _sampler_outcome_of(arrays, flat):
    cost, args = arrays
    return float(cost).hex(), _value_key(args), _value_key(flat)


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_block_states_and_sum_match_numpy(monkeypatch):
    import sdim.dem as dem_module
    native = _backend._native()
    rng = random.Random(7)
    for _ in range(200):
        key = (rng.getrandbits(64), rng.getrandbits(64) | 1)
        first, count = rng.choice([0, 1, 5, rng.getrandbits(62), (1 << 62) - 1]), rng.randint(0, 70)
        got = dem_module._block_states(key, first, count)
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native_module", False)
            expected = dem_module._block_states(key, first, count)
        assert got.dtype == expected.dtype and got.shape == expected.shape and np.array_equal(got, expected)
    # NumPy before 2.3 adds the sums of buffers of np.getbufsize() items in turn, so x.sum() is the
    # one pairwise sum of numpy_sum only up to a buffer there; dem._pairwise_sum is it everywhere.
    whole = np.lib.NumpyVersion(np.__version__) >= "2.3.0"
    nrng = np.random.default_rng(3)
    for size in list(range(0, 300)) + [1000, 4097, 8191, 8192, 8193, 50001]:
        x = nrng.random(size) * nrng.integers(1, 60, size)
        assert native.numpy_sum(x) == dem_module._pairwise_sum(x)
        if whole or size <= np.getbufsize():
            assert native.numpy_sum(x) == float(x.sum())


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_sampler_cost_matches_numpy_past_one_buffer(monkeypatch):
    """The cost of a sampler with more live mechanisms than a NumPy buffer holds is the same bits
    from DemSamplerCore as from `_sampler_arrays`' own steps, on NumPy before 2.3 as well (where
    the seed gives costs that differ in the last bits at each size without `dem._pairwise_sum`)."""
    import sdim.dem as dem_module
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    rng = random.Random(11)
    for n in (8193, 3 * 8192 + 5, 50001):
        mechs = [ErrorMechanism(rng.random() * rng.choice([1, 1e-2, 1e-5]), [{rng.randrange(6): rng.randrange(1, 3)}],
                                f"m{k}") for k in range(n)]
        dem = DetectorErrorModel(3, 6, 0, mechs)
        sampler = dem.compile_sampler(n)
        assert sampler._core is not None
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_native_sampler_plan", lambda *args: None)
            expected = dem_module._sampler_arrays(dem)
        assert float(sampler._arrays[0]).hex() == float(expected[0]).hex(), n


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_fused_dem_compile_fields_match_the_python_compile(q, monkeypatch):
    """
    dem_compile_store, which runs its passes on buffers with no arrays between them, gives every
    field of the _Compiled that the Python steps of `_compile` give, on random plain circuits.
    """
    import sdim.dem as dem_module
    monkeypatch.setattr(dem_module, "_SHARE_COMPILES", False)
    hits = 0
    for seed in range(40):
        circuit = _dem_circuit(q, 91000 * q + seed)
        try:
            native = dem_module._compile(circuit)
            fused = dem_module._store_compiled(_backend.compile_operations(circuit), circuit, circuit.num_qudits,
                                               int(circuit.dimension))
        except Exception as error:
            native, fused = (type(error), str(error)), None
        with monkeypatch.context() as m:
            m.setattr(dem_module, "_store_compiled", lambda *args: None)
            try:
                python = dem_module._compile(circuit)
            except Exception as error:
                python = (type(error), str(error))
        if isinstance(python, tuple):
            assert native == python
            assert fused is None
            continue
        if fused is None:
            continue
        hits += 1
        for got in (native, fused):
            for name in ("dimension", "num_detectors", "num_observables", "detector_labels", "observable_labels",
                         "ir_index", "gate_id", "codes", "channels", "q0", "q1", "prob", "pi", "tables"):
                assert getattr(got, name) == getattr(python, name), name
                assert [type(v) for v in getattr(got, name) or []] == [type(v) for v in getattr(python, name) or []] \
                    if isinstance(getattr(python, name), list) else True
            for name in ("probe_start", "ptr", "tgt", "val"):
                assert getattr(got, name).dtype == np.int64
                np.testing.assert_array_equal(getattr(got, name), getattr(python, name))
    assert hits >= 5


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_seed_stream_key_matches_seed_sequence():
    """seed_stream_key(seed) is _stream_key(SeedSequence(seed)) for every int seed in [0, 2**64)."""
    import sdim.dem as dem_module
    native = _backend._native()
    rng = random.Random(11)
    seeds = [0, 1, 2, 255, 256, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, (1 << 64) - 1, (1 << 63)]
    seeds += [rng.getrandbits(rng.choice([8, 31, 32, 33, 63, 64])) for _ in range(3000)]
    for seed in seeds:
        assert native.seed_stream_key(seed) == dem_module._stream_key(np.random.SeedSequence(seed)), seed
    for seed in (-1, 1 << 64, 1 << 100):
        assert native.seed_stream_key(seed) is None


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3, 65537])
def test_int_seeded_sampler_matches_its_seed_sequence(q, monkeypatch):
    """
    A sampler with an int seed (stream key from sdim._native, fault-count draws made on first use)
    gives the rows and fault-count draws of the one seeded with SeedSequence(seed), or with no
    extension, also when its lazy fields are first made from many threads at once.
    """
    import threading
    rng = random.Random(q + 5)
    runs = 0
    for case in range(40):
        dem = _random_model(q, rng)
        if not dem.mechanisms:
            continue
        seed = rng.choice([0, 1 << 32, (1 << 64) - 1, rng.getrandbits(64), rng.getrandbits(20)])
        try:
            expected = dem.compile_sampler(np.random.SeedSequence(seed)).sample(200)
        except Exception as error:  # noqa: BLE001 - the same error from both
            with pytest.raises(type(error)):
                dem.compile_sampler(seed).sample(200)
            continue
        runs += 1
        got = dem.compile_sampler(seed).sample(200)
        assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(got, expected)), case
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native_module", False)
            python = dem.compile_sampler(seed).sample(200)
        assert all(np.array_equal(a, b) for a, b in zip(python, expected)), case
        if case % 4 == 0:
            k = min(1, len(dem.mechanisms))
            try:
                want = dem.compile_sampler(np.random.SeedSequence(seed)).sample_with_fault_count(k, 50)
            except ValueError as error:
                want = str(error)
            sampler = dem.compile_sampler(seed)
            made, barrier = [], threading.Barrier(4)

            def touch():
                barrier.wait()
                made.append((sampler._fault_count, sampler._scratch))

            threads = [threading.Thread(target=touch) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert all(a is made[0][0] and b is made[0][1] for a, b in made)
            if isinstance(want, str):
                with pytest.raises(ValueError) as raised:
                    sampler.sample_with_fault_count(k, 50)
                assert str(raised.value) == want
            else:
                have = sampler.sample_with_fault_count(k, 50)
                assert all(np.array_equal(a, b) for a, b in zip(have, want)), case
    assert runs >= 20


def _tableau_fingerprint(tableau):
    if tableau is None:
        return None
    def key(value):
        if isinstance(value, np.ndarray):
            return ("array", value.dtype.str, value.shape, value.tobytes(), value.flags.c_contiguous,
                    value.flags.writeable)
        if isinstance(value, tuple):
            return tuple(map(key, value))
        return (type(value), value)
    return type(tableau), [(k, key(v)) for k, v in vars(tableau).items()]


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_fresh_tableau_matches_the_python_body(monkeypatch):
    from sdim import program
    native = _backend._native()
    python = SimpleNamespace(**{name: getattr(native, name) for name in dir(native) if not name.startswith("__")})
    python.fresh_tableau = lambda *args: None
    rng = random.Random(7)
    made = 0
    for trial in range(300):
        q = rng.choice(DIMENSIONS + [4, 9, 2 ** 31 + 11])
        n = rng.randint(0, 6)
        tableau = ExtendedTableau(n, q) if q in DIMENSIONS else ExtendedTableau(n, 3)
        if q not in DIMENSIONS:
            tableau.dimension = q
        for key in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
            value = getattr(tableau, key)
            value[...] = np.array([rng.randrange(-5, 5) for _ in range(value.size)]).reshape(value.shape)
        r = rng.random()
        if r < 0.1:
            tableau.extra = rng.choice(["kept", 3, 1.5, None, True, [1], (2,), b"x"])
        elif r < 0.15:
            tableau.z_block = np.asfortranarray(tableau.z_block) if n > 1 else tableau.z_block
        elif r < 0.2:
            tableau.x_block = tableau.z_block
        elif r < 0.25:
            tableau.phase_vector = tableau.phase_vector.astype(np.int32)
        elif r < 0.3:
            del tableau.destab_x_block
        elif r < 0.35:
            tableau.num_qudits = rng.choice([float(n), -1, n + 1, 2 ** 70])
        elif r < 0.4:
            tableau.dimension = rng.choice([2.0, 1, 2 ** 70, True])
        elif r < 0.45:
            tableau.phase_vector = tableau.phase_vector.astype(">i8")
        elif r < 0.5:
            tableau.z_block = tableau.z_block[:, :] if n else tableau.z_block
            tableau.z_block.flags.writeable = False
        before = _tableau_fingerprint(tableau)
        try:
            got = _tableau_fingerprint(program._fresh_tableau(tableau))
        except Exception as error:
            got = (type(error), str(error))
        assert _tableau_fingerprint(tableau) == before
        with monkeypatch.context() as m:
            m.setattr(_backend, "_native", lambda: python)
            try:
                expected = _tableau_fingerprint(program._fresh_tableau(tableau))
            except Exception as error:
                expected = (type(error), str(error))
        assert got == expected, trial
        made += got is not None and type(got) is tuple and got[0] is ExtendedTableau
    assert made > 100


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("count", [0, 1, 5, 1000])
def test_native_noise_defaults_match_numpy(count):
    expected = (np.full(count, -1, dtype=np.int64), np.zeros(0, dtype=np.float64), np.full(count, -1, dtype=np.int64),
                np.zeros(count, dtype=np.int64), np.zeros(0, dtype=np.float64), np.zeros((0, 4), dtype=np.int64))
    got = _backend._native().noise_defaults(count)
    assert len(got) == 6 and len({id(a) for a in got}) == 6
    for a, b in zip(got, expected):
        assert type(a) is np.ndarray and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        assert a.flags.c_contiguous and a.flags.writeable and a.flags.owndata


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("numpy_defaults", [False, True])
def test_supplied_table_columns_need_no_per_row_defaults(numpy_defaults):
    import tracemalloc
    from contextlib import nullcontext
    from sdim import program

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    count = 32768
    c = Circuit(2, 2)
    c.add_gate("N1", [0] * count, prob=0.001)
    tables = program._TableRows(2)
    fast = program._store_ir(c, 2, 2, tables)
    assert fast is not None and len(fast) == 10 and len(fast[1]) == count
    with _backend._without_native() if numpy_defaults else nullcontext():
        tracemalloc.start()
        try:
            model = program._store_build_ir(c, 2, 2, True, 1, fast=fast, tables=tables, ir=False)[3]
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert model.table_offset is fast[7] and model.table_size is fast[8]
    assert np.all(model.cdf_offset == -1)
    assert peak < model.cdf_offset.nbytes + 64 * 1024


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_tableau_identity_copies_and_basis_check_match_numpy():
    from sdim.program import _default_tableau
    from sdim.tableau import tableau_prime
    native = _backend._native()
    for n in list(range(0, 12)) + [40]:
        got, expected = _default_tableau(n, 3).__dict__, tableau_prime.default_extended_tableau(n, 3).__dict__
        assert list(got) == list(expected)
        for key, value in expected.items():
            if isinstance(value, np.ndarray):
                other = got[key]
                assert type(other) is np.ndarray and other.dtype == value.dtype and other.shape == value.shape
                assert np.array_equal(other, value) and other.flags.c_contiguous and other.flags.writeable
                assert other.flags.owndata
            else:
                assert got[key] == value and type(got[key]) is type(value)
    assert native.tableau_identity(-1) is None and native.tableau_identity(1 << 20) is None
    rng = np.random.default_rng(5)
    for n in (0, 1, 2, 5):
        arrays = [rng.integers(-9, 9, (n, n)), rng.integers(-9, 9, (n, n)), rng.integers(-9, 9, n),
                  rng.integers(-9, 9, (n, n)), rng.integers(-9, 9, (n, n)), rng.integers(-9, 9, n)]
        arrays[1].flags.writeable = False
        copies = native.tableau_copies(*arrays, n)
        assert len(copies) == 6
        for copy_, array in zip(copies, arrays):
            assert copy_ is not array and np.array_equal(copy_, array) and copy_.dtype == array.dtype
            assert copy_.shape == array.shape and copy_.flags.writeable and copy_.flags.c_contiguous
        bad = [
            [arrays[0].astype(np.int32)] + arrays[1:],
            [arrays[0].astype(">i8")] + arrays[1:],
            [arrays[0].view(type("Sub", (np.ndarray,), {}))] + arrays[1:],
            [arrays[0].tolist()] + arrays[1:],
            arrays[:2] + [arrays[2].reshape(1, n)] + arrays[3:],
            [arrays[0], arrays[0]] + arrays[2:],
        ]
        if n > 1:
            bad.append([np.asfortranarray(arrays[0])] + arrays[1:])
            bad.append([np.zeros((n, 2 * n), dtype=np.int64)[:, ::2]] + arrays[1:])
        for case in bad:
            assert native.tableau_copies(*case, n) is None
        assert native.tableau_copies(*arrays, n + 1) is None
    for _ in range(300):
        d = int(rng.choice([1, 2, 3, 5, 7, 65537, 2147483629, (1 << 63) - 1]))
        shape = tuple(rng.integers(0, 5, rng.integers(0, 3)))
        x = np.asarray(rng.integers(-3, 4, shape) * (d if rng.random() < 0.5 else int(rng.integers(1, 3))))
        # NumPy 1.23 gives int64 times a Python int >= 2**32 the equal but distinct longlong
        # dtype, which basis_state leaves to the Python code (None).
        x = x.astype(np.int64)
        if x.size and rng.random() < 0.3:
            x.ravel()[0] = -(1 << 63)
        expected = not x.any() or not (x % d != 0).any()
        assert native.basis_state(x, d) is expected
        assert native.basis_state(x.astype(np.int32), d) is None and native.basis_state(x, float(d)) is None
    assert native.basis_state(np.zeros(3, dtype=np.int64), 0) is None
    assert native.basis_state(np.zeros(3, dtype=np.int64), 1 << 63) is None


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_modulo_decides_as_the_kernel_after_an_array_changes(monkeypatch):
    """
    ExtendedTableau.modulo reduces in C++ with the parameters that _fast_params cached for the
    arrays' identities.  An array changed in place after that gets the same values, error and later
    decision as from the numba kernel that modulo runs without the extension.
    """
    import warnings
    names = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")

    def change(array, what):
        # NumPy 2.5 deprecates setting shape and dtype; a NumPy without the setters skips the case.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            if what == "read-only":
                array.flags.writeable = False
            elif what == "unaligned":
                array.flags.aligned = False
            elif what == "one row":
                array.shape = (1, array.size)
            elif what == "one column":
                array.shape = (array.size, 1)
            elif what == "big-endian":
                array.dtype = np.dtype(">i8")

    def run(n, d, name, what, python):
        rng = np.random.default_rng([n, d])
        tableau = ExtendedTableau(n, d)
        for key in names:
            getattr(tableau, key)[...] = rng.integers(-3 * d, 3 * d, getattr(tableau, key).shape)
        assert tableau._fast_params() is not None
        try:
            change(getattr(tableau, name), what)
        except AttributeError:
            return None
        with monkeypatch.context() as m:
            if python:
                m.setattr(_backend, "_native", lambda: None)
            try:
                tableau.modulo()
                outcome = None
            except Exception as error:
                outcome = (type(error), str(error))
        arrays = [(a.dtype.str, a.shape, a.flags.writeable, a.tobytes()) for a in tableau._arrays()]
        return outcome, arrays, tableau._fast_params()

    cases = [("x_block", what) for what in ("unchanged", "read-only", "unaligned", "one row", "big-endian")]
    cases += [("phase_vector", what) for what in ("read-only", "unaligned", "one column")]
    for n, d in ((1, 2), (3, 3), (4, 5)):
        for name, what in cases:
            got = run(n, d, name, what, False)
            assert got == run(n, d, name, what, True), (n, d, name, what)
            if what == "unchanged":
                assert got[0] is None and all(np.frombuffer(a[3], np.int64).min() >= 0 for a in got[1])


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("before, after", [(0, 15), (15, 0), (17, 15)])
def test_packed_frame_setup_declines_changed_slot_counts(before, after):
    op = np.array([before], dtype=np.int64)
    zero = np.zeros(1, dtype=np.int64)

    class Target:
        def __dlpack_device__(self):
            return zero.__dlpack_device__()

        def __dlpack__(self, *args, **kwargs):
            op[0] = after
            return zero.__dlpack__()

    linear = (Target(), zero, zero, zero, zero)
    result = _backend._native().packed_frame_setup(
        op, zero, np.zeros(1, dtype=bool), zero, 1, 1, 0, int(before == 17), 0, 256, 2,
        0.0, 1.0, 1, 1 << 20, 65536, 1 << 18, 1 << 18, True, linear, 1, None, 0)
    assert op[0] == after
    assert result is None


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("q", [2, 3])
def test_bounded_packed_frame_setup_decides_as_the_exact_rate(q, monkeypatch):
    """
    packed_frame_setup with bounds of the expected events in place of the rate gives what it gives
    with the rate that frame_packed computes, or asks for that rate, on random noise near and far
    from its thresholds, also where the event cap sets the super-block.
    """
    import sdim.frame_packed as frame_packed
    native = _backend._native()
    calls = []

    def capture(*arguments):
        calls.append(list(arguments))
        return None

    circuit = Circuit(6, q)
    for k in range(20):
        circuit.add_gate("H", k % 6)
        circuit.add_gate("CNOT", k % 6, (k + 1) % 6)
        circuit.add_gate("N1", k % 6, prob=0.001, noise_channel="d")
        circuit.add_gate("M", k % 6)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    with monkeypatch.context() as m:
        m.setattr(native, "packed_frame_setup", capture)
        Program(circuit).sample_detectors(shots=1000, dtype="auto")
    assert calls
    base = calls[0]
    assert base[13] == -1
    other = int(np.count_nonzero((base[0] != 17) & (base[0] != 18)))
    limit = frame_packed._EVENTS_PER_OP[q] * other
    rng = np.random.default_rng(q)

    def same(a, b, buffers=False):
        if isinstance(a, np.ndarray):
            return (isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
                    and (buffers or np.array_equal(a, b)))
        if isinstance(a, tuple):
            return (isinstance(b, tuple) and len(a) == len(b)
                    and all(same(x, y, buffers or i == 2) for i, (x, y) in enumerate(zip(a, b))))
        return a == b and type(a) is type(b)

    decided = asked = capped = 0
    for case in range(600):
        count = int(rng.integers(0, 40))
        modes = rng.choice([0, 1, 2, 2, 2, 3] if case % 4 == 0 else [0, 1, 2, 2, 2], count).astype(np.int64)
        target = limit * rng.uniform(0.3, 1.7) if case % 3 else 10.0 ** rng.uniform(-14, 4)
        log_q = np.log1p(-np.minimum(rng.dirichlet(np.ones(max(count, 1)))[:count] * target, 0.999999))
        if case % 7 == 0 and count:
            log_q[rng.integers(0, count)] = rng.choice([0.0, -0.0, np.nan, 0.5, -np.inf, -1e-300])
        stream = SimpleNamespace(modes=modes, log_q=log_q, cdf_data=np.full(4, 0.25),
                                 cdf_offset=np.zeros(count, dtype=np.int64))
        with np.errstate(all="ignore"):
            rate = frame_packed._expected_events_per_shot(stream)
        for super_block, cap in ((base[14], base[16]), (1 << 10, base[16]), (base[14], 1 << 10)):
            exact = list(base)
            exact[11], exact[14], exact[16], exact[23] = rate, super_block, cap, False
            bounded = list(exact)
            bounded[11], bounded[23], bounded[24], bounded[25] = 0.0, True, modes, log_q
            try:
                expected = native.packed_frame_setup(*exact)
            except OverflowError:
                expected = OverflowError
            got = native.packed_frame_setup(*bounded)
            if type(got) is str:
                assert got == "rate"
                asked += 1
            else:
                decided += 1
                assert same(got, expected), (case, rate)
                if type(expected) is tuple and expected[0] is True:
                    # Decided where the event cap sets the super-block (below what no noise gives).
                    free = list(exact)
                    free[11] = 0.0
                    capped += native.packed_frame_setup(*free)[1][6] != expected[1][6]
    assert decided > 300 and asked > 20 and capped > 20


@pytest.mark.parametrize("q", [2, 3, 7])
def test_sampler_calls_of_few_rows_continue_one_stream(q):
    """
    Calls of a few rows (each drawing a new block only up to them), mixed with the other kinds of
    call, give the rows of one call for all the shots, and keep the sampler's own walk plan.
    """
    from sdim.dem import DetectorErrorModel
    rng = random.Random(q)
    for seed in range(6):
        dem = DetectorErrorModel.from_circuit(_dem_circuit(q, 900 + seed), check_dimension_prime=False)
        if not dem.mechanisms:
            continue
        whole = dem.compile_sampler(seed).sample(3000)
        sampler = dem.compile_sampler(seed)
        parts, total = [], 0
        while total < 3000:
            shots = min(3000 - total, rng.choice([1, 2, 5, 31, 32, 33, 255, 256, 300]))
            kind = rng.random()
            if kind < 0.15:
                det, obs, _ = sampler.sample(shots, return_fired=True)
            elif kind < 0.25 and q == 2:
                det, obs = sampler.sample(shots, bit_packed=True)
                det = np.unpackbits(det, axis=1, bitorder="little")[:, :dem.num_detectors].astype(whole[0].dtype)
                obs = np.unpackbits(obs, axis=1, bitorder="little")[:, :dem.num_observables].astype(whole[1].dtype)
            else:
                det, obs = sampler.sample(shots)
            parts.append((det, obs))
            total += shots
        assert np.array_equal(np.concatenate([p[0] for p in parts]), whole[0])
        assert np.array_equal(np.concatenate([p[1] for p in parts]), whole[1])


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_kept_scratch_does_not_change_results():
    """
    The native compile keeps its working vectors per thread between calls: DEMs and frame samples
    made after larger and smaller circuits, and DEMs made from several threads at once, are those
    of a thread that has made nothing before.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from sdim.dem import DetectorErrorModel

    circuits = [_dem_circuit(q, 1300 + s) for q in (2, 3, 5) for s in range(6)]
    circuits += [_ir_circuit(q, 1400 + s) for q in (2, 3) for s in range(4)]

    def dem(c):
        try:
            return str(DetectorErrorModel.from_circuit(c, check_dimension_prime=False))
        except Exception as error:
            return (type(error), str(error))

    def both(c):
        return dem(c), _frame_run(c, 11, 40)[0]

    def fresh(c):
        box = []
        t = threading.Thread(target=lambda: box.append(both(c)))
        t.start()
        t.join()
        return box[0]

    expected = [fresh(c) for c in circuits]
    order = list(range(len(circuits)))
    random.Random(5).shuffle(order)
    order.sort(key=lambda i: -len(_backend.compile_operations(circuits[i])))
    for i in order:
        assert both(circuits[i]) == expected[i]
    # The DEM build borrows NumPy's global generator, so only DEMs are made concurrently.
    with ThreadPoolExecutor(4) as pool:
        for i, got in zip(order * 3, pool.map(dem, [circuits[i] for i in order * 3])):
            assert got == expected[i][0]
    for i in order:
        assert _frame_run(circuits[i], 11, 40)[0] == expected[i][1]


@pytest.fixture
def previous_stream(monkeypatch):
    """The stream before sdim.frame_chain's (SDIM_FRAME_CHAIN=0), which PackedDraw2's own draw pass
    and the Python loop of _run_native draw: the tests of that loop run on it."""
    from sdim import frame_chain
    monkeypatch.setattr(frame_chain, "ENABLED", False)

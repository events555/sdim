"""
Tests for the frame samplers' cache of one Program between calls (`sdim.program._FrameCache`).

The oracle is a fresh Program per call, which builds everything again and runs the reference
shot: every call on one Program must return the same arrays, leave Python's `random` and NumPy's
global generator in the same states, and leave the same `measurement_results` and
`stabilizer_tableau`, as a fresh Program called from the same states. That holds across
changes to the circuits, their instructions and params, and the initial tableau between calls.
"""

import contextlib
import copy
import copyreg
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import program as sdim_program
from sdim._backend import _native

DIMENSIONS = (2, 3, 5, 65537, 1000003, 2147483629)


@pytest.fixture(autouse=True)
def _first_call_caches(monkeypatch):
    """These tests pin the first-call cache at its cap (as it ships), with no floor on the size
    of the frame plan (see test_first_call_cache_floor for the floor)."""
    monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", sdim_program._FIRST_CALL_CACHE_CAP)
    monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_MIN_PLAN_BYTES", 0)


def _memory(d, rounds=3, n=4, p=0.02):
    """A repetition code memory with X-basis checks, so the reference shot has random outcomes."""
    data, anc = list(range(n)), list(range(n, 2 * n - 1))
    c = Circuit(2 * n - 1, d)
    c.add_gates("H", data)
    for r in range(rounds):
        c.add_gates("RESET", anc)
        c.add_gates("N1", data, prob=p)
        for i, a in enumerate(anc):
            c.add_gate("CZ", data[i], a)
            c.add_gate("CZ_INV", data[i + 1], a)
            c.add_gate("N2", data[i], a, prob=p)
        c.add_gates("M", anc)
        for i in range(n - 1):
            c.add_gate("DETECTOR", expr=f"rec[{-(n - 1) + i}]" if r == 0 else
                       f"rec[{-(n - 1) + i}] - rec[{-2 * (n - 1) + i}]")
    c.add_gates("M_X", data)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _state():
    return random.getstate(), np.random.get_state()


def _set(state):
    random.setstate(state[0])
    np.random.set_state(state[1])


def _values(results):
    return [[[m.measurement_value for m in shots] for shots in rounds] for rounds in results]


def _tableau(program):
    t = program.stabilizer_tableau
    return [np.array(a) for a in (t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block,
                                  t.destab_phase_vector)]


def _call(program, method, shots):
    """The arrays of one call, the chunks of an iterator joined."""
    if method.startswith("sample"):
        out = getattr(program, method)(shots, dtype="auto")
        return out if isinstance(out, tuple) else (out,)
    chunks = [c if isinstance(c, tuple) else (c,) for c in getattr(program, method)(shots, chunk_size=64, dtype="auto")]
    return tuple(np.concatenate(parts) for parts in zip(*chunks))


def _same_arrays(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)
                                    for x, y in zip(a, b))


@contextlib.contextmanager
def _unshared():
    """Programs that keep to their own caches and make none at their first call, as a fresh program
    did before caches were shared or made at first calls: a fresh program's call builds everything."""
    first_call_bytes, share = sdim_program._FIRST_CALL_CACHE_BYTES, sdim_program._SHARE_FRAME_CACHES
    sdim_program._SHARE_FRAME_CACHES = False
    sdim_program._FIRST_CALL_CACHE_BYTES = 0
    try:
        yield
    finally:
        sdim_program._SHARE_FRAME_CACHES = share
        sdim_program._FIRST_CALL_CACHE_BYTES = first_call_bytes


def _check_against_fresh(program, method, shots, make_fresh):
    """One call on `program`, and one on a fresh program from the same states: equal in every way."""
    start = _state()
    got = _call(program, method, shots)
    after = _state()
    fresh = make_fresh()
    _set(start)
    with _unshared():
        want = _call(fresh, method, shots)
    assert _same_arrays(got, want)
    assert random.getstate() == after[0]
    assert np.array_equal(np.random.get_state()[1], after[1][1]) and np.random.get_state()[2] == after[1][2]
    _set(after)
    return fresh


@pytest.mark.parametrize("d", DIMENSIONS)
def test_repeated_calls_equal_fresh_programs(d):
    c = _memory(d)
    random.seed(d)
    np.random.seed(d % 2 ** 32)
    program = Program(c)
    methods = ["sample_detectors", "sample_detectors", "sample_detectors", "sample_measurements",
               "iter_detectors", "sample_detectors", "iter_measurements", "sample_measurements"]
    for k, method in enumerate(methods):
        fresh = _check_against_fresh(program, method, 50 + 13 * k, lambda: Program(c))
        assert _values(program.measurement_results) == _values(fresh.measurement_results)
        assert all(np.array_equal(a, b) for a, b in zip(_tableau(program), _tableau(fresh)))
    assert program._frame_cache is not None


def test_same_random_state_reuses_the_reference_outcomes():
    """sample_measurements from the cached shot's own state takes its outcomes from the cache."""
    c = _memory(3)
    program = Program(c)
    for _ in range(4):
        random.seed(7)
        np.random.seed(7)
        got = program.sample_measurements(40)
        random.seed(7)
        np.random.seed(7)
        assert np.array_equal(got, Program(c).sample_measurements(40))
    assert program._frame_cache is not None


@pytest.mark.parametrize("d", DIMENSIONS)
def test_new_random_states_use_the_affine_reference(d):
    """sample_measurements from fresh random states: the reference outcomes from the affine model
    (sdim._reference_affine) equal the reference shot run again, results and tableau included."""
    c = _memory(d, rounds=4)
    program = Program(c)
    for k in range(5):
        random.seed(1000 * d + k)
        np.random.seed((d + k) % 2 ** 32)
        fresh = _check_against_fresh(program, "sample_measurements", 30 + 17 * k, lambda: Program(c))
        if k in (1, 3):
            assert _values(program.measurement_results) == _values(fresh.measurement_results)
            assert all(np.array_equal(a, b) for a, b in zip(_tableau(program), _tableau(fresh)))
    cache = program._frame_cache
    assert cache is not None and cache.affine


def _random_circuit(rng, d):
    """A random Clifford circuit with noise, resets and Z/X measurements, so the reference shot has random
    outcomes that later gates feed back on."""
    n = rng.randint(2, 6)
    c = Circuit(n, d)
    for _ in range(rng.randint(4, 30)):
        kind = rng.random()
        if kind < 0.35:
            c.add_gate(rng.choice(["H", "H_INV", "P", "X", "Z"]), rng.randrange(n))
        elif kind < 0.6:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(["CNOT", "CZ", "SWAP", "CNOT_INV"]), a, b)
        elif kind < 0.7:
            c.add_gate("N1", rng.randrange(n), prob=0.05)
        elif kind < 0.75:
            c.add_gate("N2", *rng.sample(range(n), 2), prob=0.05)
        elif kind < 0.82:
            c.add_gate("RESET", rng.randrange(n))
        else:
            c.add_gate(rng.choice(["M", "M_X"]), rng.randrange(n))
    c.add_gates("M", list(range(n)))
    return c


@pytest.mark.parametrize("d", (2, 3, 5))
def test_affine_reference_equals_the_reference_shot_on_random_circuits(d):
    """Over random circuits and random states, sample_measurements of a cached program, whose reference
    outcomes come from the affine model, equals a fresh program that runs the reference shot."""
    rng = random.Random(d)
    models = 0
    for case in range(12):
        c = _random_circuit(rng, d)
        program = Program(c)
        for k in range(6):
            random.seed(rng.getrandbits(64))
            np.random.seed(rng.getrandbits(32))
            _check_against_fresh(program, "sample_measurements", rng.choice([1, 7, 64, 65, 130]), lambda: Program(c))
        cache = program._frame_cache
        models += bool(cache is not None and cache.affine)
    assert models >= 6


@pytest.mark.parametrize("d", (2, 3))
def test_model_that_mispredicts_falls_back_to_the_reference_shot(d, monkeypatch):
    """A model that does not predict the checked reference shot is not used: calls run the reference shot
    again and equal fresh programs, and the model is given up after its check against the cached shot."""
    from sdim import _reference_affine

    real = _reference_affine.build
    built = []

    class Wrong:
        def __init__(self, model):
            self.model = model

        def outcomes(self, draws):
            out = np.array(self.model.outcomes(draws), copy=True)
            out[-1] = (out[-1] + 1) % d
            return out

    def wrong(*args):
        model = real(*args)
        built.append(model)
        return None if model is None else Wrong(model)

    monkeypatch.setattr(_reference_affine, "build", wrong)
    c = _memory(d, rounds=4)
    program = Program(c)
    for k in range(6):
        random.seed(500 * d + k)
        np.random.seed(k)
        fresh = _check_against_fresh(program, "sample_measurements", 20 + 9 * k, lambda: Program(c))
        assert _values(program.measurement_results) == _values(fresh.measurement_results)
    cache = program._frame_cache
    assert cache is not None and cache.affine is False
    assert built and all(m is not None for m in built)


@pytest.mark.skipif(_native() is None, reason="needs sdim._native")
def test_cached_pauli_tables_still_notice_nested_edits(monkeypatch):
    from sdim.circuit import operations_of

    c = Circuit(1, 2)
    c.add_gate("N1", 0, pauli_probs={("*", 0): 0.125, (0, "*"): 0.25})
    c.add_gate("M", 0)
    table = operations_of(c).blocks[0][4]["pauli_probs"]
    program = Program(c)
    program.sample_measurements(64)
    program.sample_measurements(64)
    cache = program._frame_cache
    assert cache is not None
    with monkeypatch.context() as m:
        def slow_path(*args):
            raise AssertionError("unchanged plain Pauli weights used Python comparison")

        m.setattr(sdim_program, "_same_value", slow_path)
        assert cache.same_circuits([c])
    table[("*", 0)] = 0.5
    assert not cache.same_circuits([c])
    table[("*", 0)] = np.float64(0.125)
    assert not cache.same_circuits([c])
    table[("*", 0)] = 0.125
    assert cache.same_circuits([c])
    first = next(iter(table))
    table[first] = table.pop(first)
    assert not cache.same_circuits([c])


@pytest.mark.skipif(_native() is None, reason="needs sdim._native")
def test_store_snapshot_holds_independent_pauli_weights():
    from sdim.circuit import operations_of

    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={("*", 0): 0.125, (0, "*"): 0.25})
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    table = operations_of(c).blocks[0][4]["pauli_probs"]
    program = Program(c)
    program.sample_detectors(64)
    cache = program._frame_cache
    assert cache.store_params and not cache.params
    key = next(iter(table))
    old = table[key]
    table[key] = float(str(old))
    assert cache.same_circuits([c])
    table[key] = np.float64(old)
    assert not cache.same_circuits([c])
    table[key] = old
    table[key] = table.pop(key)
    assert not cache.same_circuits([c])
    table[key] = 0.0625
    _check_against_fresh(program, "sample_detectors", 256, lambda: Program(c))
    assert cache.frozen_circuits()[0].operations[0].params["pauli_probs"][key] == old


def test_all_plain_params_check():
    """_all_plain, which the cache's snapshot takes for thousands of params dicts, is all(_plain_params)."""
    import collections
    cases = [[], [{}], [{"prob": 0.1, "noise_channel": "f"}, {}], [{"a": 1, "b": True, "c": None}],
             [{}, collections.OrderedDict()], [{"p": np.float64(0.1)}], [{"d": [0.9, 0.1]}], [{"d": {"x": 1}}],
             [{}, {"t": (1, 2)}], [{}, None], [{"p": 0.1}, {"q": 1 + 2j}], [{}] * 3 + [{"r": np.arange(2)}]]
    for params in cases:
        assert sdim_program._all_plain(params) == all(map(sdim_program._plain_params, params)), params


@pytest.mark.skipif(_native() is None, reason="sdim._native's check")
def test_store_params_snapshot_and_same():
    """
    sdim._native's store_params_snapshot lists the params of blocks[:count] where they are dicts of
    str keys and plain values, and store_params_same is True only where the dicts are == the listed
    ones with every value of its listed type (an equal value of another type, or a str subclass key,
    counts as a change).
    """
    import collections
    import enum
    flag = enum.IntEnum("Flag", "a").a
    text = type("Text", (str,), {})
    cases = [[], [{}], [{"prob": 0.1, "noise_channel": "f"}, {}], [{"a": 1, "b": True, "c": None}],
             [{}, collections.OrderedDict()], [{"p": np.float64(0.1)}], [{"d": [0.9, 0.1]}], [{"d": {"x": 1}}],
             [{}, {"t": (1, 2)}], [{}, None], [{"p": 0.1}, {"q": 1 + 2j}], [{}] * 3 + [{"r": np.arange(2)}],
             [{"big": 10 ** 400}], [{"e": flag}], [{}, {"s": text("x")}], [{"expr": "rec[-1]"}, {"a": 2}],
             [{1: 2}], [{text("k"): 1}]]
    for params in cases:
        blocks = [((0,), None, 1, 1, p, None, "X", "X") for p in params]
        assert _native().store_params_snapshot(blocks, -1) is None
        assert _native().store_params_snapshot(blocks, len(blocks) + 1) is None
        for count in range(len(blocks) + 1):
            held = [block[4] for block in blocks[:count]]
            want = sdim_program._all_plain(held) and all(type(k) is str for p in held for k in p)
            listed = _native().store_params_snapshot(blocks, count)
            assert (listed is not None) == want, (params, count)
            if listed is not None:
                assert [list(p.items()) for p in sdim_program._listed_params(listed)] == [list(p.items()) for p in held]
                assert _native().store_params_same(blocks, count, listed)
                assert not _native().store_params_same(blocks, count + 1, listed)

    nan = float("nan")

    def change(edit):
        params = [{"prob": 0.1, "noise_channel": "f"}, {"a": 1, "b": True, "c": None}, {}, {"p": nan}]
        blocks = [((0,), None, 1, 1, p, None, "X", "X") for p in params]
        listed = _native().store_params_snapshot(blocks, len(blocks))
        was = [dict(p) for p in params]
        edit(params, blocks)
        same = _native().store_params_same(blocks, len(blocks), listed)
        assert not same or [b[4] for b in blocks] == was
        return same

    def reinsert(p, b):
        p[0]["prob"] = p[0].pop("prob")

    def retype_key(p, b):
        del p[1]["a"]
        p[1][text("a")] = 1

    def swap_key(p, b):
        del p[1]["c"]
        p[1]["d"] = None

    def replace_block(p, b):
        b[2] = b[2][:4] + (None,) + b[2][5:]

    assert change(lambda p, b: None)
    assert change(lambda p, b: p[0].update(prob=float("0.1")))      # an equal float, another object
    assert change(reinsert)                                         # the same items in another order
    assert change(lambda p, b: p[1].update(b=True, c=None))
    assert not change(lambda p, b: p[0].update(prob=0.125))
    assert not change(lambda p, b: p[1].update(a=1.0))              # == but of another type
    assert not change(lambda p, b: p[1].update(a=True))
    assert not change(lambda p, b: p[0].update(noise_channel=text("f")))
    assert not change(lambda p, b: p[2].update(x=1))
    assert not change(lambda p, b: p[1].pop("c"))
    assert not change(retype_key)
    assert not change(swap_key)
    assert not change(lambda p, b: p[3].update(p=float("nan")))     # not == the listed nan
    assert not change(lambda p, b: p[0].update(prob=np.float64(0.1)))
    assert not change(replace_block)


def test_model_product_of_repeated_records():
    """The q = 2 model's product (_reference_affine._model_bits), which computes a record equal to an
    earlier one only once, equals each record's own product, and fails on a record with a check bit."""
    from sdim._reference_affine import _model_bits

    rng = np.random.default_rng(5)
    for mw, k, n in [(1, 40, 90), (2, 64, 200), (3, 130, 300)]:
        kw = (k + 63) >> 6
        distinct = rng.integers(0, 2**63, size=(12, mw), dtype=np.int64).astype(np.uint64)
        distinct[3] = 0
        rec = np.ascontiguousarray(distinct[rng.integers(0, 12, size=n)])
        bits = np.unpackbits(rec.view(np.uint8), axis=1, bitorder="little")
        matrix = rng.integers(0, 2**63, size=(mw * 64, mw), dtype=np.int64).astype(np.uint64)
        mbits = np.unpackbits(matrix.view(np.uint8), axis=1, bitorder="little")
        mbits[:, k:] = 0
        matrix = np.packbits(mbits, axis=1, bitorder="little").view(np.uint64)
        expected = np.packbits((bits.astype(np.int64) @ mbits) % 2, axis=1, bitorder="little").view(np.uint64)

        def product(matrix):
            out = np.full((n, kw), 7, dtype=np.uint64)
            slots = np.full(1 << (2 * n - 1).bit_length(), -1, dtype=np.int64)
            ok = _model_bits(rec, n, mw, matrix, k, np.zeros((mw * 8, 256, mw), dtype=np.uint64),
                             np.empty(mw, dtype=np.uint64), slots, out)
            return ok, out

        ok, out = product(matrix)
        assert ok and np.array_equal(out, expected[:, :kw])
        used = int(np.flatnonzero(bits.any(axis=0))[-1])
        mbits[used, k] = 1
        assert not product(np.packbits(mbits, axis=1, bitorder="little").view(np.uint64))[0]


@pytest.mark.parametrize("calls", [1, 3])
@pytest.mark.parametrize("change", ["add_gate", "params_in_place", "params_replaced", "instruction_in_place",
                                    "initial_tableau", "append_circuit", "dimension_of_params",
                                    "operations_swapped"])
def test_changes_between_calls(change, calls):
    """A change after `calls` calls, the cache made at the first: every later call equals a fresh program."""
    d = 3
    c = _memory(d)
    random.seed(1)
    np.random.seed(1)
    program = Program(c)
    for _ in range(calls):
        _call(program, "sample_detectors", 30)
    assert program._frame_cache is not None
    if change == "add_gate":
        c.add_gate("N1", 0, prob=0.3)
        c.add_gate("M", 1)
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    elif change == "params_in_place":
        noise = next(op for op in c.operations if op.name == "N1")
        noise.params["prob"] = 0.4
    elif change == "params_replaced":
        for op in c.operations:
            if op.name == "N2":
                op.params = dict(op.params, prob=0.3)
    elif change == "instruction_in_place":
        h = next(op for op in c.operations if op.name == "H")
        h.qudit_index = 2
    elif change == "initial_tableau":
        program.initial_tableau.phase_vector[0] = 1
    elif change == "append_circuit":
        extra = Circuit(c.num_qudits, d)
        extra.add_gates("M", [0, 1])
        extra.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        program.append_circuit(extra)
    elif change == "dimension_of_params":
        det = next(op for op in c.operations if op.name == "DETECTOR")
        det.params["expr"] = "2 * " + det.params["expr"]
    elif change == "operations_swapped":
        # The same number of instructions, two of them exchanged in the list.
        ops = c.operations
        i = next(k for k, op in enumerate(ops) if op.name == "N1")
        j = next(k for k, op in enumerate(ops) if op.name == "CZ")
        ops[i], ops[j] = ops[j], ops[i]
    snapshot_initial = copy.deepcopy(program.initial_tableau)
    circuits = list(program.circuits)

    def fresh():
        f = Program(circuits[0], tableau=copy.deepcopy(snapshot_initial))
        for extra in circuits[1:]:
            f.append_circuit(extra)
        f.initial_tableau = copy.deepcopy(snapshot_initial)
        return f

    for _ in range(3):
        f = _check_against_fresh(program, "sample_detectors", 30, fresh)
        assert _values(program.measurement_results) == _values(f.measurement_results)


def _first_call_run(d, seed, first_call_bytes):
    """Five calls of random samplers on one Program, an append before the fourth, under a first-call limit:
    the arrays, both generators' states, and (at random) the reference results and tableau after each."""
    rng = random.Random(seed)
    detectors = seed % 2 == 1
    c = _memory(d, rounds=rng.randint(1, 3), n=rng.randint(2, 4)) if detectors else _random_circuit(rng, d)
    methods = ["sample_measurements", "iter_measurements"] + (["sample_detectors", "iter_detectors"] * detectors)
    first = sdim_program._FIRST_CALL_CACHE_BYTES
    sdim_program._FIRST_CALL_CACHE_BYTES = first_call_bytes
    try:
        random.seed(seed)
        np.random.seed(seed % 2 ** 32)
        program = Program(c)
        out, cached = [], []
        for k in range(5):
            if rng.random() < 0.5:
                random.seed(rng.getrandbits(64))
            if k == 3:
                c.add_gate("N1", 0, prob=0.2)
                c.add_gate("M", 0)
            arrays = _call(program, rng.choice(methods), rng.choice([1, 30, 65, 130]))
            cached.append(program._frame_cache is not None)
            out.append(([(a.dtype, a.shape, a.tobytes()) for a in arrays], random.getstate(),
                        np.random.get_state()[1].tobytes()))
            if rng.random() < 0.5:
                out.append((_values(program.measurement_results), [a.tobytes() for a in _tableau(program)]))
        return out, cached
    finally:
        sdim_program._FIRST_CALL_CACHE_BYTES = first


@pytest.mark.parametrize("d", (2, 3, 5, 7, 65537, 1000003, 2147483629))
def test_first_call_cache_equals_caches_from_the_second_call(d):
    """A cache made at the first call (and again at the call after an append) changes no result: the
    calls equal the same calls with caches from the second call on only, as before first-call caches."""
    for seed in range(6):
        got, cached = _first_call_run(d, 100 * d + seed, sdim_program._FIRST_CALL_CACHE_BYTES)
        want, cached_before = _first_call_run(d, 100 * d + seed, 0)
        assert got == want
        assert cached == [True] * 5
        assert cached_before[0] is False and cached_before[3] is False


def test_first_call_cache_limit(monkeypatch):
    """The first call keeps its cache where _frame_cache_bytes estimates it at most _FIRST_CALL_CACHE_BYTES;
    above that, the second call makes it, as before first-call caches."""
    c = _memory(3)
    estimates = []
    estimate = sdim_program._frame_cache_bytes

    def spy(plan, circuits, *plan_bytes):
        estimates.append(estimate(plan, circuits, *plan_bytes))
        return estimates[-1]

    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    monkeypatch.setattr(sdim_program, "_frame_cache_bytes", spy)
    random.seed(4)
    np.random.seed(4)
    _check_against_fresh(Program(c), "sample_detectors", 20, lambda: Program(c))
    size = estimates[-1]
    for limit, kept in ((size, True), (size - 1, False)):
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", limit)
        program = Program(c)
        _check_against_fresh(program, "sample_detectors", 20, lambda: Program(c))
        assert (program._frame_cache is not None) == kept
        _check_against_fresh(program, "sample_detectors", 20, lambda: Program(c))
        assert program._frame_cache is not None


def test_first_call_cache_floor(monkeypatch):
    """The first call keeps its cache only where its frame plan's arrays take at least
    _FIRST_CALL_CACHE_MIN_PLAN_BYTES; below that, the second call makes it, as before first-call
    caches.  Every call equals a fresh program's."""
    c = _memory(3)
    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    sizing = Program(c)
    sizing.sample_detectors(1)
    plan_bytes = sdim_program._frame_plan_bytes(sizing._frame_cache.plan)
    assert plan_bytes > 0
    random.seed(5)
    np.random.seed(5)
    for floor, kept in ((plan_bytes, True), (plan_bytes + 1, False)):
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_MIN_PLAN_BYTES", floor)
        program = Program(c)
        _check_against_fresh(program, "sample_detectors", 20, lambda: Program(c))
        assert (program._frame_cache is not None) == kept
        _check_against_fresh(program, "sample_measurements", 20, lambda: Program(c))
        assert program._frame_cache is not None


def test_first_call_below_the_plan_bound_takes_no_random_state(monkeypatch):
    """A first call whose _frame_plan_bound is below _FIRST_CALL_CACHE_MIN_PLAN_BYTES keeps no cache, so
    it takes no random.getstate() around its reference shot; the second call takes both and keeps the
    cache.  The bound is at least the plan's bytes, and the results and states equal those of any floor."""
    c = _memory(3)
    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    sizing = Program(c)
    sizing.sample_detectors(1)
    plan_bytes = sdim_program._frame_plan_bytes(sizing._frame_cache.plan)
    counts = [len(sdim_program._backend.compile_operations(c))]
    bound = sdim_program._frame_plan_bound(counts, sizing._tableau_size()[0])
    assert 0 < plan_bytes <= bound
    getstate = random.getstate
    taken = []

    def spy():
        taken.append(1)
        return getstate()

    runs = []
    for floor, first_taken in ((0, 2), (bound, 2), (bound + 1, 0)):
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_MIN_PLAN_BYTES", floor)
        program = Program(c)
        run = []
        for call, (method, shots) in enumerate((("sample_detectors", 20), ("sample_measurements", 5),
                                                ("sample_detectors", 3))):
            random.seed(7 + call)
            np.random.seed(7 + call)
            taken.clear()
            monkeypatch.setattr(random, "getstate", spy)
            array = getattr(program, method)(shots)
            arrays = array if isinstance(array, tuple) else (array,)
            monkeypatch.setattr(random, "getstate", getstate)
            if call == 0:
                assert len(taken) == first_taken
                assert (program._frame_cache is not None) == (floor == 0)
            elif call == 1 and floor > 0:
                assert len(taken) == 2       # the states around the second call's reference shot
            assert program._frame_cache is not None or call == 0
            run.append(([np.asarray(a).tobytes() for a in arrays], random.getstate(),
                        np.random.get_state()[1].tobytes()))
        runs.append(run)
    assert runs[0] == runs[1] == runs[2]


@pytest.mark.parametrize("replay_calls", [0, 10 ** 9])
@pytest.mark.parametrize("d", (2, 3, 65537))
def test_first_call_cache_leaves_the_random_checks_to_its_uses(d, replay_calls, monkeypatch):
    """A cache checks the reference shot's draws by replaying them at its first use: the first call
    replays nothing.  _choice_draws makes its draws with the calls themselves until they would pass
    _REPLAY_CALLS in all, and only then checks its fast path.  _mt_reader's check waits for a
    cache's second use, the first comparing random.getstate().  Every call equals a fresh
    program's either way."""
    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    monkeypatch.setattr(sdim_program, "_FAST_CHOICE", None)
    monkeypatch.setattr(sdim_program, "_SLOW_DRAWS", 0)
    monkeypatch.setattr(sdim_program, "_MT_READER", None)
    monkeypatch.setattr(sdim_program, "_REPLAY_CALLS", replay_calls)
    c = _memory(d)
    c.add_gates("M", [0, 1])            # after M_X, so the reference shot draws
    random.seed(d)
    np.random.seed(d % 2 ** 32)
    program = Program(c)
    _check_against_fresh(program, "sample_detectors", 20, lambda: Program(c))
    cache = program._frame_cache
    assert cache is not None and cache.draws > 0 and cache.state_key is False and cache.draws_held is None
    assert sdim_program._MT_READER is None
    assert sdim_program._FAST_CHOICE is None and sdim_program._SLOW_DRAWS == 0
    keys = []
    for k, method in enumerate(["sample_detectors", "sample_measurements", "sample_detectors"]):
        if k == 1:
            random.seed(d + 1)          # another state: the outcomes come from the affine model
        _check_against_fresh(program, method, 20, lambda: Program(c))
        assert program._frame_cache is cache and cache.draws_held is True
        keys.append(cache.state_key)
    assert keys[0] is True and keys[1] is not True and keys[1] is not False and keys[2] is keys[1]
    assert sdim_program._MT_READER is not None
    assert (sdim_program._FAST_CHOICE is None) == (replay_calls > 0)
    if replay_calls:
        assert sdim_program._SLOW_DRAWS >= 4 * cache.draws


@pytest.mark.parametrize("first_call", [True, False])
def test_cache_of_a_shot_that_draws_otherwise_is_not_used(first_call, monkeypatch):
    """A reference shot that draws more than random.choice(range(q)) once per random measurement
    (here one random.random() more) breaks the cache's model of its draws: the cache's first use
    replays the draws, finds another state of `random` than the shot left, and does not use it, so
    every call equals a fresh program's (a cache used would skip the extra draw)."""
    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    if not first_call:
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", 0)
    fused = Program._fused_reference

    def fused_and_draw(self, shots):
        out = fused(self, shots)
        random.random()
        return out

    monkeypatch.setattr(Program, "_fused_reference", fused_and_draw)
    c = _memory(3)
    c.add_gates("M", [0, 1])
    random.seed(9)
    np.random.seed(9)
    program = Program(c)
    made = []
    for method in ["sample_detectors", "sample_measurements", "sample_detectors", "sample_measurements"]:
        _check_against_fresh(program, method, 20, lambda: Program(c))
        cache = program._frame_cache
        assert cache is None or cache.draws_held is None
        if cache is not None and cache not in made:
            made.append(cache)
    assert len(made) == (4 if first_call else 3)
    assert all(cache.draws_held is None for cache in made[-1:])
    assert all(cache.draws_held is False for cache in made[:-1])


def test_first_call_keeps_no_cache_that_copies_the_tableau(monkeypatch):
    """The first call keeps a cache only for the pending default tableau, which it does not copy: an initial
    tableau made or given, or one under a copyreg entry, is copied from the second call on only, as
    before, so a first call runs a copy hook exactly as often as without first-call caches."""
    from sdim.tableau.tableau_prime import ExtendedTableau
    c = _memory(3)
    monkeypatch.setattr(sdim_program, "_SHARE_FRAME_CACHES", False)
    random.seed(6)
    np.random.seed(6)
    program = Program(c)
    program.initial_tableau.phase_vector[0] = 0     # made
    _check_against_fresh(program, "sample_detectors", 10, lambda: Program(c))
    assert program._frame_cache is None
    _check_against_fresh(program, "sample_detectors", 10, lambda: Program(c))
    assert program._frame_cache is not None
    calls = []

    def reduce(tableau):
        calls.append(1)
        return tableau.__reduce_ex__(4)

    monkeypatch.setitem(copyreg.dispatch_table, ExtendedTableau, reduce)
    counts = []
    for first_call_bytes in (sdim_program._FIRST_CALL_CACHE_BYTES, 0):
        with monkeypatch.context() as m:
            m.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", first_call_bytes)
            program = Program(c)
            calls.clear()
            _check_against_fresh(program, "sample_detectors", 10, lambda: Program(c))
            counts.append(len(calls))
            assert program._frame_cache is None
    assert counts[0] == counts[1]


def test_pending_reference_after_the_circuit_changes():
    """The reference shot left pending by a call is that call's, even if the circuit changes before it is read."""
    c = _memory(5)
    random.seed(3)
    np.random.seed(3)
    program = Program(c)
    for _ in range(3):
        program.sample_detectors(20)
    start = _state()
    program.sample_detectors(20)
    assert program._pending_reference is not None
    want_circuit = copy.deepcopy(c)
    for op in c.operations:
        if op.name == "H":
            op.qudit_index = (op.qudit_index + 1) % 4
    c.add_gate("M", 0)
    results = _values(program.measurement_results)
    tableau = _tableau(program)
    _set(start)
    fresh = Program(want_circuit)
    fresh.sample_detectors(20)
    assert results == _values(fresh.measurement_results)
    assert all(np.array_equal(a, b) for a, b in zip(tableau, _tableau(fresh)))


def test_simulate_copy_and_pickle_after_a_cached_call():
    c = _memory(3)
    random.seed(11)
    np.random.seed(11)
    program = Program(c)
    for _ in range(3):
        program.sample_detectors(25)
    start = _state()
    program.sample_detectors(25)
    clone = copy.copy(program)
    restored = pickle.loads(pickle.dumps(program))
    after = _state()
    fresh = Program(c)
    _set(start)
    fresh.sample_detectors(25)
    for p in (program, clone, restored):
        assert _values(p.measurement_results) == _values(fresh.measurement_results)
        assert all(np.array_equal(a, b) for a, b in zip(_tableau(p), _tableau(fresh)))
    _set(after)
    got = program.simulate(shots=5, raw_detector_output=True)
    _set(after)
    want = fresh.simulate(shots=5, raw_detector_output=True)
    assert _values(got[0]) == _values(want[0])
    assert all(np.array_equal(a, b) for a, b in zip(got[1], want[1]))


def test_measurement_results_set_by_hand_stay():
    """A value set by hand after a cached call is kept, and the other attribute still comes from the reference."""
    c = _memory(3)
    program = Program(c)
    for _ in range(3):
        program.sample_detectors(10)
    start = _state()
    program.sample_detectors(10)
    program.measurement_results = ["mine"]
    tableau = _tableau(program)
    assert program.measurement_results == ["mine"]
    _set(start)
    fresh = Program(c)
    fresh.sample_detectors(10)
    assert all(np.array_equal(a, b) for a, b in zip(tableau, _tableau(fresh)))


def test_program_not_in_a_basis_state_is_not_cached():
    c = _memory(3)
    program = Program(c)
    program.initial_tableau.x_block[0, 0] = 1
    program.initial_tableau.z_block[0, 0] = 0
    program.initial_tableau.destab_x_block[0, 0] = 0
    program.initial_tableau.destab_z_block[0, 0] = 1
    for _ in range(3):
        program.sample_detectors(5)
    assert program._frame_cache is None


def test_large_tableau_changed_in_place():
    """The cache keeps a large basis-state tableau by its nonzero entries: an in-place change of
    one entry (Z -> Z^2 on qudit 0, still a basis state) is seen, and the next call is fresh."""
    c = _memory(3, n=50)

    def mutate(program):
        program.initial_tableau.z_block[0, 0] = 2
        program.initial_tableau.destab_x_block[0, 0] = 2

    random.seed(4)
    np.random.seed(4)
    program = Program(c)
    for method in ("sample_measurements", "sample_detectors"):
        _check_against_fresh(program, method, 40, lambda: Program(c))
    old = program._frame_cache
    assert old is not None and program.initial_tableau.z_block.nbytes > 1 << 16
    mutate(program)

    def fresh():
        f = Program(c)
        mutate(f)
        return f

    for method in ("sample_measurements", "sample_detectors"):
        _check_against_fresh(program, method, 40, fresh)
    assert program._frame_cache is not old


@pytest.mark.parametrize("d", (3, 65537))
def test_nonlinear_detectors(d):
    """Detectors evaluated by their compiled functions give the fresh values too."""
    c = _memory(d)
    c.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
    random.seed(2)
    np.random.seed(2)
    program = Program(c)
    for _ in range(4):
        _check_against_fresh(program, "sample_detectors", 30, lambda: Program(c))


@pytest.mark.parametrize("d", (2, 3))
def test_pending_default_tableau_is_made_when_needed(d):
    """A cache made while the default tableau was pending makes it only when needed: not on cached calls
    of a program whose tableau is still pending, but when the reference shot runs (results read) or the
    program's own tableau, made since, is compared; every call equals a fresh Program."""
    from sdim.tableau.tableau_prime import PendingIdentity
    c = _memory(d)
    random.seed(60 + d)
    np.random.seed(60 + d)
    program = Program(c)
    for _ in range(3):
        _check_against_fresh(program, "sample_detectors", 30, lambda: Program(c))
    cache = program._frame_cache
    assert cache is not None and cache.pending_size is not None and cache._initial is None
    # The cached call leaves its reference shot pending; reading the results runs it.
    fresh = _check_against_fresh(program, "sample_detectors", 30, lambda: Program(c))
    assert cache._initial is None
    assert _values(program.measurement_results) == _values(fresh.measurement_results)
    assert all(np.array_equal(a, b) for a, b in zip(_tableau(program), _tableau(fresh)))
    assert cache._initial is not None
    c = _memory(d)  # a new circuit object: no shared cache
    program = Program(c)
    for _ in range(2):
        _check_against_fresh(program, "sample_detectors", 30, lambda: Program(c))
    cache = program._frame_cache
    assert cache is not None and cache._initial is None
    assert type(program.initial_tableau) is not PendingIdentity
    for method in ("sample_detectors", "sample_measurements"):
        fresh = _check_against_fresh(program, method, 30, lambda: Program(c))
        assert program._frame_cache is cache and cache._initial is not None
        assert _values(program.measurement_results) == _values(fresh.measurement_results)


def test_pickle_state_uses_the_public_names():
    """A pickled Program holds stabilizer_tableau and measurement_results under their own names, and no cache."""
    program = Program(_memory(3))
    for _ in range(3):
        program.sample_detectors(5)
    state = program.__getstate__()
    assert "stabilizer_tableau" in state and "measurement_results" in state
    assert not any(name.startswith(("_stabilizer", "_measurement", "_frame", "_pending")) for name in state)
    # What a Program without the properties would hold: plain attributes, read back as they are.
    plain = object.__new__(Program)
    plain.__setstate__(state)
    assert _values(plain.measurement_results) == _values(program.measurement_results)


# Without sdim._native a Program makes the instructions of its circuits, so it never shares a cache.
needs_stores = pytest.mark.skipif(_native() is None, reason="Programs keep circuits as stores with sdim._native")


def _store_memory(d):
    """_memory(d), held as a store (its instructions not made), with a prob_dist list at small q."""
    c = _memory(d)
    dist = None
    if d <= 5:
        dist = [0.0] * d ** 4
        dist[0], dist[1] = 0.9, 0.1
        c.add_gate("N2", 1, 2, prob_dist=dist)
        c.add_gate("M", 1)
        c.add_gate("DETECTOR", expr="rec[-1]")
    return c, dist


@needs_stores
@pytest.mark.parametrize("d", DIMENSIONS)
def test_programs_of_one_circuit_share_a_cache(d):
    """A new Program per call on a circuit held as a store gives what an unshared fresh Program gives."""
    from sdim.circuit import _OperationStore
    c, dist = _store_memory(d)
    assert type(c.__dict__["operations"]) is _OperationStore
    random.seed(d)
    np.random.seed(d % 2 ** 32)
    methods = ["sample_detectors", "sample_detectors", "sample_measurements", "iter_detectors",
               "sample_detectors", "iter_measurements", "sample_measurements", "sample_detectors"]
    shared = 0
    for k, method in enumerate(methods):
        program = Program(c)
        shared += sdim_program._shared_frame_cache(program.circuits) is not None
        fresh = _check_against_fresh(program, method, 40 + 7 * k, lambda: Program(c))
        if k % 2:
            assert _values(program.measurement_results) == _values(fresh.measurement_results)
            assert all(np.array_equal(a, b) for a, b in zip(_tableau(program), _tableau(fresh)))
        if k == 2:
            random.seed(1000 + d)       # a state other than the cached shot's
        if k == 4:
            c.add_gate("N1", 0, prob=0.25)
            c.add_gate("M", 0)
            c.add_gate("DETECTOR", expr="rec[-1]")
        if k == 5 and dist is not None:
            dist[1], dist[2] = 0.0, 0.1     # the list add_gate kept, changed in place
    assert type(c.__dict__["operations"]) is _OperationStore
    assert shared >= 4


@needs_stores
@pytest.mark.parametrize("d", (2, 3))
def test_shared_cache_of_another_circuit_goes_before_the_reference_shot(d, monkeypatch):
    """A call on another circuit held as a store lets go of the shared cache before its reference
    shot, so it does not hold two caches at once; the calls after it equal fresh programs."""
    first, _ = _store_memory(d)
    second, _ = _store_memory(d)
    random.seed(d)
    np.random.seed(d)
    _check_against_fresh(Program(first), "sample_detectors", 30, lambda: Program(first))
    assert sdim_program._shared_frame_cache([first]) is not None
    seen = []
    real = Program._fused_reference

    def spy(self, *args, **kwargs):
        seen.append(sdim_program._SHARED_FRAME_CACHE[0])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Program, "_fused_reference", spy)
    _check_against_fresh(Program(second), "sample_detectors", 30, lambda: Program(second))
    assert seen and seen[0] is None
    assert sdim_program._shared_frame_cache([second]) is not None
    for c in (first, second, first):
        _check_against_fresh(Program(c), "sample_measurements", 20, lambda: Program(c))


@needs_stores
def test_shared_cache_and_another_initial_tableau():
    c, _ = _store_memory(3)
    random.seed(5)
    np.random.seed(5)
    for _ in range(2):
        _check_against_fresh(Program(c), "sample_detectors", 30, lambda: Program(c))
    program = Program(c)
    program.initial_tableau = copy.deepcopy(program.initial_tableau)
    program.initial_tableau.phase_vector[0] = 1
    snapshot = copy.deepcopy(program.initial_tableau)

    def fresh():
        f = Program(c, tableau=copy.deepcopy(snapshot))
        f.initial_tableau = copy.deepcopy(snapshot)
        return f

    f = _check_against_fresh(program, "sample_detectors", 30, fresh)
    assert _values(program.measurement_results) == _values(f.measurement_results)


@needs_stores
@pytest.mark.parametrize("first_call", [True, False])
@pytest.mark.parametrize("d", (2, 3, 65537))
def test_shared_cache_makes_the_model_from_the_cached_shot(d, first_call, monkeypatch):
    """A new Program per call, sampling measurements from states of `random` other than the cached
    shot's: the first such call makes the affine model from the cached shot, so no call after the
    cache is made runs the reference shot again, and every call equals an unshared fresh Program.
    The cache is made at the first call, or (with first-call caches off) at the second."""
    if not first_call:
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", 0)
    c, _ = _store_memory(d)
    random.seed(17 + d)
    np.random.seed(17 + d)
    for _ in range(1 if first_call else 2):
        _check_against_fresh(Program(c), "sample_measurements", 30, lambda: Program(c))
    cache = sdim_program._shared_frame_cache([c])
    assert cache is not None and cache.affine is None
    shots = []
    real = Program._simulate_tableau

    def spy(self, *args, **kwargs):
        shots.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Program, "_simulate_tableau", spy)
    for k in range(3):
        random.seed(1000 * d + k)
        program = Program(c)
        fresh = _check_against_fresh(program, "sample_measurements", 40 + k, lambda: Program(c))
        assert not any(p is program for p in shots)
        assert _values(program.measurement_results) == _values(fresh.measurement_results)
        assert all(np.array_equal(a, b) for a, b in zip(_tableau(program), _tableau(fresh)))
    assert sdim_program._shared_frame_cache([c]) is cache and cache.affine


@pytest.mark.parametrize("d", (2, 3))
def test_copy_hook_registered_after_the_cache_is_made(d, monkeypatch):
    """A copyreg entry for ExtendedTableau registered after a Program's cache was made while its default
    tableau was pending: the next cached call makes the tableau through the hook, as matching the cache
    did before the default tableau was left pending, and every call equals a fresh Program under the hook."""
    from sdim.tableau.tableau_prime import ExtendedTableau, PendingIdentity
    c = _memory(d)
    random.seed(40 + d)
    np.random.seed(40 + d)
    program = Program(c)
    for _ in range(2):
        _check_against_fresh(program, "sample_detectors", 30, lambda: Program(c))
    cache = program._frame_cache
    assert cache is not None and cache.pending_size is not None
    assert type(program.__dict__["initial_tableau"]) is PendingIdentity
    calls = []

    def reduce(tableau):
        calls.append(tableau)
        return tableau.__reduce_ex__(4)

    monkeypatch.setitem(copyreg.dispatch_table, ExtendedTableau, reduce)
    for call in range(2):
        start = _state()
        got = _call(program, "sample_detectors", 30)
        # Once made, the tableau is compared and not copied by a cached call, hook or not.
        assert bool(calls) == (call == 0)
        assert type(program.__dict__["initial_tableau"]) is ExtendedTableau
        after = _state()
        _set(start)
        with _unshared():
            fresh = Program(c)
            want = _call(fresh, "sample_detectors", 30)
        assert _same_arrays(got, want) and random.getstate() == after[0]
        assert _values(program.measurement_results) == _values(fresh.measurement_results)
        calls.clear()
        _set(after)


@needs_stores
def test_shared_cache_after_the_instructions_are_made():
    """Reading c.operations ends the store form: later Programs are checked against the instructions."""
    c, _ = _store_memory(5)
    random.seed(9)
    np.random.seed(9)
    for _ in range(2):
        _check_against_fresh(Program(c), "sample_detectors", 30, lambda: Program(c))
    start = _state()
    program = Program(c)
    program.sample_detectors(30)
    assert program._pending_reference is not None
    want_circuit = copy.deepcopy(c)
    next(op for op in c.operations if op.name == "H").qudit_index = 3
    # The pending reference shot is the one of the circuit as it was.
    results = _values(program.measurement_results)
    _set(start)
    with _unshared():
        fresh = Program(want_circuit)
        fresh.sample_detectors(30)
    assert results == _values(fresh.measurement_results)
    for _ in range(2):
        _check_against_fresh(Program(c), "sample_detectors", 30, lambda: Program(c))


@needs_stores
@pytest.mark.parametrize("method,same", [("sample_detectors", False), ("sample_measurements", True),
                                         ("sample_measurements", False)])
def test_pending_reference_after_store_params_change(method, same):
    """
    A store whose params are all plain is held as one list of their keys and values, not copies;
    the reference shot that a cached call leaves pending is still the one of the params as they
    were, after the store is closed and a params dict is changed.
    """
    c = _memory(7)
    c.add_gate("RESET", 4)
    c.add_gate("X", 4)
    c.add_gate("MUL", 4, a=2)
    c.add_gate("M", 4)
    random.seed(17)
    np.random.seed(17)
    program = Program(c)
    getattr(program, method)(20)
    cache = program._frame_cache
    assert cache is not None and cache.store_params[0] is not None and not cache.params
    if same:
        random.setstate(cache.state_before)
    start = _state()
    getattr(program, method)(20)
    assert program._pending_reference is not None and program._frame_cache is cache
    want_circuit = copy.deepcopy(c)
    next(op for op in c.operations if op.gate_name == "MUL").params["a"] = 3
    results = _values(program.measurement_results)
    tableau = _tableau(program)
    _set(start)
    with _unshared():
        fresh = Program(want_circuit)
        getattr(fresh, method)(20)
        assert results == _values(fresh.measurement_results)
        assert all(np.array_equal(a, b) for a, b in zip(tableau, _tableau(fresh)))
        _set(start)
        changed = Program(c)
        getattr(changed, method)(20)
        assert results != _values(changed.measurement_results)


@needs_stores
@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("method", ["sample_detectors", "sample_measurements", "iter_measurements"])
def test_store_params_changed_in_place_while_open(d, method):
    """
    A params dict of an open store changed in place (sdim.circuit.operations_of holds the blocks) is
    a change to the circuit, for the program's cache and the shared one: an equal value of the same
    type is not, a different or retyped one is.
    """
    from sdim import circuit as circuit_module
    c = _memory(d)
    store = circuit_module.operations_of(c)
    noise = next(block[4] for block in store.blocks if block[2] == 17)
    random.seed(d)
    np.random.seed(d)
    program = Program(c)
    _check_against_fresh(program, method, 40, lambda: Program(c))
    cache = program._frame_cache
    assert cache is not None and cache.store_params[0] is not None
    noise["prob"] = float(str(noise["prob"]))
    _check_against_fresh(program, method, 40, lambda: Program(c))
    assert program._frame_cache is cache
    for value in (0.125, 0.0, 0, 0.125):
        noise["prob"] = value
        _check_against_fresh(program, method, 40, lambda: Program(c))
        assert program._frame_cache is not cache
        cache = program._frame_cache
        _check_against_fresh(Program(c), method, 40, lambda: Program(c))
        _check_against_fresh(program, method, 40, lambda: Program(c))
    assert circuit_module.operations_of(c) is store

needs_native = pytest.mark.skipif(_native() is None, reason="the in-place checks are sdim._native's")


def _random_states(rng):
    """States of a random.Random: fresh seeds, draws across the 624-word refill, gauss_next set."""
    states = []
    for seed in (0, 1, 2 ** 64 + 9, rng.getrandbits(80)):
        generator = random.Random(seed)
        states.append(generator.getstate())
        for draws in (1, 622, 1, 1, 700):
            for _ in range(draws):
                generator.random()
            states.append(generator.getstate())
        generator.gauss(0.0, 1.0)
        states.append(generator.getstate())
    return states


@needs_native
def test_random_state_check_equals_getstate():
    """_random_matches answers random.getstate() == state for any pair of states it is given."""
    saved = random.getstate()
    try:
        states = _random_states(random.Random(5))
        keys = [sdim_program._random_state_key(state) for state in states]
        assert all(key is not None for key in keys)
        for now in states:
            random.setstate(now)
            for state, key in zip(states, keys):
                assert sdim_program._random_matches(key) == (random.getstate() == state)
        # A getstate that is not the standard library's of the module's generator is asked instead.
        random.setstate(states[0])
        own = random.getstate
        random.getstate = lambda: own()
        try:
            assert sdim_program._random_matches(keys[0]) is None
        finally:
            random.getstate = own
    finally:
        random.setstate(saved)


@needs_native
def test_same_tableau_native_equals_python():
    """same_small_int_arrays gives _same_tableau's answer of its loop, or -1 and the loop decides."""
    native = _native()
    rng = np.random.default_rng(3)
    base = [rng.integers(0, 5, size=shape).astype(np.int64) for shape in ((3, 3), (3, 3), (3,))]

    def python_loop(a, b):
        for x, y in zip(a, b):
            if x is None or y is None:
                if x is not y:
                    return False
            elif type(x) is not np.ndarray or type(y) is not np.ndarray or x.dtype != y.dtype or x.shape != y.shape:
                return False
            elif x.dtype.kind in "iub" and x.nbytes <= 1 << 16:
                if x.tobytes() != y.tobytes():
                    return False
            elif not np.array_equal(x, y):
                return False
        return True

    variants = [
        lambda a: a.copy(),
        lambda a: a.astype(np.int32),
        lambda a: a.astype(np.uint8),
        lambda a: a.astype(np.bool_),
        lambda a: a.astype(np.float64),
        lambda a: a.astype(np.dtype(">i8")),
        lambda a: a.reshape(-1),
        lambda a: np.asfortranarray(a),
        lambda a: a[::-1].copy(),
        lambda a: np.where(a == a.flat[0], a + 1, a),
        lambda a: np.zeros((300, 300), dtype=np.int64),
        lambda a: None,
        lambda a: a.tolist(),
        lambda a: a.view(np.matrix) if a.ndim == 2 else a,
    ]
    for i in range(400):
        a = tuple(rng.choice(variants)(x) if rng.random() < 0.3 else x for x in base)
        b = tuple(rng.choice(variants)(x) if rng.random() < 0.3 else x.copy() for x in base)
        expected = python_loop(a, b)
        got = native.same_small_int_arrays(np.ndarray, a, b, 1 << 16)
        assert got == -1 or bool(got) == expected
        assert sdim_program._same_tableau((1, 2, 3, a), (1, 2, 3, b)) == expected


@pytest.mark.parametrize("d", (2, 3, 5, 7, 65537, 1000003, 2147483629))
def test_choice_draws_equal_random_choice(d, monkeypatch):
    """The cached calls' draws of the reference shot: the values and the generator's final state of
    random.choice(range(q)) called once per draw, for the module's generator and for others."""
    monkeypatch.setattr(sdim_program, "_REPLAY_CALLS", 0)     # the fast path from the first draw
    for seed in range(4):
        for count in (0, 1, 31, 32, 33, 544, 2000):
            rng, want = random.Random(seed * 7919 + count), random.Random(seed * 7919 + count)
            got = sdim_program._choice_draws(rng, d, count)
            assert got.dtype == np.int64
            assert got.tolist() == [want.choice(range(d)) for _ in range(count)]
            assert rng.getstate() == want.getstate()
    random.seed(d)
    got = sdim_program._choice_draws(random, d, 100)
    after = random.getstate()
    random.seed(d)
    assert got.tolist() == [random.choice(range(d)) for _ in range(100)]
    assert random.getstate() == after

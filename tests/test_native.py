"""
The optional C++ extension sdim._native against its numba twins in sdim._backend.

The native kernel must give the same bytes as the numba twin, for every instruction set the CPU
supports, at every tested dimension up to 2147483629. The twin is checked against exact Python
integers. Without the extension the native tests skip, unless SDIM_REQUIRE_NATIVE=1 (set by the
wheel builds in CI), where they fail instead.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend

QS = (2, 3, 4, 5, 6, 7, 65537, 1000003, 2147483629, 2 ** 31 - 1, 2 ** 30)
# Lengths around every vector width (2, 4 and 8 lanes) and one long array.
LENGTHS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 1000)


def _require_native():
    if _backend.native_available():
        return
    if os.environ.get("SDIM_REQUIRE_NATIVE") == "1":
        pytest.fail("SDIM_REQUIRE_NATIVE=1, but the C++ extension sdim._native is not available")
    pytest.skip("the C++ extension sdim._native is not built")


def _inputs(q, n, seed):
    """x, y and c with entries in [0, q), the extremes 0, 1 and q - 1 included."""
    rng = np.random.default_rng([q, n, seed])
    x = rng.integers(0, q, size=n, dtype=np.int64)
    y = rng.integers(0, q, size=n, dtype=np.int64)
    edges = np.array([0, 1, q - 1, q - 2 if q > 2 else 0], dtype=np.int64)
    k = min(n, edges.size)
    x[:k] = edges[:k]
    y[:k] = edges[::-1][:k]
    c = int(rng.integers(0, q))
    return x, y, c


def _oracle(y, x, c, q):
    return np.array([(int(a) + c * int(b)) % q for a, b in zip(y, x)], dtype=np.int64)


@pytest.mark.parametrize("q", QS)
def test_numba_twin_against_python_integers(q):
    for n in (0, 1, 7, 64, 257):
        for seed in range(3):
            x, y, c = _inputs(q, n, seed)
            for cc in (c, 0, 1, q - 1):
                expected = _oracle(y, x, cc, q)
                out = y.copy()
                _backend.axpy_mod(out, x, cc, q, backend="numba")
                assert out.dtype == np.int64
                np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("q", QS)
def test_native_gives_the_bytes_of_numba_for_every_isa(q):
    _require_native()
    isas = _backend.native_supported_isas()
    assert isas[0] == "scalar" and _backend.native_isa() == isas[-1]
    for n in LENGTHS:
        for seed in range(2):
            x, y, c = _inputs(q, n, seed)
            for cc in (c, 0, 1, q - 1):
                expected = y.copy()
                _backend.axpy_mod(expected, x, cc, q, backend="numba")
                for isa in ("auto", *isas):
                    out = y.copy()
                    _backend.axpy_mod(out, x, cc, q, backend="native", isa=isa)
                    assert out.tobytes() == expected.tobytes(), (q, n, cc, isa)


def test_native_at_large_q_on_a_long_array_is_fast():
    _require_native()
    import time
    q = 2147483629
    x, y, c = _inputs(q, 1 << 20, 0)
    expected = y.copy()
    _backend.axpy_mod(expected, x, c, q, backend="numba")
    start = time.perf_counter()
    for isa in _backend.native_supported_isas():
        out = y.copy()
        _backend.axpy_mod(out, x, c, q, backend="native", isa=isa)
        assert out.tobytes() == expected.tobytes(), isa
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int64])
def test_sparse_rows_scatter_without_a_row_index_array(dtype):
    _require_native()
    from sdim.dem import SparseDetectors

    rng = np.random.default_rng(42)
    rows = np.zeros((4096, 17), dtype=dtype)
    rows[::3, 0] = 3
    rows[::7, -1] = np.iinfo(dtype).max
    rows[::11, 6] = rng.integers(1, 200, size=len(rows[::11]), dtype=dtype)
    r, cols = np.nonzero(rows)
    offsets = np.r_[np.int64(0), np.cumsum(np.bincount(r, minlength=len(rows)), dtype=np.int64)]
    sparse = SparseDetectors(offsets, cols.astype(np.int64), rows[r, cols])
    assert sparse.to_dense(17).tobytes() == rows.tobytes()


def test_native_scatter_rejects_bad_offsets_and_columns():
    _require_native()
    from sdim import _native

    out = np.zeros((2, 1), dtype=np.uint8)
    values = np.ones(2, dtype=np.uint8)
    with pytest.raises(ValueError):
        _native.scatter_rows(np.array([0, 3, 2], dtype=np.int64), np.zeros(2, dtype=np.int64), values, out)
    with pytest.raises(IndexError):
        _native.scatter_rows(np.array([0, 1, 2], dtype=np.int64), np.array([0, -2], dtype=np.int64), values, out)


def test_auto_backend_matches_the_twin():
    x, y, c = _inputs(1000003, 100, 0)
    a, b = y.copy(), y.copy()
    _backend.axpy_mod(a, x, c, 1000003)
    _backend.axpy_mod(b, x, c, 1000003, backend="numba")
    assert a.tobytes() == b.tobytes()


def test_c_is_reduced_mod_q():
    x, y, _ = _inputs(7, 20, 0)
    a, b = y.copy(), y.copy()
    _backend.axpy_mod(a, x, -3, 7)
    _backend.axpy_mod(b, x, 4, 7)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", ("numba", "native"))
def test_bad_arguments_raise_value_error(backend):
    if backend == "native":
        _require_native()
    good = np.zeros(4, dtype=np.int64)
    cases = [
        dict(q=1), dict(q=2 ** 31), dict(y=np.zeros(4, dtype=np.int32)), dict(x=np.zeros(5, dtype=np.int64)),
        dict(y=np.zeros((2, 2), dtype=np.int64)), dict(y=np.zeros(8, dtype=np.int64)[::2]),
        dict(x=np.array([0, 0, 7, 0], dtype=np.int64)), dict(y=np.array([-1, 0, 0, 0], dtype=np.int64)),
    ]
    for case in cases:
        args = dict(y=good.copy(), x=good.copy(), c=1, q=7)
        args.update(case)
        with pytest.raises(ValueError):
            _backend.axpy_mod(args["y"], args["x"], args["c"], args["q"], backend=backend)
    read_only = good.copy()
    read_only.flags.writeable = False
    with pytest.raises(ValueError):
        _backend.axpy_mod(read_only, good, 1, 7, backend=backend)
    with pytest.raises(ValueError):
        _backend.axpy_mod(good.copy(), good, 1, 7, backend="fast")


def test_native_refuses_an_unknown_or_unsupported_isa():
    _require_native()
    good = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError, match="unknown isa"):
        _backend.axpy_mod(good.copy(), good, 1, 7, backend="native", isa="sse9")
    missing = [i for i in ("sse2", "avx2", "avx512", "neon") if i not in _backend.native_supported_isas()]
    for isa in missing:
        with pytest.raises(ValueError, match="not supported"):
            _backend.axpy_mod(good.copy(), good, 1, 7, backend="native", isa=isa)


# The CPUID bits of every feature the x86-64 kernels are compiled for: target("avx2") also enables
# SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT (GCC), target("avx512f") also FMA and F16C (Clang), and
# the AVX-512 DEM walk names BMI1, BMI2 and LZCNT.  (word, bit), with OSXSAVE and AVX for the state.
_X86_BITS = {"sse3": ("leaf1_ecx", 0), "ssse3": ("leaf1_ecx", 9), "fma": ("leaf1_ecx", 12),
             "sse4.1": ("leaf1_ecx", 19), "sse4.2": ("leaf1_ecx", 20), "popcnt": ("leaf1_ecx", 23),
             "osxsave": ("leaf1_ecx", 27), "avx": ("leaf1_ecx", 28), "f16c": ("leaf1_ecx", 29),
             "bmi1": ("leaf7_ebx", 3), "avx2": ("leaf7_ebx", 5), "bmi2": ("leaf7_ebx", 8),
             "avx512f": ("leaf7_ebx", 16), "avx512dq": ("leaf7_ebx", 17), "avx512cd": ("leaf7_ebx", 28),
             "avx512bw": ("leaf7_ebx", 30), "avx512vl": ("leaf7_ebx", 31), "lzcnt": ("ext1_ecx", 5)}
_AVX2_NEEDS = {"sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "osxsave", "avx", "avx2"}


def _x86_isas(drop=(), xcr0=0xE7, max_leaf=13, max_ext_leaf=0x80000008, os_zmm=False):
    """The x86-64 sets of a CPU with every feature above but `drop`, from mocked CPUID words."""
    from sdim import _native
    words = {"leaf1_ecx": 0, "leaf7_ebx": 0, "ext1_ecx": 0}
    for feature, (word, bit) in _X86_BITS.items():
        if feature not in drop:
            words[word] |= 1 << bit
    return list(_native.x86_isas_from_cpuid(max_leaf, words["leaf1_ecx"], 1 << 26, words["leaf7_ebx"],
                                            max_ext_leaf, words["ext1_ecx"], xcr0, os_zmm))


def test_x86_isas_need_every_feature_their_kernels_are_compiled_for():
    """
    The dispatcher picks avx2 or avx512 only for a CPU that has every feature their kernels' target
    attributes enable: one that hides any of them (a virtual machine can) gets the next set down.
    """
    _require_native()
    assert _x86_isas() == ["sse2", "avx2", "avx512"]
    for feature in _X86_BITS:
        assert _x86_isas(drop={feature}) == (["sse2"] if feature in _AVX2_NEEDS else ["sse2", "avx2"]), feature
    # Without the leaf of LZCNT, or leaf 7, the sets that need them go.
    assert _x86_isas(max_ext_leaf=0x80000000) == ["sse2", "avx2"]
    assert _x86_isas(max_leaf=6) == ["sse2"]
    # The register state the operating system saves: no AVX-512 state unless it reports AVX-512
    # (macOS turns that state on at first use), and no AVX state.
    assert _x86_isas(xcr0=0x7) == ["sse2", "avx2"]
    assert _x86_isas(xcr0=0x7, os_zmm=True) == ["sse2", "avx2", "avx512"]
    assert _x86_isas(xcr0=0x3) == ["sse2"]
    assert _x86_isas(xcr0=0x3, os_zmm=True) == ["sse2"]
    assert list(_backend._native().x86_isas_from_cpuid(0, 0, 0, 0, 0, 0, 0, False)) == []


def test_the_extension_module_checks_its_own_arguments():
    _require_native()
    from sdim import _native
    good = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError):
        _native.axpy_mod(good.copy(), good, 7, 7)       # c not reduced
    with pytest.raises(ValueError):
        _native.axpy_mod(good.copy(), good, 1, 1)       # q too small
    with pytest.raises(ValueError):
        _native.axpy_mod(good.copy(), good[:3].copy(), 1, 7)
    with pytest.raises(TypeError):                      # no silent conversion into a copy
        _native.axpy_mod(good.astype(np.int32), good, 1, 7)
    buf = np.zeros(9, dtype=np.int64)
    with pytest.raises(ValueError, match="overlap"):     # views that overlap partly
        _native.axpy_mod(buf[1:], buf[:-1], 1, 7)
    _native.axpy_mod(buf, buf, 1, 7)                     # the same array is fine


def test_make_instructions_reads_the_lists_once_when_setattr_changes_them():
    _require_native()
    from sdim import _native

    controls, targets = [1, 2, 3], [4, 5, 6]

    class Emptying:
        def __setattr__(self, key, value):
            controls.clear()
            targets.clear()
            object.__setattr__(self, key, value)

    made = _native.make_instructions(Emptying, 0, "CNOT", controls, targets, 5, "CNOT", {})
    assert [(op.qudit_index, op.target_index) for op in made] == [(1, 4), (2, 5), (3, 6)]


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="only 3.11 runs the GC inside an allocation")
@pytest.mark.parametrize("offset", range(9))
def test_make_instructions_copies_the_lists_safely_when_the_gc_runs(offset):
    # A garbage cycle's finalizer empties both lists at the GC allocation `offset` after the threshold
    # is set, possibly inside the copies of the lists (30 items: GC allocations).  The result is None
    # (the lists changed while they were read) or the instructions of the lists as they were.
    _require_native()
    import gc

    from sdim import _native

    controls, targets = list(range(30)), list(range(30, 60))
    keep = []

    class Bomb:
        def __init__(self):
            self.me = self

        def __del__(self):
            controls.clear()
            targets.clear()

    class Op:
        pass

    threshold = gc.get_threshold()
    gc.collect()
    try:
        keep.extend([] for _ in range(200))      # empties the list free list
        Bomb()
        gc.set_threshold(gc.get_count()[0] + offset)
        made = _native.make_instructions(Op, 0, "CNOT", controls, targets, 5, "CNOT", {})
    finally:
        gc.set_threshold(*threshold)
    # [] when the finalizer ran before the call read the lists
    pairs = None if made is None else [(op.qudit_index, op.target_index) for op in made]
    assert pairs in (None, [], [(k, 30 + k) for k in range(30)])


def test_gate_table_copy_refuses_a_type_without_tp_new():
    _require_native()
    from sdim import _native

    class GateData:
        pass

    gate_data = GateData()
    gate_data.gateMap, gate_data.aliasMap = {}, {}
    with pytest.raises(TypeError, match="cannot create"):
        _native.gate_table_copy(gate_data, type(iter([])), (("FOO", 0, 999, None),), {}, 1)
    assert gate_data.gateMap == {}


def test_store_checks_hold_what_a_key_eq_can_free():
    _require_native()
    from sdim import _native

    class Op:
        pass

    params = []

    class Emptying:
        def __hash__(self):
            return hash("expr")

        def __eq__(self, other):
            params.clear()
            return False

    first = {Emptying(): 1, "expr": "rec[-1]"}
    params.extend([first, {"expr": "rec[-2]"}])
    ones = np.ones(2, dtype=np.int64)
    assert _native.store_detector_exprs(np.cumsum(ones), 19 * ones, params) is None

    measure, detector = Op(), Op()
    measure.gate_id, detector.gate_id = 14, 19
    detector.params = {"expr": "".join(["rec[-", "1]"])}
    expected = "".join(["rec[-", "1]"])
    seen, junk = [], []

    class Deleting:
        def __hash__(self):
            return hash(expected)

        def __eq__(self, other):
            detector.params.pop("expr", None)  # a lookup can compare the same key twice
            return False

    def needed(source):
        junk.extend("".join(["x" * 4, str(i)]) for i in range(64))     # reuses freed memory
        seen.append(source)
        return 1

    assert _native.list_checks([measure, detector], Op, np.zeros(64, dtype=np.bool_), {Deleting(): 0}, needed)
    assert seen == [expected]


@pytest.mark.parametrize("last", [2, 64])
def test_deterministic_shot_keeps_signs_when_local_axes_change(last):
    _require_native()
    from sdim import _native
    from sdim.tableau.tableau_runner import _BIT_CODES, _CNOT, _H, _MEASURE, _P, _PAULI

    # The measured qudit keeps its bit. Its stabilizer product needs a cross term
    # after P or the opposite-axis CNOT, but not after H alone.
    for target, suffix in ((0, [(_H, 1, 0)]), (0, [(_H, 1, 0), (_P, 1, 0)]),
                           (last, [(_CNOT, 0, last), (_H, 1, 0), (_CNOT, 1, 0), (_H, 1, 0)])):
        for bit in (0, 1):
            gates = [(_CNOT, 1, 0), *suffix, (_MEASURE, target, 0)]
            program = np.zeros((len(gates) + 1, 5), dtype=np.int64)
            program[0] = [_PAULI, target, 0, bit, 0]
            program[1:, :3] = gates
            op, value = np.empty((2, 1), dtype=np.int64)
            deterministic = np.empty(1, dtype=bool)
            shot = _native.BitsShot(last + 1)
            assert shot.run(program, _BIT_CODES, op, value, deterministic, pytest.fail) == 1
            assert deterministic[0] and value[0] == bit


def test_tableau_runs_check_each_row_where_draw_can_change_it():
    _require_native()
    from sdim import _native
    from sdim.tableau.tableau_runner import _BIT_CODES, _H, _MEASURE

    def program():
        return np.array([[_H, 0, 0, 0, 0], [_MEASURE, 0, 0, 0, 0], [_H, 1, 0, 0, 0]], dtype=np.int64)

    def changing(prog):
        def draw(d):
            prog[2, 1] = 1 << 40
            return 0
        return draw

    def zeros(*shape, dtype=np.int64):
        return np.zeros(shape, dtype=dtype)

    def out():
        return zeros(4), zeros(4), zeros(4, dtype=np.bool_)

    eye = np.eye(2, dtype=np.int64)
    prog = program()
    with pytest.raises(ValueError, match="qudit out of range"):
        _native.tableau_run(prog, _BIT_CODES, zeros(2, 2), eye.copy(), zeros(2), eye.copy(), zeros(2, 2), zeros(2),
                            3, 3, 1, False, *out(), zeros(2), changing(prog))
    for shot in (_native.BitsShot(2), _native.DenseShot(2, 3)):
        prog = program()
        with pytest.raises(ValueError, match="qudit out of range"):
            shot.run(prog, _BIT_CODES, *out(), changing(prog))
        prog, results = program(), [[], []]
        with pytest.raises(ValueError, match="qudit out of range"):
            shot.run_results(prog, _BIT_CODES, changing(prog), None, lambda *a: a, False, {1: 0}, None, results, 4)
        assert results == [[[(0, False, 0)]], []]


@pytest.mark.parametrize("q, mode", [(2, "reference"), (2, "results"), (3, "results"), (2, "run"), (3, "run")])
def test_nested_empty_shot_keeps_outer_measurements(q, mode):
    _require_native()
    from sdim import _native
    from sdim.tableau.tableau_runner import _BIT_CODES, _H, _MEASURE

    shot = _native.BitsShot(2) if q == 2 else _native.DenseShot(2, q)
    prog = np.array([[_MEASURE, 0, 0, 0, 0], [_H, 1, 0, 0, 0], [_MEASURE, 1, 0, 0, 0]], dtype=np.int64)

    def draw(d):
        assert d == q and shot.count == 1
        empty = np.empty(0, dtype=np.int64)
        assert shot.run(prog[:0], _BIT_CODES, empty, empty, np.empty(0, dtype=bool), pytest.fail) == 0
        return 1

    if mode == "results":
        results = [[], []]
        shot.run_results(prog, _BIT_CODES, draw, None, lambda *a: a, False, {0: 0, 2: 1}, None, results, 2)
        assert results == [[[(0, True, 0)]], [[(1, False, 1)]]]
    else:
        if mode == "reference":
            slots = np.array([0, 1], dtype=np.int64)
            ops, values, det, _, _, ref = shot.run_reference(prog, _BIT_CODES, 2, prog[:, 1].copy(), slots, draw)
            np.testing.assert_array_equal(ref, [0, 1])
        else:
            ops, values = np.full((2, 2), -1, dtype=np.int64)
            det = np.zeros(2, dtype=bool)
            assert shot.run(prog, _BIT_CODES, ops, values, det, draw) == 2
        np.testing.assert_array_equal(ops, [0, 2])
        np.testing.assert_array_equal(values, [0, 1])
        np.testing.assert_array_equal(det, [True, False])
    assert shot.count == 2


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="only 3.11 runs the GC inside an allocation")
@pytest.mark.parametrize("offset", range(9))
def test_fill_results_checks_results_again_after_its_flat_list_allocation(offset):
    # The finalizer of a garbage cycle runs at the GC allocation `offset` after the second result;
    # at one offset that is the flat list's, after `results` was counted and before it is read.
    _require_native()
    import gc

    from sdim import _native

    results, keep = [[], []], []

    class Bomb:
        def __init__(self):
            self.me = self

        def __del__(self):
            if results[0]:
                results[0][0] = []

    calls = []

    def make(q, det, v):
        calls.append(q)
        if len(calls) == 2:
            keep.extend([] for _ in range(200))      # empties the list free list
            Bomb()
            gc.set_threshold(gc.get_count()[0] + offset)
        return (q, det, v)

    ops = np.array([0, 1], dtype=np.int64)
    values = np.zeros(2, dtype=np.int64)
    det = np.zeros(2, dtype=np.bool_)
    threshold = gc.get_threshold()
    gc.collect()
    try:
        flat = _native.fill_results(make, False, {0: 0, 1: 1}, ops, values, det, 2, results)
        assert flat == [(0, False, 0), (1, False, 0)]
    except IndexError:                               # emptied before the flat list: as Python reads it
        assert results[0] == [[]]
    finally:
        gc.set_threshold(*threshold)


@pytest.mark.skipif(not os.path.exists("/proc/cpuinfo"), reason="reads the CPU flags of Linux")
def test_avx512_is_offered_only_with_every_subset_its_kernels_use():
    # The avx512 kernels use AVX-512 F, CD, BW, DQ and VL (x86-64-v4); a Xeon Phi has F and CD only.
    _require_native()
    if "avx512" not in _backend.native_supported_isas():
        return
    with open("/proc/cpuinfo") as f:
        flags = next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
    assert {"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"} <= set(flags)


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="only 3.11 runs the GC inside an allocation")
@pytest.mark.parametrize("offset", range(9))
def test_store_params_snapshot_checks_the_blocks_again_after_its_list_allocation(offset):
    # A garbage cycle's finalizer runs at the GC allocation `offset` after the threshold is set; at
    # one offset that is the snapshot list's, between the two passes over the blocks.
    _require_native()
    import gc

    from sdim import _native

    blocks = [(0, 0, 0, 0, {"expr": "rec[-1]", "p": 1}), (0, 0, 0, 0, {"q": 2.0})]
    keep = []

    class Bomb:
        def __init__(self):
            self.me = self

        def __del__(self):
            blocks[0] = None

    threshold = gc.get_threshold()
    gc.collect()
    try:
        keep.extend([] for _ in range(200))      # empties the list free list
        Bomb()
        gc.set_threshold(gc.get_count()[0] + offset)
        out = _native.store_params_snapshot(blocks, 2)
    finally:
        gc.set_threshold(*threshold)
    assert out in (None, [2, "expr", "rec[-1]", "p", 1, 1, "q", 2.0])


def test_fast_results_need_a_class_that_object_new_makes():
    # object.__new__ called from C would make a dict subclass without its keys table.
    _require_native()
    from sdim import _native

    class Results(dict):
        def __init__(self, *args):
            pass

    ops, values, det = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.bool_)
    with pytest.raises(TypeError, match="object.__new__"):
        _native.fill_results(Results, True, {0: 0}, ops, values, det, 1, [[]])
    assert _native.fill_results(Results, False, {0: 0}, ops, values, det, 1, [[]]) == [{}]


def test_params_expressions_holds_its_params_while_a_key_eq_runs():
    # Looking up "expr" runs the __eq__ of a key with the same hash; one that clears the list must
    # not make the next item read through the list's freed array.
    _require_native()
    from sdim import _native

    params = []

    class Key:
        armed = False

        def __hash__(self):
            return hash("expr")

        def __eq__(self, other):
            if Key.armed:
                Key.armed = False
                params.clear()
            return False

    params += [{Key(): 0, "expr": "a"}, {"expr": "b"}, {"expr": "c", "label": "L"}]
    keep = list(params)
    Key.armed = True
    out = np.zeros(3, dtype=np.int64)
    assert _native.params_expressions(params, out, True) == (["a", "b", "c"], ["", "", "L"])
    assert out.tolist() == [0, 1, 2] and len(keep) == 3


def test_store_record_check_counts_blocks_and_falls_back_on_missing_requirements():
    _require_native()
    from sdim import _native

    ends = np.array([3, 5, 5, 7, 8, 9], dtype=np.int64)
    ids = np.array([14, 19, 20, 15, 20, 19], dtype=np.int64)
    a, b = "rec[-2]", "rec[3]"
    params = [None, {"expr": a}, None, None, {"expr": b}, {"expr": a}]
    assert _native.store_record_check(ends, ids, params, {a: 2, b: 4}) == ([a, b, a], (-1, 3, 1, 5))
    for needs in ({a: 2}, {a: 2, b: None}, {a: 2, b: 2 ** 70}):
        assert _native.store_record_check(ends, ids, params, needs) == [a, b, a]


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("later", ["rec[99]", "rec[i]"])
def test_store_record_check_reports_first_bad_reference(monkeypatch, warm, later):
    _require_native()
    from sdim import Circuit, Program, program

    c = Circuit(1, 2)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]", label="first")
    c.add_gate("DETECTOR", expr=later)
    monkeypatch.setattr(program, "_RECORDS_NEEDED", {})
    if warm:
        for expr in ("rec[-1]", "rec[-2]", later):
            program._records_needed_cached(expr)
    with pytest.raises(ValueError, match=r"LOGICAL_OBSERVABLE 0 \(label 'first'\) refers to rec\[-2\]"):
        Program(c).sample_detectors(1, method="frame")


def test_store_detector_records_holds_its_params_while_a_key_eq_runs():
    _require_native()
    from sdim import _native

    params = []

    class Emptying:
        def __hash__(self):
            return hash("expr")

        def __eq__(self, other):
            params.clear()
            return False

    first = {Emptying(): 1, "expr": "rec[-1]"}
    params.extend([first, {"expr": "rec[-2]"}, {"expr": "rec[-3]"}])
    ends = np.array([1, 2, 3], dtype=np.int64)
    gid = np.array([19, 19, 19], dtype=np.int64)
    assert _native.store_detector_records(ends, gid, params) is None       # the list changed: Python's path
    params.extend([{"expr": "rec[-1]"}, {"expr": "rec[-2]"}, {"expr": "rec[-1]"}])
    assert _native.store_detector_records(ends, gid, params) == (["rec[-1]", "rec[-2]"], [0, 0], 3, 0, 0)


def test_store_terms_holds_its_params_while_resolve_runs():
    _require_native()
    from sdim import _native

    params = []

    def emptying(expr):
        params.clear()
        return (0, False, (), ())

    ends, gid = np.array([1, 2], dtype=np.int64), np.array([19, 19], dtype=np.int64)
    at, seen = np.array([0, 1], dtype=np.int64), np.array([5, 5], dtype=np.int64)
    params.extend([{"expr": "rec[-1]" + "x" * 40, "label": "a"}, {"expr": "rec[-2]" + "y" * 40}])
    assert _native.store_terms(ends, gid, params, at, seen, emptying) is None       # the list changed: Python's path
    params.extend([{"expr": "rec[-1]", "label": "a"}, {"expr": "rec[-2]"}])
    out = _native.store_terms(ends, gid, params, at, seen, lambda expr: (0, False, (), ()))
    assert out[:4] == (2, 0, ["a", ""], []) and out[7] is None


def test_store_frame_detectors_holds_its_params_while_a_key_eq_runs():
    _require_native()
    from sdim import _native

    params = []

    class Emptying:
        def __hash__(self):
            return hash("expr")

        def __eq__(self, other):
            params.clear()
            return False

    ends, gid = np.array([1, 2], dtype=np.int64), np.array([19, 19], dtype=np.int64)
    at, seen = np.array([0, 1], dtype=np.int64), np.array([5, 5], dtype=np.int64)
    templates, compiled = {"rec[-1]": ("src", (0,), 1, False)}, {("src", 3): lambda *a: 0}
    rows = np.zeros(5, dtype=np.int64)

    def call():
        return _native.store_frame_detectors(ends, gid, params, at, seen, templates, compiled, 3, 3, rows,
                                             lambda s, d: (0, {}))

    params.extend([{Emptying(): 1, "expr": "rec[-1]"}, {"expr": "rec[-1]"}])
    assert call() is None       # the list changed: Python's path
    params.extend([{"expr": "rec[-1]"}, {"expr": "rec[-1]"}])
    out = call()
    assert out[0] == [(0, "", [0], False), (1, "", [0], False)] and out[2:] == (2, 0, None)


def test_store_block_arrays_holds_its_blocks_while_len_runs():
    _require_native()
    from sdim import _native

    blocks = []

    class Emptying:
        def __len__(self):
            blocks.clear()
            return 1

        def __iter__(self):
            return iter([0])

    blocks.extend([(Emptying(), (), 5, 1, {}), ((1,), (), 5, 1, {}), ((2,), (), 5, 1, {})])
    with pytest.raises(ValueError, match="count out of range"):
        _native.store_block_arrays(blocks, 3)
    blocks.extend([((0,), (), 5, 1, {}), ((1,), (), 5, 1, {}), ((2,), (), 5, 1, {})])
    out = _native.store_block_arrays(blocks, 3)
    assert out[0].tolist() == [1, 2, 3] and out[5].tolist() == [0, 1, 2] and out[7] == [1, 2, 3]


def test_fresh_tableau_holds_what_it_reads_from_the_state_while_a_key_eq_runs():
    _require_native()
    from sdim import _native

    keys = ("x", "z", "ph", "dx", "dz", "dph")
    state = {}

    class Emptying:
        def __hash__(self):
            return 12345        # no lookup compares it: only the loop over the state's keys does

        def __eq__(self, other):
            state.clear()
            return False

    class Tableau:
        pass

    def fill():
        state["num_qudits"] = 2
        state["dimension"] = int("1000003")         # a heap int that only the state holds
        for k in keys:
            state[k] = np.zeros(2 if k in ("ph", "dph") else (2, 2), dtype=np.int64)

    state[Emptying()] = 0
    fill()
    assert _native.fresh_tableau(state, Tableau, keys, (int,)) is None     # the state changed: Python's path
    state["extra"] = 0
    fill()
    made = _native.fresh_tableau(state, Tableau, keys, (int,))
    assert type(made) is Tableau and made._fast_key[6:8] == (1000003, 2)


def test_native_objects_need_classes_that_object_new_makes():
    # object.__new__ called from C would make a dict subclass without its keys table.
    _require_native()
    import threading

    import sdim
    from sdim import _native
    from sdim import dem as m

    class Plain:
        pass

    class Mapping(dict):
        pass

    keys = ("x", "z", "ph", "dx", "dz", "dph")
    state = {"num_qudits": 2, "dimension": 3}
    for k in keys:
        state[k] = np.zeros(2 if k in ("ph", "dph") else (2, 2), dtype=np.int64)
    assert _native.fresh_tableau(dict(state), Mapping, keys, (int,)) is None
    assert type(_native.fresh_tableau(dict(state), Plain, keys, (int,))) is Plain

    c = sdim.Circuit(1, 3)
    c.add_gate("N1", 0, prob=0.1)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", 0, params={"expr": "rec[-1]"})
    model = m.DetectorErrorModel.from_circuit(c)
    d = model.dimension
    ctx = (m.CompiledDemSampler, m._BlockStream, (0, m._NO_STATES), m.ErrorMechanism, m._LOG_KEEP_CACHE, m._log_keep,
           m._SAMPLE_CHUNK, m._NO_TABLES, m._NO_LOOSE, threading.Lock, m._SAMPLER_FIELDS, ("_key", "_ahead", "_kept"), 64)

    def new(ctx):
        return _native.dem_sampler_new(ctx, model.mechanisms, d, model.num_detectors, model.num_observables, True,
                                       m._MONTGOMERY.get(d) or m._montgomery(d), 1, m._sample_dtype(np.uint8, d))

    assert new((Mapping,) + ctx[1:]) is None
    assert new(ctx[:1] + (Mapping,) + ctx[2:]) is None
    assert type(new(ctx)) is m.CompiledDemSampler


def test_store_ir_reads_its_params_again_after_probability_mode_runs():
    # probability_mode is Python code: one that empties params must leave store_ir to the Python build.
    _require_native()
    from sdim import _native

    ends, ids, kinds, zeros = (np.array(v, dtype=np.int64) for v in ([1, 2], [17, 17], [1, 1], [0, 0]))

    def ir(clear):
        params = [{"prob": float("0.125")}, {"prob": float("0.25")}]

        def mode(p):
            if clear:
                params.clear()
            return (0, 0.0)

        return _native.store_ir(ends, ids, kinds, params, zeros, zeros, 1, 3, mode)

    assert ir(True) is None
    assert ir(False)[0].tolist() == [[17, 0, -1, -1], [17, 0, -1, -1]]


def test_dem_sampler_plan_reads_its_mechanisms_again_after_a_field_runs_python():
    # The mechanisms' type is the caller's: a property that empties the list must not leave the plan
    # reading it.
    _require_native()
    from sdim import _native

    mechs = []

    class Mech:
        table = None
        generators = [{0: 1}]
        clear = True

        @property
        def probability(self):
            if Mech.clear:
                mechs.clear()
            return 0.125

    mechs.extend(Mech() for _ in range(3))
    assert _native.dem_sampler_plan(mechs, Mech, 3, 1, True) is None
    Mech.clear = False
    mechs.extend(Mech() for _ in range(3))
    assert _native.dem_sampler_plan(mechs, Mech, 3, 1, True)[0].tolist() == [0.125] * 3


def test_dem_mechanisms_holds_what_it_reads_of_its_lists_while_cls_new_runs():
    # cls.__new__ is Python code: emptying the lists there must not change the mechanisms made.
    _require_native()
    from sdim import _native

    arrays = [np.array(v, dtype=np.int64) for v in ([0, 1, 2], [0, 1, 2], [0, 0], [1, 1])]

    def made(merge, clear):
        lists = [[0, 0], ["", ""], [0, 1], [0, 0], [0, 0], [float("0.125"), float("0.25")],
                 [float("0.125"), float("0.25")]]
        names = ["X"]

        class Mech:
            def __new__(cls):
                if clear:
                    for items in lists + [names]:
                        items.clear()
                return object.__new__(cls)

        out = _native.dem_mechanisms(Mech, names, 3, merge, *lists, *arrays)
        return [(m.probability, m.generators, m.source, m.table) for m in out]

    for merge in (False, True):
        assert made(merge, True) == made(merge, False)
    assert made(False, False) == [(0.125, [{0: 1}], "N1[X]@0:q0", None), (0.25, [{0: 1}], "N1[X]@1:q0", None)]


@pytest.mark.parametrize("merge", [False, True])
def test_dem_mechanisms_snapshots_responses_before_constructing_mechanisms(merge):
    _require_native()
    from sdim import _native

    start = np.array([0, 1, 3, 5], dtype=np.int64)
    ptr = np.array([0, 1, 2, 4, 5, 6], dtype=np.int64)
    targets = np.arange(6, dtype=np.int64)
    values = np.ones(6, dtype=np.int64)

    class Mech:
        def __new__(cls):
            start[2] = 2
            ptr[2] = 3
            targets[3] = 0
            values[4] = 2
            return object.__new__(cls)

    out = _native.dem_mechanisms(Mech, ["X"], 3, merge, [0] * 3, [""] * 3, [0, 1, 2], [0] * 3, [0] * 3,
                                  [0.25] * 3, [0.25] * 3, start, ptr, targets, values)
    assert [m.generators for m in out] == [[{0: 1}], [{1: 1}, {2: 1, 3: 1}], [{4: 1}, {5: 1}]]


def test_linear_groups_holds_its_groups_while_an_array_import_runs_python():
    # nanobind's array import calls an object's __dlpack__ (Python code), which could clear `groups`
    # or change the places of a group checked before it.
    _require_native()
    from sdim import _native

    def i64(*v):
        return np.array(v, dtype=np.int64)

    class Hostile:
        def __init__(self, arr, act):
            self.arr, self.act = arr, act

        def __dlpack__(self, *args, **kwargs):
            self.act()
            return self.arr.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self.arr.__dlpack_device__()

    table, logical, rows = np.zeros((1, 1), dtype=np.int64), np.zeros(2, dtype=np.bool_), i64(5)
    made = _native.linear_groups(logical, [(i64(0), table, i64(0), i64(1), 0), (i64(1), table, i64(0), i64(1), 0)],
                                 rows)
    assert made[1] is None and made[0][1].tolist() == [5, 5]

    groups = []
    keep = [(Hostile(i64(0), groups.clear), table, i64(0), i64(1), 0), (i64(1), table, i64(0), i64(1), 0)]
    groups.extend(keep)
    made = _native.linear_groups(logical, groups, rows)
    assert made[1] is None and made[0][1].tolist() == [5, 5]

    places = i64(0)
    keep = [(i64(0), table, places, i64(1), 0),
            (Hostile(i64(1), lambda: places.__setitem__(0, 1 << 40)), table, i64(0), i64(1), 0)]
    assert _native.linear_groups(logical, list(keep), rows) is None


def test_gate_columns_refuses_offsets_whose_differences_wrap():
    # frame_events_gate_columns took each gate's ends as off[4i + j] - off[4i] in int64: offsets
    # INT64_MAX and INT64_MIN + 7 wrapped to an end of 8, its bounds check overflowed as well, and
    # the inline path read comp_cols before its start.
    _require_native()
    from sdim import _native

    big, small = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    comp = np.arange(8, dtype=np.int32)
    gate = np.zeros((1, 8), dtype=np.int64)
    _native.frame_events_gate_columns(np.array([0, 2, 4, 6, 8], dtype=np.int64), comp, True, gate)
    assert gate[0, 3] < 0 and gate[0, 4:].view(np.int32).tolist() == list(range(8))
    for off in ([big, big, big, big, small + 7], [big, small, small, small, small + 7], [5, 5, 5, 5, 9]):
        with pytest.raises(ValueError, match="out of range"):
            _native.frame_events_gate_columns(np.array(off, dtype=np.int64), comp, True, gate)


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="only 3.11 runs the GC inside an allocation")
@pytest.mark.parametrize("offset", range(9))
def test_detector_entries_holds_its_labels_across_its_allocations(offset):
    # A garbage cycle's finalizer runs at the GC allocation `offset` after the threshold is set: in the
    # copy of the labels or inside the loop over the rows.  Clearing the labels there must not matter.
    _require_native()
    import gc

    from sdim import _native

    table = np.arange(90, dtype=np.int64).reshape(30, 3)   # 30 labels: their tuple is a GC allocation
    labels = [f"D{k}" for k in range(30)]
    keep = []

    class Bomb:
        def __init__(self):
            self.me = self

        def __del__(self):
            labels.clear()

    threshold = gc.get_threshold()
    gc.collect()
    try:
        keep.extend([] for _ in range(200))      # empties the list free list
        Bomb()
        gc.set_threshold(gc.get_count()[0] + offset)
        try:
            out = _native.detector_entries(table, None, labels, np.zeros(30, dtype=np.bool_), 10)
        except ValueError:
            out = None                            # the labels changed before they were read
    finally:
        gc.set_threshold(*threshold)
    assert out in (None, [(10 + k, f"D{k}", [3 * k, 3 * k + 1, 3 * k + 2], False) for k in range(30)])


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
@pytest.mark.parametrize("shift", [1, -1, 3, -8])
def test_overlapping_views_give_the_same_bytes_on_every_backend(q, shift):
    """
    y and x two views of one buffer, shifted by `shift` entries: x is read as it was before the
    call, on every backend and instruction set.
    """
    rng = np.random.default_rng([q, shift + 10])
    buf = rng.integers(0, q, size=1001, dtype=np.int64)
    k = abs(shift)
    ys, xs = (slice(k, None), slice(None, -k)) if shift > 0 else (slice(None, -k), slice(k, None))
    expected = buf.copy()
    expected[ys] = _oracle(buf[ys], buf[xs].copy(), 3, q)
    runs = [("numba", "auto")]
    if _backend.native_available():
        runs += [("native", isa) for isa in _backend.native_supported_isas()]
    for backend, isa in runs:
        b = buf.copy()
        _backend.axpy_mod(b[ys], b[xs], 3, q, backend=backend, isa=isa)
        assert b.tobytes() == expected.tobytes(), (backend, isa)


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_x_that_is_y_doubles_y(q):
    rng = np.random.default_rng(q)
    y = rng.integers(0, q, size=257, dtype=np.int64)
    expected = _oracle(y, y, 1, q)
    runs = [("numba", "auto")] + [("native", isa) for isa in _backend.native_supported_isas()]
    for backend, isa in runs:
        b = y.copy()
        _backend.axpy_mod(b, b, 1, q, backend=backend, isa=isa)
        assert b.tobytes() == expected.tobytes(), (backend, isa)
        b = y.copy()
        _backend.axpy_mod(b, b[:], 1, q, backend=backend, isa=isa)   # another view of the same entries
        assert b.tobytes() == expected.tobytes(), (backend, isa)


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
@pytest.mark.parametrize("bad", [-1, "q", 2 ** 31, np.iinfo(np.int64).min, np.iinfo(np.int64).max])
def test_an_entry_outside_0_q_raises_on_every_backend(q, bad):
    """The range check runs in the kernel's pass, at every position and instruction set."""
    value = q if bad == "q" else bad
    runs = [("numba", "auto")] + [("native", isa) for isa in _backend.native_supported_isas()]
    for backend, isa in runs:
        for position in (0, 5, 16, 17):
            for name in ("y", "x"):
                y = np.zeros(18, dtype=np.int64)
                x = np.ones(18, dtype=np.int64) % q
                (y if name == "y" else x)[position] = value
                with pytest.raises(ValueError, match=f"every entry of {name} must be in"):
                    _backend.axpy_mod(y, x, 1, q, backend=backend, isa=isa)


def _run(code, **env):
    # -P keeps the working directory off sys.path, so that the child imports the sdim the tests
    # import (an installed wheel, say) and not a checkout it happens to run in.
    full_env = {**os.environ, **env}
    return subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, env=full_env,
                          check=True).stdout


def test_import_sdim_does_not_load_the_extension():
    out = _run("import sys, sdim; print('sdim._native' in sys.modules, 'sdim._backend' in sys.modules)")
    assert out.split() == ["False", "False"]
    out = _run("import sys; from sdim import _backend; print('sdim._native' in sys.modules)")
    assert out.split() == ["False"]


def test_native_is_loaded_where_required():
    """The CI jobs that ship the extension set SDIM_REQUIRE_NATIVE=1, so a lost extension fails here."""
    _require_native()
    assert _backend.backend() == "native"
    assert _backend.report().startswith(f"sdim backend: native, isa {_backend.native_isa()} (supported: scalar")


def test_every_cpython_symbol_of_the_extension_may_stay_undefined_on_macos():
    """
    macOS links the extension without libpython, and ld fails on an undefined CPython symbol that
    no -U option names: nanobind's cmake/darwin-ld-cpython.sym or SDIM_DARWIN_UNDEFINED in
    native/CMakeLists.txt. Eight functions used to be in neither, so no macOS wheel linked. The
    ELF extension imports the same CPython symbols, so this runs where nanobind and binutils' nm are.
    """
    _require_native()
    import importlib.util
    import re
    import shutil
    from sdim import _native
    nanobind = importlib.util.find_spec("nanobind")
    cmake = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "CMakeLists.txt")
    nm = shutil.which("nm")
    if sys.platform != "linux" or nanobind is None or nm is None or not os.path.exists(cmake):
        pytest.skip("needs Linux, nanobind, nm and the native/ sources")
    with open(os.path.join(os.path.dirname(nanobind.origin), "cmake", "darwin-ld-cpython.sym")) as f:
        allowed = {line.split()[1][1:] for line in f if line.startswith("-U _")}
    with open(cmake) as f:
        match = re.search(r"set\(SDIM_DARWIN_UNDEFINED\s([^)]*)\)", f.read())
    assert match, "native/CMakeLists.txt has no SDIM_DARWIN_UNDEFINED list"
    listed = set(match.group(1).split())
    out = subprocess.run([nm, "-D", "--undefined-only", _native.__file__], capture_output=True, text=True,
                         check=True).stdout
    used = {line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip()}
    cpython = {name for name in used if re.match(r"_?Py", name)}
    assert cpython
    missing = sorted(cpython - allowed - listed)
    assert not missing, f"add to SDIM_DARWIN_UNDEFINED in native/CMakeLists.txt: {' '.join(missing)}"


def test_native_sources_keep_gnu_extensions_to_gnu_branches():
    """
    MSVC, which builds the Windows wheels, has no __int128, __builtin_* or __attribute__, and no
    inline assembly on x64, while GCC and clang (also llvm-mingw's) accept them, so only a Windows
    build would see a use that is not guarded; four files had such uses. Each use must be in a
    branch that only GCC and clang compile: under defined(__GNUC__), defined(__clang__) or
    defined(__SIZEOF_INT128__), or after the branch of defined(_MSC_VER) && !defined(__clang__).
    benchmarks/xplat/windows/msvc_lint.sh checks more.
    """
    import re
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "src")
    if not os.path.isdir(src):
        pytest.skip("needs the native/ sources")
    gnu = re.compile(r"(?<!!)defined\((__GNUC__|__clang__|__SIZEOF_INT128__)\)")
    msvc = re.compile(r"defined\(_MSC_VER\)\s*&&\s*!defined\(__clang__\)")
    extension = re.compile(r"__int128|__builtin_\w+|__attribute__|\basm\b|__asm\w*")
    bad = []
    for name in sorted(os.listdir(src)):
        if not name.endswith((".cpp", ".hpp", ".h")):
            continue
        stack = []  # per open #if: the conditions of the branches before this one, and this branch's (None for #else)
        with open(os.path.join(src, name), encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
                if directive:
                    kind, rest = directive.groups()
                    if kind in ("if", "ifdef", "ifndef"):
                        stack.append(([], f"defined({rest.strip()})" if kind == "ifdef" else rest))
                    elif kind in ("elif", "else"):
                        before, current = stack[-1]
                        stack[-1] = (before + [current], rest if kind == "elif" else None)
                    else:
                        stack.pop()
                    continue
                code = line.split("//")[0]
                if not extension.search(code):
                    continue
                if not any((current is not None and gnu.search(current)) or any(msvc.search(c) for c in before)
                           for before, current in stack):
                    bad.append(f"native/src/{name}:{number}: {code.strip()}")
    assert not bad, "GNU extensions outside a GCC/clang branch:\n" + "\n".join(bad)


def test_native_sources_include_the_standard_headers_they_use():
    """
    libstdc++'s <stdexcept> includes <string>, and MSVC's STL pulls it in too, but libc++ 23 (llvm-mingw,
    newer Xcode) dropped such transitive includes, so decode_tables.cpp failed there with
    "implicit instantiation of undefined template std::basic_string". Each native/src file that names one
    of these standard entities must include its header, itself or through a native/src header it includes.
    benchmarks/xplat/windows/strict_includes.py checks a whole libc++ build.
    """
    import re
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "src")
    if not os.path.isdir(src):
        pytest.skip("needs the native/ sources")
    names = {
        "string": r"std::(?:string|to_string|stoi|stol|stoul|stoll|stoull)\b",
        "string_view": r"std::string_view\b",
        "vector": r"std::vector\b",
        "memory": r"std::(?:unique_ptr|shared_ptr|make_unique|make_shared)\b",
        "functional": r"std::function\b",
        "optional": r"std::(?:optional|nullopt)\b",
        "array": r"std::array\b",
        "mutex": r"std::(?:mutex|lock_guard|unique_lock|scoped_lock)\b",
        "atomic": r"std::atomic\b",
        "stdexcept": r"std::(?:invalid_argument|runtime_error|out_of_range|overflow_error|logic_error"
                     r"|range_error|domain_error|length_error)\b",
        "span": r"std::span\b",
        "unordered_map": r"std::unordered_map\b",
        "map": r"std::map\b",
        "tuple": r"std::(?:tuple|make_tuple|tie)\b",
        "bit": r"std::(?:popcount|countr_zero|countl_zero|bit_width|bit_cast|has_single_bit)\b",
        "limits": r"std::numeric_limits\b",
        "thread": r"std::thread\b",
    }

    def read(name):
        with open(os.path.join(src, name), encoding="utf-8") as f:
            return f.read()

    def included(name, seen):
        if name in seen:
            return set()
        seen.add(name)
        text = read(name)
        headers = set(re.findall(r"^\s*#\s*include\s*<(\w+)>", text, flags=re.M))
        for local in re.findall(r'^\s*#\s*include\s*"([\w.]+)"', text, flags=re.M):
            if os.path.exists(os.path.join(src, local)):
                headers |= included(local, seen)
        return headers

    bad = []
    for name in sorted(os.listdir(src)):
        if not name.endswith((".cpp", ".hpp", ".h")):
            continue
        code = re.sub(r"/\*.*?\*/", " ", read(name), flags=re.S)
        code = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', re.sub(r"//[^\n]*", "", code))
        headers = included(name, set())
        for header, pattern in names.items():
            use = re.search(pattern, code)
            if use and header not in headers:
                bad.append(f"native/src/{name}: {use.group(0)} without #include <{header}>")
    assert not bad, "standard headers used but not included:\n" + "\n".join(bad)


def test_sdim_native_isa_selects_and_refuses():
    _require_native()
    code = "from sdim import _backend; print(_backend.native_isa())"
    assert _run(code, SDIM_NATIVE_ISA="scalar").strip() == "scalar"
    code = ("import numpy as np; from sdim import _backend\n"
            "try:\n"
            "    _backend.axpy_mod(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), 1, 7)\n"
            "except ValueError as e:\n"
            "    print('refused', 'SDIM_NATIVE_ISA' in str(e))")
    assert _run(code, SDIM_NATIVE_ISA="no-such-isa").split() == ["refused", "True"]


def test_sdim_no_native_selects_the_numba_twin():
    code = ("import numpy as np; from sdim import _backend; print(_backend.native_available(), _backend.native_isa()); "
            "y = np.array([5, 6], dtype=np.int64); _backend.axpy_mod(y, np.array([1, 2], dtype=np.int64), 3, 7); "
            "print(*y)")
    assert _run(code, SDIM_NO_NATIVE="1").split() == ["False", "None", "1", "5"]
    out = _run("from sdim import _backend; print(_backend.backend(), '|', _backend.report())", SDIM_NO_NATIVE="yes")
    assert out.strip() == "numba | sdim backend: numba (SDIM_NO_NATIVE is set)"
    code = ("import numpy as np; from sdim import _backend\n"
            "z = np.zeros(1, dtype=np.int64)\n"
            "try:\n"
            "    _backend.axpy_mod(z, z.copy(), 1, 7, backend='native')\n"
            "except ValueError:\n"
            "    print('refused')")
    assert _run(code, SDIM_NO_NATIVE="1").strip() == "refused"


def _python_path(function, *args):
    """function(*args) with the extension switched off, as SDIM_NO_NATIVE does."""
    saved = _backend._native_module
    _backend._native_module = False
    try:
        return function(*args)
    finally:
        _backend._native_module = saved


def _same_arrays(a, b):
    if a is None or b is None:
        return a is b
    return len(a) == len(b) and all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))


def test_native_instruction_fields_match_the_python_paths():
    _require_native()
    import copy

    from sdim import Circuit, Program
    from sdim.program import _bulk_ir_fields
    from sdim.tableau.tableau_runner import TableauRunner

    c = Circuit(5, 3)
    c.add_gates("H", [0, 1, 2])
    c.add_gates("CNOT", [0, -1], [3, 2])
    c.add_gate("N1", 1, prob=0.1)
    c.add_gate("TICK")
    c.add_gates("M", [0, 1, 2, -2])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gates("X", list(range(5)) * 20)
    c.add_gates("RESET", [4, 3])
    program = Program(c)
    fields = _backend.instruction_fields(c.operations)
    assert fields is not None
    np.testing.assert_array_equal(fields[3], [op.qudit_index is None for op in c.operations])
    np.testing.assert_array_equal(fields[4], [op.target_index is None for op in c.operations])
    assert _same_arrays(_bulk_ir_fields(c.operations, 5), _python_path(_bulk_ir_fields, c.operations, 5))
    args = ([c], program.initial_tableau, program._qudit_positions, False, 1)
    native, python = TableauRunner.compile(*args), _python_path(TableauRunner.compile, *args)
    np.testing.assert_array_equal(native._program, python._program)
    assert native._measured == python._measured

    # Anything but Python ints and None in int64 leaves the arrays to the Python path.
    for field, value in (("qudit_index", True), ("qudit_index", np.int64(1)), ("target_index", 2 ** 70),
                         ("gate_id", 5.0)):
        operations = copy.deepcopy(c.operations)
        setattr(operations[0], field, value)
        assert _backend.instruction_fields(operations) is None
    assert _backend.instruction_fields(tuple(c.operations)) is None


def test_native_flat_generators_match_the_python_path():
    _require_native()
    from sdim import dem

    class Mechanism:
        def __init__(self, generators):
            self.generators = generators

    for mechanisms, plain in (([Mechanism([{1: 2, 3: -4}, {}]), Mechanism([]), Mechanism([{0: 2 ** 62}])], True),
                              ([], True), ([Mechanism([{1: True}])], False), ([Mechanism([{1: 2 ** 70}])], False),
                              ([Mechanism([{np.int64(1): 2}])], False), ([Mechanism(({1: 2},))], True)):
        native = dem._flat_generators(mechanisms)
        assert _same_arrays(native, _python_path(dem._flat_generators, mechanisms))
        assert (native is not None) == plain


# One generator dict of 10**5 entries listed 10**6 times: 10**11 entries, whose 800 GB arrays cannot
# be allocated under the address-space limit, after the 8 MB array of the generator sizes was.
# Prints the growth of the process's address space over 30 such calls, in KiB.
_FLAT_GENERATORS_ALLOCATION_SCRIPT = r"""
import resource, types
from sdim import _backend

def vm_kib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:"))

native = _backend._native()
generator = {i: 1 for i in range(100_000)}
mechanisms = [types.SimpleNamespace(generators=[generator] * 1_000_000)]
resource.setrlimit(resource.RLIMIT_AS, ((vm_kib() + (1 << 20)) * 1024, resource.getrlimit(resource.RLIMIT_AS)[1]))

def attempt():
    try:
        native.flat_generators(mechanisms)
    except MemoryError:
        return
    raise SystemExit("flat_generators did not raise MemoryError")

attempt()
before = vm_kib()
for _ in range(30):
    attempt()
print(vm_kib() - before)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and sets RLIMIT_AS")
@pytest.mark.skipif("san." in os.environ.get("LD_PRELOAD", ""), reason="a sanitizer's allocator aborts on 800 GB")
def test_native_flat_generators_frees_its_arrays_when_an_allocation_fails():
    """A MemoryError from the third of the four arrays frees the two made before it (it leaked them)."""
    _require_native()
    # -P: the installed sdim, as in this process, not a checkout on the working directory.
    out = subprocess.run([sys.executable, "-P", "-c", _FLAT_GENERATORS_ALLOCATION_SCRIPT], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    # 30 leaks of the 8 MB array would be 240 MB; without them the heap may keep one array's worth.
    assert int(out.stdout) < 64 * 1024, out.stdout


@pytest.mark.parametrize("place", range(4))
def test_dem_mechanisms_takes_int64_arrays_only(place):
    # Another dtype was converted, and a float array lost its fractions.
    _require_native()
    from sdim import _native
    from sdim.dem import ErrorMechanism

    arrays = [np.array(v, dtype=np.int64) for v in ([0, 1], [0, 1], [0], [1])]

    def made():
        return _native.dem_mechanisms(ErrorMechanism, ["X"], 3, False, [0], [""], [0], [0], [0], [0.25], [0.25], *arrays)

    assert [m.generators for m in made()] == [[{0: 1}]]
    for dtype in (np.float64, np.int32):
        arrays[place] = arrays[place].astype(dtype)
        with pytest.raises(TypeError):
            made()

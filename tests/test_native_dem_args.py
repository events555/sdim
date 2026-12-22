"""
Direct calls of the DEM entry points of sdim._native with arguments their Python callers never pass.

`_sampler_arrays`, `dem_prep` and `dem_incidence` make arguments these entry points can trust; a
direct caller can pass others. The entry points must refuse those (False or None), not read or write
outside the arrays they were given. The calls that crashed run in a child process.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import sdim.dem as D
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
from tests._streams import dem_chain_only, dem_default_only

SHOTS = 256


def _missing():
    if os.environ.get("SDIM_REQUIRE_NATIVE") == "1":
        pytest.fail("SDIM_REQUIRE_NATIVE=1, but the C++ extension sdim._native is not available")
    pytest.skip("the C++ extension sdim._native is not built")


def _walk():
    native = D._native_walk()
    if native is None:
        _missing()
    return native


def _model(d=2):
    # Mechanisms on detectors 0 and 9 and observable 0.
    return DetectorErrorModel(d, 10, 1, [ErrorMechanism(0.3, [{0: 1, 9: 1, 10: 1}], "m")] * 3)


def _args(native, d=2):
    _, args = D._sampler_arrays(_model(d))
    (bin_ptr, bin_pmax, bin_log_keep, info, _, always_off, pack, d, thresh, nprime,
     tab_info, tab_keep, tab_alias, tab_coef) = args
    plan = native.dem_walk_plan(info, pack, tab_info, always_off, bin_ptr, int(d))
    assert plan is not None
    return dict(plan=plan, states=D._BlockStream(5).states(0, 1), bin_ptr=bin_ptr, bin_pmax=bin_pmax,
                bin_log_keep=bin_log_keep, always_off=always_off, pack=pack, d=int(d), thresh=int(thresh),
                nprime=int(nprime), tab_info=tab_info, tab_keep=tab_keep, tab_alias=tab_alias, tab_coef=tab_coef)


def _rows(det_cols, obs_cols, guard=1 << 12):
    """det and obs as views into one zeroed buffer, with guard bytes around each."""
    n_det, n_obs = SHOTS * det_cols, SHOTS * obs_cols
    buf = np.zeros(3 * guard + n_det + n_obs, dtype=np.uint8)
    det = buf[guard:guard + n_det].reshape(SHOTS, det_cols)
    obs = buf[2 * guard + n_det:2 * guard + n_det + n_obs].reshape(SHOTS, obs_cols)
    return buf, det, obs


def _outside(buf, det, obs):
    rest = buf.copy()
    for view in (det, obs):
        lo = view.__array_interface__["data"][0] - buf.__array_interface__["data"][0]
        rest[lo:lo + view.size] = 0
    return int(np.count_nonzero(rest))


def _call(native, a, det, obs, bits=-1):
    return native.dem_walk(a["plan"], 0, 1, det, obs, 256, a["states"], a["bin_ptr"], a["bin_pmax"],
                           a["bin_log_keep"], a["always_off"], a["pack"], a["d"], a["thresh"], a["nprime"],
                           a["tab_info"], a["tab_keep"], a["tab_alias"], a["tab_coef"], bits, "avx2")


@pytest.mark.parametrize("det_cols, obs_cols, bits", [(3, 1, -1), (10, 0, -1), (2, 0, 10)],
                         ids=["det_narrower_than_the_targets", "obs_without_columns", "bits_obs_without_columns"])
def test_dem_walk_refuses_rows_narrower_than_the_targets(det_cols, obs_cols, bits):
    native = _walk()
    buf, det, obs = _rows(det_cols, obs_cols)
    assert _call(native, _args(native), det, obs, bits) is False
    assert _outside(buf, det, obs) == 0


@dem_default_only
def test_dem_sampler_core_refuses_rows_narrower_than_the_targets():
    _walk()
    core = _model().compile_sampler(5)._core
    if core is None:
        pytest.skip("no native sampler core")
    buf, det, obs = _rows(10, 0)
    assert core.draw(det, obs, D._BlockStream(5).states(0, 1), 1, -1, "avx2") is False
    assert _outside(buf, det, obs) == 0


@dem_chain_only
def test_dem_sampler_core_refuses_rows_narrower_than_the_targets_on_the_chain():
    from sdim import dem_chain
    native = dem_chain._native()
    core = _model().compile_sampler(5)._core
    if native is None or core is None or core.chain() is None:
        pytest.skip("no native sampler core")
    buf, det, obs = _rows(10, 0)
    assert native.chain_walk(core.chain(), 0, 0, 1, D._BlockStream(5).states(0, 1), det, obs, False, "avx2") is False
    assert _outside(buf, det, obs) == 0


@pytest.mark.parametrize("nd,no", [(2**62 - 1, 1), (10, 2**63 - 1)])
def test_dem_sampler_core_refuses_excessive_total_width(nd, no):
    native = _walk()
    model = _model()
    assert native.dem_sampler_core(model.mechanisms, ErrorMechanism, 2, nd, no, False,
                                   D._LOG_KEEP_CACHE, D._log_keep, D._SAMPLE_CHUNK, D._montgomery(2),
                                   D._NO_TABLES, D._NO_LOOSE, 5) is None


@pytest.mark.parametrize("d", [2, 3])
def test_dem_walk_refuses_a_pack_other_than_the_plans(d):
    native = _walk()
    a = _args(native, d)
    # The same size, a target far past the rows.
    pack = a["pack"].copy()
    pack[pack == 9] = 1 << 20
    a["pack"] = pack
    buf, det, obs = _rows(10, 1)
    assert _call(native, a, det, obs) is False
    assert _outside(buf, det, obs) == 0


@pytest.mark.parametrize("log_keep", [0.0, 1.0, float("nan")])
def test_dem_walk_refuses_bins_sampler_arrays_does_not_make(log_keep):
    native = _walk()
    a = _args(native)
    a["bin_log_keep"] = np.full_like(a["bin_log_keep"], log_keep)
    _, det, obs = _rows(10, 1)
    assert _call(native, a, det, obs) is False


@dem_chain_only
def test_chain_walk_takes_what_sampler_arrays_makes(monkeypatch):
    """The chain walk's checks refuse nothing the sampler passes: tables, a table no mechanism uses
    (one of no rows), bits and dense rows, q = 2 and q > 2."""
    from sdim import dem_chain
    native = dem_chain._native()
    if native is None:
        pytest.skip("no native extension")
    took = []

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def chain_walk(self, *args):
            took.append(native.chain_walk(*args))
            return took[-1]

    monkeypatch.setattr(D._backend, "_native_chain", lambda: Counted())
    table = PauliTable(2, [[1, 0], [0, 1], [1, 1]], [0.2, 0.3, 0.1])
    empty = ErrorMechanism(0.0, [{0: 1}, {}], table=PauliTable(2, [], []))
    for d in (2, 3, 5):
        rest = [ErrorMechanism(0.3, [{0: 1}, {1: d - 1}]), ErrorMechanism(0.6, [{0: 1}, {2: 1}], table=table),
                ErrorMechanism(1.0, [{1: 1, 2: 1}])]
        for mechs in (rest, rest + [empty], [empty] + rest):
            dem = DetectorErrorModel(d, 2, 1, mechs)
            for shots in (1, 300):
                dem.sample(shots, seed=1)
                dem.compile_sampler(seed=1).sample(shots)
                if d == 2:
                    dem.sample(shots, seed=1, bit_packed=True)
    assert took and all(took), took


@dem_default_only
def test_dem_walk_takes_what_sampler_arrays_makes(monkeypatch):
    """The checks above refuse nothing the sampler passes: tables, a table no mechanism uses (one of
    no rows), bits and dense rows, q = 2 and q > 2."""
    native = _walk()
    took = []

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def dem_walk(self, *args):
            took.append(native.dem_walk(*args))
            return took[-1]

    monkeypatch.setattr(D, "_native_walk", lambda: Counted())
    table = PauliTable(2, [[1, 0], [0, 1], [1, 1]], [0.2, 0.3, 0.1])
    empty = ErrorMechanism(0.0, [{0: 1}, {}], table=PauliTable(2, [], []))
    for d in (2, 3, 5):
        rest = [ErrorMechanism(0.3, [{0: 1}, {1: d - 1}]), ErrorMechanism(0.6, [{0: 1}, {2: 1}], table=table),
                ErrorMechanism(1.0, [{1: 1, 2: 1}])]
        for mechs in (rest, rest + [empty], [empty] + rest):
            dem = DetectorErrorModel(d, 2, 1, mechs)
            for shots in (1, 300):
                dem.sample(shots, seed=1)
                dem.compile_sampler(seed=1).sample(shots)
                if d == 2:
                    dem.sample(shots, seed=1, bit_packed=True)
    assert took and all(took), took


def _child(code):
    return subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, timeout=300)


def test_dem_walk_plan_refuses_a_block_past_the_pack():
    _walk()
    if not sys.platform.startswith("linux"):
        pytest.skip("needs mprotect")
    # The pack is the last 8 bytes of a page whose next page has no access: a block of 2**26
    # entries at offset 0 reads into it.
    r = _child(
        "import ctypes, mmap, struct, numpy as np; from sdim import dem as D; n = D._native_walk(); "
        "mm = mmap.mmap(-1, 2 * mmap.PAGESIZE); buf = (ctypes.c_char * (2 * mmap.PAGESIZE)).from_buffer(mm); "
        "libc = ctypes.CDLL(None); libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; "
        "assert libc.mprotect(ctypes.addressof(buf) + mmap.PAGESIZE, mmap.PAGESIZE, 0) == 0; "
        "pack = np.ndarray((2,), np.int32, buffer=buf, offset=mmap.PAGESIZE - 8); pack[:] = [1, 1 << 26]; "
        "info = np.array([[0, struct.unpack('<q', struct.pack('<d', 0.3))[0]]], dtype=np.int64); "
        "print('plan', n.dem_walk_plan(info, pack, np.zeros((0, 5), np.int64), np.zeros(0, np.int64), "
        "np.array([0, 1], np.int64), 2))")
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "plan None"


_BINS = (
    "import numpy as np; from sdim import dem as D; from sdim.dem import DetectorErrorModel, ErrorMechanism; "
    "n = D._native_walk(); d = DIM; "
    "dem = DetectorErrorModel(d, 10, 1, [ErrorMechanism(0.3, [{0: 1, 9: 1, 10: 1}], 'm')] * 3); "
    "_, a = D._sampler_arrays(dem); bin_ptr, info, always_off, pack, tab_info = a[0], a[3], a[5], a[6], a[10]; "
    "assert bin_ptr.tolist() == [0, 3] and n.dem_walk_plan(info, pack, tab_info, always_off, bin_ptr, d); "
    "print([n.dem_walk_plan(info, pack, tab_info, always_off, np.array(b, np.int64), d) "
    "for b in ([0, 7, 3], [0, 1 << 20, 3], [0, 2, 1, 3])])")


@pytest.mark.parametrize("d", [2, 3])
def test_dem_walk_plan_refuses_bins_past_the_mechanisms(d):
    # bin_ptr [0, 7, 3] with 3 mechanisms: make_plan read meta[k] and wrote meta8[k] for k up to 6
    # before the second bin, which falls, made it refuse.
    _walk()
    r = _child(_BINS.replace("DIM", str(d)))
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "[None, None, None]"


_CHANGED = (
    "import numpy as np; from sdim import dem as D; from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable; "
    "n = D._native_walk(); d = DIM; big = {t: 1 for t in range(9)}; big[12] = 1; "
    "table = PauliTable(2, [[1, 0], [0, 1], [1, 1]], [0.2, 0.3, 0.1]); "
    "dem = DetectorErrorModel(d, 12, 1, [ErrorMechanism(0.45, [big], 'm')] * 3 "
    "+ [ErrorMechanism(0.6, [{0: 1}, {2: 1}], table=table)] * 3); "
    "_, a = D._sampler_arrays(dem); (bin_ptr, bin_pmax, bin_log_keep, info, _, always_off, pack, dd, thresh, nprime, "
    "tab_info, tab_keep, tab_alias, tab_coef) = a; "
    "plan = n.dem_walk_plan(info, pack, tab_info, always_off, bin_ptr, int(dd)); "
    "states = D._BlockStream(5).states(0, 1); "
    "rows = lambda: (np.zeros((256, 12), np.uint8), np.zeros((256, 1), np.uint8)); "
    "call = lambda det, obs: (n.dem_walk(plan, 0, 1, det, obs, 256, states, bin_ptr, bin_pmax, bin_log_keep, "
    "always_off, pack, int(dd), int(thresh), int(nprime), tab_info, tab_keep, tab_alias, tab_coef, -1, 'avx2'), "
    "det.tobytes() + obs.tobytes()); "
    "before = call(*rows()); CHANGE; after = call(*rows()); "
    "print(before[0], after == before)")


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("change", ["pack[pack == 8] = 3012", "tab_keep[...] = 0; tab_alias[...] = 1 << 40"],
                         ids=["pack", "tables"])
def test_dem_walk_reads_the_arrays_it_checked(d, change):
    # Arrays changed in place after dem_walk_plan (the pack) or after a first dem_walk (the tables)
    # kept their data pointer, which was all run compared: at q = 3 the walk wrote target 3012 into
    # its 13-entry row, and alias 2**40 read tab_coef far past its end (SIGSEGV). The walk reads
    # the copies it checked, so the rows are those of the arrays as they were.
    _walk()
    r = _child(_CHANGED.replace("DIM", str(d)).replace("CHANGE", change))
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "True True"


_RESPONSES = r"""
import numpy as np
from sdim import _native as N
from sdim import dem as D
i64 = lambda *v: np.array(v, dtype=np.int64)
# A one-qudit frame gate (id 5) and M (id 14) on qudit 0, whose record 0 feeds target 0.
a = dict(gid=i64(5, 14), qa=i64(0, 0), qb=i64(-1, -1), mul_a=i64(1, 1), mul_inv=i64(1, 1),
         rec_of_op=i64(-1, 0), rptr=i64(0, 1), rtgt=i64(0), rcoef=i64(1), codes=i64(), q0=i64(), q1=i64(),
         gate_op=i64(), probe_count=D._PROBE_COUNT, probe_qudit=D._PROBE_QUDIT_FLAT,
         probe_kind=D._PROBE_KIND_FLAT, code_two_qudit=D._CODE_TWO_QUDIT_INT, d=2, n_qudits=1)
assert N.dem_responses(*a.values()) is not None
pc, pk, two = D._PROBE_COUNT, D._PROBE_KIND_FLAT, D._CODE_TWO_QUDIT_INT
c = int(np.flatnonzero((pc > 0) & (two == 0))[0])
pc_big, pk_bad = pc.copy(), pk.copy()
pc_big[c], pk_bad[4 * c] = 1 << 22, 1 << 40
one_gate = dict(codes=i64(c), q0=i64(0), q1=i64(0), gate_op=i64(0))
three = dict(gid=i64(5, 14, 14), qa=i64(0, 0, 0), qb=i64(-1, -1, -1), mul_a=i64(1, 1, 1), mul_inv=i64(1, 1, 1))
a.update(CHANGE)
print(N.dem_responses(*a.values()))
"""


@pytest.mark.parametrize("change", [
    "qa=i64(1 << 40, 0)",
    "gid=i64(9, 14), qb=i64(1 << 40, -1)",
    "rptr=i64(0, -(1 << 20))",
    "rptr=i64(0, 1 << 28)",
    "**one_gate, probe_count=pc_big",
    "**one_gate, probe_kind=pk_bad",
    "**three, rec_of_op=i64(-1, -(1 << 40), 0)",
], ids=["qa_past_the_qudits", "qb_past_the_qudits", "rptr_decreasing", "rptr_past_rtgt", "probe_count_above_4",
        "probe_kind_not_0_or_1", "measurement_without_a_record"])
def test_dem_responses_refuses_arrays_dem_prep_does_not_make(change):
    try:
        from sdim import _native  # noqa: F401
    except ImportError:
        _missing()
    r = _child(_RESPONSES.replace("CHANGE", f"dict({change})"))
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "None"


_EDGES = r"""
import numpy as np
from sdim import _native as N


class Mech:
    table = None
    probability = 0.1

    def __init__(self, gens):
        self.generators = gens


lp = lambda p, d, k: 0.0
m = 8
print(CALL)
"""


@pytest.mark.parametrize("call", [
    # m * no wraps to 8 == obs.size: find_columns would read obs past its 8 entries.
    "N.graph_columns(np.arange(m), np.ones(m, np.int64), np.full(m, -1), np.ones(m, np.int64), np.ones(m), "
    "np.zeros((m, 1), np.int64), m, 2 ** 61 + 1, True, 2.0 ** 24)",
    # (3**40 - 1) / 2 lines: the hash table's size doubled past 2**63 and the call never returned.
    "N.matching_edges([Mech([{j: 1} for j in range(40)])], 3, 40, 0, 2 ** 63 - 1, lp, 0, 1e-300)",
    # A line of probability 0 got weight inf where _pair_edges raises ZeroDivisionError.
    "N.matching_edges([Mech([{0: 1, 1: 1}])], 2, 2, 0, 8, lp, 0, 0.0)",
    "N.matching_graph([Mech([{0: 1, 1: 1}])], 2, 2, 0, 8, lp, 0, 0.0, 2.0 ** 24, 0)",
], ids=["graph_columns_obs_count_overflow", "matching_edges_lines_past_memory", "matching_edges_min_q_zero",
        "matching_graph_min_q_zero"])
def test_matching_edges_refuses_arguments_shepherd_does_not_pass(call):
    try:
        from sdim import _native  # noqa: F401
    except ImportError:
        _missing()
    r = subprocess.run([sys.executable, "-P", "-c", _EDGES.replace("CALL", call)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "None"


_PRESOLVE = r"""
import numpy as np
from sdim import _native as N
n, nwords, shift = 64, 8, 62
src = np.zeros((1, nwords), dtype=np.uint64)
src.view(np.uint8)[0, :2] = 1          # events at nodes 0 and 1
keep = np.zeros(nwords, dtype=np.uint64)
keep.view(np.uint8)[:n] = 1
wide = np.full((n, 4), -1, dtype=np.int64)
wide[:, :3] = 5, 10, 0                 # m1, m2, reach 0: the events are far, so their balls are read
ball_ptr = np.zeros(n + 1, dtype=np.int64)
ball_ptr[1:] = 1
ball_node, ball_dist = np.array([1], dtype=np.int64), np.ones(1, dtype=np.int64)
CHANGE
try:
    left = N.decode_presolve(src, keep, np.zeros((1, 1), np.uint64), wide, shift, ball_ptr, ball_node, ball_dist,
                             np.full(n, 3, np.int64), 1 << 50, np.zeros(n, np.uint64), np.zeros(n, np.uint64),
                             np.zeros((1, 1), np.int64), np.zeros(1, np.int64), np.zeros((33, 3), np.int64))
    print("left", left)
except ValueError as e:
    print("ValueError", e)
"""


@pytest.mark.parametrize("change, refused", [
    ("", False),
    ("wide[:, 2] = 3; wide[0, 3] = (1 << shift) | 1", False),
    ("wide[:, 2] = 3; wide[0, 3] = (1 << shift) | (1 << 61)", True),
    ("ball_node[0] = 1 << 61", True),
    ("ball_ptr[:2] = 1 << 40, (1 << 40) + 1", True),
    ("ball_ptr[:2] = 1, 0", True),
], ids=["far_events", "listed_node", "wide_node_past_the_tables", "ball_node_past_the_tables",
        "ball_ptr_past_ball_node", "ball_ptr_decreasing"])
def test_decode_presolve_refuses_tables_certify_does_not_make(change, refused):
    try:
        from sdim import _native  # noqa: F401
    except ImportError:
        _missing()
    r = subprocess.run([sys.executable, "-P", "-c", _PRESOLVE.replace("CHANGE", change)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.startswith("ValueError" if refused else "left"), r.stdout


_TABLES = r"""
import ctypes, mmap, sys
import numpy as np
from sdim import _native as N
i64 = lambda *a: np.array(a, dtype=np.int64)
e = np.zeros(0, dtype=np.int64)
if sys.platform.startswith("linux"):
    # adj_start = [0] as the last word before a page with no access.
    mm = mmap.mmap(-1, 2 * mmap.PAGESIZE)
    buf = (ctypes.c_char * (2 * mmap.PAGESIZE)).from_buffer(mm)
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    assert libc.mprotect(ctypes.addressof(buf) + mmap.PAGESIZE, mmap.PAGESIZE, 0) == 0
    guarded = np.ndarray((1,), np.int64, buffer=buf, offset=mmap.PAGESIZE - 8)
    guarded[0] = 0
try:
    CALL
    print("returned")
except ValueError as err:
    print("ValueError", err)
"""


@pytest.mark.parametrize("call", [
    # 3 * width wraps to 2: the rows of head (or wide) were written far past its buffer.
    "N.decode_tables(3, e, e, e, np.zeros(0, np.uint64), i64(0, 0, 0, 0), e, e, 48, (2 ** 64 + 2) // 3, 16, 16)",
    "N.decode_tables(3, e, e, e, np.zeros(0, np.uint64), i64(0, 0, 0, 0), e, e, 48, 8, (2 ** 64 + 2) // 3, 16)",
    # n + 1 wraps to INT64_MIN, so a 1-entry adj_start passed the length check and was read past.
    "N.decode_coboundary(2 ** 63 - 1, np.zeros(0, np.uint64), guarded, e, e)",
], ids=["head_width_overflow", "wide_width_overflow", "coboundary_n_max"])
def test_decode_tables_refuses_sizes_that_overflow(call):
    try:
        from sdim import _native  # noqa: F401
    except ImportError:
        _missing()
    if "guarded" in call and not sys.platform.startswith("linux"):
        pytest.skip("needs mprotect")
    r = subprocess.run([sys.executable, "-P", "-c", _TABLES.replace("CALL", call)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.startswith("ValueError"), r.stdout


@pytest.mark.parametrize("ball", [(2 ** 64 + 2) // 3, 2 ** 63 - 1])
def test_decode_tables_large_ball_matches_node_bound(ball):
    try:
        from sdim import _native
    except ImportError:
        _missing()
    empty = np.array([], dtype=np.int64)
    masks = np.array([], dtype=np.uint64)
    starts = np.zeros(4, dtype=np.int64)
    args = (3, empty, empty, empty, masks, starts, empty, empty)
    expected = _native.decode_tables(*args, 3, 8, 16, 16)
    actual = _native.decode_tables(*args, ball, 8, 16, 16)
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("int32_pack, n_targets, refused", [
    (True, 2 ** 31 + 5, True),
    (True, 2 ** 31 - 1, False),
    (False, 2 ** 31 + 5, False),
], ids=["int32_past_int32_max", "int32_at_int32_max", "int64_past_int32_max"])
def test_dem_sampler_refuses_an_int32_pack_for_targets_past_int32_max(int32_pack, n_targets, refused):
    # sdim asks for an int32 pack only when n_targets <= INT32_MAX; asked for one past it, the target
    # 2**31 + 1 was narrowed to -2**31 + 1 in the pack dem_sampler_plan returned.
    native = _walk()
    target = n_targets - 4
    mechs = [ErrorMechanism(0.5, [{target: 1}], "m"), ErrorMechanism(0.5, [{0: 1}], "m")]
    plan = native.dem_sampler_plan(mechs, ErrorMechanism, 2, n_targets, int32_pack)
    consts = D._MONTGOMERY.get(2) or D._montgomery(2)
    core = native.dem_sampler_core(mechs, ErrorMechanism, 2, n_targets, 0, int32_pack, D._LOG_KEEP_CACHE,
                                   D._log_keep, D._SAMPLE_CHUNK, consts, D._NO_TABLES, D._NO_LOOSE, 5)
    if refused:
        assert plan is None and core is None
    else:
        pack = plan[3]
        assert pack.dtype == (np.int32 if int32_pack else np.int64)
        assert target in pack.tolist() and min(pack.tolist()) >= 0
        assert core is not None

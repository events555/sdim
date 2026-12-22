"""
The output pool of sdim._native (native/src/output_pool.cpp), behind sdim._backend.output_empty,
output_zeros and output_empty_warm.

A pooled array's buffer goes back to the pool only when the last array, view and buffer export on
it are gone, the pool keeps one buffer per size class under its cap, and pooled arrays pickle, save
and copy as other arrays.  SDIM_OUTPUT_POOL=0 gives NumPy's arrays and =fresh new pages on every
call.  The samplers give the same bytes with the pool on, off, fresh and poisoned (every recycled
buffer filled with a byte pattern), and without the extension.  The pool is thread
safe and empty in a forked child.  Without the extension the tests skip, unless
SDIM_REQUIRE_NATIVE=1, where they fail.
"""

import gc
import io
import os
import pickle
import random
import subprocess
import sys
import threading

import numpy as np
import pytest

from sdim import _backend

MIN = 1 << 16


def _native():
    module = _backend._native()
    if module is not None:
        return module
    if os.environ.get("SDIM_REQUIRE_NATIVE") == "1":
        pytest.fail("SDIM_REQUIRE_NATIVE=1, but the C++ extension sdim._native is not available")
    pytest.skip("the C++ extension sdim._native is not built")


@pytest.fixture
def pool():
    """The native module with the pool on, empty, at its default cap; restored afterwards."""
    native = _native()
    gc.collect()
    mode, cap = native._output_pool_configure(mode="off")
    native._output_pool_configure(mode="on", cap=512 << 20)
    yield native
    gc.collect()
    native._output_pool_poison(-1)
    native._output_pool_configure(mode="off")
    native._output_pool_configure(mode=mode, cap=cap)


def _address(array) -> int:
    return array.__array_interface__["data"][0]


def test_native_import_defers_numpy_until_concurrent_first_allocations():
    import sdim

    _native()
    code = """
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

sys.path.insert(0, sys.argv[1])
from sdim import _native
assert 'numpy' not in sys.modules
start = Barrier(4)

def allocate(i):
    start.wait()
    array = _native.output_array((1024, 128), 'uint16', True)
    assert not array.any()
    array.fill(i)
    return array

with ThreadPoolExecutor(4) as executor:
    arrays = list(executor.map(allocate, range(4)))
for i, array in enumerate(arrays):
    assert array.shape == (1024, 128) and array.dtype.name == 'uint16'
    assert (array == i).all()
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    subprocess.run([sys.executable, "-I", "-c", code, root], check=True, timeout=60)


def test_pooled_array_layout(pool):
    a = _backend.output_empty((1000, 131), np.uint16)
    assert a.shape == (1000, 131) and a.dtype == np.uint16
    assert a.flags.c_contiguous and a.flags.writeable and a.flags.aligned
    assert not a.flags.owndata and type(a.base).__name__ == "PyCapsule"
    assert _address(a) % 64 == 0
    z = _backend.output_zeros([3, 40000], "int64")
    assert z.shape == (3, 40000) and z.dtype == np.int64 and not z.any()
    one = _backend.output_empty(MIN, np.uint8)
    assert one.shape == (MIN,) and not one.flags.owndata
    # Below 64 KiB, or of a dtype that is not a number, numpy makes the array.
    small = _backend.output_empty((10, 10), np.int64)
    assert small.flags.owndata and small.base is None
    zeros = _backend.output_zeros((7, 9), np.uint8)
    assert zeros.flags.owndata and not zeros.any()
    objects = _backend.output_zeros(MIN, object)
    assert objects.flags.owndata and objects[0] == 0
    with pytest.raises(ValueError):
        _backend.output_empty((-1, 5), np.uint8)
    with pytest.raises(TypeError):
        _backend.output_empty((2.5, 5), np.uint8)


def test_large_zeros_come_from_numpy(pool):
    limit = pool._output_pool_stats()["zeroed_max_bytes"]
    big = _backend.output_zeros(limit + 1, np.uint8)
    assert big.flags.owndata and big.base is None and not big[::4096].any()
    at = _backend.output_zeros(limit, np.uint8)
    assert not at.flags.owndata and not at[::4096].any()
    empty = _backend.output_empty(limit + 1, np.uint8)
    assert not empty.flags.owndata


def test_pooled_zeros_after_reuse(pool):
    a = _backend.output_empty((MIN, 3), np.uint8)
    a.fill(0xEE)
    address = _address(a)
    del a
    z = _backend.output_zeros((MIN, 3), np.uint8)
    assert _address(z) == address and not z.any()
    del z
    w, warm = _backend.output_empty_warm((MIN, 3), np.uint8)
    assert warm and _address(w) == address
    del w
    cold, warm = _backend.output_empty_warm((MIN, 5), np.uint8)
    assert not warm


# Ways to keep a pooled array's buffer without the array itself.
_HOLDERS = {
    "view": lambda a: a.view(np.uint16),
    "slice": lambda a: a[5:9],
    "transpose": lambda a: a.T,
    "reshape": lambda a: a.reshape(-1),
    "nested": lambda a: a[1:][::2][3:].T,
    "memoryview": memoryview,
    "frombuffer": lambda a: np.frombuffer(a, dtype=np.uint8),
    "dlpack": np.from_dlpack,
    "base": lambda a: a.base,
}


@pytest.mark.parametrize("keep", sorted(_HOLDERS))
def test_no_reuse_while_a_view_lives(pool, keep):
    a = _backend.output_empty((1 << 12, 64), np.uint8)
    a[...] = np.arange(64, dtype=np.uint8)
    expected = None if keep == "base" else np.array(_HOLDERS[keep](a.copy()))
    address = _address(a)
    held = _HOLDERS[keep](a)
    del a
    gc.collect()
    others = [_backend.output_empty((1 << 12, 64), np.uint8) for _ in range(3)]
    for other in others:
        assert _address(other) != address
        other.fill(0xFF)
    if keep != "base":
        assert np.array_equal(np.asarray(held), expected)
    else:
        assert type(held).__name__ == "PyCapsule"
    del others
    gc.collect()
    del held
    gc.collect()
    again = _backend.output_empty((1 << 12, 64), np.uint8)
    assert _address(again) == address


def test_buffer_returns_after_last_reference(pool):
    a = _backend.output_empty((1 << 12, 64), np.uint8)
    address = _address(a)
    view = a[100:]
    del a
    assert pool._output_pool_stats()["retained_buffers"] == 0
    del view
    stats = pool._output_pool_stats()
    assert stats["retained_buffers"] == 1 and stats["retained_bytes"] == pool._output_pool_class(1 << 18)
    b = _backend.output_empty((1 << 12, 64), np.uint8)
    assert _address(b) == address


def test_miss_evicts_before_return(pool):
    pool._output_pool_configure(cap=9 * MIN)
    held = _backend.output_empty(3 * MIN, np.uint8)[::2]
    held.fill(17)
    for n in (2, 1, 4):
        idle = _backend.output_empty(n * MIN, np.uint8)
        newest = _address(idle)
        del idle
    before = pool._output_pool_stats()
    assert before["retained_bytes"] == 7 * MIN
    oversized = _backend.output_empty(9 * MIN + 1, np.uint8)
    del oversized
    assert pool._output_pool_stats()["retained_bytes"] == 7 * MIN

    incoming, warm = _backend.output_empty_warm((4 * MIN + 1,), np.uint8)
    assert not warm and not np.shares_memory(held, incoming)
    incoming.fill(23)
    live = pool._output_pool_stats()
    assert live["retained_bytes"] == 4 * MIN
    assert live["evicted"] == before["evicted"] + 2
    survivor, warm = _backend.output_empty_warm((4 * MIN,), np.uint8)
    assert warm and _address(survivor) == newest
    del survivor, incoming
    assert pool._output_pool_stats()["retained_bytes"] == 9 * MIN
    assert (held == 17).all()
    del held
    assert pool._output_pool_stats()["retained_bytes"] == 8 * MIN


def test_first_overlap_preserves_newest(pool):
    # 320 and 224 MiB under a 512 MiB cap, scaled down by 512.
    pool._output_pool_configure(cap=16 * MIN)
    for n in (2, 7):
        a = _backend.output_empty(n * MIN, np.uint8)
        address = _address(a)
        del a
    large = _backend.output_empty(10 * MIN, np.uint8)
    small, warm = _backend.output_empty_warm((7 * MIN,), np.uint8)
    assert warm and _address(small) == address
    del large, small
    assert pool._output_pool_stats()["retained_bytes"] == 7 * MIN


def test_repeated_overlap_hits_older_class(pool):
    pool._output_pool_configure(cap=16 * MIN)
    for i in range(4):
        # The newer 2-unit buffer makes protecting only the newest insufficient.
        pool._output_pool_configure(mode="on", cap=16 * MIN)
        large, warm = _backend.output_empty_warm((10 * MIN,), np.uint8)
        assert not warm
        small, warm = _backend.output_empty_warm((7 * MIN,), np.uint8)
        assert warm == (i > 0)
        newer = _backend.output_empty(2 * MIN, np.uint8)
        del large, small, newer
        assert pool._output_pool_stats()["retained_bytes"] == 9 * MIN


def _check_growth_after_reset(pool):
    for n in (3, 4):
        a = _backend.output_empty(n * MIN, np.uint8)
        del a
    large = _backend.output_empty(5 * MIN, np.uint8)
    assert pool._output_pool_stats()["retained_bytes"] == 4 * MIN
    del large


@pytest.mark.parametrize("transition", ["off", "fresh", "cap"])
def test_growth_restarts_after_reconfiguration(pool, transition):
    pool._output_pool_configure(cap=9 * MIN)
    previous = _backend.output_empty(6 * MIN, np.uint8)
    del previous
    if transition == "cap":
        pool._output_pool_configure(cap=0)
    else:
        pool._output_pool_configure(mode=transition)
    pool._output_pool_configure(mode="on", cap=9 * MIN)
    _check_growth_after_reset(pool)


def test_one_buffer_per_class_and_the_cap(pool):
    sizes = [MIN, 3 * MIN, 1 << 20, (1 << 20) + 1, 5 << 20, 9 << 20, 17 << 20, 40 << 20]
    for n in sizes:
        cls = pool._output_pool_class(n)
        assert cls >= n and cls % MIN == 0 and cls <= n + n // 8 + MIN
    assert pool._output_pool_class(1 << 20) == pool._output_pool_class((1 << 20) - 5)
    # Two arrays of one class die: the pool keeps one buffer.
    a, b = _backend.output_empty(1 << 20, np.uint8), _backend.output_empty(1 << 20, np.uint8)
    del a, b
    stats = pool._output_pool_stats()
    assert stats["retained_buffers"] == 1 and stats["retained_bytes"] == 1 << 20
    # A cap of 4 MiB: the oldest buffers go, and a larger one is never kept.
    pool._output_pool_configure(cap=4 << 20)
    arrays = [_backend.output_empty(n, np.uint8) for n in (1 << 20, 2 << 20, 3 << 20, 9 << 20)]
    for array in arrays:
        array.fill(1)
    del array
    arrays.pop()   # the 9 MiB array: larger than the cap
    stats = pool._output_pool_stats()
    assert stats["retained_bytes"] <= 4 << 20 and stats["dropped"] >= 1
    while arrays:
        arrays.pop(0)
        stats = pool._output_pool_stats()
        assert stats["retained_bytes"] <= 4 << 20
    assert stats["retained_buffers"] == 1 and stats["retained_bytes"] == 3 << 20   # the newest released
    # A lower cap evicts at once; a cap of 0 keeps nothing.
    pool._output_pool_configure(cap=0)
    assert pool._output_pool_stats()["retained_bytes"] == 0
    c = _backend.output_empty(1 << 20, np.uint8)
    del c
    assert pool._output_pool_stats()["retained_bytes"] == 0


def test_many_sizes_stay_under_the_cap(pool):
    pool._output_pool_configure(cap=16 << 20)
    rng = random.Random(5)
    live = []
    for _ in range(400):
        n = rng.choice([MIN, 1 << 18, 1 << 20, 3 << 20, 7 << 20, 20 << 20]) + rng.randrange(0, 4096)
        array = _backend.output_empty(n, np.uint8)
        array[::4096] = 7
        live.append(array)
        if len(live) > 4 or rng.random() < 0.5:
            live.pop(rng.randrange(len(live)))
        assert pool._output_pool_stats()["retained_bytes"] <= 16 << 20
    del live, array
    assert pool._output_pool_stats()["retained_bytes"] <= 16 << 20


def test_pooled_arrays_pickle_save_copy_and_slice(pool, tmp_path):
    a = _backend.output_empty((3000, 37), np.int64)
    a[...] = np.arange(a.size, dtype=np.int64).reshape(a.shape) % 5
    expected = np.arange(a.size, dtype=np.int64).reshape(a.shape) % 5
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        loaded = pickle.loads(pickle.dumps(a, protocol=protocol))
        assert type(loaded) is np.ndarray and type(loaded.base).__name__ != "PyCapsule"
        assert np.array_equal(loaded, expected) and loaded.dtype == np.int64 and loaded.flags.c_contiguous
        assert not np.shares_memory(loaded, a)
    buffers = []
    out_of_band = pickle.loads(pickle.dumps(a, protocol=5, buffer_callback=buffers.append), buffers=buffers)
    assert np.array_equal(out_of_band, expected)
    stream = io.BytesIO()
    np.save(stream, a)
    stream.seek(0)
    assert np.array_equal(np.load(stream), expected)
    np.save(tmp_path / "a.npy", a)
    assert np.array_equal(np.load(tmp_path / "a.npy"), expected)
    np.savez_compressed(tmp_path / "a.npz", a=a)
    assert np.array_equal(np.load(tmp_path / "a.npz")["a"], expected)
    copy = a.copy()
    assert copy.flags.owndata and np.array_equal(copy, expected)
    assert np.array_equal(a[10:20, 3:5], expected[10:20, 3:5])
    assert np.array_equal(a[::-3], expected[::-3])
    assert np.array_equal(np.ascontiguousarray(a), expected)
    assert np.array_equal(a.astype(np.uint8), expected.astype(np.uint8))
    with pytest.raises(ValueError, match="does not own its data"):
        a.resize((10, 37))
    address = _address(a)
    del a, out_of_band, buffers
    gc.collect()
    assert np.array_equal(copy, expected) and np.array_equal(loaded, expected)
    b = _backend.output_empty((3000, 37), np.int64)
    assert _address(b) == address


def test_without_native_is_numpy(pool):
    with _backend._without_native():
        a = _backend.output_empty((1 << 12, 64), np.uint8)
        z = _backend.output_zeros((1 << 12, 64), np.uint8)
        w, warm = _backend.output_empty_warm((1 << 12, 64), np.uint8)
    assert a.flags.owndata and z.flags.owndata and w.flags.owndata and not warm and not z.any()


def test_fresh_maps_new_pages_every_call(pool):
    pool._output_pool_configure(mode="fresh")
    before = pool._output_pool_stats()
    for _ in range(5):
        a, warm = _backend.output_empty_warm((1 << 14, 64), np.uint8)
        assert not warm and not a.flags.owndata
        a.fill(3)
        z = _backend.output_zeros((1 << 14, 64), np.uint8)
        assert not z.any()
        del a, z
    after = pool._output_pool_stats()
    assert after["mode"] == "fresh" and after["retained_bytes"] == 0 and after["hits"] == before["hits"]
    assert after["misses"] - before["misses"] == 10


def test_off_gives_numpy_arrays(pool):
    kept = _backend.output_empty((1 << 14, 64), np.uint8)
    pool._output_pool_configure(mode="off")
    before = pool._output_pool_stats()
    for _ in range(3):
        a, warm = _backend.output_empty_warm((1 << 14, 64), np.uint8)
        z = _backend.output_zeros((1 << 14, 64), np.int64)
        e = _backend.output_empty((3, 1 << 14), np.int32)
        for array in (a, z, e):
            assert array.flags.owndata and array.base is None and array.flags.c_contiguous
        assert not warm and not z.any() and e.shape == (3, 1 << 14) and e.dtype == np.int32
        a.resize((10, 10))
        del a, z, e
    del kept   # made with the pool on: its buffer goes back to the system, not to the pool
    after = pool._output_pool_stats()
    assert after["mode"] == "off" and after["retained_bytes"] == 0
    assert after["hits"] == before["hits"] and after["misses"] == before["misses"]
    with pytest.raises(ValueError):
        pool._output_pool_configure(mode="sometimes")


def test_threads_never_share_a_live_buffer(pool):
    pool._output_pool_configure(cap=8 << 20)
    errors = []
    start = threading.Barrier(4)

    def work(k):
        rng = random.Random(k)
        start.wait()
        live = []
        try:
            for i in range(300):
                n = rng.choice([MIN, 1 << 17, 1 << 20, 3 << 20])
                array = _backend.output_empty(n, np.uint8)
                tag = (k * 64 + i) % 251
                array.fill(tag)
                live.append((array, tag))
                if len(live) > 3:
                    old, old_tag = live.pop(rng.randrange(len(live)))
                    if old[0] != old_tag or old[-1] != old_tag or old[len(old) // 2] != old_tag:
                        errors.append((k, i))
            for old, old_tag in live:
                if not (old == old_tag).all():
                    errors.append((k, "end"))
        except Exception as error:   # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert pool._output_pool_stats()["retained_bytes"] <= 8 << 20


def _circuit(q, n=9, rounds=5, p=0.02):
    """A repetition code of n data qudits at dimension q: x_i - x_{i+1} measured `rounds` times."""
    from sdim.circuit import Circuit
    c = Circuit(2 * n - 1, q)
    data, ancillas = list(range(n)), list(range(n, 2 * n - 1))
    for r in range(rounds):
        c.add_gate("RESET", ancillas)
        c.add_gate("N1", data, noise_channel="d", prob=p)
        for i in range(n - 1):
            c.add_gate("CNOT", i, n + i)
            c.add_gate("CNOT_INV", i + 1, n + i)
        c.add_gate("N1", ancillas, noise_channel="f", prob=p)
        c.add_gate("M", ancillas)
        for i in range(n - 1):
            k = n - 1 - i
            c.add_gate("DETECTOR", expr=f"rec[-{k}]" if r == 0 else f"rec[-{k}] - rec[-{k + n - 1}]")
    c.add_gate("M", data)
    for i in range(n - 1):
        c.add_gate("DETECTOR", expr=f"rec[-{n - i}] - rec[-{n - i - 1}] - rec[-{2 * n - 1 - i}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{n}]")
    return c


@pytest.mark.parametrize("n, flat", [(7, False), (9, True)])
def test_recycled_detector_pages_preserve_seeded_rows(pool, monkeypatch, n, flat):
    from sdim import Program

    program = Program(_circuit(2, n=n, p=0.001))
    seen = []
    alloc = _backend.output_empty_warm

    def take(shape, dtype):
        array, warm = alloc(shape, dtype)
        seen.append(warm)
        return array, warm

    monkeypatch.setattr(_backend, "output_empty_warm", take)
    pool._output_pool_poison(0xAB)

    def sample():
        random.seed(51)
        np.random.seed(51)
        return tuple(row.tobytes() for row in program.sample_detectors(131073, dtype="auto"))

    expected = sample()
    assert sample() == expected
    assert seen == ([False, True] if flat else [])
    with _backend._without_pool():
        assert sample() == expected
    assert seen == ([False, True, False] if flat else [])


def test_warm_detector_writes_preserve_unaligned_edges(pool, monkeypatch):
    from sdim import Program

    if _backend.native_isa() != "avx2":
        pytest.skip("needs the AVX2 frame writer")
    program = Program(_circuit(2, n=9, p=0.001))

    def sample():
        random.seed(51)
        np.random.seed(51)
        return program.sample_detectors((1 << 22) // 48 + 2, dtype="auto", method="frame")

    expected = sample()
    assert expected[0].nbytes > 1 << 22
    buf = np.empty(expected[0].nbytes + 128, dtype=np.uint8)
    # After the head, the first full store starts on a packed byte for offset 8 but not 1.
    for offset in (8, 1):
        buf.fill(0xA5)
        start = 64 - _address(buf) % 32 + offset
        end = start + expected[0].nbytes
        target = buf[start:end].reshape(expected[0].shape)
        monkeypatch.setattr(_backend, "output_empty_warm", lambda shape, dtype, out=target: (out, True))
        det, obs = sample()
        assert det is target
        np.testing.assert_array_equal(det, expected[0])
        np.testing.assert_array_equal(obs, expected[1])
        assert (buf[:start] == 0xA5).all() and (buf[end:] == 0xA5).all()


def _sample_all(q=2, shots=20000):
    """Bytes of every sampler kind on the test circuit at dimension q, under fixed seeds."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    circuit = _circuit(q)
    out = []
    random.seed(11)
    np.random.seed(11)
    for dtype in ("auto", np.int64):
        out += Program(circuit).sample_detectors(shots, dtype=dtype)
        out += [Program(circuit).sample_measurements(shots + 3, dtype=dtype)]
        out += [x for chunk in Program(circuit).iter_detectors(shots, chunk_size=3001, dtype=dtype) for x in chunk]
        out += list(Program(circuit).iter_measurements(shots, chunk_size=2999, dtype=dtype))
        out += Program(circuit).sample_detectors(shots, method="dem", dtype=dtype)
        dem = DetectorErrorModel.from_circuit(circuit)
        out += dem.sample(shots, seed=4, dtype=dtype)
        sampler = dem.compile_sampler(4, dtype=dtype)
        out += sampler.sample(shots) + sampler.sample(777) + sampler.sample(shots)
        out += sampler.sample(shots, postselect=[0, 3])[:2] + sampler.sample(shots, return_fired=True)[:2]
        fast = dem.compile_sampler(4, dtype=dtype, fast=True)
        out += fast.sample(shots) + fast.sample(31) + fast.sample(shots)
    if q == 2:
        program = Program(circuit)
        out += program.sample_detectors(shots, bit_packed=True) + program.sample_detectors(shots + 5, bit_packed=True)
        out += [program.sample_measurements(shots, bit_packed=True)]
        out += Program(circuit).sample_detectors(shots, method="dem", bit_packed=True)
        dem = DetectorErrorModel.from_circuit(circuit)
        out += dem.sample(shots, seed=4, bit_packed=True)
        sampler = dem.compile_sampler(4)
        out += sampler.sample(shots, bit_packed=True) + sampler.sample(9, bit_packed=True)
        fast = dem.compile_sampler(4, fast=True)
        out += fast.sample(shots, bit_packed=True) + fast.sample(shots, bit_packed=True)
    return [np.ascontiguousarray(x).tobytes() + str(x.dtype).encode() + str(x.shape).encode() for x in out]


@pytest.mark.parametrize("q", [2, 3, 5])
def test_poisoned_pool_gives_the_same_bytes(pool, q):
    reference = _sample_all(q)
    for byte in (0x00, 0xAB, 0xFF):
        pool._output_pool_poison(byte)
        assert _sample_all(q) == reference
    pool._output_pool_poison(-1)
    assert pool._output_pool_stats()["hits"] > 0
    for mode in ("fresh", "off"):
        pool._output_pool_configure(mode=mode)
        assert _sample_all(q) == reference
    with _backend._without_native():
        assert _sample_all(q) == reference


# Imports the sdim the tests import (an installed wheel or the checkout), then this file by path.
_SUBPROCESS = """
import hashlib, importlib.util, sys
sys.path.insert(0, sys.argv[1])
import sdim
from sdim import _backend
spec = importlib.util.spec_from_file_location("output_pool_tests", sys.argv[2])
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
digest = hashlib.sha256(b"".join(tests._sample_all())).hexdigest()
native = _backend._native()
print(digest, None if native is None else native._output_pool_stats()["mode"])
"""


@pytest.mark.parametrize("env, mode", [({"SDIM_OUTPUT_POOL": "0"}, "off"), ({"SDIM_OUTPUT_POOL": " Off "}, "off"),
                                       ({"SDIM_OUTPUT_POOL": "fresh"}, "fresh"), ({"SDIM_OUTPUT_POOL": "1"}, "on"),
                                       ({"SDIM_NO_NATIVE": "1"}, "None")])
def test_environment_gives_the_same_bytes(pool, env, mode):
    import hashlib
    import sdim
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    expected = hashlib.sha256(b"".join(_sample_all())).hexdigest()
    environ = {k: v for k, v in os.environ.items() if k not in ("SDIM_OUTPUT_POOL", "SDIM_NO_NATIVE")}
    environ.update(env)
    run = subprocess.run([sys.executable, "-P", "-c", _SUBPROCESS, package_root, os.path.abspath(__file__)],
                         env=environ, capture_output=True, text=True, check=True)
    digest, got = run.stdout.split()
    assert digest == expected and got == mode


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork here")
def test_forked_child_starts_with_an_empty_pool(pool):
    reference = _sample_all()
    pool._output_pool_configure(cap=0)
    pool._output_pool_configure(cap=9 * MIN)
    kept = _backend.output_empty((1 << 12, 64), np.uint8)
    kept.fill(9)
    dead = _backend.output_empty((1 << 13, 64), np.uint8)
    del dead
    assert pool._output_pool_stats()["retained_bytes"] > 0
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:   # pragma: no cover - the child reports through the pipe
        status = 1
        try:
            stats = pool._output_pool_stats()
            ok = stats["retained_bytes"] == 0 and stats["retained_buffers"] == 0 and stats["mode"] == "on"
            _check_growth_after_reset(pool)
            pool._output_pool_configure(cap=512 << 20)
            ok = ok and bool((kept == 9).all()) and _sample_all() == reference
            del kept
            ok = ok and pool._output_pool_stats()["retained_buffers"] >= 1
            status = 0 if ok else 2
        finally:
            os.write(write, bytes([status]))
            os._exit(status)
    os.close(write)
    answer = os.read(read, 1)
    os.close(read)
    _, code = os.waitpid(pid, 0)
    assert answer == b"\x00" and os.WEXITSTATUS(code) == 0
    assert (kept == 9).all() and pool._output_pool_stats()["retained_bytes"] > 0


@pytest.mark.parametrize("zeroed", [False, True])
@pytest.mark.parametrize("shape", [(2 ** 63, 3), 2 ** 63, (3, 2 ** 64), (-1,), (2.5,), "3", (2 ** 62, 8),
                                   (1,) * 40, (1,) * 70])
def test_shapes_numpy_refuses_raise_as_numpy(pool, shape, zeroed):
    def outcome(make):
        try:
            array = make(shape, np.uint8)
        except Exception as error:
            return type(error), str(error)
        return array.shape, array.dtype

    helper = _backend.output_zeros if zeroed else _backend.output_empty
    assert outcome(helper) == outcome(np.zeros if zeroed else np.empty)


@pytest.mark.parametrize("fast", [False, True])
def test_too_many_shots_raise_as_without_the_extension(pool, fast):
    from sdim.dem import DetectorErrorModel
    dem = DetectorErrorModel.from_circuit(_circuit(3))

    def outcomes():
        out = []
        for draw in (lambda: dem.sample(2 ** 63, seed=1, fast=fast),
                     lambda: dem.compile_sampler(1, fast=fast).sample(2 ** 63)):
            with pytest.raises(Exception) as error:
                draw()
            out.append((error.type, str(error.value)))
        return out

    native = outcomes()
    with _backend._without_native():
        assert outcomes() == native
    assert native[0][0] is ValueError


def test_dtypes_from_many_threads(pool):
    """More dtypes than the native dtype cache holds, from four threads: every array has its size."""
    dtypes = [np.dtype(c) for c in ("u1", "u2", "u4", "u8", "i1", "i2", "i4", "i8", "f2", "f4", "f8", "c8", "c16",
                                    "?", ">i4", "<u2", ">f8", ">u8", "<i2", ">c8", "b", "H")]
    errors = []
    start = threading.Barrier(4)

    def work(k):
        rng = random.Random(k)
        start.wait()
        for _ in range(200):
            dtype = rng.choice(dtypes)
            n = MIN // dtype.itemsize + rng.randrange(1, 5000)
            array = _backend.output_empty((n,), dtype)
            if array.dtype != dtype or array.nbytes != n * dtype.itemsize or not array.flags.c_contiguous:
                errors.append((k, dtype, n))
            array.view(np.uint8)[:] = 1   # the whole buffer is there to write
            if array.view(np.uint8)[-1] != 1:
                errors.append((k, dtype, n, "last byte"))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


_CONFIGURE_FREES = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from sdim import _backend
native = _backend._native()
holder = [_backend.output_empty(1 << 20, np.uint8)]

class Cap:
    def __index__(self):
        holder.clear()   # the array's buffer goes back to the pool while the cap is read
        return 1 << 29

assert native._output_pool_configure(cap=Cap())[1] == 512 << 20
holder = [_backend.output_empty(1 << 20, np.uint8)]
assert native._output_pool_configure(mode="on", cap=Cap())[0] == "on"
print("done")
"""


def test_configure_reads_its_arguments_outside_the_lock(pool):
    import sdim
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    environ = {k: v for k, v in os.environ.items() if k != "SDIM_OUTPUT_POOL"}
    # Run apart, with a timeout: a lock held across the Python call would hang the process.
    run = subprocess.run([sys.executable, "-P", "-c", _CONFIGURE_FREES, package_root], env=environ,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.split() == ["done"], run.stderr

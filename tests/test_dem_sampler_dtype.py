"""Tests for the `dtype` argument of `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler`.

The sampler writes residues mod q into arrays of the given integer dtype. For a fixed seed every dtype must
return the values that the default int64 returns, also at the largest q each dtype holds, where the sums the
sampler forms before it reduces mod q do not fit the dtype. dtype="auto" picks the narrowest of uint8, uint16 and
uint32 that holds q - 1. Every other dtype is refused with a ValueError. The tests at q = 65537, 1000003 and
2147483629 compare the narrow dtypes with int64 for fixed seeds, which needs no enumeration over Z_q.
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest
import sympy

import sdim
import sdim.dem as dem_module
from sdim.dem import CompiledDemSampler, DetectorErrorModel, ErrorMechanism
from sdim.tableau.tableau_optimized import JIT_ENABLED
from tests.test_dem_sampler_compiled import _DIGESTS, _SEEDS, _SHOTS, _SPLIT, _calls, _reference_models

_INTEGER_DTYPES = [np.dtype(t) for t in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64,
                                         np.uint64)]


def _holds(dtype, d):
    return np.iinfo(dtype).max >= d - 1


def _digest(dem, dtype):
    """`tests.test_dem_sampler_compiled._digest`, with the samples drawn in the given dtype."""
    h = hashlib.sha256()
    for shots in _SHOTS:
        for seed in _SEEDS:
            det, obs = dem.sample(shots, seed=seed, dtype=dtype)
            assert det.dtype == dtype and obs.dtype == dtype
            h.update(det.astype("<i8").tobytes())
            h.update(obs.astype("<i8").tobytes())
    return h.hexdigest()[:16]


def _overflowing_model(d):
    """
    A model whose sums leave every narrow dtype before the sampler reduces them mod q.

    Four mechanisms fire in every shot and two more in about half of them, each adding uniformly random
    multiples of generators with coefficients near q - 1 to the same targets. A detector thus collects up
    to seven terms below q per shot, and their sum is q or more in most shots: at q = 256 it would wrap
    around in uint8 if the sampler added in the array's dtype. The mechanisms take both kinds of bins (a
    probability below its bin's maximum is thinned).
    """
    top = d - 1
    mechs = [
        ErrorMechanism(1.0, [{0: 1, 1: top, 3: top - 1}], "a"),
        ErrorMechanism(1.0, [{0: top, 2: 1}, {1: top, 3: 1}], "b"),
        ErrorMechanism(1.0, [{0: top - 2, 1: 1, 2: top}], "c"),
        ErrorMechanism(1.0, [{0: top, 1: top, 2: top, 3: top}], "d"),
        ErrorMechanism(0.5, [{0: top, 3: top}, {1: 2 % d, 2: top}], "e"),
        ErrorMechanism(0.45, [{0: top // 2 + 1, 2: top}], "f"),
    ]
    return DetectorErrorModel(d, 3, 1, mechs)


# The largest dimension each dtype holds, and one below it, which takes the other arithmetic path of the
# sampler (Montgomery products for odd q, % for even q).
_WIDEST = [(np.int8, 128), (np.int8, 127), (np.uint8, 256), (np.uint8, 255), (np.int16, 32768), (np.int16, 32767),
           (np.uint16, 65536), (np.uint16, 65535), (np.int32, 2 ** 31 - 1), (np.int32, 2 ** 31 - 2),
           (np.uint32, 2 ** 31 - 1), (np.uint32, 2 ** 31 - 2), (np.uint64, 2 ** 31 - 1), (np.int64, 2 ** 31 - 2)]


# --------------------------------------------------------------------------
# Every accepted dtype gives the int64 values


@pytest.mark.parametrize("name", sorted(_DIGESTS))
def test_every_dtype_returns_the_frozen_int64_samples(name):
    dem = _reference_models()[name]
    for dtype in _INTEGER_DTYPES:
        if _holds(dtype, dem.dimension):
            assert _digest(dem, dtype) == _DIGESTS[name], dtype


@pytest.mark.parametrize("name", sorted(_DIGESTS))
def test_compiled_calls_in_any_dtype_continue_the_int64_stream(name):
    dem = _reference_models()[name]
    for seed in (0, 2 ** 64 + 3):
        det, obs = dem.sample(sum(_SPLIT), seed=seed)
        for dtype in _INTEGER_DTYPES:
            if not _holds(dtype, dem.dimension):
                continue
            sampler = dem.compile_sampler(seed, dtype=dtype)
            assert sampler.dtype == dtype
            # Calls of 1, 255, 3, 700, ... shots end inside blocks, so the kept rows must have the dtype too.
            got = _calls(sampler, _SPLIT)
            assert got[0].dtype == dtype and got[1].dtype == dtype
            np.testing.assert_array_equal(got[0], det)
            np.testing.assert_array_equal(got[1], obs)


@pytest.mark.parametrize("dtype, d", _WIDEST, ids=[f"{np.dtype(t).name}-{d}" for t, d in _WIDEST])
def test_largest_dimension_of_each_dtype(dtype, d):
    dem = _overflowing_model(d)
    shots, seed = 3000, 17
    det, obs = dem.sample(shots, seed=seed)
    # Detector 0 is uniform on Z_q, so residues close to q - 1 come out.
    assert det[:, 0].max() > 0.99 * (d - 1)
    # Adding one term to a detector gives q or more in about half the cases, so the values below are only
    # right if the sampler adds wider than the dtype.
    got = dem.sample(shots, seed=seed, dtype=dtype)
    assert got[0].dtype == dtype and got[1].dtype == dtype
    np.testing.assert_array_equal(got[0], det)
    np.testing.assert_array_equal(got[1], obs)
    sampler = CompiledDemSampler(dem, seed, dtype)
    got = _calls(sampler, (1, 300, 255, 2, 1000, 1442))
    np.testing.assert_array_equal(got[0], det)
    np.testing.assert_array_equal(got[1], obs)


@pytest.mark.parametrize("threads", [2, 3, 16])
def test_narrow_dtype_does_not_depend_on_thread_count(monkeypatch, threads):
    dem = _reference_models()["d5_many_bins"]
    sizes = (1, 2000, 300, 5 * 256, 4000)
    expected = _calls(dem.compile_sampler(3), sizes)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", -1.0)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    for dtype in (np.uint8, np.int16):
        got = _calls(dem.compile_sampler(3, dtype=dtype), sizes)
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])
        got = dem.sample(sum(sizes), seed=3, dtype=dtype)
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])


def test_dtype_spellings_and_default():
    dem = _reference_models()["d3"]
    det, obs = dem.sample(600, seed=8)
    assert det.dtype == np.int64 and obs.dtype == np.int64
    assert dem.compile_sampler(8).dtype == np.dtype(np.int64)
    for spelling, dtype in [(np.uint8, np.uint8), ("uint8", np.uint8), ("u1", np.uint8), (np.dtype("B"), np.uint8),
                            ("=i2", np.int16), (int, np.dtype(int)), (np.intc, np.intc), ("int64", np.int64)]:
        got = dem.sample(600, seed=8, dtype=spelling)
        assert got[0].dtype == np.dtype(dtype) and got[1].dtype == np.dtype(dtype), spelling
        np.testing.assert_array_equal(got[0], det)
        sampler = dem.compile_sampler(8, dtype=spelling)
        assert sampler.dtype == np.dtype(dtype) and isinstance(sampler.dtype, np.dtype)
        np.testing.assert_array_equal(sampler.sample(600)[1], obs)


def test_zero_shots_and_models_without_mechanisms_keep_the_dtype():
    dem = _reference_models()["d3"]
    for dtype in (np.uint8, np.int32):
        det, obs = dem.sample(0, seed=1, dtype=dtype)
        assert det.shape == (0, 3) and det.dtype == dtype and obs.dtype == dtype
        det, obs = dem.compile_sampler(1, dtype=dtype).sample(0)
        assert det.shape == (0, 3) and det.dtype == dtype and obs.dtype == dtype
        det, obs = DetectorErrorModel(3, 2, 1).compile_sampler(1, dtype=dtype).sample(5)
        assert det.shape == (5, 2) and det.dtype == dtype and not det.any() and not obs.any()


# --------------------------------------------------------------------------
# dtype="auto" and large dimensions

_LARGE_Q = (65537, 1000003, 2147483629)


@pytest.mark.parametrize("d, dtype", [(1, np.uint8), (2, np.uint8), (3, np.uint8), (251, np.uint8), (256, np.uint8),
                                      (257, np.uint16), (65521, np.uint16), (65536, np.uint16), (65537, np.uint32),
                                      (1000003, np.uint32), (2147483629, np.uint32), (2 ** 31 - 1, np.uint32)])
def test_auto_picks_the_narrowest_unsigned_dtype(d, dtype):
    assert dem_module._sample_dtype("auto", d) == np.dtype(dtype)
    dem = DetectorErrorModel(d, 2, 1)
    assert dem.compile_sampler(1, dtype="auto").dtype == np.dtype(dtype)
    assert dem.sample(3, dtype="auto")[0].dtype == np.dtype(dtype)


def test_auto_rule_for_primes_across_the_range():
    """For random primes of every size below 2**31, "auto" holds q - 1 and the next narrower dtype does not."""
    rng = np.random.default_rng(5)
    widths = [np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32)]
    for bits in range(2, 32):
        for _ in range(4):
            d = sympy.prevprime(int(rng.integers(2 ** (bits - 1), 2 ** bits)) + 1)
            dt = dem_module._sample_dtype("auto", d)
            assert np.iinfo(dt).max >= d - 1
            i = widths.index(dt)
            assert i == 0 or np.iinfo(widths[i - 1]).max < d - 1, d


def test_auto_outside_the_sampler_range():
    # Only models without mechanisms get this far: their rows are 0.
    assert dem_module._sample_dtype("auto", 0) == np.uint8
    assert dem_module._sample_dtype("auto", 2 ** 31) == np.uint32
    assert dem_module._sample_dtype("auto", 2 ** 32 + 1) == np.int64
    det, obs = DetectorErrorModel(2 ** 40, 2, 1).sample(4, dtype="auto")
    assert det.dtype == np.int64 and not det.any() and not obs.any()


@pytest.mark.parametrize("d", [None, float("nan"), float("inf"), "x", 3 + 0j, [3]])
def test_dimensions_that_int_rejects_give_zeros_without_mechanisms(d):
    """As before the dtype argument, a model without mechanisms returns zeros whatever its dimension."""
    for dtype, expected in [(np.int64, np.int64), (np.uint8, np.uint8), (np.int32, np.int32), ("auto", np.int64)]:
        kwargs = {} if dtype is np.int64 else {"dtype": dtype}
        det, obs = DetectorErrorModel(d, 2, 1).sample(3, **kwargs)
        assert det.shape == (3, 2) and obs.shape == (3, 1) and not det.any() and not obs.any()
        assert det.dtype == expected and obs.dtype == expected
        sampler = DetectorErrorModel(d, 2, 1).compile_sampler(1, **kwargs)
        det, obs = sampler.sample(3)
        assert sampler.dtype == expected and det.dtype == expected and det.shape == (3, 2) and not det.any()
    # The dtype is still checked.
    with pytest.raises(ValueError, match="integer dtype"):
        DetectorErrorModel(d, 2, 1).sample(3, dtype=float)


@pytest.mark.parametrize("d", _LARGE_Q)
def test_large_dimensions_give_the_int64_values_in_every_dtype(d):
    dem = _overflowing_model(d)
    det, obs = dem.sample(3000, seed=21)
    assert det[:, 0].max() > 0.99 * (d - 1)
    for dtype in ["auto"] + [t for t in _INTEGER_DTYPES if _holds(t, d)]:
        got = dem.sample(3000, seed=21, dtype=dtype)
        np.testing.assert_array_equal(got[0], det)
        np.testing.assert_array_equal(got[1], obs)
        sampler = dem.compile_sampler(21, dtype=dtype)
        got = _calls(sampler, (1, 300, 255, 2, 1000, 1442))
        assert got[0].dtype == sampler.dtype and got[1].dtype == sampler.dtype
        np.testing.assert_array_equal(got[0], det)
        np.testing.assert_array_equal(got[1], obs)
    assert dem.compile_sampler(0, dtype="auto").dtype == np.uint32
    for dtype in (np.int8, np.uint8, np.int16, np.uint16):
        with pytest.raises(ValueError, match=f"cannot hold the residues mod {d}"):
            dem.compile_sampler(1, dtype=dtype)


@pytest.mark.parametrize("d", _LARGE_Q)
def test_large_dimensions_from_a_circuit(d):
    """A DEM built from a circuit at large q, sampled with "auto" and with int64."""
    circuit = sdim.Circuit(3, d)
    circuit.add_gate("N1", [0, 1], noise_channel="d", prob=0.2)
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gate("CNOT_INV", 1, 2)
    circuit.add_gate("N2", 1, 2, prob=0.1)
    circuit.add_gate("M", [2, 0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-3]")
    circuit.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(circuit)
    det, obs = dem.sample(2000, seed=3)
    got = _calls(dem.compile_sampler(3, dtype="auto"), (999, 1001))
    assert got[0].dtype == np.uint32
    np.testing.assert_array_equal(got[0], det)
    np.testing.assert_array_equal(got[1], obs)
    assert det.any() and obs.any()


# --------------------------------------------------------------------------
# Refusals


def _refusals(dem, dtype):
    """The ValueError messages of sample, compile_sampler and CompiledDemSampler for one dtype."""
    messages = []
    for call in (lambda: dem.sample(10, seed=1, dtype=dtype), lambda: dem.compile_sampler(1, dtype=dtype),
                 lambda: CompiledDemSampler(dem, 1, dtype)):
        with pytest.raises(ValueError) as error:
            call()
        messages.append(str(error.value))
    assert len(set(messages)) == 1, messages
    return messages[0]


@pytest.mark.parametrize("dtype", [float, np.float32, np.float64, np.float16, bool, np.bool_, object, complex,
                                   np.complex64, str, "U3", "S2", "M8[s]", "m8[s]", [("a", np.int64)],
                                   np.dtype((np.int64, (2,))), None, "not a dtype", "Auto", "AUTO", 3])
def test_non_integer_dtypes_are_refused(dtype):
    for dem in (_reference_models()["d3"], DetectorErrorModel(3, 2, 1)):
        assert "integer dtype" in _refusals(dem, dtype)


def test_non_native_byte_order_is_refused():
    other = ">" if sys.byteorder == "little" else "<"
    for code in ("i2", "u4", "i8"):
        assert "byte order" in _refusals(_reference_models()["d3"], other + code)


@pytest.mark.parametrize("dtype, d", [(np.int8, 129), (np.uint8, 257), (np.int16, 32769), (np.uint16, 65537),
                                      (np.int8, 1000003), (np.uint16, 2 ** 31 - 1)])
def test_dtypes_too_narrow_for_the_dimension_are_refused(dtype, d):
    message = _refusals(_overflowing_model(d), dtype)
    assert f"cannot hold the residues mod {d}" in message
    # The same holds for a model without mechanisms, whose rows are all 0.
    assert _refusals(DetectorErrorModel(d, 2, 1), dtype) == message
    # The largest dimension the dtype holds is accepted.
    widest = int(np.iinfo(dtype).max) + 1
    assert _overflowing_model(widest).sample(3, seed=1, dtype=dtype)[0].dtype == dtype


def test_dimension_outside_the_sampler_range():
    # Without mechanisms the rows are 0 in any integer dtype, as with the default.
    for d in (0, 2 ** 31, 2 ** 70):
        for dtype in (np.uint8, np.int64):
            det, obs = DetectorErrorModel(d, 2, 1).sample(4, dtype=dtype)
            assert det.dtype == dtype and det.shape == (4, 2) and not det.any() and not obs.any()
    # With a mechanism the dimension check speaks, whatever the dtype.
    dem = DetectorErrorModel(2 ** 31, 1, 0, [ErrorMechanism(0.1, [{0: 1}], "x")])
    for dtype in (np.uint8, np.int64):
        with pytest.raises(ValueError, match="dimension between 1 and 2\\*\\*31 - 1"):
            dem.sample(10, seed=1, dtype=dtype)
        with pytest.raises(ValueError, match="dimension between 1 and 2\\*\\*31 - 1"):
            dem.compile_sampler(1, dtype=dtype)


# --------------------------------------------------------------------------
# Without numba's JIT


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_narrow_dtypes_without_the_jit(tmp_path):
    """With NUMBA_DISABLE_JIT=1 the kernel adds NumPy scalars, and must still match the compiled int64 values."""
    out = tmp_path / "samples.npz"
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))]
                                        + [p for p in [env.get("PYTHONPATH")] if p])
    script = ("import sys, warnings\n"
              "import numpy as np\n"
              "import sdim.dem as m\n"
              "assert not hasattr(m._sample_chunks, 'nopython_signatures'), 'the JIT is on'\n"
              "warnings.simplefilter('error')\n"
              "out = {}\n"
              "for d, dtype in [(256, 'uint8'), (255, 'uint8'), (128, 'int8'), (2**31 - 1, 'uint32'),\n"
              "                 (2**31 - 1, 'uint64'), (2**31 - 2, 'int32')]:\n"
              "    dem = m.DetectorErrorModel(d, 3, 1, [m.ErrorMechanism(1.0, [{0: 1, 1: d - 1}], 'a'),\n"
              "        m.ErrorMechanism(1.0, [{0: d - 1, 2: 1}, {1: d - 1, 3: d - 2}], 'b'),\n"
              "        m.ErrorMechanism(0.5, [{0: d - 1, 3: d - 1}], 'c')])\n"
              "    s = dem.compile_sampler(5, dtype=dtype)\n"
              "    parts = [s.sample(n) for n in (3, 300, 9)]\n"
              "    out[f'{d}_{dtype}_det'] = np.concatenate([p[0] for p in parts])\n"
              "    out[f'{d}_{dtype}_obs'] = np.concatenate([p[1] for p in parts])\n"
              "np.savez(sys.argv[1], **out)\n")
    result = subprocess.run([sys.executable, "-c", script, str(out)], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    with np.load(out) as uncompiled:
        assert len(uncompiled.files) == 12
        for key in uncompiled.files:
            d, dtype, part = key.split("_")
            d = int(d)
            dem = DetectorErrorModel(d, 3, 1, [ErrorMechanism(1.0, [{0: 1, 1: d - 1}], "a"),
                                               ErrorMechanism(1.0, [{0: d - 1, 2: 1}, {1: d - 1, 3: d - 2}], "b"),
                                               ErrorMechanism(0.5, [{0: d - 1, 3: d - 1}], "c")])
            det, obs = dem.sample(312, seed=5)
            assert uncompiled[key].dtype == np.dtype(dtype), key
            np.testing.assert_array_equal(uncompiled[key], det if part == "det" else obs, err_msg=key)


def test_remembered_dtypes_match_the_check(monkeypatch):
    """_sample_dtype keeps the dtype of a dtype class or str and an int d; errors are raised every time."""
    monkeypatch.setattr(dem_module, "_SAMPLE_DTYPES", {})
    dtypes = ["auto", "int32", "uint8", "float64", "int", np.int64, np.uint8, np.uint16, np.int8, int, bool,
              np.float32, np.dtype(np.uint8), None, "x"]
    for _ in range(2):
        for dtype in dtypes:
            for d in (0, 1, 2, 3, 5, 7, 255, 256, 257, 65537, 2147483629, 2 ** 32 + 1, np.int64(3), 3.0):
                try:
                    expected = ("ok", dem_module._check_sample_dtype(dtype, d))
                except ValueError as error:
                    expected = ("error", str(error))
                try:
                    got = ("ok", dem_module._sample_dtype(dtype, d))
                except ValueError as error:
                    got = ("error", str(error))
                assert got == expected, (dtype, d)
    assert dem_module._SAMPLE_DTYPES
    assert all(type(k[1]) is int for k in dem_module._SAMPLE_DTYPES)

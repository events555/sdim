"""
Tests of the fast walk of the DEM sampler (`sdim.dem_fast`, `compile_sampler(..., fast=True)`).

The walk has its own random stream, so these tests check its law, not its rows against the
default walk's.  They check the law against the exact law of small models (tests/_law.py) at
q = 2, 3, 5 and 7 and against the default walk's law, and the logarithm against `decimal`.  They
check that the rows do not depend on how the shots are split, on the dtype, on the output form or
on the number of threads, and that the kernels give the same rows with and without the JIT.  They
run the same code at large q with checks that enumerate nothing, and check the refusals.
"""

import itertools
import os
import subprocess
import sys
from decimal import Decimal, localcontext

import numba
import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
import sdim.dem_fast as fast_module
from sdim.tableau.tableau_optimized import JIT_ENABLED

from . import _law as law
from tests._streams import dem_chain_only, dem_default_only

LARGE_PRIMES = [65537, 1000003, 2147483629]
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# The logarithm


def test_log_table_is_the_correctly_rounded_logarithms_of_the_centres():
    with localcontext() as ctx:
        ctx.prec = 40
        expected = [float((Decimal(513 + 2 * i) / Decimal(512)).ln()) for i in range(256)]
        assert fast_module._LN_C.tolist() == expected
        assert fast_module._LN2 == float(Decimal(2).ln())
    assert fast_module._INV_C.tolist() == [float(Decimal(1) / Decimal((513 + 2 * i) << 54)) for i in range(256)]


@numba.njit
def _logs(rs):
    out = np.empty(rs.shape[0])
    for i in range(rs.shape[0]):
        out[i] = fast_module._log_unit(rs[i])
    return out


def _log_inputs():
    rng = np.random.default_rng(7)
    rs = rng.integers(0, 2 ** 64, 20000, dtype=np.uint64, endpoint=False)
    edges = [(1 << k) + delta for k in range(64) for delta in (-2, -1, 0, 1, 2) if 0 <= (1 << k) + delta < 2 ** 64]
    edges += [2 ** 64 - 1 - (k << 10) for k in range(256)]
    return np.concatenate([rs, rs >> np.uint64(20), rs >> np.uint64(45), np.array(edges, dtype=np.uint64)])


def test_log_unit_is_within_its_bound_of_the_exact_logarithm():
    rs = _log_inputs()
    got = _logs(rs)
    with localcontext() as ctx:
        ctx.prec = 40
        for r, value in zip(rs.tolist(), got.tolist()):
            n = (r >> 10) | 1
            exact = (Decimal(n) / Decimal(2 ** 54)).ln()
            assert abs(Decimal(value) - exact) <= Decimal(4e-16) * max(abs(exact), Decimal(1)), r


def test_log_unit_without_the_jit_gives_the_same_floats():
    rs = _log_inputs()[::7]
    compiled = _logs(rs)
    log_unit = getattr(fast_module._log_unit, "py_func", fast_module._log_unit)
    with np.errstate(over="ignore"):
        plain = np.array([log_unit(r) for r in rs])
    assert compiled.tobytes() == plain.tobytes()


def test_log_keep_is_correctly_rounded_and_continuous_at_the_series():
    with localcontext() as ctx:
        ctx.prec = 60
        for p in [0.5, 1e-3, 0.0010005003335835335, 1 - 2 ** -53, 1e-20, 1e-25, 9.99e-26, 1e-300, 5e-324]:
            got = fast_module._log_keep(p)
            exact = (1 - Decimal(p)).ln() if p >= 1e-30 else -Decimal(p) - Decimal(p) ** 2 / 2
            assert got == float(exact)


# --------------------------------------------------------------------------
# Small models: the exact law


def _small_models(q):
    """Small models of every mechanism kind the walk has at dimension q."""
    nd = 3
    models = []
    m = [ErrorMechanism(0.3, [{0: 1, 1: 1}]),
         ErrorMechanism(0.2, [{1: 1}, {2: 1, 3: 1}]),
         ErrorMechanism(0.15, [{0: 1}, {2: q - 1}, {1: 1, 3: 1}]),
         ErrorMechanism(1.0, [{2: 1}]),                      # fires every shot
         ErrorMechanism(0.0, [{0: 1}]),                      # never fires
         ErrorMechanism(0.4, [{}, {1: 1}]),                  # an empty generator
         ErrorMechanism(0.25, [{0: 0}])]                     # no entry that changes a shot
    models.append(DetectorErrorModel(q, nd, 1, m))
    table = PauliTable(2, [[1, 0], [0, 1], [1, 1]], [0.1, 0.05, 0.05])
    m2 = [ErrorMechanism(table.probability, [{0: 1}, {1: 1, 3: 1}], table=table),
          ErrorMechanism(0.1, [{2: 1}]),
          ErrorMechanism(0.35, [{0: 1}, {2: 1}])]
    models.append(DetectorErrorModel(q, nd, 1, m2))
    if q > 2:
        t3 = PauliTable(4, [[1, 0, q - 1, 1], [0, 1, 1, 0], [2, 2, 0, 0]], [0.2, 0.1, 0.05])
        m3 = [ErrorMechanism(t3.probability, [{0: 1}, {1: 2}, {2: 1}, {3: 1}], table=t3),
              ErrorMechanism(0.5, [{0: 2, 1: 1}])]
        models.append(DetectorErrorModel(q, nd, 1, m3))
    return models


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_law_is_the_exact_law(q):
    for k, dem in enumerate(_small_models(q)):
        expected = law.dem_law(dem)
        det, obs = dem.sample(200_000, seed=100 + k, dtype="auto", fast=True)
        result = law.chi_square_test(det, obs, expected)
        assert result.passed, (q, k, result)


@dem_chain_only
@pytest.mark.parametrize("q", [2, 3])
def test_fast_gives_the_default_rows(q):
    for k, dem in enumerate(_small_models(q)):
        expected = law.dem_law(dem)
        a = dem.sample(100_000, seed=7 + k, fast=True)
        b = dem.sample(100_000, seed=7 + k)
        assert law.chi_square_test(*a, expected).passed
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        c = dem.compile_sampler(7 + k, fast=True).sample(100_000)
        assert np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])


@dem_default_only
@pytest.mark.parametrize("q", [2, 3])
def test_law_is_the_default_walks_law(q):
    for k, dem in enumerate(_small_models(q)):
        expected = law.dem_law(dem)
        a = dem.sample(100_000, seed=7 + k, fast=True)
        b = dem.sample(100_000, seed=7 + k)
        # The same law, two different streams.
        assert law.chi_square_test(*a, expected).passed
        assert law.chi_square_test(*b, expected).passed
        assert not np.array_equal(a[0], b[0])


def test_a_probability_above_1_is_1():
    for q in (2, 3):
        mechs = [ErrorMechanism(0.3, [{0: 1}]), ErrorMechanism(1.0, [{1: 1}, {0: 1}])]
        above = [ErrorMechanism(0.3, [{0: 1}]), ErrorMechanism(7.5, [{1: 1}, {0: 1}])]
        a = DetectorErrorModel(q, 2, 0, mechs).sample(1000, seed=3, fast=True)
        b = DetectorErrorModel(q, 2, 0, above).sample(1000, seed=3, fast=True)
        assert np.array_equal(a[0], b[0])


@dem_default_only
def test_law_with_many_bins_and_thinning():
    """Mechanisms of many probabilities share bins (within 9/8), so most candidates are thinned."""
    rng = np.random.default_rng(3)
    mechs = [ErrorMechanism(float(p), [{int(t): 1}]) for p, t in zip(rng.uniform(0.001, 0.3, 40),
                                                                       rng.integers(0, 4, 40))]
    dem = DetectorErrorModel(2, 4, 0, mechs)
    det, obs = dem.sample(200_000, seed=1, fast=True)
    assert law.chi_square_test(det, obs, law.dem_law(dem)).passed


@dem_chain_only
@pytest.mark.parametrize("q", [2, 3])
def test_law_with_many_bins_and_thinning_on_the_chain(q):
    """
    Mechanisms of one and two generators with as many probabilities, each below 1/64 (p' of a
    group of one), all go to binned chains (within 9/8 of their chain's largest), so every record
    but the largest of each chain has a threshold, and most candidates are thinned or kept by a draw.
    """
    rng = np.random.default_rng(3)
    mechs = [ErrorMechanism(float(p), [{int(t): 1}]) for p, t in zip(rng.uniform(0.002, 0.022, 160),
                                                                       rng.integers(0, 4, 160))]
    mechs += [ErrorMechanism(float(p), [{int(a): 1}, {int(b): q - 1}])
              for p, a, b in zip(rng.uniform(0.002, 0.017, 60), rng.integers(0, 4, 60), rng.integers(0, 4, 60))]
    dem = DetectorErrorModel(q, 4, 0, mechs)
    from sdim.dem_chain import FULL, ChainWalk
    plan = ChainWalk.of_model(dem).plan
    assert plan.ch_binned.all()
    assert (np.asarray(plan.rec_thr) < FULL).mean() > 0.7
    det, obs = dem.sample(200_000, seed=1, fast=True)
    assert law.chi_square_test(det, obs, law.dem_law(dem)).passed


@dem_default_only
def test_more_than_64_generators_at_q_2():
    """Each detector of a mechanism of r > 64 generators (one detector each) is 1 with probability p / 2."""
    r = 70
    p = 0.4
    dem = DetectorErrorModel(2, r, 0, [ErrorMechanism(p, [{g: 1} for g in range(r)])])
    sampler = dem.compile_sampler(5, fast=True)
    assert sampler._fast.gshift == 16 and sampler._fast.ent.dtype == np.int64
    det, _ = sampler.sample(40_000)
    fired = det.any(axis=1)
    # A firing changes at least one detector.
    rate = fired.mean()
    assert abs(rate - p) < 5 * np.sqrt(p * (1 - p) / len(det))
    marginal = det.mean(axis=0)
    assert np.all(np.abs(marginal - p / 2) < 5 * np.sqrt(p / 2 * (1 - p / 2) / len(det)))
    packed, _ = dem.compile_sampler(5, fast=True).sample(40_000, bit_packed=True)
    assert np.array_equal(packed, np.packbits(det, axis=1, bitorder="little"))


@dem_chain_only
def test_more_than_64_generators_at_q_2_on_the_chain():
    """Each detector of a mechanism of r > 64 generators (one detector each) is 1 with probability p / 2."""
    r = 70
    p = 0.4
    dem = DetectorErrorModel(2, r, 0, [ErrorMechanism(p, [{g: 1} for g in range(r)])])
    sampler = dem.compile_sampler(5, fast=True)
    det, _ = sampler.sample(40_000)
    fired = det.any(axis=1)
    # A firing changes at least one detector.
    rate = fired.mean()
    assert abs(rate - p) < 5 * np.sqrt(p * (1 - p) / len(det))
    marginal = det.mean(axis=0)
    assert np.all(np.abs(marginal - p / 2) < 5 * np.sqrt(p / 2 * (1 - p / 2) / len(det)))
    packed, _ = dem.compile_sampler(5, fast=True).sample(40_000, bit_packed=True)
    assert np.array_equal(packed, np.packbits(det, axis=1, bitorder="little"))


# --------------------------------------------------------------------------
# Rows: splits, dtypes, forms, threads


def _surface_like(q, seed=0, n_det=300, n_mech=3000):
    rng = np.random.default_rng(seed)
    mechs = []
    for _ in range(n_mech):
        rank = int(rng.integers(1, 5))
        gens = []
        for _ in range(rank):
            targets = rng.choice(n_det + 2, size=int(rng.integers(1, 4)), replace=False)
            gens.append({int(t): int(rng.integers(1, q)) for t in targets})
        mechs.append(ErrorMechanism(float(rng.choice([1e-3, 2e-3, 5e-4, 0.0013])), gens))
    return DetectorErrorModel(q, n_det, 2, mechs)


@pytest.mark.parametrize("q", [2, 3, 1000003])
def test_rows_do_not_depend_on_how_the_shots_are_split(q):
    dem = _surface_like(q)
    det, obs = dem.compile_sampler(9, dtype="auto", fast=True).sample(1500)
    sampler = dem.compile_sampler(9, dtype="auto", fast=True)
    parts = [sampler.sample(n) for n in (1, 255, 256, 3, 700, 285)]
    assert np.array_equal(det, np.concatenate([part[0] for part in parts]))
    assert np.array_equal(obs, np.concatenate([part[1] for part in parts]))
    chunks = list(dem.compile_sampler(9, dtype="auto", fast=True).iter_sample(1500, chunk_size=333))
    assert np.array_equal(det, np.concatenate([chunk[0] for chunk in chunks]))
    assert np.array_equal(det, dem.sample(1500, seed=9, dtype="auto", fast=True)[0])


@pytest.mark.parametrize("q", [2, 3, 1000003])
def test_every_dtype_gives_the_same_values(q):
    dem = _surface_like(q, seed=1)
    reference = dem.sample(700, seed=4, fast=True)
    dtypes = [np.int32, np.uint32, "auto", np.int64] + ([np.uint8, np.int16] if q < 128 else [])
    for dtype in dtypes:
        det, obs = dem.sample(700, seed=4, dtype=dtype, fast=True)
        assert np.array_equal(det, reference[0]) and np.array_equal(obs, reference[1])


def test_bit_packed_rows_are_the_dense_rows_packed():
    dem = _surface_like(2, seed=2)
    det, obs = dem.sample(1000, seed=8, dtype=np.uint8, fast=True)
    pdet, pobs = dem.sample(1000, seed=8, bit_packed=True, fast=True)
    assert np.array_equal(pdet, np.packbits(det, axis=1, bitorder="little"))
    assert np.array_equal(pobs, np.packbits(obs, axis=1, bitorder="little"))
    # Mixed calls continue one stream, as for the default walk.
    sampler = dem.compile_sampler(8, dtype=np.uint8, fast=True)
    a = sampler.sample(300, bit_packed=True)
    b = sampler.sample(700)
    assert np.array_equal(np.unpackbits(a[0], axis=1, count=300, bitorder="little")[:, :300], det[:300, :300])
    assert np.array_equal(b[0], det[300:])


@pytest.mark.parametrize("width", [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 300])
def test_row_widths(width):
    """Rows of every width, above and below a word and a group of 8, copy and spread right."""
    mechs = [ErrorMechanism(0.3, [{t: 1}]) for t in range(width + 1)]
    dem = DetectorErrorModel(2, width, 1, mechs)
    det, obs = dem.sample(600, seed=width, dtype=np.uint8, fast=True)
    det64, obs64 = dem.sample(600, seed=width, dtype=np.int64, fast=True)
    pdet, pobs = dem.sample(600, seed=width, bit_packed=True, fast=True)
    assert np.array_equal(det, det64) and np.array_equal(obs, obs64)
    assert np.array_equal(pdet, np.packbits(det, axis=1, bitorder="little"))
    assert np.array_equal(pobs, np.packbits(obs, axis=1, bitorder="little"))
    assert abs(det.mean() - 0.15) < 0.03


@dem_chain_only
@pytest.mark.parametrize("width", [9, 33, 65, 97])
def test_dense_vector_tail_stays_in_the_output(width):
    mechs = [ErrorMechanism(0.3, [{t: 1}]) for t in range(width + 1)]
    dem = DetectorErrorModel(2, width, 1, mechs)
    sampler = dem.compile_sampler(seed=width, dtype="auto")
    for shots in (1, 7, 255, 257):
        det = np.full((shots + 2, width), 17, dtype=np.uint8)
        obs = np.full((shots + 2, 1), 17, dtype=np.uint8)
        sampler.sample_into(det[1:-1], obs[1:-1])
        for rows in (det, obs):
            assert np.all(rows[[0, -1]] == 17)
            assert np.all(rows[1:-1] < 2)


@dem_chain_only
def test_streaming_half_vector_rows_keep_bits_and_odd_tail():
    from sdim import _backend

    if _backend.native_isa() not in ("avx2", "avx512"):
        pytest.skip("requires native vector stores")
    width = 80
    shots = ((1 << 25) // width + 3) | 1  # Cross the streaming threshold and end on an unpaired row.
    mechs = [ErrorMechanism(0.13, [{i: 1, width: 1}]) for i in (0, 15, 16, 31, 32, 63, 64, 79)]
    dem = DetectorErrorModel(2, width, 1, mechs)
    buf = np.full(shots * width + 128, 17, dtype=np.uint8)
    start = 64 - buf.ctypes.data % 32
    det = buf[start:start + shots * width].reshape(shots, width)
    obs = np.empty((shots, 1), dtype=np.uint8)
    sampler = dem.compile_sampler(seed=37, dtype="auto")
    sampler._chain().draw(sampler._stream, 0, det, obs, False, warm=True)
    packed = dem.compile_sampler(seed=37, dtype="auto").sample(shots, bit_packed=True)
    assert (buf[:start] == 17).all() and (buf[start + det.size:] == 17).all()
    for values, reference in zip((det, obs), packed):
        assert values.max() <= 1
        np.testing.assert_array_equal(np.packbits(values, axis=1, bitorder="little"), reference)


@pytest.mark.parametrize("q", [2, 5])
def test_rows_do_not_depend_on_the_number_of_threads(q, monkeypatch):
    import sdim.dem as dem_module
    dem = _surface_like(q, seed=3, n_det=500, n_mech=20000)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    one = dem.sample(4000, seed=2, fast=True)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 4)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    four = dem.sample(4000, seed=2, fast=True)
    assert np.array_equal(one[0], four[0]) and np.array_equal(one[1], four[1])


def test_postselect():
    dem = _surface_like(2, seed=4)
    det, obs = dem.sample(2000, seed=6, fast=True)
    kept_det, kept_obs, discarded = dem.sample(2000, seed=6, postselect=[0, 5, 9], fast=True)
    keep = ~det[:, [0, 5, 9]].any(axis=1)
    assert discarded == int((~keep).sum())
    assert np.array_equal(kept_det, det[keep]) and np.array_equal(kept_obs, obs[keep])


def test_models_with_nothing_to_draw():
    for dem in (DetectorErrorModel(2, 4, 1, []), DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.0, [{0: 1}])]),
                DetectorErrorModel(1, 2, 1, [ErrorMechanism(0.5, [{0: 1}])])):
        det, obs = dem.sample(300, seed=1, fast=True)
        assert det.shape == (300, dem.num_detectors) and obs.shape == (300, dem.num_observables)
        assert not det.any() and not obs.any()
    det, obs = DetectorErrorModel(2, 4, 1, [ErrorMechanism(0.5, [{0: 1}])]).sample(0, seed=1, fast=True)
    assert det.shape == (0, 4) and obs.shape == (0, 1)


@dem_default_only
def test_refusals():
    dem = _surface_like(2, n_mech=10)
    sampler = dem.compile_sampler(1, fast=True)
    assert sampler.fast and not dem.compile_sampler(1).fast
    for call in (lambda: sampler.sample(3, return_fired=True), lambda: sampler.sample_sparse(3),
                 lambda: sampler.iter_sample(3, return_fired=True), lambda: sampler.iter_sample_sparse(3),
                 lambda: sampler.fault_count_distribution(3), lambda: sampler.sample_with_fault_count(1, 3),
                 lambda: sampler.apply_fired(None)):
        with pytest.raises(ValueError, match="fast=True"):
            call()
    with pytest.raises(ValueError, match="NaN"):
        DetectorErrorModel(2, 1, 0, [ErrorMechanism(float("nan"), [{0: 1}])]).compile_sampler(fast=True)
    with pytest.raises(ValueError, match="d = 2|dimension"):
        _surface_like(3, n_mech=5).sample(3, bit_packed=True, fast=True)


@dem_chain_only
def test_refusals_on_the_chain():
    dem = _surface_like(2, n_mech=10)
    sampler = dem.compile_sampler(1, fast=True)
    plain = dem.compile_sampler(1)
    assert sampler.fast and not plain.fast
    # A sampler with fast=True offers every call, with the rows of fast=False.
    for name, call in (("fired", lambda s: s.sample(300, return_fired=True)),
                       ("sparse", lambda s: s.sample_sparse(300)),
                       ("iter", lambda s: list(s.iter_sample(300, chunk_size=100, return_fired=True)))):
        a, b = call(sampler), call(plain)
        if name == "sparse":
            assert np.array_equal(a[0].to_dense(dem.num_detectors), b[0].to_dense(dem.num_detectors)), name
        elif name == "fired":
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[2].mechanism_index, b[2].mechanism_index)
    assert sampler.fault_count_distribution(3).probabilities.shape == (4,)
    with pytest.raises(ValueError, match="NaN"):
        DetectorErrorModel(2, 1, 0, [ErrorMechanism(float("nan"), [{0: 1}])]).compile_sampler(fast=True)
    with pytest.raises(ValueError, match="d = 2|dimension"):
        _surface_like(3, n_mech=5).sample(3, bit_packed=True, fast=True)


# --------------------------------------------------------------------------
# Large q: the same code, with checks that do not enumerate


@pytest.mark.parametrize("q", LARGE_PRIMES)
def test_large_q_single_mechanism_laws(q):
    """
    One mechanism of one generator with entries v (detector 0) and 1 (detector 1): every row has
    detector 0 = v * detector 1 mod q, a firing changes the row with probability 1 (p' = p (1 - 1/q)),
    and the values spread over [1, q).  A mechanism of two generators gives a row other than 0 in
    every firing.
    """
    v = q - 2
    p = 0.3
    dem = DetectorErrorModel(q, 4, 0, [ErrorMechanism(p, [{0: v, 1: 1}]),
                                       ErrorMechanism(0.2, [{2: 1}, {3: 5}])])
    det, _ = dem.sample(60_000, seed=12, fast=True)
    assert np.array_equal(det[:, 0], (det[:, 1] * v) % q)
    fired = det[:, 1] != 0
    expected = p * (1 - 1 / q)
    assert abs(fired.mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / len(det))
    values = det[fired, 1] / q
    assert abs(values.mean() - 0.5) < 0.02 and values.min() > 0
    two = (det[:, 2] != 0) | (det[:, 3] != 0)
    expected = 0.2 * (1 - 1 / q ** 2)
    assert abs(two.mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / len(det))


@pytest.mark.parametrize("q", LARGE_PRIMES)
def test_large_q_table_mechanism(q):
    """A table of rows (1, 0), (0, 1) and (q - 1, q - 1) on generators {0: 1} and {1: 1}: each row's own pattern."""
    table = PauliTable(2, [[1, 0], [0, 1], [q - 1, q - 1]], [0.2, 0.1, 0.05])
    dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(table.probability, [{0: 1}, {1: 1}], table=table)])
    det, _ = dem.sample(60_000, seed=3, fast=True)
    patterns = {(0, 0): 0.65, (1, 0): 0.2, (0, 1): 0.1, (q - 1, q - 1): 0.05}
    rows = [tuple(r) for r in det.tolist()]
    assert set(rows) <= set(patterns)
    for pattern, prob in patterns.items():
        rate = sum(r == pattern for r in rows) / len(rows)
        assert abs(rate - prob) < 5 * np.sqrt(prob * (1 - prob) / len(rows))


@pytest.mark.parametrize("q", LARGE_PRIMES)
def test_large_q_rows_do_not_depend_on_the_split_or_dtype(q):
    dem = _surface_like(q, seed=5)
    det, obs = dem.sample(900, seed=2, fast=True)
    sampler = dem.compile_sampler(2, dtype=np.uint32, fast=True)
    a = sampler.sample(500)
    b = sampler.sample(400)
    assert np.array_equal(det, np.concatenate([a[0], b[0]]))
    assert det.max() < q


# --------------------------------------------------------------------------
# Without the JIT


def _jit_cases():
    """Seeded fast-walk rows of models that reach every path of the walk."""
    out = {}
    for q in (2, 3, 5, 2147483629):
        for k, dem in enumerate(_small_models(q) if q < 10 else [_surface_like(q, seed=6, n_det=40, n_mech=200)]):
            out[f"q{q}_{k}_det"], out[f"q{q}_{k}_obs"] = dem.sample(600, seed=k, fast=True)
            if q == 2:
                out[f"q{q}_{k}_packed"] = dem.sample(600, seed=k, bit_packed=True, fast=True)[0]
    wide = DetectorErrorModel(2, 70, 1, [ErrorMechanism(0.4, [{g: 1} for g in range(70)] + [{70: 1}])])
    out["wide_det"], out["wide_obs"] = wide.sample(600, seed=1, fast=True)
    return out


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_without_the_jit_the_rows_are_the_same(tmp_path):
    out = tmp_path / "rows.npz"
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(_TESTS_DIR)] + [p for p in [env.get("PYTHONPATH")] if p])
    script = ("import sys, warnings\n"
              "import numpy as np\n"
              "warnings.simplefilter('error')\n"
              "from tests import test_dem_fast as t\n"
              "np.savez(sys.argv[1], **t._jit_cases())\n")
    result = subprocess.run([sys.executable, "-c", script, str(out)], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = _jit_cases()
    with np.load(out) as plain:
        assert sorted(plain.files) == sorted(expected)
        for key, value in expected.items():
            np.testing.assert_array_equal(plain[key], value, err_msg=key)

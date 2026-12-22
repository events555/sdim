"""
Tests of the fired-mechanism output of the DEM samplers and of its replay.

`CompiledDemSampler.sample(shots, return_fired=True)` and
`sample_with_fault_count(k, shots, return_fired=True)` return, next to the
rows, the mechanisms that fired in each shot and what each drew.
`DetectorErrorModel.apply_fired` computes rows from such lists. The oracles
here are a pure Python replay that reads the model's dicts, hashes of the
default output recorded before the fired lists existed, the exact law of each
mechanism, and brute-force enumeration of the fired sets of a small model.
"""

import hashlib
import itertools
import math

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism, FiredMechanisms, PauliTable
import sdim.dem as dem_module
import sdim.fault_count as fc

from . import _law as law
from .test_dem_generator_lines import _surface_code_circuit
from tests._streams import DEM_CHAIN, dem_chain_only, dem_default_only

SMALL_PRIMES = [2, 3, 5]
LARGE_PRIMES = [65537, 1000003, 2147483629]
SPLITS = (1, 7, 255, 256, 257, 513, 2000)


def random_model(d, seed, n_mech=40, nd=12, no=2, tables=True, subgroups=True):
    """
    A model with every kind of mechanism the samplers fire.

    Subgroup mechanisms of rank 1, 2 and 4, table mechanisms of 2 and 4
    coordinates (two of them sharing one table), generators without
    entries, entries whose coefficient is 0, a table row whose first
    coefficient is 0, and subgroup and table mechanisms of probability 1.
    """
    rng = np.random.default_rng(seed)
    mechs = []
    shared = None
    for i in range(n_mech):
        kind = i % 8
        p = [0.3, 0.02, 1.0, 0.11, 0.5, 0.07, 0.9, 0.25][kind] * (1.0 if kind == 2 else float(rng.uniform(0.5, 1.0)))

        def gen(empty=False):
            if empty:
                return {}
            size = int(rng.integers(1, 4))
            tg = rng.choice(nd + no, size=size, replace=False)
            return {int(t): int(rng.integers(0, d)) if rng.random() < 0.8 else 0 for t in tg}

        if tables and kind == 2 and i % 16 == 10:
            table = PauliTable(2, [[1, 0]], [1.0])
            mechs.append(ErrorMechanism(1.0, [gen(), gen()], f"t{i}", table))
        elif tables and (kind in (1, 5, 6) or not subgroups):
            nc = 2 if kind != 5 else 4
            rows = int(rng.integers(1, 6))
            if kind == 6 and shared is not None:
                table = shared
            else:
                coef = rng.integers(0, d, size=(rows, nc))
                coef[0, 0] = 0
                coef[~coef.any(axis=1), nc - 1] = 1
                table = PauliTable(nc, coef, (rng.uniform(0.1, 1.0, size=rows) * p / rows).tolist())
                if kind == 6:
                    shared = table
            gens = [gen(empty=(j == 1)) for j in range(table.num_coords)]
            mechs.append(ErrorMechanism(table.probability, gens, f"t{i}", table))
        elif subgroups:
            rank = [1, 2, 4, 1, 2, 4, 1, 2][kind]
            gens = [gen(empty=(rank > 1 and j == 1 and i % 3 == 0)) for j in range(rank)]
            mechs.append(ErrorMechanism(p, gens, f"m{i}"))
    return DetectorErrorModel(d, nd, no, mechs)


def model_of(d, kind):
    return random_model(d, 7 + d % 97, tables=kind != "sub", subgroups=kind != "tab")


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def python_replay(dem, fired, shots=None):
    """Rows from fired lists with Python ints and the model's own dicts. Shares no code with sdim."""
    offsets, index, coef_offsets, coefs = (a.tolist() for a in fired)
    d = dem.dimension
    n = len(offsets) - 1 if shots is None else shots
    det = np.zeros((n, dem.num_detectors), dtype=np.int64)
    obs = np.zeros((n, dem.num_observables), dtype=np.int64)
    for s in range(n):
        for e in range(offsets[s], offsets[s + 1]):
            mech = dem.mechanisms[index[e]]
            drawn = coefs[coef_offsets[e]:coef_offsets[e + 1]]
            if mech.table is not None:
                assert len(drawn) == 1
                drawn = mech.table.coefficients[drawn[0]].tolist()
            assert len(drawn) == len(mech.generators)
            for a, g in zip(drawn, mech.generators):
                for t, v in g.items():
                    if t < dem.num_detectors:
                        det[s, t] = (int(det[s, t]) + a * v) % d
                    else:
                        obs[s, t - dem.num_detectors] = (int(obs[s, t - dem.num_detectors]) + a * v) % d
    return det, obs


def lists_of(fired):
    """[[(mechanism, (numbers...)), ...] per shot] of a FiredMechanisms."""
    offsets, index, coef_offsets, coefs = (a.tolist() for a in fired)
    return [[(index[e], tuple(coefs[coef_offsets[e]:coef_offsets[e + 1]])) for e in range(offsets[s], offsets[s + 1])]
            for s in range(len(offsets) - 1)]


def check_layout(dem, fired, shots):
    """The structural promises of a sampler's fired lists."""
    assert isinstance(fired, FiredMechanisms)
    assert fired.num_shots == shots
    for a in fired:
        assert a.dtype == np.int64 and a.ndim == 1
    offsets, index, coef_offsets, coefs = fired
    assert len(offsets) == shots + 1 and offsets[0] == 0 and offsets[-1] == len(index)
    assert len(coef_offsets) == len(index) + 1 and coef_offsets[0] == 0 and coef_offsets[-1] == len(coefs)
    assert (np.diff(offsets) >= 0).all()
    inside = np.ones(len(index), dtype=bool)
    inside[offsets[:-1][np.diff(offsets) > 0]] = False
    assert (np.diff(index)[inside[1:]] > 0).all(), "increasing within every shot, each mechanism at most once"
    width = np.array([1 if m.table is not None else len(m.generators) for m in dem.mechanisms])
    assert np.array_equal(np.diff(coef_offsets), width[index])
    limit = np.array([m.table.num_alternatives if m.table is not None else dem.dimension for m in dem.mechanisms])
    assert (coefs >= 0).all() and (coefs < np.repeat(limit[index], width[index])).all()
    has_entry = np.array([any(map(len, m.generators)) for m in dem.mechanisms])
    prob = np.array([m.probability for m in dem.mechanisms])
    assert has_entry[index].all() and (prob[index] > 0).all()
    always = np.flatnonzero(has_entry & (prob >= 1.0))
    counts = np.bincount(index, minlength=len(dem.mechanisms))
    assert (counts[always] == shots).all(), "a mechanism of probability 1 is in every list"


# --------------------------------------------------------------------------
# Replay


@pytest.mark.parametrize("d", SMALL_PRIMES + LARGE_PRIMES)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_replay_reproduces_the_sampled_rows(d, kind):
    dem = model_of(d, kind)
    for dtype in (np.int64, "auto"):
        det, obs, fired = dem.compile_sampler(seed=3, dtype=dtype).sample(1500, return_fired=True)
        check_layout(dem, fired, 1500)
        again_det, again_obs = dem.apply_fired(fired, dtype=dtype)
        assert again_det.dtype == det.dtype and again_obs.dtype == obs.dtype
        assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
    slow_det, slow_obs = python_replay(dem, fired, shots=300)
    assert np.array_equal(det[:300], slow_det) and np.array_equal(obs[:300], slow_obs)
    counts = np.bincount(fired.mechanism_index, minlength=len(dem.mechanisms))
    assert (counts > 0).sum() >= 30, "the model's mechanisms take part"
    # A drawn coefficient of 0 is common at small q. test_apply_fired_takes_any_list_of_the_model lists zeros at large q.
    assert (d > 5 or (fired.coefficients == 0).any()) and (det != 0).any() and (obs != 0).any()


def test_replay_on_a_surface_code_model():
    dem = DetectorErrorModel.from_circuit(_surface_code_circuit(5, 3, 5, 0.003))
    det, obs, fired = dem.compile_sampler(seed=11).sample(3000, return_fired=True)
    check_layout(dem, fired, 3000)
    again_det, again_obs = dem.apply_fired(fired)
    assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
    slow_det, slow_obs = python_replay(dem, fired, shots=200)
    assert np.array_equal(det[:200], slow_det) and np.array_equal(obs[:200], slow_obs)
    mean = sum(m.probability for m in dem.mechanisms)
    assert abs(len(fired.mechanism_index) / 3000 - mean) < 6 * math.sqrt(mean / 3000)
    assert (np.diff(fired.offsets) > 1).any()


def test_apply_fired_takes_any_list_of_the_model():
    """Lists that no sampler returns: any order, a mechanism twice, mechanisms of probability 0."""
    d = 1000003
    dem = model_of(d, "mixed")
    dem.mechanisms.append(ErrorMechanism(0.0, [{0: d - 1, 13: 5}], "never"))
    rng = np.random.default_rng(1)
    index, coefs, offsets, coef_offsets = [], [], [0], [0]
    for _ in range(200):
        for m in rng.integers(0, len(dem.mechanisms), size=int(rng.integers(0, 9))).tolist():
            mech = dem.mechanisms[m]
            index.append(m)
            if mech.table is not None:
                coefs.append(int(rng.integers(0, mech.table.num_alternatives)))
            else:
                coefs.extend(rng.choice([0, 1, d - 1, int(rng.integers(0, d))], size=len(mech.generators)).tolist())
            coef_offsets.append(len(coefs))
        offsets.append(len(index))
    fired = FiredMechanisms(*(np.array(a, dtype=np.int64) for a in (offsets, index, coef_offsets, coefs)))
    det, obs = dem.apply_fired(fired)
    slow_det, slow_obs = python_replay(dem, fired)
    assert np.array_equal(det, slow_det) and np.array_equal(obs, slow_obs)
    assert max(np.bincount(index[offsets[s]:offsets[s + 1]], minlength=1).max() for s in range(200)) > 1
    # Lists and narrower integer arrays are read the same way.
    det2, obs2 = dem.apply_fired((offsets, np.array(index, dtype=np.int32), coef_offsets, coefs), dtype=np.uint32)
    assert det2.dtype == np.uint32 and np.array_equal(det, det2) and np.array_equal(obs, obs2)


def test_apply_fired_refuses_lists_that_do_not_fit_the_model():
    table = PauliTable(2, [[1, 0], [0, 2]], [0.1, 0.2])
    dem = DetectorErrorModel(5, 2, 1, [ErrorMechanism(0.5, [{0: 1}, {1: 2}], "a"),
                                        ErrorMechanism(table.probability, [{0: 1}, {2: 1}], "t", table)])

    def fired(offsets=(0, 2), index=(0, 1), coef_offsets=(0, 2, 3), coefs=(4, 0, 1)):
        return tuple(np.array(a, dtype=np.int64) for a in (offsets, index, coef_offsets, coefs))

    det, obs = dem.apply_fired(fired())
    assert det.tolist() == [[4, 0]] and obs.tolist() == [[2]]
    for bad, message in [
        (fired(offsets=(1, 2)), "offsets must start at 0"),
        (fired(offsets=(0, 3)), "offsets must start at 0"),
        (fired(offsets=(0, 2, 1, 2)), "offsets must start at 0"),
        (fired(offsets=()), "offsets must start at 0"),
        (fired(index=(0, 2)), "has index 2"),
        (fired(index=(-1, 1)), "has index -1"),
        (fired(coef_offsets=(0, 3)), "coefficient_offsets needs one entry per fired mechanism"),
        (fired(coef_offsets=(0, 2)), "coefficient_offsets must start at 0"),
        (fired(coef_offsets=(0, 1, 3)), "needs 2 coefficients, one per generator"),
        (fired(coef_offsets=(0, 2, 4), coefs=(4, 0, 1, 1)), "needs 1 number, the row of its table"),
        (fired(coefs=(5, 0, 1)), "has coefficient 5, outside 0 .. 4"),
        (fired(coefs=(4, -1, 1)), "has coefficient -1"),
        (fired(coefs=(4, 0, 2)), "with row 2, and its table has rows 0 .. 1"),
        (fired()[:3], "fired must be a FiredMechanisms or four arrays"),
        (None, "fired must be a FiredMechanisms or four arrays"),
        ((np.zeros(1), np.zeros(0, int), np.zeros(1, int), np.zeros(0, int)), "offsets must be a one-dimensional"),
        ((np.zeros((1, 1), int), np.zeros(0, int), np.zeros(1, int), np.zeros(0, int)), "offsets must be a one-dim"),
    ]:
        with pytest.raises(ValueError, match=message):
            dem.apply_fired(bad)
    with pytest.raises(ValueError, match="dtype"):
        dem.apply_fired(fired(), dtype=np.float64)
    with pytest.raises(ValueError, match="cannot hold"):
        DetectorErrorModel(1000003, 1, 0, [ErrorMechanism(0.5, [{0: 1}])]).apply_fired(dem_module._no_fired(1),
                                                                                         dtype=np.uint8)


def test_models_and_calls_in_which_nothing_fires():
    empty = DetectorErrorModel(3, 4, 1, [])
    silent = DetectorErrorModel(3, 4, 1, [ErrorMechanism(1.0, [{}, {}]), ErrorMechanism(0.0, [{0: 1}])])
    for dem in (empty, silent):
        sampler = dem.compile_sampler(seed=0)
        for shots in (0, 5, 300):
            det, obs, fired = sampler.sample(shots, return_fired=True)
            assert det.shape == (shots, 4) and not det.any() and not obs.any()
            assert fired.offsets.tolist() == [0] * (shots + 1) and fired.coefficient_offsets.tolist() == [0]
            assert len(fired.mechanism_index) == len(fired.coefficients) == 0
            again_det, again_obs = dem.apply_fired(fired)
            assert again_det.shape == det.shape and again_obs.shape == obs.shape and not again_det.any()
            det, obs, fired = sampler.sample_with_fault_count(0, shots, return_fired=True)
            assert det.shape == (shots, 4) and fired.offsets.tolist() == [0] * (shots + 1)
    one = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.5, [{0: 1}])]).compile_sampler(seed=0)
    det, obs, fired = one.sample(0, return_fired=True)
    assert det.shape == (0, 1) and fired.offsets.tolist() == [0]


def shot_of(fired, s):
    """The lists of shot s alone, as a FiredMechanisms of one shot."""
    lo, hi = int(fired.offsets[s]), int(fired.offsets[s + 1])
    c_lo, c_hi = int(fired.coefficient_offsets[lo]), int(fired.coefficient_offsets[hi])
    return FiredMechanisms(np.array([0, hi - lo]), fired.mechanism_index[lo:hi],
                           fired.coefficient_offsets[lo:hi + 1] - c_lo, fired.coefficients[c_lo:c_hi])


@pytest.mark.parametrize("d", [3, 6] + LARGE_PRIMES)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_sampler_replay_matches_the_model_and_the_rows(d, kind):
    dem = model_of(d, kind)
    for dtype in (np.int64, "auto"):
        sampler = dem.compile_sampler(seed=5, dtype=dtype)
        det, obs, fired = sampler.sample(700, return_fired=True)
        again_det, again_obs = sampler.apply_fired(fired)
        assert again_det.dtype == det.dtype and np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
        model_det, model_obs = dem.apply_fired(fired, dtype=dtype)
        assert np.array_equal(det, model_det) and np.array_equal(obs, model_obs)
        # Shot by shot, as a decoder told the true errors would call it.
        for s in range(0, 700, 37):
            one_det, one_obs = sampler.apply_fired(shot_of(fired, s))
            assert np.array_equal(one_det[0], det[s]) and np.array_equal(one_obs[0], obs[s])
        k = int(np.median(np.diff(fired.offsets)))
        det, obs, fired = sampler.sample_with_fault_count(k, 300, return_fired=True)
        again_det, again_obs = sampler.apply_fired(fired)
        assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
    assert (det != 0).any()
    # Lists no sampler returns: any order, a mechanism twice, every coefficient or row.
    rng = np.random.default_rng(d % 1000)
    index, coefs, offsets, coef_offsets = [], [], [0], [0]
    for _ in range(100):
        for m in rng.integers(0, len(dem.mechanisms), size=int(rng.integers(0, 9))).tolist():
            mech = dem.mechanisms[m]
            index.append(m)
            if mech.table is not None:
                coefs.append(int(rng.integers(0, mech.table.num_alternatives)))
            else:
                coefs.extend(rng.choice([0, 1, d - 1, int(rng.integers(0, d))], size=len(mech.generators)).tolist())
            coef_offsets.append(len(coefs))
        offsets.append(len(index))
    lists = (offsets, index, coef_offsets, coefs)
    sampler_det, sampler_obs = sampler.apply_fired(lists, dtype=np.int64)
    model_det, model_obs = dem.apply_fired(lists)
    assert np.array_equal(sampler_det, model_det) and np.array_equal(sampler_obs, model_obs)


def test_sampler_replay_is_of_the_model_as_it_was_compiled():
    dem = model_of(1000003, "mixed")
    sampler = dem.compile_sampler(seed=2)
    det, obs, fired = sampler.sample(400, return_fired=True)
    for mech in dem.mechanisms:
        mech.generators = [{t: v + 1 for t, v in g.items()} for g in mech.generators]
    again_det, again_obs = sampler.apply_fired(fired)
    assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)


def test_sampler_replay_refuses_what_the_sampler_never_fires():
    table = PauliTable(2, [[1, 0], [0, 2]], [0.1, 0.2])
    dem = DetectorErrorModel(5, 3, 1, [ErrorMechanism(0.5, [{0: 1}, {1: 2}], "a"),
                                        ErrorMechanism(table.probability, [{0: 1}, {3: 1}], "t", table),
                                        ErrorMechanism(0.0, [{2: 3}], "never"),
                                        ErrorMechanism(0.4, [{}, {}], "empty"),
                                        ErrorMechanism(table.probability, [{}, {}], "empty table", table)])
    sampler = dem.compile_sampler(seed=0)
    ok = ([0, 4], [0, 1, 3, 4], [0, 2, 3, 5, 6], [4, 0, 1, 2, 3, 1])
    det, obs = sampler.apply_fired(ok)
    assert det.tolist() == [[4, 0, 0]] and obs.tolist() == [[2]]
    assert all(np.array_equal(a, b) for a, b in zip((det, obs), dem.apply_fired(ok)))
    with pytest.raises(ValueError, match="mechanism 2, which has a generator entry and probability 0 or less"):
        sampler.apply_fired(([0, 1], [2], [0, 1], [1]))
    assert dem.apply_fired(([0, 1], [2], [0, 1], [1]))[0].tolist() == [[0, 0, 3]]
    for bad, message in [
        (([0, 1], [5], [0, 1], [1]), "has index 5"),
        (([0, 1], [4], [0, 1], [2]), "with row 2, and its table has rows 0 .. 1"),
        (([0, 1], [3], [0, 1], [1]), "needs 2 coefficients, one per generator"),
        (([0, 1], [0], [0, 2], [5, 0]), "has coefficient 5, outside 0 .. 4"),
    ]:
        for replay in (sampler.apply_fired, dem.apply_fired):
            with pytest.raises(ValueError, match=message):
                replay(bad)
    empty = DetectorErrorModel(3, 2, 1, []).compile_sampler(seed=0)
    assert empty.apply_fired(([0, 0, 0], [], [0], []))[0].shape == (2, 2)
    with pytest.raises(ValueError, match="has index 0, and the model has mechanisms 0 .. -1"):
        empty.apply_fired(([0, 1], [0], [0, 0], []))


def array_bytes(*objects):
    """Bytes of the distinct NumPy buffers reachable from objects, through containers and sdim objects."""
    seen, buffers = set(), {}

    def walk(obj, depth):
        if depth > 6 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            while isinstance(obj.base, np.ndarray):
                obj = obj.base
            buffers[id(obj)] = obj.nbytes
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                walk(item, depth + 1)
        elif isinstance(obj, dict):
            for item in obj.values():
                walk(item, depth + 1)
        elif type(obj).__module__.startswith("sdim"):
            for item in getattr(obj, "__dict__", {}).values():
                walk(item, depth + 1)

    for obj in objects:
        walk(obj, 0)
    return sum(buffers.values())


def test_a_sampler_keeps_nothing_for_the_replay_before_its_first_call():
    dem = model_of(65537, "mixed")
    table = next(m.table for m in dem.mechanisms if m.table is not None)
    dem.mechanisms += [ErrorMechanism(0.0, [{0: 1}], "never"), ErrorMechanism(0.0, [{}], "empty"),
                       ErrorMechanism(table.probability, [{}] * table.num_coords, "empty table", table)]
    surface = DetectorErrorModel.from_circuit(_surface_code_circuit(5, 3, 5, 0.003))
    for model, loose in ((dem, 3), (surface, 0)):
        sampler = model.compile_sampler(seed=0)
        sampling = array_bytes(sampler._arrays, sampler._fired_arrays, sampler._fault_count, sampler._stream)
        extra = array_bytes(sampler) - sampling
        assert extra <= 16 * loose, f"{extra} bytes kept for the replay before any call"
        det, obs, fired = sampler.sample(300, return_fired=True)
        assert np.array_equal(sampler.apply_fired(fired)[0], det)
        assert sampler._replay is not None


def test_apply_fired_reads_empty_lists_of_any_dtype():
    dem = DetectorErrorModel(5, 2, 1, [ErrorMechanism(0.5, [{0: 1}, {1: 2}], "a")])
    sampler = dem.compile_sampler(seed=0)
    for lists in (([0, 0], [], [0], []), ([0, 0], np.zeros(0), [0], np.zeros(0, dtype=np.float32)),
                  ([0], [], [0], [])):
        for replay in (dem.apply_fired, sampler.apply_fired):
            det, obs = replay(lists)
            shots = len(lists[0]) - 1
            assert det.shape == (shots, 2) and obs.shape == (shots, 1) and not det.any() and not obs.any()
    with pytest.raises(ValueError, match="offsets must be a one-dimensional integer array"):
        dem.apply_fired((np.zeros((0, 2)), [], [0], []))


def test_sampler_replay_of_one_shot_is_fast_after_the_first_call():
    # A checkout without shepherd installed imports its shepherd/ folder as a namespace package.
    pytest.importorskip("shepherd.decoder")
    import os
    import sys
    import time
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
    try:
        from bench_sampling import build_circuit
    finally:
        sys.path.pop(0)
    dem = DetectorErrorModel.from_circuit(build_circuit(3, 31))
    sampler = dem.compile_sampler(seed=1)
    det, obs, fired = sampler.sample(1, return_fired=True)
    sampler.apply_fired(fired)
    best = math.inf
    for _ in range(5):
        start = time.perf_counter()
        again_det, again_obs = sampler.apply_fired(fired)
        best = min(best, time.perf_counter() - start)
    assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
    assert best < 1e-3, f"a one-shot replay took {best * 1e3:.2f} ms"


# --------------------------------------------------------------------------
# The default call is what it was


# sha256 of the rows of sample(1), sample(7), ..., sample(2000) (SPLITS) for model_of(d, kind), recorded
# from calls without fired lists. Keys are q/kind/seed/dtype.
RECORDED = {
    '2/mixed/0/auto': 'a4faab4a1c1fd0e2',
    '2/mixed/0/int64': '9f9b928df2729d9e',
    '2/mixed/5/auto': 'ae6a4bf55ed40303',
    '2/mixed/5/int64': '118cc206ce6731c3',
    '3/mixed/0/auto': '86bc9ef7f45b9875',
    '3/mixed/0/int64': 'df9c7902d7a72eea',
    '3/mixed/5/auto': '9a2b8406c369c03c',
    '3/mixed/5/int64': '07e08e2d072d345d',
    '3/sub/0/auto': '186722d33656fa15',
    '3/sub/0/int64': '585d93bcbc9d78af',
    '3/sub/5/auto': 'b9a35c51c42580b8',
    '3/sub/5/int64': '42986330139c9406',
    '3/tab/0/auto': 'e6209f0e9a22e0f9',
    '3/tab/0/int64': 'a4af8fc90b2a5a5e',
    '3/tab/5/auto': 'f024733e7e5be2eb',
    '3/tab/5/int64': '1ce7b43661f500b2',
    '5/mixed/0/auto': '2cf343ff4fc48179',
    '5/mixed/0/int64': '0ff91094f97e040f',
    '5/mixed/5/auto': 'b631f9c152d6116e',
    '5/mixed/5/int64': '9a2f133ba96d979e',
    '65537/mixed/0/auto': '871f6ae113eec8bc',
    '65537/mixed/0/int64': '9d9d58523d31060b',
    '65537/mixed/5/auto': '4644e7205f1c0456',
    '65537/mixed/5/int64': '859b30446966228e',
    '1000003/mixed/0/auto': '9ac7a1520a10d1d6',
    '1000003/mixed/0/int64': '19cfc8f9010331d6',
    '1000003/mixed/5/auto': 'cea639765a994012',
    '1000003/mixed/5/int64': 'd12ac59668ad8a6a',
    '2147483629/mixed/0/auto': '50a0e8e2248825b9',
    '2147483629/mixed/0/int64': 'ad0e38f00df21afb',
    '2147483629/mixed/5/auto': 'fad7c88e5d7bac12',
    '2147483629/mixed/5/int64': '01b6aa5c34e66807',
    '2147483629/sub/0/auto': 'adba4ae1513b093d',
    '2147483629/sub/0/int64': '64a21100cdd1329f',
    '2147483629/sub/5/auto': '62eb1b5ff2145a1f',
    '2147483629/sub/5/int64': 'f669568e96fc9900',
    '2147483629/tab/0/auto': 'c0a0e78befdaa4a1',
    '2147483629/tab/0/int64': '13f3861d973e7bd1',
    '2147483629/tab/5/auto': 'c45ddcb39b6bc1ea',
    '2147483629/tab/5/int64': '775ee32fcdd2978f',
}

if DEM_CHAIN:
    RECORDED = {
        '2/mixed/0/auto': 'ab7a0640556c76af',
        '2/mixed/0/int64': 'f941ac4da21c1b2f',
        '2/mixed/5/auto': 'c4421131d370b7d9',
        '2/mixed/5/int64': 'a45ed706f416d238',
        '3/mixed/0/auto': '57e517d411518c9b',
        '3/mixed/0/int64': 'f78c892395543774',
        '3/mixed/5/auto': '13f4a825688f06bb',
        '3/mixed/5/int64': '3fa56bf6103bda9a',
        '3/sub/0/auto': 'c4abfdd5009c97bf',
        '3/sub/0/int64': '7546f23606db9e00',
        '3/sub/5/auto': 'f2ed3729bf8f07fd',
        '3/sub/5/int64': '2c50942e438549a0',
        '3/tab/0/auto': 'c1bd80c8d7b7cddd',
        '3/tab/0/int64': '678bf7678ef319b7',
        '3/tab/5/auto': '6c06fe0370d9553e',
        '3/tab/5/int64': 'e15ab568b2005d56',
        '5/mixed/0/auto': '6a27d39a46d11cb8',
        '5/mixed/0/int64': '0b8f155a86eb05e5',
        '5/mixed/5/auto': '0866c88edfe411b8',
        '5/mixed/5/int64': '74b49cc57ca3cbe1',
        '65537/mixed/0/auto': '3041daacf9830a4c',
        '65537/mixed/0/int64': '0e7b835053ecf550',
        '65537/mixed/5/auto': '8a185d5c8209cde1',
        '65537/mixed/5/int64': '241f893eb2ff1e0b',
        '1000003/mixed/0/auto': '39e2bca68b5955f9',
        '1000003/mixed/0/int64': '5d136fce9113b9d8',
        '1000003/mixed/5/auto': '85d6583471f37f79',
        '1000003/mixed/5/int64': 'e49e0aa5ac0146a7',
        '2147483629/mixed/0/auto': '81fb4f5fdf403eaa',
        '2147483629/mixed/0/int64': '23f8012d44d212f7',
        '2147483629/mixed/5/auto': '6c65e3db4cf65e32',
        '2147483629/mixed/5/int64': 'fc34aea94573b7ea',
        '2147483629/sub/0/auto': 'db2a0e249c4154a4',
        '2147483629/sub/0/int64': '4d3d56391fcadd88',
        '2147483629/sub/5/auto': 'b15dc7b0bc31d59f',
        '2147483629/sub/5/int64': 'e69e84504ad0533b',
        '2147483629/tab/0/auto': '82ed648fba304f59',
        '2147483629/tab/0/int64': '253461ba37f17730',
        '2147483629/tab/5/auto': 'fc89e83ef37abf88',
        '2147483629/tab/5/int64': 'ea021bc9fc7bd8e5',
    }


@pytest.mark.parametrize("key", sorted(RECORDED))
def test_default_output_is_byte_for_byte_what_it_was(key):
    d, kind, seed, dtype = key.split("/")
    dem = model_of(int(d), kind)
    dtype = np.int64 if dtype == "int64" else "auto"
    sampler = dem.compile_sampler(seed=int(seed), dtype=dtype)
    parts = [sampler.sample(n) for n in SPLITS]
    assert digest(*[a for part in parts for a in part]) == RECORDED[key]
    # The same rows with the lists, in a stream where calls with and without them take turns.
    sampler = dem.compile_sampler(seed=int(seed), dtype=dtype)
    parts = [sampler.sample(n, return_fired=bool(i % 2)) for i, n in enumerate(SPLITS)]
    assert digest(*[a for part in parts for a in part[:2]]) == RECORDED[key]
    sampler = dem.compile_sampler(seed=int(seed), dtype=dtype)
    parts = [sampler.sample(n, return_fired=True) for n in SPLITS]
    assert digest(*[a for part in parts for a in part[:2]]) == RECORDED[key]


def test_default_call_returns_two_arrays_and_never_runs_the_recording_kernel(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the default call must not record")

    monkeypatch.setattr(dem_module, "_sample_chunks_fired", refuse)
    monkeypatch.setattr(dem_module, "_fired_in_index_order", refuse)
    sampler = model_of(3, "mixed").compile_sampler(seed=1)
    for shots in (5, 300, 256, 1000):
        assert len(sampler.sample(shots)) == 2
        assert len(sampler.sample(shots, return_fired=False)) == 2
        assert len(sampler.sample_with_fault_count(2, shots)) == 2


# --------------------------------------------------------------------------
# One stream across calls and threads


@pytest.mark.parametrize("d", [3, 2147483629])
def test_calls_split_anywhere_give_the_lists_of_one_call(d):
    dem = model_of(d, "mixed")
    total = sum(SPLITS)
    det, obs, fired = dem.compile_sampler(seed=9).sample(total, return_fired=True)
    whole = lists_of(fired)
    orders = [SPLITS, SPLITS[::-1], (255, 1, 256, 513, 7, 257, 2000), (100,) * 30 + (total - 3000,)]
    for order in orders:
        for pattern in ("all", "odd", "even"):
            sampler = dem.compile_sampler(seed=9)
            row = 0
            for i, n in enumerate(order):
                want = pattern == "all" or (i % 2 == (pattern == "odd"))
                out = sampler.sample(n, return_fired=want)
                assert np.array_equal(out[0], det[row:row + n]) and np.array_equal(out[1], obs[row:row + n])
                if want:
                    check_layout(dem, out[2], n)
                    assert lists_of(out[2]) == whole[row:row + n]
                row += n
            assert row == total


@dem_default_only
def test_lists_of_a_block_left_by_a_plain_call_are_drawn_again(monkeypatch):
    dem = model_of(5, "mixed")
    det, obs, fired = dem.compile_sampler(seed=4).sample(600, return_fired=True)
    whole = lists_of(fired)
    sampler = dem.compile_sampler(seed=4)
    sampler.sample(300)                       # ends inside block 1, which is kept without lists
    calls = []
    real = dem_module._draw_blocks_fired
    monkeypatch.setattr(dem_module, "_draw_blocks_fired",
                        lambda *args: calls.append(args[3:4] + (len(args[4]),)) or real(*args))
    _, _, a = sampler.sample(100, return_fired=True)
    assert calls == [(1, 256)], "block 1 again, nothing else"
    _, _, b = sampler.sample(50, return_fired=True)
    assert calls == [(1, 256)], "its lists are kept with it"
    sampler.sample(20)
    _, _, c = sampler.sample(42, return_fired=True)
    assert calls == [(1, 256)]
    assert lists_of(a) + lists_of(b) == whole[300:450] and lists_of(c) == whole[470:512]
    _, _, e = sampler.sample(88, return_fired=True)
    assert calls == [(1, 256), (2, 256)]
    assert lists_of(e) == whole[512:600]


@dem_chain_only
def test_lists_of_a_block_left_by_a_plain_call_are_drawn_again_on_the_chain(monkeypatch):
    dem = model_of(5, "mixed")
    det, obs, fired = dem.compile_sampler(seed=4).sample(600, return_fired=True)
    whole = lists_of(fired)
    sampler = dem.compile_sampler(seed=4)
    sampler.sample(300)                       # ends inside block 9 (shots 256 .. 511), kept without lists
    calls = []
    from sdim.dem_chain import ChainWalk
    real = ChainWalk.draw_fired
    monkeypatch.setattr(ChainWalk, "draw_fired",
                        lambda self, stream, first, det, *rest: calls.append((first, len(det)))
                        or real(self, stream, first, det, *rest))
    _, _, a = sampler.sample(100, return_fired=True)
    assert calls == [(9, 256)], "block 9 again, nothing else"
    _, _, b = sampler.sample(50, return_fired=True)
    assert calls == [(9, 256)], "its lists are kept with it"
    sampler.sample(20)
    _, _, c = sampler.sample(42, return_fired=True)
    assert calls == [(9, 256)]
    assert lists_of(a) + lists_of(b) == whole[300:450] and lists_of(c) == whole[470:512]
    _, _, e = sampler.sample(88, return_fired=True)
    assert calls == [(9, 256), (10, 256)]
    assert lists_of(e) == whole[512:600]


@pytest.mark.parametrize("threads", [1, 2, 5])
def test_lists_do_not_depend_on_the_thread_count(monkeypatch, threads):
    dem = model_of(1000003, "mixed")
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    monkeypatch.setattr(fc, "_thread_count", lambda: 1)
    one = dem.compile_sampler(seed=2)
    want = one.sample(40_000, return_fired=True)
    want_k = one.sample_with_fault_count(6, 40_000, return_fired=True)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(fc, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
    many = dem.compile_sampler(seed=2)
    got = many.sample(40_000, return_fired=True)
    got_k = many.sample_with_fault_count(6, 40_000, return_fired=True)
    for a, b in ((want, got), (want_k, got_k)):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))


def test_a_shot_with_thousands_of_fired_mechanisms_is_sorted():
    """Buffers grow past their first size, and one shot holds mechanisms of every bin."""
    rng = np.random.default_rng(0)
    d = 65537
    mechs = [ErrorMechanism(float(p), [{int(rng.integers(0, 6)): int(rng.integers(1, d))} for _ in range(1 + i % 3)])
             for i, p in enumerate(rng.choice([1.0, 0.9, 0.5, 0.2, 0.05], size=6000))]
    dem = DetectorErrorModel(d, 6, 0, mechs)
    det, obs, fired = dem.compile_sampler(seed=1).sample(300, return_fired=True)
    check_layout(dem, fired, 300)
    assert np.diff(fired.offsets).min() > 2500
    again_det, _ = dem.apply_fired(fired)
    assert np.array_equal(det, again_det)
    slow_det, _ = python_replay(dem, fired, shots=3)
    assert np.array_equal(det[:3], slow_det)


# --------------------------------------------------------------------------
# The law of the lists


def chi2_p(counts, expected):
    counts = np.asarray(counts, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert expected.min() >= 5
    return law.chi_square_survival(float(((counts - expected) ** 2 / expected).sum()), len(counts) - 1)


def law_model(d):
    table = PauliTable(2, [[1, 0], [0, 1], [1, 1 % d or 1], [d - 1, 1]][:3 if d == 2 else 4],
                       [0.05, 0.1, 0.02, 0.13][:3 if d == 2 else 4])
    return DetectorErrorModel(d, 3, 1, [
        ErrorMechanism(0.3, [{0: 1}, {1: 1}], "rank 2"),
        ErrorMechanism(table.probability, [{0: 1}, {2: 1}], "table", table),
        ErrorMechanism(1.0, [{3: 1}], "always"),
        ErrorMechanism(0.004, [{1: 2 % d or 1}], "rare"),
        ErrorMechanism(0.6, [{2: 1}, {}, {0: 1}], "rank 3 with an empty generator"),
        ErrorMechanism(table.probability, [{1: 1}, {3: 1}], "same table", table),
        ErrorMechanism(0.3, [{2: 1}], "same bin as 0"),
    ])


@pytest.mark.parametrize("d", SMALL_PRIMES + LARGE_PRIMES)
def test_each_mechanism_fires_and_draws_with_its_exact_law(d):
    dem = law_model(d)
    shots = 400_000
    det, obs, fired = dem.compile_sampler(seed=20 + d % 7).sample(shots, return_fired=True)
    again_det, again_obs = dem.apply_fired(fired)
    assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
    index, starts, coefs = fired.mechanism_index, fired.coefficient_offsets[:-1], fired.coefficients
    cells = 8
    for m, mech in enumerate(dem.mechanisms):
        mine = index == m
        n = int(mine.sum())
        p = min(mech.probability, 1.0)
        assert abs(n - shots * p) <= 6 * math.sqrt(shots * p * (1 - p)), (m, n)
        first = starts[mine]
        if mech.table is not None:
            rows = np.bincount(coefs[first], minlength=mech.table.num_alternatives)
            assert chi2_p(rows, n * mech.table.probabilities / mech.table.probability) > 1e-6, m
            continue
        # Every coefficient is uniform on Z_q and the coefficients of one firing are independent:
        # the joint cells of (a_1, ..., a_r), each a_j cut into equal parts of Z_q, are equally likely.
        parts = d if d <= cells else cells
        cell = np.zeros(n, dtype=np.int64)
        for j in range(len(mech.generators)):
            a = coefs[first + j]
            cell = cell * parts + (a if d <= cells else a * parts // d)
        counts = np.bincount(cell, minlength=parts ** len(mech.generators))
        if d <= cells:
            expected = np.full(len(counts), n / len(counts))
        else:
            sizes = np.diff(-(-np.arange(parts + 1) * d // parts))
            expected = np.array([math.prod(c) for c in itertools.product(sizes.tolist(), repeat=len(mech.generators))],
                                dtype=float) * n / d ** len(mech.generators)
        if expected.min() >= 5:
            assert chi2_p(counts, expected) > 1e-6, m
    # Mechanisms fire independently of each other: the pattern of (0, 1, 4) has the product law.
    fired_in = np.zeros((shots, len(dem.mechanisms)), dtype=bool)
    fired_in[np.repeat(np.arange(shots), np.diff(fired.offsets)), index] = True
    trio = (0, 1, 4)
    pattern = fired_in[:, trio] @ np.array([4, 2, 1])
    expected = [shots * math.prod(dem.mechanisms[m].probability if bit else 1 - dem.mechanisms[m].probability
                                  for m, bit in zip(trio, bits)) for bits in itertools.product((0, 1), repeat=3)]
    assert chi2_p(np.bincount(pattern, minlength=8), expected) > 1e-6


@pytest.mark.parametrize("d", SMALL_PRIMES)
def test_rows_behind_the_lists_follow_the_law_of_the_model(d):
    dem = law_model(d)
    det, obs, fired = dem.compile_sampler(seed=5).sample(300_000, return_fired=True)
    assert law.chi_square_test(det, obs, law.dem_law(dem)).p_value > 1e-6


# --------------------------------------------------------------------------
# Shots with a given fault count


@pytest.mark.parametrize("d", SMALL_PRIMES + LARGE_PRIMES)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_fault_count_lists_have_k_counted_mechanisms_and_replay(d, kind):
    dem = model_of(d, kind)
    prob = np.array([m.probability for m in dem.mechanisms])
    has_entry = np.array([any(map(len, m.generators)) for m in dem.mechanisms])
    counted = has_entry & (prob > 0) & (prob < 1)
    always = has_entry & (prob >= 1)
    for k in (0, 1, 5, int(counted.sum())):
        plain, with_lists = dem.compile_sampler(seed=3), dem.compile_sampler(seed=3)
        for shots in (1, 300, 1000):
            det, obs = plain.sample_with_fault_count(k, shots)
            det2, obs2, fired = with_lists.sample_with_fault_count(k, shots, return_fired=True)
            assert np.array_equal(det, det2) and np.array_equal(obs, obs2), "same rows and same stream"
            check_layout(dem, fired, shots)
            shot_of = np.repeat(np.arange(shots), np.diff(fired.offsets))
            assert (np.bincount(shot_of, weights=counted[fired.mechanism_index], minlength=shots) == k).all()
            assert (np.bincount(shot_of, weights=always[fired.mechanism_index], minlength=shots)
                    == always.sum()).all()
            again_det, again_obs = dem.apply_fired(fired)
            assert np.array_equal(det, again_det) and np.array_equal(obs, again_obs)
            if shots == 300:
                slow_det, slow_obs = python_replay(dem, fired, shots=60)
                assert np.array_equal(det[:60], slow_det) and np.array_equal(obs[:60], slow_obs)
    # sample() is not disturbed by these calls, with or without lists.
    assert digest(*with_lists.sample(500)) == digest(*dem.compile_sampler(seed=3).sample(500))


@pytest.mark.parametrize("branch", ["rejection", "groups", "poisson"])
@pytest.mark.parametrize("d", [3, 2147483629])
def test_fault_count_sets_with_tables_follow_the_conditional_law(monkeypatch, branch, d):
    """A table mechanism counts once, with the total of its table, and then draws a row with p_k / P."""
    dem = law_model(d)
    monkeypatch.setattr(fc, "_FORCE_BRANCH", branch)
    sampler = dem.compile_sampler(seed=8)
    counted = [m for m, mech in enumerate(dem.mechanisms) if 0 < mech.probability < 1]
    odds = {m: dem.mechanisms[m].probability / (1 - dem.mechanisms[m].probability) for m in counted}
    shots = 200_000
    for k in (1, 2, 4):
        det, obs, fired = sampler.sample_with_fault_count(k, shots, return_fired=True)
        assert np.array_equal(det, dem.apply_fired(fired)[0])
        per = k + 1
        assert (np.diff(fired.offsets) == per).all()
        sets = fired.mechanism_index.reshape(shots, per)
        assert (sets == 2).sum(axis=1).tolist() == [1] * shots, "the always-on mechanism is in every list"
        subsets = list(itertools.combinations(counted, k))
        weight = np.array([math.prod(odds[m] for m in sub) for sub in subsets])
        code = {sub: i for i, sub in enumerate(subsets)}
        seen = np.zeros(len(subsets))
        keys, counts = np.unique(sets, axis=0, return_counts=True)
        for key, count in zip(keys.tolist(), counts.tolist()):
            seen[code[tuple(m for m in key if m != 2)]] += count
        expected = shots * weight / weight.sum()
        keep = expected >= 5
        if (~keep).any() and expected[~keep].sum() >= 5:
            seen, expected = np.append(seen[keep], seen[~keep].sum()), np.append(expected[keep], expected[~keep].sum())
        else:
            assert seen[~keep].sum() <= 50
            seen, expected = seen[keep], expected[keep] * seen[keep].sum() / expected[keep].sum()
        assert len(seen) >= 2 and chi2_p(seen, expected) > 1e-6
        # Given that it fired, a table mechanism draws its rows with p_k / P, and a subgroup
        # mechanism draws uniform coefficients.
        for m in (1, 5):
            table = dem.mechanisms[m].table
            rows = fired.coefficients[fired.coefficient_offsets[:-1][fired.mechanism_index == m]]
            assert chi2_p(np.bincount(rows, minlength=table.num_alternatives),
                          len(rows) * table.probabilities / table.probability) > 1e-6
        a = fired.coefficients[fired.coefficient_offsets[:-1][fired.mechanism_index == 6]]
        cut = np.bincount(a * 3 // d, minlength=3)
        sizes = np.diff(-(-np.arange(4) * d // 3))
        assert chi2_p(cut, len(a) * sizes / d) > 1e-6


def test_fault_count_blocks_place_every_table_mechanism():
    """The block of each mechanism, as fault-count sampling locates it, is the block the sampler packed for it."""
    for d in (3, 65537):
        dem = model_of(d, "mixed")
        sampler = dem.compile_sampler(seed=0)
        sampler.sample_with_fault_count(1, 1)
        block_of, pack = sampler._fault_count._blocks[:2]
        tables = dem._table_arrays()
        for m, mech in enumerate(dem.mechanisms):
            if not any(map(len, mech.generators)) or mech.probability <= 0:
                assert block_of[m] == -1
            elif mech.table is not None:
                assert pack[block_of[m]] == -(tables[0][m] + 1)
            else:
                assert pack[block_of[m]] == len(mech.generators)
        info_mech, always_mech, width = sampler._fired_arrays
        assert np.array_equal(block_of[info_mech], sampler._arrays[1][3][:, 0])
        assert np.array_equal(block_of[always_mech], sampler._arrays[1][5])
        assert width.tolist() == [1 if m.table is not None else len(m.generators) for m in dem.mechanisms]


# --------------------------------------------------------------------------
# Size


def test_size_of_the_lists_follows_what_fired_and_not_d_or_the_detectors():
    """The same mechanisms on 16 or 60,000 detectors fire the same lists, and a large q adds nothing."""
    sizes = {}
    for d in (3, 2147483629):
        rng = np.random.default_rng(3)
        small, wide = [], []
        for i in range(200):
            p = float(rng.choice([0.01, 0.05, 1.0], p=[0.6, 0.39, 0.01]))
            gens = [{int(t): 1 + int(rng.integers(0, d - 1)) for t in rng.choice(16, size=2, replace=False)}
                    for _ in range(1 + i % 3)]
            small.append(ErrorMechanism(p, gens))
            wide.append(ErrorMechanism(p, [{t * 3999: v for t, v in g.items()} for g in gens]))
        a = DetectorErrorModel(d, 14, 2, small).compile_sampler(seed=6).sample(5000, return_fired=True)[2]
        b = DetectorErrorModel(d, 59_990, 10, wide).compile_sampler(seed=6, dtype="auto").sample(
            5000, return_fired=True)[2]
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        n_fired, n_coef = len(a.mechanism_index), len(a.coefficients)
        assert sum(x.nbytes for x in a) == 8 * (5001 + n_fired + n_fired + 1 + n_coef)
        sizes[d] = (n_fired, n_coef)
    mean = 5000 * (200 * 0.6 * 0.01 + 200 * 0.39 * 0.05 + 2)
    for n_fired, n_coef in sizes.values():
        assert 0.5 * mean < n_fired < 2 * mean and n_fired <= n_coef <= 3 * n_fired


@dem_chain_only
@pytest.mark.parametrize("d", [2, 3, 1000003])
@pytest.mark.parametrize("kind", ["mixed", "tab", "sub"])
def test_native_lists_are_the_numba_lists(d, kind):
    """The native walk with lists gives the rows and lists of the numba walk, byte for byte, over split calls."""
    from sdim import _backend
    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    dem = model_of(d, kind)
    native, plain = dem.compile_sampler(seed=6, dtype="auto"), dem.compile_sampler(seed=6, dtype="auto")
    for n in (1, 2, 300, 700, 41):
        a = native.sample(n, return_fired=True)
        with _backend._without_native():
            b = plain.sample(n, return_fired=True)
        assert a[0].dtype == b[0].dtype
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for x, y in zip(a[2], b[2]):
            assert x.dtype == y.dtype == np.int64 and np.array_equal(x, y)
    assert native._chain()._fired_plan() is not None

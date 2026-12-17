"""
The numba lift of the "pymatching" decoder against the Python lift it replaced.

`reference_decode` and `reference_lift` are the decoder's former `decode_shots` and `_lift`,
unchanged except that the edge lookup dict they read is built here. They decode one shot at a
time and record the residuals and predictions after every pass, which the kernel must reproduce
bit for bit.

The last tests compare the decoder's `fast` setting with the default.
"""

from __future__ import annotations

import heapq
import json
import pickle
import re
from collections import defaultdict

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.codes.css import surface_code
from shepherd.collect import collect
from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    CompiledMatchingDecoder, MatchingDecoder)
from shepherd.noise_model import NoiseModel
from shepherd.task import Task

from test_collect import repetition_circuit

SHOTS = 100_000
PASSES = 4


# -- the Python reference --------------------------------------------------------------------------

def reference_lift(self: CompiledMatchingDecoder, index: dict, residual: np.ndarray,
                   pairs: np.ndarray) -> np.ndarray:
    """The former CompiledMatchingDecoder._lift, with self._index passed in as `index`."""
    d = self.dimension
    edges = [index[self._key(int(u), int(v))] for u, v in pairs]
    incident: dict[int, set[int]] = defaultdict(set)
    for pos, k in enumerate(edges):
        incident[int(self.edge_u[k])].add(pos)
        if self.edge_v[k] >= 0:
            incident[int(self.edge_v[k])].add(pos)
    prediction = np.zeros(self.num_observables, dtype=np.int64)
    leaves = [n for n, es in incident.items() if len(es) == 1]
    while leaves:
        n = leaves.pop()
        if len(incident[n]) != 1:
            continue
        pos = incident[n].pop()
        k = edges[pos]
        u, v = int(self.edge_u[k]), int(self.edge_v[k])
        coef_here = int(self.edge_cu[k] if n == u else self.edge_cv[k])
        a = int(residual[n]) * pow(coef_here, -1, d) % d
        if a:
            residual[u] = (residual[u] - a * int(self.edge_cu[k])) % d
            if v >= 0:
                residual[v] = (residual[v] - a * int(self.edge_cv[k])) % d
            prediction = (prediction + a * self.edge_obs[k]) % d
        other = v if n == u else u
        if other >= 0:
            incident[other].discard(pos)
            if len(incident[other]) == 1:
                leaves.append(other)
    return prediction


def reference_decode(self: CompiledMatchingDecoder, detections: np.ndarray, passes: int):
    """
    The former decode_shots with `passes` passes, one shot at a time.

    Returns:
        tuple: (predictions, residuals, counts). predictions[p] and residuals[p] hold every shot's
            prediction and residual after pass p + 1 (a shot that stopped earlier keeps its last
            values). counts["matched", p] is the number of shots matched in pass p + 1, and
            counts["ValueError", p] the number of those for which matching raised ValueError.
    """
    index = {self._key(int(u), int(v)): k for k, (u, v) in enumerate(zip(self.edge_u, self.edge_v))}
    shots = detections.shape[0]
    d = self.dimension
    small = np.int8 if d < 128 else np.int64
    predictions = np.zeros((passes, shots, self.num_observables), dtype=small)
    residual_after = np.zeros((passes, shots, self.num_detectors), dtype=small)
    counts = defaultdict(int)
    out = np.zeros((shots, self.num_observables), dtype=np.int64)
    residuals = np.asarray(detections, dtype=np.int64) % d
    for s in range(shots):
        residual = residuals[s]
        p = 0
        for p in range(passes):
            fired = ((residual[:self._num_nodes] != 0) & self._matchable).astype(np.uint8)
            if not fired.any():
                break
            counts["matched", p] += 1
            try:
                pairs = self._matching.decode_to_edges_array(fired)
            except ValueError:
                counts["ValueError", p] += 1
                break
            out[s] = (out[s] + reference_lift(self, index, residual, pairs)) % d
            predictions[p, s] = out[s]
            residual_after[p, s] = residual
        else:
            p = passes
        predictions[p:, s] = out[s]
        residual_after[p:, s] = residual
    return predictions, residual_after, counts


# -- the cases -------------------------------------------------------------------------------------

def with_unbounded_component(dem: DetectorErrorModel) -> DetectorErrorModel:
    """
    `dem` plus three detectors A - B - C joined by two lines and no boundary edge. When their
    binarized parity is odd (A = B = C = 1 at q = 3, or a single value injected on one of them),
    PyMatching raises ValueError for the shot.
    """
    nd, d = dem.num_detectors, dem.dimension

    def shifted(gen: dict[int, int]) -> dict[int, int]:
        return {(t if t < nd else t + 3): c for t, c in gen.items()}

    mechanisms = [ErrorMechanism(m.probability, [shifted(g) for g in m.generators], m.source)
                  for m in dem.mechanisms]
    a, b, c, obs = nd, nd + 1, nd + 2, nd + 3
    mechanisms.append(ErrorMechanism(0.3, [{a: 1, b: 1}]))
    mechanisms.append(ErrorMechanism(0.3, [{b: 1, c: d - 1, obs: 1}]))
    return DetectorErrorModel(d, nd + 3, dem.num_observables, mechanisms)


_DECODERS: dict = {}


def decoder_for(code: str, d: int) -> tuple[CompiledMatchingDecoder, DetectorErrorModel]:
    if (code, d) not in _DECODERS:
        if code == "repetition":
            circuit = repetition_circuit(d=d, p=0.03, rounds=5)
        else:
            noise = NoiseModel.circuit_level(d, 0.01, two_qudit="N2")
            circuit = noise.apply(LogicalErrorRate(d, rounds=3).build(surface_code(3, d)))
        dem = with_unbounded_component(DetectorErrorModel.from_circuit(circuit))
        compiled = MatchingDecoder(matching_passes=PASSES).compile_decoder_for_dem(dem)
        _DECODERS[code, d] = compiled, dem
    return _DECODERS[code, d]


def injected_faults(dem: DetectorErrorModel, shots: int, seed: int) -> np.ndarray:
    """
    Syndromes of 1 to 6 lines of `dem.to_lines()` (hyperedges included), each at a random
    non-zero power. One shot in 20 also gets a random non-zero value on one of the last three
    detectors, which no fault makes on its own, so that matching raises ValueError at every q.
    """
    rng = np.random.default_rng(seed)
    d, nd = dem.dimension, dem.num_detectors
    lines = dem.to_lines().mechanisms
    rows = np.zeros((len(lines), nd), dtype=np.int64)
    for i, line in enumerate(lines):
        for t, c in line.generators[0].items():
            if t < nd:
                rows[i, t] = c % d
    count = rng.integers(1, 7, size=shots)
    syndromes = np.zeros((shots, nd), dtype=np.int64)
    for j in range(6):
        power = rng.integers(1, d, size=shots) * (j < count)
        syndromes += power[:, None] * rows[rng.integers(0, len(lines), size=shots)]
    stray = np.flatnonzero(rng.random(shots) < 0.05)
    syndromes[stray, nd - 1 - rng.integers(0, 3, size=len(stray))] += rng.integers(1, d, size=len(stray))
    return syndromes % d


# -- the tests -------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["sampled", "injected"])
@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_kernel_lift_matches_the_python_lift(code, d, source):
    compiled, dem = decoder_for(code, d)
    seed = 1000 * d + (code == "surface") * 10 + (source == "injected")
    if source == "sampled":
        detections, _ = dem.sample(SHOTS, seed=seed)
    else:
        detections = injected_faults(dem, SHOTS, seed)
    predictions, residual_after, counts = reference_decode(compiled, detections, PASSES)

    # The cases reach what the kernel has to get right: second and third passes (only for q > 2:
    # over Z_2 one pass always explains the syndrome) and ValueError in the first pass and, for
    # injected values, in the second. Measured counts per 100,000 shots: 7,800 to 86,000 second
    # passes, 270 to 36,000 third, 1,900 to 5,100 first-pass and 66 to 261 second-pass ValueErrors.
    assert counts["matched", 0] > SHOTS // 3
    if d > 2:
        assert counts["matched", 1] > 1000 and counts["matched", 2] > 100
    if d > 2 or source == "injected":
        assert counts["ValueError", 0] > 1000
    if d > 2 and source == "injected":
        assert counts["ValueError", 1] > 20

    # One pass at a time: the residual and the prediction after every pass.
    residuals = np.asarray(detections, dtype=np.int64) % d
    out = np.zeros((SHOTS, compiled.num_observables), dtype=np.int64)
    for p in range(PASSES):
        compiled._match_and_lift(residuals, out, 1)
        np.testing.assert_array_equal(residuals, residual_after[p], err_msg=f"residual, pass {p + 1}")
        np.testing.assert_array_equal(out, predictions[p], err_msg=f"prediction, pass {p + 1}")

    # The public entry point with matching_passes 4 and 1, the second on a pickled copy, and with
    # a narrow input dtype.
    np.testing.assert_array_equal(compiled.decode_shots(detections), predictions[PASSES - 1])
    single = pickle.loads(pickle.dumps(compiled))
    single.matching_passes = 1
    np.testing.assert_array_equal(single.decode_shots(detections.astype(np.uint8)), predictions[0])


@pytest.mark.parametrize("d", [3, 5])
def test_every_integer_dtype_decodes_as_its_residues(d):
    """
    decode_shots skips the mod when the values are in [0, q) already. Values of any integer dtype,
    in that range or not, decode as their residues do, and the worker hands the decoder the
    sampler's narrow array as it is.
    """
    compiled, dem = decoder_for("surface", d)
    compiled = pickle.loads(pickle.dumps(compiled))
    detections, _ = dem.sample(5000, seed=d)
    expected = compiled.decode_shots(detections)
    shifted = detections + d * np.random.default_rng(d).integers(-3, 4, size=detections.shape)
    assert shifted.min() < 0 and shifted.max() >= d
    for x in (detections.astype(np.uint8), detections.astype(np.uint16),
              detections.astype(np.uint32), detections.astype(np.uint64),
              shifted, shifted.astype(np.int32),
              (detections + 50 * d).astype(np.uint8), detections.T.copy().T):
        np.testing.assert_array_equal(compiled.decode_shots(x), expected, err_msg=str(x.dtype))

    from shepherd.worker import decode_batch
    seen = []
    decode = compiled.decode_shots
    compiled.decode_shots = lambda x: seen.append(x.dtype) or decode(x)
    narrow = detections.astype(np.uint8)
    np.testing.assert_array_equal(decode_batch(compiled, narrow, dem.num_observables), expected)
    assert seen == [np.dtype(np.uint8)]


def hand_built(code: str, d: int, seed: int, fast: bool = False) -> CompiledMatchingDecoder:
    """
    A decoder on the matching graph of a repetition code (a line of checks) or a surface code (a
    grid of checks), repeated over rounds, with random non-zero coefficients. It is built from
    edge arrays, without a DEM, because `dem.to_lines()` does not reach large q.

    Checks next to each other in space or in time share an edge, the first and last column have
    boundary edges, and the left boundary edges carry observable 0. Observable 1 sits on a random
    tenth of the edges. Inner edges are written in either order, and the integer weights tie
    often. Three more detectors in a chain with no boundary make PyMatching raise ValueError when
    their binarized parity is odd.
    """
    rng = np.random.default_rng(seed)
    rows, cols, rounds = (1, 8, 6) if code == "repetition" else (4, 5, 5)

    def node(r, i, j):
        return (r * rows + i) * cols + j

    pairs, left = [], []
    for r in range(rounds):
        for i in range(rows):
            for j in range(cols):
                n = node(r, i, j)
                if j + 1 < cols:
                    pairs.append((n, node(r, i, j + 1)))
                if i + 1 < rows:
                    pairs.append((n, node(r, i + 1, j)))
                if r + 1 < rounds:
                    pairs.append((n, node(r + 1, i, j)))
                if j in (0, cols - 1):
                    left.append(j == 0)
                    pairs.append((n, -1))
    nd = rounds * rows * cols
    pairs += [(nd, nd + 1), (nd + 1, nd + 2)]
    uv = np.array(pairs, dtype=np.int64)
    m = len(uv)
    swap = (uv[:, 1] >= 0) & (rng.random(m) < 0.5)
    uv[swap] = uv[swap][:, ::-1]
    cu = rng.integers(1, d, size=m)
    cv = np.where(uv[:, 1] >= 0, rng.integers(1, d, size=m), 0)
    obs = np.zeros((m, 2), dtype=np.int64)
    boundary = np.flatnonzero(uv[:, 1] < 0)
    obs[boundary[np.array(left)], 0] = rng.integers(1, d, size=int(np.sum(left)))
    tenth = rng.random(m) < 0.1
    obs[tenth, 1] = rng.integers(1, d, size=int(tenth.sum()))
    return CompiledMatchingDecoder(
        dimension=d, num_detectors=nd + 3, num_observables=2, edge_u=uv[:, 0], edge_cu=cu,
        edge_v=uv[:, 1], edge_cv=cv, edge_obs=obs,
        edge_weight=rng.integers(1, 6, size=m).astype(np.float64), matching_passes=PASSES, fast=fast)


def hand_built_faults(compiled: CompiledMatchingDecoder, shots: int, seed: int) -> np.ndarray:
    """
    Syndromes of 1 to 6 random edges, each at a random non-zero power. One shot in ten also gets
    one of the two edges of the chain without a boundary, and one in five a random value on one
    detector, which no edge makes on its own. Half of those values land on the chain.
    """
    rng = np.random.default_rng(seed)
    d, nd = compiled.dimension, compiled.num_detectors
    m = len(compiled.edge_u)
    syndromes = np.zeros((shots, nd), dtype=np.int64)
    rows = np.arange(shots)
    count = rng.integers(1, 7, size=shots)
    for j in range(7):
        if j < 6:
            k = rng.integers(0, m, size=shots)
            a = rng.integers(1, d, size=shots) * (j < count)
        else:
            k = m - 1 - rng.integers(0, 2, size=shots)   # the chain's edges are the last two
            a = rng.integers(1, d, size=shots) * (rng.random(shots) < 0.1)
        u, v = compiled.edge_u[k], compiled.edge_v[k]
        np.add.at(syndromes, (rows, u), a * compiled.edge_cu[k] % d)
        inner = v >= 0
        np.add.at(syndromes, (rows[inner], v[inner]), a[inner] * compiled.edge_cv[k][inner] % d)
        syndromes %= d
    stray = np.flatnonzero(rng.random(shots) < 0.2)
    where = np.where(rng.random(len(stray)) < 0.5, rng.integers(0, nd, size=len(stray)),
                     nd - 1 - rng.integers(0, 3, size=len(stray)))
    syndromes[stray, where] += rng.integers(1, d, size=len(stray))
    return syndromes % d


@pytest.mark.parametrize("d", [65537, 1000003, 2147483629])
@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_kernel_lift_matches_the_python_lift_at_large_d(code, d):
    shots = 20_000
    compiled = hand_built(code, d, seed=d % 1000 + (code == "surface"))
    detections = hand_built_faults(compiled, shots, seed=d % 997)
    predictions, residual_after, counts = reference_decode(compiled, detections, PASSES)
    assert counts["matched", 1] > 1000 and counts["matched", 2] > 100
    assert counts["ValueError", 0] > 500 and counts["ValueError", 1] > 50
    assert np.count_nonzero(predictions[PASSES - 1]) > shots // 2   # predictions are not all zero

    residuals = detections.copy()
    out = np.zeros((shots, compiled.num_observables), dtype=np.int64)
    for p in range(PASSES):
        compiled._match_and_lift(residuals, out, 1)
        np.testing.assert_array_equal(residuals, residual_after[p], err_msg=f"residual, pass {p + 1}")
        np.testing.assert_array_equal(out, predictions[p], err_msg=f"prediction, pass {p + 1}")
    np.testing.assert_array_equal(compiled.decode_shots(detections), predictions[PASSES - 1])
    again = pickle.loads(pickle.dumps(compiled))
    np.testing.assert_array_equal(again.decode_shots(detections.astype(np.int32)), predictions[PASSES - 1])


def test_a_pair_without_an_edge_raises_key_error():
    compiled, dem = decoder_for("repetition", 3)

    class Stub:
        num_detectors = compiled._num_nodes

        def decode_to_edges_array(self, fired):
            return np.array([[0, dem.num_detectors - 1]], dtype=np.int64)   # no such edge

    compiled = pickle.loads(pickle.dumps(compiled))
    compiled._matching = Stub()
    syndrome = np.zeros((1, dem.num_detectors), dtype=np.int64)
    syndrome[0, 0] = 1
    with pytest.raises(KeyError, match=re.escape(str((0, dem.num_detectors - 1)))):
        compiled.decode_shots(syndrome)


def test_a_coefficient_without_an_inverse_raises_value_error():
    # q = 4 is not prime: the edge's coefficient 2 at detector 0 has no inverse.
    compiled = CompiledMatchingDecoder(
        dimension=4, num_detectors=1, num_observables=1,
        edge_u=np.array([0]), edge_cu=np.array([2]), edge_v=np.array([-1]), edge_cv=np.array([0]),
        edge_obs=np.array([[1]]), edge_weight=np.array([1.0]))
    with pytest.raises(ValueError, match="no inverse mod 4"):
        compiled.decode_shots(np.array([[2]]))


@pytest.mark.parametrize("shape", [(5, 3), (5, 5), (5,), (5, 4, 1)])
def test_detections_of_the_wrong_shape_are_refused(shape):
    # The kernels index without bounds checks, so a narrow array must never reach them.
    compiled = CompiledMatchingDecoder(
        dimension=3, num_detectors=4, num_observables=1,
        edge_u=np.array([0, 1, 2]), edge_cu=np.array([1, 1, 1]), edge_v=np.array([1, 2, 3]),
        edge_cv=np.array([2, 2, 2]), edge_obs=np.array([[1], [0], [0]]),
        edge_weight=np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match=r"shape \(shots, 4\)"):
        compiled.decode_shots(np.ones(shape, dtype=np.int64))
    assert compiled.decode_shots(np.ones((5, 4), dtype=np.int64)).shape == (5, 1)


# -- decode_batch at q = 2 -------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_decode_batch_at_d2_matches_the_per_shot_path(code, monkeypatch):
    """
    At q = 2, decode_shots decodes a block with one decode_batch call. The hand-built graphs have
    small integer weights, so equal-weight paths are common: PyMatching's 64-bit observable masks
    disagree with decode_to_edges_array on some of these shots, and the batch path must not.
    """
    compiled = hand_built(code, 2, seed=7 + (code == "surface"))
    assert compiled._batch
    detections = hand_built_faults(compiled, 20_000, seed=11)
    predictions, _, counts = reference_decode(compiled, detections, PASSES)
    assert counts["ValueError", 0] > 500
    assert np.count_nonzero(predictions[PASSES - 1]) > 2000

    per_shot = []
    match_and_lift = CompiledMatchingDecoder._match_and_lift
    monkeypatch.setattr(CompiledMatchingDecoder, "_match_and_lift",
                        lambda self, *a: per_shot.append(1) or match_and_lift(self, *a))

    # Shots PyMatching can match: one decode_batch call, no per-shot matching.
    chain = detections[:, -3:].sum(axis=1) % 2 == 1
    clean = detections[~chain]
    np.testing.assert_array_equal(compiled.decode_shots(clean), predictions[PASSES - 1][~chain])
    assert not per_shot

    # A block with a shot PyMatching refuses goes shot by shot, with the same predictions.
    np.testing.assert_array_equal(compiled.decode_shots(detections), predictions[PASSES - 1])
    assert per_shot
    again = pickle.loads(pickle.dumps(compiled))
    assert again._batch
    np.testing.assert_array_equal(again.decode_shots(clean.astype(np.uint8)),
                                  predictions[PASSES - 1][~chain])


def test_decode_batch_needs_d2_and_positive_weights():
    """
    The batch path is taken only at q = 2 and only when no edge weight rounds to zero in
    PyMatching. Elsewhere decode_shots matches shot by shot as before.
    """
    for d in (3, 65537, 2147483629):
        assert not hand_built("repetition", d, seed=3)._batch
    compiled = hand_built("repetition", 2, seed=3)
    weights = compiled.edge_weight.copy()
    weights[0] = 0.0
    tiny = weights.copy()
    tiny[0] = weights.max() * 1e-8
    for w in (weights, tiny):
        zero = CompiledMatchingDecoder(
            dimension=2, num_detectors=compiled.num_detectors, num_observables=2,
            edge_u=compiled.edge_u, edge_cu=compiled.edge_cu, edge_v=compiled.edge_v,
            edge_cv=compiled.edge_cv, edge_obs=compiled.edge_obs, edge_weight=w)
        assert not zero._batch
        detections = hand_built_faults(zero, 2000, seed=5)
        expected, _, _ = reference_decode(zero, detections, 4)
        np.testing.assert_array_equal(zero.decode_shots(detections), expected[3])


def test_observable_count_whose_product_with_the_edges_wraps_is_left_to_python():
    """
    num_observables disagreeing with edge_obs, such that edges * observables wraps int64 to
    edge_obs.size (8 * (2**61 + 1) == 8 mod 2**64): the native graph_columns refuses it instead of
    reading past edge_obs, and the decoder builds as it does without the native module.
    """
    m = 8
    ints = lambda x: np.asarray(x, dtype=np.int64)
    edges = dict(edge_u=ints(range(m)), edge_cu=ints([1] * m), edge_v=ints([-1] * m), edge_cv=ints([1] * m),
                 edge_obs=np.zeros((m, 1), dtype=np.int64), edge_weight=np.ones(m))
    from sdim._backend import _native
    native = _native()
    if native is not None and hasattr(native, "graph_columns"):
        e = edges
        assert native.graph_columns(e["edge_u"], e["edge_cu"], e["edge_v"], e["edge_cv"], e["edge_weight"],
                                    e["edge_obs"], m, 2 ** 61 + 1, True, 2.0 ** 24 - 1) is None
    compiled = CompiledMatchingDecoder(dimension=2, num_detectors=m, num_observables=2 ** 61 + 1, **edges)
    assert compiled._num_nodes == m


# -- the fast setting ------------------------------------------------------------------------------

def grid_decoders(rows: int, cols: int, seed: int, spread: bool) -> tuple:
    """
    The default and the fast decoder at q = 2 on a rows x cols grid of detectors, with boundary
    edges on the first and last column. Observable 0 is on the left boundary edges, observable 1
    on a random third of the edges. The weights are 1 or 2, so that corrections of equal weight
    are common, or with `spread`, random integers from 1000 to 59999.
    """
    rng = np.random.default_rng(seed)
    pairs, left = [], []
    for i in range(rows):
        for j in range(cols):
            n = i * cols + j
            if j + 1 < cols:
                pairs.append((n, n + 1))
            if i + 1 < rows:
                pairs.append((n, n + cols))
            if j in (0, cols - 1):
                pairs.append((n, -1))
                left.append(j == 0)
    uv = np.array(pairs, dtype=np.int64)
    m = len(uv)
    obs = np.zeros((m, 2), dtype=np.int64)
    obs[np.flatnonzero(uv[:, 1] < 0)[left], 0] = 1
    obs[rng.random(m) < 0.3, 1] = 1
    weights = rng.integers(1000, 60000, size=m) if spread else rng.integers(1, 3, size=m)
    edges = dict(dimension=2, num_detectors=rows * cols, num_observables=2, edge_u=uv[:, 0],
                 edge_cu=np.ones(m, dtype=np.int64), edge_v=uv[:, 1],
                 edge_cv=(uv[:, 1] >= 0).astype(np.int64), edge_obs=obs,
                 edge_weight=weights.astype(np.float64))
    return CompiledMatchingDecoder(**edges), CompiledMatchingDecoder(**edges, fast=True)


def minimum_weight_observables(compiled: CompiledMatchingDecoder) -> tuple[np.ndarray, list[set]]:
    """
    Every syndrome the decoder's edges make (bit n for detector n), with the observables (bit o
    for observable o) of each of its corrections of minimum weight, from every set of edges.
    """
    m = len(compiled.edge_u)
    subsets = np.arange(1 << m, dtype=np.int64)
    syndrome, observables, weight = (np.zeros_like(subsets) for _ in range(3))
    for k in range(m):
        used = (subsets >> k) & 1
        u, v = int(compiled.edge_u[k]), int(compiled.edge_v[k])
        syndrome ^= used * ((1 << u) | (1 << v if v >= 0 else 0))
        observables ^= used * int(compiled.edge_obs[k] @ [1, 2])
        weight += used * int(compiled.edge_weight[k])
    syndromes, which = np.unique(syndrome, return_inverse=True)
    least = np.full(len(syndromes), weight.max())
    np.minimum.at(least, which, weight)
    best = weight == least[which]
    classes = [set() for _ in syndromes]
    for s, o in np.unique(np.stack([which[best], observables[best]]), axis=1).T.tolist():
        classes[s].add(o)
    return syndromes, classes


def test_fast_changes_only_predictions_between_corrections_of_minimum_weight():
    """
    Every syndrome of small graphs, against all of its corrections. Both settings predict the
    observables of a correction of minimum weight, and they agree wherever all such corrections
    have the same observables. With weights 1 and 2, many syndromes have corrections of minimum
    weight with different observables (on which the settings may disagree). With spread weights
    none has, and the settings agree on every syndrome.
    """
    for spread in (False, True):
        tied = 0
        for seed in range(6):
            rows, cols = (3, 3) if seed % 2 else (2, 4)
            default, fast = grid_decoders(rows, cols, seed, spread)
            assert default._batch and fast._batch
            syndromes, classes = minimum_weight_observables(default)
            detections = (syndromes[:, None] >> np.arange(rows * cols)) & 1
            expected = default.decode_shots(detections) @ [1, 2]
            got = fast.decode_shots(detections) @ [1, 2]
            for s, best in enumerate(classes):
                assert expected[s] in best and got[s] in best
                if len(best) == 1:
                    assert got[s] == expected[s]
            tied += sum(len(best) > 1 for best in classes)
        assert tied == 0 if spread else tied > 300


def adjacency(compiled: CompiledMatchingDecoder) -> defaultdict:
    """Each node's edges, as (other end, integer weight, observables with bit o for observable o)."""
    adjacent = defaultdict(list)
    masks = (np.asarray(compiled.edge_obs) % 2 @ [1, 2]).tolist()
    for u, v, w, mask in zip(compiled.edge_u.tolist(), compiled.edge_v.tolist(),
                             compiled.edge_weight.astype(np.int64).tolist(), masks):
        adjacent[u].append((v, w, mask))
        adjacent[v].append((u, w, mask))
    return adjacent


def shortest_path_observables(adjacent: defaultdict, x: int, y: int) -> tuple[int, set]:
    """
    The length of the shortest paths from detector x to y (-1: the boundary) on the edges of
    `adjacency`, with the observables of each of them (bit o for observable o).
    """
    distance = {(x, 0): 0}
    queue = [(0, x, 0)]
    shortest, found = None, set()
    while queue:
        dist, n, mask = heapq.heappop(queue)
        if distance[n, mask] < dist or (shortest is not None and dist > shortest):
            continue
        if n == y:
            shortest = dist
            found.add(mask)
        elif n >= 0:                        # no path goes through the boundary
            for other, w, m in adjacent[n]:
                if dist + w < distance.get((other, mask ^ m), dist + w + 1):
                    distance[other, mask ^ m] = dist + w
                    heapq.heappush(queue, (dist + w, other, mask ^ m))
    return shortest, found


@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_fast_differs_only_between_paths_of_equal_weight(code):
    """
    On the hand-built graphs at q = 2, whose weights tie often: PyMatching reports the same
    matching weight with both settings on every shot. Where the predictions differ, both settings
    matched the same pairs of detection events, that weight is the sum of the pairs' shortest
    distances, and each prediction is a sum over the pairs of the observables of a shortest path
    between them. So both are predictions of corrections of minimum weight.
    """
    seed = 7 + (code == "surface")
    default, fast = hand_built(code, 2, seed), hand_built(code, 2, seed, fast=True)
    detections = hand_built_faults(default, 20_000, seed=11)
    detections = detections[detections[:, -3:].sum(axis=1) % 2 == 0]   # all can be matched
    expected = default.decode_shots(detections)
    got = fast.decode_shots(detections)
    fired = (detections[:, :default._num_nodes] * default._matchable).astype(np.uint8)
    adjacent = adjacency(default)
    _, weight = default._matching.decode_batch(fired, return_weights=True)
    np.testing.assert_array_equal(fast._matching.decode_batch(fired, return_weights=True)[1], weight)
    for s in np.flatnonzero(np.any(got != expected, axis=1)):
        pairs = default._matching.decode_to_matched_dets_array(fired[s])
        np.testing.assert_array_equal(fast._matching.decode_to_matched_dets_array(fired[s]), pairs)
        total, reachable = 0, {0}
        for x, y in pairs.tolist():
            length, masks = shortest_path_observables(adjacent, *((y, x) if x < 0 else (x, y)))
            total += length
            reachable = {a ^ b for a in reachable for b in masks}
        assert total == weight[s]
        assert expected[s] @ [1, 2] in reachable and got[s] @ [1, 2] in reachable


def test_fast_decodes_as_the_default_where_it_does_not_apply():
    """
    `fast` changes no prediction at q > 2, with more than 64 observables, or in
    decode_shots_with_lines, and compile_decoder_for_dem passes it on.
    """
    for d in (3, 65537):
        default, fast = hand_built("surface", d, seed=d % 1000), hand_built("surface", d, seed=d % 1000, fast=True)
        detections = hand_built_faults(default, 2000, seed=d % 997)
        np.testing.assert_array_equal(fast.decode_shots(detections), default.decode_shots(detections))

    small = hand_built("surface", 2, seed=8)
    obs = np.zeros((len(small.edge_u), 70), dtype=np.int64)
    obs[:, [0, 69]] = small.edge_obs
    edges = dict(dimension=2, num_detectors=small.num_detectors, num_observables=70,
                 edge_u=small.edge_u, edge_cu=small.edge_cu, edge_v=small.edge_v,
                 edge_cv=small.edge_cv, edge_obs=obs, edge_weight=small.edge_weight)
    default, fast = CompiledMatchingDecoder(**edges), CompiledMatchingDecoder(**edges, fast=True)
    assert default._batch and fast._batch
    detections = hand_built_faults(small, 20_000, seed=11)
    detections = detections[detections[:, -3:].sum(axis=1) % 2 == 0]
    expected = default.decode_shots(detections)
    np.testing.assert_array_equal(expected[:, [0, 69]], small.decode_shots(detections))
    np.testing.assert_array_equal(fast.decode_shots(detections), expected)

    default, dem = decoder_for("surface", 2)
    fast = MatchingDecoder(matching_passes=PASSES, fast=True).compile_decoder_for_dem(dem)
    assert fast.fast and not default.fast
    detections, _ = dem.sample(5000, seed=2)
    np.testing.assert_array_equal(fast.decode_shots_with_lines(detections)[0],
                                  default.decode_shots(detections))


def test_fast_enters_the_settings_only_when_set(tmp_path):
    """
    The default keeps the settings, and so the fingerprint and the results rows, it had before
    `fast` existed. True is recorded in the rows, which are never summed with the default's. A
    pickle keeps the setting, and one from before the setting existed decodes as the default.
    """
    assert MatchingDecoder().params == {"hyperedges": "decompose", "matching_passes": 4, "edges": "auto"}
    assert MatchingDecoder(fast=False).fingerprint() == MatchingDecoder().fingerprint()
    assert MatchingDecoder(fast=np.True_).params == {**MatchingDecoder().params, "fast": True}
    assert MatchingDecoder(fast=True).fingerprint() != MatchingDecoder().fingerprint()
    for bad in (1, "yes", None):
        with pytest.raises(ValueError, match="fast must be True or False"):
            MatchingDecoder(fast=bad)

    circuit = repetition_circuit(d=2)
    path = tmp_path / "results.jsonl"
    (stats,) = collect(tasks=[Task(circuit, "pymatching")], num_workers=0, max_shots=64,
                       save_resume_filepath=path)
    assert "fast" not in stats.decoder_settings
    fast = {"pymatching": MatchingDecoder(fast=True)}
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(tasks=[Task(circuit, "pymatching")], num_workers=0, max_shots=128,
                save_resume_filepath=path, custom_decoders=fast)
    (stats,) = collect(tasks=[Task(circuit, "pymatching")], num_workers=0, max_shots=64,
                       save_resume_filepath=tmp_path / "fast.jsonl", custom_decoders=fast)
    assert stats.decoder_settings["fast"] is True
    assert all(json.loads(row)["decoder_settings"]["fast"] is True
               for row in (tmp_path / "fast.jsonl").read_text().splitlines())

    compiled = hand_built("surface", 2, seed=8, fast=True)
    detections = hand_built_faults(compiled, 20_000, seed=11)
    detections = detections[detections[:, -3:].sum(axis=1) % 2 == 0]
    again = pickle.loads(pickle.dumps(compiled))
    assert again.fast
    np.testing.assert_array_equal(again.decode_shots(detections), compiled.decode_shots(detections))
    del compiled.__dict__["fast"]
    old = pickle.loads(pickle.dumps(compiled))
    assert not old.fast
    np.testing.assert_array_equal(old.decode_shots(detections),
                                  hand_built("surface", 2, seed=8).decode_shots(detections))

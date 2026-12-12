"""
The matching edges built in numba (decoders/_matching_edges.py) against the Python walk of
`MatchingDecoder._edges_from_lines`, which is the oracle: equal arrays, bit for bit, and equal
predictions of the compiled decoders.
"""

import random

import numpy as np
import pytest

pytest.importorskip("pymatching")
from sdim import Circuit  # noqa: E402
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402
from shepherd.decoders import _matching_edges  # noqa: E402
from shepherd.decoders._matching_edges import matching_edge_arrays  # noqa: E402
from shepherd.decoders.edges import edge_model, resolve_edges  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import _MIN_Q, MatchingDecoder  # noqa: E402

LARGE = (65537, 1000003, 2147483629)


def _python_edges(dem, edges, hyperedges):
    decoder = MatchingDecoder(hyperedges=hyperedges, edges=edges)
    lines = edge_model(dem, resolve_edges(edges, dem))
    return decoder._edges_from_lines(lines, dem.dimension, dem.num_detectors, dem.num_observables)


def _assert_same(fast, slow):
    assert len(fast) == len(slow)
    for a, b in zip(fast[:-1], slow[:-1]):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    assert fast[-1] == slow[-1]


def _repetition_memory(n, d, p, rounds=3):
    """A repetition code memory with N1 after resets and N2 after every CNOT."""
    data, anc = list(range(n)), list(range(n, 2 * n - 1))
    c = Circuit(2 * n - 1, d)
    prev = None
    for r in range(rounds):
        c.add_gates("RESET", anc)
        c.add_gates("N1", anc, prob=p)
        for i, a in enumerate(anc):
            c.add_gate("CNOT", data[i], a)
            c.add_gate("N2", data[i], a, prob=p)
            c.add_gate("CNOT_INV", data[i + 1], a)
            c.add_gate("N2", data[i + 1], a, prob=p)
        c.add_gates("N1", anc, prob=p)
        c.add_gates("M", anc)
        for i in range(n - 1):
            expr = f"rec[{-(n - 1) + i}]" if prev is None else f"rec[{-(n - 1) + i}] - rec[{-2 * (n - 1) + i}]"
            c.add_gate("DETECTOR", expr=expr)
        prev = True
    c.add_gates("M", data)
    for i in range(n - 1):
        c.add_gate("DETECTOR", expr=f"rec[{-n + i}] - rec[{-n + i + 1}] - rec[{-n - (n - 1) + i}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _random_model(rng, d):
    nd = rng.randint(1, 8)
    no = rng.randint(0, 3)
    mechs = []
    for _ in range(rng.randint(1, 12)):
        gens = []
        for _ in range(rng.randint(1, 3)):
            gens.append({t: rng.randrange(d) for t in rng.sample(range(nd + no), rng.randint(0, min(4, nd + no)))})
        p = rng.choice([rng.random() * 0.1, rng.random() * 0.5, 0.0, 1.0])
        mechs.append(ErrorMechanism(p, gens, "m"))
    return DetectorErrorModel(d, nd, no, mechs)


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_random_models_give_the_python_edges(d):
    """Random models, every edge source and hyperedge mode: the same arrays, or a fallback."""
    rng = random.Random(d)
    fast_runs = 0
    for _ in range(400):
        dem = _random_model(rng, d)
        for edges in ("generators", "lines"):
            for hyperedges in ("decompose", "drop", "raise"):
                try:
                    slow = _python_edges(dem, edges, hyperedges)
                except ValueError:
                    slow = None
                fast = matching_edge_arrays(dem, resolve_edges(edges, dem), hyperedges, _MIN_Q)
                if fast is None:
                    continue
                assert slow is not None
                _assert_same(fast, slow)
                fast_runs += 1
    assert fast_runs > 1000


@pytest.mark.parametrize("d", (2, 3, 5))
@pytest.mark.parametrize("edges", ("generators", "lines"))
def test_circuits_with_hyperedges_give_the_python_edges(d, edges):
    """A repetition code memory, whose lines include hyperedges that split into edges."""
    dem = DetectorErrorModel.from_circuit(_repetition_memory(4, d, 0.01))
    for hyperedges in ("decompose", "drop", "raise"):
        fast = matching_edge_arrays(dem, resolve_edges(edges, dem), hyperedges, _MIN_Q)
        if fast is None:
            # Only "raise" may fall back, when a hyperedge has no split.
            assert hyperedges == "raise"
            with pytest.raises(ValueError):
                _python_edges(dem, edges, hyperedges)
            continue
        _assert_same(fast, _python_edges(dem, edges, hyperedges))


@pytest.mark.parametrize("d", LARGE)
def test_large_dimensions_give_the_python_edges(d):
    """Generators at large q: no cost in q, the same arrays."""
    dem = DetectorErrorModel.from_circuit(_repetition_memory(5, d, 0.01))
    fast = matching_edge_arrays(dem, "generators", "decompose", _MIN_Q)
    assert fast is not None
    _assert_same(fast, _python_edges(dem, "generators", "decompose"))


@pytest.mark.parametrize("d", (2, 3, 65537))
def test_compiled_decoders_predict_the_same(d, monkeypatch):
    """The decoder compiled from the numba edges predicts what the Python-built one predicts."""
    dem = DetectorErrorModel.from_circuit(_repetition_memory(5, d, 0.03))
    dets, obs = dem.compile_sampler(7).sample(500)
    fast = MatchingDecoder().compile_decoder_for_dem(dem)
    monkeypatch.setattr(
        "shepherd.decoders.pymatching_binarized_qudit_syndromes.matching_edge_arrays", lambda *args: None)
    slow = MatchingDecoder().compile_decoder_for_dem(dem)
    for name in ("edge_u", "edge_v", "edge_cu", "edge_cv", "edge_obs", "edge_weight"):
        assert np.asarray(getattr(fast, name)).tobytes() == np.asarray(getattr(slow, name)).tobytes()
    assert np.array_equal(fast.decode_shots(dets), slow.decode_shots(dets))


def test_bad_merge_falls_back_to_the_python_error():
    """Two lines of one key, one with probability above 1: the Python walk raises as before."""
    dem = DetectorErrorModel(2, 2, 0, [ErrorMechanism(0.1, [{0: 1, 1: 1}]), ErrorMechanism(1.5, [{0: 1, 1: 1}])])
    assert matching_edge_arrays(dem, "generators", "decompose", _MIN_Q) is None
    with pytest.raises(ValueError, match="cannot merge a mechanism with probability 1.5"):
        MatchingDecoder(edges="generators").compile_decoder_for_dem(dem)


def test_tables_and_non_float_probabilities_fall_back():
    """A model with an int probability, or a table mechanism, is built by the Python walk."""
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0, [{0: 1, 1: 2}])])
    assert _matching_edges._lines(dem, "generators") is None
    assert MatchingDecoder(edges="generators").compile_decoder_for_dem(dem).edge_u.tolist() == [0]


# a + b - a * b is exactly the midpoint between 1/2 and its successor: `_merge_certified` cannot
# round it with certainty and leaves it to the Python walk, which rounds the exact ratio to even.
_TIE = (0.5, 2.0 ** -53)


def _edges_of_merged(dem, merged_mechs):
    """The Python walk's edges for `dem` with its mechanisms replaced by `merged_mechs`."""
    other = DetectorErrorModel(dem.dimension, dem.num_detectors, dem.num_observables, merged_mechs)
    return _python_edges(other, "generators", "decompose")


def test_uncertified_merge_of_two_lines_falls_back_to_the_exact_merge():
    from sdim.dem import _merge_pair
    a, b = _TIE
    assert _merge_pair(a, b) == 0.5
    dem = DetectorErrorModel(2, 2, 0, [ErrorMechanism(a, [{0: 1, 1: 1}]), ErrorMechanism(b, [{0: 1, 1: 1}])])
    assert matching_edge_arrays(dem, "generators", "decompose", _MIN_Q) is None
    compiled = MatchingDecoder(edges="generators").compile_decoder_for_dem(dem)
    expected = _edges_of_merged(dem, [ErrorMechanism(0.5, [{0: 1, 1: 1}])])
    assert np.asarray(compiled.edge_weight).tobytes() == np.asarray(expected[5]).tobytes()


def test_uncertified_merge_in_a_hyperedge_split_falls_back(monkeypatch):
    """The split of {0, 1, 2} into {0, 1} and {2} merges into the key {0, 1}: a tie there falls back."""
    a, b = _TIE
    dem = DetectorErrorModel(2, 3, 0, [ErrorMechanism(a, [{0: 1, 1: 1}]), ErrorMechanism(0.01, [{2: 1}]),
                                       ErrorMechanism(b, [{0: 1, 1: 1, 2: 1}])])
    statuses = []
    split = _matching_edges._split_hyperedges

    def spy(*args):
        out = split(*args)
        statuses.append(out[0])
        return out
    monkeypatch.setattr(_matching_edges, "_split_hyperedges", spy)
    assert matching_edge_arrays(dem, "generators", "decompose", _MIN_Q) is None
    assert statuses == [_matching_edges._EXACT_MERGE]
    slow = _python_edges(dem, "generators", "decompose")
    # The same model with b off the tie runs in numba and gives the Python walk's arrays.
    near = DetectorErrorModel(2, 3, 0, [ErrorMechanism(a, [{0: 1, 1: 1}]), ErrorMechanism(0.01, [{2: 1}]),
                                        ErrorMechanism(0.001, [{0: 1, 1: 1, 2: 1}])])
    statuses.clear()
    _assert_same(matching_edge_arrays(near, "generators", "decompose", _MIN_Q),
                 _python_edges(near, "generators", "decompose"))
    assert statuses == [_matching_edges._OK]
    assert slow[5].tolist() != _python_edges(near, "generators", "decompose")[5].tolist()


@pytest.mark.parametrize("d", (2, 3))
def test_random_probabilities_merge_alike_in_numba_and_python(d):
    """Many lines of a few keys, with probabilities over the whole range: equal arrays bit for bit."""
    rng = random.Random(100 + d)
    fast_runs = 0
    for _ in range(200):
        mechs = []
        for _ in range(rng.randint(2, 30)):
            gen = {t: rng.randrange(1, d) for t in rng.sample(range(3), rng.randint(1, 3))}
            p = rng.choice([rng.random(), rng.random() * 1e-3, 2.0 ** -rng.randint(1, 300) * rng.random(),
                            1.0 - 2.0 ** -rng.randint(1, 52) * rng.random()])
            mechs.append(ErrorMechanism(p, [gen], "m"))
        dem = DetectorErrorModel(d, 3, 0, mechs)
        fast = matching_edge_arrays(dem, "generators", "decompose", _MIN_Q)
        if fast is None:
            continue
        _assert_same(fast, _python_edges(dem, "generators", "decompose"))
        fast_runs += 1
    assert fast_runs > 150


def test_merge_kernels_have_no_libm_calls(monkeypatch):
    """Compiled afresh, the two merging kernels call no log or exp and fuse no multiply-add."""
    import numba
    if not hasattr(_matching_edges._merged_edge_keys, "py_func"):
        pytest.skip("numba JIT is disabled")
    kernels = {}
    for name in ("_merged_edge_keys", "_split_hyperedges"):
        kernels[name] = numba.njit(cache=False)(getattr(_matching_edges, name).py_func)
        monkeypatch.setattr(_matching_edges, name, kernels[name])
    dem = DetectorErrorModel(2, 3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 1}]), ErrorMechanism(0.01, [{2: 1}]),
                                       ErrorMechanism(0.2, [{0: 1, 1: 1, 2: 1}]), ErrorMechanism(0.3, [{2: 1}])])
    assert matching_edge_arrays(dem, "generators", "decompose", _MIN_Q) is not None
    for kernel in kernels.values():
        for ir in kernel.inspect_llvm().values():
            lowered = ir.lower()
            for name in ("log1p", "expm1", "@log", "@exp", "llvm.log", "llvm.exp", "fmuladd", "llvm.fma"):
                assert name not in lowered, name
        for asm in kernel.inspect_asm().values():
            assert "fmadd" not in asm.lower()

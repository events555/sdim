"""
The window decoding prototype (`shepherd.decoders._window`).

The graph it repeats must be the graph of the long experiment, one window over everything must
decode like the whole graph, and windows must still correct every single fault, which a distance 3
code allows. `benchmarks/bench_window_decoding.py` measures logical error rates.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel  # noqa: E402

from shepherd.benchmarking.ler import z_memory_circuit  # noqa: E402
from shepherd.codes.css import repetition_code, surface_code  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders._window import Rounds, WindowDecoder, edge_rounds  # noqa: E402

CASES = [("pymatching", 2, surface_code), ("union_find", 2, surface_code), ("union_find", 3, surface_code),
         ("union_find", 65537, repetition_code), ("pymatching", 3, repetition_code)]


def _model(code, q, rounds, distance=3, p=0.004):
    return DetectorErrorModel.from_circuit(z_memory_circuit(code(distance, q), p=p, rounds=rounds))


def _layout(code, q):
    """The detectors of the first round, of each round between, and of the last, from three models."""
    sizes = [_model(code, q, rounds).num_detectors for rounds in (4, 5, 6)]
    middle = sizes[1] - sizes[0]
    assert sizes[2] - sizes[1] == middle
    ends = sizes[0] - 3 * middle
    for first in range(1, ends):
        try:
            edge_rounds(Decoder.create("union_find").compile_decoder_for_dem(_model(code, q, 12)),
                        (first, middle, ends - first))
        except ValueError:
            continue
        return first, middle, ends - first
    raise AssertionError("no layout repeats")


def _compiled(name, code, q, rounds):
    dem = _model(code, q, rounds)
    return dem, Decoder.create(name).compile_decoder_for_dem(dem)


@pytest.mark.parametrize("name, q, code", CASES)
def test_the_repeated_graph_is_the_graph_of_the_long_experiment(name, q, code):
    layout = _layout(code, q)
    short = edge_rounds(_compiled(name, code, q, 12)[1], layout)
    for rounds in (9, 14, 23):
        long = edge_rounds(_compiled(name, code, q, rounds)[1], layout)
        assert list(short.items(0, long.short, long.short)) == list(long.items(0, long.short, long.short))


@pytest.mark.parametrize("name, q, code", CASES)
def test_one_window_over_everything_is_the_whole_graph(name, q, code):
    dem, compiled = _compiled(name, code, q, 12)
    windows = WindowDecoder(compiled, _layout(code, q), commit=100, buffer=3)
    detections = np.asarray(dem.compile_sampler(3).sample(300)[0])
    whole = windows.whole(windows.rounds_of(dem.num_detectors))
    assert np.array_equal(windows.decode_shots(detections), whole.decode_shots(detections))


@pytest.mark.parametrize("commit", (1, 2, 5))
@pytest.mark.parametrize("name, q, code", CASES)
def test_windows_correct_every_single_fault(name, q, code, commit):
    compiled = _compiled(name, code, q, 12)[1]
    windows = WindowDecoder(compiled, _layout(code, q), commit=commit, buffer=3)
    long = _model(code, q, 17)
    nd = long.num_detectors
    rows = [vector for m in long.mechanisms for vector in m.generators]
    detections = np.zeros((len(rows), nd), dtype=np.int64)
    observables = np.zeros((len(rows), long.num_observables), dtype=np.int64)
    for k, vector in enumerate(rows):
        for t, c in vector.items():
            (detections if t < nd else observables)[k, t if t < nd else t - nd] = c % q
    assert np.array_equal(windows.decode_shots(detections), observables)


def test_error_rate_stays_with_the_whole_graph():
    dem, compiled = _compiled("pymatching", surface_code, 2, 40)
    windows = WindowDecoder(compiled, _layout(surface_code, 2), commit=6, buffer=6)
    detections, observables = (np.asarray(a) for a in dem.compile_sampler(11).sample(20000))
    a, b = windows.decode_shots(detections), compiled.decode_shots(detections)
    # The shots that only one of the two gets wrong are few and fall on both sides.
    only = [int(((x != observables) & (y == observables)).sum()) for x, y in ((a, b), (b, a))]
    assert (b != observables).any() and sum(only) < 100
    assert abs(only[0] - only[1]) <= 4 * max(1, sum(only)) ** 0.5


def test_arguments_are_checked():
    dem, compiled = _compiled("pymatching", surface_code, 2, 12)
    layout = _layout(surface_code, 2)
    for commit, buffer in ((0, 3), (3, 0)):
        with pytest.raises(ValueError, match="commit must be at least 1"):
            WindowDecoder(compiled, layout, commit, buffer)
    with pytest.raises(ValueError, match="are not rounds of"):
        WindowDecoder(compiled, (layout[0] + 1, layout[1], layout[2]), 3, 3)
    windows = WindowDecoder(compiled, layout, 3, 3)
    with pytest.raises(ValueError, match="are not rounds of"):
        windows.decode_shots(np.zeros((1, dem.num_detectors + 1), dtype=np.int64))
    with pytest.raises(ValueError, match="do not repeat"):
        Rounds([(k, [{k: 1}]) for k in range(20)], (2, 2, 2), 20)

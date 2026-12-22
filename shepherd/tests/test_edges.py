"""
Tests for the `edges` setting of the "union_find" and "pymatching" decoders.

"lines" builds edges from `dem.to_lines()`, "generators" from `dem.to_generator_lines()`. For
"pymatching", "auto" picks "lines" when no mechanism makes more lines than a cap. For
"union_find", "auto" is "generators" at every q. The checks:
  * "auto" of "pymatching" below the cap is "lines", array for array and prediction for
    prediction, and "auto" of "union_find" is "generators" in the same way,
  * the largest line count of a mechanism is computed without expanding anything, agrees with
    an enumeration, and does not depend on the distance,
  * with "generators" both decoders still correct every single edge fault exactly, and their
    logical error rate on a surface code stays close to the one with "lines" at q = 3, 5, 7, 17,
  * at q = 65537, 1000003 and 2147483629 the decoders compile in seconds, their size is the same
    at all three, and "pymatching" decodes in seconds,
  * the resolved choice is written on the compiled decoder and into every results row,
  * a model with table mechanisms (general Pauli channels) compiles and decodes under every
    setting, at q = 3 and at large q, and the decoders record `approximate_tables`, while a
    model without them decodes as it did before and records nothing new.
"""

from __future__ import annotations

import itertools
import json
import math
import pickle
import time

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
import sdim.dem as dem_module  # noqa: E402
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

from shepherd.benchmarking.ler import LogicalErrorRate  # noqa: E402
from shepherd.codes.css import surface_code  # noqa: E402
from shepherd.collect import collect  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import edges as edges_module  # noqa: E402
from shepherd.decoders.edges import edge_model, largest_mechanism_lines, resolve_edges  # noqa: E402
from shepherd.decoders.union_find import QuditUnionFindDecoder  # noqa: E402
from shepherd.noise_model import NoiseModel  # noqa: E402
from shepherd.stats import TaskStats, read_stats_file  # noqa: E402
from shepherd.task import Task  # noqa: E402

from _timing import time_budget  # noqa: E402

try:
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
except ImportError:
    MatchingDecoder = None

needs_pymatching = pytest.mark.skipif(MatchingDecoder is None, reason="PyMatching is not installed")

LARGE = (65537, 1000003, 2147483629)
_circuits: dict = {}
_dems: dict = {}


def _circuit(q, L=3, p=0.003):
    key = (q, L, p)
    if key not in _circuits:
        clean = LogicalErrorRate(q, rounds="d").build(surface_code(L, q))
        _circuits[key] = NoiseModel.circuit_level(q, p, two_qudit="N2").apply(clean)
    return _circuits[key]


def _dem(q, L=3, p=0.003):
    key = (q, L, p)
    if key not in _dems:
        _dems[key] = DetectorErrorModel.from_circuit(_circuit(q, L, p))
    return _dems[key]


def _decoder(name, **settings):
    if name == "pymatching" and MatchingDecoder is None:
        pytest.skip("PyMatching is not installed")
    return Decoder.create(name, **settings)


def _arrays(compiled):
    """Everything a compiled decoder was built with, as comparable values."""
    state = compiled.__getstate__()
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in state.items()}


def _error_rate(compiled, dem, shots, seed):
    det, obs = dem.compile_sampler(seed=seed).sample(shots)
    pred = np.asarray(compiled.decode_shots(det))
    return float(((pred - obs) % dem.dimension != 0).any(axis=1).mean())


# ------------------------------------------------------------------ setting
@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_edges_setting_is_validated(name):
    cls = type(_decoder(name))
    for bad in ("line", "", None, 3, "AUTO"):
        with pytest.raises(ValueError, match="edges must be one of"):
            cls(edges=bad)
    assert cls().edges == "auto" and cls().params["edges"] == "auto"
    for mode in ("auto", "lines", "generators"):
        assert cls(edges=mode).params["edges"] == mode
    # The setting is part of the fingerprint, so each choice has its own cache entries.
    assert len({cls(edges=m).fingerprint() for m in ("auto", "lines", "generators")}) == 3


def test_largest_mechanism_lines_matches_enumeration():
    for q in (2, 3, 5, 7):
        for ranks in ((1,), (1, 2), (2, 3, 1), (4, 1, 0), ()):
            mechs = [ErrorMechanism(0.01, [{j: 1} for j in range(k)]) for k in ranks]
            dem = DetectorErrorModel(q, 4, 0, mechs)
            largest = 0
            for m in mechs:
                points = set()
                for a in itertools.product(range(q), repeat=m.rank):
                    if any(a):
                        inv = pow(next(x for x in a if x), -1, q)
                        points.add(tuple(x * inv % q for x in a))
                largest = max(largest, len(points))
                # to_lines makes exactly this many lines from the mechanism alone.
                assert len(DetectorErrorModel(q, 4, 0, [m]).to_lines().mechanisms) == len(points)
            assert largest_mechanism_lines(dem) == largest


def test_largest_mechanism_lines_does_not_expand_at_large_q():
    q = 2147483629
    mechs = [ErrorMechanism(0.01, [{j: 1} for j in range(1 + i % 4)]) for i in range(1000)]
    dem = DetectorErrorModel(q, 4, 0, mechs)
    start = time.perf_counter()
    largest = largest_mechanism_lines(dem)
    assert time.perf_counter() - start < 0.5
    assert largest == q ** 3 + q ** 2 + q + 1                 # exact, in Python ints
    assert resolve_edges("auto", dem) == "generators"
    assert resolve_edges("lines", dem) == "lines"
    with pytest.raises(ValueError, match="edges must be one of"):
        resolve_edges("both", dem)
    with pytest.raises(ValueError, match="edges must resolve"):
        edge_model(dem, "auto")


def test_auto_switches_at_the_cap(monkeypatch):
    dem = _dem(3)
    assert max(m.rank for m in dem.mechanisms) == 2
    assert largest_mechanism_lines(dem) == 4
    assert resolve_edges("auto", dem) == "lines"
    assert resolve_edges("auto", dem, max_lines_per_mechanism=4) == "lines"
    assert resolve_edges("auto", dem, max_lines_per_mechanism=3) == "generators"
    monkeypatch.setattr(edges_module, "AUTO_MAX_LINES_PER_MECHANISM", 3)
    assert resolve_edges("auto", dem) == "generators"
    decoder = QuditUnionFindDecoder()
    assert decoder.resolved_params(dem) == {"max_cluster_cells": 2 ** 14, "edges": "generators"}
    assert decoder.compile_decoder_for_dem(dem).edges == "generators"


def test_auto_cap_keeps_the_built_in_studies_on_lines():
    # Rank 2 is the largest rank the built-in studies produce, and 7 their largest q.
    assert edges_module.AUTO_MAX_LINES_PER_MECHANISM == 8
    for q, expected in ((2, "lines"), (3, "lines"), (5, "lines"), (7, "lines"), (11, "generators")):
        dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.01, [{0: 1}, {1: 1}])])
        assert resolve_edges("auto", dem) == expected
    rank3 = DetectorErrorModel(3, 3, 0, [ErrorMechanism(0.01, [{0: 1}, {1: 1}, {2: 1}])])
    assert resolve_edges("auto", rank3) == "generators"
    rank1 = DetectorErrorModel(2147483629, 3, 0, [ErrorMechanism(0.01, [{0: 1, 1: 5}])])
    assert resolve_edges("auto", rank1) == "lines"            # rank 1: the line itself, at any q


@pytest.mark.parametrize("q", [3, 5, 7, 17, 257])
def test_auto_does_not_depend_on_distance(q):
    # A distance sweep at fixed q must use one edge model from end to end.
    small, large = _dem(q, L=3), _dem(q, L=21)
    assert len(large.mechanisms) > 100 * len(small.mechanisms)
    expected = {"union_find": "generators", "pymatching": "lines" if q <= 7 else "generators"}
    for name in ("union_find", "pymatching"):
        decoder = _decoder(name)
        assert decoder.resolved_params(small)["edges"] == expected[name]
        assert decoder.resolved_params(large)["edges"] == expected[name]
    assert largest_mechanism_lines(small) == largest_mechanism_lines(large) == q + 1


# ------------------------------------------------- "auto" below the cap
@pytest.mark.parametrize("name", ["union_find", "pymatching"])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_auto_is_lines_below_the_cap(name, q):
    # For "union_find", "auto" is "generators" at every q, so there it is compared with that.
    dem = _dem(q)
    auto = _decoder(name).compile_decoder_for_dem(dem)
    lines = _decoder(name, edges="lines").compile_decoder_for_dem(dem)
    generators = _decoder(name, edges="generators").compile_decoder_for_dem(dem)
    same = generators if name == "union_find" else lines
    assert auto.edges == same.edges == ("generators" if name == "union_find" else "lines")
    assert lines.edges == "lines" and generators.edges == "generators"
    assert _arrays(auto) == _arrays(same)
    det, _ = dem.compile_sampler(seed=11).sample(300)
    assert np.array_equal(auto.decode_shots(det), same.decode_shots(det))
    assert _arrays(generators) != _arrays(lines)
    restored = pickle.loads(pickle.dumps(generators))
    assert restored.edges == "generators"
    assert np.array_equal(restored.decode_shots(det), generators.decode_shots(det))


# ------------------------------------------------- "generators", small q
@pytest.mark.parametrize("q", [3, 5, 7])
def test_union_find_generator_edges_are_the_basis(q):
    dem = _dem(q)
    nd = dem.num_detectors
    compiled = QuditUnionFindDecoder(edges="generators").compile_decoder_for_dem(dem)
    keys = set()
    for m in dem.to_generator_lines().mechanisms:
        dets = sorted((t, v) for t, v in m.generators[0].items() if t < nd)
        if dets:
            inv = pow(dets[0][1], -1, q)
            keys.add(tuple((t, v * inv % q) for t, v in dets))
    built = {tuple(zip(d, c)) for d, c in zip(compiled.edge_dets, compiled.edge_coefs)}
    assert built == keys
    lines = QuditUnionFindDecoder(edges="lines").compile_decoder_for_dem(dem)
    assert compiled.num_edges < lines.num_edges
    # Every edge alone is decoded to a correction that reproduces its syndrome.
    rng = np.random.default_rng(q)
    for e in rng.choice(compiled.num_edges, 60, replace=False).tolist():
        a = int(rng.integers(1, q))
        s = np.zeros(nd, dtype=np.int64)
        for t, c in zip(compiled.edge_dets[e], compiled.edge_coefs[e]):
            s[t] = a * c % q
        found, powers, complete = compiled.decode_correction(s)
        assert complete
        back = np.zeros(nd, dtype=np.int64)
        for k, pw in zip(found, powers.tolist()):
            for t, c in zip(compiled.edge_dets[k], compiled.edge_coefs[k]):
                back[t] = (back[t] + pw * c) % q
        assert np.array_equal(back, s)


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
@pytest.mark.parametrize("q", [3, 5, 7, 17])
def test_generators_logical_error_rate_is_close_to_lines(name, q):
    dem = _dem(q)
    shots = 1500 if name == "union_find" else 10000        # union-find is slow at q = 17
    rates = {}
    for mode in ("lines", "generators"):
        compiled = _decoder(name, edges=mode).compile_decoder_for_dem(dem)
        rates[mode] = _error_rate(compiled, dem, shots, seed=5)
    undecoded = float((dem.compile_sampler(seed=5).sample(shots)[1] != 0).any(axis=1).mean())
    assert rates["lines"] < undecoded
    assert rates["generators"] < undecoded
    # Generators may lose to lines (fewer edges), but not by much on the same shots.
    assert rates["generators"] <= 2.0 * rates["lines"] + 0.02


# ------------------------------------------------------------------ large q
@pytest.fixture(scope="module")
def large_dems():
    return {q: _dem(q) for q in LARGE}


@needs_pymatching
@pytest.mark.parametrize("q", LARGE)
def test_pymatching_compiles_and_decodes_at_large_q(q, large_dems):
    dem = large_dems[q]
    nd = dem.num_detectors
    decoder = MatchingDecoder()
    assert decoder.resolved_params(dem)["edges"] == "generators"
    start = time.perf_counter()
    compiled = decoder.compile_decoder_for_dem(dem)
    compile_seconds = time.perf_counter() - start
    assert compiled.edges == "generators"
    assert compile_seconds < 10.0
    shots = 20000
    det, obs = dem.compile_sampler(seed=7).sample(shots)
    start = time.perf_counter()
    pred = compiled.decode_shots(det)
    assert time.perf_counter() - start < 20.0
    # Matching on binarized syndromes gains little at large q (see the decoder's limitations),
    # with lines as with generators. It must still beat no decoding.
    rate = float(((pred - obs) % q != 0).any(axis=1).mean())
    undecoded = float((obs != 0).any(axis=1).mean())
    assert rate < undecoded
    # Exact law of one edge: a single edge at any power is decoded to its own observable shift.
    rng = np.random.default_rng(1)
    picks = rng.choice(len(compiled.edge_u), min(200, len(compiled.edge_u)), replace=False)
    powers = rng.integers(1, q, len(picks))
    syndromes = np.zeros((len(picks), nd), dtype=np.int64)
    expected = np.zeros((len(picks), dem.num_observables), dtype=np.int64)
    for row, (k, a) in enumerate(zip(picks.tolist(), powers.tolist())):
        syndromes[row, compiled.edge_u[k]] = a * int(compiled.edge_cu[k]) % q
        if compiled.edge_v[k] >= 0:
            syndromes[row, compiled.edge_v[k]] = a * int(compiled.edge_cv[k]) % q
        expected[row] = [a * int(c) % q for c in compiled.edge_obs[k]]
    assert np.array_equal(compiled.decode_shots(syndromes) % q, expected)
    # Two compilations agree on a fixed seed, and so does a pickled copy.
    again = MatchingDecoder(edges="generators").compile_decoder_for_dem(dem)
    assert _arrays(again) == _arrays(compiled)
    assert np.array_equal(pickle.loads(pickle.dumps(compiled)).decode_shots(det[:200]), pred[:200])
    if q == 2147483629:
        # "lines" is refused by to_lines here, which is why "auto" does not pick it.
        with pytest.raises(ValueError, match="lines for one mechanism"):
            MatchingDecoder(edges="lines").compile_decoder_for_dem(dem)


@pytest.mark.parametrize("q", LARGE)
def test_union_find_compiles_at_large_q(q, large_dems):
    dem = large_dems[q]
    decoder = QuditUnionFindDecoder()
    start = time.perf_counter()
    compiled = decoder.compile_decoder_for_dem(dem)
    assert time.perf_counter() - start < 10.0
    assert compiled.edges == "generators"
    assert decoder.resolved_params(dem) == {"max_cluster_cells": 2 ** 14, "edges": "generators"}
    assert compiled.num_edges <= sum(m.rank for m in dem.mechanisms)
    assert all(0 < c < q for coefs in compiled.edge_coefs for c in coefs)
    assert int(compiled.edge_obs.max()) < q


def _reproduces(compiled, syndrome, q):
    """(complete, whether the correction of decode_correction adds up to the syndrome), in Python ints."""
    found, powers, complete = compiled.decode_correction(syndrome)
    back = [0] * compiled.num_detectors
    for k, a in zip(found, powers.tolist()):
        for t, c in zip(compiled.edge_dets[k], compiled.edge_coefs[k]):
            back[t] = (back[t] + int(a) * int(c)) % q
    return complete, back == [int(x) % q for x in syndrome]


@pytest.mark.parametrize("q", LARGE)
def test_union_find_decodes_at_large_q(q, large_dems):
    dem = large_dems[q]
    nd = dem.num_detectors
    compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    assert compiled.edges == "generators"
    shots = 20000
    det, obs = dem.compile_sampler(seed=7).sample(shots)
    compiled.decode_shots(det[:8])                               # compile the kernel outside the timing
    start = time.perf_counter()
    pred = compiled.decode_shots(det)
    assert time.perf_counter() - start < 20.0
    assert pred.shape == obs.shape and int(pred.min()) >= 0 and int(pred.max()) < q
    rate = float(((pred - obs) % q != 0).any(axis=1).mean())
    undecoded = float((obs != 0).any(axis=1).mean())
    assert undecoded > 0.03
    assert rate < 0.25 * undecoded
    # The kernel against the Python reference, on the shots that fired.
    fired = np.flatnonzero(det.any(axis=1))[:400]
    assert len(fired) >= 200
    assert np.array_equal(compiled.decode_shots_reference(det[fired]), pred[fired])
    # Conservation: a complete correction adds up to its syndrome exactly.
    complete = 0
    for row in fired[:200].tolist():
        done, same = _reproduces(compiled, det[row], q)
        complete += done
        assert same or not done
    assert complete == 200
    # Exact law of one edge: any single edge at any power is decoded to its own observable shift.
    rng = np.random.default_rng(q % 1000)
    picks = rng.choice(compiled.num_edges, min(200, compiled.num_edges), replace=False).tolist()
    powers = rng.integers(1, q, len(picks)).tolist()
    syndromes = np.zeros((len(picks), nd), dtype=np.int64)
    expected = np.zeros((len(picks), dem.num_observables), dtype=np.int64)
    for row, (e, a) in enumerate(zip(picks, powers)):
        for t, c in zip(compiled.edge_dets[e], compiled.edge_coefs[e]):
            syndromes[row, t] = a * int(c) % q
        expected[row] = [a * int(c) % q for c in compiled.edge_obs[e]]
    assert np.array_equal(compiled.decode_shots(syndromes), expected)
    # A pickled copy and a second compilation decode the same.
    assert np.array_equal(pickle.loads(pickle.dumps(compiled)).decode_shots(det[:500]), pred[:500])
    again = QuditUnionFindDecoder(edges="generators").compile_decoder_for_dem(dem)
    assert np.array_equal(again.decode_shots(det[:500]), pred[:500])


def test_compiled_size_does_not_depend_on_q(large_dems):
    sizes = set()
    for q in LARGE:
        compiled = QuditUnionFindDecoder().compile_decoder_for_dem(large_dems[q])
        sizes.add((compiled.num_edges, sum(map(len, compiled.edge_dets))))
    assert len(sizes) == 1
    if MatchingDecoder is not None:
        counts = {len(MatchingDecoder().compile_decoder_for_dem(large_dems[q]).edge_u) for q in LARGE}
        assert len(counts) == 1


# ------------------------------------------------------------------ results
def test_collect_records_the_resolved_choice(tmp_path, monkeypatch):
    circuit = _circuit(3)
    path = tmp_path / "results.jsonl"
    task = Task(circuit, "pymatching", json_metadata={"q": 3})
    if MatchingDecoder is not None:
        lines = {"hyperedges": "decompose", "matching_passes": 4, "edges": "lines"}
        stats = collect(tasks=[task], num_workers=0, max_shots=64, save_resume_filepath=path)
        assert stats[0].decoder_settings == lines
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows and all(r["decoder_settings"] == lines for r in rows)
        assert read_stats_file(path)[task.strong_id()].decoder_settings == lines
        # Above the cap a task records "generators", under the same id: no setting is in it.
        monkeypatch.setattr(edges_module, "AUTO_MAX_LINES_PER_MECHANISM", 1)
        switched = Task(circuit, "pymatching", json_metadata={"q": 3})
        assert switched.strong_id() == task.strong_id()
        with pytest.raises(ValueError, match="was decoded with settings"):
            collect(tasks=[switched], num_workers=0, max_shots=128, save_resume_filepath=path)
    # "union_find" records "generators" at every q.
    other = tmp_path / "other.jsonl"
    uf = Task(circuit, "union_find", json_metadata={"q": 3})
    stats = collect(tasks=[uf], num_workers=0, max_shots=64, save_resume_filepath=other)
    assert stats[0].decoder_settings == {"max_cluster_cells": 2 ** 14, "edges": "generators"}
    assert all(json.loads(line)["decoder_settings"] == {"max_cluster_cells": 2 ** 14, "edges": "generators"}
               for line in other.read_text().splitlines())
    # A custom decoder object records its own settings.
    custom = QuditUnionFindDecoder(edges="generators")
    task2 = Task(circuit, "mine", json_metadata={"q": 3})
    stats = collect(tasks=[task2], num_workers=0, max_shots=64, custom_decoders={"mine": custom})
    assert stats[0].decoder_settings == {"max_cluster_cells": 2 ** 14, "edges": "generators"}


def test_rows_without_settings_still_read_and_resume(tmp_path):
    circuit = _circuit(3)
    task = Task(circuit, "none", json_metadata={"q": 3})
    path = tmp_path / "results.jsonl"
    old_row = {"strong_id": task.strong_id(), "decoder": "none", "json_metadata": {"q": 3},
               "shots": 32, "errors": 1, "discards": 0, "seconds": 0.1}
    path.write_text(json.dumps(old_row, sort_keys=True) + "\n")
    assert TaskStats.from_row(old_row).to_row() == old_row      # no new key for a decoder without settings
    stats = collect(tasks=[task], num_workers=0, max_shots=96, save_resume_filepath=path)
    assert stats[0].shots == 96 and stats[0].decoder_settings is None
    assert all("decoder_settings" not in json.loads(line) for line in path.read_text().splitlines())
    total = TaskStats("x", "union_find", decoder_settings={"edges": "lines"}) + TaskStats("x", "union_find", shots=3)
    assert total.decoder_settings == {"edges": "lines"} and total.shots == 3


# ------------------------------------------------------------------ task ids
def _id_before_the_setting(task, version):
    """The strong_id as task.py computed it before the `edges` setting existed, which is how it
    computes it again now that no decoder setting is part of it."""
    import hashlib
    payload = {"schema": "shepherd-task-v2", "dem": str(task.dem()), "decoder": task.decoder,
               "decoder_version": version, "postselection": list(task.postselection),
               "json_metadata": task.json_metadata}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("name", ["union_find", "pymatching", "none"])
@pytest.mark.parametrize("q", [3, 7])
def test_lines_keeps_the_task_id(name, q):
    if name == "pymatching" and MatchingDecoder is None:
        pytest.skip("PyMatching is not installed")
    task = Task(_circuit(q), name, json_metadata={"q": q})
    assert task.strong_id() == _id_before_the_setting(task, Decoder.lookup(name).version)


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_generators_gets_the_same_task_id(name, monkeypatch):
    # No decoder setting is part of the id. The rows record the edge model instead, and the
    # versions moved, so results decoded on lines by the earlier versions keep their own ids.
    if name == "pymatching" and MatchingDecoder is None:
        pytest.skip("PyMatching is not installed")
    version = Decoder.lookup(name).version
    task = Task(_circuit(17), name, json_metadata={"q": 17})
    assert Decoder.create(name).resolved_params(task.dem())["edges"] == "generators"
    assert task.strong_id() == _id_before_the_setting(task, version)
    assert task.strong_id() != _id_before_the_setting(task, version - 1)
    monkeypatch.setattr(edges_module, "AUTO_MAX_LINES_PER_MECHANISM", 10 ** 6)
    on_cap = Task(_circuit(17), name, json_metadata={"q": 17})
    assert on_cap.strong_id() == task.strong_id()
    # A decoder without the setting is not affected by any of this.
    plain = Task(_circuit(17), "none", json_metadata={"q": 17})
    assert plain.strong_id() == _id_before_the_setting(plain, Decoder.lookup("none").version)


def test_rows_with_different_settings_are_not_mixed(tmp_path):
    circuit = _circuit(3)
    path = tmp_path / "results.jsonl"
    task = Task(circuit, "mine", json_metadata={"q": 3})
    collect(tasks=[task], num_workers=0, max_shots=64, save_resume_filepath=path,
            custom_decoders={"mine": QuditUnionFindDecoder(edges="lines")})
    # The same name with another setting has the same id (a custom name is hashed as it is).
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(tasks=[task], num_workers=0, max_shots=128, save_resume_filepath=path,
                custom_decoders={"mine": QuditUnionFindDecoder(edges="generators")})
    assert read_stats_file(path)[task.strong_id()].shots == 64          # nothing was appended
    # Summing rows of one id with different settings is refused too.
    row = json.loads(path.read_text().splitlines()[0])
    with path.open("a") as f:
        f.write(json.dumps({**row, "decoder_settings": {"edges": "generators"}}, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="different decoder settings"):
        read_stats_file(path)


def test_a_setting_without_effect_on_predictions_may_differ(tmp_path):
    # max_cluster_cells changes no prediction (the decoder says so), so a results file written
    # with another budget resumes, and rows with different budgets sum. edges still must match.
    from shepherd.stats import same_settings, settings_without_effect

    assert QuditUnionFindDecoder.settings_without_effect_on_predictions == ("max_cluster_cells",)
    assert settings_without_effect("union_find") == ("max_cluster_cells",)
    assert settings_without_effect("none") == () and settings_without_effect("no such decoder") == ()
    old = {"max_cluster_cells": 2 ** 28, "edges": "generators"}
    new = {"max_cluster_cells": 2 ** 14, "edges": "generators"}
    assert not same_settings(old, new) and same_settings(old, new, ("max_cluster_cells",))
    assert same_settings({"edges": "generators"}, new, ("max_cluster_cells",))
    assert not same_settings({**old, "edges": "lines"}, new, ("max_cluster_cells",))

    circuit = _circuit(3)
    task = Task(circuit, "union_find", json_metadata={"q": 3})
    path = tmp_path / "results.jsonl"
    old_row = {"strong_id": task.strong_id(), "decoder": "union_find", "json_metadata": {"q": 3},
               "shots": 32, "errors": 1, "discards": 0, "seconds": 0.1, "decoder_settings": old}
    path.write_text(json.dumps(old_row, sort_keys=True) + "\n")
    stats = collect(tasks=[task], num_workers=0, max_shots=96, save_resume_filepath=path)
    assert stats[0].shots == 96 and stats[0].errors >= 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["decoder_settings"] == old                   # the old row is left as it was
    assert len(rows) > 1 and all(r["decoder_settings"] == new for r in rows[1:])
    assert read_stats_file(path)[task.strong_id()].shots == 96  # both budgets sum
    # Two budgets chosen on purpose, under a custom name: the second run resumes the first.
    mine = Task(circuit, "mine", json_metadata={"q": 3})
    other = tmp_path / "other.jsonl"
    collect(tasks=[mine], num_workers=0, max_shots=64, save_resume_filepath=other,
            custom_decoders={"mine": QuditUnionFindDecoder(max_cluster_cells=1, edges="lines")})
    stats = collect(tasks=[mine], num_workers=0, max_shots=128, save_resume_filepath=other,
                    custom_decoders={"mine": QuditUnionFindDecoder(max_cluster_cells=50, edges="lines")})
    assert stats[0].shots == 128 and read_stats_file(other)[mine.strong_id()].shots == 128
    # edges is not such a setting: mixing it is refused, in the resume and in the sum.
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(tasks=[mine], num_workers=0, max_shots=256, save_resume_filepath=other,
                custom_decoders={"mine": QuditUnionFindDecoder(max_cluster_cells=50, edges="generators")})
    with path.open("a") as f:
        f.write(json.dumps({**old_row, "decoder_settings": {**old, "edges": "lines"}},
                           sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="different decoder settings"):
        read_stats_file(path)


def test_rows_name_the_settings_without_effect(tmp_path, monkeypatch):
    # A file written under a custom name at two budgets sums in a process that never saw that
    # decoder: each row names max_cluster_cells itself, and the sum reads the names from the rows.
    from shepherd import stats as stats_module

    circuit = _circuit(3)
    mine = Task(circuit, "mine", json_metadata={"q": 3})
    path = tmp_path / "results.jsonl"
    collect(tasks=[mine], num_workers=0, max_shots=64, save_resume_filepath=path,
            custom_decoders={"mine": QuditUnionFindDecoder(max_cluster_cells=1, edges="lines")})
    collect(tasks=[mine], num_workers=0, max_shots=128, save_resume_filepath=path,
            custom_decoders={"mine": QuditUnionFindDecoder(max_cluster_cells=50, edges="lines")})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["decoder_settings"]["max_cluster_cells"] for r in rows} == {1, 50}
    assert all(r["settings_without_effect"] == ["max_cluster_cells"] for r in rows)

    monkeypatch.setattr(stats_module, "_settings_without_effect", {})
    assert stats_module.settings_without_effect("mine") == ()
    total = read_stats_file(path)[mine.strong_id()]
    assert total.shots == 128 and total.settings_without_effect == ("max_cluster_cells",)
    # The same rows without the names are refused, as they were before the key existed.
    stripped = tmp_path / "stripped.jsonl"
    stripped.write_text("".join(
        json.dumps({k: v for k, v in r.items() if k != "settings_without_effect"}, sort_keys=True) + "\n"
        for r in rows))
    with pytest.raises(ValueError, match="different decoder settings"):
        read_stats_file(stripped)
    # The names never excuse a setting that does change predictions.
    edges = tmp_path / "edges.jsonl"
    edges.write_text(path.read_text() + json.dumps(
        {**rows[0], "decoder_settings": {**rows[0]["decoder_settings"], "edges": "generators"}},
        sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="different decoder settings"):
        read_stats_file(edges)
    # A decoder without settings writes no such key, so its rows are as they were.
    plain = tmp_path / "plain.jsonl"
    collect(tasks=[Task(circuit, "none", json_metadata={"q": 3})], num_workers=0, max_shots=64,
            save_resume_filepath=plain)
    assert all(set(json.loads(line)) == {"strong_id", "decoder", "json_metadata", "shots", "errors",
                                         "discards", "seconds"}
               for line in plain.read_text().splitlines())


class _TupleSettings:
    """A custom decoder whose settings hold a tuple and an integer key, which JSON changes."""

    def __init__(self, passes):
        self.passes = passes
        self._inner = QuditUnionFindDecoder(edges="lines")

    def resolved_params(self, dem):
        return {"passes": self.passes, "weights": {1: 0.5}}

    def compile_decoder_for_dem(self, dem):
        return self._inner.compile_decoder_for_dem(dem)


def test_settings_are_compared_as_json(tmp_path):
    circuit = _circuit(3)
    path = tmp_path / "results.jsonl"
    task = Task(circuit, "tuples", json_metadata={"q": 3})
    collect(tasks=[task], num_workers=0, max_shots=64, save_resume_filepath=path,
            custom_decoders={"tuples": _TupleSettings((2, 3))})
    row = json.loads(path.read_text().splitlines()[0])
    assert row["decoder_settings"] == {"passes": [2, 3], "weights": {"1": 0.5}}
    # The file holds a list and a string key. The same settings must still resume.
    stats = collect(tasks=[task], num_workers=0, max_shots=128, save_resume_filepath=path,
                    custom_decoders={"tuples": _TupleSettings((2, 3))})
    assert stats[0].shots == 128
    assert read_stats_file(path)[task.strong_id()].shots == 128
    a = TaskStats("x", "d", decoder_settings={"passes": (2, 3)}, shots=1)
    b = TaskStats("x", "d", decoder_settings={"passes": [2, 3]}, shots=2)
    assert (a + b).shots == 3
    # Settings that really differ are still refused.
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(tasks=[task], num_workers=0, max_shots=256, save_resume_filepath=path,
                custom_decoders={"tuples": _TupleSettings((2, 4))})


# ------------------------------------------------------------------ table mechanisms


def _table_dem(q):
    """A model with one table mechanism: X with probability 0.2 on a qudit that one detector reads."""
    from sdim import Circuit
    c = Circuit(2, q)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N1", 0, pauli_probs={"X": 0.2})
    c.add_gate("N2", 0, 1, prob=0.01)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return DetectorErrorModel.from_circuit(c)


@pytest.mark.parametrize("q", (3,) + LARGE)
@pytest.mark.parametrize("edges", ["auto", "lines", "generators"])
def test_union_find_compiles_a_model_with_a_table_and_a_subgroup_mechanism(q, edges):
    """
    The table becomes one first-order line at every q. The rank-2 subgroup mechanism next to it
    makes "auto" pick "generators" at large q, and "lines" is refused there for that mechanism
    alone, as it is without tables.
    """
    dem = _table_dem(q)
    decoder = QuditUnionFindDecoder(edges=edges)
    start = time.perf_counter()
    if edges == "lines" and q + 1 > 10 ** 6:
        with pytest.raises(ValueError, match="lines for one mechanism"):
            decoder.compile_decoder_for_dem(dem)
        return
    compiled = decoder.compile_decoder_for_dem(dem)
    assert time.perf_counter() - start < time_budget(2.0)
    assert compiled.approximate_tables is True
    assert decoder.resolved_params(dem)["approximate_tables"] is True
    assert compiled.edges == ("lines" if edges == "lines" else "generators")
    # The table's X moves detector 0 only, so the edge on detector 0 has at least its pi,
    # 0.2 * q / (q - 1): "lines" merges it with the subgroup's line there, and "generators"
    # keeps the likelier of the two.
    edge = compiled.edge_dets.index((0,))
    assert compiled.edge_prob[edge] >= 0.2 * q / (q - 1) * (1 - 1e-12)
    if compiled.edges == "generators":
        assert math.isclose(compiled.edge_prob[edge], 0.2 * q / (q - 1), rel_tol=1e-12)
    det, obs = dem.compile_sampler(seed=3).sample(64)
    assert np.asarray(compiled.decode_shots(det)).shape == obs.shape


def _table_circuit(q, L=3, p=0.003):
    """
    The surface code circuit of `_circuit`, with every noise gate replaced by a `pauli_probs`
    table of the same total: X, X**2, Z and XZ for an N1 gate (X and X**2 span one line), and six
    two-qudit Paulis for an N2 gate. Its DEM has table mechanisms only.
    """
    from sdim import Circuit
    noisy = _circuit(q, L, p)
    ops = []
    for op in noisy.operations:
        if op.name not in ("N1", "N2"):
            ops.append(op)
            continue
        prob = op.params["prob"]
        piece = Circuit(noisy.num_qudits, q)
        if op.name == "N1":
            piece.add_gate("N1", op.qudit_index, pauli_probs={"X": prob / 4, "X2": prob / 4, "Z": prob / 4,
                                                              "XZ": prob / 4})
        else:
            keys = ("X,I", "I,X", "X,X", "Z,I", "I,Z", "Z2,Z")
            piece.add_gate("N2", op.qudit_index, op.target_index, pauli_probs={k: prob / 6 for k in keys})
        ops.extend(piece.operations)
    return Circuit(noisy.num_qudits, q, ops)


_table_dems: dict = {}


def _table_surface_dem(q):
    if q not in _table_dems:
        _table_dems[q] = DetectorErrorModel.from_circuit(_table_circuit(q))
    return _table_dems[q]


def test_the_table_circuit_has_table_mechanisms_only():
    dem = _table_surface_dem(3)
    assert dem.mechanisms and all(m.table is not None for m in dem.mechanisms)
    assert edges_module.has_tables(dem) and not edges_module.has_tables(_dem(3))
    # Table mechanisms make the same lines under both settings, so they do not count for "auto".
    assert largest_mechanism_lines(dem) == 0
    assert resolve_edges("auto", dem) == "lines"


@pytest.mark.parametrize("q", (3, 1000003))
@pytest.mark.parametrize("edges", ["auto", "lines", "generators"])
def test_union_find_decodes_a_table_model_and_records_it(q, edges):
    """
    Every edge setting reads the tables as first-order lines, at q = 3 and q = 1000003. With
    table mechanisms only, "lines" is built at large q too. A table makes the same lines under
    both settings, so the edges join the same detectors. Their weights differ where lines of
    different mechanisms coincide: "lines" merges them, and "generators" keeps the likeliest.
    """
    dem = _table_surface_dem(q)
    decoder = QuditUnionFindDecoder(edges=edges)
    settings = decoder.resolved_params(dem)
    assert settings["approximate_tables"] is True
    start = time.perf_counter()
    compiled = decoder.compile_decoder_for_dem(dem)
    assert time.perf_counter() - start < 5.0
    assert compiled.approximate_tables is True and compiled.edges == settings["edges"]
    lines = edge_model(dem, compiled.edges)
    assert lines.approximate
    assert compiled.num_edges + compiled.num_ambiguous + compiled.num_invisible == len(lines.mechanisms)
    # At most one line per row of each table.
    assert len(lines.mechanisms) <= sum(m.table.num_alternatives for m in dem.mechanisms)
    det, obs = dem.compile_sampler(seed=11).sample(512)
    pred = np.asarray(compiled.decode_shots(det))
    assert pred.shape == obs.shape
    assert np.array_equal(pred, np.asarray(decoder.compile_decoder_for_dem(dem).decode_shots(det)))
    failures = int(((pred - obs) % q != 0).any(axis=1).sum())
    undecoded = int((obs % q != 0).any(axis=1).sum())
    assert failures <= max(5, undecoded // 4), (failures, undecoded)
    if edges != "auto":
        other = QuditUnionFindDecoder(edges="generators" if edges == "lines" else "lines")
        assert sorted(other.compile_decoder_for_dem(dem).edge_dets) == sorted(compiled.edge_dets)


@pytest.mark.parametrize("q", LARGE)
def test_union_find_compiles_a_table_model_at_large_q(q):
    dem = _table_surface_dem(q)
    start = time.perf_counter()
    compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    assert time.perf_counter() - start < 5.0
    assert compiled.approximate_tables is True
    # The edges are the same at every large q: at most one line per row, none of them costs q.
    assert compiled.num_edges == QuditUnionFindDecoder().compile_decoder_for_dem(_table_surface_dem(65537)).num_edges


@needs_pymatching
@pytest.mark.parametrize("q", (3, 1000003))
def test_matching_decodes_a_table_model_and_records_it(q):
    dem = _table_surface_dem(q)
    decoder = MatchingDecoder()
    assert decoder.resolved_params(dem)["approximate_tables"] is True
    compiled = decoder.compile_decoder_for_dem(dem)
    assert compiled.approximate_tables is True
    det, obs = dem.compile_sampler(seed=11).sample(512)
    pred = np.asarray(compiled.decode_shots(det))
    assert pred.shape == obs.shape
    failures = int(((pred - obs) % q != 0).any(axis=1).sum())
    assert failures <= max(5, int((obs % q != 0).any(axis=1).sum()) // 2)


@needs_pymatching
def test_keppens_decodes_a_table_model_and_records_it():
    from shepherd.decoders.pymatching_keppens import KeppensMatchingDecoder
    dem = _table_surface_dem(3)
    decoder = KeppensMatchingDecoder()
    assert decoder.resolved_params(dem) == {"hyperedges": "decompose", "approximate_tables": True}
    assert decoder.resolved_params(_dem(3)) == {"hyperedges": "decompose"}
    compiled = decoder.compile_decoder_for_dem(dem)
    assert compiled.approximate_tables is True
    assert decoder.compile_decoder_for_dem(_dem(3)).approximate_tables is False
    det, obs = dem.compile_sampler(seed=11).sample(256)
    assert np.asarray(compiled.decode_shots(det)).shape == obs.shape


def test_collect_records_the_approximation(tmp_path):
    path = tmp_path / "results.jsonl"
    task = Task(_table_circuit(3), "union_find", json_metadata={"q": 3, "tables": True})
    stats = collect(tasks=[task], num_workers=0, max_shots=64, save_resume_filepath=path)
    expected = {"max_cluster_cells": 2 ** 14, "edges": "generators", "approximate_tables": True}
    assert stats[0].decoder_settings == expected
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and all(r["decoder_settings"] == expected for r in rows)
    assert read_stats_file(path)[task.strong_id()].decoder_settings == expected
    # The run resumes from its own rows, under the id a new task of the same circuit gets.
    again = Task(_table_circuit(3), "union_find", json_metadata={"q": 3, "tables": True})
    assert again.strong_id() == task.strong_id() and {r["strong_id"] for r in rows} == {task.strong_id()}
    first = stats[0].shots
    stats = collect(tasks=[again], num_workers=0, max_shots=128, save_resume_filepath=path)
    assert first < 128 <= stats[0].shots and stats[0].decoder_settings == expected
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(r["decoder_settings"] == expected and r["strong_id"] == task.strong_id() for r in rows)
    assert sum(r["shots"] for r in rows) == stats[0].shots


# Predictions of each decoder on 500 shots (seed 7) of the q = 3, d = 3, p = 0.01 surface code
# model, which has no table mechanism, as decoded before table mechanisms were read: the first 16
# hex digits of the SHA-256 of the int64 predictions. "auto" of union_find is "generators". The
# digests follow the DEM sampler's stream; the decoders of before table mechanisms give the same
# digests on the shots of the current stream.
_NO_TABLE_PREDICTIONS = {
    ("union_find", "auto"): "5e82785cd09064fd",
    ("union_find", "lines"): "7b9755a786e9e6a9",
    ("union_find", "generators"): "5e82785cd09064fd",
    ("pymatching", "auto"): "2e89c233317d9333",
    ("pymatching", "generators"): "4b37181a79ea0c6f",
    ("pymatching_keppens", None): "6502ff0bb4c4713c",
}
if dem_module._CHAIN_STREAM:                                # SDIM_DEM_CHAIN=1: other shots for the seed
    _NO_TABLE_PREDICTIONS = {
        ("union_find", "auto"): "e5fceda8ee360165",
        ("union_find", "lines"): "0b3e795b448bdd15",
        ("union_find", "generators"): "e5fceda8ee360165",
        ("pymatching", "auto"): "ad9f6fa0f877ba4b",
        ("pymatching", "generators"): "2ea79df63bc19fbe",
        ("pymatching_keppens", None): "bdedea59c6367628",
    }


@pytest.mark.parametrize("name, edges", sorted(_NO_TABLE_PREDICTIONS, key=str))
def test_a_model_without_tables_decodes_as_before(name, edges):
    import hashlib
    if name.startswith("pymatching") and MatchingDecoder is None:
        pytest.skip("PyMatching is not installed")
    dem = _dem(3, p=0.01)
    decoder = Decoder.create(name) if edges is None else Decoder.create(name, edges=edges)
    assert "approximate_tables" not in decoder.resolved_params(dem)
    compiled = decoder.compile_decoder_for_dem(dem)
    assert compiled.approximate_tables is False
    det, _ = dem.sample(500, seed=7)
    pred = np.ascontiguousarray(np.asarray(compiled.decode_shots(det), dtype=np.int64))
    assert hashlib.sha256(pred.tobytes()).hexdigest()[:16] == _NO_TABLE_PREDICTIONS[name, edges]

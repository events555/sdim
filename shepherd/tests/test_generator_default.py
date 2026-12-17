"""
Tests for the default edge model of "union_find" and for task ids without decoder settings.

The checks:
  * "union_find" with edges="auto" compiles from `dem.to_generator_lines()` at every q, on rank-1
    and rank-2 models alike, and "lines" set explicitly still compiles from `dem.to_lines()`,
  * on a model whose mechanisms all have rank 1, the two edge models give the same predictions,
  * a task id holds no decoder setting, and the version of "union_find" and "pymatching" moved,
    so their ids differ from the ids that results decoded on lines were written under,
  * a results row cannot excuse a setting that changes predictions by naming it in
    "settings_without_effect" when the process knows the decoder,
  * the benchmark runs the to_lines row with the union_find_lines row, whichever rows are named.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

from shepherd.benchmarking.ler import LogicalErrorRate  # noqa: E402
from shepherd.codes.css import surface_code  # noqa: E402
from shepherd.collect import collect  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders.union_find import QuditUnionFindDecoder  # noqa: E402
from shepherd.noise_model import NoiseModel  # noqa: E402
from shepherd.stats import TaskStats, read_stats_file  # noqa: E402
from shepherd.task import Task  # noqa: E402


def _circuit(q, d=3):
    clean = LogicalErrorRate(q, rounds="d").build(surface_code(d, q))
    return NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(clean)


def _id_without_settings(task, version):
    """The strong_id from the DEM, decoder name, version, postselection and metadata alone."""
    payload = {"schema": "shepherd-task-v2", "dem": str(task.dem()), "decoder": task.decoder,
               "decoder_version": version, "postselection": list(task.postselection),
               "json_metadata": task.json_metadata}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("q", [2, 3, 5, 7, 17])
def test_union_find_auto_is_generators_at_every_q(q):
    dem = DetectorErrorModel.from_circuit(_circuit(q))
    auto = QuditUnionFindDecoder()
    assert auto.resolved_params(dem)["edges"] == "generators"
    assert auto.compile_decoder_for_dem(dem).edges == "generators"
    lines = QuditUnionFindDecoder(edges="lines")
    assert lines.resolved_params(dem)["edges"] == "lines"
    assert lines.compile_decoder_for_dem(dem).edges == "lines"


@pytest.mark.parametrize("q", [3, 7])
def test_rank_one_models_decode_the_same_on_both_edge_models(q):
    # One rank-1 mechanism per edge of a repetition chain with a boundary at each end.
    n = 6
    mechs = [ErrorMechanism(0.02 + 0.001 * i, [{i: 1, i + 1: q - 1}]) for i in range(n - 1)]
    mechs += [ErrorMechanism(0.01, [{0: 1, n: 1}]), ErrorMechanism(0.015, [{n - 1: 2 % q}])]
    dem = DetectorErrorModel(q, n, 1, mechs)
    auto = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    lines = QuditUnionFindDecoder(edges="lines").compile_decoder_for_dem(dem)
    assert (auto.edges, lines.edges) == ("generators", "lines")
    det = dem.compile_sampler(seed=5).sample(4000)[0]
    assert np.array_equal(auto.decode_shots(det), lines.decode_shots(det))


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
@pytest.mark.parametrize("q", [3, 17])
def test_task_id_holds_no_decoder_setting(name, q):
    if name == "pymatching" and importlib.util.find_spec("pymatching") is None:
        pytest.skip("PyMatching is not installed")
    task = Task(_circuit(q), name, json_metadata={"q": q})
    version = Decoder.lookup(name).version
    assert task.strong_id() == _id_without_settings(task, version)
    # Results decoded on lines were written under the earlier version, which is another id.
    assert task.strong_id() != _id_without_settings(task, version - 1)
    assert Decoder.lookup("union_find").version == 4
    if importlib.util.find_spec("pymatching") is not None:
        assert Decoder.lookup("pymatching").version == 2


def test_a_row_cannot_excuse_a_setting_of_a_known_decoder(tmp_path):
    lines = {"max_cluster_cells": 2 ** 14, "edges": "lines"}
    generators = {"max_cluster_cells": 2 ** 14, "edges": "generators"}
    hand_edited = TaskStats("x", "union_find", shots=5, decoder_settings=generators,
                            settings_without_effect=("max_cluster_cells", "edges"))
    honest = TaskStats("x", "union_find", shots=7, decoder_settings=lines,
                       settings_without_effect=("max_cluster_cells",))
    for a, b in ((hand_edited, honest), (honest, hand_edited)):
        with pytest.raises(ValueError, match="different decoder settings"):
            a + b
    # The same through a results file, and through a resume.
    circuit = _circuit(3)
    task = Task(circuit, "union_find", json_metadata={"q": 3})
    path = tmp_path / "results.jsonl"
    collect(tasks=[task], num_workers=0, max_shots=64, save_resume_filepath=path,
            custom_decoders={"union_find": QuditUnionFindDecoder(edges="lines")})
    row = json.loads(path.read_text().splitlines()[0])
    edited = {**row, "decoder_settings": generators, "settings_without_effect": ["max_cluster_cells", "edges"]}
    with path.open("a") as f:
        f.write(json.dumps(edited, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="different decoder settings"):
        read_stats_file(path)
    resumed = tmp_path / "resumed.jsonl"
    resumed.write_text(json.dumps(edited, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(tasks=[task], num_workers=0, max_shots=128, save_resume_filepath=resumed,
                custom_decoders={"union_find": QuditUnionFindDecoder(edges="lines")})
    # A budget the decoder declares still sums.
    other_budget = TaskStats("x", "union_find", shots=3, decoder_settings={**lines, "max_cluster_cells": 1})
    assert (honest + other_budget).shots == 10


def test_union_find_lines_row_brings_the_to_lines_row():
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_sampling.py"
    if not script.is_file():
        pytest.skip("needs the sdim repository checkout around shepherd/")
    spec = importlib.util.spec_from_file_location("_bench_sampling_rows", script)
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    try:
        spec.loader.exec_module(bench)
    finally:
        del sys.modules[spec.name]
    options = {"--above-threshold": False}
    keys = [r.key for r in bench.select_rows(["union_find_lines"], options)]
    assert keys == ["to_lines", "union_find_lines"]
    keys = [r.key for r in bench.select_rows(["union_find", "dem_sampler"], options)]
    assert keys == ["dem_sampler", "union_find"]
    default = [r.key for r in bench.select_rows(None, options)]
    assert default == [r.key for r in bench.ROWS if r.option is None]

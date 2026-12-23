"""
The decoders name the lines behind their correction, and `sdim.magic.ExactCorrector` reads them.

`decode_shots_with_lines` of "union_find" and "pymatching" returns the predictions of
`decode_shots` with, per shot, the lines of the compiled model and their powers. The checks:
  * the predictions are those of `decode_shots`, every edge has a source line, and the lines with
    their powers add up to the correction: its observable part is the prediction and its detector
    part the syndrome,
  * on a circuit without T gates, the exact correction of the lines read as a hypothesis is the
    decoder's prediction, shot for shot,
  * a decoder that was not compiled from a model refuses,
  * the lines are read on the first call, also when threads make it together, and a decoder
    pickled before it carries them,
  * a shot on which the matching passes leave a residual is outside the hypothesis, and keeps the
    decoder's prediction.

A task with T gates and `correction="exact"` is decoded that way by the worker:
  * its id is the first-order id with the word "exact" added, and a first-order task keeps the
    id it had before the option,
  * a worker batch counts the errors of `decode_exact` on its kept shots, from the same stream
    as the first-order task, and its rows say "correction": "exact",
  * what the theory does not cover is refused by name: an unknown value, a circuit without T
    gates, a decoder that does not name its lines.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import threading

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")
pytest.importorskip("pymatching")
from test_magic_decoder_model import memory  # noqa: E402
from test_magic_tasks import verification  # noqa: E402

import shepherd.worker as worker  # noqa: E402
from shepherd.collect import collect  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.stats import read_stats_file  # noqa: E402
from shepherd.task import STRONG_ID_SCHEMA, Task, decoder_model  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import (  # noqa: E402
    CompiledMatchingDecoder,
    MatchingDecoder,
)
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder  # noqa: E402

DECODERS = [QuditUnionFindDecoder(), QuditUnionFindDecoder(edges="lines"), MatchingDecoder(edges="generators"),
            MatchingDecoder()]


def correction(lines, shots, ptr, line, power, q):
    """The sum over each shot's entries of power * the line's generator, as a dense array of targets."""
    nt = lines.num_detectors + lines.num_observables
    out = np.zeros((shots, nt), dtype=np.int64)
    for r in range(shots):
        for k in range(ptr[r], ptr[r + 1]):
            for t, v in lines.mechanisms[line[k]].generators[0].items():
                out[r, t] = (out[r, t] + int(power[k]) * v) % q
    return out


@pytest.mark.parametrize("q", [3, 5, 65537])
@pytest.mark.parametrize("decoder", DECODERS, ids=lambda d: f"{type(d).__name__}-{d.edges}")
def test_lines_add_up_to_the_correction(q, decoder):
    dem = magic.to_dem(memory(q))
    lines = magic.compile_corrector(dem).lines
    compiled = decoder.compile_decoder_for_dem(lines)
    det, _ = dem.sample(1500, seed=3)
    predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
    assert np.array_equal(predictions, compiled.decode_shots(det))
    assert ptr.shape == (len(det) + 1,) and ptr[-1] == len(line) == len(power)
    assert (line >= 0).all() and ((power >= 1) & (power < q)).all()
    assert ptr[-1] > len(det) // 10
    shift = correction(lines, len(det), ptr, line, power, q)
    nd = lines.num_detectors
    assert np.array_equal(shift[:, nd:], predictions)
    assert np.array_equal(shift[:, :nd], det % q)


@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder()], ids=lambda d: type(d).__name__)
def test_lines_are_read_on_first_use_and_pickled_without_the_model(decoder):
    dem = magic.to_dem(memory(5))
    lines = magic.compile_corrector(dem).lines
    det, _ = dem.sample(300, seed=3)
    compiled = decoder.compile_decoder_for_dem(lines)
    assert compiled.edge_line is None
    expected = compiled.decode_shots_with_lines(det)
    assert compiled.edge_line is not None and "_lines_model" not in vars(compiled)
    # A worker may get a decoder pickled before its first call: the pickle carries the lines.
    loaded = pickle.loads(pickle.dumps(decoder.compile_decoder_for_dem(lines)))
    assert "_lines_model" not in vars(loaded) and loaded.edge_line is not None
    for got, want in zip(loaded.decode_shots_with_lines(det), expected):
        assert np.array_equal(got, want)


@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder()], ids=lambda d: type(d).__name__)
def test_threads_that_make_the_first_call_together_all_name_the_lines(decoder):
    dem = magic.to_dem(memory(5))
    lines = magic.compile_corrector(dem).lines
    det, _ = dem.sample(50, seed=3)
    expected = decoder.compile_decoder_for_dem(lines).decode_shots_with_lines(det)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)        # switch threads often, inside the first call too
    try:
        for _ in range(10):
            compiled = decoder.compile_decoder_for_dem(lines)
            barrier = threading.Barrier(4)
            results, errors = [], []

            def first_call(compiled=compiled, barrier=barrier, results=results, errors=errors):
                barrier.wait()
                try:
                    results.append(compiled.decode_shots_with_lines(det))
                except Exception as e:      # noqa: BLE001 - reported by the assert below
                    errors.append(e)

            threads = [threading.Thread(target=first_call) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors
            for got in results:
                for a, b in zip(got, expected):
                    assert np.array_equal(a, b)
    finally:
        sys.setswitchinterval(interval)


def test_a_shot_that_matching_leaves_a_residual_on_is_outside_and_keeps_its_prediction():
    # Shot 1061 of seed 31 at p = 0.02: the matching passes leave detector 1 unexplained, so the
    # lines they name are no hypothesis of the syndrome.
    q = 2147483629
    dem = magic.to_dem(memory(q, p=0.02))
    corrector = magic.compile_corrector(dem)
    nd = dem.num_detectors
    det = np.zeros((1, nd), dtype=np.int64)
    for t, v in {1: 840365885, 2: 1083769255, 4: 1551642668, 5: 2125642653, 6: 1588052546, 7: 1367025688,
                 8: 42964986, 9: 1357496523, 11: 134444888, 13: 1335962093, 14: 840242592, 15: 517844412,
                 16: 1105751950, 17: 754445930, 18: 776409105, 19: 256337282}.items():
        det[0, t] = v
    compiled = MatchingDecoder().compile_decoder_for_dem(corrector.lines)
    predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
    shift = correction(corrector.lines, 1, ptr, line, power, q)
    assert np.array_equal(shift[:, nd:], predictions)
    assert np.flatnonzero((det - shift[:, :nd]) % q).tolist() == [1]
    result = corrector.correct(det, corrector.read_lines(ptr, line, power), first_order=predictions)
    assert result.outside.tolist() == [True] and not result.lossy.any()
    assert np.array_equal(result.predictions, predictions)
    assert np.array_equal(worker.decode_exact(compiled, corrector, det), predictions)

@pytest.mark.parametrize("q", [3, 5, 65537])
@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder(edges="generators")],
                         ids=lambda d: type(d).__name__)
def test_exact_correction_of_a_t_free_circuit_is_the_decoder_prediction(q, decoder):
    dem = magic.to_dem(memory(q, magic_layer=False))
    corrector = magic.compile_corrector(dem)
    compiled = decoder.compile_decoder_for_dem(corrector.lines)
    det, obs = dem.sample(1500, seed=4)
    predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
    hypothesis = corrector.read_lines(ptr, line, power)
    for first_order in (predictions, None):
        result = corrector.correct(det, hypothesis, first_order=first_order)
        assert np.array_equal(result.predictions, predictions)
        assert not result.lossy.any() and not result.outside.any()
    assert np.any(predictions != 0) and np.any(obs % q != 0)


def test_decoders_without_a_model_refuse():
    det = np.zeros((1, 1), dtype=np.int64)
    union_find = CompiledUnionFind(dimension=3, num_detectors=1, num_observables=1, edge_dets=[(0,)],
                                   edge_coefs=[(1,)], edge_obs=np.ones((1, 1), dtype=np.int64),
                                   edge_prob=np.array([0.1]))
    matching = CompiledMatchingDecoder(
        dimension=3, num_detectors=1, num_observables=1, edge_u=np.array([0]), edge_cu=np.array([1]),
        edge_v=np.array([-1]), edge_cv=np.array([0]), edge_obs=np.ones((1, 1), dtype=np.int64),
        edge_weight=np.array([1.0]))
    for compiled in (union_find, matching):
        with pytest.raises(ValueError, match="compile_decoder_for_dem"):
            compiled.decode_shots_with_lines(det)


# ------------------------------------------------------------------------------ correction="exact"
def _id(task, **extra):
    """The strong_id of a task with T gates as task.py computed it before `correction`, plus `extra`."""
    payload = {"schema": STRONG_ID_SCHEMA, "dem": str(task.dem()), "decoder": task.decoder,
               "decoder_version": getattr(Decoder.lookup(task.decoder), "version", None),
               "postselection": list(task.postselection), "json_metadata": task.json_metadata, **extra}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("q", [3, 1000003])
def test_only_an_exact_task_has_the_correction_in_its_id(q):
    circuit = verification(q, 2)
    first = Task(circuit, "union_find", {"q": q}, postselection=(0,))
    assert first.strong_id() == Task(circuit, "union_find", {"q": q}, postselection=(0,),
                                     correction="first_order").strong_id() == _id(first)
    exact = Task(circuit, "union_find", {"q": q}, postselection=(0,), correction="exact")
    assert exact.strong_id() == _id(first, correction="exact", line_reading=2) != first.strong_id()


def test_what_the_correction_does_not_cover_is_refused(tmp_path):
    with pytest.raises(ValueError, match="correction must be one of"):
        Task(verification(3, 2), "union_find", correction="second_order")
    with pytest.raises(ValueError, match="correction='exact' is for a circuit with T gates"):
        Task(verification(3, 2, t_gates=False), "union_find", correction="exact")
    path = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="decoder 'none' does not name the lines of its correction"):
        collect(tasks=[Task(verification(3, 2), "none", correction="exact")], num_workers=0,
                max_shots=1000, save_resume_filepath=path)
    assert not path.exists()


class _DecodeOnly:
    """A compiled decoder with `decode_shots` only."""

    def __init__(self, compiled):
        self.decode_shots = compiled.decode_shots


class _NoLines:
    """A custom decoder that does not say `names_lines`, whose compiled decoder names no lines."""

    def compile_decoder_for_dem(self, dem):
        return _DecodeOnly(Decoder.create("union_find").compile_decoder_for_dem(dem))


def test_the_worker_refuses_a_compiled_decoder_that_names_no_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    task = Task(verification(3, 2), "no_lines", correction="exact")
    with pytest.raises(ValueError, match="'no_lines' does not name the lines of its correction"):
        collect(tasks=[task], custom_decoders={"no_lines": _NoLines()}, num_workers=0, max_shots=1000,
                save_resume_filepath=path)
    assert read_stats_file(path) == {}


@pytest.mark.parametrize("q", [3, 5, 1000003])
@pytest.mark.parametrize("decoder", ["union_find", "pymatching"])
def test_worker_batch_counts_the_errors_of_the_exact_correction(q, decoder, monkeypatch):
    """
    With the sampler's seed fixed, an exact batch counts the errors of `decode_exact` on the kept
    shots, and the corrector sees each distinct kept syndrome once. The first-order task of the
    same circuit draws the same shots. On this circuit every rotating row has A = 0, so no line
    reads as one and the exact prediction is the first-order one (MAGIC.md, 14.4).
    """
    rounds, shots, seed = 3, 3000, 99
    tasks = [Task(verification(q, rounds, p=0.02), decoder, postselection=(0,), correction=c)
             for c in ("exact", "first_order")]
    monkeypatch.setattr(worker, "compile_task_sampler",
                        lambda model, dtype: magic.compile_sampler(model, seed=seed, dtype=dtype))
    seen = []
    correct = magic.ExactCorrector.correct

    def counted(self, syndromes, *args, **kwargs):
        seen.append(len(syndromes))
        return correct(self, syndromes, *args, **kwargs)

    monkeypatch.setattr(magic.ExactCorrector, "correct", counted)
    # As a spawned worker gets them.
    worker.init_worker({t.strong_id(): pickle.loads(pickle.dumps(worker.WorkerTask(
        t.strong_id(), q, t.dem(), decoder, t.postselection, decoder_model(t.dem()), t.correction)))
        for t in tasks}, {})
    (_, exact), (_, first) = (worker.run_batch(t.strong_id(), shots) for t in tasks)
    det, obs = magic.compile_sampler(tasks[0].dem(), seed=seed).sample(shots)
    keep = det[:, 0] == 0
    compiled = worker._get_compiled(tasks[0].strong_id())
    assert worker._get_compiled(tasks[1].strong_id()).corrector is None
    assert seen == [len(np.unique(det[keep], axis=0))]
    predictions = worker.decode_exact(compiled.decoder, compiled.corrector, det[keep].astype(np.int64))
    assert exact.shots == first.shots == shots and exact.discards == first.discards == int((~keep).sum()) > 0
    assert exact.errors == int(np.any((predictions - obs[keep]) % q != 0, axis=1).sum()) > 0
    assert exact.errors == first.errors


@pytest.mark.parametrize("q", [3, 65537])
def test_collect_runs_exact_tasks_and_their_rows_say_so(q, tmp_path):
    path = tmp_path / "rows.jsonl"
    tasks = [Task(verification(q, 3, p=0.01), d, {"q": q}, correction=c)
             for d in ("union_find", "pymatching") for c in ("exact", "first_order")]
    for max_shots in (2000, 5000):
        stats = collect(tasks=tasks, num_workers=0, max_shots=max_shots, save_resume_filepath=path)
        assert len(stats) == 4 and all(s.shots == max_shots for s in stats)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for t in tasks:
        mine = [r for r in rows if r["strong_id"] == t.strong_id()]
        assert len(mine) >= 2
        expected = "exact" if t.correction == "exact" else None
        assert all((r.get("decoder_settings") or {}).get("correction") == expected for r in mine)
    assert {s.strong_id: s.shots for s in read_stats_file(path).values()} == {t.strong_id(): 5000 for t in tasks}

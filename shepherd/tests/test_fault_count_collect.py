"""
Fault-count collection, the genie decoder and the failed-shot helper.

Oracles: direct sampling for the stratified estimate (with and without post-selection), seeded
replays of the worker's sampler for the genie, and `apply_fired` on the listed mechanisms for the
debug helper. The large-q runs check that the results are well-formed and that nothing depends on q.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, FiredMechanisms
from sdim.fault_count import estimate_from_counts, stratified_logical_error_rate
from shepherd import worker
from shepherd.collect import FaultCountSampling, collect
from shepherd.debug import failed_shots
from shepherd.decoders.genie import CompiledGenieDecoder, GenieDecoder
from shepherd.stats import FaultCountStats, TaskStats, read_stats_file
from shepherd.task import Task
from shepherd.worker import WorkerTask, run_batch, run_fault_count_batch

from test_collect import file_rows, repetition_circuit

LARGE_Q = (65537, 1000003, 2147483629)


def surface_task(L=3, q=3, p=0.01, decoder="union_find", **kw) -> Task:
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel
    circuit = NoiseModel.circuit_level(q, p, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))
    return Task(circuit, decoder, json_metadata={"L": L, "q": q, "p": p}, **kw)


def _z(a: float, a_err: float, b: float, b_err: float) -> float:
    return (a - b) / math.hypot(a_err, b_err)


# -- the estimate against direct sampling ----------------------------------------------------------

@pytest.mark.parametrize("post", [False, True])
def test_fault_count_mode_agrees_with_direct_sampling(post):
    probe = surface_task()
    postselection = tuple(range(0, probe.dem().num_detectors, 5)) if post else ()
    t = surface_task(postselection=postselection)
    direct = collect(tasks=[t], num_workers=0, max_shots=300_000)[0]
    fc = collect(tasks=[t], num_workers=0, max_shots=300_000, sampling="fault_count")[0]
    assert direct.sampling == "direct" and fc.sampling == "fault_count"
    e = fc.fault_count.estimate()
    rate = direct.logical_error_rate
    direct_err = math.sqrt(rate * (1 - rate) / direct.kept)
    assert direct.errors > 1000
    assert abs(_z(e.estimate, e.standard_error, rate, direct_err)) < 4, (e.estimate, rate)
    assert fc.logical_error_rate == e.estimate
    assert e.tail <= 1e-9 and e.below <= 1e-9
    if post:
        assert 0.05 < direct.discard_rate < 0.95 and fc.fault_count.discards.sum() > 0
        assert abs(fc.discard_rate - direct.discard_rate) < 0.02
        assert e.kept_probability < 1.0
    else:
        assert fc.discards == 0 and e.kept_probability == 1.0


def test_post_selected_estimator_by_hand():
    """The ratio form on two strata, worked out by hand, and its reduction without discards."""
    p = np.array([0.6, 0.4])
    e = estimate_from_counts(p, [100, 50], [10, 20], [20, 25])
    a = 0.6 * 10 / 100 + 0.4 * 20 / 50
    kept = 1 - (0.6 * 20 / 100 + 0.4 * 25 / 50)
    assert e.kept_probability == pytest.approx(kept)
    assert e.estimate == pytest.approx(a / kept)
    assert e.rates.tolist() == pytest.approx([10 / 80, 20 / 25])
    plain = estimate_from_counts(p, [100, 50], [10, 20])
    assert plain.estimate == pytest.approx(a) and plain.kept_probability == 1.0
    assert plain.standard_error == pytest.approx(math.hypot(0.6 * math.sqrt(0.1 * 0.9 / 100),
                                                            0.4 * math.sqrt(0.4 * 0.6 / 50)))
    # The ratio's delta-method error reduces to the binomial one when nothing is discarded.
    zero = estimate_from_counts(p, [100, 50], [10, 20], [0, 0])
    assert zero.standard_error == plain.standard_error and zero.estimate == plain.estimate


def test_fault_count_mode_matches_the_sdim_estimator_without_post_selection():
    """With one stratum batch per k and the same window, the counts are those of the sdim estimator."""
    t = Task(repetition_circuit(p=0.05), "none")
    fc = collect(tasks=[t], num_workers=0, max_shots=40_000,
                 sampling=FaultCountSampling(kmin=0, kmax=6))[0]
    s = fc.fault_count
    ref = stratified_logical_error_rate(t.dem(), lambda det: np.zeros((det.shape[0], 1), np.int64), 6, 1, seed=1)
    assert s.kmin == 0 and s.kmax == 6
    assert np.allclose(s.probabilities, ref.probabilities, rtol=1e-12)
    assert s.tail == pytest.approx(ref.tail)
    assert s.shots[0] == 1 and s.exact_zero
    assert np.ptp(s.shots[1:]) <= 1 and s.shots.sum() == 40_000


@pytest.mark.parametrize("q", LARGE_Q)
def test_fault_count_mode_at_large_q(q, tmp_path):
    path = tmp_path / "r.jsonl"
    tasks = [Task(repetition_circuit(d=q, p=0.03), dec, postselection=post)
             for dec in ("none", "genie") for post in ((), (1,))]
    out = collect(tasks=tasks, num_workers=0, max_shots=6000, sampling="fault_count",
                  save_resume_filepath=path)
    for s in out:
        fc = s.fault_count
        e = fc.estimate()
        assert s.shots == 6000 == fc.shots.sum()
        assert math.fsum(fc.probabilities.tolist()) + fc.below + fc.tail == pytest.approx(1.0, abs=1e-12)
        assert fc.tail <= 1e-9 and fc.kmin == 0
        assert 0.0 <= e.estimate <= 1.0 and math.isfinite(e.standard_error)
        assert e.upper_bound >= e.estimate
        if s.decoder == "genie":
            assert s.errors == 0 and e.estimate == 0.0
        else:
            assert s.errors > 0
    assert read_stats_file(path).keys() == {s.strong_id for s in out}


def test_window_follows_the_tolerance():
    dem = surface_task(L=3, p=0.01).dem()
    for tol in (1e-3, 1e-9):
        kmin, kmax = FaultCountSampling(tail_tolerance=tol).window(dem)
        dist = dem.fault_count_distribution(kmin, kmax)
        assert dist.above <= tol and dist.below <= tol
        assert dem.fault_count_distribution(kmax - 1, kmax - 1).above > tol
        if kmin > 0:
            assert dem.fault_count_distribution(kmin + 1, kmin + 1).below > tol
    wide = FaultCountSampling(tail_tolerance=1e-12).window(dem)
    assert wide[1] > FaultCountSampling(tail_tolerance=1e-3).window(dem)[1]
    assert FaultCountSampling(kmin=2, kmax=5).window(dem) == (2, 5)
    with pytest.raises(ValueError, match="allocation"):
        FaultCountSampling(allocation="uniform")


def test_neyman_allocation_moves_shots_to_the_strata_that_matter():
    t = Task(repetition_circuit(p=0.03), "union_find")
    fc = collect(tasks=[t], num_workers=0, max_shots=60_000, start_batch_shots=64,
                 sampling=FaultCountSampling(allocation="neyman"))[0].fault_count
    share = fc.shots / fc.shots.sum()
    weight = fc.probabilities * np.sqrt(fc.estimate().rates * (1 - fc.estimate().rates))
    # The heaviest strata by P(K = k) sqrt(f (1 - f)) get the most shots, the far tail almost none.
    assert share[np.argmax(weight)] > 0.2
    assert share[-1] < 0.01


# -- the results file -----------------------------------------------------------------------------

def test_results_rows_round_trip_and_resume(tmp_path):
    path = tmp_path / "r.jsonl"
    t = Task(repetition_circuit(p=0.05), "union_find", postselection=(0,), json_metadata={"p": 0.05})
    first = collect(tasks=[t], num_workers=0, max_shots=20_000, sampling="fault_count",
                    save_resume_filepath=path)[0]
    n_rows = len(file_rows(path))
    rows = file_rows(path)
    for row in rows:
        f = row["fault_count"]
        n = f["kmax"] - f["kmin"] + 1
        assert f["k"] == list(range(f["kmin"], f["kmax"] + 1))
        for key in ("probabilities", "shots", "errors", "discards", "rates", "rate_errors"):
            assert len(f[key]) == n
        assert row["shots"] == sum(f["shots"]) and row["errors"] == sum(f["errors"])
        assert row["discards"] == sum(f["discards"])
        back = TaskStats.from_row(json.loads(json.dumps(row)))
        assert back.to_row() == row
        e = back.fault_count.estimate()
        assert f["estimate"] == e.estimate and f["standard_error"] == e.standard_error
        assert f["zero_failure_bound"] == e.zero_failure_bound and f["upper_bound"] == e.upper_bound
    total = read_stats_file(path)[first.strong_id]
    assert np.array_equal(total.fault_count.shots, first.fault_count.shots)
    assert total.fault_count.estimate().estimate == first.fault_count.estimate().estimate

    # Resume: only what is missing is drawn, and the strata stay level.
    second = collect(tasks=[t], num_workers=0, max_shots=50_000, sampling="fault_count",
                     save_resume_filepath=path)[0]
    assert second.shots == 50_000 and len(file_rows(path)) > n_rows
    shots = second.fault_count.shots
    assert shots[0] == 1 and np.ptp(shots[1:]) <= 1
    assert np.all(second.fault_count.shots >= first.fault_count.shots)
    n_rows = len(file_rows(path))
    again = collect(tasks=[t], num_workers=0, max_shots=50_000, sampling="fault_count",
                    save_resume_filepath=path)[0]
    assert again.shots == 50_000 and len(file_rows(path)) == n_rows

    # A direct run of the same task goes to its own id in the same file.
    direct = collect(tasks=[t], num_workers=0, max_shots=5000, save_resume_filepath=path)[0]
    both = read_stats_file(path)
    assert direct.strong_id == t.strong_id() != second.strong_id == t.strong_id("fault_count")
    assert both[direct.strong_id].fault_count is None and both[second.strong_id].shots == 50_000


def test_direct_batches_obey_max_batch_shots_below_start_batch_shots(tmp_path):
    path = tmp_path / "r.jsonl"
    collect(tasks=[Task(repetition_circuit(p=0.05), "union_find")], num_workers=0, max_shots=1000,
            start_batch_shots=256, max_batch_shots=100, save_resume_filepath=path)
    assert [row["shots"] for row in file_rows(path)] == [100] * 10


def test_only_the_first_fault_count_batch_covers_every_stratum(tmp_path):
    path = tmp_path / "r.jsonl"
    t = Task(repetition_circuit(p=0.05), "union_find")
    sampling = FaultCountSampling(kmin=0, kmax=6)
    strata = sampling.num_strata(sampling.plan(t.dem()))
    collect(tasks=[t], num_workers=0, max_shots=3000, start_batch_shots=64, max_batch_shots=100,
            sampling=sampling, save_resume_filepath=path)
    shots = [row["shots"] for row in file_rows(path)]
    assert strata == 6 and sum(shots) == 3000
    assert shots[0] == 64 * strata and all(n <= 100 for n in shots[1:])


def test_old_rows_still_read(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"strong_id": "abc", "decoder": "none", "json_metadata": {"p": 1},
                                "shots": 10, "errors": 2, "discards": 1, "seconds": 0.5}) + "\n")
    s = read_stats_file(path)["abc"]
    assert (s.shots, s.errors, s.discards, s.fault_count, s.sampling) == (10, 2, 1, None, "direct")
    assert s.logical_error_rate == 2 / 9
    assert "fault_count" not in s.to_row()


def test_rows_of_the_two_kinds_do_not_add():
    plan = FaultCountStats.empty(0, [0.5, 0.5], 0.0, 0.0, True)
    a = TaskStats("x", "none", shots=1)
    b = TaskStats("x", "none", shots=1, fault_count=plan)
    with pytest.raises(ValueError, match="direct-sampling row and a fault-count row"):
        a + b
    other = FaultCountStats.empty(5, [0.1], 0.9, 0.0, True)
    with pytest.raises(ValueError, match="no probabilities"):
        plan + other
    # Adjacent windows join, with the tails of the union.
    wide = FaultCountStats.empty(0, [0.5, 0.3], 0.0, 0.2, True) + FaultCountStats.empty(2, [0.2], 0.8, 0.0, True)
    assert (wide.kmin, wide.kmax, wide.below, wide.tail) == (0, 2, 0.0, 0.0)


# -- the genie decoder ----------------------------------------------------------------------------

@pytest.mark.parametrize("sampling", ["direct", "fault_count"])
@pytest.mark.parametrize("q, post", [(3, ()), (3, (0, 2)), (65537, ()), (1000003, (0, 2)), (2147483629, (1,))])
def test_genie_never_fails(sampling, q, post):
    t = Task(repetition_circuit(d=q, p=0.1), "genie", postselection=post)
    s = collect(tasks=[t], num_workers=0, max_shots=5000, sampling=sampling)[0]
    assert s.shots == 5000 and s.errors == 0
    assert s.decoder_settings == {"check_detections": True}


def test_genie_on_the_surface_code_and_in_worker_processes():
    tasks = [surface_task(L=3, p=0.02, decoder="genie"), surface_task(L=3, p=0.02, decoder="union_find")]
    out = collect(tasks=tasks, num_workers=2, max_shots=20_000)
    assert out[0].errors == 0 and out[1].errors > 0
    out = collect(tasks=tasks, num_workers=2, max_shots=20_000, sampling="fault_count")
    assert out[0].errors == 0 and out[1].errors > 0


class _ShiftedGenie(CompiledGenieDecoder):
    """The genie, handed the list of the next shot (cyclically) instead of the shot's own."""

    def decode_shots_fired(self, detections, fired, sampler):
        n = fired.num_shots
        order = [(s + 1) % n for s in range(n)]
        mech, coeff, coeff_counts, counts = [], [], [], []
        for s in order:
            lo, hi = fired.offsets[s], fired.offsets[s + 1]
            counts.append(hi - lo)
            for e in range(lo, hi):
                mech.append(fired.mechanism_index[e])
                c = fired.coefficients[fired.coefficient_offsets[e]:fired.coefficient_offsets[e + 1]]
                coeff.extend(c.tolist())
                coeff_counts.append(len(c))
        shifted = FiredMechanisms(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                                  np.asarray(mech, dtype=np.int64),
                                  np.concatenate([[0], np.cumsum(coeff_counts)]).astype(np.int64),
                                  np.asarray(coeff, dtype=np.int64))
        return super().decode_shots_fired(detections, shifted, sampler)


@pytest.mark.parametrize("fault_count", [None, 2])
def test_each_shot_gets_its_own_fired_list(fault_count):
    """
    On a seeded stream, the genie makes no error, and a genie handed the next shot's list fails
    exactly on the shots whose observables differ from the next shot's. With the check on, the
    shifted lists are refused.
    """
    q, shots = 3, 3000
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.1))
    worker.init_worker({"t": WorkerTask("t", q, dem, "genie", ())}, {})
    compiled = worker._get_compiled("t")

    def draw():
        compiled.sampler = dem.compile_sampler(21, dtype=compiled.sampler.dtype)
        if fault_count is None:
            return run_batch("t", shots)[1]
        return run_fault_count_batch("t", [(fault_count, shots)])[1]

    assert draw().errors == 0
    reference = dem.compile_sampler(21)
    obs = (reference.sample(shots) if fault_count is None else reference.sample_with_fault_count(fault_count, shots))[1]
    expected = int((obs != np.roll(obs, -1, axis=0)).any(axis=1).sum())
    assert expected > shots // 10
    compiled.decoder = _ShiftedGenie(dem.num_observables, check_detections=False)
    assert draw().errors == expected
    compiled.decoder = _ShiftedGenie(dem.num_observables, check_detections=True)
    with pytest.raises(ValueError, match="another shot's list"):
        draw()


def test_genie_refuses_plain_decoding():
    compiled = GenieDecoder().compile_decoder_for_dem(DetectorErrorModel.from_circuit(repetition_circuit()))
    with pytest.raises(TypeError, match="fired mechanisms"):
        compiled.decode_shots(np.zeros((1, 6), dtype=np.int64))


# -- the failed-shot helper -----------------------------------------------------------------------

@pytest.mark.parametrize("fault_count, post", [(None, ()), (3, ()), (None, (0,))])
def test_failed_shots_replay_to_their_syndrome_and_observables(fault_count, post):
    t = Task(repetition_circuit(p=0.05), "union_find", postselection=post)
    dem = t.dem()
    shots = failed_shots(t, 4000, seed=9, limit=5, fault_count=fault_count)
    assert len(shots) == 5
    assert shots == failed_shots(t, 4000, seed=9, limit=5, fault_count=fault_count)   # reproducible
    for shot in shots:
        assert shot.predicted != shot.observed
        lists = FiredMechanisms(np.array([0, len(shot.mechanisms)], dtype=np.int64),
                                np.array([m.index for m in shot.mechanisms], dtype=np.int64),
                                np.concatenate([[0], np.cumsum([len(m.coefficients) for m in shot.mechanisms])]
                                               ).astype(np.int64),
                                np.array([c for m in shot.mechanisms for c in m.coefficients], dtype=np.int64))
        det, obs = dem.apply_fired(lists)
        assert {int(j): int(det[0, j]) for j in np.flatnonzero(det[0])} == shot.syndrome
        assert tuple(obs[0].tolist()) == shot.observed
        for m in shot.mechanisms:
            assert m.source == dem.mechanisms[m.index].source and m.source
        if post:
            assert all(det[0, j] == 0 for j in post)
        if fault_count is not None:
            counted = [m for m in shot.mechanisms if 0 < m.probability < 1]
            assert len(counted) == fault_count
    assert failed_shots(t, 4000, seed=9, limit=None, fault_count=fault_count)[:5] == shots
    assert failed_shots(Task(repetition_circuit(p=0.05), "genie"), 2000, seed=9) == []


@pytest.mark.parametrize("post", [(), (0, 3)])
def test_fault_count_batch_decodes_sparse_rows_as_the_dense_path(post):
    """A decoder with decode_shots_sparse gets the non-zero detectors of the fault-count rows."""
    q, shots = 3, 4000
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.05))
    worker.init_worker({"t": WorkerTask("t", q, dem, "union_find", post)}, {})
    compiled = worker._get_compiled("t")
    for k in (1, 4):
        compiled.sampler = dem.compile_sampler(5, dtype=compiled.sampler.dtype)
        _, totals, per_k = run_fault_count_batch("t", [(k, shots)])
        det, obs, discards = dem.compile_sampler(5).sample_with_fault_count(k, shots, postselect=np.array(post, dtype=np.int64))
        predictions = worker._decode_batch_counted(compiled.decoder, det, 1)[0]
        errors = int(((predictions - obs) % q != 0).any(axis=1).sum())
        assert per_k == [(k, shots, errors, discards)] and (errors > 0) == (k > 1)

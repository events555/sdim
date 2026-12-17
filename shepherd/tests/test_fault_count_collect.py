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
    shots = 150_000 if post else 60_000      # post-selection keeps about a third of the shots
    direct = collect(tasks=[t], num_workers=0, max_shots=shots)[0]
    fc = collect(tasks=[t], num_workers=0, max_shots=shots, sampling="fault_count")[0]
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
    for bad in ({"kmin": True}, {"kmax": False}):
        with pytest.raises(ValueError, match="non-negative integer"):
            FaultCountSampling(**bad)


def test_window_refusals():
    dem = Task(repetition_circuit(p=0.05), "none").dem()
    n = sum(1 for m in dem.mechanisms if 0 < m.probability < 1 and any(map(len, m.generators)))
    chosen = FaultCountSampling().window(dem)[1]
    with pytest.raises(ValueError, match=f"kmin = {chosen + 1} is above kmax = {chosen}, the smallest"):
        FaultCountSampling(kmin=chosen + 1).window(dem)
    for kw in ({"kmin": n + 1}, {"kmin": n + 1, "kmax": n + 5}):
        with pytest.raises(ValueError, match=f"above the {n} mechanisms that count in K"):
            FaultCountSampling(**kw).plan(dem)
    # A window that only ends above n is kept: its strata above n have P(K = k) = 0.
    plan = FaultCountSampling(kmin=n - 1, kmax=n + 2).plan(dem)
    assert plan.probabilities[0] > 0 and not plan.probabilities[2:].any()


def test_neyman_allocation_moves_shots_to_the_strata_that_matter():
    t = Task(repetition_circuit(p=0.03), "union_find")
    fc = collect(tasks=[t], num_workers=0, max_shots=60_000, start_batch_shots=64,
                 sampling=FaultCountSampling(allocation="neyman"))[0].fault_count
    share = fc.shots / fc.shots.sum()
    weight = fc.probabilities * np.sqrt(fc.estimate().rates * (1 - fc.estimate().rates))
    # The heaviest strata by P(K = k) sqrt(f (1 - f)) get the most shots, the far tail almost none.
    assert share[np.argmax(weight)] > 0.2
    assert share[-1] < 0.01


def test_max_errors_counts_effective_errors_of_the_stratified_estimate():
    t = Task(repetition_circuit(p=0.03), "union_find")
    s = collect(tasks=[t], num_workers=0, max_shots=10**7, max_errors=200, start_batch_shots=64,
                max_batch_shots=512, sampling="fault_count")[0]
    n, e = s.effective_counts()
    est = s.fault_count.estimate()
    assert 200 <= e < 400 and s.shots < 10**7
    assert e == pytest.approx(est.estimate ** 2 * (1 - est.estimate) / est.standard_error ** 2)
    assert est.standard_error / est.estimate < 200 ** -0.5
    # Raw errors, mostly from the strata of many faults, would have stopped it much earlier.
    assert s.errors > 2 * e


def test_effective_counts():
    assert TaskStats("x", "none", shots=10, errors=2, discards=1).effective_counts() == (9.0, 2.0)
    plan = FaultCountStats.empty(0, [0.5, 0.3, 0.2], 0.0, 0.0, True)
    assert TaskStats("x", "none", fault_count=plan).effective_counts() == (0.0, 0.0)
    plan.shots[:] = [1, 100, 100]
    clean = TaskStats("x", "none", shots=201, fault_count=plan)
    # No failure: e = 0 and n from the rule-of-three bound, 3 / (0.3 * 3 / 100 + 0.2 * 3 / 100).
    assert clean.effective_counts() == (pytest.approx(200.0), 0.0)
    plan.errors[:] = [0, 10, 40]
    s = TaskStats("x", "none", shots=201, errors=50, fault_count=plan)
    n, e = s.effective_counts()
    r = 0.3 * 0.1 + 0.2 * 0.4
    se = math.hypot(0.3 * math.sqrt(0.09 / 100), 0.2 * math.sqrt(0.24 / 100))
    assert e / n == pytest.approx(r) and n == pytest.approx(r * (1 - r) / se ** 2)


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


# -- analysis -------------------------------------------------------------------------------------

def test_fits_on_fault_count_rows_agree_with_direct_rows(tmp_path, monkeypatch):
    """
    The crossings and the joint fit read the stratified rate of a fault-count row, with the counts
    of direct sampling of the same standard error, and land where those of direct rows do.
    """
    from shepherd.analysis import _arrays, crossings, load_results, thresholds

    def seeded_sampler(dem, dtype=np.int64):
        return dem.compile_sampler(seed=1234, dtype=dtype)

    monkeypatch.setattr(worker, "compile_task_sampler", seeded_sampler)

    tasks = []
    for L in (3, 5):
        for p in (0.008, 0.0095, 0.011, 0.0125, 0.014):
            t = surface_task(L=L, p=p)
            t.json_metadata.update(d=L, n=L * L, k=1)
            tasks.append(t)
    found = {}
    for sampling in ("direct", "fault_count"):
        path = tmp_path / f"{sampling}.jsonl"
        collect(tasks=tasks, num_workers=0, max_shots=20_000, sampling=sampling, save_resume_filepath=path)
        rows = load_results(path)
        _, _, n, e = _arrays(rows)
        assert np.allclose(e / n, [r["ler"] for r in rows], rtol=1e-12)
        if sampling == "fault_count":
            assert all(r["errors"] / (r["shots"] - r["discards"]) > 1.5 * r["ler"] for r in rows)
            assert all(r["discard_rate"] == 0.0 for r in rows)
        [cross] = crossings(rows, bootstrap=40)
        [fit] = thresholds(rows, bootstrap=40)
        assert cross["p_cross"] is not None and fit["p_th"] is not None, (cross, fit)
        found[sampling] = cross, fit
    for a, b in zip(found["direct"], found["fault_count"]):
        key = "p_cross" if "p_cross" in a else "p_th"
        # The two 95% intervals overlap, and each holds the other's estimate within its width.
        assert a["p_lo"] < b["p_hi"] and b["p_lo"] < a["p_hi"], (a, b)
        assert abs(a[key] - b[key]) < max(a["p_hi"] - a["p_lo"], b["p_hi"] - b["p_lo"]), (a, b)


@pytest.mark.parametrize("decoder, post", [("union_find", ()), ("none", (0, 3)), ("genie", (1,))])
def test_fault_count_strata_are_drawn_in_chunks_of_the_same_stream(decoder, post, monkeypatch):
    """Chunks of 256 shots give the counts of one call per stratum, for each decoding path."""
    q, shots = 3, 1000
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.05))
    worker.init_worker({"t": WorkerTask("t", q, dem, decoder, post)}, {})
    compiled = worker._get_compiled("t")
    strata = [(1, shots), (3, shots), (5, 300)]
    out = {}
    for values in (1, 1 << 40):
        monkeypatch.setattr(worker, "FAULT_COUNT_CHUNK_VALUES", values)
        assert (worker.fault_count_chunk_shots(compiled.sampler) == 256) == (values == 1)
        compiled.sampler = dem.compile_sampler(7, dtype=compiled.sampler.dtype)
        _, totals, per_k = run_fault_count_batch("t", strata)
        out[values] = per_k, totals.errors, totals.discards
    assert out[1] == out[1 << 40]
    reference = dem.compile_sampler(7)
    for (k, n), (k2, n2, errors, discards) in zip(strata, out[1][0]):
        _, obs, dropped = reference.sample_with_fault_count(k, n, postselect=np.array(post, dtype=np.int64))
        assert (k2, n2, discards) == (k, n, dropped)
        if decoder == "none":
            assert errors == int((obs != 0).any(axis=1).sum())


def test_progress_counts_exhausted_fault_count_tasks_as_done(capsys):
    from shepherd.collect import _print_progress
    plan = FaultCountStats.empty(0, [1.0], 0.0, 0.0, True)
    plan.shots[0] = 1
    totals = {"a": TaskStats("a", "none", shots=1, fault_count=plan), "b": TaskStats("b", "none", shots=5)}
    _print_progress(totals, 100, None, {"a"})
    assert "1/2 tasks done" in capsys.readouterr().err


def test_fault_count_rows_without_kept_shots(tmp_path):
    """No kept shot: the rate is nan as in direct mode, the interval (0, 1), and nothing raises."""
    from shepherd.analysis import load_results
    path = tmp_path / "r.jsonl"
    every = FaultCountStats.empty(0, [0.5, 0.5], 0.0, 0.0, False)
    every.shots[:] = every.discards[:] = [10, 20]
    # Only stratum 1 sampled, all discarded: the unsampled stratum keeps kept_probability above 0.
    some = FaultCountStats.empty(0, [0.5, 0.5], 0.0, 0.0, False)
    some.shots[1] = some.discards[1] = 20
    rows = [TaskStats(i, "none", {"p": i}, int(f.shots.sum()), 0, int(f.discards.sum()), 0.1, fault_count=f)
            for i, f in (("a", every), ("b", some))]
    for s in rows:
        assert math.isnan(s.logical_error_rate)
        s.error_rate_interval()
    assert rows[0].to_row()["fault_count"]["upper_bound"] == 1.0
    path.write_text("".join(json.dumps(s.to_row()) + "\n" for s in rows))
    for r in load_results(path):
        assert math.isnan(r["ler"]) and (r["ler_lo"], r["ler_hi"]) == (0.0, 1.0)

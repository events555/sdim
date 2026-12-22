"""
Tasks whose circuit has T gates: sampled exactly by `sdim.magic`, post-selected and decoded.

The circuit is a T-state verification: qudit 0 holds T|+>, each round measures its stabilizer
T X T^dag with an ancilla, detector r compares round r with round r - 1, and the observable reads
the output after the ideal T_INV. Noise comes from `NoiseModel.standard`, with T and T_INV among
the noisy single-qudit gates.

The checks:
  * a task with T gates builds the `MagicDetectorErrorModel` of its circuit, a task without them
    the `DetectorErrorModel`, and the decoder model of a Clifford task is its DEM itself,
  * the id of a task without T gates is still the hash of its `DetectorErrorModel` text, as it
    was before tasks could have T gates,
  * a batch of the worker counts exactly the discards and errors of the magic sampler's rows
    for the same seed, filtered by the post-selected detectors,
  * `collect` runs such tasks at small and large q, with "none" and "union_find",
  * the first-order decoder model is built once per model, in the collecting process, and not at
    all for "none" or for settings that read no model,
  * a Study whose experiment has T gates runs through the same tasks,
  * a circuit outside the class of `sdim.magic` and a bad postselection are refused by name,
  * fault-count sampling is refused for a task with T gates, whose exact sampler draws no shots of
    a fixed fault count, before anything is sampled; the "genie" and any decoder that `needs_fired`
    get the fired faults of the magic sampler and predict from their exact law; a Clifford task
    keeps both, with its DEM as its decoder model,
  * a task with SPP, a Clifford gate that only `sdim.magic` runs, builds the magic model too, and
    samples the law of the same circuit written with the P gate, and a task with a Pauli fed back
    from a record samples the law of the same circuit with the measurement deferred.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import types

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")
from sdim import Circuit  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

import shepherd.worker as worker  # noqa: E402
from shepherd.codes.css import repetition_code  # noqa: E402
from shepherd.collect import FaultCountSampling, _resolved_settings, collect  # noqa: E402
from shepherd.debug import failed_shots  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.experiment import Experiment  # noqa: E402
from shepherd.noise_model import NoiseModel  # noqa: E402
from shepherd.stats import read_stats_file  # noqa: E402
from shepherd.study import Study, run_study  # noqa: E402
from shepherd.task import Task, decoder_model, has_t_gates, is_magic_model  # noqa: E402


def noise(q: int, p: float) -> NoiseModel:
    return NoiseModel.standard(q, p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=p,
                               single_qudit_gates=("H", "T", "T_INV"), measurements={"M_X": "X"},
                               resets={"RESET": "Z"})


def verification(q: int, rounds: int, p: float = 0.003, t_gates: bool = True) -> Circuit:
    return noise(q, p).apply(noiseless_verification(q, rounds, t_gates))


def noiseless_verification(q: int, rounds: int, t_gates: bool = True) -> Circuit:
    c = Circuit(2, q)
    c.add_gate("H", 0)
    if t_gates:
        c.add_gate("T", 0)
    c.add_gate("TICK")
    for r in range(rounds):
        c.add_gate("H", 1)
        if t_gates:
            c.add_gate("T_INV", 0)
        c.add_gate("TICK")
        c.add_gate("CNOT", 1, 0)
        c.add_gate("TICK")
        if t_gates:
            c.add_gate("T", 0)
        c.add_gate("M_X", 1)
        c.add_gate("RESET", 1)
        c.add_gate("TICK")
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if r else "rec[-1]")
    if t_gates:
        c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("q", [3, 65537, 1000003])
def test_task_picks_the_model_by_its_gates(q):
    with_t = Task(verification(q, 2), "none")
    without = Task(verification(q, 2, t_gates=False), "none")
    assert has_t_gates(with_t.circuit) and not has_t_gates(without.circuit)
    assert isinstance(with_t.dem(), magic.MagicDetectorErrorModel)
    assert type(without.dem()) is DetectorErrorModel
    assert decoder_model(without.dem()) is without.dem()
    lines = decoder_model(with_t.dem())
    assert lines.num_detectors == 2 and lines.num_observables == 1
    assert with_t.strong_id() != without.strong_id()
    # The id is a function of the model text: a second task of the same circuit has the same id.
    assert Task(verification(q, 2), "none").strong_id() == with_t.strong_id()


def _clifford_id(circuit, decoder, postselection, metadata):
    """The strong_id of a task as task.py computed it before tasks could have T gates."""
    payload = {"schema": "shepherd-task-v2", "dem": str(DetectorErrorModel.from_circuit(circuit)),
               "decoder": decoder, "decoder_version": getattr(Decoder.lookup(decoder), "version", None),
               "postselection": list(postselection), "json_metadata": metadata}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("q", [3, 1000003, 2147483629])
@pytest.mark.parametrize("decoder, postselection", [("none", (0, 1)), ("union_find", ())])
def test_a_task_without_t_gates_keeps_its_id(q, decoder, postselection):
    circuit = verification(q, 2, t_gates=False)
    task = Task(circuit, decoder, {"q": q}, postselection=postselection)
    assert task.strong_id() == _clifford_id(circuit, decoder, postselection, {"q": q})
    # Its decoders are compiled from that same model, so their cache keys do not move either.
    assert decoder_model(task.dem()) is task.dem() and str(task.dem()) == str(DetectorErrorModel.from_circuit(circuit))


@pytest.mark.parametrize("q", [3, 5, 1000003, 2147483629])
@pytest.mark.parametrize("decoder", ["none", "union_find"])
def test_worker_batch_counts_the_rows_of_the_magic_sampler(q, decoder, monkeypatch):
    """With the sampler's seed fixed, a batch counts exactly what the sampler's rows give."""
    rounds, shots, seed = 3, 4000, 99
    task = Task(verification(q, rounds, p=0.02), decoder, postselection=range(rounds))
    i = task.strong_id()
    monkeypatch.setattr(worker, "compile_task_sampler",
                        lambda model, dtype: magic.compile_sampler(model, seed=seed, dtype=dtype))
    worker.init_worker({i: worker.WorkerTask(i, q, task.dem(), decoder, task.postselection)}, {})
    _, stats = worker.run_batch(i, shots)
    det, obs = magic.compile_sampler(task.dem(), seed=seed).sample(shots)
    keep = ~np.any(det != 0, axis=1)
    assert stats.shots == shots and stats.discards == int((~keep).sum()) > 0
    compiled = worker._get_compiled(i).decoder
    predictions = np.asarray(compiled.decode_shots(det[keep]))
    assert stats.errors == int(np.any((predictions - obs[keep]) % q != 0, axis=1).sum())


def phase_verification(q: int, rounds: int, product: bool) -> Circuit:
    """The noisy verification circuit with P in place of T, written as SPP about Z0 when `product` is True."""
    c = Circuit(2, q)

    def phase(inverse: bool) -> None:
        if product:
            c.add_gate("SPP_INV" if inverse else "SPP", "Z0")
        else:
            c.add_gate("P_INV" if inverse else "P", 0)

    c.add_gate("H", 0)
    phase(False)
    c.add_gate("TICK")
    for r in range(rounds):
        c.add_gate("H", 1)
        phase(True)
        c.add_gate("TICK")
        c.add_gate("CNOT", 1, 0)
        c.add_gate("TICK")
        phase(False)
        c.add_gate("M_X", 1)
        c.add_gate("RESET", 1)
        c.add_gate("TICK")
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if r else "rec[-1]")
    phase(True)
    c.add_gate("M_X", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return noise(q, 0.01).apply(c)


@pytest.mark.parametrize("q", [3, 1000003])
def test_a_task_with_spp_runs_on_the_magic_model(q):
    spp, plain = phase_verification(q, 3, True), phase_verification(q, 3, False)
    assert has_t_gates(spp) and not has_t_gates(plain)
    # The noise model reads the qudit of SPP from its Pauli product: both circuits get the same noise.
    assert ([(o.name, o.qudit_index, o.params) for o in spp.operations if o.name == "N1"]
            == [(o.name, o.qudit_index, o.params) for o in plain.operations if o.name == "N1"])
    tasks = [Task(c, "none", {"q": q, "spp": product}, postselection=range(3))
             for c, product in ((spp, True), (plain, False))]
    assert isinstance(tasks[0].dem(), magic.MagicDetectorErrorModel)
    assert type(tasks[1].dem()) is DetectorErrorModel
    results = {s.json_metadata["spp"]: s for s in collect(tasks=tasks, num_workers=0, max_shots=40_000)}
    a, b = results[True], results[False]
    assert a.shots == b.shots == 40_000
    # SPP about Z0 is the P gate, so the two tasks sample one law: the same discard and error rates.
    for x, y, n, m in ((a.discards, b.discards, a.shots, b.shots),
                       (a.errors, b.errors, a.shots - a.discards, b.shots - b.discards)):
        pooled = (x + y) / (n + m)
        assert abs(x / n - y / m) < 5 * np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / m)) + 1e-4


def feedback_check(q: int, feedback: bool) -> Circuit:
    """
    Qudit 0 in |+> is read, and the read value moves qudit 1 from |0> by X^r, by feedback on the
    record or by a CNOT before the readout. The detector compares the two readouts. Both get the
    same noise: before the readout of qudit 0 on both qudits, and on qudit 1 after the move.
    """
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], noise_channel="d", prob=0.02)
    if feedback:
        c.add_gate("M", 0)
        c.add_gate("CNOT", "rec[-1]", 1)
    else:
        c.add_gate("CNOT", 0, 1)
        c.add_gate("M", 0)
    c.add_gate("N1", 1, noise_channel="d", prob=0.02)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return c


@pytest.mark.parametrize("q", [3, 1000003])
def test_a_task_with_feedback_runs_on_the_magic_model(q):
    fed, coherent = feedback_check(q, True), feedback_check(q, False)
    assert has_t_gates(fed) and not has_t_gates(coherent)
    tasks = [Task(c, "none", {"q": q, "feedback": f}, postselection=[0]) for c, f in ((fed, True), (coherent, False))]
    assert isinstance(tasks[0].dem(), magic.MagicDetectorErrorModel)
    assert type(tasks[1].dem()) is DetectorErrorModel
    results = {s.json_metadata["feedback"]: s for s in collect(tasks=tasks, num_workers=0, max_shots=40_000)}
    a, b = results[True], results[False]
    assert a.shots == b.shots == 40_000 and a.discards > 0
    # Deferring the measurement does not change the law, so the two discard the same share of shots.
    pooled = (a.discards + b.discards) / (a.shots + b.shots)
    assert abs(a.discards / a.shots - b.discards / b.shots) < 5 * np.sqrt(pooled * (1 - pooled) * 2 / a.shots)


@pytest.mark.parametrize("q", [3, 5, 65537, 1000003])
def test_collect_runs_post_selected_magic_tasks(q):
    tasks = [Task(verification(q, 3, p=0.01), "none", {"q": q}, postselection=range(3)),
             Task(verification(q, 3, p=0.01), "union_find", {"q": q, "decoded": True})]
    results = {s.decoder: s for s in collect(tasks=tasks, num_workers=0, max_shots=20_000)}
    post, decoded = results["none"], results["union_find"]
    assert post.shots == decoded.shots == 20_000
    assert 0 < post.discards < post.shots and decoded.discards == 0
    # The exact law: the post-selected error rate of the collected shots is that of the sampler.
    det, obs, discarded = magic.compile_sampler(tasks[0].dem(), seed=1).sample(200_000, postselect=range(3))
    rate = np.count_nonzero(obs[:, 0]) / det.shape[0]
    kept = post.shots - post.discards
    assert abs(post.errors / kept - rate) < 5 * np.sqrt(rate * (1 - rate) / kept) + 1e-3
    assert abs(post.discards / post.shots - discarded / 200_000) < 0.01


@pytest.fixture
def builds(monkeypatch):
    """The ids of the models whose first-order decoder model is built, one entry per build."""
    calls: list[int] = []
    build = magic.MagicDetectorErrorModel.to_generator_lines

    def counted(self, *args, **kwargs):
        calls.append(id(self))
        return build(self, *args, **kwargs)

    monkeypatch.setattr(magic.MagicDetectorErrorModel, "to_generator_lines", counted)
    return calls


class _DefaultSettings(Decoder):
    """Keeps the default resolved_params, which reads no model; compiles what "union_find" does."""

    def compile_decoder_for_dem(self, dem):
        return Decoder.create("union_find").compile_decoder_for_dem(dem)


def test_a_model_is_no_magic_model_while_another_thread_imports_sdim_magic(monkeypatch):
    """Until its class exists, the half-loaded module holds no name of it, and no model can be one."""
    monkeypatch.setitem(sys.modules, "sdim.magic", types.ModuleType("sdim.magic"))
    assert not is_magic_model(DetectorErrorModel(2, 1, 0, []))


@pytest.mark.parametrize("decoder, expected", [("none", 0), ("union_find", 1), ("default_settings", 1)])
def test_the_decoder_model_is_built_once_and_only_for_a_decoder_that_reads_it(decoder, expected, builds):
    custom = {"default_settings": _DefaultSettings()} if decoder == "default_settings" else {}
    task = Task(verification(3, 3, p=0.01), decoder, postselection=range(3))
    _resolved_settings({task.strong_id(): task}, custom)
    assert len(builds) == (1 if decoder == "union_find" else 0)
    collect(tasks=[task], custom_decoders=custom, num_workers=0, max_shots=2000)
    collect(tasks=[task], custom_decoders=custom, num_workers=0, max_shots=2000)
    assert len(builds) == expected
    reader = custom.get(decoder) or Decoder.lookup(decoder)
    assert (decoder_model(task.dem(), reader) is task.dem()) == (expected == 0)
    assert len(builds) == expected


def test_a_worker_compiles_from_the_decoder_model_it_is_sent(builds):
    task = Task(verification(5, 3, p=0.01), "union_find")
    i = task.strong_id()
    lines = decoder_model(task.dem())
    # As a spawned worker gets it: a copy of the model, whose id the collecting process never saw.
    sent = pickle.loads(pickle.dumps(worker.WorkerTask(i, 5, task.dem(), "union_find", (), lines)))
    worker.init_worker({i: sent}, {})
    _, stats = worker.run_batch(i, 500)
    assert stats.shots == 500 and len(builds) == 1


class _Verification(Experiment, name="t_state_verification_test"):
    """The circuit of `verification` as an experiment (the code only sets the dimension)."""

    def __init__(self, dimension: int, rounds: int = 2):
        self.dimension, self.rounds = dimension, rounds

    def build(self, code) -> Circuit:
        return noiseless_verification(self.dimension, self.rounds)

    def expected_observables(self, code) -> np.ndarray:
        return np.zeros(1, dtype=np.int64)


def test_a_study_with_t_gates_runs_its_magic_tasks(tmp_path, builds):
    study = Study(name="t_state_verification", description="", experiment="t_state_verification_test",
                  experiment_params={"rounds": 3}, codes=lambda: [repetition_code(3, 3), repetition_code(3, 5)],
                  noise=noise, ps=[0.01], decoders=["none", "union_find"], max_shots=2000, max_errors=None)
    points = study.points()
    assert [pt.task.decoder for pt in points] == ["none", "union_find"] * 2
    for a, b in zip(points[::2], points[1::2]):
        assert isinstance(a.task.dem(), magic.MagicDetectorErrorModel) and a.task.dem() is b.task.dem()
    stats = run_study(study, results_dir=tmp_path, num_workers=0, print_progress=False)
    assert len(stats) == 4 and all(s.shots == 2000 for s in stats)
    assert len(builds) == 2       # one per model, for "union_find" only


def test_a_circuit_outside_the_class_is_refused_by_name():
    c = Circuit(1, 3)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(magic.MagicCircuitError):
        Task(c, "none").dem()


def test_postselection_outside_the_magic_model_is_refused():
    with pytest.raises(ValueError, match="postselection refers to detectors"):
        Task(verification(3, 2), "none", postselection=(0, 5)).dem()


@pytest.mark.parametrize("sampling", ["fault_count", FaultCountSampling(kmin=0, kmax=3)])
def test_fault_count_sampling_is_refused_for_t_gates_before_anything_runs(sampling, tmp_path, builds):
    path = tmp_path / "rows.jsonl"
    tasks = [Task(verification(3, 2, t_gates=False), "union_find"), Task(verification(3, 2), "union_find")]
    with pytest.raises(ValueError, match="sampling='fault_count' is not supported for a circuit with T gates"):
        collect(tasks=tasks, num_workers=0, max_shots=1000, sampling=sampling, save_resume_filepath=path)
    assert not path.exists() and builds == []


def test_the_genie_runs_for_t_gates(tmp_path):
    """The genie predicts from the exact law of the fired faults: it fails only where they leave the readout open."""
    tasks = [Task(verification(3, 2, p=0.02), decoder, postselection=(0,)) for decoder in ("genie", "union_find")]
    genie, union_find = collect(tasks=tasks, num_workers=0, max_shots=4000)
    assert genie.shots == union_find.shots == 4000
    assert genie.errors <= union_find.errors
    model = tasks[0].dem()
    sampler = magic.compile_sampler(model, seed=3)
    det, obs, fired = sampler.sample(2000, return_fired=True)
    predictions = sampler.predict_fired(det, fired)
    exact = magic.compile_corrector(model).correct(det, worker_fired_hypothesis(model, fired))
    lossy = exact.lossy
    assert ((predictions != obs).any(axis=1) <= lossy).all()


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_genie_fails_with_t_gates_and_never_without(q):
    with_t, without = (Task(verification(q, 2, p=0.05, t_gates=t), "genie") for t in (True, False))
    lossy, exact = collect(tasks=[with_t, without], num_workers=0, max_shots=4000)
    assert lossy.shots == exact.shots == 4000
    assert lossy.errors > 0 and exact.errors == 0


def worker_fired_hypothesis(model, fired):
    from sdim._magic_sample import fired_hypothesis
    return fired_hypothesis(model, fired)


class _FiredWhenCompiled:
    """A custom decoder that does not say `needs_fired`, whose compiled decoder does."""

    def compile_decoder_for_dem(self, dem):
        return Decoder.create("genie").compile_decoder_for_dem(dem)


def test_the_worker_refuses_what_the_magic_sampler_cannot_give(tmp_path):
    path = tmp_path / "rows.jsonl"
    task = Task(verification(3, 2), "fired_when_compiled")
    # A decoder that reads fired lists gets those of the magic sampler.
    stats = collect(tasks=[task], custom_decoders={"fired_when_compiled": _FiredWhenCompiled()}, num_workers=0,
                    max_shots=1000, save_resume_filepath=path)
    assert stats[0].shots == 1000
    i = task.strong_id()
    worker.init_worker({i: worker.WorkerTask(i, 3, task.dem(), "none", ())}, {})
    with pytest.raises(ValueError, match="sampling='fault_count' is not supported"):
        worker.run_fault_count_batch(i, [(1, 256)])
    with pytest.raises(ValueError, match="failed_shots is not supported for a circuit with T gates"):
        failed_shots(task, 100, seed=1, custom_decoders={"fired_when_compiled": _FiredWhenCompiled()})


def test_a_clifford_task_keeps_fault_count_sampling_and_the_genie(builds):
    tasks = [Task(verification(3, 2, p=0.02, t_gates=False), decoder, postselection=range(2))
             for decoder in ("genie", "union_find")]
    for sampling in ("direct", "fault_count"):
        genie, union_find = collect(tasks=tasks, num_workers=0, max_shots=4000, sampling=sampling)
        assert genie.errors == 0 and genie.shots > 0 and union_find.shots > 0
        assert (genie.fault_count is not None) == (union_find.fault_count is not None) == (sampling == "fault_count")
    for decoder in ("genie", "union_find", "none"):
        assert decoder_model(tasks[0].dem(), Decoder.lookup(decoder)) is tasks[0].dem()
    assert builds == []

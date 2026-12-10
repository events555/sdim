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
  * `collect` runs such tasks at small and large d, with "none" and "union_find",
  * a circuit outside the class of `sdim.magic` and a bad postselection are refused by name.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")
from sdim import Circuit  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

import shepherd.worker as worker  # noqa: E402
from shepherd.collect import collect  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.noise_model import NoiseModel  # noqa: E402
from shepherd.task import Task, decoder_model, has_t_gates  # noqa: E402


def verification(q: int, rounds: int, p: float = 0.003, t_gates: bool = True) -> Circuit:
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
    noise = NoiseModel.standard(q, p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=p,
                                single_qudit_gates=("H", "T", "T_INV"), measurements={"M_X": "X"},
                                resets={"RESET": "Z"})
    return noise.apply(c)


@pytest.mark.parametrize("q", [3, 65537])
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


@pytest.mark.parametrize("q", [3, 2147483629])
@pytest.mark.parametrize("decoder, postselection", [("none", (0, 1)), ("union_find", ())])
def test_a_task_without_t_gates_keeps_its_id(q, decoder, postselection):
    circuit = verification(q, 2, t_gates=False)
    task = Task(circuit, decoder, {"q": q}, postselection=postselection)
    assert task.strong_id() == _clifford_id(circuit, decoder, postselection, {"q": q})
    # Its decoders are compiled from that same model, so their cache keys do not move either.
    assert decoder_model(task.dem()) is task.dem() and str(task.dem()) == str(DetectorErrorModel.from_circuit(circuit))


@pytest.mark.parametrize("q", [3, 5, 2147483629])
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


@pytest.mark.parametrize("q", [3, 5, 65537])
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

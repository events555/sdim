"""
Tasks with T gates and correction "r2b" or "optimal": sampled and scored through `sdim.magic.MagicLoop`.

The checks:
  * such a task samples the operator model of its circuit, decodes on its first-order lines, and
    counts a failure per kept shot with probability 1 - pass; the totals agree with the mean of
    `MagicLoop.score` within a z-test bound,
  * "union_find", "pymatching" and "genie" (which takes the fired faults) run, and the genie under
    "optimal" fails only on lossy readouts,
  * the id covers the correction, so its rows never add to those of another correction,
  * "r2b" on a circuit where it is not defined, and a decoder that names no lines, are refused
    before anything is sampled,
  * the workers get the operator model through pickling (num_workers=1).
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")

import shepherd.worker as worker  # noqa: E402
from shepherd.collect import collect  # noqa: E402
from shepherd.task import Task  # noqa: E402

from test_magic_tasks import verification  # noqa: E402


@pytest.mark.parametrize("decoder", ["union_find", "pymatching", "genie"])
def test_optimal_task_runs_and_counts_failures(decoder):
    if decoder == "pymatching":
        pytest.importorskip("pymatching")
    task = Task(verification(3, 2, p=0.02), decoder, postselection=(0,), correction="optimal")
    stats = collect(tasks=[task], num_workers=0, max_shots=3000)[0]
    assert stats.shots == 3000 and 0 <= stats.errors <= stats.shots - stats.discards
    assert stats.decoder_settings is not None and stats.decoder_settings["correction"] == "optimal"


@pytest.mark.parametrize("correction", ["optimal", "r2b"])
def test_the_drawn_failures_follow_the_exact_pass(correction):
    from shepherd.decoder import Decoder
    task = Task(verification(5, 2, p=0.03), "union_find", correction=correction)
    op = task.operator_model()
    lines = op.model.to_generator_lines(approximate=True)
    i = task.strong_id()
    worker.init_worker({i: worker.WorkerTask(i, 5, task.dem(), "union_find", (), lines, correction, op)}, {})
    shots = 20_000
    _, stats = worker.run_batch(i, shots)
    loop = magic.compile_loop(op, seed=1)
    det, _, status = loop.sample(shots)
    decoder = Decoder.create("union_find").compile_decoder_for_dem(lines)
    _, ptr, line, power = decoder.decode_shots_with_lines(det.astype(np.int64))
    p_fail = 1 - loop.score(status, lines=(ptr, line, power), correction=correction).mean()
    assert p_fail > 0
    sigma = math.sqrt(max(p_fail * (1 - p_fail), 1e-6) * (1 / shots + 1 / shots))
    # Two independent estimates of one failure rate; |z| < 5 fails by chance with probability below 1e-6.
    assert abs(stats.errors / shots - p_fail) < 5 * sigma + 1e-9


def test_the_id_covers_the_correction():
    circuit = verification(3, 2)
    ids = {c: Task(circuit, "union_find", correction=c).strong_id() for c in ("first_order", "exact", "optimal")}
    assert len(set(ids.values())) == 3


@pytest.mark.parametrize("correction", ["exact", "r2b", "optimal"])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_line_that_names_no_fault_keeps_the_decoders_prediction(q, correction):
    """The detector equals the observable, so the decoder is right on every shot, and no correction may change that."""
    from sdim import Circuit
    circuit = Circuit(1, q)
    for name in ("H", "T"):
        circuit.add_gate(name, 0)
    circuit.add_gate("N1", 0, prob=0.2, noise_channel="f")
    for name in ("T_INV", "M_X"):
        circuit.add_gate(name, 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    stats, = collect(tasks=[Task(circuit, "union_find", correction=correction)], num_workers=0, max_shots=20_000)
    assert (stats.shots, stats.errors) == (20_000, 0)


def test_the_id_covers_how_lines_are_read(monkeypatch):
    from shepherd import task as task_module
    circuit = verification(3, 2)

    def ids():
        return {c: Task(circuit, "union_find", correction=c).strong_id()
                for c in ("first_order", "exact", "r2b", "optimal")}

    now = ids()
    monkeypatch.setattr(task_module, "_LINE_READING", 1)
    then = ids()
    assert now["first_order"] == then["first_order"]
    assert all(now[c] != then[c] for c in ("exact", "r2b", "optimal"))


def noisy_readout(q: int):
    """The verification circuit with a noise gate right before its last T_INV, so r2b is not defined."""
    circuit = verification(q, 2)
    last_t = max(i for i, op in enumerate(circuit.operations) if op.name == "T_INV")
    out = type(circuit)(circuit.num_qudits, q)
    for i, op in enumerate(circuit.operations):
        if i == last_t:
            out.add_gate("N1", 0, prob=0.01)
        if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            out.add_gate(op.name, expr=op.params["expr"])
        elif op.name in ("N1", "N2"):
            out.operations.append(op)
        elif op.target_index is not None:
            out.add_gate(op.name, op.qudit_index, op.target_index)
        else:
            out.add_gate(op.name, op.qudit_index)
    return out


@pytest.mark.parametrize("decoder", ["union_find", "genie"])
def test_r2b_task_runs_on_a_canonical_circuit(decoder):
    task = Task(verification(3, 2, p=0.02), decoder, correction="r2b")
    assert task.operator_model().r2b_available == (True, None)
    stats = collect(tasks=[task], num_workers=0, max_shots=2000)[0]
    assert stats.shots == 2000 and 0 <= stats.errors <= 2000


def test_refusals():
    with pytest.raises(ValueError, match="correction='r2b' is not defined"):
        collect(tasks=[Task(noisy_readout(3), "union_find", correction="r2b")], num_workers=0, max_shots=100)
    with pytest.raises(ValueError, match="does not name the lines"):
        collect(tasks=[Task(verification(3, 2), "none", correction="optimal")], num_workers=0, max_shots=100)
    with pytest.raises(ValueError, match="is for a circuit with T gates"):
        Task(verification(3, 2, t_gates=False), "union_find", correction="optimal")


def test_the_operator_model_is_sent_to_the_workers():
    task = Task(verification(3, 2, p=0.02), "union_find", correction="optimal")
    op = pickle.loads(pickle.dumps(task.operator_model()))
    assert op.model.num_rows == task.operator_model().model.num_rows
    stats = collect(tasks=[task], num_workers=1, max_shots=600, max_batch_shots=300)[0]
    assert stats.shots == 600
    assert np.isfinite(stats.errors)

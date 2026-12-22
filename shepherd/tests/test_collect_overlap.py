"""
Calls of `collect` in one process (num_workers=0) that nest or overlap in threads.

Each call must use its own tasks and decoders. They once shared the state of the process, so a
decoder that collected, or a second thread, changed what the first call decoded with.
"""

import json
import sys
import threading

import numpy as np
import pytest
from sdim import Circuit

from shepherd import Task, collect, worker
from shepherd.collect import FaultCountSampling


def noiseless(tag):
    """
    A noiseless qubit whose measurement is the observable, so a decoder that predicts 0 never fails
    and one that predicts 1 always does. The other qubit only has a fault for the fault counts.
    """
    c = Circuit(2, 2)
    c.add_gate("N1", 1, prob=0.25)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return Task(c, "constant", json_metadata={"tag": tag})


class Constant:
    """Predicts `value` for every shot and calls `callback` at one step of each batch or build."""

    deduplicate_syndromes = False

    def __init__(self, value, callback=lambda: None, step="decode"):
        self.value, self.callback, self.step = value, callback, step

    def resolved_params(self, dem):
        return {"value": self.value}

    def compile_decoder_for_dem(self, dem):
        if self.step == "compile":
            self.callback()
        return self

    def decode_shots(self, detections):
        if self.step == "decode":
            self.callback()
        return np.full((len(detections), 1), self.value, dtype=np.int64)


def errors(decoder, tag=0, **kwargs):
    row, = collect(tasks=[noiseless(tag)], num_workers=0, max_shots=12, start_batch_shots=4, max_batch_shots=4,
                   custom_decoders={"constant": decoder}, **kwargs)
    assert row.shots == 12 and row.decoder_settings == {"value": decoder.value}
    return row.errors


@pytest.mark.parametrize("sampling", ["direct", FaultCountSampling(kmin=1, kmax=1)])
@pytest.mark.parametrize("step", ["compile", "decode"])
@pytest.mark.parametrize("tag", [0, 1])
def test_a_decoder_may_collect(tag, step, sampling):
    """The same task (tag 0) or another one, from inside the decoder's build or its batches."""
    inner = []

    def callback():
        if not inner:
            inner.append(None)
            inner[0] = errors(Constant(1), tag, sampling=sampling)

    assert errors(Constant(0, callback, step), sampling=sampling) == 0
    assert inner == [12]


def test_collections_in_threads_keep_their_decoders():
    found = {}
    together = threading.Barrier(2)

    def run(value):
        found[value] = errors(Constant(value, lambda: together.wait(30)))     # batch by batch in step

    threads = [threading.Thread(target=run, args=(value,)) for value in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert found == {0: 0, 1: 12}


def test_an_inline_collection_leaves_the_state_of_the_process_alone():
    before = worker._state
    assert errors(Constant(1)) == 12
    assert worker._state is before


def test_a_results_file_is_read_with_the_settings_of_its_own_call(tmp_path, monkeypatch):
    """
    The file has rows with two values of `value`, which this call's decoder declares without effect.
    A second call that notes other names for a decoder of the same name must not change that.
    """
    path = tmp_path / "rows.jsonl"
    errors(Constant(0), save_resume_filepath=path)
    row = json.loads(path.read_text().splitlines()[0])
    row["decoder_settings"] = {"value": 7}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")

    # shepherd.collect is the function, so its module is read from sys.modules.
    monkeypatch.setattr(sys.modules["shepherd.collect"], "note_settings_without_effect", lambda name, names: None)
    decoder = Constant(0)
    with pytest.raises(ValueError, match="settings"):
        errors(decoder, save_resume_filepath=path)
    decoder.settings_without_effect_on_predictions = ("value",)
    total, = collect(tasks=[noiseless(0)], num_workers=0, max_shots=20, start_batch_shots=4,
                     custom_decoders={"constant": decoder}, save_resume_filepath=path)
    assert total.shots == 20 and total.errors == 0 and total.settings_without_effect == ("value",)

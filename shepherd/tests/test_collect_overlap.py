"""
Calls of `collect` in one process (num_workers=0) that nest or overlap in threads.

Each call must use its own tasks and decoders, and a results file must stay readable. The calls once
shared the state of the process, so a decoder that collected, or a second thread, changed what the
first call decoded with.
"""

import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from sdim import Circuit

from shepherd import Task, collect, stats, worker
from shepherd.collect import FaultCountSampling
from shepherd.stats import FaultCountStats, TaskStats, read_stats_file


@pytest.fixture(autouse=True)
def noted_settings(monkeypatch):
    """`collect` notes the settings its custom decoders declare in the process. Other tests must not see them."""
    monkeypatch.setattr(stats, "_settings_without_effect", dict(stats._settings_without_effect))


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
        if self.step == "settings":
            self.callback()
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


def test_a_nested_collect_does_not_change_which_settings_count(tmp_path):
    """
    The rows in the file were decoded with value 0. The decoder of a nested call has the same name
    and declares `value` without effect. For the outer call, which declares nothing, it still counts.
    """
    path = tmp_path / "rows.jsonl"
    errors(Constant(0), save_resume_filepath=path)
    before = path.read_bytes()
    without_effect = Constant(1)
    without_effect.settings_without_effect_on_predictions = ("value",)
    with pytest.raises(ValueError, match="was decoded with settings"):
        errors(Constant(1, lambda: errors(without_effect), "settings"), save_resume_filepath=path)
    assert path.read_bytes() == before
    total, = collect(tasks=[noiseless(0)], num_workers=0, max_shots=20, start_batch_shots=4,
                     custom_decoders={"constant": without_effect}, save_resume_filepath=path)
    assert (total.shots, total.errors, total.settings_without_effect) == (20, 8, ("value",))


def test_a_registered_decoder_keeps_its_own_settings_after_a_custom_one_of_its_name(tmp_path):
    path = tmp_path / "rows.jsonl"
    task = Task(noiseless(0).circuit, "union_find")
    run = dict(tasks=[task], num_workers=0, start_batch_shots=4, save_resume_filepath=path)
    collect(max_shots=4, **run)
    row = json.loads(path.read_text())
    row["decoder_settings"] = {**row["decoder_settings"], "edges": "lines"}
    path.write_text(json.dumps(row) + "\n")
    custom = Constant(0)
    custom.settings_without_effect_on_predictions = ("edges",)
    collect(tasks=[Task(noiseless(0).circuit, "union_find")], num_workers=0, max_shots=4,
            custom_decoders={"union_find": custom})
    with pytest.raises(ValueError, match="was decoded with settings"):
        collect(max_shots=8, **run)


@pytest.mark.parametrize("step", ["settings", "compile", "decode"])
def test_one_file_never_gets_rows_of_a_task_with_different_settings(tmp_path, step):
    """
    A nested call on the same file and task. Before the outer call reads the file it may write, and
    the outer call then refuses the file. Later, the nested call is refused.
    """
    path = tmp_path / "rows.jsonl"
    refused = []

    def callback():
        if refused:
            return
        refused.append(False)
        try:
            errors(Constant(1), save_resume_filepath=path)
        except ValueError as e:
            assert "another collect in this process" in str(e)
            refused[0] = True

    if step == "settings":
        with pytest.raises(ValueError, match="was decoded with settings"):
            errors(Constant(0, callback, step), save_resume_filepath=path)
    else:
        assert errors(Constant(0, callback, step), save_resume_filepath=path) == 0
    total, = read_stats_file(path).values()
    assert refused == [step != "settings"]
    assert total.shots == 12 and total.errors == (12 if step == "settings" else 0)
    assert not stats._claims


def test_threads_may_share_a_file_with_the_same_settings(tmp_path):
    path = tmp_path / "rows.jsonl"
    together = threading.Barrier(2)
    done = []

    def run(tag):
        done.append(errors(Constant(1, lambda: together.wait(30)), tag, save_resume_filepath=path))

    for tags in ((0, 1), (2, 2)):       # two tasks, then one task twice
        threads = [threading.Thread(target=run, args=(tag,)) for tag in tags]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    assert done == [12] * 4
    assert sorted(s.shots for s in read_stats_file(path).values()) == [12, 12, 24]


@pytest.mark.parametrize("tail, kept", [("", True), ('{"strong_id": "ab', False), ("[1, 2]", False)])
def test_appending_keeps_a_last_row_without_a_line_feed(tmp_path, tail, kept):
    path = tmp_path / "rows.jsonl"
    errors(Constant(0), save_resume_filepath=path)
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows) if kept else "\n".join([*rows, tail]), newline="\n")
    total, = collect(tasks=[noiseless(0)], num_workers=0, max_shots=20, start_batch_shots=4,
                     custom_decoders={"constant": Constant(0)}, save_resume_filepath=path)
    assert total.shots == 20
    assert read_stats_file(path)[total.strong_id].shots == 20
    assert path.read_text().startswith("\n".join(rows) + "\n") and path.read_text().endswith("\n")


def test_a_row_is_made_without_changing_the_totals(monkeypatch):
    counts = FaultCountStats.empty(0, [0.5, 0.5], 0, 0, True)
    counts.shots[:] = [1, 9]
    total = TaskStats("task", "none", shots=10, fault_count=counts)
    changed = []
    plain = TaskStats.__setattr__
    monkeypatch.setattr(TaskStats, "__setattr__",
                        lambda self, name, value: (changed.append(name) if self is total else None,
                                                   plain(self, name, value))[1])
    assert total.to_row()["fault_count"]["shots"] == [1, 9]
    assert changed == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_during_a_collect_of_another_thread_may_use_its_file(tmp_path):
    code = f"""
import os, sys, threading
sys.path[:0] = {sys.path!r}
from test_collect_overlap import Constant, errors
held, go = threading.Event(), threading.Event()
def hold():
    held.set(); go.wait(60)
path = {str(tmp_path / "rows.jsonl")!r}
other = threading.Thread(target=lambda: errors(Constant(0, hold), save_resume_filepath=path)); other.start()
held.wait(60)
pid = os.fork()
if pid == 0:
    os._exit(0 if errors(Constant(1), save_resume_filepath=path) == 12 else 3)
code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
go.set(); other.join()
sys.exit(code)
"""
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0, run.stderr

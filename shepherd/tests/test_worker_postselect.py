"""
Post-selection in `run_batch`, which asks the sampler to drop the shots with a flagged detector.

The oracle is the filter `run_batch` used before: sample every attempted shot, drop the rows in
which a post-selected detector is non-zero with NumPy, decode the rest. On the same seeded stream
both give the same statistics, and a results file written from them has the same fields.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel
from shepherd import worker
from shepherd.collect import collect
from shepherd.stats import read_stats_file
from shepherd.worker import WorkerTask, run_batch

from test_collect import DECODERS, repetition_circuit, task


def _filtered_batch(compiled, shots):
    """The statistics of the NumPy filter that `run_batch` used before, on the sampler of `compiled`."""
    detections, observables = compiled.sampler.sample(shots)
    discards = 0
    if compiled.postselection.size:
        keep = ~detections[:, compiled.postselection].any(axis=1)
        discards = int(shots - keep.sum())
        detections, observables = detections[keep], observables[keep]
    predictions, sparse = worker._decode_batch_counted(compiled.decoder, detections, observables.shape[1])
    wrong = ((predictions - observables.astype(np.int64)) % compiled.dimension != 0).any(axis=1)
    return int(wrong.sum()), discards, sparse


@pytest.mark.parametrize("q, decoder", [(3, "none"), (3, "lookup"), (65537, "none")])
@pytest.mark.parametrize("postselection", [(), (0,), (1, 3), "all"])
def test_run_batch_counts_as_the_numpy_filter_did(q, decoder, postselection):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.05))
    if postselection == "all":
        postselection = tuple(range(dem.num_detectors))
    worker.init_worker({"t": WorkerTask("t", q, dem, decoder, postselection)}, DECODERS)
    compiled = worker._get_compiled("t")
    dtype = compiled.sampler.dtype
    for shots in (1, 300, 5000):
        compiled.sampler = dem.compile_sampler(11 + shots, dtype=dtype)
        errors, discards, sparse = _filtered_batch(compiled, shots)
        compiled.sampler = dem.compile_sampler(11 + shots, dtype=dtype)
        _, stats = run_batch("t", shots)
        assert (stats.shots, stats.errors, stats.discards, stats.sparse_path_shots) == (shots, errors, discards,
                                                                                         sparse)
        if postselection and shots == 5000:
            assert 0 < discards < shots


def test_results_file_keeps_its_fields(tmp_path):
    rows = {}
    for post in ((), (0, 2)):
        path = tmp_path / f"stats{len(post)}.jsonl"
        (s,) = collect(tasks=[task(p=0.02, postselection=post)], num_workers=0, max_shots=5000,
                       save_resume_filepath=path, custom_decoders=DECODERS)
        (read,) = read_stats_file(path).values()
        assert (read.shots, read.errors, read.discards) == (s.shots, s.errors, s.discards) and s.shots == 5000
        rows[post] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert all(row["discards"] > 0 for row in rows[(0, 2)])
    assert {key for row in rows[(0, 2)] for key in row} == {key for row in rows[()] for key in row}
    assert {"shots", "errors", "discards"} <= set(rows[()][0])

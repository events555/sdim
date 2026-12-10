"""
`run_batch` on the sampler's sparse rows, for decoders with `decode_shots_sparse`.

The oracle is the dense path on the same seeded stream: sample the dense rows with the same
post-selection, decode them with `_decode_batch_counted` (which deduplicates syndromes), and
count. Both paths see the same shots, so the statistics agree exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel
from shepherd import worker
from shepherd.worker import WorkerTask, run_batch

from test_collect import repetition_circuit


def _dense_batch(compiled, shots):
    """The statistics of the dense path on the sampler of `compiled`."""
    detections, observables, discards = compiled.sampler.sample(shots, postselect=compiled.postselection)
    predictions, sparse = worker._decode_batch_counted(compiled.decoder, detections, observables.shape[1])
    wrong = ((predictions - observables.astype(np.int64)) % compiled.dimension != 0).any(axis=1)
    return int(wrong.sum()), discards, sparse


@pytest.mark.parametrize("q", [3, 65537])
@pytest.mark.parametrize("postselection", [(), (1,), (0, 3)])
@pytest.mark.parametrize("max_cluster_cells", [None, 0])
def test_union_find_sparse_path_counts_as_the_dense_path(q, postselection, max_cluster_cells):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.04, rounds=3))
    worker.init_worker({"t": WorkerTask("t", q, dem, "union_find", postselection)}, {})
    compiled = worker._get_compiled("t")
    assert callable(getattr(compiled.decoder, "decode_shots_sparse", None))
    if max_cluster_cells is not None:
        # Every cluster goes through the sparse elimination, so `sparse_path_shots` is not 0.
        compiled.decoder.max_cluster_cells = max_cluster_cells
    dtype = compiled.sampler.dtype
    for shots in (1, 300, 4000):
        compiled.sampler = dem.compile_sampler(7 + shots, dtype=dtype)
        errors, discards, sparse = _dense_batch(compiled, shots)
        compiled.sampler = dem.compile_sampler(7 + shots, dtype=dtype)
        _, stats = run_batch("t", shots)
        assert (stats.shots, stats.errors, stats.discards, stats.sparse_path_shots) == (shots, errors, discards,
                                                                                         sparse)
        if shots == 4000:
            assert stats.errors > 0
            assert (stats.sparse_path_shots > 0) == (max_cluster_cells == 0)
            assert (stats.discards > 0) == bool(postselection)


class _SparseOnlyRecorder:
    """A decoder with both entry points that records which one the worker calls."""

    num_observables = 1
    deduplicate_syndromes = True

    def __init__(self):
        self.calls = []

    def decode_shots(self, detections):
        self.calls.append("dense")
        return np.zeros((detections.shape[0], 1), dtype=np.int64)

    def decode_shots_sparse(self, shot_ptr, detectors, values):
        self.calls.append(("sparse", np.asarray(shot_ptr).copy(), np.asarray(detectors).copy()))
        self.last_sparse_rows = np.diff(shot_ptr) > 0
        return np.zeros((len(shot_ptr) - 1, 1), dtype=np.int64)


def test_empty_shots_share_one_decoded_row():
    rows = type("Sparse", (), {})()
    rows.offsets = np.array([0, 0, 2, 2, 3, 3], dtype=np.int64)
    rows.detector_index = np.array([1, 4, 2], dtype=np.int64)
    rows.value = np.array([1, 2, 1], dtype=np.uint8)
    decoder = _SparseOnlyRecorder()
    predictions, sparse_shots = worker._decode_sparse_batch_counted(decoder, rows, 1)
    (call,) = decoder.calls
    assert call[0] == "sparse"
    assert call[1].tolist() == [0, 2, 3, 3] and call[2].tolist() == [1, 4, 2]
    assert predictions.shape == (5, 1) and sparse_shots == 2

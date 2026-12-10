"""
worker.py -- what each worker process does: sample a batch from a task's DEM, decode it, and
count the errors.

The collector starts every worker with `init_worker`, which hands it the DEM and decoder of every
task once. After that each batch is just `run_batch(strong_id, shots)`, so DEMs are not sent
again with every batch. The first batch of a task in a worker compiles the DEM sampler and the
decoder; later batches of that task reuse them. With a decoder cache directory, cacheable decoders
are loaded from it instead of compiled (see decoder_cache.py).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sdim.dem import DetectorErrorModel

from shepherd import decoder_cache
from shepherd.stats import AnonTaskStats

# Compiled (sampler, decoder) pairs kept per worker. Older ones are dropped beyond this.
MAX_COMPILED_TASKS = 8


@dataclass(frozen=True)
class WorkerTask:
    """What a worker needs to know about a task. Sent to each worker once, at startup."""

    strong_id: str
    dimension: int
    dem: DetectorErrorModel
    decoder: str
    postselection: tuple[int, ...]


@dataclass
class _Compiled:
    sampler: Any   # sdim CompiledDemSampler: cannot be pickled, so it is made inside the worker
    decoder: Any   # CompiledDecoder
    postselection: np.ndarray
    dimension: int


_tasks: dict[str, WorkerTask] = {}
_decoders: dict[str, Any] = {}
_compiled: OrderedDict[str, _Compiled] = OrderedDict()
_cache_dir: Path | None = None


def init_worker(tasks: dict[str, WorkerTask], custom_decoders: dict[str, Any],
                decoder_cache_dir: Path | None = None) -> None:
    """Process initializer: stores the tasks and decoders this worker may be asked to run."""
    global _cache_dir
    _tasks.clear()
    _tasks.update(tasks)
    _decoders.clear()
    _decoders.update(custom_decoders)
    _compiled.clear()
    _cache_dir = decoder_cache_dir


def _resolve_decoder(name: str) -> Any:
    if name in _decoders:
        return _decoders[name]
    # Imported here so a run with only custom decoders never imports the registry's modules.
    from shepherd.decoder import Decoder
    decoder = Decoder.lookup(name)()
    _decoders[name] = decoder
    return decoder


def sampler_dtype(compiled_decoder: Any) -> Any:
    """
    The dtype the worker samples a task in, for its compiled decoder.

    "auto" (the narrowest unsigned dtype that holds d - 1, uint8 up to d = 256) when the decoder
    takes narrow detections, or deduplicates syndromes so that only the distinct rows are
    converted to int64 (see `decode_batch`). Narrow arrays make sampling, postselection and
    finding the distinct syndromes faster. Any other decoder gets every row as int64, so the
    worker samples int64 for it, and the decoder gets the sampler's arrays with no copy.
    """
    if (getattr(compiled_decoder, "takes_narrow_detections", False)
            or getattr(compiled_decoder, "deduplicate_syndromes", True)):
        return "auto"
    return np.dtype(np.int64)


def _get_compiled(strong_id: str) -> _Compiled:
    if strong_id in _compiled:
        _compiled.move_to_end(strong_id)
        return _compiled[strong_id]
    task = _tasks[strong_id]
    decoder = _resolve_decoder(task.decoder)
    if _cache_dir is not None and decoder_cache.is_cacheable(decoder):
        compiled_decoder = decoder_cache.load_or_compile(_cache_dir, decoder, task.dem)
    else:
        compiled_decoder = decoder.compile_decoder_for_dem(task.dem)
    compiled = _Compiled(
        # seed=None: fresh entropy, so every worker draws its own stream. With a narrow dtype,
        # decode_batch and run_batch widen to int64 where unsigned arithmetic would wrap around:
        # in uint8, (0 - 1) % 3 is 255 % 3 = 0.
        sampler=task.dem.compile_sampler(seed=None, dtype=sampler_dtype(compiled_decoder)),
        decoder=compiled_decoder,
        postselection=np.asarray(task.postselection, dtype=np.int64),
        dimension=task.dimension,
    )
    _compiled[strong_id] = compiled
    while len(_compiled) > MAX_COMPILED_TASKS:
        _compiled.popitem(last=False)
    return compiled


def warm_decoder_cache(strong_id: str) -> None:
    """Compiles a task's decoder into the decoder cache, so other workers load it from there."""
    _get_compiled(strong_id)


def decode_batch(decoder: Any, detections: np.ndarray, num_observables: int) -> np.ndarray:
    """
    Runs the decoder, decoding each distinct syndrome once when the decoder allows it.

    `detections` may have any integer dtype (the sampler's, uint8 for d <= 256). The decoder gets
    them as int64, as `CompiledDecoder.decode_shots` promises, unless it sets
    `takes_narrow_detections`. With deduplication the distinct syndromes are found in the given
    dtype, which is faster for a narrow one, and only those are converted.
    """
    return _decode_batch_counted(decoder, detections, num_observables)[0]


def _decode_batch_counted(decoder: Any, detections: np.ndarray,
                          num_observables: int) -> tuple[np.ndarray, int]:
    """
    `decode_batch`, and the number of shots the decoder solved on its sparse path. A decoder
    reports them by setting `last_sparse_rows` in `decode_shots`: one boolean per row it was
    given. The count is over the shots, so a distinct syndrome counts once for every shot that
    has it. It is 0 for a decoder without that attribute.
    """
    shots = detections.shape[0]

    if shots == 0:
        return np.zeros((0, num_observables), dtype=np.int64), 0

    def sparse_rows(rows: int) -> np.ndarray | None:
        mask = getattr(decoder, "last_sparse_rows", None)
        if mask is None or np.shape(mask) != (rows,):
            return None
        return np.asarray(mask, dtype=bool)

    def for_decoder(rows: np.ndarray) -> np.ndarray:
        if getattr(decoder, "takes_narrow_detections", False):
            return rows
        return rows.astype(np.int64, copy=False)
    
    if getattr(decoder, "deduplicate_syndromes", True) and detections.shape[1] > 0:
        unique, inverse = np.unique(detections, axis=0, return_inverse=True)
        predictions = np.asarray(decoder.decode_shots(for_decoder(unique)))
        _check_shape(predictions, unique.shape[0], num_observables)
        mask = sparse_rows(unique.shape[0])
        inverse = inverse.reshape(-1)
        return predictions[inverse], 0 if mask is None else int(mask[inverse].sum())

    predictions = np.asarray(decoder.decode_shots(for_decoder(detections)))
    _check_shape(predictions, shots, num_observables)
    mask = sparse_rows(shots)
    return predictions, 0 if mask is None else int(mask.sum())


def _check_shape(predictions: np.ndarray, shots: int, num_observables: int) -> None:
    if predictions.shape != (shots, num_observables):
        raise ValueError(f"decode_shots returned shape {predictions.shape}, expected "
                         f"({shots}, {num_observables})")


def run_batch(strong_id: str, shots: int) -> tuple[str, AnonTaskStats]:
    """Samples `shots` shots of a task, decodes them, and counts errors and discards."""
    compiled = _get_compiled(strong_id)
    start = time.perf_counter()
    # The sampler drops the shots in which a post-selected detector is non-zero. `shots` counts the
    # attempted shots, so the stream and the statistics are those of sampling them all and filtering.
    detections, observables, discards = compiled.sampler.sample(shots, postselect=compiled.postselection)

    predictions, sparse_path_shots = _decode_batch_counted(compiled.decoder, detections,
                                                           observables.shape[1])
    # In int64: with unsigned observables, predictions - observables would wrap around.
    wrong = ((predictions - observables.astype(np.int64)) % compiled.dimension != 0).any(axis=1)
    seconds = time.perf_counter() - start
    return strong_id, AnonTaskStats(shots=shots, errors=int(wrong.sum()),
                                    discards=discards, seconds=seconds,
                                    sparse_path_shots=sparse_path_shots)

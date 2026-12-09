"""The worker samples with dtype="auto", the narrowest unsigned dtype for the task's dimension, for a decoder that
deduplicates syndromes or takes narrow detections, and in int64 for any other. It must count exactly what int64
counts.

Each test runs the worker's own functions (`run_batch`, `decode_batch`) twice on the same seeded stream, once
with a narrow sampler and once with an int64 sampler, and compares errors, discards and predictions.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd import worker
from shepherd.benchmarking.ler import z_memory_circuit
from shepherd.codes.css import surface_code
from shepherd.decoder import CompiledDecoder, Decoder
from shepherd.worker import WorkerTask, decode_batch, run_batch, sampler_dtype

from test_collect import DECODERS, repetition_circuit

_LARGE_Q = (65537, 1000003, 2147483629)


class _RecordingCompiled:
    """Predicts a fixed function of the syndrome, and records the dtype of every array it is given."""

    def __init__(self, num_observables, dimension, deduplicate):
        self.num_observables = num_observables
        self.dimension = dimension
        self.deduplicate_syndromes = deduplicate
        self.dtypes = []

    def decode_shots(self, detections):
        self.dtypes.append(detections.dtype)
        return self._predict(detections)

    def _predict(self, detections):
        # Subtraction that goes negative: wrong unless the decoder gets signed values.
        guess = (detections[:, :1] - 2 * detections[:, -1:]) % self.dimension
        return np.repeat(guess, self.num_observables, axis=1)


class _RecordingDecoder:
    def __init__(self, deduplicate):
        self.deduplicate = deduplicate

    def compile_decoder_for_dem(self, dem):
        return _RecordingCompiled(dem.num_observables, dem.dimension, self.deduplicate)


class _UnsignedZeroCompiled:
    """Predicts no logical error, as a uint8 array: (0 - obs) wraps around if the worker subtracts in uint8."""

    deduplicate_syndromes = False

    def __init__(self, num_observables):
        self.num_observables = num_observables

    def decode_shots(self, detections):
        return np.zeros((detections.shape[0], self.num_observables), dtype=np.uint8)


class _UnsignedZeroDecoder:
    def compile_decoder_for_dem(self, dem):
        return _UnsignedZeroCompiled(dem.num_observables)


class _CachedRecordingCompiled(CompiledDecoder):
    """`_RecordingCompiled` as a CompiledDecoder, so the decoder cache can store and load it."""

    def __init__(self, num_observables, dimension):
        self.recording = _RecordingCompiled(num_observables, dimension, True)

    def decode_shots(self, detections):
        return self.recording.decode_shots(detections)


class _CachedRecordingDecoder(Decoder):
    cacheable = True

    def __init__(self):
        super().__init__()

    def compile_decoder_for_dem(self, dem):
        return _CachedRecordingCompiled(dem.num_observables, dem.dimension)


_DECODERS = dict(DECODERS, recording_dedup=_RecordingDecoder(True), recording_all=_RecordingDecoder(False),
                 unsigned_zero=_UnsignedZeroDecoder(), cached_recording=_CachedRecordingDecoder())


def _run(dem, decoder, dtype, shots, seed, postselection=(), cache_dir=None):
    """run_batch on a sampler with the given dtype and seed, in place of the worker's own fresh-entropy one."""
    worker.init_worker({"t": WorkerTask("t", dem.dimension, dem, decoder, tuple(postselection))}, _DECODERS,
                       cache_dir)
    compiled = worker._get_compiled("t")
    assert compiled.sampler.dtype == dem.compile_sampler(0, dtype=sampler_dtype(compiled.decoder)).dtype
    compiled.sampler = dem.compile_sampler(seed, dtype=dtype)
    _, stats = run_batch("t", shots)
    return stats, compiled.decoder


class _NarrowRecordingDecoder:
    def compile_decoder_for_dem(self, dem):
        return _NarrowRecordingCompiled(dem.num_observables, dem.dimension, False)


_DECODERS["narrow_all"] = _NarrowRecordingDecoder()


@pytest.mark.parametrize("q, decoder, dtype", [
    (3, "none", np.uint8), (3, "union_find", np.uint8), (3, "lookup", np.uint8), (3, "recording_dedup", np.uint8),
    (3, "cached_recording", np.uint8), (3, "narrow_all", np.uint8), (3, "recording_all", np.int64),
    (3, "unsigned_zero", np.int64), (257, "none", np.uint16), (257, "recording_all", np.int64),
    (65537, "recording_dedup", np.uint32), (65537, "narrow_all", np.uint32), (65537, "recording_all", np.int64)])
def test_the_sampler_dtype_follows_the_decoder(q, decoder, dtype):
    """Narrow for a decoder that deduplicates or takes narrow detections, int64 for one that gets every row."""
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.05))
    worker.init_worker({"t": WorkerTask("t", q, dem, decoder, ())}, _DECODERS)
    compiled = worker._get_compiled("t")
    assert compiled.sampler.dtype == np.dtype(dtype)
    _, stats = run_batch("t", 2000)
    assert stats.shots == 2000 and stats.errors > 0
    if hasattr(compiled.decoder, "dtypes"):
        takes_narrow = getattr(compiled.decoder, "takes_narrow_detections", False)
        assert set(compiled.decoder.dtypes) == {np.dtype(dtype) if takes_narrow else np.dtype(np.int64)}


@pytest.mark.parametrize("d, dtype", [(2, np.uint8), (3, np.uint8), (251, np.uint8), (257, np.uint16),
                                      (65521, np.uint16), (65537, np.uint32), (1000003, np.uint32),
                                      (2147483629, np.uint32), (2147483647, np.uint32)])
def test_the_worker_samples_in_the_narrowest_unsigned_dtype(d, dtype):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=d, p=0.05))
    worker.init_worker({"t": WorkerTask("t", d, dem, "none", ())}, {})
    sampler = worker._get_compiled("t").sampler
    assert sampler.dtype == np.dtype(dtype)
    det, obs = sampler.sample(300)
    assert det.dtype == np.dtype(dtype) and obs.dtype == np.dtype(dtype)


def _models():
    models = {"repetition_d3": DetectorErrorModel.from_circuit(repetition_circuit(d=3, p=0.05))}
    for q in (3, 5):
        models[f"surface_q{q}"] = DetectorErrorModel.from_circuit(
            z_memory_circuit(surface_code(3, q), p=0.02, rounds=2))
    return models


@pytest.mark.parametrize("name", sorted(_models()))
@pytest.mark.parametrize("decoder", ["none", "union_find", "pymatching", "lookup", "recording_dedup",
                                     "recording_all", "unsigned_zero"])
def test_run_batch_counts_the_same_with_a_narrow_sampler(name, decoder):
    if decoder == "pymatching":
        pytest.importorskip("pymatching")
    dem = _models()[name]
    if decoder == "lookup" and dem.num_detectors > 12:
        pytest.skip("the lookup decoder's table is only useful for small models")
    narrow = "auto"
    assert dem.compile_sampler(0, dtype=narrow).dtype == np.uint8
    for postselection in ((), (0, dem.num_detectors - 1)):
        wide, _ = _run(dem, decoder, np.int64, 3000, 11, postselection)
        got, compiled = _run(dem, decoder, narrow, 3000, 11, postselection)
        assert (got.shots, got.errors, got.discards) == (wide.shots, wide.errors, wide.discards)
        assert got.errors > 0
        if postselection:
            assert 0 < got.discards < got.shots
        if decoder.startswith("recording"):
            assert compiled.dtypes and set(compiled.dtypes) == {np.dtype(np.int64)}


@pytest.mark.parametrize("q", (257,) + _LARGE_Q)
@pytest.mark.parametrize("decoder", ["none", "recording_dedup", "recording_all", "unsigned_zero"])
def test_run_batch_counts_the_same_with_a_narrow_sampler_at_large_q(q, decoder):
    """uint16 at q = 257 and uint32 above. The registered decoders other than "none" are O(q) or expand lines."""
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.05))
    assert dem.compile_sampler(0, dtype="auto").dtype == (np.uint16 if q < 65536 else np.uint32)
    for postselection in ((), (0, dem.num_detectors - 1)):
        wide, _ = _run(dem, decoder, np.int64, 3000, 13, postselection)
        got, compiled = _run(dem, decoder, "auto", 3000, 13, postselection)
        assert (got.shots, got.errors, got.discards) == (wide.shots, wide.errors, wide.discards)
        assert got.errors > 0
        if postselection:
            assert 0 < got.discards < got.shots
        if decoder.startswith("recording"):
            assert compiled.dtypes and set(compiled.dtypes) == {np.dtype(np.int64)}


def test_decoder_cache_with_a_narrow_sampler(tmp_path):
    """The cache keys on the decoder and the DEM, so a decoder stored by an int64 run serves a narrow one."""
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=3, p=0.05))
    wide, first = _run(dem, "cached_recording", np.int64, 3000, 11, cache_dir=tmp_path)
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1
    got, loaded = _run(dem, "cached_recording", "auto", 3000, 11, cache_dir=tmp_path)
    assert loaded is not first and isinstance(loaded, _CachedRecordingCompiled)
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1
    assert (got.shots, got.errors, got.discards) == (wide.shots, wide.errors, wide.discards) and got.errors > 0
    assert set(loaded.recording.dtypes) == {np.dtype(np.int64)}


def test_unsigned_predictions_do_not_hide_errors():
    """With uint8 predictions and observables, (0 - 1) % 3 would be 255 % 3 = 0 and the error would be missed."""
    d = 3
    dem = DetectorErrorModel(d, 1, 1, [ErrorMechanism(1.0, [{0: 1, 1: 1}], "a")])
    stats, _ = _run(dem, "unsigned_zero", np.uint8, 3000, 4)
    det, obs = dem.sample(3000, seed=4)
    # "unsigned_zero" predicts 0, so a shot is wrong exactly when its observable is not 0 (2/3 of them).
    assert stats.errors == int((obs != 0).any(axis=1).sum())
    assert 1800 < stats.errors < 2200
    assert (obs == d - 1).any()


class _NarrowRecordingCompiled(_RecordingCompiled):
    """Takes any integer dtype and converts to int64 itself, as `takes_narrow_detections` asks."""

    takes_narrow_detections = True

    def decode_shots(self, detections):
        self.dtypes.append(detections.dtype)
        return self._predict(np.asarray(detections, dtype=np.int64))


@pytest.mark.parametrize("deduplicate", [True, False])
def test_decoders_that_take_narrow_detections_get_the_sampled_dtype(deduplicate):
    dem = _models()["surface_q5"]
    det, _ = dem.sample(2000, seed=2)
    expected = decode_batch(_RecordingDecoder(deduplicate).compile_decoder_for_dem(dem), det, dem.num_observables)
    narrow = det.astype(np.uint8)
    compiled = _NarrowRecordingCompiled(dem.num_observables, dem.dimension, deduplicate)
    np.testing.assert_array_equal(decode_batch(compiled, narrow, dem.num_observables), expected)
    assert compiled.dtypes == [np.dtype(np.uint8)]
    # The built-in "none" decoder reads only the number of shots, and takes the narrow array as it is.
    from shepherd.decoders.none import CompiledZeroDecoder
    assert CompiledZeroDecoder.takes_narrow_detections
    zero = decode_batch(CompiledZeroDecoder(dem.num_observables), narrow, dem.num_observables)
    assert zero.shape == (2000, dem.num_observables) and not zero.any()


@pytest.mark.parametrize("deduplicate", [True, False])
def test_decode_batch_hands_the_decoder_int64(deduplicate):
    dem = _models()["surface_q5"]
    det, _ = dem.sample(2000, seed=2)
    expected = None
    for dtype in (np.int64, np.uint8, np.int16, np.uint32):
        compiled = _RecordingDecoder(deduplicate).compile_decoder_for_dem(dem)
        predictions = decode_batch(compiled, det.astype(dtype), dem.num_observables)
        assert set(compiled.dtypes) == {np.dtype(np.int64)}
        if expected is None:
            expected = predictions
            # The subtraction in the decoder goes negative for some shots.
            assert ((det[:, 0] - 2 * det[:, -1]) < 0).any()
        np.testing.assert_array_equal(predictions, expected)

"""
task.py -- one unit of work for the collector, modeled on sinter.Task.

A Task is a noisy sdim circuit plus the name of the decoder to run on it. Its strong_id is a
hash of everything that determines its statistics: the detector error model the shots are drawn
from, the decoder (its name, and its `version` when it is a registered Decoder, so results from
before and after a change to a decoder are not added together), the postselection, and the
metadata.

A circuit with T or T_INV gates is sampled exactly by `sdim.magic`: its model is the
`MagicDetectorErrorModel` of the circuit instead of the `DetectorErrorModel`, and decoders are
compiled from that model's first-order lines (`decoder_model`). Post-selection works the same
way for both. Decoder settings are not part of it. Every results row records the settings it was
decoded with, and rows of one id whose settings change predictions are not summed (see
stats.py). Two tasks with the same strong_id are the same experiment, so their results can be
added together; change any of those and the id changes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sdim import Circuit
from sdim.dem import DetectorErrorModel, GeneratorLineModel

# Prepend to strong_id to avoid diluting results from different versions
STRONG_ID_SCHEMA = "shepherd-task-v2"     # v2: decoder version in the id


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _decoder_version(name: str) -> int | None:
    """`version` of the registered Decoder called `name`; None for a name only given to collect."""
    from shepherd.decoder import Decoder
    try:
        return Decoder.lookup(name).version
    except KeyError:
        return None


_T_GATES = frozenset({"T", "T_INV"})


def has_t_gates(circuit: Circuit) -> bool:
    """
    Whether the circuit has a T or T_INV gate, so that `sdim.magic` samples it.

    Args:
        circuit: An sdim circuit.

    Returns:
        bool: True if any instruction is T or T_INV. One pass over the instructions.
    """
    return any(op.name in _T_GATES for op in circuit.operations)


def is_magic_model(model: Any) -> bool:
    """Whether `model` is an `sdim.magic.MagicDetectorErrorModel` (without importing sdim.magic first)."""
    magic = sys.modules.get("sdim.magic")
    return magic is not None and isinstance(model, magic.MagicDetectorErrorModel)


def decoder_model(model: Any) -> DetectorErrorModel | GeneratorLineModel:
    """
    The model a decoder is compiled from, for the model a task samples from.

    A `DetectorErrorModel` is returned as it is. For a `MagicDetectorErrorModel` (a circuit with
    T gates) it is the first-order decoder model `to_generator_lines(approximate=True)`: for each
    mechanism, lines whose span holds every outcome of its faults, without the law of a rotating
    fault (see `sdim.magic`). Sampling always uses the exact model.

    Args:
        model: A `DetectorErrorModel` or a `MagicDetectorErrorModel`.

    Returns:
        DetectorErrorModel or GeneratorLineModel: What `compile_decoder_for_dem` takes.
    """
    if is_magic_model(model):
        return model.to_generator_lines(approximate=True)
    return model


def compile_task_sampler(model: Any, dtype: Any = np.int64) -> Any:
    """
    A sampler of the model with fresh entropy: `CompiledDemSampler` or `sdim.magic.MagicSampler`.

    Both take `sample(shots, postselect=...)` and return (detectors, observables, discarded) with
    a mask. Only the `CompiledDemSampler` has `sample_sparse`.

    Args:
        model: A `DetectorErrorModel` or a `MagicDetectorErrorModel`.
        dtype: The sampler's dtype, or "auto". Defaults to np.int64.

    Returns:
        The compiled sampler.
    """
    if is_magic_model(model):
        from sdim.magic import compile_sampler
        return compile_sampler(model, seed=None, dtype=dtype)
    return model.compile_sampler(seed=None, dtype=dtype)


@dataclass(frozen=True, eq=False)
class Task:
    """
    Attributes:
        circuit: Noisy circuit with N1/N2 noise and DETECTOR / LOGICAL_OBSERVABLE instructions.
        decoder: Name of the decoder: a key of `collect(custom_decoders=...)`, or a name in the
            `Decoder` registry.
        json_metadata: Anything JSON can hold. Not used by the collector; it's copied into every
            results row so you can group and plot by it (e.g. {"d": 3, "p": 1e-3}).
        postselection: Detector indices. A shot in which any of them is non-zero is discarded,
            not decoded, and counted in `discards`.
        detector_error_model: The circuit's DEM, if you already have it. Built from the circuit
            when omitted: `DetectorErrorModel.from_circuit` for a Clifford circuit, and
            `sdim.magic.to_dem` (a `MagicDetectorErrorModel`, exact for circuits with T gates
            in the class of `sdim.magic`) when the circuit has a T or T_INV gate.
    """

    circuit: Circuit
    decoder: str
    json_metadata: Any = None
    postselection: tuple[int, ...] = ()
    detector_error_model: Any = None
    _strong_id: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        d = self.circuit.dimension
        
        # sanity checking
        if not _is_prime(d):
            raise ValueError(f"shepherd supports only prime qudit dimensions for now; got d = {d}")
        if not isinstance(self.decoder, str) or not self.decoder:
            raise TypeError(f"decoder must be a non-empty string, got {self.decoder!r}")
        try:
            json.dumps(self.json_metadata, sort_keys=True)
        except (TypeError, ValueError) as e:
            raise TypeError(f"json_metadata must be JSON-serializable: {e}") from None
        
        post = tuple(sorted({int(i) for i in self.postselection}))
        object.__setattr__(self, "postselection", post)

        if self.detector_error_model is not None and self.detector_error_model.dimension != d:
            raise ValueError("detector_error_model and circuit have different dimensions")

    @property
    def dimension(self) -> int:
        return self.circuit.dimension

    def dem(self) -> Any:
        """
        The task's detector error model, built from the circuit on first use.

        Returns:
            DetectorErrorModel, or the `sdim.magic.MagicDetectorErrorModel` of a circuit with T
                gates.

        Raises:
            ValueError: If the postselection names a detector the model does not have, or the
                model cannot be built (`sdim.magic.MagicCircuitError`, a ValueError, for a circuit
                with T gates outside the class that `sdim.magic` accepts).
        """
        if self.detector_error_model is None:
            if has_t_gates(self.circuit):
                from sdim.magic import to_dem
                model = to_dem(self.circuit)
            else:
                model = DetectorErrorModel.from_circuit(self.circuit)
            object.__setattr__(self, "detector_error_model", model)
        dem = self.detector_error_model
        bad = [i for i in self.postselection if not 0 <= i < dem.num_detectors]
        if bad:
            raise ValueError(f"postselection refers to detectors {bad}, but the model has "
                             f"{dem.num_detectors} detectors")
        return dem

    def strong_id(self) -> str:
        """
        SHA-256 over the DEM text, decoder and its version, postselection and metadata.

        No decoder setting is part of the id, so a task has one id whichever settings decode it.
        The settings guard keeps results of different settings apart: every results row records
        the settings as they resolved for the task's model, and `collect` and `TaskStats.__add__`
        refuse to combine rows of one id whose settings differ in a setting that changes
        predictions (`edges`, for one). A change to what a decoder predicts at its default
        settings bumps its `version` instead, which is in the id.
        """
        if self._strong_id is None:
            dem = self.dem()
            payload = {
                "schema": STRONG_ID_SCHEMA,
                "dem": str(dem),
                "decoder": self.decoder,
                "decoder_version": _decoder_version(self.decoder),
                "postselection": list(self.postselection),
                "json_metadata": self.json_metadata,
            }
            blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            object.__setattr__(self, "_strong_id", hashlib.sha256(blob.encode()).hexdigest())

        return self._strong_id

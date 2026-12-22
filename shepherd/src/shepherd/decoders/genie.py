"""
genie.py -- the "genie" decoder, which is told the true errors of every shot.

The genie predicts the observable shift of each shot from the mechanisms that fired in it, by
replaying that shot's fired list with `CompiledDemSampler.apply_fired` on the task's own sampler.
So without T gates its logical error rate is exactly 0, and any error it makes means that the
pipeline handed it the wrong shot or the wrong list. T gates are described below. It exists to
test the pipeline and other decoders:

    collect(tasks=[Task(circuit, "genie"), Task(circuit, "union_find")], ...)

runs a real decoder next to one that knows the true errors on the same tasks, and `shepherd.debug` uses
the same fired lists to show what went wrong in a failed shot.

The genie sets `needs_fired = True`, so the worker draws the fired lists for its tasks and calls
`decode_shots_fired` (see `shepherd.worker.needs_fired`). By default it also checks that each list
replays to the detector values of its row and raises a ValueError otherwise, so a list that
belongs to another shot cannot go unnoticed. Its cost per shot is the replay: the generator
entries of the fired mechanisms plus one row of detector and observable values. Nothing in it
depends on q.

A task with T gates is sampled by `sdim.magic.MagicSampler`, whose fired faults do not fix the
observables: a fault that rotates an axis leaves them uniform on a coset given the detectors. There
the genie predicts the point of that coset that `sdim.magic.ExactCorrector` picks with the fired
faults as the hypothesis (`MagicSampler.predict_fired`): the sampled values whenever the faults and
the detectors fix them. Its error rate is then the probability of a lossy readout, not 0, and the
check is that the faults can give the row's detectors. With correction "r2b" or "optimal" the
worker scores the fired faults as the hypothesis under the rule (`sdim.magic.MagicLoop`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from shepherd.decoder import CompiledDecoder, Decoder

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel


class CompiledGenieDecoder(CompiledDecoder):
    """The genie for one model. It keeps nothing of the model: the sampler does the replay."""

    needs_fired = True
    # Two shots with one syndrome can have different errors, so every shot is decoded.
    deduplicate_syndromes = False
    # The rows are only compared with the replayed ones, after a conversion to int64.
    takes_narrow_detections = True

    def __init__(self, num_observables: int, check_detections: bool = True):
        self.num_observables = num_observables
        self.check_detections = check_detections

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """
        Refuses: the genie reads fired lists, not syndromes.

        Raises:
            TypeError: Always. Use `decode_shots_fired`, which the worker calls for it.
        """
        raise TypeError("the genie decoder needs the fired mechanisms of each shot; call decode_shots_fired, "
                        "as shepherd's worker does for a decoder with needs_fired = True")

    def decode_shots_fired(self, detections: np.ndarray, fired: Any, sampler: Any) -> np.ndarray:
        """
        Predicts the true observable values of each shot from its fired list.

        Args:
            detections: (shots, num_detectors) detector values of the shots, any integer dtype.
            fired: The `sdim.dem.FiredMechanisms` of the same shots, list s for row s.
            sampler: The `CompiledDemSampler` the shots were drawn from, or the
                `sdim.magic.MagicSampler` of a task with T gates.

        Returns:
            (shots, num_observables) int64 array: the observable values the lists replay to.

        Raises:
            ValueError: If `fired` does not cover one list per row, or, with
                `check_detections`, if a list replays to other detector values than its row.
        """
        detections = np.asarray(detections)
        if fired.num_shots != detections.shape[0]:
            raise ValueError(f"the genie got {fired.num_shots} fired lists for {detections.shape[0]} shots")
        if not hasattr(sampler, "apply_fired"):
            # sdim.magic.MagicSampler: the exact law of the fired faults given the detectors.
            return sampler.predict_fired(detections, fired)
        det, obs = sampler.apply_fired(fired, dtype=np.int64)
        if self.check_detections and not np.array_equal(det, detections.astype(np.int64, copy=False)):
            bad = np.flatnonzero((det != detections.astype(np.int64, copy=False)).any(axis=1))
            raise ValueError(f"the fired lists of shots {bad[:10].tolist()} do not replay to their detector "
                             f"values: the genie was given another shot's list")
        return obs


class GenieDecoder(Decoder, name="genie"):
    """
    A decoder that knows the true errors, for testing the pipeline and other decoders.

    Settings:
        check_detections: Whether to check that each fired list replays to its row's detector
            values (default True). It changes no prediction, only whether a mismatch raises.
    """

    settings_without_effect_on_predictions = ("check_detections",)
    needs_fired = True

    def __init__(self, check_detections: bool = True):
        super().__init__(check_detections=bool(check_detections))

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledGenieDecoder:
        return CompiledGenieDecoder(dem.num_observables, self.params["check_detections"])

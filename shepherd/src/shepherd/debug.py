"""
debug.py -- look inside the shots a decoder gets wrong.

    from shepherd.debug import failed_shots

    for shot in failed_shots(task, shots=100_000, seed=7, limit=3):
        print(shot)

`failed_shots` draws a seeded batch of a task, as the worker would (same post-selection, same
decoding), and returns the shots whose decoded observables are wrong. For each it lists the
mechanisms that fired, with their `source` (the noise gate they came from) and the coefficients
they drew, the non-zero detectors, and the predicted and true observables. The seed fixes the
batch, so a call returns the same shots every time, and `fault_count=k` draws shots with exactly
k firings, where failures are far more common than in plain shots at low noise.

A `source` reads like "N1[f]@7:q3": the noise gate and its channel, "@" the index of the
operation in sdim's internal instruction list (the IR the model is built from, in which a
gate on several qudits can take one entry per qudit, and TICK and DETECTOR take entries too), not
the position of the gate in the `Circuit` as written, and then the qudits it acts on. Merged
mechanisms join their sources with "+".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from shepherd.task import Task, is_magic_model
from shepherd.worker import _decode_batch_counted, decode_fired, needs_fired, sampler_dtype


@dataclass(frozen=True)
class FiredMechanism:
    """
    One mechanism that fired in a shot.

    Attributes:
        index: Index into `dem.mechanisms`.
        source: `dem.mechanisms[index].source`, the noise gate(s) it came from, located by
            their index in sdim's internal instruction list (see the module docstring).
        probability: Its probability.
        coefficients: What it drew: the coefficient of each generator for a subgroup mechanism,
            or the row of its table for a table mechanism (see `sdim.dem.FiredMechanisms`).
    """

    index: int
    source: str
    probability: float
    coefficients: tuple[int, ...]


@dataclass(frozen=True)
class FailedShot:
    """
    A shot that the decoder got wrong.

    Attributes:
        shot: Its index among the kept shots of the batch (post-selected shots are left out).
        syndrome: The non-zero detectors of the shot, detector index -> value mod d, in order.
        predicted: The decoder's observable values, mod d.
        observed: The true observable values, mod d.
        mechanisms: The mechanisms that fired, in increasing index order.
    """

    shot: int
    syndrome: dict[int, int]
    predicted: tuple[int, ...]
    observed: tuple[int, ...]
    mechanisms: tuple[FiredMechanism, ...]

    def __str__(self) -> str:
        lines = [f"shot {self.shot}: predicted {list(self.predicted)}, observed {list(self.observed)}",
                 f"  syndrome (detector: value): {self.syndrome}",
                 f"  {len(self.mechanisms)} fired mechanisms:"]
        for m in self.mechanisms:
            lines.append(f"    #{m.index} p={m.probability:.3g} coefficients={list(m.coefficients)} "
                         f"{m.source}")
        return "\n".join(lines)


def failed_shots(task: Task, shots: int, seed: int | Sequence[int], limit: int | None = 10, *,
                 fault_count: int | None = None, custom_decoders: dict[str, Any] | None = None
                 ) -> list[FailedShot]:
    """
    Replays a seeded batch of a task and lists the shots its decoder gets wrong.

    The batch is drawn from `task.dem().compile_sampler(seed)` with the dtype the worker would use,
    with the task's post-selection, and decoded as the worker decodes it (deduplicated syndromes,
    or fired lists for a decoder that `needs_fired`). A sampler gives the same values in every
    dtype, so the shots depend only on the seed, `shots` and `fault_count`.

    The cost is that of sampling and decoding the batch with fired lists, plus, per listed shot,
    its fired mechanisms and non-zero detectors. Nothing depends on d.

    Args:
        task: The task. Its decoder is looked up in `custom_decoders`, then in the registry.
        shots: Shots to draw (attempted shots, with post-selection).
        seed: Seed of the sampler.
        limit: Most failed shots to return, the first ones in batch order. None for all.
        fault_count: If given, draw shots with exactly this many firings
            (`CompiledDemSampler.sample_with_fault_count`) instead of plain shots.
        custom_decoders: Decoder objects by name, as for `collect`.

    Returns:
        The failed shots, in batch order.

    Raises:
        ValueError: If shots or limit is negative, if the task's circuit has T gates (its exact
            sampler, `sdim.magic`, gives no fired lists), or as the sampler raises.
        KeyError: If the decoder name is neither given nor registered.
    """
    if shots < 0:
        raise ValueError(f"shots must be non-negative, not {shots}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative or None, not {limit}")
    custom_decoders = custom_decoders or {}
    if task.decoder in custom_decoders:
        decoder = custom_decoders[task.decoder]
    else:
        from shepherd.decoder import Decoder
        decoder = Decoder.lookup(task.decoder)()
    dem = task.dem()
    if is_magic_model(dem):
        raise ValueError("failed_shots lists the fired mechanisms of each shot, which a circuit with "
                         "T gates does not give: its task is sampled by sdim.magic, which reports none")
    compiled = decoder.compile_decoder_for_dem(dem)
    sampler = dem.compile_sampler(seed, dtype=sampler_dtype(compiled))
    mask = np.asarray(task.postselection, dtype=np.int64)
    if fault_count is None:
        det, obs, fired, _ = sampler.sample(shots, return_fired=True, postselect=mask)
    else:
        det, obs, fired, _ = sampler.sample_with_fault_count(fault_count, shots, return_fired=True,
                                                            postselect=mask)
    if needs_fired(compiled):
        predictions = decode_fired(compiled, det, fired, sampler, obs.shape[1])
    else:
        predictions = _decode_batch_counted(compiled, det, obs.shape[1])[0]
    d = dem.dimension
    predictions = np.asarray(predictions, dtype=np.int64) % d
    observed = obs.astype(np.int64)
    wrong = np.flatnonzero((predictions != observed).any(axis=1))
    if limit is not None:
        wrong = wrong[:limit]
    mechanisms = dem.mechanisms
    out = []
    for s in wrong.tolist():
        listed = []
        for e in range(int(fired.offsets[s]), int(fired.offsets[s + 1])):
            i = int(fired.mechanism_index[e])
            coefficients = fired.coefficients[fired.coefficient_offsets[e]:fired.coefficient_offsets[e + 1]]
            listed.append(FiredMechanism(i, mechanisms[i].source, float(mechanisms[i].probability),
                                         tuple(int(c) for c in coefficients)))
        row = det[s].astype(np.int64)
        nonzero = np.flatnonzero(row)
        out.append(FailedShot(s, {int(j): int(row[j]) for j in nonzero},
                              tuple(int(v) for v in predictions[s]), tuple(int(v) for v in observed[s]),
                              tuple(listed)))
    return out

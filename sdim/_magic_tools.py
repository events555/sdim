"""
Analysis tools for noisy circuits: noise scaling, the noiseless circuit and the post-selected logical
error rate, at every prime q.

These are the qudit versions of xtim's `scale_noise`, `Circuit.without_noise` and
`postselected_logical_error_rate`. They read and write sdim circuits, and the logical error rate
samples with `sdim.magic.compile_sampler`, which takes circuits with and without T gates.
"""
from __future__ import annotations

import math
import operator
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _ancilla
from .circuit import Circuit

_NOISE = ("N1", "N2")
_DEFAULT_P0 = 1e-3


def _scaled_params(params: dict, factor: float, cache: dict) -> dict:
    """The parameters of one noise gate with every probability multiplied by factor."""
    out = dict(params)
    if "prob" in out and out["prob"] is not None:
        out["prob"] = float(out["prob"]) * factor
    table = out.get("pauli_probs")
    if table is not None:
        # Gates that shared one table share one scaled table, as add_gate keeps them shared.
        key = id(table)
        if key not in cache:
            cache[key] = (table, {k: float(v) * factor for k, v in table.items()})
        out["pauli_probs"] = cache[key][1]
    dist = out.get("prob_dist")
    if dist is not None:
        dist = [float(v) for v in dist]
        scaled = [0.0] + [v * factor for v in dist[1:]]
        scaled[0] = 1.0 - math.fsum(scaled[1:])
        out["prob_dist"] = scaled
    return out


def _rebuild(circuit: Circuit, change) -> Circuit:
    """A new circuit with each instruction passed through change(instr) -> params, or None to drop it."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    for instr in circuit.operations:
        params = change(instr)
        if params is None:
            continue
        name = instr.name
        q, t = instr.qudit_index, instr.target_index
        if q is None and t is None:
            out.add_gate(name, **params)
        elif t is None:
            out.add_gate(name, q, **params)
        else:
            out.add_gate(name, q, t, **params)
    if "_ancilla" in getattr(circuit, "__dict__", ()):
        _ancilla.carry(circuit, out)
    return out


def scale_noise(circuit: Circuit, p: float, p0: float = _DEFAULT_P0) -> Circuit:
    """
    The circuit with every noise probability multiplied by p / p0.

    A circuit written at the noise strength p0 becomes the same circuit at p. Each `N1` and `N2`
    gate has its `prob`, every entry of its `pauli_probs` and every non-identity entry of its
    `prob_dist` scaled (the identity entry of a `prob_dist` is then 1 minus the others). This is xtim's
    `scale_noise(text, p, p0)` for sdim circuits. `p = 0` gives probabilities 0, which `add_gate`
    keeps. The cost is linear in the instructions and table entries, and does not depend on q.

    Args:
        circuit (Circuit): The circuit, at any dimension.
        p (float): The new noise strength, finite and not negative.
        p0 (float): The strength the circuit is written at. Defaults to 1e-3, as in xtim.

    Returns:
        Circuit: A new circuit. The input is not changed.

    Raises:
        ValueError: If p or p0 is not finite, p is negative or p0 is not positive, or a scaled channel
            is not a channel (`add_gate` refuses it, for example a depolarizing probability above full
            mixing).
    """
    p, p0 = float(p), float(p0)
    if not (math.isfinite(p) and p >= 0):
        raise ValueError(f"p must be finite and not negative, got {p}")
    if not (math.isfinite(p0) and p0 > 0):
        raise ValueError(f"p0 must be finite and positive, got {p0}")
    factor = p / p0
    cache: dict = {}

    def change(instr):
        params = dict(instr.params or {})
        if instr.name in _NOISE:
            return _scaled_params(params, factor, cache)
        return params

    return _rebuild(circuit, change)


def without_noise(circuit: Circuit) -> Circuit:
    """
    The circuit with its noise gates (`N1`, `N2`) removed, as xtim's `Circuit.without_noise`.

    Args:
        circuit (Circuit): The circuit.

    Returns:
        Circuit: A new circuit with every other instruction, in order.
    """
    return _rebuild(circuit, lambda instr: None if instr.name in _NOISE else dict(instr.params or {}))


def _has_noise(circuit: Circuit) -> bool:
    for instr in circuit.operations:
        if instr.name not in _NOISE:
            continue
        params = instr.params or {}
        if params.get("prob"):
            return True
        if any(params.get("pauli_probs", {}).values()):
            return True
        dist = params.get("prob_dist")
        if dist is not None and any(float(v) for v in list(dist)[1:]):
            return True
    return False


@dataclass(frozen=True)
class PostselectedLER:
    """
    The post-selected logical error rate of a circuit's observables.

    Attributes:
        value (float): The fraction of kept shots in which some observable is not 0.
        sem (float): The binomial standard error of `value`, sqrt(value (1 - value) / kept). It is 0
            when no error was seen, and then `upper_bound` is set.
        upper_bound (float or None): 3 / kept (the rule of three, 95% confidence) when no kept shot
            had an error, else None.
        acceptance (float): kept / shots.
        kept (int): The shots in which no detector fired.
        shots (int): The shots drawn.
        errors (int): The kept shots with an observable that is not 0.
        warnings (list): Advisories, also given with `warnings.warn`: no noise in the circuit, no
            error seen, low acceptance.
    """
    value: float
    sem: float
    upper_bound: float | None
    acceptance: float
    kept: int
    shots: int
    errors: int
    warnings: list = field(default_factory=list)


def postselected_logical_error_rate(circuit: Circuit, *, p: float | None = _DEFAULT_P0, shots: int = 10 ** 6,
                                    seed: int = 0, p0: float = _DEFAULT_P0, chunk: int = 1 << 16) -> PostselectedLER:
    """
    The logical error rate of the circuit's observables among the shots in which no detector fired.

    Every shot in which any detector fired is discarded (heralded). Of the kept shots, the fraction in
    which some observable is not 0 is the post-selected logical error rate. This is the pure
    post-selection number, not a decoded logical error rate. It is xtim's
    `postselected_logical_error_rate` for every prime q: sdim refuses detectors that are random without
    noise, so every detector of an accepted circuit is deterministic and every one is post-selected,
    and at q > 2 an observable counts as an error when its shift is any non-zero residue.

    The shots come from `sdim.magic.compile_sampler(circuit, seed=seed)` with `postselect=` every
    detector, in chunks of `chunk` shots, or from the sampler of `sdim.dem` for a circuit without
    non-Clifford gates (the same rows for the same seed). The rows do not depend on how shots are
    split, so the result does not depend on `chunk`.

    Args:
        circuit (Circuit): A circuit that `sdim.magic` accepts, with at least one observable.
        p (float or None): Rescale the noise to p with `scale_noise(circuit, p, p0)` first. None runs
            the circuit as it is. Defaults to 1e-3.
        shots (int): The shots to draw (attempted shots, before post-selection).
        seed (int): The sampler's seed.
        p0 (float): The strength the circuit is written at. Defaults to 1e-3.
        chunk (int): Shots per sampler call.

    Returns:
        PostselectedLER: The rate and its statistics.

    Raises:
        ValueError: If the circuit has no observable, or `sdim.magic` refuses it.
    """
    from .gatedata import _MAGIC_ONLY_GATE_IDS

    shots = operator.index(shots)
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    if int(chunk) <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    work = circuit if p is None else scale_noise(circuit, p, p0)
    # SPP and record-controlled Paulis are Clifford, but only sdim.magic samples them.
    if any(instr.gate_id in _MAGIC_ONLY_GATE_IDS for instr in work.operations):
        from .magic import compile_sampler

        sampler = compile_sampler(work, seed=seed, dtype="auto")
    else:
        # Without non-Clifford gates sdim.magic samples the rows of sdim.dem's sampler for the same
        # seed, and sdim.dem also takes q = 2.
        from .dem import DetectorErrorModel

        sampler = DetectorErrorModel.from_circuit(work).compile_sampler(seed=seed, dtype="auto")
    if sampler.num_observables == 0:
        raise ValueError("the circuit has no observable (LOGICAL_OBSERVABLE): there is nothing to score")
    every = range(sampler.num_detectors)
    kept = errors = 0
    done = 0
    while done < shots:
        n = min(int(chunk), shots - done)
        _, obs, discarded = sampler.sample(n, postselect=every)
        kept += n - int(discarded)
        errors += int(np.count_nonzero(np.any(obs != 0, axis=1)))
        done += n
    notes = []
    if not _has_noise(work):
        notes.append("no noise: the circuit has no noise gate with a non-zero probability, so the value is the "
                     "noiseless logical error rate")
    value = errors / kept if kept else float("nan")
    upper = None
    if kept and errors == 0:
        upper = 3.0 / kept
        notes.append(f"no logical error among {kept} kept shots: the rate is below {upper:.3g} (rule of three, "
                     "95% confidence)")
    if kept < max(100, shots // 1000):
        notes.append(f"low acceptance: {kept} of {shots} shots kept; draw more shots")
    sem = math.sqrt(value * (1 - value) / kept) if kept else float("nan")
    for note in notes:
        warnings.warn(note, stacklevel=2)
    return PostselectedLER(value=value, sem=sem, upper_bound=upper, acceptance=kept / shots, kept=kept,
                           shots=shots, errors=errors, warnings=notes)

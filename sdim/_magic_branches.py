"""
Circuits partitioned by input digits (xtim's `IF` blocks) and circuits that start from a carried state
(xtim's `INPUT_QUBITS` ports), at odd prime q (sections 24.7 and 24.8 of `sdim/tableau/MAGIC.md`).

IF blocks. A `BranchedCircuit` is a list of segments, each an sdim `Circuit` on the same qudits. A
segment can be guarded by a condition `input[i] == v` on a digit of Z_q that the caller gives per
shot. At q = 2 the condition `input[i] == 1` is xtim's `IF b[i] { ... }`. For one pattern of
input digits the branched circuit resolves to an ordinary circuit: the unguarded segments and
the guarded segments whose conditions hold, in order. `compile_partitioned_sampler` groups the
shots by their pattern, samples each group with the exact sampler of its resolved circuit, and
puts the rows back in shot order, as xtim's `PartitionedTwirlSampler` does. The detectors and
observables are laid out over the whole branched circuit (xtim's superset layout), with a live
mask that marks the targets of the blocks that the shot took.

Carried states. `input_state_of(producer, output_qudits)` names the state that a producer circuit
leaves on some of its qudits, and `compile_sampler_from_carried_state(consumer, state,
input_qudits)` samples a consumer whose input qudits start in that state. The state is the
producer's noiseless state (xtim's ideal state), records included: the two circuits are composed
into one, with the producer's noise removed, its output qudits wired to the consumer's input
qudits and its other qudits left alone. The composite is an ordinary circuit, so its law is
section 24.3 of the note, over every outcome of the producer's measurements. A per-shot Pauli on
the input port (xtim's `input_pauli`) is a fault at the splice: its rows are read once, and each
shot adds them with the frame's coefficients.

Both reduce to xtim at q = 2, and both are exact: each pattern and each frame is sampled from the
exact law of its circuit. Nothing depends on q.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Iterator, Sequence

import numpy as np

from . import _ancilla
from ._magic_decisions import DecisionModel, _decision_model
from ._magic_output import _qudits_of
from ._magic_tools import without_noise
from .circuit import Circuit
from .dem import _gc_paused
from .gatedata import PAULI_PRODUCT_GATES, _pauli_product, parse_pauli_product

_RECORD_TARGETS = ("DETECTOR", "LOGICAL_OBSERVABLE", "DECISION", "PAULI_EXPECTATION")
_OUTPUTS = _RECORD_TARGETS + ("OUTPUT_QUBITS",)

__all__ = ["BranchedCircuit", "CarriedState", "PartitionedSampler", "bare_state_of", "carried_model",
           "compile_partitioned_sampler", "compile_sampler_from_carried_state", "input_state_of"]


def _source_qudits(op, n: int) -> list:
    # _qudits_of reduces indices mod n. An invalid source index must not wrap onto a port.
    for q in (op.qudit_index, op.target_index):
        if q is not None and not -n <= q < n:
            raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n} qudits")
    return _qudits_of(op, n)


def _gate_uses(circuit: Circuit) -> Iterator[tuple[int, str]]:
    """The gates, measurements and resets on each qudit, in circuit order."""
    for op in circuit.operations:
        if op.name in _OUTPUTS or op.name in ("N1", "N2", "TICK"):
            continue
        for q in _source_qudits(op, circuit.num_qudits):
            yield q, op.name


def _copy_ops(source: Circuit, target: Circuit, qudit_map=None) -> None:
    """Appends the instructions of `source` to `target`, with the qudits renamed by qudit_map."""
    for op in source.operations:
        if qudit_map is None or op.name in _RECORD_TARGETS or op.name == "TICK":
            target.operations.append(op)
            continue
        params = dict(op.params or {})
        qudits = []
        if op.name in ("CCZ", "OUTPUT_QUBITS"):
            params["qudits"] = tuple(qudit_map[q] for q in params["qudits"])
        elif op.name in PAULI_PRODUCT_GATES:
            product = parse_pauli_product(params["pauli"], source.dimension, source.num_qudits)
            factors = tuple((qudit_map[q], x, z) for q, x, z in product.factors)
            params["pauli"] = _pauli_product(factors, product.negated, source.dimension)
        else:
            qudits = [qudit_map[q] for q in _source_qudits(op, source.num_qudits)]
        target.add_gate(op.name, *qudits, **params)


class BranchedCircuit:
    """
    A circuit with segments guarded by input digits: xtim's `IF` blocks over `INPUT_BITS`.

    Args:
        num_qudits (int): The qudits of every segment.
        dimension (int): The qudit dimension q.
        num_inputs (int): How many input digits a shot gives.

    Segments are sdim Circuits on the same qudits. Record references inside a segment must count
    back (`rec[-k]`), since the records before a segment depend on the blocks taken. The ancilla of a
    segment from `sdim.stim_io.from_stim` moves to one more qudit when another segment has data on its
    qudit, as in `c1 + c2`.
    """

    def __init__(self, num_qudits: int, dimension: int, num_inputs: int):
        self.num_qudits = operator.index(num_qudits)
        self.dimension = operator.index(dimension)
        self.num_inputs = operator.index(num_inputs)
        self.segments: list = []

    def add(self, segment: Circuit) -> None:
        """Appends a segment that every shot runs."""
        self._check(segment)
        self.segments.append((None, segment))

    def add_if(self, input_index: int, segment: Circuit, value: int = 1) -> None:
        """
        Appends a segment that runs when input digit `input_index` equals `value` (mod q).

        At q = 2 with the default value 1 this is xtim's `IF b[input_index] { segment }`.
        """
        i = operator.index(input_index)
        if not 0 <= i < self.num_inputs:
            raise ValueError(f"input {i} is out of range: the circuit has {self.num_inputs} inputs")
        self._check(segment)
        self.segments.append(((i, operator.index(value) % self.dimension), segment))

    def _check(self, segment: Circuit) -> None:
        if not isinstance(segment, Circuit):
            raise TypeError(f"a segment is an sdim Circuit, not {type(segment).__name__}")
        if segment.dimension != self.dimension or segment.num_qudits != self.num_qudits:
            raise ValueError(f"a segment has {segment.num_qudits} qudits at q = {segment.dimension}, but the "
                             f"branched circuit has {self.num_qudits} at q = {self.dimension}")

    @property
    def driving_inputs(self) -> list:
        """The inputs that some condition reads, in increasing order."""
        return sorted({cond[0] for cond, _ in self.segments if cond is not None})

    def _counts(self, segment: Circuit) -> tuple:
        det = sum(op.name == "DETECTOR" for op in segment.operations)
        obs = sum(op.name == "LOGICAL_OBSERVABLE" for op in segment.operations)
        return det, obs

    @property
    def num_detectors(self) -> int:
        """Detectors over all segments, the superset layout."""
        return sum(self._counts(s)[0] for _, s in self.segments)

    @property
    def num_observables(self) -> int:
        """Observables over all segments, the superset layout."""
        return sum(self._counts(s)[1] for _, s in self.segments)

    def taken(self, pattern) -> list:
        """Whether each segment runs for the input digits `pattern`."""
        pattern = [operator.index(v) % self.dimension for v in pattern]
        if len(pattern) != self.num_inputs:
            raise ValueError(f"a pattern has {self.num_inputs} digits, not {len(pattern)}")
        return [cond is None or pattern[cond[0]] == cond[1] for cond, _ in self.segments]

    def resolve(self, pattern) -> Circuit:
        """The ordinary circuit that the input digits `pattern` select."""
        # Placed over all segments, so that every pattern gives the same qudits.
        segments = [seg for _, seg in self.segments]
        placed = _ancilla.place(segments, strict=0) if segments else None
        out = Circuit(self.num_qudits if placed is None else placed[2], self.dimension)
        for k, take in enumerate(self.taken(pattern)):
            if take:
                seg = segments[k] if placed is None else _ancilla.replaced(segments[k], placed, k)
                out.operations.extend(seg.operations)
        return out

    def live(self, pattern) -> tuple:
        """The superset positions of the detectors and of the observables of the resolved circuit."""
        det, obs = [], []
        d0 = o0 = 0
        for take, (_, seg) in zip(self.taken(pattern), self.segments):
            nd, no = self._counts(seg)
            if take:
                det.extend(range(d0, d0 + nd))
                obs.extend(range(o0, o0 + no))
            d0 += nd
            o0 += no
        return np.array(det, dtype=np.int64), np.array(obs, dtype=np.int64)


class PartitionedSampler:
    """
    An exact sampler of a `BranchedCircuit`: one sampler per pattern of the driving inputs.

    Made by `compile_partitioned_sampler`. The pattern of a shot is its digits on the inputs that
    some condition reads. Pattern p's sampler is the exact sampler of the resolved circuit, seeded
    from the seed and the pattern, and it is compiled the first time a shot needs it.
    `sample(inputs)` draws group p with as many shots as it has and puts the rows back in shot
    order. As in xtim, a shot's row depends on the other shots of its group in the call:
    `sampler_for_pattern(pattern).sample(...)` gives the stream of one pattern.
    """

    def __init__(self, branched: BranchedCircuit, decisions=None, seed=None, dtype=np.int64):
        # Read once: every pattern uses them, and an iterator would be empty after the first.
        decisions = None if decisions is None else tuple(decisions)
        if any(cond is not None for cond, _ in branched.segments):
            for item in decisions or ():
                absolute = (not isinstance(item, str) and operator.index(item) >= 0) or (
                    isinstance(item, str) and re.search(r"rec\s*\[\s*\+?\s*\d", item))
                if absolute:
                    raise ValueError(f"decision {item!r} names a record by its absolute index, but the records before "
                                     "it depend on the blocks a shot takes; count back with rec[-k] or a negative index")
        self.branched = branched
        self._decisions = decisions
        self._seed = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        self._dtype = dtype
        self._cache: dict = {}

    def sampler_for_pattern(self, pattern):
        """The exact sampler (a `DecisionSampler`) of the circuit that the input digits `pattern` select."""
        b = self.branched
        full = [operator.index(v) % b.dimension for v in pattern]
        key = tuple(full[i] for i in b.driving_inputs)
        found = self._cache.get(key)
        if found is None:
            seq = np.random.SeedSequence(self._seed.entropy, spawn_key=self._seed.spawn_key + key)
            model = _decision_model(b.resolve(full), self._decisions, True)
            found = self._cache[key] = (model, model.compile_sampler(seed=seq, dtype=self._dtype), b.live(full))
        return found[1]

    def model_for_pattern(self, pattern) -> DecisionModel:
        """The exact model of the circuit that the input digits `pattern` select."""
        pattern = tuple(pattern)
        self.sampler_for_pattern(pattern)
        b = self.branched
        full = [operator.index(v) % b.dimension for v in pattern]
        return self._cache[tuple(full[i] for i in b.driving_inputs)][0]

    def sample(self, inputs):
        """
        Draws one shot per row of `inputs`.

        Args:
            inputs: Integers of shape (shots, num_inputs), the input digits of each shot.

        Returns:
            tuple: (detectors, observables, decisions, live): detectors and observables over the
                superset layout (0 where the shot's blocks did not declare them), the decisions,
                and the live mask of the detectors (True where the shot declared them), as xtim
                returns it. Observables have no mask: an observable of a block the shot did not
                take reads 0, and `branched.live(pattern)` gives its positions.
        """
        b = self.branched
        inputs = np.asarray(inputs)
        if inputs.ndim != 2 or inputs.shape[1] != b.num_inputs or not np.issubdtype(inputs.dtype, np.integer):
            raise ValueError(f"inputs must be integers of shape (shots, {b.num_inputs}), not {inputs.shape}")
        shots = inputs.shape[0]
        digits = inputs % b.dimension
        drive = digits[:, b.driving_inputs] if b.driving_inputs else np.zeros((shots, 0), dtype=np.int64)
        det = np.zeros((shots, b.num_detectors), dtype=np.int64)
        obs = np.zeros((shots, b.num_observables), dtype=np.int64)
        live = np.zeros((shots, b.num_detectors), dtype=bool)
        decisions = None
        if shots == 0:
            return det, obs, np.zeros((0, 0), dtype=np.int64), live
        patterns, first, group = np.unique(drive, axis=0, return_index=True, return_inverse=True)
        group = group.reshape(-1)
        for p in np.argsort(first):
            rows = np.flatnonzero(group == p)
            sampler = self.sampler_for_pattern(digits[rows[0]])
            key = tuple(int(v) for v in patterns[p])
            _, _, (det_pos, obs_pos) = self._cache[key]
            d_, o_, c_ = sampler.sample(len(rows))
            det[np.ix_(rows, det_pos)] = d_
            obs[np.ix_(rows, obs_pos)] = o_
            live[np.ix_(rows, det_pos)] = True
            if decisions is None:
                decisions = np.zeros((shots, c_.shape[1]), dtype=np.int64)
            if c_.shape[1] != decisions.shape[1]:
                raise ValueError("the patterns of this circuit declare different numbers of decisions")
            decisions[rows] = c_
        return det, obs, decisions, live


def compile_partitioned_sampler(branched: BranchedCircuit, decisions=None, seed=None,
                                dtype=np.int64) -> PartitionedSampler:
    """An exact sampler of a `BranchedCircuit`, see `PartitionedSampler`."""
    if not isinstance(branched, BranchedCircuit):
        raise TypeError(f"compile_partitioned_sampler takes a BranchedCircuit, not {type(branched).__name__}")
    return PartitionedSampler(branched, decisions, seed, dtype)


class CarriedState:
    """
    The noiseless state that a producer circuit leaves on its output qudits (xtim's ideal state).

    Made by `input_state_of` or `bare_state_of`. It holds the producer without its noise and the
    output qudits in port order. Measurements of the producer stay in it: the carried state is
    the mixture over their outcomes, as the composite circuit samples it.
    """

    def __init__(self, producer: Circuit, output_qudits: Sequence[int]):
        if not isinstance(producer, Circuit):
            raise TypeError(f"a producer is an sdim Circuit, not {type(producer).__name__}")
        out = [operator.index(q) for q in output_qudits]
        if len(set(out)) != len(out) or any(not 0 <= q < producer.num_qudits for q in out) or not out:
            raise ValueError(f"the output qudits {out} must be distinct qudits of the producer")
        last = dict(_gate_uses(producer))
        bad = [q for q in out if last.get(q) in ("M", "M_X")]
        if bad:
            raise ValueError(f"output qudits {bad} are measured after their last gate; a carried qudit must not be "
                             "measured last (xtim's RF_OUTPUT_MEASURED)")
        self.producer = without_noise(producer)
        self.output_qudits = out
        self.dimension = producer.dimension

    @property
    def num_ports(self) -> int:
        return len(self.output_qudits)


def input_state_of(producer: Circuit, output_qudits: Sequence[int]) -> CarriedState:
    """The carried state of a producer on its output qudits, see `CarriedState`."""
    return CarriedState(producer, output_qudits)


def bare_state_of(producer: Circuit, output_qudits: Sequence[int] | None = None) -> CarriedState:
    """
    The carried state of a producer on `output_qudits`, by default every qudit that is not measured
    after its last gate, see `CarriedState`.
    """
    if output_qudits is None:
        last = dict(_gate_uses(producer))
        output_qudits = [q for q in range(producer.num_qudits) if last.get(q) not in ("M", "M_X")]
    return CarriedState(producer, output_qudits)


def _compose(state: CarriedState, consumer: Circuit, input_qudits: Sequence[int]) -> tuple:
    """
    The producer without noise, then a zero-probability N1 on each port qudit, then the consumer.

    The consumer's input qudit i is the producer's output qudit i. Its other qudits are fresh.
    Only the consumer's output declarations survive, with its registers in the new numbering.
    Returns the composite and the port gates in port order.
    """
    inp = [operator.index(q) for q in input_qudits]
    if len(inp) != state.num_ports:
        raise ValueError(f"the consumer has {len(inp)} input qudits, but the state has {state.num_ports} ports")
    if len(set(inp)) != len(inp) or any(not 0 <= q < consumer.num_qudits for q in inp):
        raise ValueError(f"the input qudits {inp} must be distinct qudits of the consumer")
    if consumer.dimension != state.dimension:
        raise ValueError(f"the consumer is at q = {consumer.dimension} and the state at q = {state.dimension}")
    n_p = state.producer.num_qudits
    qmap = dict(zip(inp, state.output_qudits))
    first_use = {}
    for q, name in _gate_uses(consumer):
        if q in qmap:
            first_use.setdefault(q, name)
    bad = [q for q, name in first_use.items() if name == "RESET"]
    if bad:
        raise ValueError(f"input qudits {bad} are reset before any other use, which discards the carried state")
    nxt = n_p
    for q in range(consumer.num_qudits):
        if q not in qmap:
            qmap[q] = nxt
            nxt += 1
    comp = Circuit(nxt, state.dimension)
    for op in state.producer.operations:
        if op.name in _OUTPUTS:
            continue
        # A negative index counts back from the producer's width, not the wider composite.
        if any(q is not None and q < 0 for q in (op.qudit_index, op.target_index)):
            comp.add_gate(op.name, *_source_qudits(op, n_p), **(op.params or {}))
        else:
            comp.operations.append(op)
    ports = []
    for q in state.output_qudits:
        comp.add_gate("N1", q, prob=0.0)
        ports.append(comp.operations[-1])
    _copy_ops(consumer, comp, qmap)
    return comp, ports


def compile_sampler_from_carried_state(consumer: Circuit, state: CarriedState, input_qudits: Sequence[int],
                                       decisions=None, seed=None, dtype=np.int64, *, merge: bool = True):
    """
    An exact sampler of a consumer circuit whose input qudits start in a carried state.

    The consumer's detectors, observables and decisions are those of the composite circuit
    (section 24.8 of `MAGIC.md`): detectors and observables are shifts from their noiseless
    values on the carried state, decisions raw. `sample(shots, input_frame=...)` takes a Pauli
    on the input port per shot, the X powers of the port qudits and then their Z powers, as
    xtim's `input_pauli`.

    Args:
        consumer (Circuit): The consumer. Its record references must count back (`rec[-k]`),
            since the producer's records come first in the composite.
        state (CarriedState): The carried state.
        input_qudits: The consumer's qudits that receive the state, in port order.
        decisions, seed, dtype, merge: As for `compile_decision_sampler`.

    Returns:
        DecisionSampler: The sampler, with `num_ports` frame coordinates (2 per port qudit).
    """
    with _gc_paused():
        comp, ports = _compose(state, consumer, input_qudits)
        model = _decision_model(comp, decisions, merge, tuple(ports))
    return model.compile_sampler(seed=seed, dtype=dtype)


def carried_model(consumer: Circuit, state: CarriedState, input_qudits: Sequence[int], decisions=None, *,
                  merge: bool = True) -> DecisionModel:
    """The exact model of a consumer on a carried state; `law(faults, frame=...)` gives the law of one frame."""
    with _gc_paused():
        comp, ports = _compose(state, consumer, input_qudits)
        return _decision_model(comp, decisions, merge, tuple(ports))

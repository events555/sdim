"""
noise_model.py -- noise models for qudit simulations.

Reads, validates, generates, writes and applies noise models. A NoiseModel records,
for each gate name, which Pauli channel ("flip", "phase", "dep" or a "pauli" table) is
associated with it, with what probability, and whether it acts before or after the gate;
and which channel applies to idling qudits. `NoiseModel.apply(circuit)` turns a noiseless sdim
circuit into a noisy one (see "Applying a model" below).

JSON format (schema_version 1)
------------------------------
{
  "schema_version": 1,
  "name": "example",
  "description": "optional free text",
  "dimension": 3,
  "gates": {
    "H":    {"channel": "dep", "when": "after", "p": 0.0001},
    "CNOT": {"channel": "dep", "when": "after", "two_qudit_channel": false,
             "single_qudit_noise_gate_target": "target", "p": 0.001},
    "M":    {"channel": "flip", "when": "before", "p": 0.002},
    "RESET": {"channel": "flip", "when": "after", "p": 0.001},
    "I":    {"channel": "pauli", "when": "after",
             "pauli_probs": {"Z*": 0.001, "X*": 3e-05, "X*Z*": 2e-05}},
    "CNOT_INV": {"channel": "pauli", "when": "after", "two_qudit_channel": true,
                 "pauli_probs": {"I,Z": 0.0001, "Z,Z": 0.002, "X2Z,I": 0.0001}}
  },
  "idle": {
    "default":     {"channel": "phase", "p": 5e-05},
    "measurement": {"channel": "dep", "p": 2e-04}
  }
}

Gates
-----
* "channel" is "flip", "phase" or "dep"; "p" is that channel's probability.
* "channel": "pauli" gives a per-Pauli channel in "pauli_probs" instead of "p": an object
  from Pauli keys to probabilities, which sdim's N1 or N2 receives as its pauli_probs (see
  sdim.pauli_channel). A key is a Pauli ("X", "X2Z", "Z,Z", "I,Z3") or a class of Paulis
  ("X*", "Z*", "X*Z*", "Z*,Z*", "X*,I"), whose probability is spread uniformly over the
  class, and one table holds Pauli keys only or class keys only. The entries are disjoint
  outcomes whose sum, at most 1, is the probability that the channel applies a Pauli. The
  model checks the keys against its dimension and writes them as sdim's circuit files do,
  in the order of sdim's stored table, so other spellings ("X^2Z", the tuple form) read
  back in that form, and zero entries are dropped. Class keys cost one entry whatever the
  dimension is, and DetectorErrorModel.from_circuit splits a table of class keys exactly
  into independent mechanisms when the split has no negative rate (see sdim.dem); a table
  of Pauli keys becomes a table mechanism, which decoders read to first order.
* "when" is "before" or "after" the gate. Measurement errors belong "before" the
  measurement: "flip" for a Z-basis measurement, "phase" for an X-basis one.
* A two-qudit gate (CNOT, ...) must say "two_qudit_channel": true or false.
    true  -> the channel acts on both qudits of the gate (sdim's N2, which takes two-qudit
             depolarizing or a pauli_probs table, so the channel must be "dep" or "pauli"
             when the model is applied; a "pauli" table then has two-qudit keys).
    false -> a single-qudit channel on one qudit of the gate, named by
             "single_qudit_noise_gate_target": "control" or "target", or an independent copy
             on each of them: "both".
* Single-qudit gates take neither key.
* Gates whose qudits sit in their parameters (TPP, TPP_INV, SPP and SPP_INV about a Pauli
  product, and CCZ) take a single-qudit channel and neither key. The channel acts on each
  qudit of the gate, and those qudits do not idle in its layer.
* "I" (identity) is an ordinary gate: a circuit can place I where qudits wait, and the model
  gives that wait its noise. The memory experiment (benchmarking/ler.py) puts I on every data
  qudit once per round, so code-capacity and phenomenological noise are models too.

Idling
------
The keys under "idle" name idling contexts (for example "measurement" for qudits
idling while others are measured); "default" is the fallback for a context with no
entry. Idle channels are single-qudit.

Applying a model
----------------
`apply` copies the circuit instruction by instruction. Each gate with an entry gets its
channel immediately before or after it (N1 with 'f', 'p' or 'd'; N2 for a two-qudit
channel; N1 or N2 with pauli_probs for a "pauli" channel, where every gate given equal
tables shares one stored dict); gates without an entry, annotations (DETECTOR, LOGICAL_OBSERVABLE) and noise
already in the circuit are copied unchanged. Idle noise needs layers: if the circuit has
TICKs, the instructions between two TICKs (and before the first and after the last) are a
layer, and every qudit no gate in a layer touches gets the idle channel for that layer, at
its end: "measurement" if the layer contains a measurement or reset, else "default". A
circuit without TICKs gets no idle noise. Zero-probability channels are left out.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sdim import Circuit
from sdim.gatedata import PAULI_PRODUCT_GATES, GateData, parse_pauli_product
from sdim.dem import _class_split
from sdim.pauli_channel import STAR, canonical_pauli_probs, format_pauli_key

SCHEMA_VERSION = 1

CHANNEL_KINDS = ("flip", "phase", "dep", "pauli")
WHEN_VALUES = ("before", "after")
TWO_QUDIT_KEY = "two_qudit_channel"
TARGET_KEY = "single_qudit_noise_gate_target"
TARGET_VALUES = ("control", "target", "both")

# Arity of sdim's gates (canonical names), taken from sdim's gate table so the two stay in
# sync. Noise gates and zero-qudit annotations (DETECTOR, TICK, ...) are left out. Used for
# validation. A gate not listed here is treated as two-qudit if its entry has
# "two_qudit_channel", and as single-qudit otherwise.
KNOWN_GATE_ARITY: dict[str, int] = {
    g.name: g.arg_count for g in GateData().gateMap.values()
    if g.arg_count > 0 and g.name not in ("N1", "N2")
}


class NoiseModelError(ValueError):
    """Raised for a malformed or invalid noise model description."""


def _check_keys(obj: Any, *, allowed: Iterable[str], required: Iterable[str] = (), where: str) -> None:
    if not isinstance(obj, Mapping):
        raise NoiseModelError(f"{where}: expected an object, got {type(obj).__name__}")
    unknown = set(obj) - set(allowed)
    if unknown:
        raise NoiseModelError(
            f"{where}: unknown key(s) {sorted(unknown)}; allowed keys are {sorted(allowed)}")
    missing = set(required) - set(obj)
    if missing:
        raise NoiseModelError(f"{where}: missing required key(s) {sorted(missing)}")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_probability(p: Any, where: str) -> float:
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise NoiseModelError(f"{where}: 'p' must be a number, got {p!r}")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise NoiseModelError(f"{where}: 'p' must lie between 0 and 1, got {p}")
    return float(p)


# ---------------------------------------------------------------------------
# Building blocks of a noise model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Channel:
    """
    A noise channel on one qudit, or on two (two_qudit).

    kind: "flip", "phase" or "dep" with the probability p, or "pauli" with a per-Pauli table.
    pauli_probs: only for "pauli": the table, as (key, probability) pairs or a mapping. A key is
        a Pauli key or a class key of `sdim.pauli_channel` ("X2Z", "Z,Z", "Z*", "Z*,Z*"), and
        the probabilities are disjoint outcomes. A "pauli" channel takes no p: its p is set to
        the exact sum of the table. The keys are checked against the dimension by the
        NoiseModel that holds the channel, which also writes them in the canonical form that
        sdim's circuit files use.
    """
    kind: str
    p: float | None = None
    two_qudit: bool = False
    pauli_probs: Any = None

    def __post_init__(self) -> None:
        if self.kind not in CHANNEL_KINDS:
            raise NoiseModelError(f"unknown channel {self.kind!r}; known channels are {list(CHANNEL_KINDS)}")
        if not isinstance(self.two_qudit, bool):
            raise NoiseModelError(f"two_qudit must be true or false, got {self.two_qudit!r}")
        if self.kind != "pauli":
            if self.pauli_probs is not None:
                raise NoiseModelError(f"channel {self.kind}: pauli_probs belongs to the channel 'pauli' only")
            _check_probability(self.p, f"channel {self.kind}")
            return
        if self.p is not None:
            raise NoiseModelError("channel pauli: give the table in pauli_probs and no p; p is the sum "
                                  "of the table")
        items = _pauli_items(self.pauli_probs, "channel pauli")
        object.__setattr__(self, "pauli_probs", items)
        object.__setattr__(self, "p", math.fsum(value for _, value in items))

    @classmethod
    def from_dict(cls, obj: Any, where: str, *, extra_keys: Iterable[str] = (),
                  two_qudit: bool = False) -> Channel:
        kind = obj.get("channel") if isinstance(obj, Mapping) else None
        if kind == "pauli":
            _check_keys(obj, allowed={"channel", "pauli_probs", *extra_keys},
                        required={"channel", "pauli_probs"}, where=where)
            table = obj["pauli_probs"]
            if not isinstance(table, Mapping):
                raise NoiseModelError(f"{where}: 'pauli_probs' must be an object from Pauli keys to "
                                      f"probabilities, got {type(table).__name__}")
            for key in table:
                if not isinstance(key, str):
                    raise NoiseModelError(f"{where}: a key of 'pauli_probs' must be a string such as "
                                          f"\"X2Z\" or \"Z*,Z*\", got {key!r}")
            return cls("pauli", None, two_qudit, _pauli_items(table, where))
        _check_keys(obj, allowed={"channel", "p", *extra_keys},
                    required={"channel", "p"}, where=where)
        if kind not in CHANNEL_KINDS:
            raise NoiseModelError(f"{where}: unknown channel {kind!r}; "
                                  f"known channels are {list(CHANNEL_KINDS)}")
        return cls(kind, _check_probability(obj["p"], where), two_qudit)

    def to_dict(self) -> dict:
        if self.kind == "pauli":
            return {"channel": self.kind, "pauli_probs": _pauli_json(self.pauli_probs)}
        return {"channel": self.kind, "p": self.p}


def _pauli_items(table: Any, where: str) -> tuple:
    """
    A pauli_probs table as a tuple of (key, probability) pairs, in the order given.

    A key is a string or a tuple of exponents, and a probability a finite real number that is not
    negative. The keys themselves, the dimension and the sum are checked by the model
    (`NoiseModel.validate`), which knows the dimension and the arity of the gate.

    Args:
        table: A mapping from Pauli keys to probabilities, or a tuple of (key, probability)
            pairs. A key given as a list is read as a tuple.
        where: What the error messages call the table, such as "gates.H".

    Returns:
        A tuple of (key, probability) pairs, each probability a Python float.

    Raises:
        NoiseModelError: If the table is not a mapping or pairs, a key is neither a string nor a
            tuple, or a probability is not a number, is negative, or is not finite as a float.
    """
    if isinstance(table, tuple):
        try:
            table = dict(table)
        except (TypeError, ValueError):
            raise NoiseModelError(f"{where}: pauli_probs must be a mapping or (key, probability) "
                                  "pairs") from None
    if not isinstance(table, Mapping):
        raise NoiseModelError(f"{where}: pauli_probs must be a mapping from Pauli keys to "
                              f"probabilities, got {type(table).__name__}")
    items = []
    for key, value in table.items():
        if isinstance(key, list):
            key = tuple(key)
        if not isinstance(key, (str, tuple)):
            raise NoiseModelError(f"{where}: Pauli key {key!r} must be a string such as \"X2Z\" or a "
                                  "tuple of exponents")
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise NoiseModelError(f"{where}: pauli_probs[{key!r}] must be a number, got {value!r}")
        try:
            probability = float(value)
        except OverflowError:
            probability = math.inf
        if not math.isfinite(probability) or probability < 0:
            raise NoiseModelError(f"{where}: pauli_probs[{key!r}] must be finite and not negative, "
                                  f"got {value}")
        items.append((key, probability))
    return tuple(items)


def _pauli_json(items: tuple) -> dict:
    """
    The JSON object of a table: each key as a string, each probability as a float.

    Args:
        items: The (key, probability) pairs of a channel. A tuple key is written with
            `format_pauli_key`.

    Returns:
        A dict from key strings to floats, in the order of the pairs.

    Raises:
        ValueError: From `format_pauli_key`, for a tuple key that is not 2 or 4 exponents or '*'.
    """
    return {key if isinstance(key, str) else format_pauli_key(key): value for key, value in items}


@dataclass(frozen=True)
class GateNoise:
    """The noise attached to one gate.

    when:   "before" or "after" the gate.
    target: for a single-qudit channel on a two-qudit gate, the qudit it acts on
            ("control" or "target", or "both" for an independent copy on each); None otherwise.
    The entry describes a two-qudit gate when its channel is two-qudit or it names
    a target (see is_two_qudit_gate).
    """
    channel: Channel
    when: str = "after"
    target: str | None = None

    @property
    def is_two_qudit_gate(self) -> bool:
        return self.channel.two_qudit or self.target is not None

    @classmethod
    def from_dict(cls, obj: Any, gate_name: str, where: str) -> GateNoise:
        _check_keys(obj, allowed={"channel", "p", "pauli_probs", "when", TWO_QUDIT_KEY, TARGET_KEY},
                    required={"channel"}, where=where)
        gate_arity = KNOWN_GATE_ARITY.get(gate_name)
        has_flag = TWO_QUDIT_KEY in obj
        if gate_arity == 2 and not has_flag:
            raise NoiseModelError(f"{where}: two-qudit gate {gate_name} needs "
                                  f"'{TWO_QUDIT_KEY}': true or false")
        if gate_arity == 1 and (has_flag or TARGET_KEY in obj):
            bad = TWO_QUDIT_KEY if has_flag else TARGET_KEY
            raise NoiseModelError(f"{where}: '{bad}' only applies to two-qudit gates")
        two_qudit = obj.get(TWO_QUDIT_KEY, False)
        if not isinstance(two_qudit, bool):
            raise NoiseModelError(f"{where}: '{TWO_QUDIT_KEY}' must be true or false, got {two_qudit!r}")
        target = obj.get(TARGET_KEY)
        if has_flag and not two_qudit and target is None:
            raise NoiseModelError(f"{where}: with '{TWO_QUDIT_KEY}': false, give "
                                  f"'{TARGET_KEY}': \"control\", \"target\" or \"both\"")
        channel = Channel.from_dict(obj, where, extra_keys=("when", TWO_QUDIT_KEY, TARGET_KEY),
                                    two_qudit=two_qudit)
        return cls(channel, obj.get("when", "after"), target)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"channel": self.channel.kind, "when": self.when}
        if self.is_two_qudit_gate:
            out[TWO_QUDIT_KEY] = self.channel.two_qudit
        if self.target is not None:
            out[TARGET_KEY] = self.target
        if self.channel.kind == "pauli":
            out["pauli_probs"] = _pauli_json(self.channel.pauli_probs)
        else:
            out["p"] = self.channel.p
        return out

    def validate(self, gate_name: str, where: str) -> None:
        if self.when not in WHEN_VALUES:
            raise NoiseModelError(f"{where}: 'when' must be one of {WHEN_VALUES}, got {self.when!r}")
        if self.target is not None and self.target not in TARGET_VALUES:
            raise NoiseModelError(f"{where}: '{TARGET_KEY}' must be one of {TARGET_VALUES}, "
                                  f"got {self.target!r}")
        if self.channel.two_qudit and self.target is not None:
            raise NoiseModelError(f"{where}: with '{TWO_QUDIT_KEY}': true the channel acts on "
                                  f"both qudits; remove '{TARGET_KEY}'")
        if gate_name in _PARAMS_QUDIT_GATES and self.is_two_qudit_gate:
            raise NoiseModelError(f"{where}: {gate_name} acts on the qudits in its parameters, and its "
                                  f"channel acts on each of them; give a single-qudit channel without "
                                  f"'{TWO_QUDIT_KEY}' / '{TARGET_KEY}'")
        gate_arity = KNOWN_GATE_ARITY.get(gate_name)
        if gate_arity == 1 and self.is_two_qudit_gate:
            raise NoiseModelError(f"{where}: {gate_name} acts on one qudit; remove "
                                  f"'{TWO_QUDIT_KEY}' / '{TARGET_KEY}'")
        if gate_arity == 2 and not self.is_two_qudit_gate:
            raise NoiseModelError(f"{where}: two-qudit gate {gate_name} needs "
                                  f"'{TWO_QUDIT_KEY}': true, or false with '{TARGET_KEY}'")


@dataclass
class IdleNoise:
    """Single-qudit noise on idling qudits, keyed by idling context.

    "default" applies to any context without its own entry. With no "default",
    idle qudits in unlisted contexts get no noise.
    """
    contexts: dict[str, Channel] = field(default_factory=dict)

    def channel_for(self, context: str = "default") -> Channel | None:
        return self.contexts.get(context, self.contexts.get("default"))


# ---------------------------------------------------------------------------
# Emitting noise into sdim circuits
# ---------------------------------------------------------------------------

_N1_CODE = {"flip": "f", "phase": "p", "dep": "d"}
_MEASUREMENTS = frozenset({"M", "M_X", "RESET"})


def _emit(out: Circuit, gate_name: str, noise: GateNoise, qudits: list[int], params_of) -> None:
    """
    Appends the noise of one gate entry acting on `qudits` to `out`, through `Circuit.add_gate`.

    Args:
        out: The circuit being built.
        gate_name: The gate the entry belongs to (for the error message).
        noise: The entry.
        qudits: The qudits of the gate, one or two.
        params_of: params_of(channel, two_qudit) gives the parameters of the noise gate
            (`NoiseModel._noise_params`).

    Returns:
        None. Nothing is added for a channel of probability 0.

    Raises:
        NoiseModelError: If the entry asks for a two-qudit channel that is neither depolarizing
            nor a pauli_probs table (`_check_two_qudit_kind`).
        ValueError: From `Circuit.add_gate`, for qudits it refuses.
    """
    ch = noise.channel
    if ch.p == 0:
        return
    if len(qudits) == 1:
        out.add_gate("N1", qudits[0], **params_of(ch, False))
        return
    if ch.two_qudit:
        _check_two_qudit_kind(gate_name, ch)
        out.add_gate("N2", qudits[0], qudits[1], **params_of(ch, True))
        return
    picked = {"control": qudits[:1], "target": qudits[1:], "both": qudits}[noise.target]
    for qd in picked:
        out.add_gate("N1", qd, **params_of(ch, False))


def _check_two_qudit_kind(gate_name: str, ch: Channel) -> None:
    """
    Refuses a two-qudit channel that sdim's N2 cannot apply. N2 takes "dep" and "pauli".

    Args:
        gate_name: The gate the channel belongs to (for the error message).
        ch: The two-qudit channel.

    Returns:
        None.

    Raises:
        NoiseModelError: If the channel is "flip" or "phase".
    """
    if ch.kind not in ("dep", "pauli"):
        raise NoiseModelError(f"gates.{gate_name}: a two-qudit channel becomes sdim's N2, which is "
                              f"two-qudit depolarizing; {ch.kind!r} is not available")


_NO_QUDITS = ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE")
# Gates whose qudits sit in their parameters: the Pauli product of TPP, TPP_INV, SPP and SPP_INV
# (params["pauli"]) and the three qudits of CCZ (params["qudits"]). Their instructions have no
# qudit_index.
_PARAMS_QUDIT_GATES = frozenset(PAULI_PRODUCT_GATES + ("CCZ",))


def _params_qudits(op, d: int) -> list[int]:
    """The qudits of an instruction of `_PARAMS_QUDIT_GATES`, in the order its parameters list them."""
    if op.name == "CCZ":
        return [int(q) for q in op.params["qudits"]]
    return [qudit for qudit, _, _ in parse_pauli_product(op.params["pauli"], d)[0]]


@contextlib.contextmanager
def _gc_paused():
    """
    Switches the cyclic garbage collector off for the block and restores its state afterwards.

    Building a circuit allocates millions of instructions and no reference cycle. The collector
    still runs every few thousand allocations and, at d = 51, takes two thirds of the build time.
    """
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()


def _noise_groups(gate_name: str, noise: GateNoise, controls: list[int],
                  targets: list[int] | None, params_of) -> list[tuple]:
    """
    The noise of one gate entry on a run of gates, as arguments for `Circuit.add_gates`.

    Args:
        gate_name: The gate the entry belongs to (for the error message).
        noise: The entry.
        controls: The first qudit of each gate of the run.
        targets: The second qudit of each gate, or None for one-qudit gates.
        params_of: params_of(channel, two_qudit) gives the parameters of the noise gate
            (`NoiseModel._noise_params`).

    Returns:
        A list of (name, controls, targets, params) groups, each with one noise instruction per
        gate. For one gate the groups come in the order the instructions are placed.

    Raises:
        NoiseModelError: If the entry asks for a two-qudit channel that is neither depolarizing
            nor a pauli_probs table.
    """
    ch = noise.channel
    if ch.p == 0:
        return []
    if targets is None:
        return [("N1", controls, None, params_of(ch, False))]
    if ch.two_qudit:
        _check_two_qudit_kind(gate_name, ch)
        return [("N2", controls, targets, params_of(ch, True))]
    picked = {"control": [controls], "target": [targets], "both": [controls, targets]}[noise.target]
    return [("N1", qudits, None, params_of(ch, False)) for qudits in picked]


_PLAIN_TYPES = (int, float, str, bool, type(None))


def _params_key(params: dict):
    """
    A hashable key that two params dicts share only if a copy of one is identical to the other.

    The key holds each parameter's name, the type of its value and the value, in the order of the
    dict. So prob=1 and prob=1.0, a float and a NumPy float, and two key orders all stay apart, and
    the instructions of a group can share one dict without changing any of them. A dict with a
    value that is not a plain scalar (a prob_dist array, say) is its own key: such instructions are
    grouped only when they share the dict object.
    """
    key = []
    for name, value in params.items():
        kind = type(value)
        if kind not in _PLAIN_TYPES and not isinstance(value, np.generic):
            return id(params)
        if value != value:
            return id(params)                # nan never equals itself
        if value == 0 and isinstance(value, (float, np.floating)):
            # 0.0 == -0.0, so the sign goes in the key. No other value has a tuple as its kind.
            value, kind = math.copysign(1.0, value), ("zero", kind)
        key.append((name, kind, value))
    return tuple(key)


def _biased_class_weights(d: int, p: float, bias: float, num_qudits: int, axis: str = "Z") -> dict:
    """
    The class keys of NoiseModel.biased_circuit_level's channel on num_qudits qudits, with their
    weights: p / bias spread over all classes by their share of the Paulis, plus p (1 - 1/bias)
    over the classes of the axis (the Z classes for "Z", the X classes for "X") by their share of
    the Paulis that are powers of that letter only. Each weight is its exact value, computed in
    fractions, rounded once.

    The exact weights always have a split into independent subgroup mechanisms below full mixing,
    but sdim splits the rounded floats, and within a few units in the last place of a fully mixing
    limit the floats can cross it. So the weights also go through sdim.dem's split of class
    tables, the step that DetectorErrorModel.from_circuit runs, and a refusal there is refused
    here. The cost is at most 256 terms for N2, whatever q is.

    Args:
        d: The qudit dimension.
        p: The total probability of the channel.
        bias: At least 1, or math.inf (checked by the caller).
        num_qudits: 1 for N1, 2 for N2.
        axis: "Z" or "X", the letter whose classes get the biased part.

    Returns:
        A dict from class keys ("Z*", "X*,Z*", ...) to float weights, with zero weights left out.

    Raises:
        NoiseModelError: If q is not an integer of at least 2, if the depolarizing part or the
            biased part is fully mixing or beyond, or if sdim refuses to split the rounded
            weights (then the message is sdim's).
    """
    if not _is_int(d) or d < 2:
        raise NoiseModelError(f"dimension must be an integer >= 2, got {d!r}")
    total = Fraction(p)
    dep = Fraction(0) if math.isinf(bias) else total / Fraction(bias)
    z_part = total - dep                                 # the biased part, on the classes of the axis
    width = 2 * num_qudits
    paulis = d ** width                                  # all Paulis, the identity included
    z_paulis = d ** num_qudits                           # the powers of one letter only, with the identity
    pi_dep = dep * paulis / (paulis - 1)                 # the rate of the depolarizing mechanism
    if pi_dep >= 1:
        raise NoiseModelError(
            f"biased_circuit_level: the depolarizing part p / bias = {float(dep)!r} is fully mixing "
            f"on {num_qudits} qudit(s) at d = {d} (the limit is 1 - 1/d**{width}), so the channel has "
            "no split into independent mechanisms. Use a smaller p.")
    if z_part and z_part / (1 - pi_dep) * z_paulis / (z_paulis - 1) >= 1:
        raise NoiseModelError(
            f"biased_circuit_level: the {axis} part p (1 - 1/bias) = {float(z_part)!r} is fully mixing on "
            f"the {axis}-only Paulis of {num_qudits} qudit(s) at d = {d}, so the channel has no split into "
            "independent mechanisms. Use a smaller p.")
    # Bit j of a mask is coordinate j of (x1, z1, x2, z2): the X letters are the even bits. A class
    # of the axis has no letter of the other kind.
    other = 0b0101 if axis == "Z" else 0b1010
    weights = {}
    for mask in range(1, 1 << width):
        letters = mask.bit_count()
        weight = dep * Fraction((d - 1) ** letters, paulis - 1)
        if not mask & other:                             # a class of the axis
            weight += z_part * Fraction((d - 1) ** letters, z_paulis - 1)
        if weight:
            key = tuple(STAR if mask >> j & 1 else 0 for j in range(width))
            weights[format_pauli_key(key)] = float(weight)
    # The split that from_circuit runs, on the float weights it will see. sdim.dem has no public
    # name for it; its refusal names the class and the missing weight.
    name = f"biased_circuit_level {'N2' if num_qudits == 2 else 'N1'}"
    try:
        _class_split(canonical_pauli_probs(weights, d, num_qudits, name), d, num_qudits, name)
    except ValueError as e:
        raise NoiseModelError(f"{e} The exact weights are within rounding of a limit here; use a "
                              "smaller p.") from None
    return weights


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

@dataclass
class NoiseModel:
    dimension: int
    gates: dict[str, GateNoise] = field(default_factory=dict)
    idle: IdleNoise = field(default_factory=IdleNoise)
    name: str = "unnamed"
    description: str = ""
    # The stored pauli_probs dict of each distinct table, keyed by its content, so that equal
    # tables reach Circuit.add_gate as one shared dict (see _stored_table).
    _tables: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.validate()
        self._canonicalize_pauli_channels()

    # -- queries ------------------------------------------------------------

    def gate(self, name: str) -> GateNoise | None:
        """Noise for a gate, or None if the model has no entry for it."""
        return self.gates.get(name)

    # Single-qudit Cliffords whose rule MUL borrows, first match wins.
    MUL_RULE_ORDER = ("H", "P", "X", "Z")

    def mul_rule(self) -> GateNoise | None:
        """
        The noise a MUL gate gets when charged as a single-qudit Clifford.

        The rule is the model's own "MUL" entry if it has one. Otherwise it is the entry of the
        first of H, P, X and Z that the model lists. A model that lists none of them but puts
        noise on a two-qudit gate (CNOT or CNOT_INV), as circuit_level does, charges its gates
        through I, so MUL gets the rule of I. Any other model, code_capacity and
        phenomenological among them, has perfect gates, and MUL gets None (no noise).
        """
        own = self.gates.get("MUL")
        if own is not None:
            return own
        for g in self.MUL_RULE_ORDER:
            if g in self.gates and not self.gates[g].is_two_qudit_gate:
                return self.gates[g]
        if "CNOT" in self.gates or "CNOT_INV" in self.gates:
            i = self.gates.get("I")
            if i is not None and not i.is_two_qudit_gate:
                return i
        return None

    def with_mul_noise(self) -> NoiseModel:
        """
        This model with `mul_rule()` stored as its "MUL" entry, or the model itself when it
        already has one or the rule is None. The copy has its own gate table, so its fingerprint
        differs from this model's.
        """
        rule = self.mul_rule()
        if rule is None or "MUL" in self.gates:
            return self
        return NoiseModel(self.dimension, {**self.gates, "MUL": rule}, self.idle,
                          self.name, self.description)

    def idle_channel(self, context: str = "default") -> Channel | None:
        return self.idle.channel_for(context)

    # -- validation -------------------------------------------------------------

    def validate(self) -> None:
        if not _is_int(self.dimension) or self.dimension < 2:
            raise NoiseModelError(f"dimension must be an integer >= 2, got {self.dimension!r}")
        for name, g in self.gates.items():
            g.validate(name, f"gates.{name}")
            if g.channel.kind == "pauli":
                self._stored_table(g.channel, g.channel.two_qudit, f"gates.{name}")
        for context, ch in self.idle.contexts.items():
            if ch.two_qudit:
                raise NoiseModelError(f"idle.{context}: idle noise must be a single-qudit channel")
            if ch.kind == "pauli":
                self._stored_table(ch, False, f"idle.{context}")

    # -- pauli_probs tables --------------------------------------------------------

    def _stored_table(self, ch: Channel, two_qudit: bool, where: str = "pauli channel") -> dict:
        """
        The pauli_probs dict that `Circuit.add_gate` stores for a "pauli" channel.

        Tables with the same content, whatever their key spelling or order, give the same dict
        object, so the gates of every entry and every call share it, and sdim checks it in time
        linear in its entries and compiles it once. The cache is keyed by the dimension too, so a
        model whose dimension changed after construction checks its tables again. The cost is
        linear in the entries of the table and does not depend on the dimension.

        Args:
            ch: A "pauli" channel.
            two_qudit: True for an N2 table, False for an N1 table.
            where: What the error messages call the channel, such as "gates.CNOT".

        Returns:
            The stored dict (see `sdim.pauli_channel.canonical_pauli_probs`), shared by all equal
            tables of this model at this dimension.

        Raises:
            NoiseModelError: If sdim refuses the table at this dimension and arity (a key out of
                range, the identity, a key given twice, class keys mixed with Pauli keys, or a sum
                above 1).
        """
        num_qudits = 2 if two_qudit else 1
        d = self.dimension
        stored = self._tables.get((ch.pauli_probs, num_qudits, d))
        if stored is not None:
            return stored
        try:
            stored = canonical_pauli_probs(dict(ch.pauli_probs), self.dimension, num_qudits,
                                           f"{where} pauli_probs")
        except ValueError as e:
            raise NoiseModelError(str(e)) from None
        # Two kinds of key share the cache: (items of the channel, num_qudits, d) for the lookup
        # above, and (num_qudits, d, items of the stored table) for content. One starts with a
        # tuple and the other with an int, so they never collide.
        stored = self._tables.setdefault((num_qudits, d, tuple(stored.items())), stored)
        self._tables[(ch.pauli_probs, num_qudits, d)] = stored
        return stored

    def _noise_params(self, ch: Channel, two_qudit: bool) -> dict:
        """
        The parameters of the N1 or N2 gate that applies `ch`.

        Args:
            ch: The channel.
            two_qudit: True for N2, False for N1.

        Returns:
            {"pauli_probs": stored dict} for a "pauli" channel (`_stored_table`), {"prob": p} for
            N2, and {"noise_channel": code, "prob": p} for N1, in that key order.

        Raises:
            NoiseModelError: From `_stored_table`, for a table sdim refuses at this dimension.
        """
        if ch.kind == "pauli":
            return {"pauli_probs": self._stored_table(ch, two_qudit)}
        if two_qudit:
            return {"prob": ch.p}
        return {"noise_channel": _N1_CODE[ch.kind], "prob": ch.p}

    def _canonicalize_pauli_channels(self) -> None:
        """
        Rewrites each "pauli" channel with the keys and order of its stored table, the strings
        sdim's circuit files write (`format_pauli_key`), so that equal tables give equal models,
        equal JSON and equal fingerprints. Zero entries are dropped, as sdim drops them. New
        dicts replace `gates` and `idle` only when they hold a "pauli" channel, so the dicts the
        caller passed are not changed.

        Returns:
            None.

        Raises:
            NoiseModelError: From `_stored_table`, for a table sdim refuses at this dimension.
        """
        def canonical(ch: Channel, two_qudit: bool) -> Channel:
            if ch.kind != "pauli":
                return ch
            stored = self._stored_table(ch, two_qudit)
            return Channel("pauli", None, ch.two_qudit,
                           tuple((format_pauli_key(key), value) for key, value in stored.items()))

        if any(g.channel.kind == "pauli" for g in self.gates.values()):
            self.gates = {n: replace(g, channel=canonical(g.channel, g.channel.two_qudit))
                          for n, g in self.gates.items()}
        if any(ch.kind == "pauli" for ch in self.idle.contexts.values()):
            self.idle = IdleNoise({c: canonical(ch, False) for c, ch in self.idle.contexts.items()})

    # -- JSON ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, obj: Any) -> NoiseModel:
        _check_keys(obj, allowed={"schema_version", "name", "description", "dimension",
                                  "gates", "idle"},
                    required={"dimension"}, where="noise model")
        version = obj.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise NoiseModelError(f"unsupported schema_version {version!r} "
                                  f"(this library reads version {SCHEMA_VERSION})")
        gates_obj = obj.get("gates", {})
        idle_obj = obj.get("idle", {})
        for key, val in (("gates", gates_obj), ("idle", idle_obj)):
            if not isinstance(val, Mapping):
                raise NoiseModelError(f"{key}: expected an object, got {type(val).__name__}")
        return cls(
            dimension=obj["dimension"],
            gates={n: GateNoise.from_dict(g, n, f"gates.{n}") for n, g in gates_obj.items()},
            idle=IdleNoise({c: Channel.from_dict(ch, f"idle.{c}") for c, ch in idle_obj.items()}),
            name=obj.get("name", "unnamed"),
            description=obj.get("description", ""),
        )

    def to_dict(self) -> dict:
        self.validate()
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "name": self.name}
        if self.description:
            out["description"] = self.description
        out["dimension"] = self.dimension
        out["gates"] = {n: g.to_dict() for n, g in self.gates.items()}
        out["idle"] = {c: ch.to_dict() for c, ch in self.idle.contexts.items()}
        return out

    @classmethod
    def loads(cls, text: str) -> NoiseModel:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise NoiseModelError(f"invalid JSON at line {e.lineno}, column {e.colno}: {e.msg}") from None
        return cls.from_dict(obj)

    def dumps(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def load(cls, path: str | Path) -> NoiseModel:
        path = Path(path)
        try:
            return cls.loads(path.read_text(encoding="utf-8"))
        except NoiseModelError as e:
            raise NoiseModelError(f"{path}: {e}") from None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.dumps() + "\n", encoding="utf-8", newline="\n")

    # -- identity and metadata -----------------------------------------------

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON; equal models give equal fingerprints."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def metadata(self) -> dict:
        """Compact summary for a task's json_metadata."""
        return {"noise": self.name, "noise_dimension": self.dimension,
                "noise_fingerprint": self.fingerprint()[:16]}

    # -- applying the model -----------------------------------------------------

    def apply(self, circuit: Circuit) -> Circuit:
        """
        A noisy copy of `circuit` (see "Applying a model" in the module docstring). The input
        is not changed. Measurement records are untouched, so DETECTOR and LOGICAL_OBSERVABLE
        expressions keep their meaning.

        The instructions between two annotations or TICKs are copied together. Those with the
        same gate and equal parameters form a group, each group and each of its noise instructions
        goes in through one `Circuit.add_gates` call, and the results are put back in circuit
        order. A stretch whose gates mostly differ in their parameters is copied gate by gate.
        The time and memory are linear in the number of operations.

        The cyclic garbage collector is switched off for the call, because the copy allocates
        millions of objects and no reference cycle. The switch is process-wide. On return the
        collector is enabled again if it was enabled at the call, so a `gc.disable()` issued by
        another thread during the call is undone.

        Args:
            circuit: The noiseless circuit, of this model's dimension.

        Returns:
            The noisy circuit. Its operations equal, one for one, those of copying each
            instruction with `Circuit.add_gate` and adding its noise next to it, including the
            types of the parameter values and the order of the parameters. Instructions that
            were added by one `add_gates` call share one params dict.

        Raises:
            NoiseModelError: If the dimensions differ, or an entry asks for a two-qudit channel
                that is not depolarizing.
            ValueError: If an instruction of `circuit` is one `Circuit.add_gate` refuses. When a
                circuit has several such instructions, the one reported need not be the first.
        """
        if circuit.dimension != self.dimension:
            raise NoiseModelError(f"model is for dimension {self.dimension}, circuit has "
                                  f"dimension {circuit.dimension}")
        with _gc_paused():
            return self._apply(circuit)

    def _apply(self, circuit: Circuit) -> Circuit:
        """The body of `apply`, which has checked the dimension."""
        n = circuit.num_qudits
        out = Circuit(n, circuit.dimension)
        out_ops = out.operations
        ops = circuit.operations
        use_idle = bool(self.idle.contexts) and any(op.name == "TICK" for op in ops)
        touched: set[int] = set()
        measures = False
        params_of = self._noise_params

        def end_layer() -> None:
            nonlocal measures
            if use_idle:
                ch = self.idle_channel("measurement" if measures else "default")
                idle = [i for i in range(n) if i not in touched]
                if ch is not None and ch.p > 0 and idle:
                    out.add_gates("N1", idle, **params_of(ch, False))
            touched.clear()
            measures = False

        def copy_one(op) -> None:
            """Copies one gate instruction, with its noise, through add_gate."""
            nonlocal measures
            name, params = op.name, op.params
            qudits = [op.qudit_index] if op.target_index is None else [op.qudit_index, op.target_index]
            if name in ("N1", "N2"):                       # noise already in the circuit
                out.add_gate(name, *qudits, **params)
                return
            touched.update(qudits)
            measures = measures or name in _MEASUREMENTS
            noise = self.gate(name)
            if noise is not None and noise.when == "before":
                _emit(out, name, noise, qudits, params_of)
            out.add_gate(name, *qudits, **params)
            if noise is not None and noise.when == "after":
                _emit(out, name, noise, qudits, params_of)

        def copy_params_gate(op) -> None:
            """
            Copies an instruction whose qudits sit in its parameters (SPP, TPP, CCZ), with its noise.

            The gate's channel acts on each of its qudits, through one add_gates call of N1, and the
            qudits count as touched in their layer, so they get no idle noise there.
            """
            name = op.name
            qudits = _params_qudits(op, self.dimension)
            touched.update(qudits)
            noise = self.gate(name)
            emit = noise is not None and noise.channel.p != 0
            if emit and noise.when == "before":
                out.add_gates("N1", qudits, None, **params_of(noise.channel, False))
            out.add_gate(name, None, op.target_index, **dict(op.params))
            if emit and noise.when == "after":
                out.add_gates("N1", qudits, None, **params_of(noise.channel, False))

        def flush(segment: list) -> None:
            """Copies a stretch of gate instructions, with their noise."""
            nonlocal measures
            # Grouping pays when many gates share their parameters. Both ways give the same
            # circuit, so this choice is about time only. A short stretch, or one where a
            # sample of 64 gates has mostly different parameters, is copied gate by gate, which
            # costs what it did before the bulk path existed.
            size = len(segment)
            if size < 16:
                bulk = False
            elif 2 * len({id(op.params) for op in segment}) <= size:
                bulk = True
            else:
                sample = segment[::max(1, size // 64)]
                kinds = {(op.name, op.target_index is None, _params_key(op.params))
                         for op in sample}
                bulk = 2 * len(kinds) <= len(sample)
            if not bulk:
                for op in segment:
                    copy_one(op)
                return
            # Group by gate, arity and parameters. id() finds a shared params dict at once, and
            # an unseen dict is looked up by its key, so the cost is one dict access per gate.
            by_id: dict[tuple, list] = {}
            groups: dict[tuple, list] = {}
            for s, op in enumerate(segment):
                params = op.params
                key = (op.name, op.target_index is None, id(params))
                group = by_id.get(key)
                if group is None:
                    full = (key[0], key[1], _params_key(params))
                    group = groups.get(full)
                    if group is None:
                        group = groups[full] = [params, [], [], []]
                    by_id[key] = group
                group[1].append(s)
                group[2].append(op.qudit_index)
                group[3].append(op.target_index)

            # What each group places per gate: noise before, the gate, noise after.
            plans = []
            width = [0] * len(segment)
            for (name, one, _), (params, where, controls, targets) in groups.items():
                if one:
                    targets = None
                parts = [(name, controls, targets, params)]
                if name not in ("N1", "N2"):                   # not noise already in the circuit
                    touched.update(controls)
                    if targets is not None:
                        touched.update(targets)
                    measures = measures or name in _MEASUREMENTS
                    noise = self.gate(name)
                    if noise is not None:
                        extra = _noise_groups(name, noise, controls, targets, params_of)
                        parts = extra + parts if noise.when == "before" else parts + extra
                count = len(parts)
                for s in where:
                    width[s] = count
                plans.append((where, parts))
            first = [0, *itertools.accumulate(width)]          # output position of each gate's block
            placed: list = [None] * first[-1]
            start = len(out_ops)
            for where, parts in plans:
                if len(where) == 1:
                    # One gate goes through add_gate, as it always did. A circuit whose gates all
                    # differ in their parameters then costs what the per-gate path costs.
                    slot = first[where[0]]
                    for k, (name, controls, targets, params) in enumerate(parts):
                        out.add_gate(name, controls[0], None if targets is None else targets[0],
                                     **params)
                        placed[slot + k] = out_ops.pop()
                    continue
                for k, (name, controls, targets, params) in enumerate(parts):
                    out.add_gates(name, controls, targets, **params)
                    for s, instruction in zip(where, out_ops[start:]):
                        placed[first[s] + k] = instruction
                    del out_ops[start:]
            out_ops.extend(placed)

        segment: list = []
        for op in ops:
            name = op.name
            if op.qudit_index is not None and name not in _NO_QUDITS:
                segment.append(op)
                continue
            if segment:
                flush(segment)
                segment = []
            if name == "TICK":
                end_layer()
                out.add_gate("TICK")
            elif name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
                out.add_gate(name, **dict(op.params))
            elif name in _PARAMS_QUDIT_GATES and op.params:
                copy_params_gate(op)
            else:
                # A gate instruction without its qudit. add_gate refuses it and words the error.
                out.add_gate(name, None, op.target_index, **dict(op.params))
        if segment:
            flush(segment)
        end_layer()
        return out

    # -- standard models used by the memory experiments ----------------------------

    @classmethod
    def code_capacity(cls, dimension: int, p: float) -> NoiseModel:
        """A uniformly random non-zero shift with probability p wherever a circuit places I."""
        return cls(dimension=dimension, gates={"I": GateNoise(Channel("flip", p), "after")},
                   name="code_capacity",
                   description=f"shift noise p={p} on I (waiting data); everything else perfect")

    @classmethod
    def phenomenological(cls, dimension: int, p: float, p_meas: float | None = None) -> NoiseModel:
        """Shift noise p on I (data, once per round), and outcome flips p_meas (default p) on M."""
        p_meas = p if p_meas is None else p_meas
        return cls(dimension=dimension,
                   gates={"I": GateNoise(Channel("flip", p), "after"),
                          "M": GateNoise(Channel("flip", p_meas), "before")},
                   name="phenomenological",
                   description=f"shift noise p={p} on I, outcome flips p_meas={p_meas} before M; "
                               "perfect gates")

    @classmethod
    def circuit_level(cls, dimension: int, p: float, *, two_qudit: str = "independent") -> NoiseModel:
        """
        Every operation noisy at rate p: depolarizing after I (data, once per round) and after
        each SUM (CNOT / CNOT_INV), a shift before M and after RESET.

        two_qudit: "independent" for single-qudit depolarizing on each qudit of a SUM (graph-like
            DEMs), or "N2" for two-qudit depolarizing (hyperedges and correlated faults).
        """
        if two_qudit == "independent":
            sum_noise = GateNoise(Channel("dep", p, False), "after", "both")
        elif two_qudit == "N2":
            sum_noise = GateNoise(Channel("dep", p, True), "after")
        else:
            raise NoiseModelError(f"two_qudit must be 'independent' or 'N2', got {two_qudit!r}")
        return cls(dimension=dimension,
                   gates={"I": GateNoise(Channel("dep", p), "after"),
                          "CNOT": sum_noise, "CNOT_INV": sum_noise,
                          "M": GateNoise(Channel("flip", p), "before"),
                          "RESET": GateNoise(Channel("flip", p), "after")},
                   name=f"circuit_{two_qudit}",
                   description=f"p={p} on every I, SUM, M and RESET; SUM noise {two_qudit}")

    @classmethod
    def biased_circuit_level(cls, dimension: int, p: float, bias: float, *,
                             two_qudit: str = "independent", axis: str = "Z") -> NoiseModel:
        """
        circuit_level with Z-biased gate noise (or X-biased, with axis="X"), built from class keys
        so that one call works at every prime dimension below 2**31.

        The noise sits where circuit_level puts it: after I (data, once per round) and after
        each SUM (CNOT / CNOT_INV), and a shift ("flip", probability p) before M and after
        RESET, which bias does not change. Each I and SUM channel applies a non-identity Pauli
        with probability p, as a "pauli" channel of class keys made of two parts:

        1. A depolarizing part of total p / bias: every non-identity class gets p / bias times
           its share of the Paulis, (q - 1)**|S| / (q**2 - 1) on one qudit and
           (q - 1)**|S| / (q**4 - 1) on two, for a class with |S| starred letters.
        2. A Z part of total p (1 - 1/bias), spread uniformly over the Paulis that are powers of
           Z only: all of it on "Z*" for one qudit, and 1 / (q + 1), 1 / (q + 1) and
           (q - 1) / (q + 1) of it on "Z*,I", "I,Z*" and "Z*,Z*" for two.

        So bias is the factor by which the probability of the Paulis outside the Z classes falls
        below its value in circuit_level at the same p, or p over the depolarizing part. The
        non-Z classes ("X*", "X*Z*" and every two-qudit class with an X) hold p q / ((q + 1) bias)
        on one qudit and p q**2 / ((q**2 + 1) bias) on two, and the Z classes the rest of p.
        bias = 1 is circuit_level's channel, and bias = math.inf is pure Z noise (all of p on
        the Z classes). The ratio of the Z classes to the rest is about bias - 1 at large q.

        Why not a per-Pauli bias: with every Z-only Pauli eta times as likely as every other
        non-identity Pauli, the Z-only Paulis are q - 1 of the q**2 - 1 one-qudit Paulis and
        q**2 - 1 of the q**4 - 1 two-qudit Paulis, so they hold about eta / q (one qudit) and
        eta / q**2 (two qudits) of the noise. At q = 1000003 and eta = 1000 that is 1e-3 and
        1e-9: the channel is depolarizing whatever eta is. The bias here acts on class totals,
        so it means the same at q = 3 and at q = 2147483629.

        axis="X" swaps the roles of X and Z: the biased part p (1 - 1/bias) goes to the X classes,
        "X*" on one qudit and "X*,I", "I,X*" and "X*,X*" on two, with the weights given above for
        the Z classes, and bias divides the probability outside the X classes. The "ler" memory is
        a Z-basis memory that counts shift (X-type) errors, which the Z classes never cause, so it
        sees an X bias and not a Z bias.

        Each channel is depolarizing (one subgroup mechanism on every coordinate) composed with
        an independent Z-only depolarizing channel (one subgroup mechanism on the Z coordinates),
        so its exact class weights have a split into independent subgroup mechanisms with no
        negative rate (see sdim.dem). The weights are the exact values rounded once to floats,
        and within a few units in the last place of a fully mixing limit the rounded weights can
        lose that split. So each table also goes through sdim.dem's split, the step that
        DetectorErrorModel.from_circuit runs on it, and the call refuses a table that fails
        there. The I and SUM channels of a model this returns therefore compile exactly at every
        q. The shift before M and after RESET is the "flip" channel of circuit_level, which
        from_circuit refuses above its fully mixing value 1 - 1/q, as it does for circuit_level.
        The cost is a few fractions and at most 256 terms of the split per call, whatever q is.

        Args:
            dimension: The prime qudit dimension q.
            p: The probability that an I or SUM channel applies a non-identity Pauli, and of the
                shift before M and after RESET.
            bias: At least 1, or math.inf.
            two_qudit: "independent" for the one-qudit channel on each qudit of a SUM, or "N2"
                for the two-qudit channel.
            axis: "Z" (the default) or "X", the letter whose classes get the biased part.

        Returns:
            The model, named "circuit_biased_<two_qudit>" for axis "Z" and
            "circuit_biased_x_<two_qudit>" for axis "X".

        Raises:
            NoiseModelError: If two_qudit is not "independent" or "N2", if axis is not "Z" or
                "X", if p is not in [0, 1], or
                if bias is not a number of at least 1 (below 1 the Z classes would get less than
                their depolarizing share, which needs a negative Z rate and has no exact split).
                Also when a channel would be fully mixing: when the depolarizing part reaches
                1 - 1/q**2 (one qudit) or 1 - 1/q**4 (two), or the biased part reaches the fully
                mixing value of the Paulis of its axis, which has no split either, or when sdim's
                split refuses the rounded weights, which happens only within rounding of those
                limits.
        """
        if two_qudit not in ("independent", "N2"):
            raise NoiseModelError(f"two_qudit must be 'independent' or 'N2', got {two_qudit!r}")
        if axis not in ("Z", "X"):
            raise NoiseModelError(f"axis must be 'Z' or 'X', got {axis!r}")
        p = _check_probability(p, "biased_circuit_level")
        if (isinstance(bias, bool) or not isinstance(bias, (int, float, np.integer, np.floating))
                or math.isnan(bias) or bias < 1):
            raise NoiseModelError(
                f"biased_circuit_level: bias must be a number of at least 1 (or math.inf), got {bias!r}. "
                f"Below 1 the {axis} classes would get less than their depolarizing share, which needs a "
                f"negative {axis} rate, so the channel has no exact split into independent mechanisms.")
        independent = _biased_class_weights(dimension, p, bias, 1, axis)
        sum_weights = (independent if two_qudit == "independent"
                       else _biased_class_weights(dimension, p, bias, 2, axis))
        one = Channel("pauli", pauli_probs=independent)
        if two_qudit == "independent":
            sum_noise = GateNoise(one, "after", "both")
        else:
            sum_noise = GateNoise(Channel("pauli", None, True, sum_weights), "after")
        return cls(dimension=dimension,
                   gates={"I": GateNoise(one, "after"),
                          "CNOT": sum_noise, "CNOT_INV": sum_noise,
                          "M": GateNoise(Channel("flip", p), "before"),
                          "RESET": GateNoise(Channel("flip", p), "after")},
                   name=f"circuit_biased_{'x_' if axis == 'X' else ''}{two_qudit}",
                   description=f"p={p} on every I, SUM, M and RESET, {axis} bias {bias} (class totals) on "
                               f"I and SUM; SUM noise {two_qudit}")

    # -- generators ------------------------------------------------------------

    @classmethod
    def standard(
        cls,
        dimension: int,
        *,
        p_1q: float,
        p_2q: float,
        p_meas: float,
        p_reset: float,
        p_idle: float,
        p_idle_measurement: float | None = None,
        single_qudit_channel: str = "dep",
        two_qudit_gate_channel: str = "dep",
        two_qudit_channel: bool = True,
        single_qudit_noise_gate_target: str | None = None,
        idle_channel: str = "dep",
        single_qudit_gates: Iterable[str] = ("X", "Z", "H", "P"),
        two_qudit_gates: Iterable[str] = ("CNOT",),
        measurements: Mapping[str, str] | None = None,
        resets: Mapping[str, str] | None = None,
        name: str = "standard",
        description: str = "",
    ) -> NoiseModel:
        """Build a complete model from a handful of probabilities.

        single_qudit_channel / two_qudit_gate_channel / idle_channel: "flip", "phase" or "dep".
        two_qudit_channel: True for a channel on both qudits of each two-qudit gate; False for
            a single-qudit channel on the qudit named by single_qudit_noise_gate_target.
        measurements / resets map gate name -> basis ("Z" or "X"); defaults {"M": "Z"},
            {"RESET": "Z"}. A Z-basis gate gets "flip" noise, an X-basis gate "phase" noise.
        """
        measurements = {"M": "Z"} if measurements is None else dict(measurements)
        resets = {"RESET": "Z"} if resets is None else dict(resets)
        basis_channel = {"Z": "flip", "X": "phase"}
        if not two_qudit_channel and single_qudit_noise_gate_target is None:
            raise NoiseModelError("two_qudit_channel=False needs single_qudit_noise_gate_target "
                                  "('control', 'target' or 'both')")

        def outcome_channel(gate: str, basis: str, p: float) -> Channel:
            if basis not in basis_channel:
                raise NoiseModelError(f"{gate}: basis must be 'Z' or 'X', got {basis!r}")
            return Channel(basis_channel[basis], p)

        gates: dict[str, GateNoise] = {}
        for g in single_qudit_gates:
            gates[g] = GateNoise(Channel(single_qudit_channel, p_1q), "after")
        for g in two_qudit_gates:
            gates[g] = GateNoise(Channel(two_qudit_gate_channel, p_2q, two_qudit_channel), "after",
                                 None if two_qudit_channel else single_qudit_noise_gate_target)
        for g, basis in measurements.items():
            gates[g] = GateNoise(outcome_channel(g, basis, p_meas), "before")
        for g, basis in resets.items():
            gates[g] = GateNoise(outcome_channel(g, basis, p_reset), "after")
        idle = {"default": Channel(idle_channel, p_idle)}
        if p_idle_measurement is not None:
            idle["measurement"] = Channel(idle_channel, p_idle_measurement)
        return cls(dimension=dimension, gates=gates, idle=IdleNoise(idle),
                   name=name, description=description)


if __name__ == "__main__":
    # Validate one or more JSON files:  python noise_model.py model1.json model2.json
    import sys

    status = 0
    for arg in sys.argv[1:]:
        try:
            m = NoiseModel.load(arg)
        except NoiseModelError as e:
            print(f"INVALID  {e}")
            status = 1
        else:
            print(f"OK       {arg}: '{m.name}', dimension={m.dimension}, {len(m.gates)} gates, "
                  f"idle contexts {sorted(m.idle.contexts)}")
    sys.exit(status)
"""
Sampling until accept: repeat an attempt circuit per row until its first accept, with the aborts by stage.

An attempt is one shot of a noisy circuit. Every detector gets a stage, or -1 for a detector that
is not checked. A stage rejects an attempt when one of its detectors is non-zero, that is when the
detector's value differs from its noiseless value mod q. An attempt aborts at the smallest stage
that rejects it, and it is accepted when no stage rejects it. For every requested row,
`sample_until_accept` draws attempts until the row's first accept and returns the number of
attempts and the aborts of each stage. This is xtim's `xtim.attempts` at every prime q.

```python
from sdim.attempts import compile_attempts, sample_until_accept
from sdim.examples import load_example

circuit = load_example("magic_state_verification", dimension=5)
program = compile_attempts(circuit, [0, 1, -1])        # stages of the first two checks, the third not checked
result = sample_until_accept(program, rows=4096, seed=7, min_round="auto")
result.attempts        # int64[rows]: the attempts of each row, aborts + 1
result.aborts          # int64[rows, num_stages]: the aborts of each row by stage
result.drawn, result.calls
```

## The samplers

`compile_attempts` reads a `Circuit`, a `sdim.magic.MagicModel`, a `MagicDetectorErrorModel` or a
`sdim.dem.DetectorErrorModel`. A circuit with a gate that only `sdim.magic` runs (the non-Clifford gates
of `sdim.gatedata.NON_CLIFFORD_GATES`, and `SPP`, `SPP_INV` and Paulis controlled by records, the
Clifford gates of `MAGIC_ONLY_CLIFFORD_GATES` that `sdim.dem` refuses) is read by `sdim.magic.model`
and sampled by `sdim.magic.compile_sampler`. A circuit without one is
read by `DetectorErrorModel.from_circuit` and sampled by its compiled sampler, at every prime q,
q = 2 included. Both samplers are exact, and both refuse a circuit with a detector that is random
without noise (`MagicCircuitError` `NONDETERMINISTIC_DETECTOR`, or the `ValueError` of `sdim.dem`).
xtim accepts such a detector when it is not checked. sdim refuses the circuit.

## The acceptance proof

`compile_attempts` proves P(accept) > 0 from the exact law, or refuses with `AttemptRefusal`
`ATTEMPT_ACCEPT_NOT_PROVABLE`. The proof is section 25 of `sdim/tableau/MAGIC.md`. A fault of a
mechanism is harmless when its shift f is zero on every checked detector and its shift tau is zero
on every axis whose row img has an entry on a checked detector. If every mechanism gives a harmless
fault, every axis with a total T_g != 0 has a row img that is zero on the checked detectors, so by
(6.1) and (6.2) of the note the checked detectors read F, which is zero there. The mechanisms fire independently, so

    P(accept) >= prod_m h_m,

with h_m the probability that mechanism m gives a harmless fault:

- a subgroup mechanism with probability p and r generators: h = 1 - p + p q**-k, where k is the
  rank of its generators restricted to the checked detectors and the axes that see them. The harmless
  coefficients are the kernel of that map, a subgroup of q**(r - k) elements. So h > 0 for every
  p <= 1: a subgroup mechanism adds the zero vector with probability at least q**-r.
- a table mechanism with total probability p: h = 1 - p plus the probabilities of its harmless
  rows. h = 0 only for a table that fires with probability 1 and whose every row is harmful.

Every h_m is computed exactly, as a fraction, from the float probabilities that the sampler
reads. The proof refuses only when some h_m is 0, and it names that mechanism. The program keeps
the bound as `accept_lower_bound` (a float, which can underflow to 0 while the exact bound is
positive) and `log10_accept_lower_bound`. xtim's proof is the bound with h_m the probability that
mechanism m does not fire. Ours is at least that bound.

## The round rule

The rule is xtim's, with the same constants. The pending rows L_0 are all rows, in increasing
order. In round j:

- m_j = min_round (an int), or with min_round="auto", m_j = min(4096, ceil(24 (D_j + 2) / (A_j + 1)))
  in integer arithmetic, where D_j is the number of shots of the stream drawn before round j (shots
  discarded included) and A_j the number of rows that accepted before round j.
- q_j = max(1, ceil(m_j / |L_j|)). The round draws the next |L_j| q_j shots of the stream, and row
  L_j[i] owns the shots c_j + i q_j to c_j + (i + 1) q_j - 1, where c_j = D_j.
- Each row reads its own shots in order up to and including its first accept. Its later shots are
  discarded and count in `drawn` only. A row leaves L at its first accept, and the call ends when
  L is empty. min_round=1 gives drawn == attempts.sum().

The shots a row owns are fixed before they are read, the first accept is a stopping time, and m_j
and L_j depend only on shots already read. So every row reads an iid sequence of attempts cut at
its first accept: its attempt count is geometric with parameter P(accept), its aborts follow the
law of the abort stage given an abort, and the rows are independent.

## The stream

One call opens one stream: the sampler of the program compiled with `seed`, whose shots are drawn
in order. The samplers of `sdim.magic` and `sdim.dem` draw shots in blocks of 256 from a state that
depends on the seed and the block alone, and their calls continue one stream whatever the split
into calls and the number of threads (numba's thread count). A round is drawn in calls of at most
65536 shots, which bounds the memory and changes no value. So the result is a pure function of
(program, seed, rows, min_round). Shot x of the stream of a call is shot x of
`program.compile_sampler(seed).sample(...)`.

Byte contract. Besides the stream of the sampler, the values of a call are fixed by the round rule
above: the "auto" constants 24 and 4096, the formulas for m_j and q_j, the ownership in increasing
row order, the first accept, and the stream of one sampler per call. These are frozen. A change
ships under a new value of `min_round` (for example "auto2") and never retunes "auto". The stream
of the samplers is the one the fingerprints of sdim pin. xtim's stream is a different one, so the
values agree with xtim's in law, not row for row.

## Cost

Compiling costs the model and, per mechanism with r rows, an elimination of r vectors on the
checked detectors and the axes that see them, plus for a T gate model the prefix sums of each row
tau along its chains. A call costs the shots it draws, about rows / P(accept), each at the cost of
the sampler, plus a scan of the checked detectors of each shot in stage order that stops at the
first non-zero one. Nothing depends on q: values are residues below q < 2**31, and the bound
multiplies fractions whose denominators are powers of q and of 2 without a loop over residues.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ._lazy_jit import _kernel
from .circuit import Circuit
from .gatedata import MAGIC_ONLY_CLIFFORD_GATES, NON_CLIFFORD_GATES

# `compile` is public, as xtim.attempts.compile, but not in __all__, so a star import does not shadow the builtin.
__all__ = ["ACCEPT", "AttemptProgram", "AttemptRefusal", "UntilAccept", "compile_attempts", "sample_until_accept"]

#: The stage code of an accepted attempt: no checked detector is non-zero.
ACCEPT = 255

# The gates that only sdim.magic runs: the non-Clifford gates and the Clifford gates that sdim.dem
# refuses (SPP, SPP_INV and Paulis controlled by records).
_MAGIC_GATES = frozenset(NON_CLIFFORD_GATES + MAGIC_ONLY_CLIFFORD_GATES)

_AUTO_K = 24        # "auto": m_j is about 24 / P(accept), from the counts so far ...
_AUTO_CAP = 4096    # ... at most 4096 shots
_DRAW_CHUNK = 1 << 16   # shots per sampler call within a round: bounds the memory, changes no value


class AttemptRefusal(ValueError):
    """
    A request of `sdim.attempts` that is refused, by name.

    The message starts with the name, which is also in `code`:

    - `ATTEMPT_ACCEPT_NOT_PROVABLE`: some mechanism gives a harmless fault with probability 0, so
      the proof of P(accept) > 0 fails. `mechanism` is its index in the model.
    - `ATTEMPT_STAGE_MAP`: the stage map does not fit the circuit.
    - `ATTEMPT_NOT_A_PROGRAM`: `sample_until_accept` was given something else than an
      `AttemptProgram`.
    - `ATTEMPT_SEED`: the seed is None or not a valid seed.
    - `ATTEMPT_ARGUMENT`: rows or min_round is not valid.

    It is a ValueError, so `except ValueError` catches it.

    Args:
        code (str): The name of the refusal.
        message (str): The rest of the message.
        mechanism (int): For `ATTEMPT_ACCEPT_NOT_PROVABLE`, the mechanism. -1 otherwise.
    """

    def __init__(self, code: str, message: str, mechanism: int = -1):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.mechanism = mechanism

    def __reduce__(self):
        return (_rebuild_refusal, (self.code, str(self), self.mechanism))


def _rebuild_refusal(code, message, mechanism):
    e = AttemptRefusal.__new__(AttemptRefusal)
    ValueError.__init__(e, message)
    e.code, e.mechanism = code, mechanism
    return e


@dataclass(frozen=True, eq=False)
class UntilAccept:
    """
    The result of `sample_until_accept`. Read the fields by name: new fields may be added.

    Attributes:
        attempts (np.ndarray): int64[rows], the attempts of each row up to and including its first
            accept. attempts == aborts.sum(axis=1) + 1.
        aborts (np.ndarray): int64[rows, num_stages], the aborts of each row by stage.
        drawn (int): Shots drawn from the stream, the discarded ones included.
        calls (int): Calls to the sampler.
    """

    attempts: np.ndarray
    aborts: np.ndarray
    drawn: int
    calls: int


# ------------------------------------------------------------------------------------------------ the program
class AttemptProgram:
    """
    A compiled attempt circuit with its stage map and its proof that P(accept) > 0.

    Made by `compile_attempts` only. It holds no random state, so one program serves any number of
    calls, also from several threads at once: every call of `sample_until_accept` compiles its own
    sampler.

    Attributes:
        model: The exact model that is sampled: a `sdim.magic.MagicModel` (or
            `MagicDetectorErrorModel`) or a `sdim.dem.DetectorErrorModel`.
        backend (str): "magic" or "dem".
        dimension (int): The qudit dimension q.
        num_detectors (int): Number of detectors.
        stage_of_detector (np.ndarray): int64[num_detectors], read-only. The stage of each detector,
            -1 for a detector that is not checked.
        num_stages (int): The number of stages, the width of `aborts`.
        accept_lower_bound (float): prod_m h_m of the proof, rounded down to a float, so it is never
            above the exact bound. It can underflow to 0.0 although the exact bound is positive.
        log10_accept_lower_bound (float): Its base-10 logarithm, which does not underflow.
        harmless (tuple): h_m of every mechanism, as exact fractions.
    """

    __slots__ = ("model", "backend", "dimension", "num_detectors", "stage_of_detector", "num_stages",
                 "harmless", "accept_lower_bound", "log10_accept_lower_bound", "_order", "_order_stage", "_dtype")

    def __init__(self, *args, **kwargs):
        raise TypeError("AttemptProgram has no public constructor: use sdim.attempts.compile_attempts")

    def __setattr__(self, name, value):
        raise AttributeError(f"an AttemptProgram is read-only (cannot set {name!r})")

    def __reduce__(self):
        raise TypeError("an AttemptProgram cannot be pickled: compile it again")

    def __repr__(self):
        return (f"AttemptProgram(backend={self.backend!r}, dimension={self.dimension}, "
                f"num_detectors={self.num_detectors}, num_stages={self.num_stages}, "
                f"log10_accept_lower_bound={self.log10_accept_lower_bound:.4g})")

    def compile_sampler(self, seed):
        """
        The sampler of one call: the stream that `sample_until_accept` reads for this seed.

        Args:
            seed: The seed, as the samplers of `sdim.magic` and `sdim.dem` take it.

        Returns:
            A `MagicSampler` or a `CompiledDemSampler` with the narrowest dtype that holds q - 1.
        """
        if self.backend == "magic":
            from .magic import MagicSampler
            return MagicSampler(self.model, seed, self._dtype)
        return self.model.compile_sampler(seed, dtype=self._dtype)

    def classify(self, detectors) -> np.ndarray:
        """
        The first rejecting stage of each shot.

        Args:
            detectors: An integer array of shape (shots, num_detectors) of detector values, as
                shifts from the noiseless values (any representative of each residue mod q).

        Returns:
            np.ndarray: uint8[shots], the smallest stage with a non-zero checked detector, or
                `ACCEPT` (255) when there is none.

        Raises:
            ValueError: If the array does not have num_detectors columns.
        """
        det = np.asarray(detectors)
        if det.ndim != 2 or det.shape[1] != self.num_detectors:
            raise ValueError(f"classify takes an array of shape (shots, {self.num_detectors}), not {det.shape}")
        if det.dtype.kind not in "iub":
            raise ValueError(f"classify takes an integer array, not dtype {det.dtype}")
        # Every value is reduced mod q in a dtype that holds it: int64 for signed values, uint64 for
        # unsigned ones. A bool is 0 or 1, which is its residue at every q.
        if det.dtype.kind == "i":
            det = det.astype(np.int64) % np.int64(self.dimension)
        elif det.dtype.kind == "u":
            det = det.astype(np.uint64) % np.uint64(self.dimension)
        return _classify(det, self._order, self._order_stage)

    def report(self) -> dict:
        """The sizes of the program, as `sdim.reports.report` gives them."""
        from .reports import report
        return report(self)


def _classify(det: np.ndarray, order: np.ndarray, order_stage: np.ndarray) -> np.ndarray:
    """uint8[shots]: the stage of the first non-zero detector in `order` (detectors sorted by stage), or ACCEPT."""
    out = np.full(det.shape[0], ACCEPT, dtype=np.uint8)
    if len(order) == 0 or det.shape[0] == 0:
        return out
    _classify_kernel(np.ascontiguousarray(det), order, order_stage, out)
    return out


@_kernel(nogil=True)
def _classify_kernel(det, order, order_stage, out):
    for s in range(det.shape[0]):
        for i in range(len(order)):
            if det[s, order[i]] != 0:
                out[s] = order_stage[i]
                break


def _stage_array(stage_of_detector, n_det: int, num_stages) -> tuple:
    a = np.asarray(stage_of_detector)
    if a.ndim != 1:
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector must be one-dimensional, got shape {a.shape}")
    if a.size and (a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer)):
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector must hold integers, got dtype {a.dtype}")
    # An unsigned stage above 2**63 - 1 would wrap to a negative int64: check the range before the cast.
    if a.size and a.dtype.kind == "u" and int(a.max()) >= ACCEPT:
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"at most 255 stages (stage <= 254), got {int(a.max())}")
    stage = a.astype(np.int64)
    if stage.size != n_det:
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector has {stage.size} entries, the circuit has "
                             f"{n_det} detectors")
    if stage.size and int(stage.min()) < -1:
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"stages must be >= -1, got {int(stage.min())}")
    if stage.size and int(stage.max()) >= ACCEPT:
        raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"at most 255 stages (stage <= 254), got {int(stage.max())}")
    least = int(stage.max()) + 1 if stage.size and int(stage.max()) >= 0 else 0
    if num_stages is None:
        num_stages = least
    else:
        if isinstance(num_stages, (bool, np.bool_)):
            raise AttemptRefusal("ATTEMPT_STAGE_MAP", "num_stages must be an int, got a bool")
        try:
            num_stages = operator.index(num_stages)
        except TypeError:
            raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"num_stages must be an int, got "
                                 f"{type(num_stages).__name__}") from None
        if not least <= num_stages <= ACCEPT:
            raise AttemptRefusal("ATTEMPT_STAGE_MAP", f"num_stages must be in [max stage + 1, 255] = "
                                 f"[{least}, 255], got {num_stages}")
    stage.flags.writeable = False
    return stage, int(num_stages)


# ------------------------------------------------------------------------------------------------ the proof
def _rank(vectors: list, d: int) -> int:
    """Rank over F_q of sparse vectors {coordinate: value}, by elimination with modular inverses."""
    pivots = {}     # pivot coordinate -> reduced row with a 1 there
    rank = 0
    for v in vectors:
        row = {k: x % d for k, x in v.items() if x % d}
        while row:
            k = min(row)
            p = pivots.get(k)
            if p is None:
                inv = pow(row[k], -1, d)
                pivots[k] = {c: x * inv % d for c, x in row.items()}
                rank += 1
                break
            s = row[k]
            for c, x in p.items():
                y = (row.get(c, 0) - s * x) % d
                if y:
                    row[c] = y
                else:
                    row.pop(c, None)
    return rank


def _harmless(p: float, rows: list, table, d: int) -> Fraction:
    """h of one mechanism: rows are the restricted rows (dicts), one per generator or table coordinate."""
    p = Fraction(float(p))
    if table is None:
        k = _rank(rows, d)
        return 1 - p + p / Fraction(d) ** k
    # The exact sum of the rows, not the float total: the float total can round below the sum, and
    # the ratio good / total would then exceed 1.
    total = Fraction(0)
    good = Fraction(0)
    for coefs, pk in zip(table.coefficients.tolist(), table.probabilities.tolist()):
        if pk <= 0:
            continue
        total += Fraction(float(pk))
        acc = {}
        for c, row in zip(coefs, rows):
            if c % d:
                for key, x in row.items():
                    acc[key] = (acc.get(key, 0) + c * x) % d
        if not any(acc.values()):
            good += Fraction(float(pk))
    # The sampler fires the mechanism with probability p and then draws row k with probability p_k / total.
    return min(Fraction(1), 1 - p + (p * good / total if total else 0))


def _source(model, m: int) -> str:
    try:
        return model.source(m)
    except (AttributeError, TypeError, ValueError, IndexError):
        return model.mechanisms[m].source if hasattr(model, "mechanisms") else ""


def _prove(model, backend: str, checked: np.ndarray) -> tuple:
    """(h_m of every mechanism, as Fractions). Refuses ATTEMPT_ACCEPT_NOT_PROVABLE when one is 0."""
    d = int(model.dimension)
    checked_set = set(np.flatnonzero(checked).tolist())
    hs = []
    if backend == "dem":
        for m, mech in enumerate(model.mechanisms):
            rows = [{("d", k): v for k, v in g.items() if k in checked_set} for g in mech.generators]
            hs.append(_harmless(mech.probability, rows, mech.table, d))
            if hs[-1] <= 0:
                _refuse_mechanism(model, m, mech.source)
        return tuple(hs)
    an = model._axes
    # The axes whose row img has an entry on a checked detector: only they move a checked detector.
    img_ptr, img_tgt = np.asarray(an.img_ptr), np.asarray(an.img_target)
    n_axes = len(img_ptr) - 1
    seen = np.zeros(n_axes, dtype=np.int64)
    if len(img_tgt):
        hits = np.isin(img_tgt, np.flatnonzero(checked)).astype(np.int64)
        np.add.at(seen, np.repeat(np.arange(n_axes), np.diff(img_ptr)), hits)
    live = seen > 0
    for m in range(model.num_mechanisms):
        rows = []
        for r in model.rows(m):
            row = {("d", k): v for k, v in model.f(r).items() if k in checked_set}
            if int(model.tau_ptr[r + 1]) > int(model.tau_ptr[r]):
                row.update({("a", g): v for g, v in model.tau(r).items() if live[g]})
            rows.append(row)
        hs.append(_harmless(model.probability[m], rows, model.table(m), d))
        if hs[-1] <= 0:
            _refuse_mechanism(model, m, _source(model, m))
    return tuple(hs)


def _refuse_mechanism(model, m: int, source: str):
    named = f" ({source})" if source else ""
    raise AttemptRefusal("ATTEMPT_ACCEPT_NOT_PROVABLE",
                         f"mechanism {m}{named} fires with probability 1 and every one of its faults changes a "
                         "checked detector or rotates an axis that sees one, so P(accept) > 0 cannot be proven from the "
                         "harmless faults; give its detectors stage -1 or lower its probability", mechanism=m)


def _float_down(x: Fraction) -> float:
    """The largest float that is at most x, so that a rounded lower bound stays a lower bound."""
    f = float(x)
    return math.nextafter(f, -math.inf) if Fraction(f) > x else f


def _log10(x: Fraction) -> float:
    """log10 of a positive fraction whose numerator and denominator may be far beyond the float range."""
    return math.log10(x.numerator) - math.log10(x.denominator)


# ------------------------------------------------------------------------------------------------ compile
def _model_of(source, merge: bool):
    from .dem import DetectorErrorModel
    from .magic import MagicDetectorErrorModel, MagicModel, model
    if isinstance(source, (MagicModel, MagicDetectorErrorModel)):
        return source, "magic"
    if isinstance(source, DetectorErrorModel):
        if source.approximate:
            raise ValueError("an approximate DetectorErrorModel (from to_lines or to_generator_lines) cannot be "
                             "sampled; compile the attempts from the circuit or from the exact model")
        return source, "dem"
    if isinstance(source, Circuit):
        if any(op.name in _MAGIC_GATES for op in source.operations):
            return model(source, merge=merge), "magic"
        return DetectorErrorModel.from_circuit(source, merge=merge), "dem"
    raise TypeError(f"compile_attempts takes a Circuit, a MagicModel, a MagicDetectorErrorModel or a "
                    f"DetectorErrorModel, not {type(source).__name__}")


def compile_attempts(source, stage_of_detector, *, num_stages=None, p_factor: float | None = None,
                     merge: bool = True) -> AttemptProgram:
    """
    Compiles an attempt circuit with its stage map, and proves P(accept) > 0 or refuses by name.

    Args:
        source (Circuit, MagicModel, MagicDetectorErrorModel or DetectorErrorModel): The attempt
            circuit, or its exact model. A circuit with a gate that only `sdim.magic` runs (a
            non-Clifford gate, `SPP`, `SPP_INV` or a Pauli controlled by a record) is read by
            `sdim.magic.model`, any other by `DetectorErrorModel.from_circuit`.
        stage_of_detector: One integer per detector, its stage in [0, num_stages), or -1 for a
            detector that is not checked and never rejects.
        num_stages (int, optional): The number of stages, the width of every `aborts`. Defaults to
            the largest stage plus 1. A larger value gives stages without a detector, whose columns
            are 0. At most 255.
        p_factor (float, optional): For a circuit, multiply every noise probability by this factor
            first (xtim's `p_factor`, by `scale_noise` with p0 = 1). The proof is made at the scaled
            probabilities. Defaults to None, which leaves the circuit as it is.
        merge (bool): For a circuit, whether the model merges mechanisms on one line. The law is the
            same either way. Defaults to True.

    Returns:
        AttemptProgram: The program, with its proof.

    Raises:
        AttemptRefusal: `ATTEMPT_STAGE_MAP` for a stage map that does not fit, and
            `ATTEMPT_ACCEPT_NOT_PROVABLE` when a mechanism gives a harmless fault with probability 0.
        MagicCircuitError: As `sdim.magic.analyze` raises, for a circuit with non-Clifford gates
            that is refused.
        ValueError: As `DetectorErrorModel.from_circuit` raises, for a Clifford circuit with a
            detector that is random without noise.
        TypeError: If `source` is of another type.
    """
    if p_factor is not None:
        if not isinstance(source, Circuit):
            raise TypeError("p_factor scales the noise of a circuit; pass a Circuit, or scale the model yourself")
        from ._magic_tools import scale_noise
        source = scale_noise(source, float(p_factor), 1.0)
    mdl, backend = _model_of(source, merge)
    n_det = (mdl._axes.num_detectors if backend == "magic" else int(mdl.num_detectors))
    stage, n_st = _stage_array(stage_of_detector, n_det, num_stages)
    hs = _prove(mdl, backend, stage >= 0)
    bound = Fraction(1)
    for h in hs:
        bound *= h
    d = int(mdl.dimension)
    order = np.flatnonzero(stage >= 0)
    order = order[np.argsort(stage[order], kind="stable")]
    prog = object.__new__(AttemptProgram)
    from .dem import _sample_dtype
    for name, value in (("model", mdl), ("backend", backend), ("dimension", d), ("num_detectors", n_det),
                        ("stage_of_detector", stage), ("num_stages", n_st), ("harmless", hs),
                        ("accept_lower_bound", _float_down(bound)), ("log10_accept_lower_bound", _log10(bound)),
                        ("_order", order), ("_order_stage", stage[order].astype(np.uint8)),
                        ("_dtype", _sample_dtype("auto", d))):
        object.__setattr__(prog, name, value)
    return prog


#: xtim's spelling, `xtim.attempts.compile`. Left out of `__all__` so that a star import keeps the builtin.
compile = compile_attempts  # noqa: A001


# ------------------------------------------------------------------------------------------------ sample
def _int_or_auto(name: str, v):
    if isinstance(v, str):
        if v == "auto":
            return v
    elif not isinstance(v, (bool, np.bool_)):
        try:
            i = operator.index(v)
        except TypeError:
            i = None
        if i is not None and i >= 1:
            return int(i)
    raise AttemptRefusal("ATTEMPT_ARGUMENT", f"{name} must be an int >= 1 or 'auto', got {v!r}")


def _check_seed(seed):
    if seed is None:
        raise AttemptRefusal("ATTEMPT_SEED", "seed=None is refused: every call opens its stream with an explicit seed")
    if isinstance(seed, (bool, np.bool_)):
        raise AttemptRefusal("ATTEMPT_SEED", "seed must be an int, a sequence of ints or a SeedSequence, not a bool")
    if isinstance(seed, np.random.SeedSequence):
        return seed
    try:
        np.random.SeedSequence(seed)
    except (TypeError, ValueError) as e:
        raise AttemptRefusal("ATTEMPT_SEED", f"seed {seed!r} is not a valid seed: {e}") from None
    return seed


def sample_until_accept(program: AttemptProgram, rows: int, seed, *, min_round=1) -> UntilAccept:
    """
    For every row, the attempts until its first accept, and its aborts by stage.

    The rules (round rule, stream, statistics, byte contract) are in the module docstring.

    Args:
        program (AttemptProgram): From `compile_attempts`.
        rows (int): Number of rows, >= 0. 0 returns empty arrays and draws nothing.
        seed: The seed of the call's stream: an int >= 0, a sequence of ints or a
            np.random.SeedSequence. None is refused.
        min_round: An int >= 1, the least number of shots of a round, or "auto" for
            m_j = min(4096, ceil(24 (D_j + 2) / (A_j + 1))). "auto" starts at 48 shots, so a call
            of very few rows at a high P(accept) draws more than it reads. The law does not change.
            Defaults to 1.

    Returns:
        UntilAccept: attempts, aborts, drawn and calls. The expected number of shots is about
            rows / P(accept), which the program proves positive.

    Raises:
        AttemptRefusal: `ATTEMPT_NOT_A_PROGRAM`, `ATTEMPT_SEED` or `ATTEMPT_ARGUMENT`.
    """
    if type(program) is not AttemptProgram:
        raise AttemptRefusal("ATTEMPT_NOT_A_PROGRAM", f"expected an AttemptProgram from "
                             f"sdim.attempts.compile_attempts, got {type(program).__name__}")
    seed = _check_seed(seed)
    if isinstance(rows, (bool, np.bool_)):
        raise AttemptRefusal("ATTEMPT_ARGUMENT", "rows must be an int >= 0, got a bool")
    try:
        rows = operator.index(rows)
    except TypeError:
        raise AttemptRefusal("ATTEMPT_ARGUMENT", f"rows must be an int >= 0, got {type(rows).__name__}") from None
    if rows < 0:
        raise AttemptRefusal("ATTEMPT_ARGUMENT", f"rows must be >= 0, got {rows}")
    min_round = _int_or_auto("min_round", min_round)
    n_st = program.num_stages
    if rows == 0:
        return UntilAccept(np.zeros(0, np.int64), np.zeros((0, n_st), np.int64), 0, 0)
    sampler = program.compile_sampler(seed)
    return _run(program, sampler, rows, min_round, n_st)


def _run(program, sampler, rows: int, min_round, n_st: int) -> UntilAccept:
    attempts = np.zeros(rows, np.int64)
    aborts = np.zeros((rows, n_st), np.int64)
    pend = np.arange(rows, dtype=np.int64)
    drawn = 0           # D_j: shots of the stream drawn so far
    accepted = 0        # A_j: rows that accepted so far
    calls = 0
    auto = isinstance(min_round, str)
    order, order_stage = program._order, program._order_stage
    while pend.size:
        L = int(pend.size)
        m = min(_AUTO_CAP, -(-_AUTO_K * (drawn + 2) // (accepted + 1))) if auto else int(min_round)
        q = max(1, -(-m // L))
        n = L * q
        st = np.empty(n, dtype=np.uint8)
        pos = 0
        while pos < n:
            k = min(_DRAW_CHUNK, n - pos)
            det, _ = sampler.sample(k)
            calls += 1
            st[pos:pos + k] = _classify(det, order, order_stage)
            pos += k
        st = st.reshape(L, q)
        acc = st == ACCEPT
        hit = acc.any(axis=1)
        k = np.where(hit, acc.argmax(axis=1) + 1, q)      # shots each row reads this round
        attempts[pend] += k
        if n_st:
            ab = (np.arange(q)[None, :] < k[:, None]) & ~acc
            r, c = np.nonzero(ab)
            aborts[pend] += np.bincount(r * n_st + st[r, c].astype(np.int64),
                                        minlength=L * n_st).reshape(L, n_st)
        drawn += n
        accepted += int(hit.sum())
        pend = pend[~hit]
    return UntilAccept(attempts, aborts, drawn, calls)

"""
ler.py -- the "ler" experiment: logical error rate of a Z-basis or X-basis memory of a CSS code.

    from shepherd.experiment import Experiment
    from shepherd.noise_model import NoiseModel, _gc_paused
    exp = Experiment.create("ler", 3, rounds="d")
    noiseless = exp.build(code)
    noisy = NoiseModel.phenomenological(3, 0.01).apply(noiseless)

What is measured (default behavior)
------------------------------------
The logical error rate of a Z-basis memory: all k logical qudits start in |0-bar>, and a shot
fails if the decoder's predicted shift of *any* of the k Z logicals is wrong. Only logical shift
(X-type) errors are counted. Logical phase errors are counted by the X-basis memory (basis="X",
see "The X-basis memory" below). For k > 1 this is a per-shot "any logical wrong" rate, which tends
to 1 - 1/q**k at high p; a per-logical-qudit rate is about 1 - (1 - LER)**(1/k).

No encoding circuit: |0...0> stands in for |0-bar>
--------------------------------------------------
The data starts in the product state |0...0> (sdim's default) and is never encoded. This is
exact for this experiment, not an approximation:

    |0-bar>  is proportional to  sum over s in rowspace(H_X) of |s>,

the projection of |0...0> onto the +1 eigenspace of the X stabilizers. Every branch |s> has the
same Z-check values (H_Z s = 0, as H_X H_Z^T = 0) and the same Z-logical values (L_Z s = 0, as Z
logicals commute with X checks). A shift error moves every branch by the same vector, and phase
errors (including those a SUM copies from target to control) do not change Z-basis outcomes.
Since the circuit measures only Z checks and reads out in the Z basis, every outcome has the
same distribution from |0...0> as from |0-bar>. The projection would matter only if X checks
were measured: in a circuit that measures both, the first round of X-check outcomes is random
(that measurement performs the projection) and X detectors start in round 2.

This is the standard memory-experiment convention: prepare a product state in the memory basis,
measure, and read out transversally in the same basis. Examples: Fowler et al., PRA 86, 032324
(2012), arXiv:1208.0928 (logical initialization by product-state preparation plus stabilizer
measurement); stim's generated "surface_code:rotated_memory_z" circuits (Gidney, Quantum 5, 497
(2021)); Google Quantum AI's surface-code memory experiments (Nature 614, 676 (2023); Nature 638,
920 (2025)), which prepare product states and report X- and Z-basis memories separately. Counting
one error type for a CSS code, with the other handled the same way, goes back to Dennis, Kitaev,
Landahl and Preskill, J. Math. Phys. 43, 4452 (2002), arXiv:quant-ph/0110143.

The circuit (noiseless; noise comes from a NoiseModel)
------------------------------------------------------
Data qudits start in |0...0>, so every Z check and every Z logical is deterministic.

* rounds = 0: I on every data qudit (where the data waits), then a transversal Z measurement.
  Detectors are the rows of H_Z evaluated on the outcomes.
* rounds >= 1, each round: I on every data qudit; every Z check measured into a fresh ancilla
  with SUM gates (data control, ancilla target; coefficient_layout, below, sets how a
  coefficient becomes gates); M and RESET on the ancillas. Round 0 detectors are the outcomes,
  later ones the change since the previous round. A final transversal data measurement closes every
  check against its last outcome.
* Observables are the rows of L_Z (`CSSCode.logical_matrices`) on the final data outcomes.

Check coefficients (coefficient_layout)
---------------------------------------
Let s be the representative of a check coefficient c in (-q/2, q/2].

* "repeat" (the default): |s| SUM gates for s > 0 and |s| SUM_INV gates for s < 0. A coefficient
  far from 0 mod q costs O(q) gates, so the build refuses a code with a coefficient whose |s|
  exceeds MAX_REPEAT_GATES (256) and names "multiply". Every q below 512 is below that limit.
* "multiply": one SUM for s = 1 and one SUM_INV for s = -1, as in "repeat". Any other
  coefficient becomes MUL by c on the data qudit, one SUM, and MUL by c^-1 on the data qudit.
  MUL a maps |j> to |a j mod q>, so the SUM adds c j to the ancilla and the second MUL restores
  the data. The gate count does not depend on q.

The two layouts give the same circuit for a code whose coefficients are all 1 and -1, which is
every built-in family (surface, repetition, LaCross). For other codes they are different circuits
under circuit-level noise. The multiply layout has one two-qudit gate per coefficient where the
repeat layout has |s|. Its MUL gates are charged as single-qudit Cliffords:
LogicalErrorRate.noise_model, which Study.points calls, gives MUL the rule of
NoiseModel.mul_rule. That is the model's own "MUL" entry, else the first of H, P, X and Z it
lists, else I in a model with a noisy two-qudit gate (circuit_level: depolarizing p after each
MUL). Models with perfect gates (code_capacity, phenomenological) leave MUL noiseless. The
charged model has its own fingerprint, so "multiply" tasks get their own ids, and "repeat" uses
the model unchanged. A caller that applies a model by hand calls exp.noise_model(model) first.

TICKs separate the phases of a round (wait, SUMs, measure), so a model with idle noise sees
them as layers; the SUMs of a round share one layer, which is not a hardware schedule.

Only the Z checks are measured (only the X checks with basis="X"). With code-capacity or
phenomenological noise nothing is lost: X checks would add no noise to the data. With
circuit-level noise it leaves out the X-check circuits' noise on the data, so circuit-level
results from this experiment are for noise in the Z-syndrome circuit only (the X-syndrome
circuit only with basis="X").

The X-basis memory
------------------
basis="X" builds the same experiment for phase (Z-type) errors. All k logical qudits start in
|+-bar>, and a shot fails if the predicted value of any X logical is wrong.

* The data starts in |0...0> and gets H on every qudit, which gives |+...+>, the X-basis product
  state. H maps |j> to the sum over k of w**(j k) |k>, with w = exp(2 pi i / q), so H X H^-1 = Z
  and H |0> is the +1 eigenstate of every X. |+...+> stands in for |+-bar> by the argument
  above with X and Z exchanged.
* Each round measures every X check (a row h of H_X) into a fresh ancilla: H on the ancilla
  (in the SUM layer, before the SUMs), SUM gates from the ancilla (control) to the data
  (target) by the coefficients of h, H_INV on the ancilla, then M and RESET. If the data is an
  eigenstate of X^h with eigenvalue w**s, the SUMs leave the ancilla in H |s>, so M reads s.
* The final readout is H then M on every data qudit, which measures X: outcome j for the X
  eigenvalue w**j. The detectors and observables are those of the Z-basis memory with H_X in
  place of H_Z and the X logicals in place of the Z logicals.
* The observables are the rows of `CSSCode.logical_x_rref()`, a basis of the X logicals that
  spans the same classes as L_X. A shot fails for one basis exactly when it fails for the
  other, as they differ by an invertible k x k matrix. This basis needs no dense inverse.
* Under "multiply" a coefficient c other than 1 and -1 is MUL c^-1 on the data qudit, one SUM
  from the ancilla, and MUL c on the data qudit, so the data gains c times the ancilla value.

The X memory of a code is the Hadamard conjugate of the Z memory of the code with H_X and H_Z
exchanged: the same gates up to H, the MUL gates on the same qudits, the same TICK layers and
so the same idle qudits, and outcome flips before M and after RESET that flip the same
outcomes. With a model whose channels the Hadamard maps to those of the conjugate model
(depolarizing to depolarizing, the Z classes of a "pauli" channel to the X classes) the two
circuits give the same detector error model, provided the model leaves H and H_INV noiseless
(every built-in model but standard) or charges them alike (LogicalErrorRate.noise_model gives
H_INV the rule of H when a model lists only H). A shift on I, the only data noise of
code_capacity and phenomenological, does nothing to the X memory, so LogicalErrorRate.noise_model
refuses a "flip" channel on I in the X basis. z_memory_circuit with basis="X" puts a phase on I
instead.

Noise models (NoiseModel.code_capacity / phenomenological / circuit_level) give:
* code capacity: rounds = 0 and shift noise on I.
* phenomenological: shift noise on I once per round, outcome flips on every M. The final data
  measurement is noisy too, which is one more round of data noise.
* circuit-level: depolarizing on I and after each SUM, flips on M and RESET.
"""

from __future__ import annotations

from typing import Iterable, NamedTuple

import numpy as np
from sdim import Circuit

from shepherd.codes.css import CSSCode
from shepherd.experiment import Experiment
from shepherd.noise_model import Channel, GateNoise, NoiseModel, _gc_paused


def _signed(c: int, q: int) -> int:
    """The representative of c mod q in (-q/2, q/2]."""
    c %= q
    return c - q if c > q // 2 else c


def _expr(terms: Iterable[tuple[int, int]], q: int, num_meas: int) -> str:
    """'c*rec[-k] + ...' for (coefficient, absolute measurement index) terms."""
    parts = [f"{c % q}*rec[{idx - num_meas}]" for c, idx in terms if c % q]
    if not parts:
        raise ValueError("empty detector or observable expression")
    return " + ".join(parts)


class _Layer(NamedTuple):
    """
    The gates of one SUM layer.

    groups: (gate name, controls, targets, params) for each `Circuit.add_gates` call, in call order.
    order: None when the calls already append the gates in layer order. Otherwise order[k] is the
        index, among the gates the calls append, of the gate at position k of the layer.
    """
    groups: list
    order: list | None


def _repeat_layer(hz, q: int, n: int, basis: str = "Z") -> _Layer:
    """
    The SUM layer of the "repeat" layout, check by check and qudit by qudit: |s| gates for a
    coefficient with signed representative s, SUM for s > 0 and SUM_INV for s < 0. The gates of
    each kind are added in one call and then put in this order.

    Args:
        hz: The sparse checks of the round (H_Z for basis "Z", H_X for basis "X").
        q: The dimension.
        n: The number of data qudits. Check i is measured into qudit n + i.
        basis: "Z" puts the data qudit on the control and the ancilla on the target, so the
            ancilla gains s times the data value. "X" puts the ancilla on the control and the data
            qudit on the target, so the data gains s times the ancilla value.

    Returns:
        The layer.

    Raises:
        ValueError: If a coefficient has |s| > MAX_REPEAT_GATES. The check runs on the nnz entries,
            before the arrays of length sum |s| are made.
    """
    signed = np.where(hz.vals > q // 2, hz.vals - q, hz.vals)
    reps = np.abs(signed)
    if reps.size and int(reps.max()) > MAX_REPEAT_GATES:
        k = int(np.argmax(reps))
        raise ValueError(
            f"check coefficient {int(hz.vals[k])} mod {q} (row {int(hz.row_indices()[k])}, "
            f"column {int(hz.cols[k])}) needs {int(reps[k])} SUM or SUM_INV gates in the repeat layout, "
            f"more than the limit of {MAX_REPEAT_GATES}; use coefficient_layout=\"multiply\", "
            f"which needs one SUM and two MUL gates per coefficient")
    inverse = np.repeat(signed < 0, reps)
    controls = np.repeat(hz.cols, reps)
    targets = np.repeat(hz.row_indices() + n, reps)
    if basis == "X":
        controls, targets = targets, controls
    plain = ~inverse
    num_plain = int(plain.sum())
    groups = []
    if num_plain:
        groups.append(("CNOT", controls[plain], targets[plain], {}))
    if num_plain < inverse.size:
        groups.append(("CNOT_INV", controls[inverse], targets[inverse], {}))
    order = None
    if 0 < num_plain < inverse.size:
        order = np.where(inverse, num_plain + np.cumsum(inverse) - 1,
                         np.cumsum(plain) - 1).tolist()
    return _Layer(groups, order)


def _multiply_layer(hz, q: int, n: int, basis: str = "Z") -> _Layer:
    """
    The SUM layer of the "multiply" layout, check by check and qudit by qudit. A coefficient with
    signed representative 1 is one SUM and -1 one SUM_INV. Any other coefficient c is MUL c on the
    data qudit, one SUM onto the ancilla, and MUL c^-1 on the data qudit, so the ancilla gains
    c times the data value and the data is unchanged.

    With basis "X" the SUM runs from the ancilla (control) to the data qudit (target), and a
    coefficient c other than 1 and -1 is MUL c^-1 on the data qudit, the SUM, and MUL c on the
    data qudit, so the data gains c times the ancilla value. The MUL gates stay on the data
    qudit in both bases, so the X layer of a code is the Hadamard conjugate of the Z layer of
    the code with H_X and H_Z exchanged, gate for gate.

    The gates of each kind, and the MUL gates of each scalar, are added in one call and then put
    in layer order. The cost is O(nnz log nnz) plus one modular inverse per distinct coefficient.

    Args:
        hz: The sparse checks of the round (H_Z for basis "Z", H_X for basis "X").
        q: The dimension.
        n: The number of data qudits. Check i is measured into qudit n + i.
        basis: "Z" or "X", as above.

    Returns:
        The layer.
    """
    vals = hz.vals.astype(np.int64)
    cols = hz.cols.astype(np.int64)
    rows = hz.row_indices().astype(np.int64) + n
    nnz = vals.size
    plus = vals == 1
    minus = (vals == q - 1) & ~plus                  # at q = 2, 1 = -1 and counts as plus
    special = ~(plus | minus)
    length = np.where(special, 3, 1)
    offset = np.cumsum(length) - length
    total = int(length.sum())

    # Per position of the layer: the group key, the control (or MUL qudit) and the target.
    # Keys 0 and 1 are SUM and SUM_INV, key 2 + g is MUL by the g-th distinct scalar.
    key = np.empty(total, dtype=np.int64)
    control = np.empty(total, dtype=np.int64)
    target = np.full(total, -1, dtype=np.int64)
    sum_control, sum_target = (cols, rows) if basis == "Z" else (rows, cols)
    key[offset] = np.where(minus, 1, 0)
    control[offset] = sum_control
    target[offset] = sum_target

    scalars = np.empty(0, dtype=np.int64)
    if special.any():
        sv = vals[special]
        distinct, where = np.unique(sv, return_inverse=True)
        inverses = np.array([pow(int(v), -1, q) for v in distinct.tolist()], dtype=np.int64)
        scalars, back = np.unique(np.concatenate([distinct, inverses]), return_inverse=True)
        fwd_key = 2 + back[:distinct.size][where]
        inv_key = 2 + back[distinct.size:][where]
        if basis == "X":
            fwd_key, inv_key = inv_key, fwd_key
        so, sc = offset[special], cols[special]
        key[so], control[so] = fwd_key, sc
        key[so + 1], control[so + 1], target[so + 1] = 0, sum_control[special], sum_target[special]
        key[so + 2], control[so + 2] = inv_key, sc

    perm = np.argsort(key, kind="stable")            # layer positions in the order of the calls
    sorted_keys = key[perm]
    bounds = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate([[0], bounds]).tolist()
    stops = np.concatenate([bounds, [total]]).tolist()
    groups = []
    for a, b in zip(starts, stops):
        k = int(sorted_keys[a])
        idx = perm[a:b]
        if k == 0:
            groups.append(("CNOT", control[idx], target[idx], {}))
        elif k == 1:
            groups.append(("CNOT_INV", control[idx], target[idx], {}))
        else:
            groups.append(("MUL", control[idx], None, {"a": int(scalars[k - 2])}))
    order = None
    if total and np.any(perm != np.arange(total)):
        src = np.empty(total, dtype=np.int64)
        src[perm] = np.arange(total)
        order = src.tolist()
    return _Layer(groups, order)


# The largest number of SUM or SUM_INV gates the "repeat" layout emits for one check coefficient.
# It is |s| for a coefficient with representative s in (-q/2, q/2], so every q below 512 builds.
MAX_REPEAT_GATES = 256

COEFFICIENT_LAYOUTS = ("repeat", "multiply")

BASES = ("Z", "X")


class LogicalErrorRate(Experiment, name="ler"):
    """
    Z-basis or X-basis memory of a CSS code.

    Args:
        dimension: Prime q.
        rounds: Number of syndrome rounds, or "d" for the code's distance (0 means code capacity:
            no syndrome rounds, only the final transversal measurement).
        basis: "Z" (the default) for a memory of |0-bar> that measures the Z checks and counts
            shift (X-type) errors, or "X" for a memory of |+-bar> that measures the X checks and
            counts phase (Z-type) errors (see "The X-basis memory" in the module docstring).
        coefficient_layout: How a check coefficient becomes gates (see "Check coefficients" in
            the module docstring). "repeat", the default, emits |s| SUM or SUM_INV gates for a
            coefficient with representative s in (-q/2, q/2]. "multiply" emits one SUM between
            a MUL by the coefficient and a MUL by its inverse, so the gate count does not depend
            on q. The two give the same circuit when every coefficient is 1 or -1. Under
            "multiply", `noise_model` charges each MUL as a single-qudit Clifford.

    Raises:
        ValueError: If basis is not "Z" or "X", rounds is not a non-negative integer or "d", or
            coefficient_layout is not "repeat" or "multiply".
    """

    def __init__(self, dimension: int, *, rounds: int | str = 0, basis: str = "Z",
                 coefficient_layout: str = "repeat"):
        if basis not in BASES:
            raise ValueError(f"basis must be 'Z' or 'X', got {basis!r}")
        if rounds != "d" and (not isinstance(rounds, int) or rounds < 0):
            raise ValueError(f"rounds must be a non-negative integer or 'd', got {rounds!r}")
        if coefficient_layout not in COEFFICIENT_LAYOUTS:
            raise ValueError(f"coefficient_layout must be 'repeat' or 'multiply', "
                             f"got {coefficient_layout!r}")
        self.dimension = dimension
        self.rounds = rounds
        self.basis = basis
        self.coefficient_layout = coefficient_layout

    def rounds_for(self, code: CSSCode) -> int:
        if self.rounds == "d":
            if not np.isfinite(code.distance):
                raise ValueError(f"{code.label} has no finite distance; give rounds explicitly")
            return int(code.distance)
        return int(self.rounds)

    def _check(self, code: CSSCode) -> None:
        if not isinstance(code, CSSCode):
            raise TypeError(f"the ler experiment needs a CSSCode, got {type(code).__name__}")
        if code.dimension != self.dimension:
            raise ValueError(f"experiment is for q = {self.dimension}, code has q = {code.dimension}")

    def build(self, code: CSSCode) -> Circuit:
        """
        The noiseless memory circuit of `code` (see the module docstring for its layout).

        The checks are read in sparse form and the gates of a round are added in bulk, so the time
        and memory are linear in the number of operations of the circuit. With the "multiply"
        layout that is O(rounds * nnz + n + m) operations for m measured checks (H_Z for basis
        "Z", H_X for basis "X") with nnz non-zero entries,
        plus one modular inverse per distinct coefficient, and nothing that grows with q. With
        "repeat" the nnz term is the sum of |s| over the entries, at most MAX_REPEAT_GATES * nnz.

        The cyclic garbage collector is switched off while the circuit is built, because the
        build allocates millions of objects and no reference cycle. The switch is process-wide.
        On return the collector is enabled again if it was enabled at the call, so a
        `gc.disable()` issued by another thread during the call is undone.

        Args:
            code: The CSS code, over the dimension of this experiment.

        Returns:
            The circuit. Its operations equal, one for one, those of adding each gate with
            `Circuit.add_gate`.

        Raises:
            TypeError: If `code` is not a CSSCode.
            ValueError: If the code is over another dimension, has no finite distance while
                rounds is "d", or has a check or a logical operator that is zero. With the
                "repeat" layout and at least one round, also if a coefficient needs more than
                MAX_REPEAT_GATES gates. That check runs before any gate array is allocated.
        """
        self._check(code)
        with _gc_paused():
            return self._build(code)

    def _build(self, code: CSSCode) -> Circuit:
        """The body of `build`, which has checked the code."""
        q, n = code.dimension, code.n
        x_basis = self.basis == "X"
        if x_basis:
            hz = code.H_X_sparse             # the checks measured, X checks in this basis
            lz = code.logical_x_rref()       # the observables, a basis of the X logicals
        else:
            hz = code.H_Z_sparse
            lz = code.logical_z_matrix()     # L_X is not needed here
        m = hz.shape[0]
        rounds = self.rounds_for(code)
        data = list(range(n))
        anc = list(range(n, n + m))
        c = Circuit(n + (m if rounds else 0), q)
        ops = c.operations
        num_meas = 0
        prev: list[int] | None = None       # absolute index of each check's last ancilla outcome

        if rounds:
            layer = (_repeat_layer(hz, q, n, self.basis) if self.coefficient_layout == "repeat"
                     else _multiply_layer(hz, q, n, self.basis))
        if x_basis:
            c.add_gates("H", data)          # |0> -> |+> on every data qudit

        for _ in range(rounds):
            c.add_gates("I", data)
            c.add_gate("TICK")
            if x_basis and m:
                c.add_gates("H", anc)       # ancillas to |+>, in the SUM layer
            start = len(ops)
            for name, controls, targets, params in layer.groups:
                c.add_gates(name, controls, targets, **params)
            if layer.order is not None:
                block = ops[start:]
                ops[start:] = [block[k] for k in layer.order]
            c.add_gate("TICK")
            if x_basis and m:
                c.add_gates("H_INV", anc)   # the X-check value back to the Z basis
            c.add_gates("M", anc)
            cur = list(range(num_meas, num_meas + m))
            num_meas += m
            c.add_gates("RESET", anc)
            for i in range(m):
                terms = [(1, cur[i])] if prev is None else [(1, cur[i]), (q - 1, prev[i])]
                c.add_gate("DETECTOR", expr=_expr(terms, q, num_meas))
            c.add_gate("TICK")
            prev = cur

        if rounds == 0:
            c.add_gates("I", data)
            c.add_gate("TICK")
        if x_basis:
            c.add_gates("H", data)          # H then M measures X: outcome j for eigenvalue w**j
        c.add_gates("M", data)
        first = num_meas
        num_meas += n
        for i, (cols, vals) in enumerate(hz.rows()):
            terms = [(v, first + j) for j, v in zip(cols, vals)]
            if prev is not None:
                terms.append((q - 1, prev[i]))
            c.add_gate("DETECTOR", expr=_expr(terms, q, num_meas))
        for row in lz:
            terms = [(int(row[j]), first + int(j)) for j in np.nonzero(row)[0]]
            c.add_gate("LOGICAL_OBSERVABLE", expr=_expr(terms, q, num_meas))
        return c

    def noise_model(self, model: NoiseModel) -> NoiseModel:
        """
        The model that `Study.points` applies to the circuit of this experiment.

        For "repeat" in the Z basis this is `model` itself. For "multiply" it is
        `model.with_mul_noise()`: each MUL gets the rule of NoiseModel.mul_rule, the model's own
        single-qudit Clifford noise. In the X basis, a model that lists H and not H_INV also
        gives H_INV the rule of H, so the H_INV before each ancilla M is charged like the H that
        prepared the ancilla. Such a copy has its own fingerprint, so only X-memory tasks change
        their ids. A model that lists neither, as every built-in model but `standard` does,
        is returned as it is.

        Args:
            model: The noise model, over the dimension of this experiment.

        Returns:
            The model to apply.

        Raises:
            ValueError: In the X basis, if the model's "I" entry is a "flip" channel, as in
                NoiseModel.code_capacity and NoiseModel.phenomenological. A shift on the waiting
                data commutes with every X check and X logical, so the X memory would not see
                the data noise and would report a logical error rate of 0 (code capacity) or one
                of readout flips only (phenomenological).
        """
        if self.basis == "X":
            idle = model.gate("I")
            if idle is not None and idle.channel.kind == "flip":
                raise ValueError(
                    f"the X-basis memory cannot see the shift ('flip') noise that model "
                    f"{model.name!r} puts on I: a shift commutes with every X check and X logical, "
                    f"so the data would be noiseless. Use a 'phase' channel on I, for example "
                    f"z_memory_circuit(code, p=..., basis=\"X\"), or a model with depolarizing "
                    f"or biased noise on I such as NoiseModel.circuit_level")
            if "H" in model.gates and "H_INV" not in model.gates:
                model = NoiseModel(model.dimension, {**model.gates, "H_INV": model.gates["H"]},
                                   model.idle, model.name, model.description)
        if self.coefficient_layout == "multiply":
            return model.with_mul_noise()
        return model

    def metadata(self, code: CSSCode) -> dict:
        """
        What this experiment adds to a task's json_metadata.

        The coefficient layout is recorded only when it is "multiply", so the metadata, and the
        ids of tasks built with the default layout, are those of earlier versions. The basis is
        recorded as before: "Z" for the default, which keeps those ids, and "X" for the X-basis
        memory, which gives its tasks their own ids.

        Args:
            code: The CSS code.

        Returns:
            The experiment name, the number of rounds, the basis, and "coefficient_layout" when
            it is not "repeat".
        """
        out = {**super().metadata(code), "rounds": self.rounds_for(code), "basis": self.basis}
        if self.coefficient_layout != "repeat":
            out["coefficient_layout"] = self.coefficient_layout
        return out

    def expected_observables(self, code: CSSCode) -> np.ndarray:
        return np.zeros(code.k, dtype=np.int64)


def z_memory_circuit(code: CSSCode, *, p: float, rounds: int = 0,
                     p_meas: float | None = None, coefficient_layout: str = "repeat",
                     basis: str = "Z") -> Circuit:
    """
    Shortcut for the two simplest models: code capacity (rounds = 0) or phenomenological
    (rounds >= 1, measurement flips p_meas, default p), applied to the ler circuit.

    NoiseModel.code_capacity and NoiseModel.phenomenological put shift noise on I, which an
    X-basis memory does not see. With basis "X" the noise on I is a phase ("phase" channel,
    probability p) instead, the Hadamard conjugate of the shift, so the X memory of a code gets
    the noise that the Z memory of the code with H_X and H_Z exchanged gets. The outcome flips
    before M are the same in both bases, because the X-basis circuit maps each X value to the Z
    basis before its M.

    Args:
        code: The CSS code.
        p: The probability of the noise on I.
        rounds: The number of syndrome rounds. 0 gives code capacity noise.
        p_meas: The probability of an outcome flip before each M (phenomenological only),
            default p.
        coefficient_layout: Passed to LogicalErrorRate.
        basis: "Z" (the default) or "X", passed to LogicalErrorRate.

    Returns:
        The noisy circuit.

    Raises:
        ValueError: Where LogicalErrorRate and LogicalErrorRate.build raise it, for example for
            a basis other than "Z" and "X".
    """
    q = code.dimension
    model = (NoiseModel.code_capacity(q, p) if rounds == 0
             else NoiseModel.phenomenological(q, p, p_meas))
    exp = LogicalErrorRate(q, rounds=rounds, coefficient_layout=coefficient_layout, basis=basis)
    if basis == "X":
        phase = GateNoise(Channel("phase", p), "after")
        model = NoiseModel(q, {**model.gates, "I": phase}, model.idle, f"{model.name}_phase",
                           model.description.replace("shift noise", "phase noise"))
    return exp.noise_model(model).apply(exp.build(code))

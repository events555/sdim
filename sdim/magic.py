"""
Analysis of qudit Clifford+T circuits: the extended detector error model for odd prime d.

`analyze` takes a circuit with `T` and `T_INV` gates next to the Clifford gates, measurements,
resets, detectors and observables of sdim, and builds the sparse model of
`sdim/tableau/MAGIC.md`. `model` does the same for a noisy circuit and adds the fault table and
the mechanisms of its noise gates. The note has the theory, the proofs and the numerical
checks. This module is its implementation, and it uses the note's names.

## The accepted class

A circuit is accepted when both of the following hold:

1. The T gates commute. The axis of a `T` or `T_INV` gate is the Z of its qudit pushed forward
   through the later Clifford gates. Every pair of axes must commute. The test is pairwise on the
   gates as written, so `T; H; T; T_INV` on one qudit is refused although the last two gates
   cancel.
2. Every detector and observable is deterministic without noise. The test is on the real
   circuit, T gates included (conditions (D1) and (D2) of section 7 of the note). The test of
   `sdim.dem` on the circuit without its T gates is not the right one: an accepted circuit can
   fail it.

Anything else is refused with a `MagicCircuitError`, a `ValueError` whose message starts with
its name: `UNSUPPORTED_DIMENSION`, `NONCOMMUTING_T_GATES` or `NONDETERMINISTIC_DETECTOR`.

A circuit with no T gate is accepted exactly when `sdim.dem` accepts it.

## Example

```python
from sdim import Circuit
from sdim.magic import analyze

circuit = Circuit(2, 3)
circuit.add_gate("H", [0, 1])
circuit.add_gate("T", 0)
circuit.add_gate("T_INV", 0)
circuit.add_gate("CNOT", 1, 0)
circuit.add_gate("T", 0)
circuit.add_gate("M_X", 1)
circuit.add_gate("T_INV", 0)
circuit.add_gate("M_X", 0)
circuit.add_gate("DETECTOR", expr="rec[0]")
circuit.add_gate("DETECTOR", expr="rec[1]")

analysis = analyze(circuit)
print(analysis.num_axes, analysis.reference.tolist())   # 4 [0, 0]
print(analysis.img(0), analysis.kappa(0))               # {0: 2, 1: 1} and one gauge entry
```

## How it works

Everything comes from one backward sweep over the circuit, the sweep of `sdim.dem` with three
additions. For each qudit the sweep keeps two sparse maps: the responses of every detector and
observable to a unit X fault and to a unit Z fault on that qudit at the current point. A gate
updates only the maps of its qudits.

1. Each T gate is a virtual measurement of Z on its qudit. Its axis is one more target of the
   maps, so the response of an axis to a fault (the shift `tau` of the note) comes out of the
   same maps as the response of a detector.
2. A measurement does not clear the map of the faults that it cannot see. What that map holds
   at a measurement, at a `RESET` and at the start of the circuit is written down as a gauge
   column: the sensitivity of every detector and axis to the randomness of that event.
3. Two phases per target follow the `P` gates and the Pauli gates: `b` for an axis and `c` for a
   detector.

After the sweep the gauge columns are restricted to a column basis (section 5.5 of the note),
and the determinism test runs on the compressed rows.

## The model of a noisy circuit

`model(circuit)` returns a `MagicModel`: the analysis, the fault table and the mechanisms. The
same sweep reads, for an X and a Z fault right after every noise gate, the shift f of the
detectors and observables and the shift tau of the axes of the later T gates. The noise gates
are read by the parser of `sdim.dem`, so every channel of `N1` and `N2` is supported, and a
circuit without T gates gives the mechanisms of `DetectorErrorModel.from_circuit`.

```python
from sdim.magic import model

circuit = Circuit(2, 3)
circuit.add_gate("H", [0, 1])
circuit.add_gate("T", 0)
circuit.add_gate("N1", 0, prob=0.01)                    # X and Z faults between the two T gates
circuit.add_gate("T_INV", 0)
circuit.add_gate("CNOT", 1, 0)
circuit.add_gate("T", 0)
circuit.add_gate("M_X", 1)
circuit.add_gate("T_INV", 0)
circuit.add_gate("M_X", 0)
circuit.add_gate("DETECTOR", expr="rec[0]")
circuit.add_gate("DETECTOR", expr="rec[1]")

m = model(circuit)
x, z = m.rows(0)                                        # the two generators of the one mechanism
print(m.f(x), m.tau(x))                                 # {} {1: 1, 2: 1, 3: 1}: X rotates three axes
print(m.f(z), m.tau(z))                                 # {0: 2, 1: 1} {}: Z is a plain shift
print(m.law([(0, (1, 0))]))                             # CosetLaw(offset={}, basis=[{0: 1, 1: 2}])
```

The law of a set of fired faults depends on the sums F of their f and T of their tau only
(section 4 of the note), and `MagicAnalysis.law(F, T)` returns it as an offset and a basis of
the coin space over F_d (section 6). The quadratic Pauli term of the note is a function of T,
so it is computed there and not stored per fault.

## Cost

Write G for the gates, N for the T gates, n for the detectors and observables, and P for the
number of pairs (target, gate) where the backward propagated detector or axis has a component
on a qudit of the gate.

- Sweep: O(G + P) time. Memory is the live maps plus the output rows.
- Compression: one hash per gauge column, then an elimination over the distinct columns. The
  elimination costs the fill it meets, at most (distinct columns) x (rank) x (column length).
- Determinism test: (D2) costs the sum over the pairs (axis g, detector j) with `img[g, j] != 0`
  of the length of `kappa_g`, and (D1) the sum of its square, each times a log for a sort.
- Fault table: the sweep also costs the pairs (detector or axis, unit fault) that meet, and
  the table is linear in its entries, in time and in memory.
- Nothing depends on d. Every stored number is a residue below d < 2**31, a product of two
  residues is reduced at once, and inverses come from `pow(a, -1, d)` or one modular power.
  There is no table indexed by a residue and no array with two circuit-sized dimensions.

The sweep is a numba kernel. The compression and the determinism test are NumPy code on flat
arrays, apart from the elimination over the distinct gauge columns, which is a Python loop over
dicts.
"""

from __future__ import annotations

import copy
import operator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ._jit import _kernel
from .circuit import Circuit
from .dem import (_CODE_TABLE, _M, _M_X, _MUL, _N1, _N2, _RESET, _TWO_QUDIT_FRAME_GATES, _detector_coefficients,
                  _frame_qudits, _gc_paused, _is_prime, _line_groups, _line_hashes, _merge_pair, _mod_inverse,
                  _noise_probes,
                  _noise_rows, _noise_source, _plain_int, _plain_noise_gate, _scale_lines, _segments)
from .program import Program

__all__ = ["CosetLaw", "MagicAnalysis", "MagicCircuitError", "MagicModel", "analyze", "model"]

_T, _T_INV = 23, 24
# Kinds of gauge events, the values of `MagicAnalysis.gauge_kind`.
GAUGE_START, GAUGE_RESET, GAUGE_RECORD = 0, 1, 2
_GAUGE_NAMES = ("start", "reset", "record")
# The determinism test expands at most about this many (detector, column, column) terms at once.
_PAIR_CHUNK = 1 << 22
_MAX_DIMENSION = 2 ** 31 - 1


class MagicCircuitError(ValueError):
    """
    A circuit that `sdim.magic` refuses.

    The message starts with the name of the refusal, which is also in `code`:

    - `UNSUPPORTED_DIMENSION`: d is 2, composite or not below 2**31.
    - `NONCOMMUTING_T_GATES`: two T or T_INV gates have axes that do not commute. `gates` holds
      their two instruction indices.
    - `NONDETERMINISTIC_DETECTOR`: a detector or observable is random without noise. `targets`
      holds the names (D0, L1, ...) of all of them.

    Args:
        code (str): The name of the refusal.
        message (str): The rest of the message.
        gates (tuple): Instruction indices of the two gates, for `NONCOMMUTING_T_GATES`.
        targets (tuple): Names of the random detectors and observables, for
            `NONDETERMINISTIC_DETECTOR`.
    """

    def __init__(self, code: str, message: str, gates: tuple = (), targets: tuple = ()):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.gates = gates
        self.targets = targets


@dataclass(eq=False)
class MagicAnalysis:
    """
    The sparse model of an accepted Clifford+T circuit (sections 5 and 7 of `MAGIC.md`).

    Targets are the detectors, in circuit order, followed by the observables: target j is
    detector j for j < `num_detectors` and observable j - `num_detectors` otherwise. Axis g
    belongs to the g-th `T` or `T_INV` gate in circuit order. All sparse rows are stored as CSR
    arrays of int64 with entries in increasing column order and values in [1, d).

    Attributes:
        dimension (int): The qudit dimension d, an odd prime.
        num_qudits (int): Number of qudits of the circuit.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of logical observables.
        detector_labels (list): Labels of the detectors, as `sdim.dem` reads them.
        observable_labels (list): Labels of the observables.
        lam (int): 6 times the cubic coefficient of T: 2 at d = 3 and 1 for d >= 5.
        axis_instruction (np.ndarray): Index in `circuit.operations` of the gate of each axis.
        axis_qudit (np.ndarray): Qudit of that gate.
        axis_sign (np.ndarray): +1 for `T` and -1 for `T_INV`.
        axis_phase (np.ndarray): b_g, the phase of the backward propagated axis in Weyl form.
        img_ptr, img_target, img_value (np.ndarray): img_g = [o_j, v_g] as CSR rows over targets.
            It is the response of target j to a unit Z fault right after gate g.
        kappa_ptr, kappa_column, kappa_value (np.ndarray): The gauge row of each axis over the
            gauge columns.
        zeta_ptr, zeta_column, zeta_value (np.ndarray): The gauge row of each target over the
            gauge columns. On an accepted circuit with T gates it can be non-zero.
        target_phase (np.ndarray): c_j, the phase of the backward propagated target.
        reference (np.ndarray): r_j, the noiseless value of each target. See `analyze` for how it
            relates to the values that sdim reports.
        gauge_kind (np.ndarray): Kind of the event of each gauge column: `GAUGE_START`,
            `GAUGE_RESET` or `GAUGE_RECORD`.
        gauge_instruction (np.ndarray): Index in `circuit.operations` of the `RESET`, `M` or `M_X`
            of each gauge column, and -1 for the start of a qudit.
        gauge_qudit (np.ndarray): Qudit of the event of each gauge column.
        num_gauge_events (int): Number of gauge events with a non-empty column before the
            compression. `num_gauge_columns` is at most this.
        compressed (bool): Whether the gauge columns were restricted to a column basis.
    """

    dimension: int
    num_qudits: int
    num_detectors: int
    num_observables: int
    detector_labels: list
    observable_labels: list
    lam: int
    axis_instruction: np.ndarray
    axis_qudit: np.ndarray
    axis_sign: np.ndarray
    axis_phase: np.ndarray
    img_ptr: np.ndarray
    img_target: np.ndarray
    img_value: np.ndarray
    kappa_ptr: np.ndarray
    kappa_column: np.ndarray
    kappa_value: np.ndarray
    zeta_ptr: np.ndarray
    zeta_column: np.ndarray
    zeta_value: np.ndarray
    target_phase: np.ndarray
    reference: np.ndarray
    gauge_kind: np.ndarray
    gauge_instruction: np.ndarray
    gauge_qudit: np.ndarray
    num_gauge_events: int
    compressed: bool
    _sweep: object = field(default=None, repr=False)

    @property
    def num_axes(self) -> int:
        """Number of `T` and `T_INV` gates."""
        return len(self.axis_sign)

    @property
    def num_targets(self) -> int:
        """Number of detectors and observables together."""
        return self.num_detectors + self.num_observables

    @property
    def num_gauge_columns(self) -> int:
        """Number of gauge columns, the gauge qudits of the model."""
        return len(self.gauge_kind)

    def img(self, g: int) -> dict:
        """
        The row img_g of axis g.

        Args:
            g (int): The axis.

        Returns:
            dict: {target: value}, in increasing target order.
        """
        a, b = int(self.img_ptr[g]), int(self.img_ptr[g + 1])
        return dict(zip(self.img_target[a:b].tolist(), self.img_value[a:b].tolist()))

    def kappa(self, g: int) -> dict:
        """
        The gauge row kappa_g of axis g.

        Args:
            g (int): The axis.

        Returns:
            dict: {gauge column: value}, in increasing column order.
        """
        a, b = int(self.kappa_ptr[g]), int(self.kappa_ptr[g + 1])
        return dict(zip(self.kappa_column[a:b].tolist(), self.kappa_value[a:b].tolist()))

    def zeta(self, j: int) -> dict:
        """
        The gauge row zeta_j of target j.

        Args:
            j (int): The target: a detector index, or `num_detectors` plus an observable index.

        Returns:
            dict: {gauge column: value}, in increasing column order.
        """
        a, b = int(self.zeta_ptr[j]), int(self.zeta_ptr[j + 1])
        return dict(zip(self.zeta_column[a:b].tolist(), self.zeta_value[a:b].tolist()))

    def gauge_event(self, k: int) -> tuple:
        """
        The event of gauge column k.

        Args:
            k (int): The gauge column.

        Returns:
            tuple: (kind, instruction, qudit) with kind one of "start", "reset" and "record".
                The instruction is -1 for a start.
        """
        return (_GAUGE_NAMES[int(self.gauge_kind[k])], int(self.gauge_instruction[k]), int(self.gauge_qudit[k]))

    def law(self, F: dict, T: dict) -> "CosetLaw":
        """
        The law of a fault set from its totals (section 6 of `MAGIC.md`).

        With F the sum of the shifts f of the fired faults and T_g the sum of their shifts tau on
        axis g, the outcomes are uniform on offset + coins with

            offset = F + lam sum_g sigma_g T_g (T_g / 2 + b_g) img_g,
            coins  = span of sum_g sigma_g T_g kappa_gk img_g over the gauge columns k.

        The sums run over the rotated axes, the keys of T. The term with T_g**2 / 2 is the
        quadratic Pauli term of the composite fault. For one fault c (f, tau) this is the
        closed form (6.3). A basis of the coin space comes from an elimination with modular
        inverses over the gauge columns that the rotated axes touch. Nothing depends on d or on
        the size of the circuit.

        Args:
            F (dict): {target: value}. Values are taken mod d.
            T (dict): {axis: value}. Values are taken mod d.

        Returns:
            CosetLaw: The offset and the basis of the coin space, in canonical form. The points
                are shifts from the noiseless values, as sdim reports them.

        Raises:
            ValueError: If F names a target or T an axis that the circuit does not have.
        """
        return _law(self, F, T)

    def target_name(self, j: int) -> str:
        """
        The name of target j as `sdim.dem` writes it.

        Args:
            j (int): The target.

        Returns:
            str: `D<j>` for a detector and `L<k>` for observable k.
        """
        return _target_name(j, self.num_detectors)


def _target_name(j: int, n_det: int) -> str:
    return f"D{j}" if j < n_det else f"L{j - n_det}"


def _check_dimension(d: int) -> None:
    """
    Raises unless d is an odd prime below 2**31.

    Raises:
        MagicCircuitError: `UNSUPPORTED_DIMENSION`.
    """
    if d == 2:
        raise MagicCircuitError("UNSUPPORTED_DIMENSION", "sdim.magic needs an odd prime dimension, and d = 2 is not "
                                "one. The qudit T gate is defined for odd primes only.")
    if d < 2 or not _is_prime(d):
        raise MagicCircuitError("UNSUPPORTED_DIMENSION", f"sdim.magic needs an odd prime dimension, and d = {d} is "
                                "not prime. T and T_INV are defined for odd primes only.")
    if d > _MAX_DIMENSION:
        raise MagicCircuitError("UNSUPPORTED_DIMENSION", f"sdim.magic needs d < 2**31, and d = {d} is larger. Its "
                                "arithmetic keeps a product of two residues in 62 bits.")


class _Sweep:
    """
    A circuit prepared for the backward sweep, and the sweep itself.

    The op list is the IR of `Program._build_ir` for the circuit without its noise gates, with
    one op put back for each `T` and `T_INV`. `instruction[i]` is the index in
    `circuit.operations` of op i. Targets 0 .. n_real - 1 are the detectors and observables, and
    target n_real + g is axis g.
    """

    def __init__(self, circuit: Circuit):
        if not isinstance(circuit, Circuit):
            raise TypeError(f"sdim.magic.analyze needs a Circuit, not {type(circuit).__name__}")
        d = _plain_int(circuit.dimension)
        _check_dimension(d)
        n_qudits = circuit.num_qudits
        lo = -n_qudits
        kept, kept_instr = [], []
        t_before, t_instr, t_qudit, t_sign = [], [], [], []
        noise = []
        twice = None
        ir_index = -1
        for index, instr in enumerate(circuit.operations):
            g = instr.gate_id
            q = instr.qudit_index
            if q is not None and not lo <= q < n_qudits and g not in (19, 20, 21):
                raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n_qudits} qudits")
            q2 = instr.target_index
            if q2 is not None and not lo <= q2 < n_qudits and (g in _TWO_QUDIT_FRAME_GATES or g == _N2):
                raise IndexError(f"a gate acts on qudit {q2}, but the circuit has {n_qudits} qudits")
            if g == 0:
                continue
            ir_index += 1
            if g == _N1 or g == _N2:
                # Noise gates take no part in the analysis. Their place is kept for the fault table.
                noise.append((index, len(kept) + len(t_before), ir_index))
                if g == _N2 and twice is None and q % n_qudits == q2 % n_qudits:
                    twice = (ir_index, q % n_qudits)
            elif g == _T or g == _T_INV:
                t_before.append(len(kept))
                t_instr.append(index)
                t_qudit.append(int(q) + n_qudits if q < 0 else int(q))
                t_sign.append(1 if g == _T else -1)
            else:
                kept.append(instr)
                kept_instr.append(index)

        # _build_ir draws one noise sample. Keep the caller's global random state untouched.
        stripped = copy.copy(circuit)
        stripped.operations = kept
        rng_state = np.random.get_state()
        try:
            ir_array, _, detector_info = Program._build_ir([stripped], 1)
        finally:
            np.random.set_state(rng_state)
        gid = np.ascontiguousarray(ir_array["gate_id"], dtype=np.int64)
        qa = np.ascontiguousarray(ir_array["qudit_index"], dtype=np.int64)
        qb = np.ascontiguousarray(ir_array["target_index"], dtype=np.int64)
        if len(gid) != len(kept):
            raise RuntimeError("the IR does not have one op per instruction")
        scalar = np.asarray(ir_array["scalar"], dtype=np.int64)
        mul_a = np.ones(len(gid), dtype=np.int64)
        mul_inv = np.ones(len(gid), dtype=np.int64)
        for i in np.flatnonzero(gid == _MUL):
            mul_a[i] = int(scalar[i]) % d
            mul_inv[i] = pow(int(mul_a[i]), -1, d)
        qb, _, _ = _frame_qudits(gid, qa, qb, n_qudits)
        dets, obs, det_labels, obs_labels = _detector_coefficients(detector_info, d)
        if twice is not None:
            # Noise gates are ignored, but a circuit that sdim.dem refuses is refused here too.
            raise ValueError(f"N2@{twice[0]} acts on qudit {twice[1]} twice; "
                             "a two-qudit gate needs two different qudits")

        # Put the T gates back as ops of their own.
        n_axes = len(t_before)
        if n_axes:
            at = np.array(t_before, dtype=np.int64)
            gid = np.insert(gid, at, np.where(np.array(t_sign) > 0, _T, _T_INV))
            qa = np.insert(qa, at, np.array(t_qudit, dtype=np.int64))
            qb = np.insert(qb, at, -1)
            mul_a = np.insert(mul_a, at, 1)
            mul_inv = np.insert(mul_inv, at, 1)
            instruction = np.insert(np.array(kept_instr, dtype=np.int64), at, np.array(t_instr, dtype=np.int64))
        else:
            instruction = np.array(kept_instr, dtype=np.int64)
        n_ops = len(gid)

        # Records: the M and M_X outcomes in order, then one virtual record per T gate, read by its axis.
        is_meas = (gid == _M) | (gid == _M_X)
        is_t = (gid == _T) | (gid == _T_INV)
        n_recs = int(is_meas.sum())
        rec_of_op = np.full(n_ops, -1, dtype=np.int64)
        rec_of_op[is_meas] = np.arange(n_recs, dtype=np.int64)
        rec_of_op[is_t] = n_recs + np.arange(n_axes, dtype=np.int64)
        n_real = len(dets) + len(obs)
        inc_rec, inc_tgt, inc_coef = [], [], []
        for t, coeffs in enumerate(dets + obs):
            inc_rec += coeffs.keys()
            inc_tgt += [t] * len(coeffs)
            inc_coef += coeffs.values()
        inc_rec = np.array(inc_rec, dtype=np.int64)
        by_rec = np.argsort(inc_rec, kind="stable")
        rptr = np.zeros(n_recs + n_axes + 1, dtype=np.int64)
        rptr[1:n_recs + 1] = np.cumsum(np.bincount(inc_rec, minlength=n_recs))
        rptr[n_recs + 1:] = rptr[n_recs] + 1 + np.arange(n_axes, dtype=np.int64)
        rtgt = np.concatenate((np.array(inc_tgt, dtype=np.int64)[by_rec], n_real + np.arange(n_axes, dtype=np.int64)))
        rcoef = np.concatenate((np.array(inc_coef, dtype=np.int64)[by_rec] % d, np.ones(n_axes, dtype=np.int64)))

        self.dimension = d
        self.num_qudits = n_qudits
        self.num_detectors = len(dets)
        self.num_observables = len(obs)
        self.detector_labels = det_labels
        self.observable_labels = obs_labels
        self.num_axes = n_axes
        self.gid, self.qa, self.qb = gid, np.ascontiguousarray(qa), np.ascontiguousarray(qb)
        self.mul_a, self.mul_inv = mul_a, mul_inv
        self.instruction = instruction
        self.rec_of_op = rec_of_op
        self.rptr, self.rtgt, self.rcoef = rptr, np.ascontiguousarray(rtgt), np.ascontiguousarray(rcoef)
        self.axis_op = np.flatnonzero(is_t)
        self.axis_qudit = np.array(t_qudit, dtype=np.int64)
        self.axis_sign = np.array(t_sign, dtype=np.int64)
        self.axis_instruction = np.array(t_instr, dtype=np.int64)
        # (instruction index, number of ops before it, index among the instructions that are not
        # the identity, which is the IR index of sdim.dem) of every noise gate, in circuit order.
        self.noise = noise

    def run(self, probe_op, probe_qudit, probe_kind, probe_dedupe=None):
        """
        Sweeps backward and reads the probes.

        Probe k reads, right after op probe_op[k] (-1: at the start of the circuit), the response
        of every target to a unit fault on qudit probe_qudit[k]: an X fault for kind 0 and a Z
        fault for kind 1. For a target with component (x, z) on that qudit the response is z for
        kind 0 and -x for kind 1.

        With `probe_dedupe` (one flag per probe) a flagged probe is stored only if its response
        is not a scalar multiple of the response of a flagged probe read before it. Probes are
        read from the end of the circuit to its start, in the given order within one op.

        Returns:
            tuple: (ptr, tgt, val, phase, rep). Probe k has the entries ptr[k]:ptr[k + 1] of tgt
                (targets in increasing order, axes after the detectors and observables) and val
                (values in [1, d)). phase[t] is the Weyl phase of target t at the start of the
                circuit. rep is as `_magic_kernel` returns it.
        """
        if probe_dedupe is None:
            probe_dedupe = np.zeros(len(probe_op), dtype=np.int64)
        probe_op = np.ascontiguousarray(probe_op, dtype=np.int64)
        visit = np.argsort(-probe_op, kind="stable")
        n_targets = self.num_detectors + self.num_observables + self.num_axes
        return _magic_kernel(self.gid, self.qa, self.qb, self.mul_a, self.mul_inv, self.rec_of_op, self.rptr,
                             self.rtgt, self.rcoef, visit, probe_op,
                             np.ascontiguousarray(probe_qudit, dtype=np.int64),
                             np.ascontiguousarray(probe_kind, dtype=np.int64),
                             np.ascontiguousarray(probe_dedupe, dtype=np.int64), self.dimension, self.num_qudits,
                             n_targets)


@_kernel(nogil=True)
def _magic_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit,
                  probe_kind, probe_dedupe, d, n_qudits, n_targets):
    """
    One backward sweep over a Clifford+T circuit: the responses of the probes and the phases.

    This is `sdim.dem._backward_kernel` with the changes of section 5.1 of `MAGIC.md`. Map 2q
    (2q + 1) is the response of every target to a unit X (Z) fault on qudit q at the current
    point: for a target whose backward propagated Pauli has the component (x, z) on q, the X map
    holds z and the Z map holds -x. The maps before an op are, in terms of the maps after it:

        H        X <- Z,       Z <- -X
        H_INV    X <- -Z,      Z <- X
        P        X <- X + Z                phase <- phase - Z / 2
        P_INV    X <- X - Z                phase <- phase + Z / 2
        X        phase <- phase + X        X_INV    phase <- phase - X
        Z        phase <- phase + Z        Z_INV    phase <- phase - Z
        MUL a    X <- a X,     Z <- a^-1 Z
        M        X <- X + R                (R: the targets reading the record)
        M_X      Z <- Z + R
        T, T_INV X <- X + A                (A: the axis of the gate, with coefficient 1)
        RESET    X <- 0,       Z <- 0
        CNOT a b     Xa <- Xa + Xb,   Zb <- Zb - Za
        CNOT_INV a b Xa <- Xa - Xb,   Zb <- Zb + Za
        CZ a b       Xa <- Xa + Zb,   Xb <- Xb + Za
        CZ_INV a b   Xa <- Xa - Zb,   Xb <- Xb - Za
        SWAP a b     swap the maps of a and b

    Unlike the kernel of `sdim.dem`, a measurement keeps the map of the faults it cannot see. The
    caller reads that map as a gauge column. The phase of a target is the phase of its Pauli in
    Weyl form, and only P, P_INV and the Pauli gates change it.

    The sweep runs over the whole circuit. A probe (op p, qudit, kind) reads its map just before
    the sweep goes back over op p. `visit` lists the probes by decreasing op.

    A probe with probe_dedupe set is stored only if its response is not a scalar multiple of the
    response of an earlier such probe (earlier in `visit`). The test is exact: a hash of the
    response scaled to a leading 1 finds the candidates, and each candidate is compared entry by
    entry by cross multiplication. On a memory circuit almost all gauge columns are multiples of
    a few, and this keeps the output at the size of the distinct ones.

    Returns:
        tuple: (ptr, tgt, val, phase, rep). Probe k's response is the entries ptr[k]:ptr[k + 1]
            of tgt (targets, in increasing order) and val (non-zero values mod d). phase[t] is
            the phase of target t at the start of the circuit. rep[k] is -1 for a probe without
            probe_dedupe or with an empty response, k for a stored one, and otherwise the probe
            whose response this one is a multiple of; the response of such a probe is not stored
            and its range in ptr is empty.
    """
    n_ops = gid.shape[0]
    n_probes = visit.shape[0]
    n_maps = 2 * n_qudits
    inv2 = (d + 1) // 2
    phase = np.zeros(n_targets, dtype=np.int64)
    mstart = np.zeros(n_maps, dtype=np.int64)
    mlen = np.zeros(n_maps, dtype=np.int64)
    pool_t = np.empty(max(1024, 2 * n_maps), dtype=np.int64)
    pool_v = np.empty(pool_t.shape[0], dtype=np.int64)
    used = 0
    res_start = np.zeros(n_probes, dtype=np.int64)
    res_len = np.zeros(n_probes, dtype=np.int64)
    rep = np.full(n_probes, -1, dtype=np.int64)
    # Open addressing hash table of the stored deduplicated probes: key (or -1) and probe.
    table_size = 1024
    table_key = np.full(table_size, -1, dtype=np.int64)
    table_probe = np.zeros(table_size, dtype=np.int64)
    table_count = 0
    hash_p1 = 2147483647
    hash_p2 = 2147483629
    hash_b1 = 1000003
    hash_b2 = 998244353
    out_t = np.empty(1024, dtype=np.int64)
    out_v = np.empty(1024, dtype=np.int64)
    w = 0
    # Up to two merges per op: (destination map, source map or -1 - record, multiplier).
    act = np.empty((2, 3), dtype=np.int64)
    v = 0
    op = n_ops - 1
    while True:
        while v < n_probes and probe_op[visit[v]] >= op:
            pr = visit[v]
            m = 2 * probe_qudit[pr] + probe_kind[pr]
            n = mlen[m]
            if probe_dedupe[pr] != 0:
                if n == 0:
                    v += 1
                    continue
                s = mstart[m]
                lead = pool_v[s]
                inv = _mod_inverse(lead, d)
                h1 = n % hash_p1
                h2 = n % hash_p2
                for i in range(n):
                    y = (pool_v[s + i] * inv) % d
                    h1 = (h1 * hash_b1 + pool_t[s + i] % hash_p1) % hash_p1
                    h1 = (h1 * hash_b1 + y % hash_p1) % hash_p1
                    h2 = (h2 * hash_b2 + pool_t[s + i] % hash_p2) % hash_p2
                    h2 = (h2 * hash_b2 + y) % hash_p2
                key = h1 * 2147483648 + h2
                slot = key & (table_size - 1)
                found = -1
                while table_key[slot] != -1:
                    if table_key[slot] == key:
                        other = table_probe[slot]
                        if res_len[other] == n:
                            o = res_start[other]
                            lead_o = out_v[o]
                            same = True
                            for i in range(n):
                                if out_t[o + i] != pool_t[s + i] or (out_v[o + i] * lead) % d != (
                                        pool_v[s + i] * lead_o) % d:
                                    same = False
                                    break
                            if same:
                                found = other
                                break
                    slot = (slot + 1) & (table_size - 1)
                if found >= 0:
                    rep[pr] = found
                    v += 1
                    continue
                rep[pr] = pr
                table_key[slot] = key
                table_probe[slot] = pr
                table_count += 1
                if 2 * table_count > table_size:
                    old_key = table_key
                    old_probe = table_probe
                    table_size *= 2
                    table_key = np.full(table_size, -1, dtype=np.int64)
                    table_probe = np.zeros(table_size, dtype=np.int64)
                    for i in range(old_key.shape[0]):
                        if old_key[i] != -1:
                            slot = old_key[i] & (table_size - 1)
                            while table_key[slot] != -1:
                                slot = (slot + 1) & (table_size - 1)
                            table_key[slot] = old_key[i]
                            table_probe[slot] = old_probe[i]
            if w + n > out_t.shape[0]:
                size = 2 * out_t.shape[0]
                while size < w + n:
                    size *= 2
                grown_t = np.empty(size, dtype=np.int64)
                grown_v = np.empty(size, dtype=np.int64)
                for i in range(w):
                    grown_t[i] = out_t[i]
                    grown_v[i] = out_v[i]
                out_t = grown_t
                out_v = grown_v
            s = mstart[m]
            for i in range(n):
                out_t[w + i] = pool_t[s + i]
                out_v[w + i] = pool_v[s + i]
            res_start[pr] = w
            res_len[pr] = n
            w += n
            v += 1
        if op < 0:
            break
        g = gid[op]
        n_act = 0
        if g >= 9 and g <= 13:
            if qb[op] >= 0:
                xa = 2 * qa[op]
                xb = 2 * qb[op]
                if g == 13:  # SWAP
                    for c in range(2):
                        t0 = mstart[xa + c]
                        mstart[xa + c] = mstart[xb + c]
                        mstart[xb + c] = t0
                        t0 = mlen[xa + c]
                        mlen[xa + c] = mlen[xb + c]
                        mlen[xb + c] = t0
                else:
                    n_act = 2
                    if g == 9 or g == 10:  # CNOT, CNOT_INV
                        act[0, 0] = xa
                        act[0, 1] = xb
                        act[1, 0] = xb + 1
                        act[1, 1] = xa + 1
                        act[0, 2] = 1 if g == 9 else d - 1
                        act[1, 2] = d - 1 if g == 9 else 1
                    else:  # CZ, CZ_INV
                        act[0, 0] = xa
                        act[0, 1] = xb + 1
                        act[1, 0] = xb
                        act[1, 1] = xa + 1
                        act[0, 2] = 1 if g == 11 else d - 1
                        act[1, 2] = act[0, 2]
        elif g >= 1 and g <= 4:  # X, X_INV, Z, Z_INV: phases only
            m = 2 * qa[op] + (0 if g <= 2 else 1)
            f = 1 if (g == 1 or g == 3) else d - 1
            for i in range(mstart[m], mstart[m] + mlen[m]):
                t = pool_t[i]
                phase[t] = (phase[t] + f * pool_v[i]) % d
        elif g >= 5 and g <= 8 or g == 22 or g >= 14 and g <= 16 or g == 23 or g == 24:
            x = 2 * qa[op]
            z = x + 1
            neg = -1
            if g == 5 or g == 6:  # H, H_INV
                t0 = mstart[x]
                mstart[x] = mstart[z]
                mstart[z] = t0
                t0 = mlen[x]
                mlen[x] = mlen[z]
                mlen[z] = t0
                neg = z if g == 5 else x
            elif g == 7 or g == 8:  # P, P_INV
                f = d - inv2 if g == 7 else inv2
                for i in range(mstart[z], mstart[z] + mlen[z]):
                    t = pool_t[i]
                    phase[t] = (phase[t] + f * pool_v[i]) % d
                n_act = 1
                act[0, 0] = x
                act[0, 1] = z
                act[0, 2] = 1 if g == 7 else d - 1
            elif g == 22:  # MUL
                for c in range(2):
                    f = mul_a[op] if c == 0 else mul_inv[op]
                    if f != 1:
                        for i in range(mstart[x + c], mstart[x + c] + mlen[x + c]):
                            pool_v[i] = (pool_v[i] * f) % d
            elif g == 16:  # RESET
                mlen[x] = 0
                mlen[z] = 0
            else:  # M and T record X, M_X records Z. Both maps are kept.
                n_act = 1
                act[0, 0] = z if g == 15 else x
                act[0, 1] = -1 - rec_of_op[op]
                act[0, 2] = 1
            if neg >= 0:
                for i in range(mstart[neg], mstart[neg] + mlen[neg]):
                    pool_v[i] = d - pool_v[i]
        for a in range(n_act):
            dst = act[a, 0]
            src = act[a, 1]
            c = act[a, 2]
            if src >= 0:
                ns = mlen[src]
            else:
                ns = rptr[-src] - rptr[-1 - src]
            if ns == 0:
                continue
            need = mlen[dst] + ns
            if used + need > pool_t.shape[0]:
                # Compact the live maps into a pool with room for at least as much again.
                live = 0
                for m in range(n_maps):
                    live += mlen[m]
                size = max(2 * (live + need), 2 * n_maps, 1024)
                new_t = np.empty(size, dtype=np.int64)
                new_v = np.empty(size, dtype=np.int64)
                pos = 0
                for m in range(n_maps):
                    s = mstart[m]
                    for i in range(mlen[m]):
                        new_t[pos + i] = pool_t[s + i]
                        new_v[pos + i] = pool_v[s + i]
                    mstart[m] = pos
                    pos += mlen[m]
                pool_t = new_t
                pool_v = new_v
                used = pos
            if src >= 0:
                src_t = pool_t
                src_v = pool_v
                j = mstart[src]
            else:
                src_t = rtgt
                src_v = rcoef
                j = rptr[-1 - src]
            j_end = j + ns
            i = mstart[dst]
            i_end = i + mlen[dst]
            k = used
            # dst + c * src, both sorted. Only equal targets can cancel.
            while i < i_end or j < j_end:
                if j == j_end or (i < i_end and pool_t[i] < src_t[j]):
                    tt = pool_t[i]
                    y = pool_v[i]
                    i += 1
                elif i == i_end or src_t[j] < pool_t[i]:
                    tt = src_t[j]
                    y = (c * src_v[j]) % d
                    j += 1
                else:
                    tt = pool_t[i]
                    y = (pool_v[i] + c * src_v[j]) % d
                    i += 1
                    j += 1
                if y != 0:
                    pool_t[k] = tt
                    pool_v[k] = y
                    k += 1
            mstart[dst] = used
            mlen[dst] = k - used
            used = k
        op -= 1
    ptr = np.zeros(n_probes + 1, dtype=np.int64)
    for pr in range(n_probes):
        ptr[pr + 1] = ptr[pr] + res_len[pr]
    tgt = np.empty(ptr[n_probes], dtype=np.int64)
    val = np.empty(ptr[n_probes], dtype=np.int64)
    for pr in range(n_probes):
        s = res_start[pr]
        for i in range(res_len[pr]):
            tgt[ptr[pr] + i] = out_t[s + i]
            val[ptr[pr] + i] = out_v[s + i]
    return ptr, tgt, val, phase, rep


def _column_basis(cptr, ctgt, cval, d: int) -> np.ndarray:
    """
    Picks a column basis of a sparse matrix over F_d (section 5.5 of `MAGIC.md`).

    Column i has the entries cptr[i]:cptr[i + 1] of ctgt (rows, increasing) and cval (values in
    [1, d)), and no column is empty. Columns that equal an earlier column up to a scalar are
    dropped first: each column is scaled so that its first value is 1 and hashed once. The
    columns that are left are kept when they are independent of the ones kept before, by
    elimination with modular inverses. The elimination keeps an echelon basis keyed by the first
    row of each vector, so a column only meets the basis vectors that share rows with it.

    Returns:
        np.ndarray: The indices of the kept columns, increasing.
    """
    n = len(cptr) - 1
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    scaled, _ = _scale_lines(cptr, cval, d)
    group = _line_groups(cptr, ctgt, scaled)
    _, first = np.unique(group, return_index=True)
    first.sort()
    # Only the distinct columns are turned into Python objects.
    sizes = cptr[first + 1] - cptr[first]
    entries = _segments(cptr[first], sizes)
    tgt, val = ctgt[entries].tolist(), scaled[entries].tolist()
    ptr = np.concatenate(([0], np.cumsum(sizes))).tolist()
    basis: dict = {}
    kept = []
    for n, i in enumerate(first.tolist()):
        a, b = ptr[n], ptr[n + 1]
        if b - a == 1:
            # A column with one entry: independent exactly when its row is not a pivot yet.
            if tgt[a] not in basis:
                basis[tgt[a]] = {tgt[a]: 1}
                kept.append(i)
                continue
        rest = dict(zip(tgt[a:b], val[a:b]))
        while rest:
            pivot = min(rest)
            vector = basis.get(pivot)
            if vector is None:
                break
            factor = rest[pivot]
            for t, y in vector.items():
                y = (rest.get(t, 0) - factor * y) % d
                if y:
                    rest[t] = y
                else:
                    rest.pop(t, None)
        if rest:
            inverse = pow(rest[pivot], -1, d)
            basis[pivot] = {t: y * inverse % d for t, y in rest.items()}
            kept.append(i)
    return np.array(kept, dtype=np.int64)


def _determinism(d, lam, n_real, n_cols, axis_sign, b, c, img_ptr, img_tgt, img_val, kappa_ptr, kappa_col,
                 kappa_val, zeta_ptr, zeta_col, zeta_val):
    """
    The determinism test of section 7 of `MAGIC.md` on every target, and the noiseless values.

    With s_g = -img_gj over the axes g that target j does not commute with:

        (D1)  sum_g sigma_g s_g kappa_g kappa_g^T = 0,
        (D2)  zeta_j = lam sum_g sigma_g s_g (b_g + s_g / 2) kappa_g.

    Both sides are expanded as flat lists of (target, column[, column], value) terms, sorted, and
    summed per key. (D2) costs the sum of len(kappa_g) over the non-zero entries (g, j) of img,
    and (D1) the sum of len(kappa_g)**2, in chunks of about `_PAIR_CHUNK` terms.

    Returns:
        tuple: (random, reference). random is a bool array marking the targets that fail (D1) or
            (D2). reference holds r_j for the others (and c_j where the test fails).
    """
    n_axes = len(axis_sign)
    inv2 = (d + 1) // 2
    random = np.zeros(n_real, dtype=bool)
    # The entries (g, j) of img, ordered by target.
    entry_axis = np.repeat(np.arange(n_axes, dtype=np.int64), np.diff(img_ptr))
    order = np.argsort(img_tgt, kind="stable")
    eg = entry_axis[order]
    ej = img_tgt[order]
    es = (d - img_val[order]) % d
    sig = np.where(axis_sign[eg] > 0, 1, d - 1).astype(np.int64)
    eb = b[eg]
    klen = np.diff(kappa_ptr)

    # (D2): lam sigma s (b + s / 2) kappa_g - zeta_j = 0.
    weight = lam * sig % d * es % d * ((eb + es * inv2) % d) % d
    counts = klen[eg]
    idx = _segments(kappa_ptr[eg], counts)
    key = np.concatenate((np.repeat(ej, counts) * n_cols + kappa_col[idx],
                          np.repeat(np.arange(n_real, dtype=np.int64), np.diff(zeta_ptr)) * n_cols + zeta_col))
    value = np.concatenate((np.repeat(weight, counts) * kappa_val[idx] % d, d - zeta_val))
    if len(key):
        by_key = np.argsort(key, kind="stable")
        key, value = key[by_key], value[by_key]
        starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
        bad = np.add.reduceat(value, starts) % d != 0
        random[key[starts[bad]] // n_cols] = True

    # (D1): sum_g sigma s kappa_g kappa_g^T = 0, as terms (j, k1, k2) with k1 <= k2.
    w1 = sig * es % d
    squares = counts * counts
    lo = 0
    n_entries = len(eg)
    total = np.concatenate(([0], np.cumsum(squares)))
    while lo < n_entries:
        hi = int(np.searchsorted(total, total[lo] + _PAIR_CHUNK, side="right")) - 1
        hi = max(hi, lo + 1)
        # Extend to the end of the target, so that every key is summed within one chunk.
        while hi < n_entries and ej[hi] == ej[hi - 1]:
            hi += 1
        cnt = counts[lo:hi]
        first = _segments(kappa_ptr[eg[lo:hi]], cnt)
        owner = np.repeat(np.arange(lo, hi, dtype=np.int64), cnt)
        again = counts[owner]
        second = _segments(kappa_ptr[eg[owner]], again)
        first = np.repeat(first, again)
        owner = np.repeat(owner, again)
        upper = kappa_col[first] <= kappa_col[second]
        first, second, owner = first[upper], second[upper], owner[upper]
        if len(owner):
            value = w1[owner] * kappa_val[first] % d * kappa_val[second] % d
            k1, k2, jj = kappa_col[first], kappa_col[second], ej[owner]
            by_key = np.lexsort((k2, k1, jj))
            k1, k2, jj, value = k1[by_key], k2[by_key], jj[by_key], value[by_key]
            new = np.concatenate(([True], (jj[1:] != jj[:-1]) | (k1[1:] != k1[:-1]) | (k2[1:] != k2[:-1])))
            starts = np.flatnonzero(new)
            bad = np.add.reduceat(value, starts) % d != 0
            random[jj[starts[bad]]] = True
        lo = hi

    # The noiseless values.
    reference = c[:n_real].copy()
    if len(eg):
        if d == 3:
            sign = axis_sign[eg]
            plain = np.zeros(n_real, dtype=np.int64)
            np.add.at(plain, ej, sign * es * (1 + eb * eb))
            ninth = np.zeros(n_real, dtype=np.int64)
            np.add.at(ninth, ej, sign * (es * es * es % 9))
            ninth %= 9
            if np.any((ninth % 3 != 0) & ~random):
                raise RuntimeError("a deterministic target has a ninth-root phase that is not a cube root of unity")
            reference = (reference - plain - ninth // 3) % 3
        else:
            inv12 = pow(12, -1, d)
            cubic = es * es % d * es % d * inv12 % d
            square = es * eb % d * eb % d * inv2 % d
            term = sig * ((cubic - square) % d) % d
            total_j = np.zeros(n_real, dtype=np.int64)
            # Sorted by target: sum each run, with every term below d < 2**31.
            starts = np.flatnonzero(np.concatenate(([True], ej[1:] != ej[:-1])))
            total_j[ej[starts]] = np.add.reduceat(term, starts) % d
            reference = (reference + total_j) % d
    return random, reference


def analyze(circuit: Circuit, *, compress: bool = True) -> MagicAnalysis:
    """
    Analyzes a Clifford+T circuit and builds its sparse extended detector error model.

    The circuit can hold the Clifford gates of sdim, `T`, `T_INV`, `M`, `M_X`, `RESET`,
    `DETECTOR`, `LOGICAL_OBSERVABLE` and noise gates, at an odd prime dimension. A measured
    qudit can be used again with or without a `RESET`. Noise gates are ignored: the result
    describes the noiseless circuit and the objects that every fault law is built from. `model`
    reads the noise gates as well.

    The analysis makes one backward sweep with per-qudit maps, finds the axes of the T gates,
    checks that they commute pairwise, builds img, kappa, zeta, b and c, restricts the gauge rows
    to a column basis and runs the determinism test on every detector and observable. See the
    module docstring for the cost.

    Noiseless values. sdim reports a detector as its expression evaluated on the shifts of the
    records from a noiseless reference shot, and the expression has no constant term. A
    deterministic detector therefore reads 0 without noise whatever its own value r_j is. For
    this reason a non-zero r_j is not refused. It is recorded in `MagicAnalysis.reference`, and
    the fault laws of the note are shifts relative to it, which is what sdim reports. A circuit
    without T gates behaves the same way in `sdim.dem`: an `X` before an `M` gives a detector
    with value 1 and the model is built on shifts.

    Args:
        circuit (Circuit): The circuit.
        compress (bool): Restrict the gauge rows to a column basis (section 5.5 of `MAGIC.md`).
            With False every gauge event with a non-empty column is a gauge column. The law and
            the determinism test are the same either way. Defaults to True.

    Returns:
        MagicAnalysis: The model of the accepted circuit.

    Raises:
        MagicCircuitError: A `ValueError`. `UNSUPPORTED_DIMENSION` if d is 2, composite or not
            below 2**31. `NONCOMMUTING_T_GATES` if two `T` or `T_INV` gates have axes that do not
            commute; the message names the first such pair by instruction index and qudit.
            `NONDETERMINISTIC_DETECTOR` if a detector or observable is random without noise; the
            message names up to 20 of them.
        ValueError: If a detector or observable expression is refused as in `sdim.dem` (a
            non-zero constant term, not linear in its records), or a two-qudit gate acts on one
            qudit twice, noise gates included.
        IndexError: If a gate acts on a qudit outside the circuit.
        TypeError: If `circuit` is not a `Circuit`.
    """
    with _gc_paused():
        return _analyze(circuit, compress)


def _analyze(circuit: Circuit, compress: bool, check: bool = True, noise: bool = False):
    """
    `analyze` without the garbage collector pause. With `check=False` a circuit with random
    detectors or observables is not refused: its objects are returned, with c_j in place of
    r_j for the random ones, for tests that compare the objects themselves.

    With `noise=True` the same sweep also reads the unit faults of every noise gate, and the
    result is the pair (analysis, unit faults) that `_build_model` takes.
    """
    sweep = _Sweep(circuit)
    parsed = _read_noise(circuit, sweep) if noise else None
    d = sweep.dimension
    n_qudits = sweep.num_qudits
    n_axes = sweep.num_axes
    n_det = sweep.num_detectors
    n_real = n_det + sweep.num_observables
    gid = sweep.gid

    # Probes: a unit Z fault right after each T gate (img and the commutation test), then the
    # gauge events: the start of each qudit, each RESET and each record.
    events = np.flatnonzero((gid == _M) | (gid == _M_X) | (gid == _RESET))
    probe_op = np.concatenate((sweep.axis_op, np.full(n_qudits, -1, dtype=np.int64), events))
    probe_qudit = np.concatenate((sweep.axis_qudit, np.arange(n_qudits, dtype=np.int64), sweep.qa[events]))
    probe_kind = np.concatenate((np.ones(n_axes + n_qudits, dtype=np.int64),
                                 np.where(gid[events] == _M_X, 0, 1).astype(np.int64)))
    # With compression the kernel stores one gauge column per class of columns that are equal
    # up to a scalar: the one it reads first, which is the last one in the circuit.
    probe_dedupe = np.zeros(len(probe_op), dtype=np.int64)
    if compress:
        probe_dedupe[n_axes:] = 1
    gauge_end = len(probe_op)
    if noise:
        # The unit faults of the noise gates, after the other probes: a row over the detectors,
        # the observables and the axes of the later T gates.
        probe_op = np.concatenate((probe_op, parsed.probe_op))
        probe_qudit = np.concatenate((probe_qudit, parsed.probe_qudit))
        probe_kind = np.concatenate((probe_kind, parsed.probe_kind))
        probe_dedupe = np.concatenate((probe_dedupe, np.zeros(len(parsed.probe_op), dtype=np.int64)))
    ptr, tgt, val, phase, rep = sweep.run(probe_op, probe_qudit, probe_kind, probe_dedupe)

    # Commutation: no later axis has an X component on the qudit of an earlier T gate.
    end = int(ptr[n_axes])
    clash = np.flatnonzero(tgt[:end] >= n_real)
    if len(clash):
        e = int(clash[0])
        g = int(np.searchsorted(ptr[:n_axes + 1], e, side="right")) - 1
        h = int(tgt[e]) - n_real
        names = ["T" if s > 0 else "T_INV" for s in (sweep.axis_sign[g], sweep.axis_sign[h])]
        where = [(int(sweep.axis_instruction[a]), int(sweep.axis_qudit[a])) for a in (g, h)]
        raise MagicCircuitError(
            "NONCOMMUTING_T_GATES",
            f"{names[0]} at instruction {where[0][0]} (qudit {where[0][1]}) and {names[1]} at instruction "
            f"{where[1][0]} (qudit {where[1][1]}) have axes that do not commute. sdim.magic needs the axes of all "
            "T and T_INV gates (the Z of each gate's qudit pushed through the later Clifford gates) to commute "
            "pairwise. The test is on the gates as written: gates that multiply to a Clifford are not merged.",
            gates=(where[0][0], where[1][0]))
    img_ptr = ptr[:n_axes + 1].copy()
    img_tgt = tgt[:end].copy()
    img_val = val[:end].copy()

    # Gauge columns: one per event with a non-empty response. A record writes x, the others -x
    # (or z for M_X), so the response of an M probe is negated.
    sizes = np.diff(ptr[n_axes:gauge_end + 1])
    live = np.flatnonzero(sizes > 0)
    cptr = np.zeros(len(live) + 1, dtype=np.int64)
    np.cumsum(sizes[live], out=cptr[1:])
    gauge_stop = int(ptr[gauge_end])
    ctgt = tgt[end:gauge_stop]
    cval = val[end:gauge_stop]
    is_m = np.zeros(len(sizes), dtype=bool)
    is_m[n_qudits:] = gid[events] == _M
    flip = np.repeat(is_m[live], sizes[live])
    cval = np.where(flip, d - cval, cval)
    num_events = int((rep >= 0).sum()) if compress else len(live)
    if compress:
        kept = _column_basis(cptr, ctgt, cval, d)
    else:
        kept = np.arange(num_events, dtype=np.int64)
    n_cols = len(kept)
    counts = cptr[kept + 1] - cptr[kept]
    entries = _segments(cptr[kept], counts)
    col = np.repeat(np.arange(n_cols, dtype=np.int64), counts)
    row = ctgt[entries]
    by_row = np.argsort(row, kind="stable")
    row, col, value = row[by_row], col[by_row], cval[entries][by_row]
    row_ptr = np.zeros(n_real + n_axes + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=n_real + n_axes), out=row_ptr[1:])
    split = int(row_ptr[n_real])
    zeta_ptr = row_ptr[:n_real + 1].copy()
    kappa_ptr = row_ptr[n_real:] - split
    event = live[kept]
    is_start = event < n_qudits
    event_op = np.where(is_start, 0, events[np.maximum(event - n_qudits, 0)]) if len(events) else np.zeros(
        n_cols, dtype=np.int64)
    gauge_kind = np.where(is_start, GAUGE_START, np.where(gid[event_op] == _RESET, GAUGE_RESET, GAUGE_RECORD))
    gauge_instruction = np.where(is_start, -1, sweep.instruction[event_op] if len(gid) else -1)
    gauge_qudit = np.where(is_start, event, sweep.qa[event_op] if len(gid) else 0)

    lam = 2 if d == 3 else 1
    b = phase[n_real:].copy()
    random, reference = _determinism(d, lam, n_real, max(n_cols, 1), sweep.axis_sign, b, phase, img_ptr, img_tgt,
                                     img_val, kappa_ptr, col[split:], value[split:], zeta_ptr, col[:split],
                                     value[:split])
    if check and random.any():
        bad = np.flatnonzero(random).tolist()
        names = [_target_name(j, n_det) for j in bad]
        raise MagicCircuitError(
            "NONDETERMINISTIC_DETECTOR",
            "These detectors / observables are random without noise, so the circuit has no extended detector "
            f"error model: {', '.join(names[:20])}" + (" ..." if len(names) > 20 else "")
            + ". The test is on the circuit with its T gates. A detector whose noiseless value is a non-zero "
            "constant is accepted.",
            targets=tuple(names))
    analysis = MagicAnalysis(
        dimension=d, num_qudits=n_qudits, num_detectors=n_det, num_observables=sweep.num_observables,
        detector_labels=sweep.detector_labels, observable_labels=sweep.observable_labels, lam=lam,
        axis_instruction=sweep.axis_instruction, axis_qudit=sweep.axis_qudit, axis_sign=sweep.axis_sign,
        axis_phase=b, img_ptr=img_ptr, img_target=img_tgt, img_value=img_val,
        kappa_ptr=kappa_ptr, kappa_column=col[split:].copy(), kappa_value=value[split:].copy(),
        zeta_ptr=zeta_ptr, zeta_column=col[:split].copy(), zeta_value=value[:split].copy(),
        target_phase=phase[:n_real].copy(), reference=reference,
        gauge_kind=gauge_kind.astype(np.int64), gauge_instruction=gauge_instruction.astype(np.int64),
        gauge_qudit=gauge_qudit.astype(np.int64), num_gauge_events=num_events, compressed=bool(compress),
        _sweep=sweep)
    if not noise:
        return analysis
    row_ptr = ptr[gauge_end:] - gauge_stop
    row_tgt = tgt[gauge_stop:]
    row_val = val[gauge_stop:]
    shift = _gauge_shifts(cptr, ctgt, cval, row_ptr, row_tgt, row_val, d)
    return analysis, (parsed, row_ptr, row_tgt, row_val, shift)


# ------------------------------------------------------------------------------ the fault table
class CosetLaw(NamedTuple):
    """
    The law of a fault set: uniform on `offset` plus the span of `basis` over F_d.

    The points are shifts of the detector and observable outcomes from their noiseless values,
    which is what sdim reports. Both parts are sparse and in canonical form, so two equal laws
    compare equal: the basis is in reduced row echelon form, with the smallest target of each
    vector as its pivot, and the offset is zero on every pivot.

    Attributes:
        offset (dict): {target: value in [1, d)}. An empty dict is the zero shift.
        basis (list): The basis of the coin space, a list of dicts {target: value}, ordered by
            pivot. An empty list means that the law is the plain shift `offset`.
    """

    offset: dict
    basis: list


def _add_row(target: dict, source: dict, scale: int, d: int) -> None:
    """target += scale * source over F_d, in place, keeping only non-zero entries."""
    scale %= d
    if not scale:
        return
    for t, y in source.items():
        y = (target.get(t, 0) + scale * y) % d
        if y:
            target[t] = y
        else:
            target.pop(t, None)


def _row_reduce(rows, d: int) -> list:
    """
    The reduced row echelon form of sparse rows over F_d, by elimination with modular inverses.

    Args:
        rows: Dicts {column: value}.
        d (int): The prime dimension.

    Returns:
        list: The non-zero rows of the reduced form, ordered by pivot. The pivot of a row is its
            smallest column, where it holds 1, and no other row has an entry there.
    """
    basis: dict = {}
    for row in rows:
        row = {t: y % d for t, y in row.items() if y % d}
        while row:
            pivot = min(row)
            vector = basis.get(pivot)
            if vector is None:
                inverse = pow(row[pivot], -1, d)
                basis[pivot] = {t: y * inverse % d for t, y in row.items()}
                break
            _add_row(row, vector, -row[pivot], d)
    # Clear the entries above each pivot. A later pivot is a larger column, and its row is done first.
    for pivot in sorted(basis, reverse=True):
        row = basis[pivot]
        for t in [t for t in row if t != pivot and t in basis]:
            _add_row(row, basis[t], -row[t], d)
    return [basis[pivot] for pivot in sorted(basis)]


def _law(analysis: MagicAnalysis, F: dict, T: dict) -> CosetLaw:
    """`MagicAnalysis.law`: equations (6.1) and (6.2) of `MAGIC.md` on the rotated axes."""
    d = analysis.dimension
    inv2 = (d + 1) // 2
    n_real, n_axes = analysis.num_targets, analysis.num_axes
    offset = {}
    for j, y in F.items():
        j, y = _plain_int(j), _plain_int(y) % d
        if not 0 <= j < n_real:
            raise ValueError(f"F names target {j}, but the circuit has {n_real} detectors and observables")
        if y:
            offset[j] = y
    coins: dict = {}
    for g, t in T.items():
        g, t = _plain_int(g), _plain_int(t) % d
        if not 0 <= g < n_axes:
            raise ValueError(f"T names axis {g}, but the circuit has {n_axes} T and T_INV gates")
        if not t:
            continue
        eta = t if analysis.axis_sign[g] > 0 else d - t         # sigma_g T_g
        img = analysis.img(g)
        _add_row(offset, img, analysis.lam * eta % d * ((t * inv2 + int(analysis.axis_phase[g])) % d), d)
        for k, y in analysis.kappa(g).items():
            _add_row(coins.setdefault(k, {}), img, eta * y, d)
    basis = _row_reduce(coins.values(), d)
    for row in basis:
        pivot = min(row)
        if pivot in offset:
            _add_row(offset, row, -offset[pivot], d)
    return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])


class _Noise:
    """The noise gates of a circuit as `sdim.dem._noise_rows` reads them, and their unit-fault probes."""

    def __init__(self, rows, probes, instruction, probe_op):
        (self.ir_index, self.gate_id, self.q0, self.q1, self.channels, self.codes, self.prob, self.pi,
         self.tables, self.gate_rows) = rows
        (self.code_arr, self.q0_arr, self.q1_arr, self.probe_start, self.probe_gate, self.probe_qudit,
         self.probe_kind) = probes
        self.instruction = instruction
        self.probe_op = probe_op


def _read_noise(circuit: Circuit, sweep: _Sweep) -> _Noise:
    """
    Reads the noise gates of a prepared circuit with the parser of `sdim.dem`.

    A gate that `Program._build_ir` refuses (a probability that is not a number, say) is refused
    with the error of `_build_ir`, as `sdim.dem` refuses it. The unit fault of a gate sits right
    after the gate, so its probe reads the maps after the last op of the sweep before it.

    Raises:
        ValueError: As `sdim.dem._noise_rows` raises, and whatever `_build_ir` raises.
    """
    operations = circuit.operations
    gates = [(operations[index], ir_index) for index, _, ir_index in sweep.noise]
    checked = checked_gate = None
    for instr, _ in gates:
        if instr.params is not checked or instr.gate_id != checked_gate:
            if not _plain_noise_gate(instr):
                only = copy.copy(circuit)
                only.operations = [gate for gate, _ in gates]
                rng_state = np.random.get_state()
                try:
                    Program._build_ir([only], 1)
                finally:
                    np.random.set_state(rng_state)
                break
            checked, checked_gate = instr.params, instr.gate_id
    rows = _noise_rows(gates, sweep.dimension, sweep.num_qudits)
    probes = _noise_probes(rows[5], rows[2], rows[3])
    # One row per gate, except a gate with class keys, which has a row per subgroup of its split.
    gate_rows = np.array(rows[9], dtype=np.int64)
    instruction = np.array([index for index, _, _ in sweep.noise], dtype=np.int64)[gate_rows]
    before = np.array([ops for _, ops, _ in sweep.noise], dtype=np.int64)[gate_rows]
    return _Noise(rows, probes, instruction, (before - 1)[probes[4]])


def _gauge_shifts(cptr, ctgt, cval, row_ptr, row_tgt, row_val, d: int) -> np.ndarray:
    """
    Marks the unit-fault rows that are a scalar multiple of the column of one gauge event.

    Such a fault changes no law (see `MagicModel`). The columns and the non-empty rows are
    scaled to a leading 1 and hashed (`sdim.dem._line_hashes`). The column hashes form a small
    lookup table. Each row looks up its hash there, and a row that hits is checked entry by entry
    against the columns with that hash. The cost is linear in the entries of the rows, plus
    log(columns) per row for the lookup.

    Args:
        cptr, ctgt, cval: The non-empty gauge columns over the targets and axes, as CSR. With
            compression these hold one column of every class of columns that are equal up to a
            scalar, which is all the test needs.
        row_ptr, row_tgt, row_val: The unit-fault rows over the same indices, as CSR.
        d (int): The prime dimension.

    Returns:
        np.ndarray: One bool per row.
    """
    n_cols = len(cptr) - 1
    row_sizes = np.diff(row_ptr)
    out = np.zeros(len(row_sizes), dtype=bool)
    if n_cols == 0 or not row_sizes.any():
        return out
    col_val, _ = _scale_lines(cptr, cval, d)
    keep = row_sizes > 0
    rows = np.flatnonzero(keep)
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(row_sizes[rows], out=ptr[1:])
    scaled, _ = _scale_lines(ptr, row_val, d)
    col_hash = _line_hashes(cptr, ctgt, col_val)
    row_hash = _line_hashes(ptr, row_tgt, scaled)
    # The lookup table: the distinct column hashes, sorted, and one column for each.
    table, first = np.unique(col_hash, return_index=True)
    slot = np.minimum(np.searchsorted(table, row_hash), len(table) - 1)
    hit = np.flatnonzero(table[slot] == row_hash)
    if len(hit) == 0:
        return out
    col = first[slot[hit]]
    sizes = row_sizes[rows[hit]]
    same = sizes == np.diff(cptr)[col]
    a = _segments(ptr[hit[same]], sizes[same])
    b = _segments(cptr[col[same]], sizes[same])
    ok = np.zeros(len(hit), dtype=bool)
    if len(a):
        equal = (row_tgt[a] == ctgt[b]) & (scaled[a] == col_val[b])
        owner = np.repeat(np.arange(int(same.sum())), sizes[same])
        ok[same] = np.bincount(owner, weights=~equal, minlength=int(same.sum())) == 0
    if not ok.all():
        # A hash collision (never seen in practice): check the row against every column with its hash.
        cols_of: dict = {}
        for c, h in enumerate(col_hash.tolist()):
            cols_of.setdefault(h, []).append(c)
        for i in np.flatnonzero(~ok).tolist():
            j = int(hit[i])
            line = (row_tgt[ptr[j]:ptr[j + 1]].tolist(), scaled[ptr[j]:ptr[j + 1]].tolist())
            ok[i] = any(line == (ctgt[cptr[c]:cptr[c + 1]].tolist(), col_val[cptr[c]:cptr[c + 1]].tolist())
                        for c in cols_of[int(row_hash[j])])
    out[rows[hit[ok]]] = True
    return out


@dataclass(eq=False)
class MagicModel:
    """
    The extended detector error model of a noisy Clifford+T circuit, as flat arrays.

    It holds the analysis of the circuit, the fault table and the mechanisms. This is what an
    exact sampler and a first-order model for decoders are built from.

    The fault table. A row is one unit fault, or one merged line of unit faults. Row r stores

    - f: its shift of the detectors and observables, entries f_ptr[r]:f_ptr[r + 1] of f_target
      and f_value. This is the generator that `sdim.dem` gives.
    - tau: its shift of the axes of the later T gates, entries tau_ptr[r]:tau_ptr[r + 1] of
      tau_axis and tau_value. A fault lists only the axes it rotates.

    Both are CSR arrays of int64 with indices in increasing order and values in [1, d). The
    quadratic Pauli term of a fault is not stored. It is M_g = lam sigma_g T_g**2 / 2 of the
    totals T_g = sum of tau over all fired faults (section 4 of `MAGIC.md`), so it has cross
    terms between the faults of one shot and is only defined per shot. `law` and `MagicAnalysis.law`
    compute it from the totals with one product per rotated axis.

    The mechanisms. Mechanism m fires with probability probability[m], independently of the
    others, and has the rows generator_ptr[m]:generator_ptr[m + 1] as its generators.

    - A subgroup mechanism (table_index[m] = -1) adds a_1 row_1 + a_2 row_2 + ... to the totals
      (F, T), with each a_j uniform on Z_d. Its generators are its non-empty rows.
    - A table mechanism (a gate with `pauli_probs` or `prob_dist`) has one row per coordinate of
      its table tables[table_index[m]], X then Z on each qudit, empty or not. With probability
      table.probabilities[k] it adds sum_j table.coefficients[k, j] row_j.

    The mechanisms, their order, their probabilities and their names are those of
    `DetectorErrorModel.from_circuit(circuit, merge)`, with (f, tau) in place of the generator.
    On a circuit without T gates every tau is empty and the model is that detector error model.
    With `merged`, mechanisms with one generator on the same line of (f, tau) are one mechanism,
    scaled so that the first entry of the row is 1, and they come before the other mechanisms.

    Gauge shifts. A unit fault whose row (f, tau) is a scalar multiple of the column of one
    gauge event (the entries of `zeta` and `kappa` of that event, before the compression) acts
    as a multiple of a Z right after a preparation, a Z right after an `M` or an X right after
    an `M_X`. It changes no outcome, alone or together with other faults, although its f and tau
    are not zero. Such a row is stored as an empty row, so a mechanism does not list it as a
    generator, and a mechanism with no other row is left out. A Z fault right before an `M` and
    an X fault right before an `M_X` are of this kind. `num_gauge_shifts` counts them.

    Attributes:
        analysis (MagicAnalysis): The analysis of the circuit without its noise.
        merged (bool): Whether mechanisms on one line were merged.
        probability (np.ndarray): float64, the firing probability of each mechanism.
        generator_ptr (np.ndarray): The rows of each mechanism.
        table_index (np.ndarray): Index in `tables` of the table of each mechanism, or -1.
        tables (list): The distinct `sdim.dem.PauliTable` objects.
        f_ptr, f_target, f_value (np.ndarray): f of each row over the targets (detector j, or
            `num_detectors` plus an observable index).
        tau_ptr, tau_axis, tau_value (np.ndarray): tau of each row over the axes.
        fault_gate (np.ndarray): The noise gate (an index in the `noise_*` arrays) of the unit
            fault of each row. For a merged line, the first gate on the line.
        fault_qudit (np.ndarray): The qudit of that unit fault.
        fault_kind (np.ndarray): 0 for a unit X fault and 1 for a unit Z fault.
        source_ptr, source_gate (np.ndarray): The noise gates that each mechanism came from,
            entries source_ptr[m]:source_ptr[m + 1] of source_gate, in circuit order.
        noise_instruction (np.ndarray): Index in `circuit.operations` of every noise gate.
        noise_ir_index (np.ndarray): Its index among the instructions that are not the identity,
            the number in its name.
        noise_code (np.ndarray): 0, 1, 2 for N1 with channel 'd', 'f', 'p', 3 for N2, 4 and 5 for
            N1 and N2 with a table.
        noise_qudits (np.ndarray): Shape (gates, 2): the qudits of each gate, -1 for the second
            qudit of an N1.
        num_gauge_shifts (int): Number of unit faults that were found to be gauge shifts.
    """

    analysis: MagicAnalysis
    merged: bool
    probability: np.ndarray
    generator_ptr: np.ndarray
    table_index: np.ndarray
    tables: list
    f_ptr: np.ndarray
    f_target: np.ndarray
    f_value: np.ndarray
    tau_ptr: np.ndarray
    tau_axis: np.ndarray
    tau_value: np.ndarray
    fault_gate: np.ndarray
    fault_qudit: np.ndarray
    fault_kind: np.ndarray
    source_ptr: np.ndarray
    source_gate: np.ndarray
    noise_instruction: np.ndarray
    noise_ir_index: np.ndarray
    noise_code: np.ndarray
    noise_qudits: np.ndarray
    num_gauge_shifts: int

    @property
    def dimension(self) -> int:
        """The qudit dimension d."""
        return self.analysis.dimension

    @property
    def num_mechanisms(self) -> int:
        """Number of mechanisms."""
        return len(self.probability)

    @property
    def num_rows(self) -> int:
        """Number of rows of the fault table."""
        return len(self.f_ptr) - 1

    def _row(self, r) -> int:
        """Checks a row index and returns it as an int."""
        r = operator.index(r)
        if not 0 <= r < self.num_rows:
            raise IndexError(f"row {r} is out of range: the table has {self.num_rows} rows, 0 <= r < {self.num_rows}")
        return r

    def _mechanism(self, m) -> int:
        """Checks a mechanism index and returns it as an int."""
        m = operator.index(m)
        if not 0 <= m < self.num_mechanisms:
            raise IndexError(f"mechanism {m} is out of range: the model has {self.num_mechanisms} mechanisms, "
                             f"0 <= m < {self.num_mechanisms}")
        return m

    def f(self, r: int) -> dict:
        """
        The shift f of row r.

        Args:
            r (int): The row.

        Returns:
            dict: {target: value}, in increasing target order.

        Raises:
            IndexError: If r is not in [0, num_rows).
        """
        r = self._row(r)
        a, b = int(self.f_ptr[r]), int(self.f_ptr[r + 1])
        return dict(zip(self.f_target[a:b].tolist(), self.f_value[a:b].tolist()))

    def tau(self, r: int) -> dict:
        """
        The shift tau of row r on the axes of the later T gates.

        Args:
            r (int): The row.

        Returns:
            dict: {axis: value}, in increasing axis order. Empty for a fault that rotates nothing.

        Raises:
            IndexError: If r is not in [0, num_rows).
        """
        r = self._row(r)
        a, b = int(self.tau_ptr[r]), int(self.tau_ptr[r + 1])
        return dict(zip(self.tau_axis[a:b].tolist(), self.tau_value[a:b].tolist()))

    def rows(self, m: int) -> range:
        """
        The rows of mechanism m.

        Args:
            m (int): The mechanism.

        Returns:
            range: Its rows in the fault table.

        Raises:
            IndexError: If m is not in [0, num_mechanisms).
        """
        m = self._mechanism(m)
        return range(int(self.generator_ptr[m]), int(self.generator_ptr[m + 1]))

    def table(self, m: int):
        """
        The table of mechanism m.

        Args:
            m (int): The mechanism.

        Returns:
            sdim.dem.PauliTable: The table, or None for a subgroup mechanism.

        Raises:
            IndexError: If m is not in [0, num_mechanisms).
        """
        k = int(self.table_index[self._mechanism(m)])
        return None if k < 0 else self.tables[k]

    def source(self, m: int) -> str:
        """
        The name of mechanism m, as `sdim.dem` writes it.

        Args:
            m (int): The mechanism.

        Returns:
            str: The names of its noise gates joined by "+", such as "N1[d]@3:q0+N2@7:q0,q1".

        Raises:
            IndexError: If m is not in [0, num_mechanisms).
        """
        m = self._mechanism(m)
        names = []
        for i in self.source_gate[int(self.source_ptr[m]):int(self.source_ptr[m + 1])].tolist():
            code = int(self.noise_code[i])
            names.append(_noise_source(code, "dfp"[code] if code < 3 else "", int(self.noise_ir_index[i]),
                                       int(self.noise_qudits[i, 0]), int(self.noise_qudits[i, 1])))
        return "+".join(names)

    def fault(self, m: int, coefficients) -> tuple:
        """
        The rows (f, tau) of one fault of mechanism m.

        Args:
            m (int): The mechanism.
            coefficients: One integer per row of the mechanism: the a_j of a subgroup mechanism,
                or a row of the coefficients of its table.

        Returns:
            tuple: (f, tau), the sums of the rows times their coefficients, as dicts.

        Raises:
            IndexError: If m is not in [0, num_mechanisms).
            TypeError: If a coefficient is not an integer (a Python or NumPy integer).
            ValueError: If the number of coefficients is not the number of rows.
        """
        rows = self.rows(m)
        if len(coefficients) != len(rows):
            raise ValueError(f"mechanism {m} has {len(rows)} rows, but {len(coefficients)} coefficients were given")
        values = []
        for j, c in enumerate(coefficients):
            try:
                values.append(operator.index(c))
            except TypeError:
                raise TypeError(f"coefficient {j} of mechanism {m} is {c!r} of type {type(c).__name__}, "
                                "but coefficients must be integers") from None
        d = self.dimension
        f, tau = {}, {}
        for r, c in zip(rows, values):
            _add_row(f, self.f(r), c, d)
            _add_row(tau, self.tau(r), c, d)
        return f, tau

    def totals(self, faults) -> tuple:
        """
        The totals (F, T) of a set of fired faults (section 4 of `MAGIC.md`).

        Args:
            faults: Pairs (mechanism, coefficients) as `fault` takes them. A mechanism can
                appear more than once, for a set that no single shot produces.

        Returns:
            tuple: (F, T) as dicts {target: value} and {axis: value}. The order of the faults
                does not enter.

        Raises:
            IndexError: If a mechanism is not in [0, num_mechanisms).
            TypeError: If a coefficient is not an integer.
            ValueError: If a mechanism gets a number of coefficients other than its number of rows.
        """
        d = self.dimension
        F, T = {}, {}
        for m, coefficients in faults:
            f, tau = self.fault(m, coefficients)
            _add_row(F, f, 1, d)
            _add_row(T, tau, 1, d)
        return F, T

    def law(self, faults) -> CosetLaw:
        """
        The exact law of the detectors and observables when exactly these faults fire.

        For one fault this is the single-fault law in closed form, equation (6.3) of `MAGIC.md`.

        Args:
            faults: Pairs (mechanism, coefficients) as `fault` takes them.

        Returns:
            CosetLaw: The offset and the coin space, see `MagicAnalysis.law`.

        Raises:
            IndexError: If a mechanism is not in [0, num_mechanisms).
            TypeError: If a coefficient is not an integer.
            ValueError: If a mechanism gets a number of coefficients other than its number of rows.
        """
        return self.analysis.law(*self.totals(faults))


def _build_model(analysis: MagicAnalysis, faults: tuple, merge: bool) -> MagicModel:
    """
    Builds the mechanisms and the fault table from the unit-fault rows of the sweep.

    This follows `sdim.dem._Compiled.mechanisms` step by step on flat arrays, with rows over the
    targets and the axes together, so that a circuit without T gates gives the mechanisms of
    `DetectorErrorModel.from_circuit`: the same gates are kept, the same lines are merged in the
    same order with the same floating point operations, and the other mechanisms follow in
    circuit order.

    Args:
        analysis (MagicAnalysis): The analysis.
        faults (tuple): What `_analyze` returns next to the analysis with `noise=True`.
        merge (bool): Merge mechanisms with one generator on the same line.

    Returns:
        MagicModel: The model.
    """
    noise, row_ptr, row_tgt, row_val, shift = faults
    d = analysis.dimension
    n_real = analysis.num_targets
    n_gates = len(noise.codes)
    start = noise.probe_start
    sizes = np.diff(row_ptr)
    sizes[shift] = 0
    nonempty = sizes > 0
    count = np.diff(start)
    has_table = _CODE_TABLE[noise.code_arr]
    prob = np.array(noise.prob, dtype=np.float64)
    pi = np.array(noise.pi, dtype=np.float64)
    if n_gates:
        # Every noise gate has at least one probe, so reduceat sees no empty segment.
        rank = np.add.reduceat(nonempty.astype(np.int64), start[:-1])
    else:
        rank = np.zeros(0, dtype=np.int64)
    keep = (rank > 0) & ~(prob <= 0.0)
    # A table gate with an empty row is seen only if a row of its table has a non-zero coefficient
    # on a row that is not empty. Looked up once per table and pattern of empty rows.
    seen_rows: dict = {}
    tables = noise.tables
    for i in np.flatnonzero(keep & has_table & (rank < count)).tolist():
        pattern = tuple(nonempty[start[i]:start[i + 1]].tolist())
        key = (id(tables[i]), pattern)
        seen = seen_rows.get(key)
        if seen is None:
            seen = seen_rows[key] = bool(tables[i].coefficients[:, np.array(pattern)].any())
        keep[i] = seen

    if merge:
        ones = np.flatnonzero(keep & (rank == 1) & ~has_table)
        higher = np.flatnonzero(keep & ((rank > 1) | has_table))
    else:
        ones = np.zeros(0, dtype=np.int64)
        higher = np.flatnonzero(keep)

    # Lines: the one non-empty row of each rank-1 gate, scaled to a leading 1 and grouped.
    hits = np.flatnonzero(nonempty)
    nonempty_probe = np.full(n_gates, -1, dtype=np.int64)
    nonempty_probe[noise.probe_gate[hits]] = hits
    probes = nonempty_probe[ones]
    line_sizes = sizes[probes]
    entries = _segments(row_ptr[probes], line_sizes)
    ltgt, lval = row_tgt[entries], row_val[entries]
    lptr = np.zeros(len(ones) + 1, dtype=np.int64)
    np.cumsum(line_sizes, out=lptr[1:])
    lval, _ = _scale_lines(lptr, lval, d)
    group = _line_groups(lptr, ltgt, lval)
    # Groups are numbered in order of first appearance, so `first` is increasing.
    _, first = np.unique(group, return_index=True)
    n_lines = len(first)
    line_prob = pi[ones[first]].tolist()
    later = np.flatnonzero(np.arange(len(group), dtype=np.int64) != first[group]) if n_lines else first
    pi_ones = pi[ones]
    for j, g in zip(later.tolist(), group[later].tolist()):
        line_prob[g] = _merge_pair(line_prob[g], float(pi_ones[j]))
    by_group = np.argsort(group, kind="stable")
    line_entries = _segments(lptr[first], line_sizes[first])

    # The other mechanisms: the non-empty rows of a subgroup gate, every row of a table gate.
    other = _segments(start[higher], count[higher])
    other = other[has_table[noise.probe_gate[other]] | nonempty[other]]
    other_entries = _segments(row_ptr[other], sizes[other])
    generators = np.where(has_table[higher], count[higher], rank[higher])

    row_probe = np.concatenate((probes[first], other))
    n_rows = len(row_probe)
    tgt = np.concatenate((ltgt[line_entries], row_tgt[other_entries]))
    val = np.concatenate((lval[line_entries], row_val[other_entries]))
    ptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.concatenate((line_sizes[first], sizes[other])), out=ptr[1:])
    # Split each row at the first axis. Its entries are sorted, so f comes first.
    real = tgt < n_real
    below = np.zeros(len(tgt) + 1, dtype=np.int64)
    np.cumsum(real, out=below[1:])
    f_ptr = below[ptr]
    tau_ptr = ptr - f_ptr

    generator_ptr = np.zeros(n_lines + len(higher) + 1, dtype=np.int64)
    np.cumsum(np.concatenate((np.ones(n_lines, dtype=np.int64), generators)), out=generator_ptr[1:])
    source_ptr = np.zeros(n_lines + len(higher) + 1, dtype=np.int64)
    np.cumsum(np.concatenate((np.bincount(group, minlength=n_lines), np.ones(len(higher), dtype=np.int64))),
              out=source_ptr[1:])
    table_index = np.full(n_lines + len(higher), -1, dtype=np.int64)
    distinct: dict = {}
    model_tables = []
    for position, i in zip(np.flatnonzero(has_table[higher]).tolist(), higher[has_table[higher]].tolist()):
        k = distinct.get(id(tables[i]))
        if k is None:
            k = distinct[id(tables[i])] = len(model_tables)
            model_tables.append(tables[i])
        table_index[n_lines + position] = k

    return MagicModel(
        analysis=analysis, merged=bool(merge),
        probability=np.concatenate((np.array(line_prob, dtype=np.float64), pi[higher])),
        generator_ptr=generator_ptr, table_index=table_index, tables=model_tables,
        f_ptr=f_ptr, f_target=tgt[real], f_value=val[real],
        tau_ptr=tau_ptr, tau_axis=tgt[~real] - n_real, tau_value=val[~real],
        fault_gate=noise.probe_gate[row_probe], fault_qudit=noise.probe_qudit[row_probe],
        fault_kind=noise.probe_kind[row_probe],
        source_ptr=source_ptr, source_gate=np.concatenate((ones[by_group], higher)),
        noise_instruction=noise.instruction, noise_ir_index=np.array(noise.ir_index, dtype=np.int64),
        noise_code=noise.code_arr, noise_qudits=np.stack((noise.q0_arr, noise.q1_arr), axis=1).reshape(-1, 2),
        num_gauge_shifts=int(shift.sum()))


def model(circuit: Circuit, *, merge: bool = True, compress: bool = True) -> MagicModel:
    """
    Builds the extended detector error model of a noisy Clifford+T circuit.

    The circuit is analyzed as `analyze` does it, and in the same backward sweep every noise gate
    gets its unit faults read: for an X and a Z fault right after the gate, on each of its
    qudits, the shift f of the detectors and observables and the shift tau of the axes of the
    later T gates. `N1` and `N2` are read with every channel that `sdim.dem` reads, by the same
    code: the channels 'd', 'f' and 'p', two-qudit depolarizing noise, `pauli_probs` tables and
    `prob_dist`. See `MagicModel` for the result and for the faults that are left out as gauge
    shifts.

    On a circuit without T gates the model holds the mechanisms of
    `DetectorErrorModel.from_circuit(circuit, merge)`: the same mechanisms in the same order,
    with the same generators, probabilities and names.

    Cost. The analysis costs what `analyze` costs. The fault table adds the entries of its
    rows: time and memory are linear in the number of noise gates plus the pairs (detector or
    axis, unit fault) that meet. Nothing depends on d, and no array has two circuit-sized
    dimensions.

    Args:
        circuit (Circuit): The noisy circuit.
        merge (bool): Merge mechanisms with one generator that act on the same line of (f, tau),
            as `DetectorErrorModel.merge_lines` does for detector error models. The law of a
            fault set depends on the summed rows only, so this is exact. Defaults to True.
        compress (bool): As in `analyze`. Defaults to True.

    Returns:
        MagicModel: The model.

    Raises:
        MagicCircuitError: As `analyze` raises.
        ValueError: As `analyze` raises, and for a noise gate as
            `DetectorErrorModel.from_circuit` raises: an unknown N1 noise channel, a
            `pauli_probs` table or a `prob_dist` that is not valid, or a probability above the
            fully mixing value.
        IndexError: If a gate acts on a qudit outside the circuit.
        TypeError: If `circuit` is not a `Circuit`.
    """
    with _gc_paused():
        analysis, faults = _analyze(circuit, compress, noise=True)
        return _build_model(analysis, faults, merge)

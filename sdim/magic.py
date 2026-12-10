"""
Analysis of qudit Clifford+T circuits: the extended detector error model for odd prime d.

`analyze` takes a circuit with `T` and `T_INV` gates next to the Clifford gates, measurements,
resets, detectors and observables of sdim, and builds the sparse model of
`sdim/tableau/MAGIC.md`. The note has the theory, the proofs and the numerical checks. This
module is its implementation, and it uses the note's names.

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

## Cost

Write G for the gates, N for the T gates, n for the detectors and observables, and P for the
number of pairs (target, gate) where the backward propagated detector or axis has a component
on a qudit of the gate.

- Sweep: O(G + P) time. Memory is the live maps plus the output rows.
- Compression: one hash per gauge column, then an elimination over the distinct columns. The
  elimination costs the fill it meets, at most (distinct columns) x (rank) x (column length).
- Determinism test: (D2) costs the sum over the pairs (axis g, detector j) with `img[g, j] != 0`
  of the length of `kappa_g`, and (D1) the sum of its square, each times a log for a sort.
- Nothing depends on d. Every stored number is a residue below d < 2**31, a product of two
  residues is reduced at once, and inverses come from `pow(a, -1, d)` or one modular power.
  There is no table indexed by a residue and no array with two circuit-sized dimensions.

The sweep is a numba kernel. The compression and the determinism test are NumPy code on flat
arrays, apart from the elimination over the distinct gauge columns, which is a Python loop over
dicts.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ._jit import _kernel
from .circuit import Circuit
from .dem import (_M, _M_X, _MUL, _N1, _N2, _RESET, _TWO_QUDIT_FRAME_GATES, _detector_coefficients, _frame_qudits,
                  _gc_paused, _is_prime, _line_groups, _mod_inverse, _plain_int, _scale_lines, _segments)
from .program import Program

__all__ = ["MagicAnalysis", "MagicCircuitError", "analyze"]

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
    describes the noiseless circuit and the objects that every fault law is built from.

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


def _analyze(circuit: Circuit, compress: bool, check: bool = True) -> MagicAnalysis:
    """
    `analyze` without the garbage collector pause. With `check=False` a circuit with random
    detectors or observables is not refused: its objects are returned, with c_j in place of
    r_j for the random ones, for tests that compare the objects themselves.
    """
    sweep = _Sweep(circuit)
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
    sizes = np.diff(ptr[n_axes:])
    live = np.flatnonzero(sizes > 0)
    cptr = np.zeros(len(live) + 1, dtype=np.int64)
    np.cumsum(sizes[live], out=cptr[1:])
    ctgt = tgt[end:]
    cval = val[end:]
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
    return MagicAnalysis(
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

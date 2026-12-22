"""
Analysis of qudit Clifford+T circuits: the extended detector error model for prime q.

`analyze` takes a circuit with `T` and `T_INV` gates next to the Clifford gates, measurements,
resets, detectors and observables of sdim, and builds the sparse model of
`sdim/tableau/MAGIC.md`. `model` does the same for a noisy circuit and adds the fault table and
the mechanisms of its noise gates. The note has the theory, the proofs and the numerical
checks. This module is its implementation, and it uses the note's names.

## The accepted class

A circuit is accepted when both of the following hold:

1. The T gates commute. The axis of a `T` or `T_INV` gate is the Z of its qudit pushed forward
   through the later Clifford gates. Every pair of axes must commute. When they do not, runs of
   gates about one axis that multiply to a Clifford gate are merged into it first, as xtim does
   (section 17 of the note), unless a fault between two of them fails to commute with their axis.
   So `T; H; T; T_INV` on one qudit is accepted, with the last two gates merged away.
2. Every detector and observable is deterministic without noise. The test is on the real
   circuit, T gates included (conditions (D1) and (D2) of section 7 of the note). The test of
   `sdim.dem` on the circuit without its T gates is not the right one: an accepted circuit can
   fail it.

Anything else is refused with a `MagicCircuitError`, a `ValueError` whose message starts with
its name: `UNSUPPORTED_DIMENSION`, `NONCOMMUTING_T_GATES`, `FAULT_BETWEEN_MERGED_GATES`,
`NONDETERMINISTIC_DETECTOR` or `UNSUPPORTED_GATE`. Paulis controlled by measurement records
(`CNOT rec[-1] q` and the like) are accepted, as coherent gates of the deferred circuit
(section 18 of the note).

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

The axes are kept in chain form (section 15 of the note). The `T` and `T_INV` gates of one qudit,
cut at its `RESET`s, form a chain, and the sweep reads the virtual record of each gate also on the
next gate of its chain with coefficient -1. So the rows tau of a fault, the gauge row kappa and
the phase b of an axis come out as differences along the chain, and the per-axis rows are their
prefix sums. On a qudit that is checked many times, with a `T_INV` before and a `T` after each
check, the chain rows have one entry where the per-axis rows have one per later gate or per earlier
check, and the law of a fault set reads only the stretches of the chains whose totals change
(`MagicAnalysis.axis_parent`, `MagicAnalysis.kappa`, `MagicModel.tau`).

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
the coin space over F_q (section 6). The quadratic Pauli term of the note is a function of T,
so it is computed there and not stored per fault.

## Sampling

`compile_sampler(circuit, seed=...)` returns a `MagicSampler`, which draws the detectors and
observables of a noisy circuit exactly (equation (6.4) of the note), as shifts from their
noiseless values:

```python
from sdim.magic import compile_sampler

sampler = compile_sampler(circuit, seed=5)
detectors, observables = sampler.sample(10_000)
```

The faults of a shot come from the walk of `sdim.dem.CompiledDemSampler`, with its seeding and
threads. A shot adds the rows f and tau of its faults, and for each axis with a non-zero total
T_g it draws the coins of the gauge columns of kappa_g and adds the rotation term. On a circuit
whose faults rotate no axis the rows are those of `CompiledDemSampler` for the same seed. This
holds on the default stream: SDIM_DEM_CHAIN=1 changes the rows of `CompiledDemSampler` and not
those of the sampler here.

## Export and the decoder model

`model.to_dem()`, or `to_dem(circuit)`, returns a `MagicDetectorErrorModel`: the mechanisms of
the model exactly, in residue form, with the sign, the phase b_g and the rows img_g and kappa_g of
every axis. Its `law`, `sample` and `compile_sampler` give what the `MagicModel` gives, and its
text form (`str`, `from_text`, `write_to_file`, `read_from_file`) reads back to an equal object.

`to_generator_lines(approximate=True)` of either object is the first-order decoder model: for each
mechanism, one line per basis vector of the smallest span of the outcomes of its faults (section
6.6 of the note), each line with the mechanism's probability. The result is the
`GeneratorLineModel` of `sdim.dem`, so the decoders of shepherd take it as they take a detector
error model. Its lines contain the support of every fault and do not keep its law, so it is for
decoding only. Sampling always uses the exact form.

```python
from sdim.magic import MagicDetectorErrorModel, to_dem
from shepherd.decoders.union_find import QuditUnionFindDecoder

dem = to_dem(circuit)
assert MagicDetectorErrorModel.from_text(str(dem)) == dem
decoder = QuditUnionFindDecoder().compile_decoder_for_dem(dem.to_generator_lines(approximate=True))
detectors, observables = dem.sample(10_000, seed=5)
predictions = decoder.decode_shots(detectors)
```

## Cost

Write G for the gates, N for the T gates, n for the detectors and observables, and P for the
number of pairs (target, gate) where the backward propagated detector or axis has a component
on a qudit of the gate.

- Sweep: O(G + P) time. Memory is the live maps plus the output rows. P counts the chain targets
  (section 15 of the note): never more than twice the pairs of the per-axis form, and a bounded
  number per gate on a qudit that is checked many times.
- Compression: one hash per gauge column, then an elimination over the distinct columns. The
  elimination costs the fill it meets, at most (distinct columns) x (rank) x (column length).
- Determinism test: (D2) costs the sum over the pairs (run of equal axes with a net sign, detector
  j) with `img[g, j] != 0` of the length of `kappa_g`, and (D1) the sum of its square, each times a
  log for a sort. Runs whose signs add up to 0 mod q (a `T` and the `T_INV` that undoes it) cost
  nothing.
- Fault table: the sweep also costs the pairs (detector or axis, unit fault) that meet, and
  the table is linear in its entries, in time and in memory.
- Export: `to_dem` shares the arrays of the model and writes one name per mechanism. The text
  form and `from_text` are linear in the entries of the model, and `from_text` sorts the entries
  of each row.
- Decoder model: per mechanism with r rows whose rotated live axes touch K gauge columns, the
  basis rule of `DetectorErrorModel.to_generator_lines` on at most r + r (r + 1) / 2 + r K
  generators. Linear in the mechanisms when their sizes are bounded.
- Sampler: compiling is linear in the rows and entries of the fault table and the entries of
  img and kappa, plus the entries of the rows kappa' of section 15.4 that it writes. A shot costs
  the walk of `sdim.dem` and the entries of its fired generators, a sort of the chain positions
  they touch, and for each term of section 15.3 the entries of its rows kappa' and img. The
  restarts of the rows kappa' are chosen along each chain so that the row of each run that can
  be a term (its row img is not empty) has at most one entry more than the per-axis row kappa_g
  of the run. The other runs get an empty row.
- Nothing depends on q. Every stored number is a residue below q < 2**31, a product of two
  residues is reduced at once, and inverses come from `pow(a, -1, q)` or one modular power.
  There is no table indexed by a residue and no array with two circuit-sized dimensions.

The sweep is a numba kernel. The compression and the determinism test are NumPy code on flat
arrays, apart from the elimination over the distinct gauge columns, which is a Python loop over
dicts.
"""

from __future__ import annotations

import copy
import json
import math
import operator
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ._lazy_jit import _kernel, njit
from ._random import unread_draws
from . import _magic_qubit
from ._magic_gates import DECOMPOSITIONS, decompose
from .gatedata import signed_t_weight, t_phase_order
from .circuit import Circuit, CircuitInstruction
from .dem import (_CODE_TABLE, _LINE_BATCH, _M, _M_X, _MUL, _N1, _N2, _NO_TABLES, _RESET, _SAMPLE_CHUNK, _SURROGATE_PAIR,
                  _TWO_QUDIT_FRAME_GATES, DetectorErrorModel, ErrorMechanism, GeneratorLineModel, PauliTable,
                  _BlockStream, _canonical_line, _detector_coefficients, _draw_blocks, _forced_shot, _frame_qudits,
                  _gc_paused, _hypothesis_terms, _is_prime, _line_groups, _line_hashes, _merge_pair, _mod_inverse,
                  _noise_probes, _noise_rows, _noise_source, _padded_labels, _plain_int, _plain_noise_gate,
                  _postselect_indices, _postselected, _read_probability, _sample_dtype, _sample_plan, _scale_lines,
                  _segments)
from ._magic_feedback import read as _feedback_ops
from ._magic_feedback import splice as _splice_feedback
from ._magic_feedback import insert_ops as _insert_ops
from .dem import _fired_rows, _join_fired, _native_magic_walk, _native_walk_plan, _no_fired
from ._sampling import _bit_packed_rows
from .program import Program

__all__ = ["CliffordCorrection", "CliffordCorrector", "CosetLaw", "ExactCorrection", "ExactCorrector", "Hypothesis",
           "InfidelityResult", "MagicAnalysis", "MagicCircuitError", "MagicCoins", "MagicDetectorErrorModel", "MagicLaw",
           "MagicLoop", "MagicModel", "MagicOperatorModel", "MagicSampler", "MagicStatus", "analyze",
           "compile_corrector", "compile_loop", "compile_sampler", "exact_correction", "model", "operator_model",
           "score_plain", "to_dem"]

_T, _T_INV = 23, 24
_CS, _CS_INV, _CCZ, _CH, _TPP, _TPP_INV, _SPP, _SPP_INV, _FEEDBACK = range(25, 34)
# The gates that `_Sweep` turns into Clifford gates and weighted T gates (sdim._magic_gates).
_DECOMPOSED = frozenset((_CS, _CS_INV, _CCZ, _CH, _TPP, _TPP_INV, _SPP, _SPP_INV))
_TWO_QUDIT_MAGIC = (_CS, _CS_INV, _CH)
# Op codes of the sweep that no instruction has: the Clifford P^a Z^b left by a merged run of T
# gates, and the Paulis X^(c m), Z^(c m) controlled by a record m (see `_magic_kernel`).
_DIAG, _FEEDBACK_X, _FEEDBACK_Z = 1000, 1001, 1002
# Kinds of gauge events, the values of `MagicAnalysis.gauge_kind`.
GAUGE_START, GAUGE_RESET, GAUGE_RECORD = 0, 1, 2
_GAUGE_NAMES = ("start", "reset", "record")
# The determinism test expands at most about this many (detector, column, column) terms at once.
_PAIR_CHUNK = 1 << 22
# A sampler makes its plan for whole blocks once it has drawn this many shots per mechanism.
_LANE_SHOTS = 100
_MAX_DIMENSION = 2 ** 31 - 1


class MagicCircuitError(ValueError):
    """
    A circuit that `sdim.magic` refuses.

    The message starts with the name of the refusal, which is also in `code`:

    - `UNSUPPORTED_DIMENSION`: q is composite or not below 2**31.
    - `NONCOMMUTING_T_GATES`: two T or T_INV gates have axes that do not commute, after the
      gates about one axis are merged (section 17 of the note). `gates` holds their two
      instruction indices.
    - `FAULT_BETWEEN_MERGED_GATES`: the axes would commute after merging, but a noise gate
      between two gates about one axis can fire a fault that does not commute with that axis, so
      the two gates cannot be merged. `gates` holds the instruction indices of the two gates and
      `noise_gates` that of the noise gate.
    - `NONDETERMINISTIC_DETECTOR`: a detector or observable is random without noise. `targets`
      holds the names (D0, L1, ...) of all of them.
    - `UNSUPPORTED_GATE`: a gate that sdim.magic has no decomposition for yet. `gates` holds its
      instruction index.

    `twirl_class` is the class of xtim's `XtimTwirlRefusal` for the same circuit at q = 2:
    `OUTSIDE_T_DEPTH_1` for `NONCOMMUTING_T_GATES`, `NONCOMMUTING_MAGIC` for
    `FAULT_BETWEEN_MERGED_GATES`, and None for the other codes, which xtim's twirl sampler does
    not refuse by a twirl class.

    Args:
        code (str): The name of the refusal.
        message (str): The rest of the message.
        gates (tuple): Instruction indices of the two gates, for `NONCOMMUTING_T_GATES` and
            `FAULT_BETWEEN_MERGED_GATES`, or of the gate, for `UNSUPPORTED_GATE`, or of the T gates
            whose axes the refused decisions read, for `QUBIT_ROTATED_DECISION`.
        targets (tuple): Names of the random detectors and observables, for
            `NONDETERMINISTIC_DETECTOR`.
        noise_gates (tuple): Instruction index of the noise gate, for
            `FAULT_BETWEEN_MERGED_GATES`.
    """

    def __init__(self, code: str, message: str, gates: tuple = (), targets: tuple = (), noise_gates: tuple = ()):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.gates = gates
        self.targets = targets
        self.noise_gates = noise_gates
        self.twirl_class = _TWIRL_CLASS.get(code)


# The class of xtim's XtimTwirlRefusal that matches each code (MAGIC.md section 8).
_TWIRL_CLASS = {"NONCOMMUTING_T_GATES": "OUTSIDE_T_DEPTH_1", "FAULT_BETWEEN_MERGED_GATES": "NONCOMMUTING_MAGIC"}


@dataclass(eq=False)
class MagicAnalysis:
    """
    The sparse model of an accepted Clifford+T circuit (sections 5 and 7 of `MAGIC.md`).

    Targets are the detectors, in circuit order, followed by the observables: target j is
    detector j for j < `num_detectors` and observable j - `num_detectors` otherwise. Axis g
    belongs to the g-th rotation in circuit order: a `T` or `T_INV` gate, or a weighted T gate of
    a gate that `sdim._magic_gates` decomposes (`CS`, `CCZ`, ...), whose instruction it names. All sparse rows are stored as CSR
    arrays of int64 with entries in increasing column order and values in [1, q).

    Attributes:
        dimension (int): The qudit dimension q, a prime.
        num_qudits (int): Number of qudits of the circuit.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of logical observables.
        detector_labels (list): Labels of the detectors, as `sdim.dem` reads them.
        observable_labels (list): Labels of the observables.
        lam (int): 6 times the cubic coefficient of T: 2 at q = 3 and 1 for q >= 5.
        axis_instruction (np.ndarray): Index in `circuit.operations` of the gate of each axis.
        axis_qudit (np.ndarray): Qudit of that gate.
        axis_sign (np.ndarray): The weight w_g of each axis: +1 for `T` and -1 for `T_INV`. An axis
            of a decomposed gate (CS, CCZ, CH, TPP, ...) or of merged gates is the rotation T^w about
            its axis, and w_g is its weight as a signed residue in (-W/2, W/2], W = 9 at q = 3 and
            q otherwise (section 16 of the note). `axis_weight` gives it as a residue in [0, W).
        axis_phase (np.ndarray): b_g, the phase of the backward propagated axis in Weyl form.
        img_ptr, img_target, img_value (np.ndarray): img_g = [o_j, v_g] as CSR rows over targets.
            It is the response of target j to a unit Z fault right after gate g.
        kappa_ptr, kappa_column, kappa_value (np.ndarray): The chain row of the gauge row of each
            axis over the gauge columns (section 15.1 of the note): kappa_g minus kappa of its
            parent, or kappa_g for an axis without a parent. `kappa(g)` returns kappa_g, the sum
            of the chain rows of g and the axes before it on its chain.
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
        axis_parent (np.ndarray): The previous `T` or `T_INV` gate on the same qudit with no
            `RESET` of the qudit in between, the parent of the axis in its chain, or -1.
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
    axis_parent: np.ndarray = None
    _sweep: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.axis_parent is None:
            self.axis_parent = np.full(len(self.axis_sign), -1, dtype=np.int64)

    @property
    def num_axes(self) -> int:
        """Number of axes: one per `T` or `T_INV` gate and per rotation of a decomposed or merged gate."""
        return len(self.axis_sign)

    @property
    def axis_weight(self) -> np.ndarray:
        """The weight w_g of each axis as a residue in [0, W), W = 8 at q = 2, 9 at q = 3 and q otherwise."""
        return self.axis_sign % _weight_modulus(self.dimension)

    @property
    def num_targets(self) -> int:
        """Number of detectors and observables together."""
        return self.num_detectors + self.num_observables

    @property
    def num_gauge_columns(self) -> int:
        """Number of gauge columns, the gauge qudits of the model."""
        return len(self.gauge_kind)

    @property
    def merged_gates(self) -> tuple:
        """
        The runs of T gates about one axis that became a Clifford gate before the analysis
        (section 17 of `MAGIC.md`), each as the instruction indices of its gates in circuit order.
        Empty when the gates commute as written, and then nothing was merged.
        """
        report = getattr(self._sweep, "merge_report", None)
        return report.folded if report is not None else ()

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

        It is the sum of the stored chain rows of g and of the axes before it on its chain
        (equation (15.1) of `MAGIC.md`), so it costs the length of the chain up to g.

        Args:
            g (int): The axis.

        Returns:
            dict: {gauge column: value}, in increasing column order.
        """
        return _true_kappa(self, operator.index(g))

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
        inverses over the gauge columns that the rotated axes touch. Nothing depends on q or on
        the size of the circuit.

        Args:
            F (dict): {target: value}. Values are taken mod q.
            T (dict): {axis: value}. Values are taken mod q.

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
    Raises unless q is a prime below 2**31. q = 2 is the qubit case of section 19 of `MAGIC.md`.

    Raises:
        MagicCircuitError: `UNSUPPORTED_DIMENSION`.
    """
    if d < 2 or not _is_prime(d):
        raise MagicCircuitError("UNSUPPORTED_DIMENSION", f"sdim.magic needs a prime dimension, and d = {d} is "
                                "not prime. T and T_INV are defined for primes only.")
    if d > _MAX_DIMENSION:
        raise MagicCircuitError("UNSUPPORTED_DIMENSION", f"sdim.magic needs d < 2**31, and d = {d} is larger. Its "
                                "arithmetic keeps a product of two residues in 62 bits.")


def _rotation_name(weight: int, d: int) -> str:
    """The name of T^weight in messages: T, T_INV, or T^w with w in [2, order - 2]."""
    order = 9 if d == 3 else 8 if d == 2 else d
    w = int(weight) % order
    return "T" if w == 1 else "T_INV" if w == order - 1 else f"T^{w}"


class _Sweep:
    """
    A circuit prepared for the backward sweep, and the sweep itself.

    The op list is the IR of `Program._build_ir` for the circuit without its noise gates, with
    one op put back for each `T` and `T_INV`. `instruction[i]` is the index in
    `circuit.operations` of op i. Targets 0 .. n_real - 1 are the detectors and observables, and
    target n_real + g is axis g.
    """

    @staticmethod
    def _parse(circuit: Circuit) -> tuple:
        """The op list of the circuit as written, its T gates, its noise gates and its targets."""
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
        # The chains of section 15.1 of the note: the previous T gate of each qudit since its last RESET.
        last_t: dict = {}
        t_parent = []
        # Paulis controlled by records (section 18 of the note): (position, instruction, ops) each.
        feedback, records_before, feedback_ops = [], 0, 0
        gate_data = circuit.gate_data

        # The name of each T op in messages: its gate, or its place in a decomposed gate, as xtim
        # names it ("T_INV (CS, rotation 2/3)").
        t_source = []

        def add_t(index, qudit, weight, source=None):
            t_before.append(len(kept))
            t_instr.append(index)
            t_qudit.append(qudit)
            t_sign.append(weight)
            t_parent.append(last_t.get(qudit, -1))
            last_t[qudit] = len(t_parent) - 1
            t_source.append(source or _rotation_name(weight, d))

        for index, instr in enumerate(circuit.operations):
            g = instr.gate_id
            q = instr.qudit_index
            if q is not None and not lo <= q < n_qudits and g not in (19, 20, 21):
                raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n_qudits} qudits")
            q2 = instr.target_index
            if q2 is not None and not lo <= q2 < n_qudits and (g in _TWO_QUDIT_FRAME_GATES or g == _N2
                                                                or g in _TWO_QUDIT_MAGIC):
                raise IndexError(f"a gate acts on qudit {q2}, but the circuit has {n_qudits} qudits")
            if g == 0:
                continue
            if g in _DECOMPOSED and instr.name not in DECOMPOSITIONS:
                raise MagicCircuitError("UNSUPPORTED_GATE", f"{instr.name} (instruction {index}) is not supported by "
                                        "sdim.magic yet.", gates=(index,))
            ir_index += 1
            if g == _FEEDBACK:
                ops = _feedback_ops(instr, records_before, n_qudits, d)
                feedback.append((len(kept) + len(t_before), index, ops))
                feedback_ops += len(ops)
            elif g == _N1 or g == _N2:
                # Noise gates take no part in the analysis. Their place is kept for the fault table.
                noise.append((index, len(kept) + len(t_before) + feedback_ops, ir_index))
                if g == _N2 and twice is None and q % n_qudits == q2 % n_qudits:
                    twice = (ir_index, q % n_qudits)
            elif g == _T or g == _T_INV:
                add_t(index, int(q) + n_qudits if q < 0 else int(q), 1 if g == _T else -1)
            elif g in _DECOMPOSED:
                # CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP and SPP_INV: Clifford gates and weighted T
                # gates on single qudits (section 16 of the note), all at this instruction index.
                if g == _CCZ:
                    qudits = tuple(instr.params["qudits"])
                elif q is not None:
                    qudits = (int(q) % n_qudits, int(q2) % n_qudits)
                else:
                    qudits = ()
                parts = decompose(instr.name, qudits, instr.params, d)
                rotations = sum(op[0] == "T" for op in parts)
                seen = 0
                for op in parts:
                    if op[0] == "T":
                        seen += 1
                        add_t(index, op[1], op[2], f"{_rotation_name(op[2], d)} ({instr.name}, rotation "
                                                    f"{seen}/{rotations})")
                    else:
                        kept.append(CircuitInstruction(gate_data, op[0], op[1], op[2], params=op[3] or {}))
                        kept_instr.append(index)
            else:
                if g == _RESET:
                    last_t.pop(int(q) % n_qudits, None)
                records_before += g == _M or g == _M_X
                kept.append(instr)
                kept_instr.append(index)

        stripped = copy.copy(circuit)
        stripped.operations = kept
        # _build_ir also draws one noise sample, which is not used.
        ir_array, _, detector_info = Program._build_ir([stripped], 1, rng=unread_draws())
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
            # Each T op carries its weight in t_sign (the kernel reads every T op the same way).
            gid, qa, qb, mul_a, mul_inv, instruction = _insert_ops(
                (gid, qa, qb, mul_a, mul_inv, kept_instr), t_before,
                (np.where(np.array(t_sign) > 0, _T, _T_INV), t_qudit, -1, 1, 1, t_instr))
        else:
            instruction = np.array(kept_instr, dtype=np.int64)
        if feedback:
            gid, qa, qb, mul_a, mul_inv, instruction = _splice_feedback(gid, qa, qb, mul_a, mul_inv, instruction,
                                                                        feedback, d)
        return (d, n_qudits, gid, qa, qb, mul_a, mul_inv, instruction, t_qudit, t_sign, t_instr, t_source, t_parent,
                noise, dets, obs, det_labels, obs_labels)

    def __init__(self, circuit: Circuit, merge: bool = False, fires=frozenset(), across=frozenset(),
                 written: tuple | None = None):
        # `written` is the `_parse` of the circuit, when the caller has it: the retry with merging
        # starts from the op list of the sweep as written.
        self.written = written if written is not None else self._parse(circuit)
        (d, n_qudits, gid, qa, qb, mul_a, mul_inv, instruction, t_qudit, t_sign, t_instr, t_source, t_parent, noise,
         dets, obs, det_labels, obs_labels) = self.written
        n_axes = len(t_sign)
        self.merge_report = None
        if merge:
            # Runs of T gates about one axis whose net weight is Clifford become that Clifford gate
            # (section 17 of the note). Called only when the gates as written do not commute.
            from ._magic_merge import merge as _merge
            merged = _merge(circuit, gid, qa, qb, mul_a, mul_inv, instruction, t_qudit, t_sign, t_instr, t_source,
                            noise, d, n_qudits, fires, across)
            gid, qa, qb, mul_a, mul_inv, instruction = merged[:6]
            t_qudit, t_sign, t_instr, t_source, t_parent, noise = merged[6:12]
            self.merge_report = merged.report
            n_axes = len(t_sign)
        n_ops = len(gid)

        # Records: the M and M_X outcomes in order, then one virtual record per T gate, read by its
        # axis. In the chain form the record of gate g is also read by the next gate of its chain
        # with coefficient -1, so that the target of an axis holds its chain row (section 15.1 of
        # the note).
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
        parent = np.array(t_parent, dtype=np.int64)
        child = np.full(n_axes, -1, dtype=np.int64)
        child[parent[parent >= 0]] = np.flatnonzero(parent >= 0)
        has_child = (child >= 0).astype(np.int64)
        rptr = np.zeros(n_recs + n_axes + 1, dtype=np.int64)
        rptr[1:n_recs + 1] = np.cumsum(np.bincount(inc_rec, minlength=n_recs))
        rptr[n_recs + 1:] = rptr[n_recs] + 1 + np.arange(n_axes, dtype=np.int64)
        real_tgt = np.array(inc_tgt, dtype=np.int64)[by_rec]
        real_coef = np.array(inc_coef, dtype=np.int64)[by_rec] % d
        rtgt = np.concatenate((real_tgt, n_real + np.arange(n_axes, dtype=np.int64)))
        rcoef = np.concatenate((real_coef, np.ones(n_axes, dtype=np.int64)))
        chain_rptr = rptr.copy()
        chain_rptr[n_recs + 1:] = rptr[n_recs] + np.cumsum(1 + has_child)
        axis_tgt = np.stack((n_real + np.arange(n_axes, dtype=np.int64), n_real + child), axis=1)
        axis_coef = np.stack((np.ones(n_axes, dtype=np.int64), np.full(n_axes, d - 1, dtype=np.int64)), axis=1)
        keep = np.stack((np.ones(n_axes, dtype=bool), has_child > 0), axis=1)
        self.chain_records = (chain_rptr, np.concatenate((real_tgt, axis_tgt[keep])),
                              np.concatenate((real_coef, axis_coef[keep])))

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
        self.axis_parent = parent
        self.axis_qudit = np.array(t_qudit, dtype=np.int64)
        self.axis_sign = np.array(t_sign, dtype=np.int64)
        self.axis_instruction = np.array(t_instr, dtype=np.int64)
        self.axis_source = list(t_source)
        # (instruction index, number of ops before it, index among the instructions that are not
        # the identity, which is the IR index of sdim.dem) of every noise gate, in circuit order.
        self.noise = noise

    def run(self, probe_op, probe_qudit, probe_kind, probe_dedupe=None, chains: bool = False, stop_probes: int = 0,
            stop_target: int = 0):
        """
        Sweeps backward and reads the probes.

        With `chains` the targets of the axes hold their chain rows (section 15.1 of the note):
        the record of a T gate is also read by the next gate of its chain with coefficient -1.
        Without it every axis target is its own axis, as in section 5.1.

        Probe k reads, right after op probe_op[k] (-1: at the start of the circuit), the response
        of every target to a unit fault on qudit probe_qudit[k]: an X fault for kind 0 and a Z
        fault for kind 1. For a target with component (x, z) on that qudit the response is z for
        kind 0 and -x for kind 1.

        With `probe_dedupe` (one flag per probe) a flagged probe is stored only if its response
        is not a scalar multiple of the response of a flagged probe read before it. Probes are
        read from the end of the circuit to its start, in the given order within one op.

        The probes k < stop_probes are checks: the sweep ends at the first one whose response holds
        a target t >= stop_target, as in `_magic_kernel`.

        Returns:
            tuple: (ptr, tgt, val, phase, rep). Probe k has the entries ptr[k]:ptr[k + 1] of tgt
                (targets in increasing order, axes after the detectors and observables) and val
                (values in [1, q)). phase[t] is the Weyl phase of target t at the start of the
                circuit. rep is as `_magic_kernel` returns it.
        """
        if probe_dedupe is None:
            probe_dedupe = np.zeros(len(probe_op), dtype=np.int64)
        probe_op = np.ascontiguousarray(probe_op, dtype=np.int64)
        visit = np.argsort(-probe_op, kind="stable")
        n_targets = self.num_detectors + self.num_observables + self.num_axes
        rptr, rtgt, rcoef = self.chain_records if chains else (self.rptr, self.rtgt, self.rcoef)
        return _magic_kernel(self.gid, self.qa, self.qb, self.mul_a, self.mul_inv, self.rec_of_op, rptr,
                             rtgt, rcoef, visit, probe_op,
                             np.ascontiguousarray(probe_qudit, dtype=np.int64),
                             np.ascontiguousarray(probe_kind, dtype=np.int64),
                             np.ascontiguousarray(probe_dedupe, dtype=np.int64), self.dimension, self.num_qudits,
                             n_targets, stop_probes, stop_target, 1)


@_kernel(nogil=True)
def _magic_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit,
                  probe_kind, probe_dedupe, d, n_qudits, n_targets, stop_probes=0, stop_target=0, class_limit=1):
    """
    One backward sweep over a Clifford+T circuit: the responses of the probes and the phases.

    This is `sdim.dem._backward_kernel` with the changes of section 5.1 of `MAGIC.md`. Map 2u
    (2u + 1) is the response of every target to a unit X (Z) fault on qudit u at the current
    point: for a target whose backward propagated Pauli has the component (x, z) on u, the X map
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
        DIAG a b     X <- X + a Z              phase <- phase + (b - a / 2) Z

    DIAG (op code `_DIAG`, a = mul_a, b = mul_inv) is P^a Z^b, the Clifford that a merged run of T
    gates leaves (section 17 of `MAGIC.md`).

    Paulis controlled by records (section 18 of `MAGIC.md`). Op code `_FEEDBACK_X` applies
    X^(c m) to qudit qa, and `_FEEDBACK_Z` applies Z^(c m), with c = mul_a and m the value of the
    record whose slot is qb. Each slot s has a map of its own, 2 n_qudits + s, the record read of
    every target that the feedback adds. An M or M_X op with qb >= 0 adds the map of slot qb to the
    targets reading its record:

        FEEDBACK_X   S <- S + c X(qa)
        FEEDBACK_Z   S <- S + c Z(qa)
        M            X <- X + R + S        M_X      Z <- Z + R + S

    A probe (op, n_qudits + s // 2, s % 2) reads the map of slot s.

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

    A probe with probe_dedupe = c + 2 (c >= 0) is in class c, and stores only the targets that
    probes of class c have read at fewer than class_limit later ops: for every target, the probes
    of the class that hold it at its class_limit largest ops. The merge pass reads its latest
    anticommuting gates and latest faults this way (section 17.6 of `MAGIC.md`).

    The probes k < stop_probes are checks: the sweep ends right after it reads a check whose
    response holds a target t >= stop_target, and the probes it has not read by then have empty
    responses. With stop_probes = 0 the sweep runs over the whole circuit.

    Returns:
        tuple: (ptr, tgt, val, phase, rep). Probe k's response is the entries ptr[k]:ptr[k + 1]
            of tgt (targets, in increasing order) and val (non-zero values mod q). phase[t] is
            the phase of target t at the start of the circuit. rep[k] is -1 for a probe without
            probe_dedupe or with an empty response, k for a stored one, and otherwise the probe
            whose response this one is a multiple of; the response of such a probe is not stored
            and its range in ptr is empty.
    """
    n_ops = gid.shape[0]
    n_probes = visit.shape[0]
    # The maps of the qudits, then one map per record slot of the feedback ops.
    n_dyn = 0
    for op in range(gid.shape[0]):
        if (gid[op] == 1001 or gid[op] == 1002) and qb[op] + 1 > n_dyn:
            n_dyn = qb[op] + 1
    n_maps = 2 * n_qudits + n_dyn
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
    # first_op[c, t]: the op of the last probe of class c (flag c + 2) that stored target t, or -2,
    # and class_count[c, t] the number of ops at which probes of class c stored it.
    n_classes = 1
    for k in range(n_probes):
        if probe_dedupe[k] - 1 > n_classes:
            n_classes = probe_dedupe[k] - 1
    first_op = np.full((n_classes, n_targets), -2, dtype=np.int64)
    class_count = np.zeros((n_classes, n_targets), dtype=np.int64)
    v = 0
    stopped = False
    op = n_ops - 1
    while True:
        while v < n_probes and probe_op[visit[v]] >= op:
            pr = visit[v]
            m = 2 * probe_qudit[pr] + probe_kind[pr]
            n = mlen[m]
            if probe_dedupe[pr] == 1:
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
            if probe_dedupe[pr] >= 2:
                # Only the targets that probes of the class have read at fewer than
                # class_limit later ops.
                c = probe_dedupe[pr] - 2
                p = probe_op[pr]
                kept = 0
                for i in range(n):
                    t = pool_t[s + i]
                    if first_op[c, t] != p and class_count[c, t] < class_limit:
                        first_op[c, t] = p
                        class_count[c, t] += 1
                    if first_op[c, t] == p:
                        out_t[w + kept] = t
                        out_v[w + kept] = pool_v[s + i]
                        kept += 1
                n = kept
            else:
                for i in range(n):
                    out_t[w + i] = pool_t[s + i]
                    out_v[w + i] = pool_v[s + i]
            res_start[pr] = w
            res_len[pr] = n
            w += n
            v += 1
            if pr < stop_probes:
                for i in range(w - n, w):
                    if out_t[i] >= stop_target:
                        stopped = True
                if stopped:
                    break
        if op < 0 or stopped:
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
        elif g == 1000:  # DIAG: P^a Z^b with a = mul_a, b = mul_inv
            x = 2 * qa[op]
            z = x + 1
            f = (mul_inv[op] + (d - inv2) * mul_a[op]) % d
            if f != 0:
                for i in range(mstart[z], mstart[z] + mlen[z]):
                    t = pool_t[i]
                    phase[t] = (phase[t] + f * pool_v[i]) % d
            if mul_a[op] != 0:
                n_act = 1
                act[0, 0] = x
                act[0, 1] = z
                act[0, 2] = mul_a[op]
        elif g == 1001 or g == 1002:  # FEEDBACK_X, FEEDBACK_Z: the slot qb reads c X or c Z of qudit qa
            n_act = 1
            act[0, 0] = 2 * n_qudits + qb[op]
            act[0, 1] = 2 * qa[op] + (0 if g == 1001 else 1)
            act[0, 2] = mul_a[op]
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
                if g != 16 and qb[op] >= 0:  # the reads that feedback ops added to this record
                    n_act = 2
                    act[1, 0] = act[0, 0]
                    act[1, 1] = 2 * n_qudits + qb[op]
                    act[1, 2] = 1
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
    Picks a column basis of a sparse matrix over F_q (section 5.5 of `MAGIC.md`).

    Column i has the entries cptr[i]:cptr[i + 1] of ctgt (rows, increasing) and cval (values in
    [1, q)), and no column is empty. Columns that equal an earlier column up to a scalar are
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
    # Distinct leading rows give a triangular minor, regardless of column order.
    if d == 2 and len(np.unique(ctgt[cptr[:-1]])) == n:
        return np.arange(n, dtype=np.int64)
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


class _Chains(NamedTuple):
    """
    The chain form of the axes of a magic model (section 15 of `MAGIC.md`), derived once from its rows.

    The axes are renumbered into chain positions: every chain is a contiguous range of positions,
    in chain order, and the chains come in the order of their first axes. Runs are contiguous
    ranges of positions too, numbered in position order. All arrays are int64.

    Attributes:
        order (np.ndarray): The axis at each position.
        position (np.ndarray): The position of each axis.
        child (np.ndarray): The next axis of the chain of each axis, or -1.
        ch_end (np.ndarray): Per position, the end (exclusive) of its chain.
        run_of (np.ndarray): Per position, its run.
        run_start, run_end (np.ndarray): Per run, its first position and its end (exclusive).
        sign_prefix (np.ndarray): sign_prefix[p] is the sum of sigma over the positions below p.
        net_runs (np.ndarray): The runs whose net sign is not 0 mod q and whose row img is not
            empty, increasing.
        run_live (np.ndarray): 1 for a run whose row img is not empty.
        run_axis (np.ndarray): The axis of the first position of each run.
        run_phase (np.ndarray): b of each run, a residue.
        img_ptr, img_tgt, img_val (np.ndarray): img of each run, as CSR rows over the targets.
        kap_ptr, kap_col, kap_val (np.ndarray): kappa' of each run (equation (15.4)) over the gauge
            columns in the coordinates of section 15.4. A run with an empty row img is never a term,
            and its row is empty.
        live_prefix (np.ndarray): live_prefix[p] is the number of positions below p whose row img
            is not empty.
        useful_end (np.ndarray): Per position, the end of the stretch of its chain that reaches a
            position with a non-empty row img: an entry at or after it changes no outcome.
    """

    order: np.ndarray
    position: np.ndarray
    child: np.ndarray
    ch_end: np.ndarray
    run_of: np.ndarray
    run_start: np.ndarray
    run_end: np.ndarray
    sign_prefix: np.ndarray
    net_runs: np.ndarray
    run_live: np.ndarray
    run_axis: np.ndarray
    run_phase: np.ndarray
    img_ptr: np.ndarray
    img_tgt: np.ndarray
    img_val: np.ndarray
    kap_ptr: np.ndarray
    kap_col: np.ndarray
    kap_val: np.ndarray
    live_prefix: np.ndarray
    useful_end: np.ndarray


def _build_chains(d, sign, phase, img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, parent,
                  n_cols: int) -> _Chains:
    """
    The chain form of a set of axes, from their rows: chains, runs, prefix sums and kappa' (section 15).

    Args:
        d (int): The dimension.
        sign, phase (np.ndarray): sigma_g and b_g of each axis.
        img_ptr, img_tgt, img_val (np.ndarray): img_g as CSR rows.
        kap_ptr, kap_col, kap_val (np.ndarray): The chain rows kappa~_g as CSR rows.
        parent (np.ndarray): The previous axis of the chain of each axis, or -1. Each axis is the
            parent of at most one axis, and a parent comes before its child.
        n_cols (int): The number of gauge columns.

    Returns:
        _Chains: The chain form. The time is linear in the axes and the entries of img and
            kappa~, plus the entries of kappa' that it writes.
    """
    n = len(sign)
    parent = np.asarray(parent, dtype=np.int64)
    child = np.full(n, -1, dtype=np.int64)
    child[parent[parent >= 0]] = np.flatnonzero(parent >= 0)
    order = np.empty(n, dtype=np.int64)
    ch_end = np.empty(n, dtype=np.int64)
    child_list = child.tolist()
    pos = 0
    for head in np.flatnonzero(parent < 0).tolist():
        start = pos
        g = head
        while g >= 0:
            order[pos] = g
            pos += 1
            g = child_list[g]
        ch_end[start:pos] = pos
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n, dtype=np.int64)

    # Runs: a position joins the run of the one before it on its chain when its chain row kappa~ is
    # empty and its phase and its row img are those of its parent.
    img_len = np.diff(img_ptr)
    kap_len = np.diff(kap_ptr)
    ptr_l, tgt_l, val_l = img_ptr.tolist(), img_tgt.tolist(), img_val.tolist()
    order_l, phase_l = order.tolist(), (np.asarray(phase) % d).tolist()
    joins = np.zeros(n, dtype=bool)
    for p in range(1, n):
        g = order_l[p]
        h = order_l[p - 1]
        if parent[g] != h or kap_len[g] or phase_l[g] != phase_l[h]:
            continue
        a, b, a2, b2 = ptr_l[g], ptr_l[g + 1], ptr_l[h], ptr_l[h + 1]
        joins[p] = b - a == b2 - a2 and tgt_l[a:b] == tgt_l[a2:b2] and val_l[a:b] == val_l[a2:b2]
    run_start = np.flatnonzero(~joins)
    run_end = np.append(run_start[1:], n).astype(np.int64)
    run_of = np.cumsum(~joins) - 1
    sign_prefix = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.asarray(sign, dtype=np.int64)[order], out=sign_prefix[1:])
    run_axis = order[run_start]
    run_live = (img_len[run_axis] > 0).astype(np.int64)
    # A run rotates by its net weight mod q, and by S_Q(-W) with W mod 4 at q = 2 (section 19.8 of the note).
    net = (sign_prefix[run_end] - sign_prefix[run_start]) % (4 if d == 2 else d) != 0
    net_runs = np.flatnonzero(net & (run_live > 0)).astype(np.int64)
    run_phase = (np.asarray(phase, dtype=np.int64) % d)[run_axis]
    r_img_len = img_len[run_axis]
    r_img_ptr = np.zeros(len(run_axis) + 1, dtype=np.int64)
    np.cumsum(r_img_len, out=r_img_ptr[1:])
    ents = _segments(img_ptr[run_axis], r_img_len)

    # kappa' of each run (15.4): a private column of a run's first axis can restart the row there.
    # Any subset of the restarts is a valid change of coordinates. `_restarts` picks one per chain
    # so that no run with a non-empty row img gets a row more than one entry longer than its kappa_g.
    holders = np.bincount(kap_col, minlength=max(n_cols, 1))
    private = np.full(n, -1, dtype=np.int64)
    first_private = np.flatnonzero(holders[kap_col] == 1)
    if len(first_private):
        owner = np.repeat(np.arange(n, dtype=np.int64), kap_len)[first_private]
        # Entries of a row are in increasing column order, so the first hit of an owner is its smallest column.
        keep = np.r_[True, owner[1:] != owner[:-1]]
        private[owner[keep]] = kap_col[first_private[keep]]
    kp_l, kc_l, kv_l = kap_ptr.tolist(), kap_col.tolist(), kap_val.tolist()
    private_l, ch_end_l = private.tolist(), ch_end.tolist()
    run_start_l, run_live_l = run_start.tolist(), run_live.tolist()

    def add_chain_row(acc, g):
        for e in range(kp_l[g], kp_l[g + 1]):
            k = kc_l[e]
            y = (acc.get(k, 0) + kv_l[e]) % d
            if y:
                acc[k] = y
            else:
                acc.pop(k, None)

    out_ptr, out_col, out_val = [0], [], []
    r = 0
    while r < len(run_start_l):
        end = ch_end_l[run_start_l[r]]
        stop = r
        while stop < len(run_start_l) and run_start_l[stop] < end:
            stop += 1
        firsts = [order_l[run_start_l[q]] for q in range(r, stop)]
        live_runs = run_live_l[r:stop]
        restart = _restarts(firsts, private_l, add_chain_row, live_runs)
        plain: dict = {}
        acc: dict = {}
        anchored = False
        for q, g in enumerate(firsts):
            add_chain_row(plain, g)
            if restart[q]:
                acc, anchored = {private_l[g]: 1}, True
            elif anchored:
                add_chain_row(acc, g)
            # A run with an empty row img is never a term (section 15.3), so its row kappa' is left empty.
            if live_runs[q]:
                row = acc if anchored else plain
                for k in sorted(row):
                    out_col.append(k)
                    out_val.append(row[k])
            out_ptr.append(len(out_col))
        r = stop

    live = img_len[order] > 0
    live_prefix = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(live, out=live_prefix[1:])
    # The end of the useful stretch of each chain: one past its last live position.
    last_live = np.where(live, np.arange(n, dtype=np.int64) + 1, 0)
    useful_end = np.zeros(n, dtype=np.int64)
    if n:
        chain_id = np.cumsum(np.r_[True, ch_end[1:] != ch_end[:-1]]) - 1
        best = np.zeros(int(chain_id[-1]) + 1, dtype=np.int64)
        np.maximum.at(best, chain_id, last_live)
        useful_end = best[chain_id]
    return _Chains(order, position, child, ch_end, run_of.astype(np.int64), run_start.astype(np.int64), run_end,
                   sign_prefix, net_runs, run_live, run_axis, run_phase, r_img_ptr,
                   np.ascontiguousarray(img_tgt[ents], dtype=np.int64),
                   np.ascontiguousarray(img_val[ents] % d, dtype=np.int64),
                   np.array(out_ptr, dtype=np.int64), np.array(out_col, dtype=np.int64),
                   np.array(out_val, dtype=np.int64), live_prefix, useful_end)


def _restarts(firsts: list, private: list, add_chain_row, live: list) -> list:
    """
    Which runs of one chain restart their gauge row at a private column (section 15.4 of `MAGIC.md`).

    `firsts` holds the first axis of each run of the chain in order, `private[g]` the private
    column of axis g or -1, `add_chain_row(acc, g)` adds the chain row kappa~_g to a dict, and
    `live[q]` is true when run q has a non-empty row img. Only those runs are terms of a law
    (section 15.3), so only their rows count below. Without a restart before it, the row of a run
    is kappa_g. After the last restart, at a run h, it is e_k(h) + kappa_g - kappa_h. The chain is
    cut into segments that start at the runs with a private column. At the start of each segment
    the rule keeps the current restart or makes a new one, whichever gives every live run of the
    segment a row at most one entry longer than its kappa_g, and of those the one with fewer
    entries over the live runs of the segment, the new one on a tie. When neither does, every
    restart made so far is undone, so the chain up to there keeps kappa_g, which always meets the
    bound. Every live run then has a row with at most one entry more than its kappa_g. The time
    is linear in the runs and the entries of the chain rows: three rows are kept up to date along
    the chain, and only their sizes are read.

    Returns:
        list: One bool per run, True where the run restarts.
    """
    n = len(firsts)
    restart = [False] * n
    bounds = [i for i, g in enumerate(firsts) if private[g] >= 0] + [n]
    plain: dict = {}
    for q in range(bounds[0]):
        add_chain_row(plain, firsts[q])
    current = None              # the row since the active restart, or None without one
    for a, b in zip(bounds[:-1], bounds[1:]):
        new = {private[firsts[a]]: 1}
        kept_ok = new_ok = True
        kept_size = new_size = 0
        for q in range(a, b):
            g = firsts[q]
            add_chain_row(plain, g)
            if q > a:
                add_chain_row(new, g)
            if current is not None:
                add_chain_row(current, g)
            if not live[q]:
                continue
            if current is not None:
                kept_ok = kept_ok and len(current) <= len(plain) + 1
                kept_size += len(current)
            else:
                kept_size += len(plain)
            new_ok = new_ok and len(new) <= len(plain) + 1
            new_size += len(new)
        if new_ok and (not kept_ok or new_size <= kept_size):
            restart[a] = True
            current = new
        elif not kept_ok:
            # Neither choice meets the bound: undo every restart so far, so the chain keeps kappa_g.
            restart = [False] * n
            current = None
    return restart


def _chains_of(axes) -> _Chains:
    """The chain form of the axes of a `MagicAnalysis` or `MagicDetectorErrorModel`, built once and kept."""
    found = axes.__dict__.get("_chain_form")
    if found is None:
        found = _build_chains(int(axes.dimension), axes.axis_sign, axes.axis_phase, axes.img_ptr, axes.img_target,
                              axes.img_value, axes.kappa_ptr, axes.kappa_column, axes.kappa_value, axes.axis_parent,
                              int(axes.num_gauge_columns))
        axes.__dict__["_chain_form"] = found
    return found


def _chain_lists(axes) -> tuple:
    """(order, position, ch_end, live_prefix) of the chain form as Python lists, built once and kept."""
    found = axes.__dict__.get("_chain_lists")
    if found is None:
        ch = _chains_of(axes)
        found = (ch.order.tolist(), ch.position.tolist(), ch.ch_end.tolist(), ch.live_prefix.tolist())
        axes.__dict__["_chain_lists"] = found
    return found


def _true_kappa(axes, g: int) -> dict:
    """kappa_g of axis g: the sum of the chain rows kappa~ of g and of the axes before it on its chain (15.1)."""
    d = int(axes.dimension)
    out: dict = {}
    while g >= 0:
        a, b = int(axes.kappa_ptr[g]), int(axes.kappa_ptr[g + 1])
        _add_row(out, dict(zip(axes.kappa_column[a:b].tolist(), axes.kappa_value[a:b].tolist())), 1, d)
        g = int(axes.axis_parent[g])
    return dict(sorted(out.items()))


def _expand(axes, increments: dict) -> dict:
    """
    The totals T_g per axis of chain totals {axis: value} (the prefix sums (15.1) along each chain).

    The time is the length of the chains from their first entry on, which can be the whole chain:
    this is for the per-axis views (`tau`, `totals`), not for the law.
    """
    d = int(axes.dimension)
    order, position, ch_end, _ = _chain_lists(axes)
    by_position = sorted((position[g], v % d) for g, v in increments.items() if v % d)
    out: dict = {}
    i = 0
    while i < len(by_position):
        p, total = by_position[i][0], 0
        end = ch_end[p]
        while i < len(by_position) and by_position[i][0] < end:
            p, v = by_position[i]
            total = (total + v) % d
            stop = by_position[i + 1][0] if i + 1 < len(by_position) and by_position[i + 1][0] < end else end
            i += 1
            if total:
                for q in range(p, stop):
                    out[order[q]] = total
    return dict(sorted(out.items()))


def _chain_increments(axes, T: dict) -> dict:
    """The chain totals {axis: value} of per-axis totals T: T_g at g and -T_g at the next axis of its chain."""
    d = int(axes.dimension)
    child = _chains_of(axes).child
    out: dict = {}
    for g, t in T.items():
        t %= d
        if not t:
            continue
        _add_row(out, {g: t}, 1, d)
        c = int(child[g])
        if c >= 0:
            _add_row(out, {c: t}, -1, d)
    return out


def _terms(axes, increments: list) -> list:
    """
    The terms (run, W, A) of each set of chain totals in `increments` (a list of {axis: value}), section 15.3.

    One call of `sdim.dem._hypothesis_terms`, the kernel that the sampler's terms come from.
    """
    d = int(axes.dimension)
    ch = _chains_of(axes)
    position = _chain_lists(axes)[1]
    ptr, tgt, val = [0], [], []
    for inc in increments:
        for g, v in inc.items():
            if v % d:
                tgt.append(position[g])
                val.append(v % d)
        ptr.append(len(tgt))
    n_sets = len(increments)
    term_ptr, run, w, a = _hypothesis_terms(
        np.arange(n_sets + 1, dtype=np.int64), np.arange(n_sets, dtype=np.int64), np.ones(n_sets, dtype=np.int64),
        np.array(ptr, dtype=np.int64), np.array(tgt, dtype=np.int64), np.array(val, dtype=np.int64), 0, d,
        ch.ch_end, ch.run_of, ch.run_start, ch.run_end, ch.sign_prefix, ch.net_runs, ch.run_live)
    run, w, a, term_ptr = run.tolist(), w.tolist(), a.tolist(), term_ptr.tolist()
    return [list(zip(run[term_ptr[i]:term_ptr[i + 1]], w[term_ptr[i]:term_ptr[i + 1]], a[term_ptr[i]:term_ptr[i + 1]]))
            for i in range(n_sets)]


def _run_table(axes) -> list:
    """(b, img, kappa') of every run of the axes as (int, dict, dict), built once and kept, for the Python code."""
    found = axes.__dict__.get("_run_table")
    if found is None:
        ch = _chains_of(axes)
        ip, it, iv = ch.img_ptr.tolist(), ch.img_tgt.tolist(), ch.img_val.tolist()
        kp, kc, kv = ch.kap_ptr.tolist(), ch.kap_col.tolist(), ch.kap_val.tolist()
        found = [(b, dict(zip(it[ip[r]:ip[r + 1]], iv[ip[r]:ip[r + 1]])),
                  dict(zip(kc[kp[r]:kp[r + 1]], kv[kp[r]:kp[r + 1]]))) for r, b in enumerate(ch.run_phase.tolist())]
        axes.__dict__["_run_table"] = found
    return found


def _net_run_kappas(d, ch: _Chains, kap_ptr, kap_col, kap_val, n_cols) -> tuple:
    """
    kappa_g in the coordinates of section 5.5 for the first axis of every run in `ch.net_runs`, as CSR rows.

    The determinism test reads these rows only (section 15.4): a run with net sign 0 mod q adds
    nothing to (D1) or (D2). Each chain is walked once, adding its chain rows kappa~, so the time
    is the entries of kappa~ plus the entries written.
    """
    if not len(ch.net_runs):
        return np.array([0], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    want = np.zeros(len(ch.run_start), dtype=bool)
    want[ch.net_runs] = True
    kp_l, kc_l, kv_l = kap_ptr.tolist(), kap_col.tolist(), kap_val.tolist()
    order_l, ch_end_l = ch.order.tolist(), ch.ch_end.tolist()
    run_of = ch.run_of.tolist()
    out_ptr, out_col, out_val = [0], [], []
    acc: dict = {}
    for p, g in enumerate(order_l):
        if p == 0 or ch_end_l[p - 1] == p:
            acc = {}
        for e in range(kp_l[g], kp_l[g + 1]):
            k = kc_l[e]
            y = (acc.get(k, 0) + kv_l[e]) % d
            if y:
                acc[k] = y
            else:
                acc.pop(k, None)
        r = run_of[p]
        if want[r] and ch.run_start[r] == p:
            for k in sorted(acc):
                out_col.append(k)
                out_val.append(acc[k])
            out_ptr.append(len(out_col))
    return (np.array(out_ptr, dtype=np.int64), np.array(out_col, dtype=np.int64),
            np.array(out_val, dtype=np.int64))


def _determinism(d, lam, n_real, n_cols, axis_sign, b, c, img_ptr, img_tgt, img_val, zeta_ptr, zeta_col, zeta_val,
                 chains: _Chains, net_kappa: tuple):
    """
    The determinism test of section 7 of `MAGIC.md` on every target, and the noiseless values.

    With s_g = -img_gj over the axes g that target j does not commute with:

        (D1)  sum_g sigma_g s_g kappa_g kappa_g^T = 0,
        (D2)  zeta_j = lam sum_g sigma_g s_g (b_g + s_g / 2) kappa_g.

    The axes of a run have equal rows, so the sums run over the runs with their net signs W in
    place of sigma_g (section 15.2), and a run with W = 0 mod q drops out. `net_kappa` holds
    kappa_g of the first axis of each run of `chains.net_runs`. Both sides are expanded as flat
    lists of (target, column[, column], value) terms, sorted, and summed per key. (D2) costs the
    sum of len(kappa_g) over the non-zero entries of img of those runs, and (D1) the sum of
    len(kappa_g)**2, in chunks of about `_PAIR_CHUNK` terms. The noiseless values r_j read every
    axis.

    Returns:
        tuple: (random, reference). random is a bool array marking the targets that fail (D1) or
            (D2). reference holds r_j for the others (and c_j where the test fails).
    """
    n_axes = len(axis_sign)
    inv2 = (d + 1) // 2
    random = np.zeros(n_real, dtype=bool)
    # The entries (g, j) of img, ordered by target: every axis, for the noiseless values.
    entry_axis = np.repeat(np.arange(n_axes, dtype=np.int64), np.diff(img_ptr))
    order = np.argsort(img_tgt, kind="stable")
    eg = entry_axis[order]
    ej = img_tgt[order]
    es = (d - img_val[order]) % d
    # The weight w_g of each axis in place of sigma_g (section 16 of the note), as a residue mod q.
    sig = (axis_sign[eg] % d).astype(np.int64)
    eb = b[eg]

    # The entries of the runs with a net sign, ordered by target, for (D1) and (D2). Entry
    # (n, j) belongs to the n-th run of chains.net_runs and reads row n of net_kappa.
    kappa_ptr, kappa_col, kappa_val = net_kappa
    runs = chains.net_runs
    run_w = (chains.sign_prefix[chains.run_end[runs]] - chains.sign_prefix[chains.run_start[runs]]) % d
    lens = chains.img_ptr[runs + 1] - chains.img_ptr[runs]
    ents = _segments(chains.img_ptr[runs], lens)
    owner = np.repeat(np.arange(len(runs), dtype=np.int64), lens)
    by_target = np.argsort(chains.img_tgt[ents], kind="stable")
    dn = owner[by_target]
    dj = chains.img_tgt[ents][by_target]
    ds = (d - chains.img_val[ents][by_target]) % d
    dw = run_w[dn].astype(np.int64)
    db = chains.run_phase[runs][dn]
    klen = np.diff(kappa_ptr)

    # (D2): lam W s (b + s / 2) kappa_g - zeta_j = 0.
    weight = lam * dw % d * ds % d * ((db + ds * inv2) % d) % d
    counts = klen[dn]
    idx = _segments(kappa_ptr[dn], counts)
    key = np.concatenate((np.repeat(dj, counts) * n_cols + kappa_col[idx],
                          np.repeat(np.arange(n_real, dtype=np.int64), np.diff(zeta_ptr)) * n_cols + zeta_col))
    value = np.concatenate((np.repeat(weight, counts) * kappa_val[idx] % d, d - zeta_val))
    if len(key):
        by_key = np.argsort(key, kind="stable")
        key, value = key[by_key], value[by_key]
        starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
        bad = np.add.reduceat(value, starts) % d != 0
        random[key[starts[bad]] // n_cols] = True

    # (D1): sum_g W s kappa_g kappa_g^T = 0, as terms (j, k1, k2) with k1 <= k2.
    w1 = dw * ds % d
    squares = counts * counts
    lo = 0
    n_entries = len(dn)
    total = np.concatenate(([0], np.cumsum(squares)))
    while lo < n_entries:
        hi = int(np.searchsorted(total, total[lo] + _PAIR_CHUNK, side="right")) - 1
        hi = max(hi, lo + 1)
        # Extend to the end of the target, so that every key is summed within one chunk.
        while hi < n_entries and dj[hi] == dj[hi - 1]:
            hi += 1
        cnt = counts[lo:hi]
        first = _segments(kappa_ptr[dn[lo:hi]], cnt)
        owner = np.repeat(np.arange(lo, hi, dtype=np.int64), cnt)
        again = counts[owner]
        second = _segments(kappa_ptr[dn[owner]], again)
        first = np.repeat(first, again)
        owner = np.repeat(owner, again)
        upper = kappa_col[first] <= kappa_col[second]
        first, second, owner = first[upper], second[upper], owner[upper]
        if len(owner):
            value = w1[owner] * kappa_val[first] % d * kappa_val[second] % d
            k1, k2, jj = kappa_col[first], kappa_col[second], dj[owner]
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
            # Sorted by target: sum each run, with every term below q < 2**31.
            starts = np.flatnonzero(np.concatenate(([True], ej[1:] != ej[:-1])))
            total_j[ej[starts]] = np.add.reduceat(term, starts) % d
            reference = (reference + total_j) % d
    return random, reference


def analyze(circuit: Circuit, *, compress: bool = True) -> MagicAnalysis:
    """
    Analyzes a Clifford+T circuit and builds its sparse extended detector error model.

    The circuit can hold the Clifford gates of sdim, `T`, `T_INV`, `M`, `M_X`, `RESET`,
    `DETECTOR`, `LOGICAL_OBSERVABLE` and noise gates, at a prime dimension. A measured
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
        MagicCircuitError: A `ValueError`. `UNSUPPORTED_DIMENSION` if q is composite or not
            below 2**31. `NONCOMMUTING_T_GATES` if two `T` or `T_INV` gates have axes that do not
            commute after merging (section 17 of `MAGIC.md`); the message names the first such
            pair by instruction index and qudit. `FAULT_BETWEEN_MERGED_GATES` if a noise gate keeps
            apart two gates whose merge would make the axes commute. `NONDETERMINISTIC_DETECTOR`
            if a detector or observable is random without noise; the message names up to 20 of
            them.
        ValueError: If a detector or observable expression is refused as in `sdim.dem` (a
            non-zero constant term, not linear in its records), or a two-qudit gate acts on one
            qudit twice, noise gates included.
        IndexError: If a gate acts on a qudit outside the circuit.
        TypeError: If `circuit` is not a `Circuit`.
    """
    with _gc_paused():
        return _analyze(circuit, compress)


def _refuse_noncommuting(circuit: Circuit, sweep: _Sweep, ptr, tgt, n_real: int, n_axes: int, e: int):
    """Raises the refusal of a circuit whose axes do not commute after merging (section 17 of the note)."""
    report = sweep.merge_report
    g = int(np.searchsorted(ptr[:n_axes + 1], e, side="right")) - 1
    h = int(tgt[e]) - n_real
    if report is not None and report.blocked is not None and report.commutes_without_faults:
        # Name a blocked pair that holds one of the two gates that do not commute, if there is one:
        # its merge is one that the pass without faults made.
        clash = {(int(sweep.axis_instruction[a]), sweep.axis_source[a]) for a in (g, h)}
        links = report.blocked_links or (report.blocked,)
        chosen = next((link for link in links if {(link[0], link[3][0]), (link[1], link[3][1])} & clash), links[0])
        first, second, gate, names = chosen
        raise MagicCircuitError(
            "FAULT_BETWEEN_MERGED_GATES",
            f"{names[0]} at instruction {first} and {names[1]} at instruction {second} have the same axis and would "
            f"merge, and the axes of the circuit would then commute, but the noise gate at instruction {gate} between "
            "them can fire a fault that does not commute with that axis. A fault between two merged gates gives a law "
            "that is not uniform on a coset, so the gates are not merged. xtim refuses the same circuit "
            "(NONCOMMUTING_MAGIC).",
            gates=(first, second), noise_gates=(gate,))
    names = [sweep.axis_source[a] for a in (g, h)]
    where = [(int(sweep.axis_instruction[a]), int(sweep.axis_qudit[a])) for a in (g, h)]
    merged = report is not None and len(report.folded) > 0
    raise MagicCircuitError(
        "NONCOMMUTING_T_GATES",
        f"{names[0]} at instruction {where[0][0]} (qudit {where[0][1]}) and {names[1]} at instruction "
        f"{where[1][0]} (qudit {where[1][1]}) have axes that do not commute"
        + (f", after {len(report.folded)} runs of gates about one axis were merged" if merged else "")
        + ". sdim.magic needs the axes of all T and T_INV gates (the Z of each gate's qudit pushed through the later "
        "Clifford gates) to commute pairwise. Gates about one axis are merged first when they multiply to a Clifford "
        "gate and no gate or fault between them fails to commute with that axis.",
        gates=(where[0][0], where[1][0]))


def _analyze(circuit: Circuit, compress: bool, check: bool = True, noise: bool = False, chains: bool = True,
             merge: bool | None = False, fires=frozenset(), across=frozenset(), written: tuple | None = None):
    """
    `analyze` without the garbage collector pause. With `check=False` a circuit with random
    detectors or observables is not refused: its objects are returned, with c_j in place of
    r_j for the random ones, for tests that compare the objects themselves.

    With `noise=True` the same sweep also reads the unit faults of every noise gate, and the
    result is the pair (analysis, unit faults) that `_build_model` takes.

    With `chains=False` no axis gets a parent, so every chain has one axis and the chain rows are
    the per-axis rows of section 5. The law is the same. Tests compare the two forms.

    A circuit whose gates as written fail the commutation test is analyzed again with
    `merge=True`: the runs of gates about one axis whose net weight is Clifford become that
    Clifford gate first (section 17 of the note). The retry starts from `written`, the op list that
    the sweep as written parsed. With `merge=None` it is refused as written, as before merging
    existed, for tests that compare with reference code that does not merge. `fires` holds the
    instruction indices of noise gates that keep two gates apart whatever their probability. The T
    gates at the instructions `across` merge across them all the same (section 24.8).
    """
    sweep = _Sweep(circuit, merge=bool(merge), fires=fires, across=across, written=written)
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
    # As written, the first clash is all that the merge retry needs: the sweep ends there.
    stop = n_axes if merge is False else 0
    if d == 2:
        # Labels lifted to Z_4 and phases mod 4 (section 19.2 of the note).
        ptr, tgt, val, phase, rep = _magic_qubit.run_sweep(sweep, probe_op, probe_qudit, probe_kind, probe_dedupe,
                                                           chains=chains, stop_probes=stop, stop_target=n_real)
    else:
        ptr, tgt, val, phase, rep = sweep.run(probe_op, probe_qudit, probe_kind, probe_dedupe, chains=chains,
                                              stop_probes=stop, stop_target=n_real)

    # Commutation: no later axis has an X component on the qudit of an earlier T gate.
    end = int(ptr[n_axes])
    clash = np.flatnonzero(tgt[:end] >= n_real)
    if len(clash):
        if merge is False:
            return _analyze(circuit, compress, check, noise, chains, merge=True, fires=fires, across=across,
                            written=sweep.written)
        _refuse_noncommuting(circuit, sweep, ptr, tgt, n_real, n_axes, int(clash[0]))
    img_ptr = ptr[:n_axes + 1].copy()
    img_tgt = tgt[:end].copy()
    img_val = val[:end].copy()

    # Gauge columns: one per event with a non-empty response. A record writes x, the others -x
    # (or z for M_X), so the response of an M probe is negated.
    sizes = np.diff(ptr[n_axes:gauge_end + 1])
    live = np.flatnonzero(sizes > 0)
    counts = sizes[live]
    cptr = np.zeros(len(live) + 1, dtype=np.int64)
    np.cumsum(counts, out=cptr[1:])
    gauge_stop = int(ptr[gauge_end])
    ctgt = tgt[end:gauge_stop]
    cval = val[end:gauge_stop]
    if d != 2:
        is_m = np.zeros(len(sizes), dtype=bool)
        is_m[n_qudits:] = gid[events] == _M
        flip = np.repeat(is_m[live], counts)
        cval = np.where(flip, d - cval, cval)
    num_events = int((rep >= 0).sum()) if compress else len(live)
    if compress:
        kept = _column_basis(cptr, ctgt, cval, d)
    else:
        kept = np.arange(num_events, dtype=np.int64)
    n_cols = len(kept)
    row, value = ctgt, cval
    if n_cols != len(live):
        counts = counts[kept]
        entries = _segments(cptr[kept], counts)
        row, value = ctgt[entries], cval[entries]
    col = np.repeat(np.arange(n_cols, dtype=np.int64), counts)
    by_row = np.argsort(row, kind="stable")
    row, col, value = row[by_row], col[by_row], value[by_row]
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
    parent = sweep.axis_parent if chains else np.full(n_axes, -1, dtype=np.int64)
    kappa_col, kappa_val = col[split:].copy(), value[split:].copy()
    if d == 2:
        # A sign function from the pivots of the chain rows and a second sweep, and the Clifford
        # values of the targets (section 19.4 of the note).
        btilde, target_phase = _magic_qubit.signs(sweep, parent, kappa_ptr, kappa_col, zeta_ptr, col[:split], phase,
                                                  n_real)
        b = _magic_qubit.axis_signs(btilde, parent)
    else:
        # The sweep gives the chain rows of the phases. b_g is their prefix sum along the chain (15.1).
        b = phase[n_real:].copy()
        for g in np.flatnonzero(parent >= 0).tolist():
            b[g] = (b[g] + b[parent[g]]) % d
        target_phase = phase[:n_real].copy()
    chain_form = _build_chains(d, sweep.axis_sign, b, img_ptr, img_tgt, img_val, kappa_ptr, kappa_col, kappa_val,
                               parent, n_cols)
    net_kappa = _net_run_kappas(d, chain_form, kappa_ptr, kappa_col, kappa_val, n_cols)
    if d == 2:
        random, reference = _magic_qubit.determinism(n_real, sweep.axis_sign, b, target_phase, img_ptr, img_tgt,
                                                     zeta_ptr, col[:split], chain_form, net_kappa, max(n_cols, 1))
    else:
        random, reference = _determinism(d, lam, n_real, max(n_cols, 1), sweep.axis_sign, b, phase, img_ptr,
                                         img_tgt, img_val, zeta_ptr, col[:split], value[:split], chain_form,
                                         net_kappa)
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
        kappa_ptr=kappa_ptr, kappa_column=kappa_col, kappa_value=kappa_val,
        zeta_ptr=zeta_ptr, zeta_column=col[:split].copy(), zeta_value=value[:split].copy(),
        target_phase=target_phase, reference=reference,
        gauge_kind=gauge_kind.astype(np.int64), gauge_instruction=gauge_instruction.astype(np.int64),
        gauge_qudit=gauge_qudit.astype(np.int64), num_gauge_events=num_events, compressed=bool(compress),
        axis_parent=parent, _sweep=sweep)
    analysis.__dict__["_chain_form"] = chain_form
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
    The law of a fault set: uniform on `offset` plus the span of `basis` over F_q.

    The points are shifts of the detector and observable outcomes from their noiseless values,
    which is what sdim reports. Both parts are sparse and in canonical form, so two equal laws
    compare equal: the basis is in reduced row echelon form, with the smallest target of each
    vector as its pivot, and the offset is zero on every pivot.

    Attributes:
        offset (dict): {target: value in [1, q)}. An empty dict is the zero shift.
        basis (list): The basis of the coin space, a list of dicts {target: value}, ordered by
            pivot. An empty list means that the law is the plain shift `offset`.
    """

    offset: dict
    basis: list


def _add_row(target: dict, source: dict, scale: int, d: int) -> None:
    """target += scale * source over F_q, in place, keeping only non-zero entries."""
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
    The reduced row echelon form of sparse rows over F_q, by elimination with modular inverses.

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
    """`MagicAnalysis.law`: equations (6.1) and (6.2) of `MAGIC.md`, computed in chain form (section 15)."""
    d = analysis.dimension
    n_real, n_axes = analysis.num_targets, analysis.num_axes
    offset = {}
    for j, y in F.items():
        j, y = _plain_int(j), _plain_int(y) % d
        if not 0 <= j < n_real:
            raise ValueError(f"F names target {j}, but the circuit has {n_real} detectors and observables")
        if y:
            offset[j] = y
    totals = {}
    for g, t in T.items():
        g, t = _plain_int(g), _plain_int(t) % d
        if not 0 <= g < n_axes:
            raise ValueError(f"T names axis {g}, but the circuit has {n_axes} T and T_INV gates")
        if t:
            totals[g] = t
    return _law_chain(analysis, offset, _chain_increments(analysis, totals))


def _law_chain(axes, F: dict, increments: dict) -> CosetLaw:
    """
    The law of a fault set from its totals F and its chain totals {axis: value} (section 15.3 of `MAGIC.md`).

    The offset is F plus lam W A (A / 2 + b) img over the terms (run, W, A), and the coin rows,
    one per gauge column k of the rows kappa' of the terms, are sum lam W A kappa'_k img. The
    coin space is that of (6.2) in the coordinates of section 15.4. The result is canonical, so it
    does not depend on the coordinates.
    """
    d = int(axes.dimension)
    if d == 2:
        return _magic_qubit.law_chain(axes, F, increments)
    lam = int(axes.lam)
    inv2 = (d + 1) // 2
    runs = _run_table(axes)
    offset = dict(F)
    coins: dict = {}
    for r, w, a in _terms(axes, [increments])[0]:
        phase, img, kap = runs[r]
        scale = lam * w % d * a % d
        _add_row(offset, img, scale * ((a * inv2 + phase) % d), d)
        for k, y in kap.items():
            _add_row(coins.setdefault(k, {}), img, scale * y, d)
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
                Program._build_ir([only], 1, rng=unread_draws())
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

    Such a fault changes no law (see `MagicModel`). At q = 2 proportionality is equality:
    group columns and rows together when they fit in a batch. Otherwise the columns and non-empty rows are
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
    if d == 2 and n_cols + len(row_sizes) <= _LINE_BATCH and len(ctgt) + len(row_tgt) <= _LINE_BATCH:
        ptr = np.concatenate((cptr, row_ptr[1:] + len(ctgt)))
        groups = _line_groups(ptr, np.concatenate((ctgt, row_tgt)), np.concatenate((cval, row_val)))
        # Group numbers follow first appearance, and no gauge column is empty.
        return groups[n_cols:] <= groups[:n_cols].max()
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


class _FaultTable:
    """
    The fault table and the mechanisms, shared by `MagicModel` and `MagicDetectorErrorModel`.

    A subclass has the arrays probability, generator_ptr, table_index, tables, f_ptr, f_target,
    f_value, tau_ptr, tau_axis and tau_value of `MagicModel`, a `dimension`, and an `_axes`
    property that returns the object with the axes: dimension, lam, num_targets, num_axes,
    num_gauge_columns, axis_sign, axis_phase, the CSR rows img and kappa and the methods `img`
    and `kappa`.
    """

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

        The table stores the chain row of tau (section 15.1 of `MAGIC.md`). This is its prefix
        sum along each chain, so it costs the length of the chains from the row's first entry on.

        Args:
            r (int): The row.

        Returns:
            dict: {axis: value}, in increasing axis order. Empty for a fault that rotates nothing.

        Raises:
            IndexError: If r is not in [0, num_rows).
        """
        return _expand(self._axes, self._chain_row(self._row(r)))

    def _chain_row(self, r: int) -> dict:
        """The stored chain row of tau of row r, {axis: value}."""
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
        f, chain = self._fault_chain(rows, values)
        return f, _expand(self._axes, chain)

    def _fault_chain(self, rows, values) -> tuple:
        """(f, chain totals) of the rows with the coefficients `values`."""
        d = self.dimension
        f, chain = {}, {}
        for r, c in zip(rows, values):
            _add_row(f, self.f(r), c, d)
            _add_row(chain, self._chain_row(r), c, d)
        return f, chain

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
        F, chain = self._totals_chain(faults)
        return F, _expand(self._axes, chain)

    def _totals_chain(self, faults) -> tuple:
        """(F, chain totals) of a set of fired faults, as `totals` takes them."""
        d = self.dimension
        F, chain = {}, {}
        for m, coefficients in faults:
            rows = self.rows(m)
            if len(coefficients) != len(rows):
                raise ValueError(f"mechanism {m} has {len(rows)} rows, but {len(coefficients)} coefficients were "
                                 "given")
            values = []
            for j, c in enumerate(coefficients):
                try:
                    values.append(operator.index(c))
                except TypeError:
                    raise TypeError(f"coefficient {j} of mechanism {m} is {c!r} of type {type(c).__name__}, "
                                    "but coefficients must be integers") from None
            f, part = self._fault_chain(rows, values)
            _add_row(F, f, 1, d)
            _add_row(chain, part, 1, d)
        return F, chain

    def law(self, faults, *, postselect=None):
        """
        The exact law of the detectors and observables when exactly these faults fire.

        For one fault this is the single-fault law in closed form, equation (6.3) of `MAGIC.md`.

        With `postselect` (a bool mask over the detectors or detector indices, as for
        `MagicSampler.sample`, an empty one included) the result also holds the fields of xtim's
        `XdemLaw`: the probability that every masked detector is 0, and given that, the
        probability that each observable is not 0 and that all of them are 0. Each is exact: a
        power of 1/q, or 0 or 1 - 1/q for a marginal.

        Args:
            faults: Pairs (mechanism, coefficients) as `fault` takes them.
            postselect (optional): The detectors that must be 0. Defaults to None.

        Returns:
            CosetLaw: The offset and the coin space, see `MagicAnalysis.law`. With `postselect`,
                a `sdim.magic.MagicLaw` with the same two fields first.

        Raises:
            IndexError: If a mechanism is not in [0, num_mechanisms).
            TypeError: If a coefficient is not an integer.
            ValueError: If a mechanism gets a number of coefficients other than its number of rows,
                or `postselect` is not a valid mask.
        """
        law = _law_chain(self._axes, *self._totals_chain(faults))
        if postselect is None:
            return law
        from ._magic_law import postselected
        an = self._axes
        mask = _postselect_indices(postselect, int(an.num_detectors))
        return postselected(law, int(an.dimension), int(an.num_detectors), int(an.num_observables), mask)

    def compile_sampler(self, seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                        dtype=np.int64) -> "MagicSampler":
        """
        Packs the model once, for an exact sampler that draws many batches from it.

        See `MagicSampler`. The sampler keeps its own packed copy of the model.

        Args:
            seed (int, sequence of ints or np.random.SeedSequence, optional): Seed of the
                sampler's stream. Fresh entropy is used if None.
            dtype (optional): Integer dtype of the arrays the sampler returns, or "auto", as in
                `sdim.dem`. Defaults to np.int64.

        Returns:
            MagicSampler: The sampler.

        Raises:
            ValueError: If dtype is not valid or cannot hold q - 1, or a mechanism probability
                is NaN.
        """
        return MagicSampler(self, seed, dtype)

    def sample(self, shots: int, seed: int | Sequence[int] | np.random.SeedSequence | None = None, dtype=np.int64,
               *, postselect=None):
        """
        Samples detector and observable values exactly, as `compile_sampler(seed, dtype).sample(shots, postselect=...)`.

        Args:
            shots (int): Number of samples. With `postselect`, the number of attempted shots.
            seed (int, sequence of ints or np.random.SeedSequence, optional): Seed of the
                sampler. Fresh entropy is used if None.
            dtype (optional): Integer dtype of the arrays, or "auto". Defaults to np.int64.
            postselect (optional): The detectors that must be 0 in a kept shot, as for
                `MagicSampler.sample`. Defaults to None, which keeps every shot.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape (shots, num_detectors) and
                observable values with shape (shots, num_observables), as residues mod q, shifts
                from the noiseless values. With `postselect`, the kept shots only, and a third
                item: the number of discarded shots, an int.

        Raises:
            TypeError: If shots is not an integer.
            ValueError: If shots is negative, dtype is not valid or cannot hold q - 1, a
                mechanism probability is NaN, or `postselect` is not valid (see
                `MagicSampler.sample`).
        """
        return self.compile_sampler(seed, dtype).sample(shots, postselect=postselect)

    def to_generator_lines(self, *, approximate: bool = False) -> GeneratorLineModel:
        """
        The first-order decoder model: one line per basis vector of a subspace per mechanism.

        This is the input of a decoder (union-find, matching) that reads independent line
        mechanisms, as `DetectorErrorModel.to_generator_lines` gives them for a Clifford circuit.
        The decoders of shepherd take the result as they take any detector error model. It is
        not for sampling: sampling always uses the exact form (`sample`, `compile_sampler`).

        The subspace of a mechanism. Write (f_i, tau_i) for its rows, tau_i on the live axes
        (the axes with a non-empty row img), and sum over the live axes g. By equations (6.1)
        and (6.2) of `MAGIC.md` a fault with coefficients c has outcomes uniform on offset(c) +
        coins(c), with

            offset(c) = sum_i c_i A_i + sum_(i <= i') c_i c_i' B_ii'   (B up to a scale),
            coin row k = sum_i c_i w_ik,
            A_i   = f_i + lam sum_g sigma_g tau_ig b_g img_g,
            B_ii' = sum_g sigma_g tau_ig tau_i'g img_g,
            w_ik  = sum_g sigma_g tau_ig kappa_gk img_g.

        The span S of the A_i, B_ii' and w_ik is the smallest subspace that holds every outcome
        of every fault of the mechanism (section 6.6 of the note). The method gives these
        vectors, with the mechanism's probability, to the basis rule of
        `DetectorErrorModel.to_generator_lines`: one line per basis vector of S, each with
        probability pi, chosen greedily by weight, and nothing depends on q. A mechanism whose
        faults change nothing gets no line. An axis with an empty row img changes no outcome and
        is left out.

        What the lines hold and what they do not. On a mechanism that rotates no live axis S is
        the span of its rows f, and the lines are what `DetectorErrorModel.to_generator_lines`
        gives, so on a circuit without T gates the result is that of the detector error model of
        the circuit. For a mechanism that rotates a live axis the lines contain the support of its
        exact law, and they do not keep the law: they put independent uniform coefficients on a
        basis of S, while the exact outcome is uniform on offset(c) + coins(c) for one c. The
        quadratic term of the offset is not a term of the model, it is only a direction of S.
        This is why it is called a first-order decoder model. The result is then marked
        `approximate`, and its `sample` and `compile_sampler` refuse.

        Cost. A mechanism with r rows whose rotated live axes touch K gauge columns in their rows
        kappa gives at most r + r (r + 1) / 2 + r K generators, each with at most the entries of
        its rows f and of the rows img of its rotated axes. No generator depends on a value of a
        coefficient. The time is that of `DetectorErrorModel.to_generator_lines` on these
        generators, polynomial in their number and in the targets they touch per mechanism, and
        linear in the number of mechanisms. Nothing depends on q.

        Args:
            approximate (bool): Replace each table mechanism by first-order lines, as
                `DetectorErrorModel.to_generator_lines` does. A table mechanism with a row
                of its table that rotates a live axis gets the line of each row's shift or
                offset and the lines of a basis of each row's coin space, grouped by line, with
                pi = min(1, t q / (q - 1) + s): t is the total of the rows whose shift or offset
                lies on the line and s the total of the rows that have it as a coin line. Only
                the rows of the table count, not its coordinates. Defaults to False, which
                refuses a model with a table mechanism.
                Decoders pass True.

        Returns:
            sdim.dem.GeneratorLineModel: Line mechanisms. `line_mechanism[i]` is the mechanism
                of this model that line i came from. `approximate` is True when a mechanism
                rotates a live axis, has a subspace of rank 2 or more, or is a table mechanism.

        Raises:
            ValueError: If the model has a table mechanism and `approximate` is False, or a
                table mechanism that rotates no live axis is not consistent with its table.
        """
        an = self._axes
        n_real = an.num_targets
        if not approximate:
            tabled = np.flatnonzero(self.table_index >= 0)
            if len(tabled):
                m = int(tabled[0])
                name = f" ({self.source(m)})" if self.source(m) else ""
                raise ValueError(f"to_generator_lines does not support table mechanisms unless approximate=True, "
                                 f"and mechanism {m}{name} is one. A general Pauli channel is not a subgroup, so it "
                                 "has no basis of lines. Pass approximate=True for first-order lines, at most one "
                                 "per row of the table.")
        with _gc_paused():
            mechanisms, origin, rotating = self._line_mechanisms(n_real)
            dem = DetectorErrorModel(int(an.dimension), an.num_detectors, an.num_observables, mechanisms,
                                     list(an.detector_labels), list(an.observable_labels))
        lines = dem.to_generator_lines(approximate=bool(approximate))
        lines.line_mechanism = [origin[i] for i in lines.line_mechanism]
        lines.approximate = lines.approximate or rotating
        return lines

    def _line_mechanisms(self, n_real: int) -> tuple:
        """
        The mechanisms whose generator lines `to_generator_lines` takes, the mechanism of this model each came from, and whether one rotates a live axis.

        A subgroup mechanism whose rows rotate a live axis becomes a subgroup mechanism on the
        generators of `_chain_support_generators`. A table mechanism with a row of its table that
        rotates a live axis becomes the line mechanisms of `_rotating_table_lines`. Any other
        mechanism keeps its rows f, and its table.
        """
        an = self._axes
        d = int(an.dimension)
        rows_of = _mechanism_rows(self)
        gptr, tindex, prob = self.generator_ptr.tolist(), self.table_index.tolist(), self.probability.tolist()
        all_rows = [rows_of(m) for m in range(self.num_mechanisms)]
        batch = [m for m, (_, rotates) in enumerate(all_rows) if rotates and tindex[m] < 0]
        parts = dict(zip(batch, _batched_support_parts([all_rows[m][0] for m in batch], d, an)))
        mechanisms, origin = [], []
        rotating = False
        for m in range(self.num_mechanisms):
            rows, rotates = all_rows[m]
            if tindex[m] >= 0:
                table = self.tables[tindex[m]]
                found = _rotating_table_lines(table, rows, d, an)
                if found is None:
                    mechanisms.append(ErrorMechanism(prob[m], [f for f, _ in rows], self.source(m), table))
                    origin.append(m)
                else:
                    rotating = True
                    mechanisms.extend(ErrorMechanism(pi, [line], self.source(m)) for line, pi in found)
                    origin.extend([m] * len(found))
            elif rotates:
                rotating = True
                mechanisms.append(ErrorMechanism(prob[m], _chain_support_generators(rows, d, an, parts[m]),
                                                 self.source(m)))
                origin.append(m)
            else:
                mechanisms.append(ErrorMechanism(prob[m], [f for f, _ in rows if f], self.source(m)))
                origin.append(m)
        return mechanisms, origin, rotating


def _mechanism_rows(model):
    """
    A function of a mechanism m that returns (rows, rotates): its rows as pairs (f, chain row)
    of dicts, the chain row keyed by axis, and whether one of them rotates an axis with a
    non-empty row img. The chain rows are those of `_chain_rows`, so a row that rotates no live
    axis has an empty chain row.
    """
    an = model._axes
    d = int(an.dimension)
    n_real = an.num_targets
    order = _chains_of(an).order.tolist()
    row_ptr, row_tgt, row_val, rotates = _chain_rows(model)
    rptr, rtgt, rval, rot = row_ptr.tolist(), row_tgt.tolist(), row_val.tolist(), rotates.tolist()
    gptr = model.generator_ptr.tolist()

    def rows_of(m):
        rows, any_rotates = [], False
        for r in range(gptr[m], gptr[m + 1]):
            f, chain = {}, {}
            for e in range(rptr[r], rptr[r + 1]):
                t = rtgt[e]
                if t < n_real:
                    f[t] = rval[e] % d
                else:
                    chain[order[t - n_real]] = rval[e] % d
            rows.append((f, chain))
            any_rotates = any_rotates or rot[r]
        return rows, any_rotates

    return rows_of


def _product_increments(axes, first: dict, second: dict) -> dict:
    """
    The chain totals of the product tau tau' of two rows given by their chain rows (section 15.3).

    tau and tau' are constant between the positions of their entries, so their product is too.
    The result has, at each such position, the change of the product there, so that its prefix
    sums along each chain are tau_g tau'_g.
    """
    d = int(axes.dimension)
    order, position, ch_end, _ = _chain_lists(axes)
    entries = sorted([(position[g], 0, v) for g, v in first.items()] + [(position[g], 1, v) for g, v in second.items()])
    out: dict = {}
    i = 0
    while i < len(entries):
        end = ch_end[entries[i][0]]
        values = [0, 0]
        product = 0
        while i < len(entries) and entries[i][0] < end:
            p = entries[i][0]
            while i < len(entries) and entries[i][0] == p:
                values[entries[i][1]] = (values[entries[i][1]] + entries[i][2]) % d
                i += 1
            new = values[0] * values[1] % d
            if new != product:
                out[order[p]] = (new - product) % d
                product = new
    return out


def _chain_support_generators(rows, d: int, axes, parts=None) -> list:
    """
    Generators of the smallest subspace that holds every outcome of a subgroup mechanism.

    Write the rows of the mechanism as (f_i, tau_i) and sum over the axes g with a non-empty row
    img. A fault with coefficients c has the offset sum_i c_i A_i + sum_(i <= i') c_i c_i' B_ii'
    (up to a non-zero scale of each B) and the coin rows sum_i c_i w_ik, by equations (6.1) and
    (6.2) of `MAGIC.md`, with

        A_i   = f_i + lam sum_g sigma_g tau_ig b_g img_g,
        B_ii' = sum_g sigma_g tau_ig tau_i'g img_g,       for i <= i',
        w_ik  = sum_g sigma_g tau_ig kappa_gk img_g,      for each gauge column k.

    The sums are computed in chain form (section 15.3): the sum over g of sigma_g times a
    function that is constant on the pieces of tau_i (or of tau_i tau_i') is the sum over its
    terms (run, W, A) of W A times the run's rows. kappa is read in the coordinates of section
    15.4, which changes the vectors w_ik but not their span over k. For q >= 3 the monomials c_i
    and c_i c_i' are linearly independent functions on F_q^r, so the span of these vectors is the
    span of all outcomes of all faults (section 6.6 of the note). The zero vectors are left out.

    Args:
        rows (list): (f, chain row) dicts per row, as `_mechanism_rows` gives them.
        d (int): The dimension.
        axes: The `MagicAnalysis` or `MagicDetectorErrorModel` with the axes.

    Returns:
        list: The non-zero generators as dicts, A first, then B, then w.
    """
    a_rows, others = parts if parts is not None else _chain_support_parts(rows, d, axes)
    return [g for g in a_rows + others if g]


def _support_increments(rows, axes) -> list:
    """
    The chain totals whose terms `_chain_support_parts` reads: the chain row of each row, then the
    product of the rows i and i' for i <= i' in the order (0, 0), (0, 1), ..., (1, 1), ...
    """
    pairs = [(i, j) for i in range(len(rows)) for j in range(i, len(rows))]
    return [chain for _, chain in rows] + [_product_increments(axes, rows[i][1], rows[j][1]) for i, j in pairs]


def _batched_support_parts(mechanism_rows: list, d: int, axes) -> list:
    """
    `_chain_support_parts` of each list of rows in `mechanism_rows`, with one call of the terms kernel for all.

    A mechanism whose chain rows are all empty rotates nothing: its vectors are A_i = f_i and zero
    vectors B, and it needs no terms.
    """
    if d == 2:
        # The faults of one and two rows of each mechanism over F_2 (section 19.9 of the note).
        return _magic_qubit.batched_support_parts(mechanism_rows, axes)
    rotating = [any(chain for _, chain in rows) for rows in mechanism_rows]
    increments = [_support_increments(rows, axes) if rot else [] for rows, rot in zip(mechanism_rows, rotating)]
    flat = [inc for incs in increments for inc in incs]
    terms = _terms(axes, flat) if any(flat) else [[] for _ in flat]
    out, at = [], 0
    for rows, rot, incs in zip(mechanism_rows, rotating, increments):
        if not rot:
            n = len(rows)
            out.append(([dict(f) for f, _ in rows], [{} for _ in range(n * (n + 1) // 2)]))
            continue
        out.append(_chain_support_parts(rows, d, axes, terms[at:at + len(incs)]))
        at += len(incs)
    return out


def _chain_support_parts(rows, d: int, axes, terms=None) -> tuple:
    """
    The vectors of `_chain_support_generators`, with the zero ones kept: (A, others).

    A[i] is A_i of row i, an empty dict when it is zero. `others` lists the B_ii' for i <= i' in
    the order (0, 0), (0, 1), ..., (1, 1), ..., then the w_ik row by row in gauge column order.
    `ExactCorrector` reads the coefficient of a line of the first-order model on the A_i, so it
    needs A_i at its row. `terms`, when given, are the terms of `_support_increments(rows, axes)`,
    so that the terms of many mechanisms come from one call of the kernel.
    """
    lam = int(axes.lam)
    if terms is None:
        increments = _support_increments(rows, axes)
        terms = _terms(axes, increments) if any(increments) else [[] for _ in increments]
    run = _run_table(axes).__getitem__

    gens = []
    for (f, _), row_terms in zip(rows, terms):
        a_row = dict(f)
        for r, w, a in row_terms:
            phase, img, _ = run(r)
            _add_row(a_row, img, lam * w * a % d * phase, d)
        gens.append(a_row)
    for row_terms in terms[len(rows):]:
        b_row: dict = {}
        for r, w, a in row_terms:
            _add_row(b_row, run(r)[1], w * a, d)
        gens.append(b_row)
    for row_terms in terms[:len(rows)]:
        coins: dict = {}
        for r, w, a in row_terms:
            _, img, kap = run(r)
            for k, y in kap.items():
                _add_row(coins.setdefault(k, {}), img, w * a % d * y, d)
        gens.extend(coins[k] for k in sorted(coins))
    return gens[:len(rows)], gens[len(rows):]


def _support_parts(rows, d: int, lam: int, axis) -> tuple:
    """
    The vectors A_i, B_ii' and w_ik of `_chain_support_parts` from per-axis rows, by the formulas of section 6.6.

    This is the per-axis form, kept as a reference for tests: rows are (f, tau) dicts with tau
    keyed by axis, and `axis(g)` returns (sigma_g, b_g, img_g, kappa_g) with kappa_g in the
    coordinates of section 5.5. The cost grows with the axes that tau reaches, so `sdim.magic`
    itself uses the chain form.
    """
    gens = []
    for f, tau in rows:
        a_row = dict(f)
        for a, t in tau.items():
            sign, phase, img, _ = axis(a)
            _add_row(a_row, img, lam * sign * t * phase, d)
        gens.append(a_row)
    for i, (_, tau) in enumerate(rows):
        for _, other in rows[i:]:
            b_row: dict = {}
            for a, t in tau.items():
                t2 = other.get(a)
                if t2:
                    sign, _, img, _ = axis(a)
                    _add_row(b_row, img, sign * t * t2, d)
            gens.append(b_row)
    for _, tau in rows:
        coins: dict = {}
        for a, t in tau.items():
            sign, _, img, kappa = axis(a)
            for k, y in kappa.items():
                _add_row(coins.setdefault(k, {}), img, sign * t * y, d)
        gens.extend(coins[k] for k in sorted(coins))
    return gens[:len(rows)], gens[len(rows):]


def _rotates_live(axes, chain: dict) -> bool:
    """Whether the prefix sums of a chain row {axis: value} are non-zero on an axis with a non-empty row img."""
    d = int(axes.dimension)
    _, position, ch_end, live = _chain_lists(axes)
    entries = sorted((position[g], v % d) for g, v in chain.items() if v % d)
    i = 0
    while i < len(entries):
        end = ch_end[entries[i][0]]
        total = 0
        while i < len(entries) and entries[i][0] < end:
            p, v = entries[i]
            total = (total + v) % d
            stop = entries[i + 1][0] if i + 1 < len(entries) and entries[i + 1][0] < end else end
            i += 1
            if total and live[stop] > live[p]:
                return True
    return False


def _rotating_table_lines(table, rows, d: int, axes):
    """
    The first-order lines of a table mechanism whose table has a row that rotates a live axis.

    Row k of the table, with coefficients c_k and probability p_k, adds F_k = sum_j c_kj f_j and
    T_k = sum_j c_kj tau_j. A row with T_k = 0 on every live axis is the plain shift F_k. A row
    that rotates a live axis has the exact law of `MagicAnalysis.law` at (F_k, T_k): its offset,
    and the basis of its coin space. The vectors are grouped by the line they span, as `sdim.dem`
    groups the shifts of a table (`DetectorErrorModel.to_lines`), in order of first appearance. A
    line gets

        pi = min(1, t q / (q - 1) + s),

    t the total of the rows whose shift or offset lies on it and s the total of the rows that
    have it as a line of their coin space. A line mechanism with probability pi is non-zero with
    probability pi (1 - 1/q): that is t for a shift, which is non-zero whenever its row fires, and
    p_k (1 - 1/q) for a coin line, which is non-zero unless its coin is 0. Zero vectors give no
    line, and a row with p_k = 0 that rotates gives none either.

    Args:
        table (PauliTable): The table.
        rows (list): (f, chain row) dicts of the coordinates, as `_mechanism_rows` gives them.
        d (int): The dimension.
        axes: The object with the axes, for the law.

    Returns:
        list or None: (line, pi) pairs, or None if no row with a positive probability rotates a
            live axis. The table is then read as `sdim.dem` reads it.
    """
    coefficients, probabilities = table.coefficients.tolist(), table.probabilities.tolist()
    totals = []
    rotates = False
    for row, p in zip(coefficients, probabilities):
        F, T = {}, {}
        for c, (f, chain) in zip(row, rows):
            if c % d:
                _add_row(F, f, c, d)
                _add_row(T, chain, c, d)
        live = _rotates_live(axes, T) if T else False
        totals.append((p, F, T, live))
        rotates = rotates or (live and p > 0)
    if not rotates:
        return None
    groups: dict = {}
    for p, F, T, live in totals:
        if not live:
            vectors = [(F, 0)]
        elif p > 0:
            law = _law_chain(axes, F, T)
            vectors = [(law.offset, 0)] + [(row, 1) for row in law.basis]
        else:
            continue
        for vector, coin in vectors:
            key, scaled = _canonical_line(vector, d)
            if key is None:
                continue
            group = groups.get(key)
            if group is None:
                group = groups[key] = (scaled, [], [])
            group[1 + coin].append(p)
    return [(scaled, min(1.0, math.fsum(shift) * d / (d - 1) + math.fsum(coin)))
            for scaled, shift, coin in groups.values()]


@dataclass(eq=False)
class MagicModel(_FaultTable):
    """
    The extended detector error model of a noisy Clifford+T circuit, as flat arrays.

    It holds the analysis of the circuit, the fault table and the mechanisms. This is what an
    exact sampler and a first-order model for decoders are built from.

    The fault table. A row is one unit fault, or one merged line of unit faults. Row r stores

    - f: its shift of the detectors and observables, entries f_ptr[r]:f_ptr[r + 1] of f_target
      and f_value. This is the generator that `sdim.dem` gives.
    - tau: its shift of the axes of the later T gates in chain form (section 15.1 of
      `MAGIC.md`), entries tau_ptr[r]:tau_ptr[r + 1] of tau_axis and tau_value. The entry on
      axis g is tau_g minus tau of the parent of g (`MagicAnalysis.axis_parent`), or tau_g for
      an axis without a parent, so tau_g is the sum of the entries of g and of the axes before
      it on its chain. `tau(r)` returns tau_g per axis. On a qudit with many T gates in a row of
      checks the chain row has one entry where tau has one per later gate.

    Both are CSR arrays of int64 with indices in increasing order and values in [1, q). The
    quadratic Pauli term of a fault is not stored. It is M_g = lam sigma_g T_g**2 / 2 of the
    totals T_g = sum of tau over all fired faults (section 4 of `MAGIC.md`), so it has cross
    terms between the faults of one shot and is only defined per shot. `law` and `MagicAnalysis.law`
    compute it from the totals, by the terms of section 15.3: one per stretch of a chain whose
    total is constant and whose signs do not add up to 0 mod q.

    The mechanisms. Mechanism m fires with probability probability[m], independently of the
    others, and has the rows generator_ptr[m]:generator_ptr[m + 1] as its generators.

    - A subgroup mechanism (table_index[m] = -1) adds a_1 row_1 + a_2 row_2 + ... to the totals
      (F, T), with each a_j uniform on Z_q. Its generators are its non-empty rows.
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
        tau_ptr, tau_axis, tau_value (np.ndarray): tau of each row over the axes, in chain form.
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
        """The qudit dimension q."""
        return self.analysis.dimension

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

    @property
    def _axes(self) -> MagicAnalysis:
        """The analysis, which holds the axes."""
        return self.analysis

    def to_dem(self) -> "MagicDetectorErrorModel":
        """
        The mechanisms of the model and the axes their law needs, exactly, as a `MagicDetectorErrorModel`.

        The result keeps the fault table, the mechanisms, their probabilities and names, and for
        every axis sigma_g, b_g, img_g and kappa_g, also for an axis whose row img is empty. It
        drops what describes the circuit (the instructions, the gauge events, zeta, the noiseless
        values, the noise gates). Its `law`, `sample` and `compile_sampler` give what this model
        gives, and its text form reads back to an equal object. The arrays are shared with this
        model where they are int64 already, so the time and the memory are linear in the number
        of mechanisms (one name each) and do not depend on q.

        Returns:
            MagicDetectorErrorModel: The exported model.
        """
        an = self.analysis
        d = an.dimension
        return MagicDetectorErrorModel(
            d, an.num_detectors, an.num_observables, an.num_gauge_columns, an.axis_sign,
            np.asarray(an.axis_phase, dtype=np.int64) % d, an.img_ptr, an.img_target, an.img_value, an.kappa_ptr,
            an.kappa_column, an.kappa_value, self.probability, self.generator_ptr, self.table_index, self.tables,
            self.f_ptr, self.f_target, self.f_value, self.tau_ptr, self.tau_axis, self.tau_value,
            sources=[self.source(m) for m in range(self.num_mechanisms)],
            detector_labels=list(an.detector_labels), observable_labels=list(an.observable_labels),
            axis_parent=an.axis_parent)


def _seen_rows(faults: tuple) -> np.ndarray:
    """Which unit-fault rows of the sweep change a target or an axis, as a bool array over the unit faults."""
    _, row_ptr, _, _, shift = faults
    seen = np.diff(row_ptr) > 0
    seen[shift] = False
    return seen


def _build_model(analysis: MagicAnalysis, faults: tuple, merge: bool, *, merge_before: int | None = None,
                 seen: np.ndarray | None = None) -> MagicModel:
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
        merge_before (int | None): Keep gates from this instruction onward separate, in circuit order.
        seen (np.ndarray | None): With merge=False, the unit faults to keep in place of `_seen_rows(faults)`,
            which it must include. Models of one circuit with other targets then number their
            mechanisms and rows alike, and a fault that one of them does not see has an empty row.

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
    nonempty = sizes > 0 if seen is None else seen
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
        mergeable = (rank == 1) & ~has_table
        if merge_before is not None:
            mergeable &= noise.instruction < merge_before
        ones = np.flatnonzero(keep & mergeable)
        higher = np.flatnonzero(keep & ~mergeable)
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
    chain target, unit fault) that meet. The chain targets of section 15 of `MAGIC.md` keep this
    linear in the rounds of a qudit that is checked many times with T gates around each check.
    Nothing depends on q, and no array has two circuit-sized dimensions.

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


# ------------------------------------------------------------------------------ the exported model
# The first line of a file written by `MagicDetectorErrorModel.write_to_file`.
_TEXT_HEADER = "# sdim extended qudit detector error model (format: qxdem v1)"
# A model with chain parents (`parent=A<h>` on an AXIS line) is written as qxdem v2. The body of a
# model without parents is the same in both versions.
_TEXT_HEADER_V2 = "# sdim extended qudit detector error model (format: qxdem v2)"
# A model with an axis of weight other than +1 and -1 (an AXIS line with T^<w>) is written as qxdem v3.
_TEXT_HEADER_V3 = "# sdim extended qudit detector error model (format: qxdem v3)"
_HEADER_NAMES = ("DIMENSION", "DETECTORS", "OBSERVABLES", "AXES", "GAUGE")
_SIGN_NAMES = {1: "T", -1: "T_INV"}
_SIGN_OF_NAME = {"T": 1, "T_INV": -1}


# The modulus of the weight of a rotation, the order of T (q for q >= 5, 9 at q = 3, 8 at q = 2), and
# a weight as its signed residue: the helpers of sdim.gatedata.
_weight_modulus = t_phase_order
_signed_weight = signed_t_weight


def _is_rotation_weight(w: int, d: int) -> bool:
    """Whether T^w is not a Clifford gate: lam w is a unit mod q at odd q, and w is odd at q = 2."""
    return w % 2 == 1 if d == 2 else w % d != 0


def _weight_name(w: int, d: int) -> str:
    """The gate kind of an AXIS line: T, T_INV, or T^<w> with w the residue mod W (qxdem v3)."""
    return _SIGN_NAMES.get(w) or f"T^{w % _weight_modulus(d)}"


def _int_array(x, name: str) -> np.ndarray:
    """
    x as a one-dimensional contiguous int64 array.

    Raises:
        TypeError: If x does not hold integers.
        ValueError: If x is not one-dimensional.
    """
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, not of shape {a.shape}")
    if a.size == 0:
        return np.zeros(0, dtype=np.int64)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"{name} must hold integers, not values of dtype {a.dtype}")
    return np.ascontiguousarray(a, dtype=np.int64)


def _check_ptr(name: str, ptr: np.ndarray, rows: int, entries: int, what: str) -> None:
    """Raises a ValueError unless ptr has rows + 1 non-decreasing entries from 0 to `entries`."""
    if len(ptr) != rows + 1 or ptr[0] != 0 or ptr[-1] != entries or (np.diff(ptr) < 0).any():
        raise ValueError(f"{name} must have {rows + 1} non-decreasing entries from 0 to {entries}, one per "
                         f"{what} and one more")


def _check_rows(name: str, ptr: np.ndarray, index: np.ndarray, value: np.ndarray, rows: int, columns: int,
                d: int, what: str) -> None:
    """
    Checks the CSR rows (ptr, index, value): `rows` rows over `columns` columns, indices in
    increasing order within a row and values in [1, q).

    Raises:
        ValueError: Naming the array and the first fault.
    """
    if len(index) != len(value):
        raise ValueError(f"{name} has {len(index)} indices and {len(value)} values")
    _check_ptr(f"{name}_ptr", ptr, rows, len(index), "row")
    if not len(index):
        return
    if index.min() < 0 or index.max() >= columns:
        bad = int(index.max()) if index.max() >= columns else int(index.min())
        raise ValueError(f"{name} names {what} {bad}, but the model has {columns}")
    if value.min() < 1 or value.max() >= d:
        raise ValueError(f"the values of {name} must be residues in [1, {d}), and one is "
                         f"{int(value.min()) if value.min() < 1 else int(value.max())}")
    step = np.diff(index) > 0
    starts = ptr[1:-1]
    step[starts[(starts > 0) & (starts < len(index))] - 1] = True
    if not step.all():
        raise ValueError(f"the entries of each row of {name} must be in increasing order, without repeats")


def _single_line(text: str) -> bool:
    """Whether a source reads back unchanged from a comment: one line, no space at either end."""
    return text == "" or (text.splitlines() == [text] and text.strip() == text)


@dataclass(eq=False)
class MagicDetectorErrorModel(_FaultTable):
    """
    The mechanisms of a `MagicModel`, exactly, with the axes that their law needs.

    `MagicModel.to_dem` and `to_dem` make one. It is the model of section 5 of `MAGIC.md` in
    residue form, without the circuit: the fault table, the mechanisms, and for each `T` or
    `T_INV` gate the sign sigma_g, the phase b_g, the row img_g over the detectors and
    observables and the gauge row kappa_g (for the rotation of a decomposed or merged gate, its
    weight w_g in place of the sign). These are all that the law of a fault set reads
    (equations (6.1) and (6.2)), so `law`, `sample` and `compile_sampler` give what the
    `MagicModel` gives, sample for sample with the same seed. It has a text form (`str`,
    `from_text`, `write_to_file`, `read_from_file`) that reads back to an equal object.

    Every axis of the model is kept, also an axis whose row img is empty. Such an axis changes no
    outcome, and the sampler and `to_generator_lines` leave it out, but its entries tau are part
    of the fault table: an operator form of the model (section 5.4 of the note) reads them.

    The axes are in chain form (section 15 of the note): `axis_parent` names the previous axis
    of each axis's chain, or -1. The rows kappa and the entries tau of an axis with a parent are
    differences: kappa_g is the sum of the stored rows of g and of the axes before it on its
    chain, and so is tau_g. `kappa(g)` and `tau(r)` return the sums. A model whose axes have no
    parent stores kappa_g and tau_g themselves.

    The mechanisms are those of `MagicModel`: mechanism m fires with probability probability[m]
    and has the rows generator_ptr[m]:generator_ptr[m + 1]. A subgroup mechanism (table_index[m]
    = -1) adds a_1 row_1 + a_2 row_2 + ... to the totals (F, T) with each a_j uniform on Z_q. A
    table mechanism has one row per coordinate of tables[table_index[m]], and with probability
    table.probabilities[k] it adds sum_j table.coefficients[k, j] row_j. A row is a shift f of the
    targets and a shift tau of the axes. Targets 0 to num_detectors - 1 are the detectors and
    target num_detectors + k is observable k.

    The constructor turns the arrays into int64 (probability into float64) and checks them, in
    time linear in their length. `str` and `write_to_file` refuse what would not read back
    exactly (a source on more than one line, a label with a lone surrogate pair).

    The text form, one item per line after the header comments:

        DIMENSION d
        DETECTORS n
        OBSERVABLES m
        AXES N
        GAUGE K
        DETECTOR D0 "label"                   (labels as JSON string literals, only non-empty ones)
        LOGICAL_OBSERVABLE L0 "label"
        AXIS A0 T b D0=1 D3=2 L0=1 | K0=1 K5=4
        AXIS A1 T_INV b | K2=1
        AXIS A2 T_INV b parent=A0 D3=1 | K6=2
        TABLE T0 2 p:c_1,c_2 p:c_1,c_2 ...
        ERROR(p) D0=1 A1=2 | D2=4 # source
        ERROR[T0] D0=1 | 0 # source

    The five header lines come first, DIMENSION first. `AXIS A<g>` lines come in axis order,
    one per axis: the gate kind (`T` for sigma_g = +1, `T_INV` for -1, `T^<w>` for another weight
    w, the residue mod 9 at q = 3 and mod q otherwise), b_g, `parent=A<h>` for
    an axis with a parent h < g, the entries of img_g and, after the `|`, the stored row kappa
    over the gauge columns `K<k>` (kappa_g itself for an axis without a parent). A text with a
    `parent=` is format qxdem v2, and `write_to_file` says so in its header; a model without
    parents writes the text of qxdem v1 unchanged, and v1 text reads as before. A text with a
    `T^<w>` is format qxdem v3, and v1 and v2 texts read as before. A `TABLE` line is a
    table of `sdim.dem` in the format of `DetectorErrorModel.__str__`, and every `TABLE` line
    comes before the first `ERROR` line. An `ERROR(p)` line is a subgroup mechanism with
    probability p, an `ERROR[T<k>]` line a table mechanism on table k with the table's total as
    its probability. Its rows are separated by `|`. A row lists its entries `D<j>=v` and
    `L<k>=v` of f and `A<g>=v` of tau, and an empty row is written `0`, for both kinds of
    mechanism (a mechanism with no row has nothing after the probability). Probabilities are
    written by `repr` and values as residues in [1, q). The source after `#` is optional. A value
    is read mod q, and repeated entries of one row add up.

    Attributes:
        dimension (int): The qudit dimension q, a prime below 2**31.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of logical observables.
        num_gauge_columns (int): Number of gauge columns, the columns of the rows kappa.
        axis_sign (np.ndarray): The weight of each axis: +1 for `T`, -1 for `T_INV`, and in general a
            signed residue in (-W/2, W/2] with W = 8 at q = 2, 9 at q = 3 and q otherwise, odd at q = 2
            and not 0 mod q otherwise.
        axis_phase (np.ndarray): b_g of each axis, a residue in [0, q).
        img_ptr, img_target, img_value (np.ndarray): img_g of each axis as CSR rows over the
            targets.
        kappa_ptr, kappa_column, kappa_value (np.ndarray): The stored gauge row of each axis as
            CSR rows over the gauge columns: kappa_g, or its chain row for an axis with a parent.
        probability (np.ndarray): float64, the firing probability of each mechanism, in [0, 1].
            For a table mechanism, the total of its table.
        generator_ptr (np.ndarray): The rows of each mechanism.
        table_index (np.ndarray): Index in `tables` of the table of each mechanism, or -1.
        tables (list): `sdim.dem.PauliTable` objects.
        f_ptr, f_target, f_value (np.ndarray): f of each row over the targets.
        tau_ptr, tau_axis, tau_value (np.ndarray): tau of each row over the axes, in chain form.
        sources (list): The name of each mechanism, "" if it has none. A shorter list is padded
            with "".
        detector_labels (list): Label of each detector, "" if it has none, padded the same way.
        observable_labels (list): Label of each observable, padded the same way.
        axis_parent (np.ndarray): The parent of each axis in its chain, or -1. None (the default)
            gives every axis no parent.

    Raises:
        MagicCircuitError: `UNSUPPORTED_DIMENSION`, if q is not a prime below 2**31.
        TypeError: If an array does not hold integers (probability: numbers), or a table is not
            a `PauliTable`.
        ValueError: If a count is negative, an array has the wrong length, a pointer array is not
            non-decreasing from 0 to the number of entries, an index is out of range or not
            increasing within its row, a value is not a residue in [1, q) (b_g in [0, q)), a weight
            is not a signed residue or makes a Clifford gate, a parent is not -1 or an earlier axis or is the parent of two axes, a
            probability is NaN or outside [0, 1], a table fails `PauliTable.check`, a table
            mechanism does not have one row per coordinate of its table or a probability other than
            its total, or there are more sources or labels than mechanisms, detectors or
            observables.
    """

    dimension: int
    num_detectors: int
    num_observables: int
    num_gauge_columns: int
    axis_sign: np.ndarray
    axis_phase: np.ndarray
    img_ptr: np.ndarray
    img_target: np.ndarray
    img_value: np.ndarray
    kappa_ptr: np.ndarray
    kappa_column: np.ndarray
    kappa_value: np.ndarray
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
    sources: list = field(default_factory=list)
    detector_labels: list = field(default_factory=list)
    observable_labels: list = field(default_factory=list)
    axis_parent: np.ndarray = None

    def __post_init__(self):
        d = self.dimension = operator.index(self.dimension)
        _check_dimension(d)
        for name in ("num_detectors", "num_observables", "num_gauge_columns"):
            value = operator.index(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be non-negative, not {value}")
            setattr(self, name, value)
        for name in ("axis_sign", "axis_phase", "img_ptr", "img_target", "img_value", "kappa_ptr", "kappa_column",
                     "kappa_value", "generator_ptr", "table_index", "f_ptr", "f_target", "f_value", "tau_ptr",
                     "tau_axis", "tau_value"):
            setattr(self, name, _int_array(getattr(self, name), name))
        probability = np.asarray(self.probability)
        if probability.ndim != 1:
            raise ValueError(f"probability must be one-dimensional, not of shape {probability.shape}")
        if probability.size and not (np.issubdtype(probability.dtype, np.floating)
                                     or np.issubdtype(probability.dtype, np.integer)):
            raise TypeError(f"probability must hold numbers, not values of dtype {probability.dtype}")
        self.probability = probability = np.ascontiguousarray(probability, dtype=np.float64)
        if np.isnan(probability).any() or (probability < 0.0).any() or (probability > 1.0).any():
            raise ValueError("every probability must be in [0, 1], and one is "
                             f"{float(probability[np.isnan(probability) | (probability < 0) | (probability > 1)][0])}")
        n_axes, n_real = len(self.axis_sign), self.num_targets
        modulus = _weight_modulus(d)
        rotation = (self.axis_sign % 2 == 1) if d == 2 else (self.axis_sign % d != 0)
        if n_axes and ((2 * self.axis_sign > modulus) | (2 * self.axis_sign <= -modulus) | ~rotation).any():
            raise ValueError("axis_sign must hold the weight of each axis as a signed residue in (-W/2, W/2] with "
                             f"W = {modulus} (+1 for T, -1 for T_INV), and not a weight that makes the rotation a "
                             f"Clifford gate (0 mod {2 if d == 2 else d})")
        if len(self.axis_phase) != n_axes:
            raise ValueError(f"axis_phase has {len(self.axis_phase)} entries for {n_axes} axes")
        if n_axes and (self.axis_phase.min() < 0 or self.axis_phase.max() >= d):
            raise ValueError(f"axis_phase must hold residues in [0, {d})")
        if self.axis_parent is None:
            self.axis_parent = np.full(n_axes, -1, dtype=np.int64)
        self.axis_parent = parent = _int_array(self.axis_parent, "axis_parent")
        if len(parent) != n_axes:
            raise ValueError(f"axis_parent has {len(parent)} entries for {n_axes} axes")
        if n_axes and ((parent < -1) | (parent >= np.arange(n_axes))).any():
            g = int(np.flatnonzero((parent < -1) | (parent >= np.arange(n_axes)))[0])
            raise ValueError(f"axis_parent[{g}] is {int(parent[g])}; the parent of an axis is -1 or an earlier axis")
        linked = parent[parent >= 0]
        if len(np.unique(linked)) != len(linked):
            raise ValueError("axis_parent names an axis as the parent of two axes; a chain is a list of axes, so "
                             "each axis is the parent of at most one")
        _check_rows("img", self.img_ptr, self.img_target, self.img_value, n_axes, n_real, d, "target")
        _check_rows("kappa", self.kappa_ptr, self.kappa_column, self.kappa_value, n_axes, self.num_gauge_columns, d,
                    "gauge column")
        n_mech, n_rows = len(probability), len(self.f_ptr) - 1
        if n_rows < 0 or len(self.tau_ptr) != len(self.f_ptr):
            raise ValueError(f"f_ptr and tau_ptr must have one entry per row and one more, not {len(self.f_ptr)} "
                             f"and {len(self.tau_ptr)}")
        _check_ptr("generator_ptr", self.generator_ptr, n_mech, n_rows, "mechanism")
        _check_rows("f", self.f_ptr, self.f_target, self.f_value, n_rows, n_real, d, "target")
        _check_rows("tau", self.tau_ptr, self.tau_axis, self.tau_value, n_rows, n_axes, d, "axis")
        if len(self.table_index) != n_mech:
            raise ValueError(f"table_index has {len(self.table_index)} entries for {n_mech} mechanisms")
        self.tables = list(self.tables)
        if n_mech and (self.table_index.min() < -1 or self.table_index.max() >= len(self.tables)):
            raise ValueError(f"table_index must be -1 or the index of one of the {len(self.tables)} tables")
        for k, table in enumerate(self.tables):
            if not isinstance(table, PauliTable):
                raise TypeError(f"table {k} is of type {type(table).__name__}, not a PauliTable")
            try:
                table.check(d)
            except ValueError as error:
                raise ValueError(f"table {k}: {error}") from None
        counts = np.diff(self.generator_ptr)
        for m in np.flatnonzero(self.table_index >= 0).tolist():
            table = self.tables[int(self.table_index[m])]
            if counts[m] != table.num_coords:
                raise ValueError(f"mechanism {m} has {int(counts[m])} rows, but its table has {table.num_coords} "
                                 "coordinates; a table mechanism has one row per coordinate, empty ones included")
            if float(probability[m]) != table.probability:
                raise ValueError(f"mechanism {m} has probability {float(probability[m])!r}, but its table sums to "
                                 f"{table.probability!r}; the probability of a table mechanism is its table's total")
        for name, count in (("sources", n_mech), ("detector_labels", self.num_detectors),
                            ("observable_labels", self.num_observables)):
            values = _padded_labels(getattr(self, name), count)
            if len(values) != count:
                raise ValueError(f"{name} has {len(values)} entries, but the model has {count}")
            setattr(self, name, list(values))

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        for item in fields(self):
            a, b = getattr(self, item.name), getattr(other, item.name)
            if isinstance(a, np.ndarray):
                if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                    return False
            elif a != b:
                return False
        return True

    __hash__ = None

    @property
    def lam(self) -> int:
        """6 times the cubic coefficient of T: 2 at q = 3 and 1 for q >= 5."""
        return 2 if self.dimension == 3 else 1

    @property
    def num_targets(self) -> int:
        """Number of detectors and observables together."""
        return self.num_detectors + self.num_observables

    @property
    def num_axes(self) -> int:
        """Number of axes, one per `T` or `T_INV` gate of the circuit and per rotation of a decomposed gate."""
        return len(self.axis_sign)

    @property
    def axis_weight(self) -> np.ndarray:
        """The weight w_g of each axis as a residue in [0, W), W = 8 at q = 2, 9 at q = 3 and q otherwise."""
        return self.axis_sign % _weight_modulus(self.dimension)

    @property
    def _axes(self) -> "MagicDetectorErrorModel":
        """The model holds its axes itself."""
        return self

    def img(self, g: int) -> dict:
        """
        The row img_g of axis g.

        Args:
            g (int): The axis.

        Returns:
            dict: {target: value}, in increasing target order.

        Raises:
            IndexError: If g is not in [0, num_axes).
        """
        g = operator.index(g)
        if not 0 <= g < self.num_axes:
            raise IndexError(f"axis {g} is out of range: the model has {self.num_axes} axes")
        a, b = int(self.img_ptr[g]), int(self.img_ptr[g + 1])
        return dict(zip(self.img_target[a:b].tolist(), self.img_value[a:b].tolist()))

    def kappa(self, g: int) -> dict:
        """
        The gauge row kappa_g of axis g.

        Args:
            g (int): The axis.

        Returns:
            dict: {gauge column: value}, in increasing column order.

        Raises:
            IndexError: If g is not in [0, num_axes).
        """
        g = operator.index(g)
        if not 0 <= g < self.num_axes:
            raise IndexError(f"axis {g} is out of range: the model has {self.num_axes} axes")
        return _true_kappa(self, g)

    def source(self, m: int) -> str:
        """
        The name of mechanism m.

        Args:
            m (int): The mechanism.

        Returns:
            str: Its entry of `sources`.

        Raises:
            IndexError: If m is not in [0, num_mechanisms).
        """
        return self.sources[self._mechanism(m)]

    def target_name(self, j: int) -> str:
        """
        The name of target j in the text form.

        Args:
            j (int): The target.

        Returns:
            str: `D<j>` for a detector and `L<k>` for observable k.
        """
        return _target_name(j, self.num_detectors)

    # -------------------------------------------------------------------- text form
    def __str__(self) -> str:
        """
        The model in its text form (see the class docstring), without the header comments.

        `from_text` reads it back to an equal model. The size is linear in the entries of the
        model. Sparse readout columns need no table of names for unused targets.

        Raises:
            ValueError: If a source has a line break or a space at either end, or a label has a
                lone surrogate pair: they would not read back unchanged.
        """
        with _gc_paused():
            return self._text()

    def _text(self) -> str:
        """The body of `__str__`."""
        nd = self.num_detectors
        lines = [f"DIMENSION {self.dimension}", f"DETECTORS {nd}", f"OBSERVABLES {self.num_observables}",
                 f"AXES {self.num_axes}", f"GAUGE {self.num_gauge_columns}"]
        for prefix, labels in (("DETECTOR D", self.detector_labels), ("LOGICAL_OBSERVABLE L", self.observable_labels)):
            for i, label in enumerate(labels):
                if label:
                    if _SURROGATE_PAIR.search(str(label)):
                        raise ValueError(f"label {label!r} has a lone surrogate pair, which a JSON string literal "
                                         "reads back as one character; it cannot be written")
                    lines.append(f"{prefix}{i} {json.dumps(str(label))}")
        width = nd + self.num_observables
        sparse = (type(self.img_target) is type(self.f_target) is np.ndarray
                  and self.img_target.size + self.f_target.size < width
                  and self.img_target.ndim == self.f_target.ndim == 1
                  and self.img_target.dtype == self.f_target.dtype == np.int64)
        names = None if sparse else (
            [f"D{j}" for j in range(nd)] + [f"L{k}" for k in range(self.num_observables)])

        def sparse_name(t):
            # Match indexing the name list even after in-place edits of the target arrays.
            if t < 0:
                t += width
            if not 0 <= t < width:
                raise IndexError("list index out of range")
            return _target_name(t, nd)

        def entries(ptr, index, value, row, prefix=None):
            a, b = ptr[row], ptr[row + 1]
            if prefix is None:
                if names is None:
                    return [f"{sparse_name(t)}={v}" for t, v in zip(index[a:b], value[a:b])]
                return [f"{names[t]}={v}" for t, v in zip(index[a:b], value[a:b])]
            return [f"{prefix}{t}={v}" for t, v in zip(index[a:b], value[a:b])]

        img = (self.img_ptr.tolist(), self.img_target.tolist(), self.img_value.tolist())
        kap = (self.kappa_ptr.tolist(), self.kappa_column.tolist(), self.kappa_value.tolist())
        for g, (sign, phase, parent) in enumerate(zip(self.axis_sign.tolist(), self.axis_phase.tolist(),
                                                     self.axis_parent.tolist())):
            head = [f"AXIS A{g} {_weight_name(sign, self.dimension)} {phase}"] + (
                [f"parent=A{parent}"] if parent >= 0 else [])
            lines.append(" ".join(head + entries(*img, g) + ["|"] + entries(*kap, g, "K")))
        for k, table in enumerate(self.tables):
            rows = [f"{p!r}:{','.join(map(str, row))}"
                    for p, row in zip(table.probabilities.tolist(), table.coefficients.tolist())]
            lines.append(" ".join([f"TABLE T{k} {table.num_coords}"] + rows))
        f = (self.f_ptr.tolist(), self.f_target.tolist(), self.f_value.tolist())
        tau = (self.tau_ptr.tolist(), self.tau_axis.tolist(), self.tau_value.tolist())
        gptr = self.generator_ptr.tolist()
        for m, (p, k, source) in enumerate(zip(self.probability.tolist(), self.table_index.tolist(), self.sources)):
            if not _single_line(source):
                raise ValueError(f"the source of mechanism {m}, {source!r}, has a line break or a space at either "
                                 "end, so it would not read back from its comment unchanged")
            rows = [" ".join(entries(*f, r) + entries(*tau, r, "A")) or "0" for r in range(gptr[m], gptr[m + 1])]
            head = f"ERROR({p!r})" if k < 0 else f"ERROR[T{k}]"
            lines.append(" ".join([head] + [" | ".join(rows)] * bool(rows)) + (f" # {source}" if source else ""))
        return "\n".join(lines) + "\n"

    def write_to_file(self, path, comment: str = "") -> None:
        """
        Writes the model to a UTF-8 text file with LF line endings: header comments, then `str(self)`.

        Args:
            path (str or Path): Output path.
            comment (str, optional): Extra text, written as `#` lines in the header.

        Raises:
            ValueError: As `str(self)` raises.
        """
        chained = bool((self.axis_parent >= 0).any())
        weighted = bool((np.abs(self.axis_sign) != 1).any())
        header = [
            _TEXT_HEADER_V3 if weighted else _TEXT_HEADER_V2 if chained else _TEXT_HEADER,
            "# AXIS A<g> T|T_INV b img | kappa : axis g with sign, phase b_g, img_g over D<j> and L<k>,",
            "#   and kappa_g over the gauge columns K<k> (MAGIC.md section 5.2).",
            "# ERROR(p) row_1 | row_2 | ... : with probability p, add sum_j a_j row_j to (F, T),",
            "#   a_j i.i.d. uniform on Z_d; ERROR[Tk] adds the rows of one row of table Tk.",
            "# A row lists f over D<j> and L<k> and tau over A<g>; 0 is an empty row.",
            "# The law of a fault set is uniform on offset + coins (MAGIC.md section 6).",
        ]
        if weighted:
            header += [
                "# AXIS A<g> T^<w> b ... : an axis of weight w (the rotation T^w), a residue mod 9 at q = 3 and mod",
                "#   q otherwise; T is w = 1 and T_INV is w = -1 (MAGIC.md section 16).",
            ]
        if chained:
            header += [
                "# AXIS A<g> T|T_INV b parent=A<h> img | kappa : axis g follows axis h on its chain. Its kappa",
                "#   entries, and the A<g> entries of every row, are then differences: kappa_g = kappa_h + kappa",
                "#   and tau_g = tau_h + (entry), the chain form of MAGIC.md section 15.",
            ]
        if comment:
            header += ["# " + line for line in comment.splitlines()]
        Path(path).write_text("\n".join(header) + "\n#\n" + str(self), encoding="utf-8", newline="\n")

    @classmethod
    def read_from_file(cls, path) -> "MagicDetectorErrorModel":
        """
        Reads a model written by `write_to_file`.

        Args:
            path (str or Path): Input path, a UTF-8 text file.

        Returns:
            MagicDetectorErrorModel: The model in the file.

        Raises:
            ValueError: As `from_text` raises.
        """
        return cls.from_text(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_text(cls, text: str) -> "MagicDetectorErrorModel":
        """
        Reads the text form of a model (see the class docstring), as `str` writes it.

        Numeric fields use ASCII digits. Blank lines and lines that start with `#` are skipped.
        A label must be one JSON string literal, and an empty row must be written `0`.
        Time and memory are linear in the length
        of the text plus the declared numbers of detectors and observables (the model keeps one
        label for each), apart from sorting the entries of each row. The declared numbers of
        axes and gauge columns allocate nothing here: every axis has its own line.

        Args:
            text (str): The text.

        Returns:
            MagicDetectorErrorModel: The model.

        Raises:
            ValueError: With the line number, if a line is not in the format (a label that is
                not one JSON string literal, an empty row between two `|`, included), a header
                line is missing, repeated or comes after another kind of line, DIMENSION is not an odd
                prime below 2**31, an index is out of range, an `AXIS` line is out of order or
                missing, a label is given twice, a `TABLE` line comes after an `ERROR` line,
                repeats a name or holds a table that fails `PauliTable.check`, or an `ERROR[Tk]`
                line names an unknown table or does not have one row per coordinate. Also as
                the constructor raises.
        """
        with _gc_paused():
            return cls._parse(text)

    @classmethod
    def _parse(cls, text: str) -> "MagicDetectorErrorModel":
        """The body of `from_text`."""
        header: dict = {}
        labels: tuple = ({}, {})
        axis_sign, axis_phase, axis_parent = [], [], []
        img = ([0], [], [])
        kap = ([0], [], [])
        tables, table_names = [], {}
        probability, generator_ptr, table_index, sources = [], [0], [], []
        f = ([0], [], [])
        tau = ([0], [], [])
        d = nd = 0
        limits: dict = {}

        def parse(number, items, allowed):
            """{(kind, index): value mod q} of the entries `items`, kinds from `allowed`."""
            out: dict = {}
            for item in items:
                name, eq, value = item.partition("=")
                kind, digits = name[:1], name[1:]
                plain = value[1:] if value.startswith("-") else value
                if (not eq or kind not in allowed or not digits.isascii() or not digits.isdigit()
                        or not plain.isascii() or not plain.isdigit()):
                    raise ValueError(f"line {number}: bad entry {item!r}; expected one of "
                                     f"{', '.join(k + '<index>=<value>' for k in allowed)}")
                index = int(digits)
                if index >= limits[kind]:
                    raise ValueError(f"line {number}: {name} is out of range, the model has {limits[kind]}")
                key = (kind, index)
                out[key] = (out.get(key, 0) + int(value)) % d
            return out

        def add_row(csr, entries, offsets):
            ptr, index, value = csr
            row = sorted((offsets[kind] + i, v) for (kind, i), v in entries.items() if v and kind in offsets)
            index.extend(t for t, _ in row)
            value.extend(v for _, v in row)
            ptr.append(len(index))

        for number, raw in enumerate(text.splitlines(), start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            head = stripped.split()[0]
            if head in _HEADER_NAMES:
                fields_ = raw.partition("#")[0].split()
                if head in header:
                    raise ValueError(f"line {number}: {head} is given twice")
                if (head == "DIMENSION") != (not header):
                    raise ValueError(f"line {number}: the header lines {', '.join(_HEADER_NAMES)} come first, "
                                     "DIMENSION first")
                if len(fields_) != 2 or not fields_[1].isascii() or not fields_[1].isdigit():
                    raise ValueError(f"line {number}: {head} must be a non-negative integer, not "
                                     f"{' '.join(fields_[1:])!r}")
                header[head] = int(fields_[1])
                if head == "DIMENSION":
                    d = header[head]
                    try:
                        _check_dimension(d)
                    except MagicCircuitError as error:
                        raise ValueError(f"line {number}: {error}") from None
                if len(header) == len(_HEADER_NAMES):
                    nd = header["DETECTORS"]
                    limits = {"D": nd, "L": header["OBSERVABLES"], "A": header["AXES"], "K": header["GAUGE"]}
                continue
            if len(header) < len(_HEADER_NAMES):
                missing = [name for name in _HEADER_NAMES if name not in header]
                raise ValueError(f"line {number}: {', '.join(missing)} must come before a {head} line")
            if head in ("DETECTOR", "LOGICAL_OBSERVABLE"):
                # The label is the rest of the line, so it may contain '#'.
                parts = stripped.split(maxsplit=2)
                kind, found = ("D", labels[0]) if head == "DETECTOR" else ("L", labels[1])
                if len(parts) < 2 or parts[1][:1] != kind or not parts[1][1:].isascii() or not parts[1][1:].isdigit():
                    raise ValueError(f"line {number}: expected {head} {kind}<index> <label>")
                index = int(parts[1][1:])
                if index >= limits[kind]:
                    raise ValueError(f"line {number}: {parts[1]} is out of range, the model has {limits[kind]}")
                if index in found:
                    raise ValueError(f"line {number}: the label of {parts[1]} is given twice")
                label = None
                if len(parts) == 3:
                    try:
                        label = json.loads(parts[2])
                    except ValueError:
                        pass
                if not isinstance(label, str):
                    raise ValueError(f"line {number}: the label of {parts[1]} must be one JSON string literal, not "
                                     f"{parts[2][:80] if len(parts) == 3 else ''!r}")
                found[index] = label
                continue
            line, _, source = raw.partition("#")
            line, source = line.strip(), source.strip()
            if head == "AXIS":
                body, bar, kappa_text = line.partition("|")
                fields_ = body.split()
                g = len(axis_sign)
                weight = _SIGN_OF_NAME.get(fields_[2]) if len(fields_) >= 3 else None
                if weight is None and len(fields_) >= 3 and fields_[2].startswith("T^"):
                    power = fields_[2][2:]
                    digits = power[1:] if power[:1] == "-" else power
                    if digits.isascii() and digits.isdigit():
                        weight = _signed_weight(int(power), d)
                if not bar or len(fields_) < 4 or weight is None:
                    raise ValueError(f"line {number}: expected AXIS A<g> T|T_INV|T^<w> <b> <img> | <kappa>, not "
                                     f"{line!r}")
                if fields_[1] != f"A{g}":
                    raise ValueError(f"line {number}: expected the line of axis A{g}, the AXIS lines come in axis "
                                     f"order, not {fields_[1]!r}")
                if g >= limits["A"]:
                    raise ValueError(f"line {number}: {fields_[1]} is out of range, the model has {limits['A']} axes")
                plain = fields_[3][1:] if fields_[3].startswith("-") else fields_[3]
                if not plain.isascii() or not plain.isdigit():
                    raise ValueError(f"line {number}: the phase of {fields_[1]} must be an integer, not {fields_[3]!r}")
                parent, rest = -1, fields_[4:]
                if rest and rest[0].startswith("parent="):
                    name = rest[0][len("parent="):]
                    if name[:1] != "A" or not name[1:].isascii() or not name[1:].isdigit() or int(name[1:]) >= g:
                        raise ValueError(f"line {number}: the parent of {fields_[1]} must be an earlier axis "
                                         f"A<h> with h < {g}, not {rest[0]!r}")
                    parent, rest = int(name[1:]), rest[1:]
                axis_sign.append(weight)
                axis_phase.append(int(fields_[3]) % d)
                axis_parent.append(parent)
                add_row(img, parse(number, rest, ("D", "L")), {"D": 0, "L": nd})
                add_row(kap, parse(number, kappa_text.split(), ("K",)), {"K": 0})
            elif head == "TABLE":
                fields_ = line.split()
                if (len(fields_) < 3 or fields_[1][:1] != "T" or not fields_[1][1:].isascii()
                        or not fields_[1][1:].isdigit() or fields_[2] not in ("2", "4")):
                    raise ValueError(f"line {number}: expected TABLE T<index> 2|4 <probability>:<c_1>,...,<c_n> "
                                     f"..., not {line[:80]!r}")
                if fields_[1] in table_names:
                    raise ValueError(f"line {number}: table {fields_[1]} is given twice")
                if probability:
                    raise ValueError(f"line {number}: TABLE lines must come before the first ERROR line")
                width = int(fields_[2])
                rows, row_probs = [], []
                for item in fields_[3:]:
                    prob_text, _, coeff_text = item.partition(":")
                    coeffs = coeff_text.split(",")
                    try:
                        row_probs.append(_read_probability(prob_text))
                    except ValueError:
                        coeffs = ()
                    if len(coeffs) != width or not all(c.isascii() and c.isdigit() for c in coeffs):
                        raise ValueError(f"line {number}: bad table row {item[:80]!r}; expected <probability>:"
                                         f"<c_1>,...,<c_{width}> with coefficients written as residues")
                    rows.append([int(c) for c in coeffs])
                try:
                    if rows and max(map(max, rows)) >= d:
                        raise ValueError(f"a coefficient is outside 0 .. {d - 1}")
                    table = PauliTable(width, rows, row_probs)
                    table.check(d)
                except ValueError as error:
                    raise ValueError(f"line {number}: table {fields_[1]}: {error}") from None
                table_names[fields_[1]] = len(tables)
                tables.append(table)
            elif head.startswith("ERROR(") or head.startswith("ERROR["):
                if head[5] == "(":
                    prob_text, closed, rest = line[len("ERROR("):].partition(")")
                    try:
                        p = _read_probability(prob_text) if closed else None
                    except ValueError:
                        p = None
                    if p is None or not 0.0 <= p <= 1.0:
                        raise ValueError(f"line {number}: expected ERROR(<probability in [0, 1]>), not {line[:80]!r}")
                    k = -1
                else:
                    name, closed, rest = line[len("ERROR["):].partition("]")
                    k = table_names.get(name, -1) if closed else -1
                    if k < 0:
                        raise ValueError(f"line {number}: expected ERROR[<table>] with a table from an earlier TABLE "
                                         f"line, not {line[:80]!r}")
                    p = tables[k].probability
                chunks = rest.split("|") if rest.strip() else []
                if k >= 0 and len(chunks) != tables[k].num_coords:
                    raise ValueError(f"line {number}: table T{k} has {tables[k].num_coords} coordinates, but the line "
                                     f"has {len(chunks)} rows")
                for chunk in chunks:
                    items = chunk.split()
                    if not items:
                        raise ValueError(f"line {number}: a row between two | is empty; an empty row is written 0")
                    entries = {} if items == ["0"] else parse(number, items, ("D", "L", "A"))
                    add_row(f, entries, {"D": 0, "L": nd})
                    add_row(tau, entries, {"A": 0})
                probability.append(p)
                table_index.append(k)
                generator_ptr.append(len(f[0]) - 1)
                sources.append(source)
            else:
                raise ValueError(f"line {number}: unrecognized line: {raw[:80]!r}")
        if len(header) < len(_HEADER_NAMES):
            missing = [name for name in _HEADER_NAMES if name not in header]
            raise ValueError(f"the text has no {', '.join(missing)} line")
        if len(axis_sign) != limits["A"]:
            raise ValueError(f"the text declares {limits['A']} axes and has {len(axis_sign)} AXIS lines")
        return cls(d, nd, header["OBSERVABLES"], header["GAUGE"], axis_sign, axis_phase, *img, *kap,
                   np.array(probability, dtype=np.float64), generator_ptr, table_index, tables, *f, *tau,
                   sources=sources, detector_labels=[labels[0].get(j, "") for j in range(nd)],
                   observable_labels=[labels[1].get(k, "") for k in range(header["OBSERVABLES"])],
                   axis_parent=np.array(axis_parent, dtype=np.int64))


def to_dem(source, *, merge: bool = True, compress: bool = True) -> MagicDetectorErrorModel:
    """
    The exact model of a noisy Clifford+T circuit as a `MagicDetectorErrorModel`.

    The same as `model(circuit, merge=merge, compress=compress).to_dem()` for a circuit, and
    `source.to_dem()` for a `MagicModel`.

    Args:
        source (Circuit or MagicModel): The noisy circuit, or its model.
        merge (bool): For a circuit, as in `model`. Ignored for a model. Defaults to True.
        compress (bool): For a circuit, as in `model`. Ignored for a model. Defaults to True.

    Returns:
        MagicDetectorErrorModel: The model.

    Raises:
        MagicCircuitError: As `analyze` raises, for a circuit that is refused.
        ValueError: As `model` raises.
        TypeError: If `source` is neither a `Circuit` nor a `MagicModel`.
    """
    if isinstance(source, MagicModel):
        return source.to_dem()
    if not isinstance(source, Circuit):
        raise TypeError(f"to_dem takes a Circuit or a MagicModel, not {type(source).__name__}")
    return model(source, merge=merge, compress=compress).to_dem()


# ------------------------------------------------------------------------------ the sampler
class _SamplerArrays(NamedTuple):
    """
    A `MagicModel` packed for `sdim.dem._sample_chunks_magic`, the walk of `sdim.dem` with axes in chain form.

    bins and walk hold the arguments of the walk that `sdim.dem._sample_chunks` also takes, from
    `bin_ptr` to `always_off` and from `pack` to `tab_coef`, built by `sdim.dem._sample_plan`
    from the generators of the mechanisms with the chain positions as extra targets. axes holds
    the arguments that come after them, starting with n_real. The fault table (row_ptr, row_tgt,
    row_val) is kept for `MagicSampler`'s test hook.
    """

    cost: float
    bins: tuple
    walk: tuple
    axes: tuple
    row_ptr: np.ndarray
    row_tgt: np.ndarray
    row_val: np.ndarray
    # The mechanism of every block of the walk (binned blocks first, then the always-on ones) and
    # the rows of the fault table that are generators, for the fired lists of `MagicSampler`.
    order: np.ndarray = None
    gens: np.ndarray = None


def _pack_tables(model: MagicModel, d: int) -> tuple:
    """
    The tables of a model as `sdim.dem.DetectorErrorModel._table_arrays` packs them, after the mechanism index.

    Table t of the result is `model.tables[t]`, so `model.table_index` is the table of each
    mechanism as the walk reads it.

    Raises:
        ValueError: If a table fails its check or has 2**32 rows or more.
    """
    info = np.zeros((len(model.tables), 5), dtype=np.int64)
    keeps, aliases, coefs = [], [], []
    slot = coef = 0
    for t, table in enumerate(model.tables):
        table.check(d)
        rows = table.num_alternatives
        if rows >= 1 << 32:
            raise ValueError(f"the sampler draws a row of a table from 32 random bits, and a table has {rows} rows")
        info[t] = (slot, rows, coef, table.num_coords, (1 << 32) % rows if rows else 0)
        if rows:
            keep, alias = table.alias_table()
            keeps.append(keep)
            aliases.append(alias)
            coefs.append(table.coefficients.reshape(-1))
        slot += rows
        coef += rows * table.num_coords
    tab_keep = np.concatenate(keeps) if keeps else np.zeros(0, dtype=np.uint64)
    tab_alias = np.concatenate(aliases) if aliases else np.zeros(0, dtype=np.int64)
    tab_coef = (np.concatenate(coefs) if coefs else np.zeros(0, dtype=np.int64)).astype(np.uint64)
    return info, tab_keep, tab_alias, tab_coef


def _chain_rows(model) -> tuple:
    """
    The fault table of a model with each row's chain entries after its entries f.

    A chain entry on axis g becomes an entry on target n_real + p, p the position of g in the
    chain form (section 15 of `MAGIC.md`), n_real being the number of detectors and observables.
    The exact sampler, the first-order decoder model and the exact correction all read the table
    in this form. Two kinds of chain entries are dropped, since they change no outcome: those at
    or after the last position of their chain with a non-empty row img, and all chain entries
    of a row whose tau (the prefix sums of its chain row) is zero on every axis with a non-empty
    row img. Such a row rotates no live axis, as in the per-axis form.

    Time and memory are linear in the entries of the table and the number of axes, plus a sort
    of the chain entries of each row.

    Args:
        model (MagicModel or MagicDetectorErrorModel): The model.

    Returns:
        tuple: (row_ptr, row_tgt, row_val, rotates): the rows as CSR arrays of int64, the entries
            f of a row first in target order and then its chain entries in position order, and
            per row whether its tau is non-zero on an axis with a non-empty row img.
    """
    an = model._axes
    d = int(an.dimension)
    ch = _chains_of(an)
    n_real = an.num_targets
    n_rows = model.num_rows
    f_row = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(model.f_ptr))
    tau_row = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(model.tau_ptr))
    pos = ch.position[model.tau_axis]
    keep = pos < ch.useful_end[pos]
    tau_row, pos, val = tau_row[keep], pos[keep], model.tau_value[keep] % d
    by = np.lexsort((pos, tau_row))
    tau_row, pos, val = tau_row[by], pos[by], val[by]
    # The prefix sums of each row along each chain, and whether a piece with a non-zero total
    # holds a live position.
    rotates = np.zeros(n_rows, dtype=bool)
    if len(val):
        group = tau_row * (len(ch.order) + 1) + ch.ch_end[pos]
        change = group[1:] != group[:-1]
        starts = np.flatnonzero(np.r_[True, change])
        first = np.repeat(starts, np.diff(np.r_[starts, len(val)]))
        cum = np.cumsum(val)
        total = (cum - (cum[first] - val[first])) % d
        stop = np.where(np.r_[change, True], ch.ch_end[pos], np.r_[pos[1:], 0])
        live = ch.live_prefix[stop] - ch.live_prefix[pos] > 0
        rotates[tau_row[(total != 0) & live]] = True
    kept = rotates[tau_row]
    row = np.concatenate((f_row, tau_row[kept]))
    tgt = np.concatenate((model.f_target, n_real + pos[kept]))
    val = np.concatenate((model.f_value % d, val[kept]))
    order = np.argsort(row, kind="stable")
    row_tgt = np.ascontiguousarray(tgt[order], dtype=np.int64)
    row_val = np.ascontiguousarray(val[order], dtype=np.int64)
    row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=n_rows), out=row_ptr[1:])
    return row_ptr, row_tgt, row_val, rotates


def _chain_arrays(an) -> tuple:
    """
    The chain form of the axes (see `_Chains`), packed for the compiled kernels.

    Returns:
        tuple: (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase,
            img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val), int64 arrays (lam an int).
            Every value is a residue below q.
    """
    ch = _chains_of(an)
    return (int(an.lam), ch.ch_end, ch.run_of, ch.run_start, ch.run_end, ch.sign_prefix, ch.net_runs, ch.run_live,
            ch.run_phase, ch.img_ptr, ch.img_tgt, ch.img_val, ch.kap_ptr, ch.kap_col, ch.kap_val)


def _with_dummy_position(packed: tuple) -> tuple:
    """The chain arrays of `_chain_arrays` with one more chain position, alone on its chain and in a run without img."""
    (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt, img_val,
     kap_ptr, kap_col, kap_val) = packed
    n_pos, n_runs = len(ch_end), len(run_start)
    return (lam, np.append(ch_end, n_pos + 1), np.append(run_of, n_runs), np.append(run_start, n_pos),
            np.append(run_end, n_pos + 1), np.append(sign_prefix, sign_prefix[-1]), net_runs,
            np.append(run_live, 0), np.append(run_phase, 0), np.append(img_ptr, img_ptr[-1]), img_tgt, img_val,
            np.append(kap_ptr, kap_ptr[-1]), kap_col, kap_val)


def _sampler_arrays(model, keep=None) -> _SamplerArrays:
    """
    Packs a model for `sdim.dem._sample_chunks_magic`, in time and memory linear in its rows, axes and gauge entries.

    Chain form. The rows come from `_chain_rows`: a chain entry on the axis at chain position p
    is an entry on target n_real + p, and the chain entries that change no outcome are dropped. A
    row of a subgroup mechanism is a generator when its row f is not empty or its tau is not zero
    on an axis with a non-empty row img, as in `sdim.dem`: a row that adds nothing is left out,
    which keeps the walk of a model without rotating faults equal to the walk of the detector
    error model of its rows f. A table mechanism keeps one generator per coordinate, empty ones
    included.

    The runs carry b, img and kappa' (section 15.4 of `MAGIC.md`), and lam, the signs and the
    prefix sums of the signs give the weights of the terms. Every value is a residue below
    q < 2**31.

    `keep`, a bool per row, makes those rows generators even when they change no outcome (see the
    code), for the sampler of `sdim.magic.compile_loop`.

    Raises:
        ValueError: If a mechanism probability is NaN or a table cannot be packed.
    """
    an = model._axes
    d = int(an.dimension)
    n_real = an.num_targets
    n_mech = model.num_mechanisms
    ch = _chains_of(an)
    n_pos = len(ch.order)

    row_ptr, row_tgt, row_val, rotates = _chain_rows(model)
    f_len = np.diff(model.f_ptr)
    if keep is not None:
        # Rows that change no outcome but must fire (an operator model's rows with an X part that only an
        # earlier axis sees) get one entry on an extra chain position whose run has no row img: it is no
        # term of a law and draws no coin.
        extra = np.flatnonzero(keep & (f_len == 0) & ~rotates)
        if len(extra):
            owner = np.concatenate((np.repeat(np.arange(len(f_len), dtype=np.int64), np.diff(row_ptr)), extra))
            tgt = np.concatenate((row_tgt, np.full(len(extra), n_real + n_pos, dtype=np.int64)))
            val = np.concatenate((row_val, np.ones(len(extra), dtype=np.int64)))
            by = np.argsort(owner, kind="stable")
            row_tgt, row_val = tgt[by], val[by]
            row_ptr = np.zeros(len(f_len) + 1, dtype=np.int64)
            np.cumsum(np.bincount(owner, minlength=len(f_len)), out=row_ptr[1:])
            rotates = rotates.copy()
            rotates[extra] = True
    row_len = np.diff(row_ptr)

    # Generators: a subgroup mechanism's rows that change an outcome, every row of a table mechanism.
    mech_of_row = np.repeat(np.arange(n_mech, dtype=np.int64), np.diff(model.generator_ptr))
    is_gen = (model.table_index[mech_of_row] >= 0) | (f_len > 0) | rotates
    gens = np.flatnonzero(is_gen)
    n_gens = np.bincount(mech_of_row[gens], minlength=n_mech).astype(np.int64)
    sizes = row_len[gens]
    ents = _segments(row_ptr[gens], sizes)
    ent_tgt, ent_val = row_tgt[ents], row_val[ents]
    tables = model.table_index if len(model.tables) else None
    pack_dtype = np.int32 if n_real + n_pos <= np.iinfo(np.int32).max else np.int64
    # Montgomery products for odd q, plain residues at q = 2, as in sdim.dem.
    montgomery = d % 2 == 1
    pack, info, always_off, bin_ptr, bin_pmax, bin_log_keep, cost, order = _sample_plan(
        np.asarray(model.probability, dtype=np.float64), n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype,
        tables)
    tab = _pack_tables(model, d) if len(model.tables) else _NO_TABLES

    packed = _chain_arrays(an)
    if keep is not None:
        packed = _with_dummy_position(packed)
    axes = (n_real, (d + 1) // 2) + packed + (an.num_gauge_columns,)

    # The rotation work: an entry on a chain position costs the rows img and kappa' of its run once per shot.
    run_cost = 1.0 + np.diff(ch.img_ptr) + np.diff(ch.kap_ptr)
    weight = np.concatenate((np.zeros(n_real), run_cost[ch.run_of] if n_pos else np.zeros(0),
                             np.ones(1 if keep is not None else 0)))
    ent_mech = np.repeat(mech_of_row[gens], sizes)
    prob = np.minimum(np.asarray(model.probability, dtype=np.float64), 1.0)
    cost += float((np.nan_to_num(prob[ent_mech]) * weight[ent_tgt]).sum())
    cost += len(bin_pmax) / _SAMPLE_CHUNK
    nprime = np.uint64((-pow(d, -1, 1 << 32)) % (1 << 32) if montgomery else 0)
    thresh = np.uint64((1 << 32) % d)
    walk = (pack, d, thresh, nprime) + tuple(tab)
    return _SamplerArrays(cost, (bin_ptr, bin_pmax, bin_log_keep, info, info.view(np.float64), always_off), walk,
                          axes, row_ptr, row_tgt, row_val, np.asarray(order, dtype=np.int64), gens)


def _pack_magic_rows(rows):
    """Pack dense qubit outcomes without a separate packbits loop per short row."""
    shots, width = rows.shape
    if not shots or not width:
        return _bit_packed_rows(rows)
    if width == 1:
        return rows.astype(np.uint8)
    if width % 8 == 0:
        out = np.packbits(rows, bitorder="little")
        out.resize((shots, width // 8))
        return out
    if shots < 1024 or width > 64 or rows.dtype != np.uint8:
        return _bit_packed_rows(rows)

    # Only overwrite the live columns, keeping the padding zero across tiles.
    stride = (width + 7) // 8
    tile = np.zeros((min(shots, 16384), 8 * stride), dtype=np.uint8)
    out = np.empty((shots, stride), dtype=np.uint8)
    for start in range(0, shots, len(tile)):
        part = rows[start:start + len(tile)]
        tile[:len(part), :width] = part
        out[start:start + len(part)] = np.packbits(tile[:len(part)], bitorder="little").reshape(-1, stride)
    return out


class MagicSampler:
    """
    Draws batches of detector and observable values of a noisy Clifford+T circuit, exactly.

    Made by `compile_sampler` (or `MagicModel.compile_sampler`), which packs the model once. The
    values are shifts from the noiseless values, as every sdim sampler reports them, so a shot
    without faults is all zeros, and the noiseless values r_j of the analysis do not enter.

    How a shot is drawn (section 6.4 of `MAGIC.md`):

    1. The mechanisms that fire, and the coefficients of each, come from the walk of
       `sdim.dem.CompiledDemSampler`: mechanisms in bins of similar probability, a geometric
       skip to the next candidate in a bin, uniform coefficients on Z_q for a subgroup mechanism
       and one row of the alias table for a table mechanism.
    2. Each fired generator adds its row f to the detectors and observables and its chain row
       tau to the chain totals (section 15 of `MAGIC.md`). The sums do not depend on the order of
       the faults.
    3. The chain positions that the shot touched are sorted, and their prefix sums along each
       chain give the totals T_g, constant on pieces. Each piece with T != 0 gives a term for
       each run of equal axes that it cuts at its ends and for each run inside it whose signs do
       not add up to 0 mod q (section 15.3). For each term (run, W, A) the sampler draws a coin u_k
       uniform on Z_q for every gauge column k of the run's row kappa' (the coordinates of
       section 15.4) that the shot has not drawn, and adds lam W A (A / 2 + b + kappa' . u) img,
       all mod q. A shot without terms is the plain shift F. Chain entries that reach no axis
       with a non-empty row img are dropped when the sampler is compiled.

    Seeding and threads are those of `sdim.dem.CompiledDemSampler`: shots come in blocks of 256,
    block c drawn from a xoshiro256** state that depends on the seed and c alone, made by
    SplitMix64 from the seed's SeedSequence. Consecutive calls continue one stream, a call that
    ends inside a block keeps the rest of the block for the next call, and the rows do not depend
    on the number of threads or on how the shots are split between calls. On a model in which no
    fault rotates an axis with a non-empty row img (a circuit without T gates, say) the sampler
    draws exactly what `CompiledDemSampler` draws from the detector error model of the rows f
    with the same seed, row for row, and the default call of `sample` then runs that walk itself
    (natively when sdim's extension is built). A shot with a rotated axis draws its coins from the
    same stream after its faults. The default walk can also run natively for qubit subgroup
    models with at most 128 outputs, 64 gauge columns and 256 chain positions.
    Other models and requests for fired faults, coins or an explicit thread count retain the
    general walk. On long sparse draws the native walk can precompute the readout and
    rotation effects of a fault. It combines overlapping faults before rotating a chain
    and still draws the gauge coins in shot order, after the shot's faults.
    On eligible packed draws, complete blocks go straight into packed output.
    A partial block stays dense so a later draw can request another layout.

    Cost. Compiling is linear in the rows, entries and mechanisms of the model and in the
    entries of img and kappa, plus the entries of the rows kappa' that it writes. A shot costs
    the walk of `sdim.dem` (the firings, plus one skip per bin per block), the entries of the
    fired generators, a sort of the chain positions they touch, and for each term the entries of
    its rows kappa' and img, where kappa' has at most one entry more than the per-axis row kappa_g
    of the run (section 15.4). It does not grow with the number of detectors, gates or T gates
    beyond what the fired faults touch: on a qudit checked R times with a `T_INV` before and a
    `T` after each check, a fault rotates one run whatever R is, where the per-axis form rotates
    about 2 R axes. Nothing depends on q: every value is a residue below q < 2**31, a product of
    two residues is reduced before the next, and no table is indexed by a residue. Each call
    allocates its output, shots x (detectors + observables) in the sampler's dtype, and per task
    the scratch of the walk plus a few int64 values per axis, per run and per gauge column.
    The optional short-chain tables are local to a task and bounded by 8192 fault effects
    and 512 rotation responses.

    A sampler cannot be copied or pickled (copy.copy, copy.deepcopy and pickle raise TypeError),
    since a copy would return the same rows as the original. Compile one sampler per consumer,
    each with its own seed.

    Args:
        model (MagicModel or MagicDetectorErrorModel): The model to sample.
        seed (int, sequence of ints or np.random.SeedSequence, optional): Seed of the stream, as
            for `sdim.dem.DetectorErrorModel.sample`. Fresh entropy is used if None.
        dtype (optional): Integer dtype of the arrays `sample` returns, or "auto" for the
            narrowest of uint8, uint16 and uint32 that holds q - 1, as in `sdim.dem`. Defaults
            to np.int64.

    Attributes:
        num_detectors (int): Number of detectors (read-only).
        num_observables (int): Number of logical observables (read-only).
        dtype (np.dtype): Dtype of the arrays `sample` returns (read-only).
        dimension (int): The qudit dimension q (read-only).

    Raises:
        TypeError: If `model` is neither a `MagicModel` nor a `MagicDetectorErrorModel`.
        ValueError: If dtype is not "auto" or an integer dtype in native byte order, or cannot
            hold q - 1, or a mechanism probability is NaN.
    """

    def __init__(self, model: MagicModel, seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                 dtype=np.int64):
        if not isinstance(model, _FaultTable):
            raise TypeError(f"MagicSampler takes a MagicModel or a MagicDetectorErrorModel, not "
                            f"{type(model).__name__}; use sdim.magic.compile_sampler(circuit) for a circuit")
        an = model._axes
        self._dimension = int(an.dimension)
        self._dtype = _sample_dtype(dtype, self._dimension)
        self._num_detectors = an.num_detectors
        self._num_observables = an.num_observables
        self._arrays = _sampler_arrays(model, self._keep_rows(model))
        # No row reaches a chain position: no fault rotates an axis with a non-empty row img, and the
        # blocks are those of the walk of sdim.dem, which `_draw` then runs (natively when it can), with
        # its plan kept here.
        self._axis_free = not bool((self._arrays.row_tgt >= self._arrays.axes[0]).any())
        self._walk_plan = [None]
        # (mask, MagicKeptPlan or None) of the last post-selected call, and the plan of the calls without a mask:
        # None before the first try, False when there is none.
        self._kept = None
        self._lanes = None
        self._has_mechanisms = model.num_mechanisms > 0
        self._generator_ptr = model.generator_ptr
        seed = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        self._seed_sequence = seed
        self._stream = _BlockStream(seed, ahead=64)
        self._next_block = 0
        # The last block drawn, while the calls have returned only its first rows: (det, obs, rows returned).
        self._rest = None
        # (block, fired lists of the whole block) for the block of `_rest`, when a call with return_fired drew it.
        self._rest_fired = None
        self._model = model
        self._fired_layout = None
        self._counters = {"shots": 0, "fired_shots": 0, "postselected": 0, "discarded": 0}
        self._lock = threading.RLock()  # `_draw_kept` holds it over its calls of `_draw`

    @staticmethod
    def _keep_rows(model):
        """Rows to fire although they change no outcome: none here (see `sdim._magic_loop`)."""
        return None

    def __reduce_ex__(self, protocol):
        raise TypeError("a MagicSampler cannot be copied or pickled, since the copy would return the same rows as "
                        "the original; compile one sampler per consumer, each with its own seed")

    @property
    def seed(self):
        """
        The seed of the stream, as xtim reports it: a sampler compiled with this seed draws the same rows.

        It is the entropy of the stream's `np.random.SeedSequence`: the int or the sequence given,
        or with seed=None the 128-bit int drawn from the operating system. A SeedSequence given with
        a spawn key is returned itself, since its entropy alone does not give its stream.
        """
        ss = self._seed_sequence
        return ss if ss.spawn_key else ss.entropy

    @property
    def num_detectors(self) -> int:
        """Number of detectors."""
        return self._num_detectors

    @property
    def num_observables(self) -> int:
        """Number of logical observables."""
        return self._num_observables

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the arrays `sample` returns."""
        return self._dtype

    @property
    def dimension(self) -> int:
        """The qudit dimension q."""
        return self._dimension

    @property
    def num_axes(self) -> int:
        """Number of axes (T and T_INV gates) of the model."""
        return int(self._model._axes.num_axes)

    @property
    def num_lines(self) -> int:
        """Number of mechanisms of the model, xtim's error lines."""
        return int(self._model.num_mechanisms)

    @property
    def num_rotating(self) -> int:
        """Number of mechanisms with a row that rotates an axis with a non-empty row img."""
        found = self.__dict__.get("_num_rotating")
        if found is None:
            rotates = _chain_rows(self._model)[3]
            mech_of_row = np.repeat(np.arange(self.num_lines, dtype=np.int64), np.diff(self._model.generator_ptr))
            found = int(len(np.unique(mech_of_row[rotates]))) if rotates.any() else 0
            self.__dict__["_num_rotating"] = found
        return found

    @property
    def num_gauge(self) -> int:
        """Number of gauge columns of the model (section 5.5 of `MAGIC.md`)."""
        return int(self._model._axes.num_gauge_columns)

    def sample(self, shots: int, *, postselect=None, return_fired: bool = False, counts: bool = False,
               threads=None, bit_packed: bool = False, return_coins: bool = False,
               append_observables: bool = False):
        """
        Draws the next `shots` samples of the stream.

        With `postselect` the call keeps only the shots in which every detector of the mask is
        0 and also returns how many it discarded, as `sdim.dem.CompiledDemSampler.sample` does.
        `shots` counts the attempted shots: the kept rows are the rows of `sample(shots)` on the
        same stream, without the discarded ones and in the same order, and the stream moves on
        by `shots`, as in a call without the mask. So a seed gives the same kept rows however
        the shots are split between calls. A shot with a non-zero masked detector that
        no axis touches is rejected before its gauge coins are used, and its row is not made
        (section 26 of `MAGIC.md`). The other shots are drawn in full and then tested on the mask.
        A call that also returns fired mechanisms, coins or counts draws every shot in full.

        With `return_fired` the call also returns, for each shot, the mechanisms that fired and
        what each drew, as a `sdim.dem.FiredMechanisms`. A subgroup mechanism lists one
        coefficient per row of the fault table (`MagicModel.rows`), 0 for a row that changes no
        outcome (the sampler draws nothing for it), and a table mechanism the row of its table.
        The rows are those of the call without `return_fired`: the walk is the same, and the
        lists cost one index per fired mechanism and one number per row.

        With `append_observables` the detectors and observables come as one array, the observables
        after the detectors in each row, as Stim's and xtim's `append_observables=True`. The two
        arrays of the default return are their `separate_observables=True`. With `bit_packed` the
        joined row is packed.

        With `return_coins` the call also returns the coins that each shot drew for its terms
        (step 3 above), as a `MagicCoins`: per shot the gauge columns, in the coordinates of
        section 15.4 of `MAGIC.md`, and the values, in the order of the draws. A shot's row is a
        function of its fired faults and its coins alone. The stream and the rows are those of
        the call without it, and the coins cost two numbers each.

        `counts` returns, as the last item, the dict {"attempts", "passed", "discarded",
        "early"} of xtim's `XdemSampler.sample`: `early` counts the discarded shots whose masked
        detectors no value of the gauge coins could have set to 0 (the faults alone decide the
        rejection). sdim draws every shot in full, so the rows do not depend on it. Without
        `postselect`, every shot passes.

        `threads` sets the number of threads that draw the blocks (None: numba's thread count).
        The rows do not depend on it. `bit_packed` (q = 2 only) returns the rows packed 8
        values per byte, bit t % 8 of byte t // 8, as stim's `bit_packed=True`.

        Args:
            shots (int): Number of samples, a Python or NumPy integer. With `postselect`, the
                number of attempted shots.
            postselect (optional): The detectors that must be 0 in a kept shot, as a bool array
                of length num_detectors or a one-dimensional array (or sequence) of distinct
                detector indices. An integer array is always read as indices, so a mask of 0s and
                1s must be a bool array. Defaults to None, which keeps every shot and returns no
                discard count.
            return_fired (bool): Return the fired mechanisms as well. Defaults to False.
            counts (bool): Return the counts dict as the last item, in place of the number of
                discarded shots. Defaults to False.
            threads (int, optional): Number of threads. Defaults to None.
            bit_packed (bool): Pack the rows, at q = 2. Defaults to False.
            return_coins (bool): Return the coins as well. Defaults to False.
            append_observables (bool): Return the detectors and observables as one array.
                Defaults to False.

        Returns:
            tuple: Detector values with shape (shots, num_detectors) and observable values with
                shape (shots, num_observables), as residues mod q of the sampler's dtype (uint8
                bytes when bit_packed). With `return_fired`, a third item, the
                `FiredMechanisms` of the shots. With `return_coins`, the `MagicCoins` of the
                shots next. With `append_observables` the first item is the (shots,
                num_detectors + num_observables) array of both, and the observables are not
                returned on their own. With `postselect`, the kept shots only, and a last item: the number
                of discarded shots, an int, or the counts dict with `counts`. Without
                `postselect`, `counts` appends the dict.

        Raises:
            TypeError: If shots or threads is not an integer.
            ValueError: If shots is negative, threads is below 1, bit_packed is set at q > 2,
                or `postselect` is not one-dimensional, is neither bool nor integer, is a bool
                mask whose length is not num_detectors, or holds an index outside
                0 .. num_detectors - 1 or an index twice.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if not (return_fired or counts or threads is not None or bit_packed or return_coins or append_observables):
            if postselect is not None:
                mask = _postselect_indices(postselect, self._num_detectors)
                kept = self._draw_kept(shots, mask, None)
                return _postselected(self.sample(shots), mask) if kept is None else kept
            return self._draw(shots, False, None)
        from ._magic_sample import check_threads
        threads = check_threads(threads)
        if bit_packed and self._dimension != 2:
            raise ValueError(f"bit_packed rows hold one bit per value, so they need q = 2, not q = {self._dimension}")
        mask = None if postselect is None else _postselect_indices(postselect, self._num_detectors)
        early_needed = counts and mask is not None and len(mask) > 0
        fired = return_fired or return_coins or early_needed
        a = self._arrays
        packed = (bit_packed and not fired and mask is None and not append_observables
                  and threads is None and shots >= _SAMPLE_CHUNK
                  and _native_magic_walk(a.axes, a.walk[0], a.walk[1], a.walk[4]) is not None)
        kept = None if fired or mask is None else self._draw_kept(shots, mask, threads)
        result = self._draw(shots, fired, threads, packed) if kept is None else kept
        coins = None
        if len(result) == 4:
            coins = result[3]
            result = result[:3]
            if return_coins and mask is not None and len(mask) and shots:
                from ._magic_sample import kept_coins
                coins = kept_coins(coins, ~(np.asarray(result[0])[:, mask] != 0).any(axis=1))
        tally = None
        if counts:
            if mask is None or len(mask) == 0 or shots == 0:
                tally = {"attempts": shots, "passed": shots, "discarded": 0, "early": 0}
            else:
                rejected = np.flatnonzero((np.asarray(result[0])[:, mask] != 0).any(axis=1))
                tally = {"attempts": shots, "passed": shots - len(rejected), "discarded": len(rejected),
                         "early": self._early(result[2], rejected, mask)}
        if not return_fired and len(result) == 3 and kept is None:
            result = result[:2]
        if mask is not None:
            if kept is None:
                result = _postselected(result, mask)
            if tally is not None:
                result = result[:-1] + (tally,)
        elif tally is not None:
            result = result + (tally,)
        if return_coins:
            at = 3 if return_fired else 2
            result = result[:at] + (coins,) + result[at:]
        with self._lock:
            self._counters["shots"] += shots
            if return_fired:
                self._counters["fired_shots"] += shots
            if mask is not None:
                self._counters["postselected"] += shots
                self._counters["discarded"] += shots - len(result[0])
        if append_observables:
            result = (np.concatenate((result[0], result[1]), axis=1),) + tuple(result[2:])
            if bit_packed:
                result = (_pack_magic_rows(result[0]),) + result[1:]
        elif bit_packed and not packed:
            result = (_pack_magic_rows(result[0]), _pack_magic_rows(result[1])) + tuple(result[2:])
        return result

    def predict_fired(self, detectors, fired):
        """
        The genie's prediction: the observables of largest probability given each shot's fired faults and detectors.

        The fired faults of a shot give its exact law, and given the detectors the observables are
        uniform on a coset (Proposition 14.1 of `MAGIC.md`). The prediction is the point of that
        coset that `ExactCorrector` picks with the faults as the hypothesis: the sampled values
        whenever the faults and the detectors fix them, and otherwise the point whose difference
        from the faults' observable shift is lexicographically least.

        Args:
            detectors: (shots, num_detectors) detector values of the shots.
            fired (FiredMechanisms): Their fired lists, as `sample(return_fired=True)` returns them.

        Returns:
            np.ndarray: (shots, num_observables) int64 predictions.

        Raises:
            ValueError: If a list's faults cannot give its row's detectors (it belongs to another
                shot), or the sizes do not match.
        """
        from ._magic_sample import fired_hypothesis
        detectors = np.asarray(detectors)
        if fired.num_shots != detectors.shape[0]:
            raise ValueError(f"{fired.num_shots} fired lists for {detectors.shape[0]} shots")
        corrector = self.__dict__.get("_genie_corrector")
        if corrector is None:
            corrector = self.__dict__["_genie_corrector"] = ExactCorrector(self._model)
        result = corrector.correct(detectors, fired_hypothesis(self._model, fired))
        if result.outside.any():
            bad = np.flatnonzero(result.outside)
            raise ValueError(f"the fired lists of shots {bad[:10].tolist()} cannot give their detector values: "
                             "they belong to other shots")
        return result.predictions

    def counters(self) -> dict:
        """
        Counts of the calls of this sampler, as xtim's `XdemSampler.counters()`.

        Returns:
            dict: "shots" (shots drawn by `sample` with an option other than the default
                return value; the default call is not counted, so that it costs nothing more),
                "fired_shots" (shots drawn with fired lists), "postselected" (attempted shots of
                calls with a mask) and "discarded" (shots those calls discarded).
        """
        with self._lock:
            return dict(self._counters)

    def _fired_arrays(self) -> tuple:
        """(info_mech, always_mech, num_draws) of the walk and the layout of the coefficients per row, built once."""
        if self._fired_layout is None:
            a = self._arrays
            model = self._model
            n_mech = model.num_mechanisms
            n_live = len(a.bins[3])
            order = a.order
            info_mech = np.ascontiguousarray(order[:n_live], dtype=np.int64)
            always_mech = np.ascontiguousarray(order[n_live:], dtype=np.int64)
            gptr = np.asarray(model.generator_ptr, dtype=np.int64)
            rows_per = np.diff(gptr)
            is_table = np.asarray(model.table_index, dtype=np.int64) >= 0
            mech_of_gen = np.repeat(np.arange(n_mech, dtype=np.int64), rows_per)[a.gens]
            n_gens = np.bincount(mech_of_gen, minlength=n_mech).astype(np.int64)
            num_draws = np.where(is_table, 1, n_gens).astype(np.int64)
            num_out = np.where(is_table, 1, rows_per).astype(np.int64)
            slot_ptr = np.zeros(n_mech + 1, dtype=np.int64)
            np.cumsum(num_draws, out=slot_ptr[1:])
            slot = np.zeros(int(slot_ptr[-1]), dtype=np.int64)
            sub = ~is_table[mech_of_gen]
            # A generator's slot is its row within its mechanism; a table mechanism has one slot, 0.
            slot[slot_ptr[mech_of_gen[sub]] + (np.arange(len(a.gens))
                                                - np.searchsorted(mech_of_gen, mech_of_gen))[sub]] = (
                a.gens[sub] - gptr[mech_of_gen[sub]])
            self._fired_layout = ((info_mech, always_mech, num_draws), (num_out, slot_ptr, slot))
        return self._fired_layout

    def _early(self, fired, rejected, mask) -> int:
        """How many of the rejected shots no value of the gauge coins could have kept (xtim's `early`)."""
        from ._magic_sample import fired_rows
        model = self._model
        d = self._dimension
        mask_set = set(mask.tolist())
        early = 0
        for s in rejected.tolist():
            rows = fired_rows(model, fired, s)
            F, chain = model._totals_chain([(m, c) for m, c in rows])
            law = _law_chain(model._axes, F, chain)
            # The masked detectors can all be 0 exactly when the offset on the mask lies in the span
            # of the coin vectors restricted to the mask.
            target = {j: y for j, y in law.offset.items() if j in mask_set}
            if target:
                on_mask = _row_reduce([{j: y for j, y in row.items() if j in mask_set} for row in law.basis], d)
                for row in on_mask:
                    p = min(row)
                    if p in target:
                        _add_row(target, row, -target[p], d)
            if target:
                early += 1
        return early

    def _draw(self, shots: int, fired: bool, threads, packed=False):
        """The next `shots` rows of the stream, (det, obs) or with `fired` (det, obs, FiredMechanisms, MagicCoins)."""
        from ._magic_sample import coin_rows, coins_of, draw, draw_lanes, fired_lists, join_coins, no_coins
        rows = np.zeros
        if not fired and self._has_mechanisms and self._lane_plan(self._next_block * _SAMPLE_CHUNK + shots) is not None:
            # The plan clears the rows of its blocks, and the others are written whole. A plan once made is kept.
            from ._backend import output_empty as rows
        if packed:
            det = rows((shots, (self._num_detectors + 7) // 8), dtype=np.uint8)
            obs = rows((shots, (self._num_observables + 7) // 8), dtype=np.uint8)
        else:
            det = rows((shots, self._num_detectors), dtype=self._dtype)
            obs = rows((shots, self._num_observables), dtype=self._dtype)
        if not self._has_mechanisms or shots == 0:
            if fired:
                return det, obs, _no_fired(shots), no_coins(shots)
            return det, obs
        if fired:
            walk_arrays, layout = self._fired_arrays()
        a = self._arrays

        def rows_of(lists, lo, hi):
            return _fired_rows(lists[0], lo, hi), coin_rows(lists[1], lo, hi)

        def blocks(first, rows_det, rows_obs, bit_packed=False):
            if not fired:
                plan = self._lane_plan(first * _SAMPLE_CHUNK + len(rows_det))
                if plan is not None:
                    n = len(rows_det) // _SAMPLE_CHUNK
                    draw_lanes(plan, a.cost, self._stream.states(first, n), rows_det, rows_obs, threads,
                               self._num_detectors if bit_packed else -1)
                    return first + n, None
            if fired:
                block, raw = draw(a, self._stream, first, rows_det, rows_obs, threads, walk_arrays)
                return block, (fired_lists(raw[:3], walk_arrays[2], layout), coins_of(raw[3:]))
            if threads is None:
                bits = self._num_detectors if bit_packed else None
                if self._axis_free:
                    return _draw_blocks((a.cost, a.bins + a.walk), self._stream, first, rows_det, rows_obs,
                                        bits=bits, walk=self._walk_plan), None
                return _draw_blocks((a.cost, a.bins + a.walk), self._stream, first, rows_det, rows_obs, a.axes, bits), None
            return draw(a, self._stream, first, rows_det, rows_obs, threads), None

        def partial(rows, lo, hi):
            return _bit_packed_rows(rows[lo:hi]) if packed else rows[lo:hi]

        parts = []
        with self._lock:
            block, rest, rest_fired = self._next_block, self._rest, self._rest_fired
            done = 0
            if rest is not None:
                rest_det, rest_obs, used = rest
                done = min(shots, _SAMPLE_CHUNK - used)
                det[:done] = partial(rest_det, used, used + done)
                obs[:done] = partial(rest_obs, used, used + done)
                if fired:
                    if rest_fired is None or rest_fired[0] != block - 1:
                        again_det = np.zeros((_SAMPLE_CHUNK, self._num_detectors), dtype=self._dtype)
                        again_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=self._dtype)
                        rest_fired = (block - 1, blocks(block - 1, again_det, again_obs)[1])
                    parts.append(rows_of(rest_fired[1], used, used + done))
                rest = (rest_det, rest_obs, used + done) if used + done < _SAMPLE_CHUNK else None
            whole = (shots - done) // _SAMPLE_CHUNK * _SAMPLE_CHUNK
            if whole:
                block, lists = blocks(block, det[done:done + whole], obs[done:done + whole], packed)
                if fired:
                    parts.append(lists)
                done += whole
            if done < shots:
                rest_det = np.zeros((_SAMPLE_CHUNK, self._num_detectors), dtype=self._dtype)
                rest_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=self._dtype)
                block, lists = blocks(block, rest_det, rest_obs)
                det[done:] = partial(rest_det, 0, shots - done)
                obs[done:] = partial(rest_obs, 0, shots - done)
                if fired:
                    rest_fired = (block - 1, lists)
                    parts.append(rows_of(lists, 0, shots - done))
                rest = (rest_det, rest_obs, shots - done)
            # The stream moves on only here, so a call that raised above left it as it was.
            self._next_block, self._rest = block, rest
            if rest is None:
                self._rest_fired = None
            elif fired:
                self._rest_fired = rest_fired
        if fired:
            return det, obs, _join_fired([p[0] for p in parts]), join_coins([p[1] for p in parts])
        return det, obs

    def _lane_plan(self, shots: int):
        """
        The `MagicKeptPlan` that draws whole blocks without a mask, or None.

        The plan costs about what 100 shots per mechanism save, so it is made once the stream has come to that
        many `shots`.
        """
        if self._lanes is None and shots >= max(_LANE_SHOTS * self._model.num_mechanisms, 16 * _SAMPLE_CHUNK):
            from ._backend import native_isa
            isa = native_isa()
            bin_ptr, bin_pmax = self._arrays.bins[:2]
            candidates = float(np.dot(bin_pmax, np.diff(bin_ptr)))  # per shot
            # `magic_walk` stays faster for a small model with one or two bins and more than one candidate per shot.
            fits = len(bin_pmax) > 2 or self._model.num_mechanisms > 64 or candidates <= 1
            if isa == "avx2":
                # Eight lanes take two registers here, so a block costs more per candidate. The plan pays when
                # candidates are rare, when most of the time goes to the rotations, and where `magic_walk` has no
                # table (more than 128 chain positions, or a large model without axes).
                mechanisms, few = self._model.num_mechanisms, len(bin_pmax) <= 8
                if self._axis_free:
                    fits = fits and mechanisms > 64
                else:
                    fits = fits and ((few and (candidates < 0.7 or len(self._arrays.axes[3]) > 128))
                                     or (candidates > 2 and mechanisms > 1000))
            elif isa != "avx512":
                fits = False
            plan = self._make_kept_plan(np.zeros(0, dtype=np.int64)) if fits else None
            self._lanes = False if plan is None else plan
        return self._lanes or None

    def _make_kept_plan(self, mask):
        """The `MagicKeptPlan` of these masked detectors, or None when the extension does not draw the model."""
        a = self._arrays
        native = _native_magic_walk(a.axes, a.walk[0], a.walk[1], a.walk[4])
        if native is None or not self._has_mechanisms or not hasattr(native, "magic_kept_plan"):
            return None
        bin_ptr, bin_pmax, bin_log_keep, info, _, always_off = a.bins
        walk = _native_walk_plan(native, info, a.walk[0], a.walk[4], always_off, bin_ptr, a.walk[1], True)
        if walk is None:
            return None
        return native.magic_kept_plan(walk, bin_ptr, bin_pmax, bin_log_keep, always_off, a.axes, mask)

    def _kept_plan(self, mask):
        """
        How to draw the kept shots of these masked detectors, kept for the next call with this mask.

        It is a `MagicKeptPlan`, or, when the extension does not draw the model's shots, the masked
        detectors that no axis touches, or None when neither saves work.
        """
        key = mask.tobytes()
        if self._kept is not None and self._kept[0] == key:
            return self._kept[1]
        a = self._arrays
        native = _native_magic_walk(a.axes, a.walk[0], a.walk[1], a.walk[4])
        plan = None
        if native is not None:
            plan = self._make_kept_plan(mask)
        elif self._has_mechanisms and not self._axis_free:
            img_tgt = a.axes[12]  # the targets of the rows img of the runs
            fixed = np.setdiff1d(mask, img_tgt)
            plan = fixed.astype(np.int64) if len(fixed) else None
        self._kept = (key, plan)
        return plan

    def _draw_kept(self, shots: int, mask, threads):
        """
        `_postselected(self._draw(shots, False, threads), mask)`, with the rejected shots of whole blocks not made.

        Returns None, with the stream where it was, when `_kept_plan` is None or there is no whole block
        to draw.
        """
        from ._backend import _native
        from ._magic_sample import draw_kept, draw_kept_rows
        with self._lock:
            used = self._rest[2] if self._rest is not None else _SAMPLE_CHUNK
            whole = (shots - (_SAMPLE_CHUNK - used)) // _SAMPLE_CHUNK
            if whole < 1 or not len(mask):
                return None
            plan = self._kept_plan(mask)
            if plan is None:
                return None
            before = self._next_block, self._rest, self._rest_fired
            try:
                head = self._draw(_SAMPLE_CHUNK - used, False, threads) if used < _SAMPLE_CHUNK else None
                first = self._next_block
                if isinstance(plan, np.ndarray):
                    middle = draw_kept_rows(self._arrays, self._stream, first, plan, mask.astype(np.int64),
                                            (whole, self._num_detectors, self._num_observables), self._dtype, threads)
                    inner = len(middle[0])
                else:
                    middle = None
                    inner, at, rows = draw_kept(plan, self._arrays.cost, self._stream.states(first, whole), whole,
                                                threads)
                self._next_block = first + whole
                left = shots - whole * _SAMPLE_CHUNK - (_SAMPLE_CHUNK - used)
                tail = self._draw(left, False, threads) if left else None
            except BaseException:
                self._next_block, self._rest, self._rest_fired = before
                raise
        ends = [None if part is None else _postselected(part, mask) for part in (head, tail)]
        n_head, n_tail = (0 if part is None else len(part[0]) for part in ends)
        kept = n_head + inner + n_tail
        if middle is not None:
            parts = [part[:2] for part in (ends[0], middle, ends[1]) if part is not None]
            det, obs = parts[0] if len(parts) == 1 else (np.concatenate(rows) for rows in zip(*parts))
            return det, obs, shots - kept
        det = np.zeros((kept, self._num_detectors), dtype=self._dtype)
        obs = np.zeros((kept, self._num_observables), dtype=self._dtype)
        for part, lo in ((ends[0], 0), (ends[1], kept - n_tail)):
            if part is not None:
                det[lo:lo + len(part[0])] = part[0]
                obs[lo:lo + len(part[1])] = part[1]
        if not _native().magic_kept_rows(at + n_head, rows, det, obs):
            raise RuntimeError("the kept rows do not fit the sampler's arrays")
        return det, obs, shots - kept

    def _fault_rows(self, faults) -> tuple:
        """The rows and coefficients of fault pairs (mechanism, coefficients), as `MagicModel.fault` reads them."""
        rows, coefs = [], []
        n_mech = len(self._generator_ptr) - 1
        for m, coefficients in faults:
            m = operator.index(m)
            if not 0 <= m < n_mech:
                raise IndexError(f"mechanism {m} is out of range: the model has {n_mech} mechanisms")
            a, b = int(self._generator_ptr[m]), int(self._generator_ptr[m + 1])
            if len(coefficients) != b - a:
                raise ValueError(f"mechanism {m} has {b - a} rows, but {len(coefficients)} coefficients were given")
            rows.extend(range(a, b))
            coefs.extend(operator.index(c) % self._dimension for c in coefficients)
        return np.array(rows, dtype=np.int64), np.array(coefs, dtype=np.int64)

    def _shot(self, faults, coins=None) -> tuple:
        """
        Test hook: the value of one shot with exactly these faults and these coins.

        It runs the per-shot code of the sampler without its random draws: the firing of each
        fault into the outcomes and the chain totals, and `sdim.dem._rotate` with the given coins.
        The coins are in the gauge coordinates of section 15.4 of `MAGIC.md`. The law of the
        sampler for this fault set is the law of the result with each coin of the returned
        columns uniform on Z_q.

        Args:
            faults: Pairs (mechanism, coefficients), as `MagicModel.fault` takes them.
            coins (dict, optional): {gauge column: value}. Columns left out are 0.

        Returns:
            tuple: (x, columns): x the values of the detectors and observables (int64, shifts
                from the noiseless values), and columns the sorted gauge columns whose coins
                the shot reads.
        """
        rows, coefs = self._fault_rows(faults)
        a = self._arrays
        n_real, inv2 = a.axes[:2]
        chain = a.axes[2:-1]
        kap_ptr, kap_col = chain[12], chain[13]
        uval = np.zeros(a.axes[-1], dtype=np.int64)
        for k, v in (coins or {}).items():
            uval[operator.index(k)] = operator.index(v) % self._dimension
        det = np.zeros((1, self._num_detectors), dtype=np.int64)
        obs = np.zeros((1, self._num_observables), dtype=np.int64)
        runs = _forced_shot(det, obs, rows, coefs, a.row_ptr, a.row_tgt, a.row_val, n_real, self._dimension, inv2,
                            *chain, uval)
        columns = sorted({int(k) for r in runs.tolist() for k in kap_col[kap_ptr[r]:kap_ptr[r + 1]].tolist()})
        return np.concatenate((det[0], obs[0])), columns


def compile_sampler(source, seed: int | Sequence[int] | np.random.SeedSequence | None = None, dtype=np.int64, *,
                    merge: bool = True, p_factor: float | None = None) -> MagicSampler:
    """
    Compiles an exact sampler of the detectors and observables of a noisy Clifford+T circuit.

    The circuit is read by `model`, and the sampler draws from the law of section 6 of
    `MAGIC.md`: the faults of a shot come from the walk of `sdim.dem`'s compiled sampler, and a
    shot whose faults rotate a T gate's axis adds the rotation term with fresh uniform coins.
    See `MagicSampler` for how a shot is drawn, the seeding, the threads and the cost.

    ```python
    from sdim import Circuit
    from sdim.magic import compile_sampler

    circuit = Circuit(2, 3)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("T", 0)
    circuit.add_gate("N1", 0, prob=0.01)
    circuit.add_gate("T_INV", 0)
    circuit.add_gate("CNOT", 1, 0)
    circuit.add_gate("T", 0)
    circuit.add_gate("M_X", 1)
    circuit.add_gate("T_INV", 0)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("DETECTOR", expr="rec[1]")

    sampler = compile_sampler(circuit, seed=5)
    detectors, observables = sampler.sample(10_000)
    ```

    Args:
        source (Circuit, MagicModel or MagicDetectorErrorModel): The noisy circuit, or its
            model.
        seed (int, sequence of ints or np.random.SeedSequence, optional): Seed of the stream.
            Fresh entropy is used if None.
        dtype (optional): Integer dtype of the arrays, or "auto", as in `sdim.dem`. Defaults to
            np.int64.
        merge (bool): For a circuit, whether `model` merges mechanisms on one line. The law is
            the same either way, the merged model is smaller. Ignored for a model. Defaults to
            True.
        p_factor (float, optional): For a circuit, multiply every noise probability by this
            factor first, by `scale_noise(circuit, p_factor, 1)` (xtim's `p_factor`). A factor of
            1 leaves the circuit as it is. Defaults to None, the same as 1.

    Returns:
        MagicSampler: The sampler.

    Raises:
        MagicCircuitError: As `analyze` raises, for a circuit that is refused.
        ValueError: As `model` raises, if dtype is not valid or cannot hold q - 1, and as
            `scale_noise` raises for a negative or non-finite `p_factor` or a scaled channel
            that is not a channel.
        TypeError: If `source` is not a `Circuit`, a `MagicModel` or a `MagicDetectorErrorModel`,
            or if `p_factor` is given with a model.
    """
    if p_factor is not None:
        if not isinstance(source, Circuit):
            raise TypeError("p_factor scales the noise of a circuit; pass a Circuit, or scale the model yourself")
        factor = float(p_factor)
        if factor != 1.0:
            from ._magic_tools import scale_noise
            source = scale_noise(source, factor, 1.0)
    if isinstance(source, _FaultTable):
        return MagicSampler(source, seed, dtype)
    if not isinstance(source, Circuit):
        raise TypeError(f"compile_sampler takes a Circuit or a MagicModel, or the MagicDetectorErrorModel of one, "
                        f"not {type(source).__name__}")
    _sample_dtype(dtype, source.dimension)
    return MagicSampler(model(source, merge=merge), seed, dtype)


# ------------------------------------------------------------------------------ exact correction after decoding
class Hypothesis(NamedTuple):
    """
    The faults that a decoder names, per shot, as coefficients on the rows of the fault table.

    Shot i holds the entries shot_ptr[i]:shot_ptr[i + 1] of `row` and `coefficient`. They stand
    for the fault set whose totals are F = sum c_r f_r and T = sum c_r tau_r (section 4 of
    `MAGIC.md`): unit fault r taken c_r times. A row may appear more than once in a shot, and its
    coefficients then add. `ExactCorrector.read_lines` returns each shot's rows sorted and
    distinct, with non-zero coefficients.

    Attributes:
        shot_ptr (np.ndarray): int64, length shots + 1. It starts at 0, does not decrease and ends
            at len(row).
        row (np.ndarray): int64 index of each entry's row of the fault table.
        coefficient (np.ndarray): int64 coefficient of each entry, read mod q.
    """

    shot_ptr: np.ndarray
    row: np.ndarray
    coefficient: np.ndarray


class ExactCorrection(NamedTuple):
    """
    The result of `ExactCorrector.correct`: one prediction per shot and what the law says of it.

    Attributes:
        predictions (np.ndarray): (shots, num_observables) int64 in [0, q). The predicted shift of
            each observable from its noiseless value, as decoders predict it.
        lossy (np.ndarray): (shots,) bool. True when the hypothesis and the syndrome leave some
            observable undetermined (`rank` > 0).
        outside (np.ndarray): (shots,) bool. True when the syndrome has probability 0 under the
            hypothesis. The prediction is then the reference prediction (`first_order`).
        rank (np.ndarray): (shots,) int64. The dimension of the space of observable values that
            the hypothesis leaves open given the syndrome. Every point of the support has
            conditional probability q**-rank, the prediction included. 0 when `outside`.
    """

    predictions: np.ndarray
    lossy: np.ndarray
    outside: np.ndarray
    rank: np.ndarray


class ExactCorrector:
    """
    Exact correction after decoding: the best prediction of the observables given a hypothesis.

    A first-order decoder (union-find, matching), compiled on the first-order model `lines`,
    names the faults it believes fired. This class takes those faults, as a `Hypothesis` on the
    rows of the fault table, and the syndrome, and returns the prediction of the observables
    that has the largest probability under the exact law of the hypothesis given the syndrome
    (section 14 of `MAGIC.md`):

    1. The totals F and T of the hypothesis give the offset o and the coin space K of equations
       (6.1) and (6.2): the outcomes x = (x_D, x_L) are uniform on o + K.
    2. Given x_D = s, the observables are uniform on l + K_L0, K_L0 the observable part of the
       coin vectors that vanish on every detector. If s - o_D is not the detector part of a
       coin vector, s has probability 0 under the hypothesis: the shot is `outside`.
    3. Every point of l + K_L0 has the largest conditional probability, q**-dim K_L0. When
       K_L0 = 0 the readout is determined and the point is unique. Otherwise it is `lossy`, and
       the point whose difference from the reference prediction p0 is lexicographically least,
       observable 0 first, is returned (the rule of xtim's `docs/xdem.md`, section 4). It is p0
       whenever p0 is in the support.

    The reference p0 is `first_order` when given, the decoder's own prediction, and otherwise the
    observable part of F. An outside shot gets p0; xtim returns 0 there.

    Reading a decoder. `read_lines` turns the lines that a decoder fired, with their powers,
    into a hypothesis. A line of `lines` comes from one mechanism, and lies in the span S of its
    vectors A_i, B_ii' and w_ik (section 6.6 of the note). The line is written in a basis of S
    made of the A_i that are independent, in row order, completed by B and w vectors, and its
    coordinates on the A_i are its coefficients on the rows. A line with power a adds a times
    them. The reading is linear and exact for a fault whose outcome the decoder found, when the
    A_i of its mechanism are independent and span{A} meets span{B, w} only in 0: the A part of
    any outcome of c is then sum c_i A_i, with unique coordinates. A row whose A_i is 0 or
    depends on the others gets no coefficient (section 14.4 of the note). A hypothesis that does
    not explain the syndrome is `outside` and keeps p0.

    Without T gates, or when no fired row rotates a live axis, the law is the plain shift F and
    the prediction is the first-order one: F is the decoder's correction, so its detector part is
    the syndrome when the decoder explained it, and the prediction is its observable part, p0.

    Cost. Compiling reads the fault table, the axes and, for `read_lines`, builds the first-order
    model once and expresses each of its lines in the basis of its mechanism. Per shot,
    `correct` costs O(sum over the entries of the hypothesis of the row lengths |f| + |tau|) with
    tau in chain form, a sort of the chain positions they touch, then O(|img| + |kappa'| |img|)
    per term of section 15.3 of `MAGIC.md`, then, only when a coin row is not zero, an
    elimination on the coin rows of the shot, split into components of rows that share a target:
    O(R_a C_a rho_a) summed over the components, for R_a coin rows on C_a targets of rank rho_a,
    then O(nnz) for the syndrome, after one compiled pass over each dense row to find
    its non-zero entries. `read_lines` costs the coefficients of the fired lines and a sort. Nothing
    depends on q: every number is a residue below q < 2**31, products of two residues are
    reduced at once, an inverse is extended Euclid, and there is no table indexed by a residue.
    At q = 3 the law is mod 3 with lam = 2. The phases mod 9 enter only the noiseless values.

    Args:
        model (MagicModel or MagicDetectorErrorModel): The exact model, for example `to_dem(circuit)`.
        lines (GeneratorLineModel, optional): `model.to_generator_lines(approximate=True)`, when the
            caller has built it already (to compile its decoder), so that `lines` is not built
            again. It is not compared with the model line by line: only its sizes are checked.

    Attributes:
        dimension (int): q.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of observables.
        num_rows (int): Number of rows of the fault table, the range of `Hypothesis.row`.

    Raises:
        TypeError: If model is not a `MagicModel` or a `MagicDetectorErrorModel`, or lines is not
            None or a `GeneratorLineModel`.
        ValueError: If lines has another dimension, number of detectors or number of observables
            than the model.
    """

    def __init__(self, model, lines=None):
        if not isinstance(model, _FaultTable):
            raise TypeError(f"ExactCorrector takes a MagicModel or a MagicDetectorErrorModel, not {type(model).__name__}")
        an = model._axes
        if lines is not None:
            if not isinstance(lines, GeneratorLineModel):
                raise TypeError(f"lines must be None or a GeneratorLineModel, not {type(lines).__name__}")
            sizes = (int(an.dimension), int(an.num_detectors), int(an.num_observables))
            if (lines.dimension, lines.num_detectors, lines.num_observables) != sizes:
                raise ValueError(f"lines has dimension, detectors and observables "
                                 f"{(lines.dimension, lines.num_detectors, lines.num_observables)}, "
                                 f"the model {sizes}: they are not its first-order lines")
        d = int(an.dimension)
        self._model = model
        self.dimension = d
        self.num_detectors = int(an.num_detectors)
        self.num_observables = int(an.num_observables)
        self.num_rows = int(model.num_rows)
        row_ptr, row_tgt, row_val, _ = _chain_rows(model)
        self._rows = (row_ptr, row_tgt, row_val % d)
        ch = _chains_of(an)
        self._chain = (ch.ch_end, ch.run_of, ch.run_start, ch.run_end, ch.sign_prefix, ch.net_runs, ch.run_live)
        self._axes = ((int(an.num_targets), self.num_detectors, d, (d + 1) // 2, int(an.lam), ch.run_phase, ch.img_ptr,
                       ch.img_tgt, ch.img_val, ch.kap_ptr, ch.kap_col, ch.kap_val, int(an.num_gauge_columns)))
        self._lines = lines
        self._reading = None

    @property
    def lines(self) -> GeneratorLineModel:
        """
        The first-order model `to_generator_lines(approximate=True)` of the model, built once.

        Compile the decoder on it (or on an equal model), so that the line indices it returns
        are the indices of `read_lines`.
        """
        if self._lines is None:
            self._lines = self._model.to_generator_lines(approximate=True)
        return self._lines

    def line_rows(self, line: int) -> dict:
        """
        The coefficients on the rows of the fault table that a unit power of a line stands for.

        Args:
            line (int): A mechanism of `lines`.

        Returns:
            dict: {row: coefficient in [1, q)}, by increasing row. Empty when the line reads as no
                row: every A_i of its mechanism that the line needs is 0 or dependent.

        Raises:
            IndexError: If line is not in [0, len(lines.mechanisms)).
        """
        ptr, row, coef = self._reading_map()
        line = operator.index(line)
        if not 0 <= line < len(ptr) - 1:
            raise IndexError(f"line {line} is out of range: the first-order model has {len(ptr) - 1} lines")
        a, b = int(ptr[line]), int(ptr[line + 1])
        return dict(zip(row[a:b].tolist(), coef[a:b].tolist()))

    def _reading_map(self) -> tuple:
        """
        CSR arrays (ptr, row, coefficient) of `line_rows` for every line of `lines`.

        For each mechanism with a line, the vectors of `_chain_support_parts` are put into a basis of S
        with the A_i first in row order, tracking for each basis vector its coordinates on the
        A_i it was made from. Each line is then reduced to 0 on this basis, and the A coordinates
        add up to its coefficients. The time is that of an elimination per mechanism, on the
        r + r (r + 1) / 2 + r K vectors of section 6.6, and is linear in the mechanisms when their
        sizes are bounded.
        """
        if self._reading is not None:
            return self._reading
        with _gc_paused():
            self._reading = self._build_reading_map()
        return self._reading

    def _build_reading_map(self) -> tuple:
        """The body of `_reading_map`."""
        model = self._model
        an = model._axes
        d = self.dimension
        lines = self.lines
        rows_of = _mechanism_rows(model)
        gptr = model.generator_ptr.tolist()
        by_mechanism: dict = {}
        for i, m in enumerate(lines.line_mechanism):
            by_mechanism.setdefault(int(m), []).append(i)
        out = [None] * len(lines.mechanisms)
        order = list(by_mechanism)
        parts = _batched_support_parts([rows_of(m)[0] for m in order], d, an)
        for m, (a_rows, others) in zip(order, parts):
            members = by_mechanism[m]
            first = gptr[m]
            basis: dict = {}
            for i, vector in enumerate(a_rows):
                _insert_tracked(basis, vector, {first + i: 1}, d)
            for vector in others:
                _insert_tracked(basis, vector, {}, d)
            for i in members:
                coords = _read_tracked(basis, lines.mechanisms[i].generators[0], d)
                if coords is None:
                    raise ValueError(f"line {i} of the first-order model is not in the span of the outcomes of "
                                     f"mechanism {m}, so the model and its lines do not match")
                out[i] = coords
        ptr = np.zeros(len(out) + 1, dtype=np.int64)
        np.cumsum([len(c) if c else 0 for c in out], out=ptr[1:])
        row = np.array([r for c in out if c for r in sorted(c)], dtype=np.int64)
        coef = np.array([c[r] for c in out if c for r in sorted(c)], dtype=np.int64)
        return ptr, row, coef

    def read_lines(self, shot_ptr, line, power) -> Hypothesis:
        """
        The hypothesis of the lines that a decoder fired: sum over them of power * `line_rows`.

        Args:
            shot_ptr: Integer array of length shots + 1, CSR offsets into `line` and `power`.
            line: Integer array, the index in `lines` of each fired line. A line may repeat.
            power: Integer array, the power of each line on the vector of `lines` (any integer,
                read mod q).

        Returns:
            Hypothesis: Per shot the distinct rows with a non-zero total coefficient, by increasing
                row.

        Raises:
            ValueError: If the arrays are not 1-D CSR arrays of matching lengths, or a line index
                is not in [0, len(lines.mechanisms)). A decoder returns -1 for an edge that is no
                line of the model it was compiled on, which cannot happen on `lines` (see the
                code), so a -1 says that the decoder was compiled on another model.
        """
        d = self.dimension
        ptr, idx, val = (np.ascontiguousarray(a, dtype=np.int64) for a in (shot_ptr, line, power))
        _check_csr(ptr, idx, val, "line", "power")
        rptr, rrow, rcoef = self._reading_map()
        n_lines = len(rptr) - 1
        if idx.size and idx.min() == -1:
            # shepherd's decoders name line -1 for an edge whose vector is the generator of no
            # mechanism of one generator and no table (`edges.edge_sources`), such as a line that
            # only a mechanism of rank 2 or more holds. Every mechanism of `lines` is one line
            # without a table, and the decoder keeps for each edge the vector of one of them, so a
            # decoder compiled on `lines` (or an equal model) never names -1.
            raise ValueError("a decoder named line -1, an edge it found no line of its model behind: it was not "
                             "compiled on this corrector's first-order model `lines` (or an equal model), whose "
                             "every mechanism is one line")
        if idx.size and (idx.min() < 0 or idx.max() >= n_lines):
            raise ValueError(f"line indices must lie in [0, {n_lines}), the lines of the first-order model; "
                             f"got {int(idx.min())} to {int(idx.max())}")
        shots = ptr.size - 1
        counts = rptr[idx + 1] - rptr[idx]
        ents = _segments(rptr[idx], counts)
        shot_of = np.repeat(np.repeat(np.arange(shots, dtype=np.int64), np.diff(ptr)), counts)
        rows = rrow[ents]
        coefs = (np.repeat(val % d, counts) * rcoef[ents]) % d
        key = shot_of * max(self.num_rows, 1) + rows
        order = np.argsort(key, kind="stable")
        key, coefs = key[order], coefs[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if key.size else np.zeros(0, dtype=np.int64)
        sums = np.add.reduceat(coefs, starts) % d if key.size else np.zeros(0, dtype=np.int64)
        keys = key[starts]
        keep = sums != 0
        keys, sums = keys[keep], sums[keep]
        out_shot = keys // max(self.num_rows, 1)
        out_ptr = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(np.bincount(out_shot, minlength=shots), out=out_ptr[1:])
        return Hypothesis(out_ptr, keys % max(self.num_rows, 1), sums.astype(np.int64))

    def correct(self, syndromes, hypothesis: Hypothesis, first_order=None) -> ExactCorrection:
        """
        The prediction of the observables with the largest probability given each shot's hypothesis and syndrome.

        See the class docstring and section 14 of `MAGIC.md`.

        Args:
            syndromes: (shots, num_detectors) integer array, the detector values (shifts from
                the noiseless values, as sdim samples them). Read mod q.
            hypothesis (Hypothesis): Rows and coefficients per shot, for the same shots.
            first_order: Optional (shots, num_observables) integer array, the reference
                prediction p0 (the decoder's). Read mod q. Defaults to the observable part of the
                hypothesis's total F.

        Returns:
            ExactCorrection: The predictions and, per shot, `lossy`, `outside` and `rank`.

        Raises:
            ValueError: If an array has the wrong shape, the hypothesis is not a valid CSR
                description of the same number of shots, or names a row out of range.
        """
        d = self.dimension
        det = np.asarray(syndromes)
        if det.ndim != 2 or det.shape[1] != self.num_detectors:
            raise ValueError(f"syndromes has shape {det.shape}, expected (shots, {self.num_detectors})")
        if det.dtype == np.uint64:
            det = (det % np.uint64(d)).astype(np.int64)
        elif det.dtype.kind not in "iu":
            det = det.astype(np.int64)
        shots = det.shape[0]
        ptr, row, coef = (np.ascontiguousarray(a, dtype=np.int64) for a in hypothesis)
        _check_csr(ptr, row, coef, "row", "coefficient")
        if ptr.size - 1 != shots:
            raise ValueError(f"the hypothesis has {ptr.size - 1} shots, but syndromes has {shots}")
        if row.size and (row.min() < 0 or row.max() >= self.num_rows):
            raise ValueError(f"hypothesis rows must lie in [0, {self.num_rows}), the rows of the fault table")
        no = self.num_observables
        if first_order is None:
            p0 = np.zeros((shots, no), dtype=np.int64)
            use_p0 = False
        else:
            p0 = np.asarray(first_order)
            if p0.shape != (shots, no):
                raise ValueError(f"first_order has shape {p0.shape}, expected {(shots, no)}")
            p0 = np.ascontiguousarray(p0, dtype=np.int64) % d
            use_p0 = True
        syn_ptr = np.zeros(shots + 1, dtype=np.int64)
        _count_syndromes(det, d, syn_ptr)
        syn_det = np.empty(syn_ptr[-1], dtype=np.int64)
        syn_val = np.empty(syn_ptr[-1], dtype=np.int64)
        _fill_syndromes(det, d, syn_ptr, syn_det, syn_val)
        out = np.zeros((shots, no), dtype=np.int64)
        rank = np.zeros(shots, dtype=np.int64)
        outside = np.zeros(shots, dtype=np.bool_)
        n_real = self._axes[0]
        terms = _hypothesis_terms(ptr, row, coef % d, *self._rows, n_real, d, *self._chain)
        if d == 2:
            # The solve of Theorem 19.1 of the note, as extra terms that flip img.
            terms = _magic_qubit.flip_terms(*terms, self._model._axes)
        _correct_batch(ptr, row, coef % d, syn_ptr, syn_det, syn_val, p0, use_p0, *self._rows, *terms,
                       *self._axes, out, rank, outside)
        return ExactCorrection(out, rank > 0, outside, rank)


def _check_csr(ptr, idx, val, idx_name: str, val_name: str) -> None:
    """Raises ValueError unless (ptr, idx, val) are 1-D CSR arrays: ptr from 0 to len(idx), not decreasing."""
    if ptr.ndim != 1 or idx.ndim != 1 or val.ndim != 1:
        raise ValueError(f"shot_ptr, {idx_name} and {val_name} must be 1-D")
    if idx.size != val.size:
        raise ValueError(f"{idx_name} has {idx.size} entries but {val_name} has {val.size}")
    if ptr.size == 0 or ptr[0] != 0 or ptr[-1] != idx.size or (np.diff(ptr) < 0).any():
        raise ValueError(f"shot_ptr must start at 0, end at len({idx_name}) and not decrease")


def _insert_tracked(basis: dict, vector: dict, coords: dict, d: int) -> None:
    """
    Adds a vector to an echelon basis {pivot: (vector, coords)} over F_q, if it is independent.

    `coords` are the coordinates of `vector` on the A_i (an empty dict for a B or w vector). The
    vector is reduced at its smallest target by the basis vector with that pivot until it is 0 or
    its smallest target is no pivot, and its coordinates follow. A new basis vector is scaled to
    1 at its pivot.
    """
    vector, coords = dict(vector), dict(coords)
    while vector:
        pivot = min(vector)
        found = basis.get(pivot)
        if found is None:
            inverse = pow(vector[pivot], -1, d)
            basis[pivot] = ({t: y * inverse % d for t, y in vector.items()},
                            {r: y * inverse % d for r, y in coords.items()})
            return
        scale = -vector[pivot]
        _add_row(vector, found[0], scale, d)
        _add_row(coords, found[1], scale, d)


def _read_tracked(basis: dict, vector: dict, d: int):
    """The A coordinates of a vector of the span of `basis` (see `_insert_tracked`), or None if it is not in the span."""
    vector = {t: y % d for t, y in vector.items() if y % d}
    coords: dict = {}
    while vector:
        found = basis.get(min(vector))
        if found is None:
            return None
        scale = vector[min(vector)]
        _add_row(vector, found[0], -scale, d)
        _add_row(coords, found[1], scale, d)
    return coords


@njit(inline="always")
def _add_entry(values, seen, items, n, t, inc, d, stamp):
    """values[t] += inc mod q, recording t in items[:n] the first time in this shot. Returns the new n."""
    if seen[t] != stamp:
        seen[t] = stamp
        items[n] = t
        n += 1
    y = values[t] + inc
    values[t] = y - d if y >= d else y
    return n


@njit(inline="always")
def _row_echelon(mat, nrow, ncol, d, piv):
    """
    Reduced row echelon form of the dense nrow x ncol matrix mat (row-major, entries in [0, q)), in place.

    Returns the rank. piv[i] is the pivot column of row i, increasing, and every pivot is 1 with
    zeros above and below it. Every product of two residues is below 2**62 and reduced at once.
    """
    rank = 0
    for c in range(ncol):
        if rank == nrow:
            break
        p = -1
        for r in range(rank, nrow):
            if mat[r * ncol + c] != 0:
                p = r
                break
        if p < 0:
            continue
        if p != rank:
            for cc in range(c, ncol):
                y = mat[p * ncol + cc]
                mat[p * ncol + cc] = mat[rank * ncol + cc]
                mat[rank * ncol + cc] = y
        inv = _mod_inverse(mat[rank * ncol + c], d)
        for cc in range(c, ncol):
            mat[rank * ncol + cc] = (mat[rank * ncol + cc] * inv) % d
        for r in range(nrow):
            if r == rank:
                continue
            f = mat[r * ncol + c]
            if f != 0:
                for cc in range(c, ncol):
                    mat[r * ncol + cc] = (mat[r * ncol + cc] - f * mat[rank * ncol + cc]) % d
        piv[rank] = c
        rank += 1
    return rank


@_kernel
def _count_syndromes(det, d, ptr):
    """ptr[1 + shot] = the running count of the entries of det that are not 0 mod q, row by row."""
    for shot in range(det.shape[0]):
        n = 0
        for j in range(det.shape[1]):
            v = det[shot, j]
            if v != 0 and v % d != 0:
                n += 1
        ptr[shot + 1] = ptr[shot] + n


@_kernel
def _fill_syndromes(det, d, ptr, det_idx, det_val):
    """The entries of det that are not 0 mod q, in the CSR layout of ptr: their columns and residues."""
    for shot in range(det.shape[0]):
        k = ptr[shot]
        for j in range(det.shape[1]):
            v = det[shot, j]
            if v == 0:
                continue
            v %= d
            if v != 0:
                det_idx[k] = j
                det_val[k] = v
                k += 1


@njit(inline="always")
def _find(parent, r):
    """The root of r in the forest `parent`, halving the path on the way."""
    while parent[r] != r:
        parent[r] = parent[parent[r]]
        r = parent[r]
    return r


@_kernel
def _correct_batch(hyp_ptr, hyp_row, hyp_coef, syn_ptr, syn_det, syn_val, p0, use_p0, row_ptr, row_tgt, row_val,
                   term_ptr, term_run, term_w, term_a, n_real, nd, d, inv2, lam, run_phase, img_ptr, img_tgt, img_val,
                   kap_ptr, kap_col, kap_val, n_cols, out, rank, outside):
    """
    `ExactCorrector.correct` for a batch (section 14 of `MAGIC.md`).

    Per shot: the totals F (targets) of the hypothesis, and its terms (run, W, A) in chain form
    (section 15.3), which `sdim.dem._hypothesis_terms` computed from the same rows; the offset
    o = F plus lam W A (A / 2 + b) img over the terms; the coin rows, one per gauge column k of
    the rows kappa' of the terms (the coordinates of section 15.4), sum lam W A kappa'_k img,
    whose span is that of (6.2); then x = o - s on the detectors. Without a coin row the shot is
    outside when x_D != 0, and the prediction is o_L. Otherwise the coin rows on the targets they
    touch, detectors first, go to reduced row echelon form. The rows with a detector pivot reduce
    z = s - o_D; a detector left in z, or a detector with x != 0 that no coin row touches, puts
    the shot outside. Else l = o_L - z_L, and l - p0 is reduced by the rows with an observable
    pivot, whose number is `rank`. The prediction is p0 plus that reduced difference.

    The coin rows are split into components first: a union-find joins two rows that touch a
    common target. The matrix of the coin rows is block diagonal over the components, once its
    rows and columns are grouped, and its reduced row echelon form is that of each block, so
    each component gets its own dense matrix and elimination, and the reductions of z and of
    l - p0 by its rows touch its own targets only. The result is that of one elimination of all
    the coin rows, and the cost is the sum over the components instead of the product of all
    rows and all targets.

    The scratch arrays are sized by the model and allocated once. The coin entries and the
    dense matrices of a shot grow when a shot needs more. A shot touches only its own entries.
    """
    shots = hyp_ptr.size - 1
    no = out.shape[1]
    x = np.zeros(n_real, dtype=np.int64)
    x_seen = np.zeros(n_real, dtype=np.int64)
    x_list = np.empty(n_real, dtype=np.int64)
    row_seen = np.zeros(max(n_cols, 1), dtype=np.int64)
    row_of = np.empty(max(n_cols, 1), dtype=np.int64)
    col_seen = np.zeros(n_real, dtype=np.int64)
    col_of = np.empty(n_real, dtype=np.int64)
    col_list = np.empty(n_real, dtype=np.int64)
    col_row = np.empty(n_real, dtype=np.int64)
    cols = np.empty(n_real, dtype=np.int64)
    n_rows = max(n_cols, 1)
    parent = np.empty(n_rows, dtype=np.int64)
    row_comp = np.empty(n_rows, dtype=np.int64)
    row_loc = np.empty(n_rows, dtype=np.int64)
    comp_seen = np.zeros(n_rows, dtype=np.int64)
    comp_of = np.empty(n_rows, dtype=np.int64)
    r_start = np.empty(n_rows + 1, dtype=np.int64)
    c_start = np.empty(n_rows + 1, dtype=np.int64)
    r_fill = np.empty(n_rows, dtype=np.int64)
    c_fill = np.empty(n_rows, dtype=np.int64)
    m_start = np.empty(n_rows + 1, dtype=np.int64)
    ent_row = np.empty(64, dtype=np.int64)
    ent_tgt = np.empty(64, dtype=np.int64)
    ent_val = np.empty(64, dtype=np.int64)
    mat = np.empty(256, dtype=np.int64)
    piv = np.empty(max(n_cols, 1), dtype=np.int64)
    z = np.empty(n_real, dtype=np.int64)
    ell = np.zeros(max(no, 1), dtype=np.int64)
    for shot in range(shots):
        stamp = shot + 1
        nx = 0
        for k in range(hyp_ptr[shot], hyp_ptr[shot + 1]):
            c = hyp_coef[k]
            if c == 0:
                continue
            r = hyp_row[k]
            for e in range(row_ptr[r], row_ptr[r + 1]):
                t = row_tgt[e]
                if t < n_real:
                    nx = _add_entry(x, x_seen, x_list, nx, t, (c * row_val[e]) % d, d, stamp)
        if use_p0:
            for j in range(no):
                out[shot, j] = p0[shot, j]
        else:
            for i in range(nx):
                t = x_list[i]
                if t >= nd:
                    out[shot, t - nd] = x[t]
        nrow = 0
        ncol = 0
        nent = 0
        for i in range(term_ptr[shot], term_ptr[shot + 1]):
            a = term_run[i]
            if d == 2:
                # S_Q(eta), eta = -W mod 4: a flip of img for eta = 2, and for an odd term the
                # coin rows kappa' and the offset (h + b) img, eta = 1 + 2 h (Theorem 19.1).
                eta = (4 - term_w[i]) & 3
                if eta == 2:
                    ea = 0
                    c = 1
                else:
                    ea = 1
                    c = (eta >> 1) ^ (run_phase[a] & 1)
            else:
                tg = term_a[i]
                ea = (((lam * term_w[i]) % d) * tg) % d
                acc = (tg * inv2) % d + run_phase[a]
                if acc >= d:
                    acc -= d
                c = (ea * acc) % d
            if c != 0:
                for e in range(img_ptr[a], img_ptr[a + 1]):
                    nx = _add_entry(x, x_seen, x_list, nx, img_tgt[e], (c * img_val[e]) % d, d, stamp)
            for e in range(kap_ptr[a], kap_ptr[a + 1]):
                y = (kap_val[e] * ea) % d
                if y == 0:
                    continue
                k = kap_col[e]
                if row_seen[k] != stamp:
                    row_seen[k] = stamp
                    row_of[k] = nrow
                    parent[nrow] = nrow
                    nrow += 1
                lr = row_of[k]
                need = nent + img_ptr[a + 1] - img_ptr[a]
                if need > ent_row.size:
                    size = max(need, 2 * ent_row.size)
                    grown = np.empty(size, dtype=np.int64)
                    grown[:nent] = ent_row[:nent]
                    ent_row = grown
                    grown = np.empty(size, dtype=np.int64)
                    grown[:nent] = ent_tgt[:nent]
                    ent_tgt = grown
                    grown = np.empty(size, dtype=np.int64)
                    grown[:nent] = ent_val[:nent]
                    ent_val = grown
                for e2 in range(img_ptr[a], img_ptr[a + 1]):
                    t = img_tgt[e2]
                    if col_seen[t] != stamp:
                        col_seen[t] = stamp
                        col_list[ncol] = t
                        col_row[t] = lr
                        ncol += 1
                    else:
                        ra = _find(parent, lr)
                        rb = _find(parent, col_row[t])
                        if ra < rb:
                            parent[rb] = ra
                        elif rb < ra:
                            parent[ra] = rb
                    ent_row[nent] = lr
                    ent_tgt[nent] = t
                    ent_val[nent] = (y * img_val[e2]) % d
                    nent += 1
        for k in range(syn_ptr[shot], syn_ptr[shot + 1]):
            nx = _add_entry(x, x_seen, x_list, nx, syn_det[k], d - syn_val[k], d, stamp)
        off = False
        rk = 0
        if nrow == 0:
            for i in range(nx):
                t = x_list[i]
                if t < nd and x[t] != 0:
                    off = True
                    break
            if not off:
                for j in range(no):
                    out[shot, j] = 0
                for i in range(nx):
                    t = x_list[i]
                    if t >= nd:
                        out[shot, t - nd] = x[t]
        else:
            for i in range(nx):
                t = x_list[i]
                if t < nd and x[t] != 0 and col_seen[t] != stamp:
                    off = True
                    break
            if not off:
                # Components of the coin rows, numbered in order of their least row. Rows and
                # columns are grouped by component, columns by increasing target within each.
                ncomp = 0
                for r in range(nrow):
                    root = _find(parent, r)
                    if comp_seen[root] != stamp:
                        comp_seen[root] = stamp
                        comp_of[root] = ncomp
                        ncomp += 1
                    row_comp[r] = comp_of[root]
                for a in range(ncomp + 1):
                    r_start[a] = 0
                    c_start[a] = 0
                for r in range(nrow):
                    r_start[row_comp[r] + 1] += 1
                for c in range(ncol):
                    c_start[row_comp[_find(parent, col_row[col_list[c]])] + 1] += 1
                m_start[0] = 0
                for a in range(ncomp):
                    r_start[a + 1] += r_start[a]
                    c_start[a + 1] += c_start[a]
                    r_fill[a] = r_start[a]
                    c_fill[a] = c_start[a]
                    m_start[a + 1] = m_start[a] + (r_start[a + 1] - r_start[a]) * (c_start[a + 1] - c_start[a])
                for r in range(nrow):
                    a = row_comp[r]
                    row_loc[r] = r_fill[a] - r_start[a]
                    r_fill[a] += 1
                sorted_cols = np.sort(col_list[:ncol])
                for c in range(ncol):
                    t = sorted_cols[c]
                    a = row_comp[_find(parent, col_row[t])]
                    cols[c_fill[a]] = t
                    col_of[t] = c_fill[a] - c_start[a]
                    c_fill[a] += 1
                if m_start[ncomp] > mat.size:
                    mat = np.empty(max(m_start[ncomp], 2 * mat.size), dtype=np.int64)
                for i in range(m_start[ncomp]):
                    mat[i] = 0
                for i in range(nent):
                    r = ent_row[i]
                    a = row_comp[r]
                    p = m_start[a] + row_loc[r] * (c_start[a + 1] - c_start[a]) + col_of[ent_tgt[i]]
                    y = mat[p] + ent_val[i]
                    mat[p] = y - d if y >= d else y
                for c in range(ncol):
                    t = cols[c]
                    z[c] = (d - x[t]) % d if t < nd else 0
                for j in range(no):
                    ell[j] = 0
                for i in range(nx):
                    t = x_list[i]
                    if t >= nd:
                        ell[t - nd] = x[t]
                for j in range(no):
                    ell[j] = (ell[j] - out[shot, j]) % d
                for a in range(ncomp):
                    c0 = c_start[a]
                    nc = c_start[a + 1] - c0
                    block = mat[m_start[a]:m_start[a + 1]]
                    full = _row_echelon(block, r_start[a + 1] - r_start[a], nc, d, piv)
                    for i in range(full):
                        pc = piv[i]
                        if cols[c0 + pc] >= nd:
                            break
                        f = z[c0 + pc]
                        if f != 0:
                            for c in range(pc, nc):
                                z[c0 + c] = (z[c0 + c] - f * block[i * nc + c]) % d
                    for c in range(nc):
                        t = cols[c0 + c]
                        if t < nd:
                            if z[c0 + c] != 0:
                                off = True
                                break
                        else:
                            ell[t - nd] = (ell[t - nd] - z[c0 + c]) % d
                    if off:
                        break
                    for i in range(full):
                        pc = piv[i]
                        if cols[c0 + pc] < nd:
                            continue
                        rk += 1
                        f = ell[cols[c0 + pc] - nd]
                        if f != 0:
                            for c in range(pc, nc):
                                t = cols[c0 + c] - nd
                                ell[t] = (ell[t] - f * block[i * nc + c]) % d
                if off:
                    rk = 0
                else:
                    for j in range(no):
                        y = out[shot, j] + ell[j]
                        out[shot, j] = y - d if y >= d else y
        outside[shot] = off
        rank[shot] = rk
        for i in range(nx):
            x[x_list[i]] = 0


def compile_corrector(model, *, lines=None, correction: str = "frame"):
    """
    The corrector of an exact model under one of the rules of section 20 of `MAGIC.md`, for many batches.

    - "frame" (the default; xtim's name "none" is accepted): the `ExactCorrector`, the prediction
      of the observables from the exact law of the decoder's hypothesis, a Pauli frame. Its
      results are those of `ExactCorrector(model, lines)`.
    - "r2b": the hypothesis' rotation of the axes after t_c undone by one Pauli at t_c, with
      xtim's guard. Needs the circuit, or its `operator_model`.
    - "optimal": a diagonal Clifford before the readout that undoes the hypothesis' rotation of
      every observable readout that the detectors allow to fix, with a Pauli frame. Needs the
      circuit, or its `operator_model`.

    The last two return a `CliffordCorrector`, whose hypotheses name rows of the fault table of
    the operator model.

    Args:
        model (MagicModel, MagicDetectorErrorModel, MagicOperatorModel or Circuit): The exact
            model, or the circuit.
        lines (GeneratorLineModel, optional): Its first-order lines, if already built (see
            `ExactCorrector`).
        correction (str): The rule. Defaults to "frame".

    Returns:
        ExactCorrector or CliffordCorrector: The corrector.

    Raises:
        TypeError, ValueError: As `ExactCorrector` raises; ValueError for an unknown rule, for
            "r2b" or "optimal" on a model without its circuit, and for "r2b" on a circuit
            without it (`MagicOperatorModel.r2b_available`).
    """
    from ._magic_loop import CliffordCorrector, _rule
    rule = _rule(correction)
    if rule == "frame":
        if isinstance(model, MagicOperatorModel):
            model = model.model
        elif isinstance(model, Circuit):
            model = globals()["model"](model)
        return ExactCorrector(model, lines)
    if not isinstance(model, (MagicOperatorModel, Circuit)):
        raise ValueError(f"the {rule!r} correction needs the operator model of the circuit (section 5.4 of MAGIC.md): "
                         f"pass the circuit or sdim.magic.operator_model(circuit), not a {type(model).__name__}")
    return CliffordCorrector(model, rule, lines)


def exact_correction(model, syndromes, hypothesis: Hypothesis, *, first_order=None) -> ExactCorrection:
    """
    The prediction of the observables with the largest probability given a hypothesis and the syndrome.

    The same as `ExactCorrector(model).correct(syndromes, hypothesis, first_order)`. See
    `ExactCorrector` and section 14 of `MAGIC.md`.

    ```python
    import numpy as np
    from sdim.magic import Hypothesis, exact_correction, to_dem

    dem = to_dem(circuit)
    detectors, observables = dem.sample(1, seed=1)
    hypothesis = Hypothesis(np.array([0, 1]), np.array([3]), np.array([1]))   # row 3, once
    result = exact_correction(dem, detectors, hypothesis)
    ```

    Args:
        model (MagicModel or MagicDetectorErrorModel): The exact model.
        syndromes: (shots, num_detectors) integer array of detector values.
        hypothesis (Hypothesis): Rows and coefficients per shot.
        first_order: Optional (shots, num_observables) reference predictions.

    Returns:
        ExactCorrection: The predictions, and per shot `lossy`, `outside` and `rank`.

    Raises:
        TypeError: If model is not a `MagicModel` or a `MagicDetectorErrorModel`.
        ValueError: As `ExactCorrector.correct` raises.
    """
    return ExactCorrector(model).correct(syndromes, hypothesis, first_order)


# The output register and its exact fidelity (section 22 of MAGIC.md).
from ._magic_output import (OutputFidelity, OutputShots, OutputState, RecordFidelity, compile_fidelity,  # noqa: E402
                            correction_from_observables, extract_frame, output_candidates, output_is_deterministic,
                            output_state)

__all__ += ["OutputFidelity", "OutputShots", "OutputState", "RecordFidelity", "compile_fidelity",
            "correction_from_observables", "extract_frame", "output_candidates", "output_is_deterministic",
            "output_state"]

# Studies of noisy circuits (sdim/_magic_tools.py), as xtim's names.
from ._magic_tools import (PostselectedLER, postselected_logical_error_rate, scale_noise,  # noqa: E402
                           without_noise)

__all__ += ["PostselectedLER", "postselected_logical_error_rate", "scale_noise", "without_noise"]

# The operator model of section 5.4 of `MAGIC.md` lives in its own module.
from ._magic_law import MagicLaw  # noqa: E402
from ._magic_sample import MagicCoins  # noqa: E402
from ._magic_operator import MagicOperatorModel, operator_model  # noqa: E402
from ._magic_loop import (CliffordCorrection, CliffordCorrector, InfidelityResult, MagicLoop,  # noqa: E402
                          MagicStatus, compile_loop, score_plain)

# ------------------------------------------------------------------------------ line forms for decoders
# The pattern lines, the erasure lines, the Stim DEM text and the reject list of section 21 of
# `MAGIC.md` live in their own modules and are exported here.
from ._magic_lines import (CliffordRecord, LineForm, detector_error_model, detector_error_model_text,  # noqa: E402
                           erasure_lines, pattern_lines)
from ._magic_reject import (DemWithReject, PostselectFault, absorbed_faults, canonical_report,  # noqa: E402
                            detector_error_model_with_reject)
from ._magic_xdem import XdemLaw, XdemModel, read_provenance, read_xdem, xdem_from_circuit  # noqa: E402

__all__ += ["CliffordRecord", "DemWithReject", "LineForm", "PostselectFault", "absorbed_faults", "canonical_report",
            "detector_error_model", "detector_error_model_text", "detector_error_model_with_reject",
            "erasure_lines", "pattern_lines", "XdemLaw", "XdemModel", "read_provenance", "read_xdem",
            "xdem_from_circuit"]
# Decisions, Pauli expectations, IF-partitioned circuits and carried states (section 24 of MAGIC.md).
# Their modules import from this one when they load, so their names are bound on first use (PEP 562).
_SECTION_24 = {
    "._magic_decisions": ("DecisionModel", "DecisionSampler", "compile_decision_sampler", "decision_model"),
    "._magic_expectations": ("ExpectationModel", "ExpectationValue", "expectation_model", "parse_pauli"),
    "._magic_branches": ("BranchedCircuit", "CarriedState", "PartitionedSampler", "bare_state_of", "carried_model",
                         "compile_partitioned_sampler", "compile_sampler_from_carried_state", "input_state_of"),
}
_LAZY = {name: module for module, names in _SECTION_24.items() for name in names}


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module, __package__), name)
    globals()[name] = value
    return value


__all__ += sorted(_LAZY)

"""
The reject list, the canonical form and the absorbed faults of a noisy Clifford+T circuit.

- `absorbed_faults(circuit)`: the channel alternatives that change no law, which `sdim.magic.model`
  leaves out (section 5.3 of `sdim/tableau/MAGIC.md`), counted with their total probability. xtim
  writes the same report as `# xdem absorbed faults=N mass=p`.
- `canonical_report(circuit)`: xtim's canonical single-stage form (`docs/xdem.md`, section 7):
  every observable reads a record after the last detector record, and no noise acts between that
  point and the last non-Clifford gate after it.
- `detector_error_model_with_reject(source)`: xtim's `DemWithReject`, a line model for a decoder
  together with the faults it flags for post-selection.

Section 21 of the note gives the definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .circuit import Circuit
from .dem import DetectorErrorModel

__all__ = ["absorbed_faults", "canonical_report", "PostselectFault", "DemWithReject",
           "detector_error_model_with_reject"]


# ------------------------------------------------------------------------------ absorbed faults
def _rank(rows: list, d: int) -> int:
    from ._magic_lines import _rref

    return len(_rref(rows, d))


def _add_times(total: float, p: float, count: int) -> float:
    """total + p added count times: one by one for a few terms (as xtim adds them), else count * p."""
    if count <= 64:
        for _ in range(count):
            total += p
        return total
    return total + count * p


def absorbed_from_faults(analysis, faults) -> tuple:
    """
    (N, mass) of the absorbed alternatives, from the unit-fault rows of `magic._analyze(..., noise=True)`.

    A noise row (a gate, or one class of a gate with class keys) has unit-fault probes, X and Z on
    each of its qudits. A probe whose row was found to be a gauge shift counts as zero, as in the
    model. An alternative is absorbed when its combination of the probe rows is zero on every
    detector, observable and axis: it changes no law, alone or with other faults (section 4 of
    the note: the law depends on the totals (F, T) only). For a subgroup row of probability pi on P
    probes whose rows have rank k over F_q, the absorbed alternatives are the q**(P - k) - 1
    non-zero vectors of the kernel, each with probability pi / q**P. A table row is absorbed when
    its coefficients combine the probe rows to zero. The count does not enumerate F_q.
    """
    from .dem import _CODE_TABLE

    noise, row_ptr, row_tgt, row_val, shift = faults
    d = int(analysis.dimension)
    sizes = np.diff(row_ptr)
    sizes = np.where(shift, 0, sizes)
    start = noise.probe_start
    has_table = _CODE_TABLE[noise.code_arr]
    rp, rt, rv = row_ptr.tolist(), row_tgt.tolist(), row_val.tolist()

    def probe_row(k):
        if not sizes[k]:
            return {}
        return {t: v % d for t, v in zip(rt[rp[k]:rp[k + 1]], rv[rp[k]:rp[k + 1]]) if v % d}

    count, mass = 0, 0.0
    for i in range(len(noise.codes)):
        prob = float(noise.prob[i])
        if not prob > 0.0:
            continue
        rows = [probe_row(k) for k in range(int(start[i]), int(start[i + 1]))]
        if has_table[i]:
            table = noise.tables[i]
            for coeffs, p in zip(table.coefficients.tolist(), table.probabilities.tolist()):
                if not p > 0.0:
                    continue
                total: dict = {}
                from ._magic_lines import _add

                for row, c in zip(rows, coeffs):
                    _add(total, row, int(c), d)
                if not total:
                    count += 1
                    mass += float(p)
            continue
        P = len(rows)
        kernel = P - _rank([r for r in rows if r], d)
        n = d ** kernel - 1
        if n:
            count += n
            mass = _add_times(mass, float(noise.pi[i]) / d ** P, n)
    return count, mass


def absorbed_faults(circuit: Circuit) -> tuple:
    """
    The absorbed faults of a noisy circuit: (N, mass), the alternatives that change no law.

    N is the number of channel alternatives that change no law (no detector, observable or axis
    sees them, alone or with other faults), and mass the sum of their probabilities. The header
    `# xdem absorbed` of an xdem file counts the alternatives that the file leaves out, which can
    differ by the few with a non-zero strict shift (section 23.2 of `MAGIC.md`). `sdim.magic`
    leaves them out of its model (section 5.3 of `MAGIC.md`), which is exact. The report says how
    much probability left with them: to first order the probability that no line of the model
    fires is the probability that no circuit fault fires times exp(mass). The mass is a sum, not
    a probability, and can exceed 1 on a large circuit.

    Raises:
        MagicCircuitError: As `sdim.magic.model` raises.
    """
    from . import magic

    analysis, faults = magic._analyze(circuit, True, noise=True)
    return absorbed_from_faults(analysis, faults)


# ------------------------------------------------------------------------------ the canonical form
_STIM_MEASURE_ONE = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY", "MPAD"}
_STIM_MEASURE_PAIR = {"MXX", "MYY", "MZZ"}
_STIM_NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
               "E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR", "I_ERROR", "II_ERROR"}
_STIM_NON_CLIFFORD = {"T", "T_DAG", "CS", "CS_DAG", "CCZ", "CH", "TPP", "TPP_DAG"}


@dataclass
class _Instruction:
    name: str
    line: int                 # source line, or the operation index
    records: range            # the records it measures
    noisy: bool               # a noise channel or noisy measurement with a non-zero probability
    non_clifford: bool
    flip: float = 0.0         # the readout flip probability of a noisy measurement


def _stim_instructions(text: str) -> tuple:
    """The instructions of Stim text (REPEAT unrolled), and the detectors and observables as record sets."""
    import re

    from .stim_io import _lines

    instrs, dets, obs = [], [], {}
    records = 0
    for no, s in _lines(text):
        m = re.match(r"^([A-Za-z_0-9]+)(?:\(([^)]*)\))?\s*(.*)$", s)
        if not m:
            raise ValueError(f"line {no}: cannot read {s!r}")
        name, args, rest = m.group(1).upper(), m.group(2), m.group(3)
        argv = [float(x) for x in args.split(",")] if args and args.strip() else []
        targets = rest.split()
        if name == "DETECTOR" or name == "OBSERVABLE_INCLUDE":
            recs: dict = {}
            for t in targets:
                r = re.match(r"rec\[-(\d+)\]$", t)
                if r:
                    k = records - int(r.group(1))
                    recs[k] = recs.get(k, 0) ^ 1
            recs = {k for k, v in recs.items() if v}
            if name == "DETECTOR":
                dets.append(recs)
            else:
                k = int(argv[0]) if argv else 0
                obs[k] = obs.get(k, set()) ^ recs
            continue
        n_rec = 0
        if name in _STIM_MEASURE_ONE:
            n_rec = sum(1 for t in targets if t.lstrip("!").isdigit())
        elif name in _STIM_MEASURE_PAIR:
            n_rec = sum(1 for t in targets if t.lstrip("!").isdigit()) // 2
        elif name == "MPP":
            n_rec = len(targets)
        measure = n_rec > 0 or name in _STIM_MEASURE_ONE | _STIM_MEASURE_PAIR | {"MPP"}
        flip = argv[0] if measure and argv else 0.0
        noisy = (name in _STIM_NOISE and any(a > 0 for a in argv)) or flip > 0
        instrs.append(_Instruction(name, no, range(records, records + n_rec), noisy, name in _STIM_NON_CLIFFORD,
                                   flip))
        records += n_rec
    n_obs = max(obs) + 1 if obs else 0
    return instrs, dets, [obs.get(k, set()) for k in range(n_obs)]


def _sdim_instructions(circuit: Circuit) -> tuple:
    """The operations of an sdim circuit as instructions, and its detectors and observables as record sets."""
    from .dem import _detector_coefficients
    from .gatedata import NON_CLIFFORD_GATE_IDS
    from .program import Program
    from .stim_io import _without_magic

    d = int(circuit.dimension)
    state = np.random.get_state()
    try:
        _, _, detector_info = Program._build_ir([_without_magic(circuit)], 1)
    finally:
        np.random.set_state(state)
    dets, obs, _, _ = _detector_coefficients(detector_info, d)
    instrs = []
    records = 0
    for i, op in enumerate(circuit.operations):
        name = op.name
        n_rec = 1 if name in ("M", "M_X") else 0
        params = op.params or {}
        noisy = False
        if name in ("N1", "N2"):
            if params.get("pauli_probs"):
                noisy = any(float(p) > 0 for p in params["pauli_probs"].values())
            elif params.get("prob_dist") is not None:
                noisy = True
            else:
                noisy = float(params.get("prob", 0.0) or 0.0) > 0
        instrs.append(_Instruction(name, i, range(records, records + n_rec), noisy,
                                   op.gate_id in NON_CLIFFORD_GATE_IDS))
        records += n_rec
    to_set = [{k for k, c in row.items() if c % d} for row in dets]
    return instrs, to_set, [{k for k, c in row.items() if c % d} for row in obs]


def canonical_report(circuit) -> tuple:
    """
    xtim's check of the canonical single-stage form, without exporting: (True, None) or (False, reason).

    Let t_c be the point right after the instruction that measures the last record any detector
    reads (the start of the circuit if no detector reads a record). The circuit is canonical when

    - (C1') every observable reads at least one record measured after t_c. A record of the same
      instruction as the last detector record is not after it, and an observable with no record
      fails, and
    - (C2') no noise with a non-zero probability acts between t_c and the last non-Clifford gate
      after t_c. Noise after that gate, or after t_c when no non-Clifford gate follows, is allowed.

    Then the decoder's input is complete at t_c, and the readout after it is a fixed map of the
    state at t_c whose only noise is classical readout flips (`docs/xdem.md`, section 7, of xtim).

    Args:
        circuit: An sdim `Circuit` (its operations are the instructions: at q = 2, a Stim
            instruction on several qubits is several sdim operations, so pass the Stim text to
            group them as xtim does), or Stim circuit text (a str, xtim's instructions included).

    Returns:
        tuple: (True, None), or (False, reason) naming the first violation (the observable and
            its last record, or the noise instruction, by line or operation index) and the number
            of others.
    """
    if isinstance(circuit, str):
        instrs, dets, obs = _stim_instructions(circuit)
        where = "line"
    elif isinstance(circuit, Circuit):
        instrs, dets, obs = _sdim_instructions(circuit)
        where = "operation"
    else:
        raise TypeError(f"canonical_report takes a Circuit or Stim text, not {type(circuit).__name__}")
    last = max((max(s) for s in dets if s), default=-1)
    tc = -1
    if last >= 0:
        tc = next(i for i, ins in enumerate(instrs) if last in ins.records)
    after = instrs[tc].records.stop if tc >= 0 else 0
    line_of = {r: ins.line for ins in instrs for r in ins.records}
    if tc >= 0:
        det = next(j for j, recs in enumerate(dets) if last in recs)
        point = f"the last detector record (record #{last} of D{det}, {where} {instrs[tc].line})"
    else:
        point = "t_c = the start of the circuit (no detector reads a record)"
    problems = []
    for k, recs in enumerate(obs):
        if not recs:
            problems.append(f"observable L{k} reads no record (none measured after {point})")
        elif max(recs) < after:
            latest = max(recs)
            how = "by the same instruction" if latest in instrs[tc].records else "before it"
            problems.append(f"observable L{k} reads no record measured after {point}: its latest, record #{latest} "
                            f"({where} {line_of[latest]}), is measured {how}")
    last_nc = max((i for i, ins in enumerate(instrs) if ins.non_clifford and i > tc), default=None)
    if last_nc is not None:
        gate = f"the last non-Clifford gate ({instrs[last_nc].name}, {where} {instrs[last_nc].line})"
        for i in range(tc + 1, last_nc):
            ins = instrs[i]
            if not ins.noisy:
                continue
            if ins.flip > 0:
                what = f"noisy measurement at {where} {ins.line} (record #{ins.records.start}, readout flip p={ins.flip:g})"
            else:
                what = f"noise {ins.name} at {where} {ins.line}"
            problems.append(f"{what} acts between {point} and {gate}")
    if not problems:
        return True, None
    more = len(problems) - 1
    return False, problems[0] + (f" (and {more} more violation(s))" if more else "")


# ------------------------------------------------------------------------------ the reject list
@dataclass(frozen=True)
class PostselectFault:
    """
    One fault the decoder model does not hold as Pauli lines, flagged for post-selection.

    Attributes:
        detectors (list): The detectors its law can change.
        probability (float): Its probability.
    """

    detectors: list
    probability: float


@dataclass(frozen=True)
class DemWithReject:
    """
    xtim's `DemWithReject`: a decoder model and the faults to flag.

    `postselect_faults` is the primary output: each fault that the line model does not hold, with
    the detectors its law can change and its probability. `reject_detectors` is their union, and
    `keep_mask(dets)` keeps the shots in which none of them fired, the blunt and always sound
    post-selection of xtim. Both are empty unless `flag_unmodelled` was set (see
    `detector_error_model_with_reject`), and the model is then the one of `pattern_lines`.

    Attributes:
        dem (DetectorErrorModel): The lines, as `pattern_lines(...).dem`.
        reject_detectors (list): The detectors of the flagged faults, in increasing order.
        postselect_faults (list): The `PostselectFault`s.
        clifford_faults (int): The number of Clifford records.
        clifford_dropped_mass (float): The mass the cutoff dropped (0 at clifford_cutoff=None).
        lines (LineForm): The line form, with its records and text.
    """

    dem: DetectorErrorModel
    reject_detectors: list
    postselect_faults: list
    clifford_faults: int = 0
    clifford_dropped_mass: float = 0.0
    lines: object = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        return ("DemWithReject(detectors=%d, mechanisms=%d, reject_detectors=%d, postselect_faults=%d, "
                "clifford_faults=%d, clifford_dropped_mass=%.3g)" % (
                    self.dem.num_detectors, len(self.dem.mechanisms), len(self.reject_detectors),
                    len(self.postselect_faults), self.clifford_faults, self.clifford_dropped_mass))

    def keep_mask(self, dets) -> np.ndarray:
        """
        The shots to keep: True where no reject detector fired (is non-zero).

        Args:
            dets: Detector values, shape (shots, num_detectors), residues mod q or booleans.

        Returns:
            np.ndarray: bool, shape (shots,).

        Raises:
            ValueError: If `dets` is not two-dimensional with num_detectors columns.
        """
        dets = np.asarray(dets)
        if dets.ndim != 2:
            raise ValueError(f"dets must have shape (shots, num_detectors), not ndim = {dets.ndim}")
        if dets.shape[1] != self.dem.num_detectors:
            raise ValueError(f"dets has {dets.shape[1]} columns, but the model has {self.dem.num_detectors} "
                             "detectors: pass every detector of every shot")
        if not self.reject_detectors:
            return np.ones(dets.shape[0], dtype=bool)
        return ~(dets[:, self.reject_detectors] != 0).any(axis=1)

    def to_stim(self):
        """The lines as a `stim.DetectorErrorModel` (q = 2)."""
        return self.lines.to_stim()




def detector_error_model_with_reject(source, *, clifford_cutoff=2, approximate_disjoint_errors: bool = False,
                                     flag_unmodelled: bool = False, max_lines: int | None = None) -> DemWithReject:
    """
    xtim's `detector_error_model_with_reject`: the pattern-line model and the faults to post-select.

    By default this is xtim's result for a circuit without `PAULI_EXPECTATION` columns: the model
    of `pattern_lines`, no flagged fault, and the Clifford records with their dropped mass.

    With `flag_unmodelled=True` the Clifford records that the line model does not hold are flagged,
    each with the detectors its law can change and its probability:

    - a record whose every line the cutoff dropped (kept = 0): the decoder never sees it, and
    - a lossy record, whose coin space holds a vector that is zero on every detector: the
      observables are then a coin flip that no Pauli correction from the syndrome can undo.

    A flagged record whose law can change no detector cannot be post-selected, and is refused.

    Args:
        source: As `pattern_lines` takes it.
        clifford_cutoff, approximate_disjoint_errors, max_lines: As for `pattern_lines`.
        flag_unmodelled (bool): Flag the records above. Defaults to False, xtim's result.

    Returns:
        DemWithReject: The model and the flagged faults.

    Raises:
        ValueError: As `pattern_lines` raises, and with `flag_unmodelled` for a lossy record that
            changes no detector.
    """
    from ._magic_lines import DEFAULT_MAX_LINES, _lossy_record, pattern_lines

    form = pattern_lines(source, clifford_cutoff=clifford_cutoff, approximate_disjoint_errors=approximate_disjoint_errors,
                         max_lines=DEFAULT_MAX_LINES if max_lines is None else max_lines)
    nd = form.dem.num_detectors
    faults = []
    if flag_unmodelled:
        for i, rec in enumerate(form.records):
            if form.record_kept[i] and not _lossy_record(rec, nd):
                continue
            detectors = [t for t in rec.support if t < nd]
            if not detectors:
                raise ValueError(f"Clifford record f{rec.index} ({rec.source}, alternatives {'|'.join(rec.alternatives)}) "
                                 "randomizes an observable and changes no detector: no post-selection can remove "
                                 "it, and no decoder can correct it")
            faults.append(PostselectFault(detectors, rec.probability))
    reject = sorted({j for f in faults for j in f.detectors})
    return DemWithReject(form.dem, reject, faults, form.num_clifford_faults, form.dropped_mass, form)


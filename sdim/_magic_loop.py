"""
The decoder in the loop for `sdim.magic`: Clifford corrections, per-shot scores and infidelities.

This is xtim's `XdemSampler.score`, `infidelity` and `correction` (`docs/xdem.md`, section 4) for
qudits, on the operator model of section 5.4 of `sdim/tableau/MAGIC.md`. Section 20 of the note
defines the three rules and proves what the scores mean:

- "frame" (xtim's "none"): the prediction of `ExactCorrector`, a Pauli frame.
- "r2b": the hypothesis' rotation of the axes after t_c undone by one Pauli at t_c, applied when
  it does not open an observable that the hypothesis' law fixes (xtim's guard).
- "optimal": a diagonal Clifford K on the observable readouts and the gauge and hidden qudits
  that undoes the hypothesis' rotation of every observable readout that a combination of
  detectors can fix, with a Pauli frame.

A shot passes with probability Pr(observables = prediction | detectors, fired faults, K), which
is 0 or q**-k. A shot in which neither the fired faults nor the hypothesis rotate an axis with a
non-empty row img has the plain law of its summed shift, and its score is read off the arrays at
once. The other shots run the Python code of `sdim._magic_correct`, the definitions of section 20
term by term.
"""

from __future__ import annotations

import math
import operator
import threading
from typing import NamedTuple

import numpy as np

from ._magic_correct import Composite, _add, _Data, composite, given, law, optimal, passes, r2b
from ._magic_operator import MagicOperatorModel, operator_model

__all__ = ["CliffordCorrection", "CliffordCorrector", "InfidelityResult", "MagicLoop", "MagicStatus", "compile_loop",
           "score_plain"]

_RULES = {"frame": "frame", "none": "frame", "r2b": "r2b", "optimal": "optimal"}


def _rule(correction) -> str:
    if correction is None:
        return "frame"
    rule = _RULES.get(correction) if isinstance(correction, str) else None
    if rule is None:
        raise ValueError(f"correction must be one of 'frame' (alias 'none'), 'r2b' and 'optimal', not {correction!r}")
    return rule


def _rows_of(hyp, shot: int) -> dict:
    a, b = int(hyp.shot_ptr[shot]), int(hyp.shot_ptr[shot + 1])
    out: dict = {}
    for r, c in zip(hyp.row[a:b].tolist(), hyp.coefficient[a:b].tolist()):
        out[r] = out.get(r, 0) + c
    return out


class _Unread:
    """The unread shifts of a decoder's lines per shot (`_LineHypothesis`), as lists over the detectors and observables."""

    def __init__(self, hypothesis, num_detectors: int, num_observables: int):
        from .magic import _unread_shift
        found = _unread_shift(hypothesis, num_detectors, num_observables)
        self.shots, self.det, self.obs = found if found is not None else (np.zeros(0, dtype=np.int64),) * 3
        self._at = {shot: i for i, shot in enumerate(self.shots.tolist())}
        self._none = ([0] * num_detectors, [0] * num_observables)

    def of(self, shot: int) -> tuple:
        """(detector shifts, observable shifts) of a shot."""
        i = self._at.get(shot)
        return self._none if i is None else (self.det[i].tolist(), self.obs[i].tolist())


# The per-shot results of the Python code are kept in a dict keyed by the shot's inputs, as xtim keeps
# its laws. Many shots of a run share their faults, hypothesis and syndrome, and such a shot reads its
# result back at the cost of the key. The dict is emptied when it holds this many entries.
_CACHE_CAP = 65536


def _key_of(hyp, shot: int) -> bytes:
    """The rows and coefficients of one shot of a `Hypothesis` as bytes, a key for the caches."""
    a, b = int(hyp.shot_ptr[shot]), int(hyp.shot_ptr[shot + 1])
    return hyp.row[a:b].tobytes() + b"|" + hyp.coefficient[a:b].tobytes()


def _cached(cache: dict, key, compute):
    """cache[key], computed by compute() and stored when it is missing."""
    found = cache.get(key)
    if found is None:
        if len(cache) >= _CACHE_CAP:
            cache.clear()
        found = cache[key] = compute()
    return found


class CliffordCorrection(NamedTuple):
    """
    The corrections of a batch of shots under one rule, for a physical implementation.

    Attributes:
        rule (str): "r2b" or "optimal".
        predictions (np.ndarray): (shots, num_observables) int64. The predicted value of each
            observable readout after the Clifford part of the correction. For "optimal" it is
            minus the frame: with the frame Z[frame] applied the prediction is 0 (xtim measures the
            corrected Pauli with its frame and predicts +1).
        lossy (np.ndarray): (shots, num_observables) bool. For "optimal", the observables whose
            rotated readout no combination of detectors fixes (they get no Clifford of their own
            and a frame from the lexicographic rule). For "r2b", the observables that the chosen
            law leaves open given the detectors.
        outside (np.ndarray): (shots,) bool. The syndrome has probability 0 under the hypothesis.
        applied (np.ndarray): (shots,) bool. For "r2b", whether the Pauli at t_c is applied. For
            "optimal", whether K has a Clifford part.
        details (list): Per shot, None when the hypothesis rotates no axis with a non-empty row
            img (no Clifford, the correction is the frame `-predictions`), and otherwise a dict:
            for "r2b" {"late": {late axis: shift of the Pauli at t_c}}, for "optimal" {"gamma":
            the symmetric matrix of K over the model qudits as {a: {b: value}}, "frame": {readout:
            exponent of Z}, "pivots": the pivot detectors, "weights": per observable P_k as
            {detector: coefficient} or None when lossy, "axes": per observable the exponents
            {axis: e} of the corrected readout, "phase": per observable the phase c_k of the
            corrected readout (None when lossy), in units of w at odd q and of i at q = 2, see
            section 20.4 of `MAGIC.md`}. At odd q, measuring the Pauli O_L prod_g Q_g^(-e_g) of the
            circuit gives w^a with a = r_L - c_k - frame_k predicted, r_L the noiseless value of
            the observable. At q = 2, measuring O_L prod_g Q_g^(e_g) gives i^a with
            a = 2 r_L - c_k - 2 frame_k predicted.
    """

    rule: str
    predictions: np.ndarray
    lossy: np.ndarray
    outside: np.ndarray
    applied: np.ndarray
    details: list


class CliffordCorrector:
    """
    The "r2b" and "optimal" corrections of a decoder's hypothesis (section 20 of `MAGIC.md`).

    Made by `compile_corrector(source, correction="r2b" or "optimal")`, from a circuit or a
    `MagicOperatorModel`. The interface is that of `ExactCorrector`: `lines`, `line_rows`,
    `read_lines` and `correct`. Hypotheses name rows of the fault table of the operator model,
    `operator_model.model`.

    Args:
        source (Circuit or MagicOperatorModel): The noisy circuit, or its operator model.
        rule (str): "r2b" or "optimal".
        lines (GeneratorLineModel, optional): The first-order lines of the model, if built.

    Raises:
        ValueError: For "r2b" on a model without it (see `MagicOperatorModel.r2b_available`).
    """

    def __init__(self, source, rule: str, lines=None):
        from .magic import ExactCorrector
        op = source if isinstance(source, MagicOperatorModel) else operator_model(source)
        rule = _rule(rule)
        if rule == "frame":
            raise ValueError("the frame rule is ExactCorrector: use compile_corrector(model)")
        if rule == "r2b":
            ok, reason = op.r2b_available
            if not ok:
                raise ValueError(f"the r2b correction is not available on this circuit: {reason}. Use "
                                 "correction='optimal' or 'frame'")
        self.rule = rule
        self.operator_model = op
        self._exact = ExactCorrector(op.model, lines)
        self.dimension = self._exact.dimension
        self.num_detectors = self._exact.num_detectors
        self.num_observables = self._exact.num_observables
        self.num_rows = self._exact.num_rows
        self._data = None
        self._late = set(op.late_axes)
        from .magic import _chain_rows
        self._rotates = _chain_rows(op.model)[3]

    @property
    def lines(self):
        """The first-order lines of the model (see `ExactCorrector.lines`)."""
        return self._exact.lines

    def line_rows(self, line: int) -> dict:
        """See `ExactCorrector.line_rows`."""
        return self._exact.line_rows(line)

    def read_lines(self, shot_ptr, line, power):
        """See `ExactCorrector.read_lines`."""
        return self._exact.read_lines(shot_ptr, line, power)

    def data(self) -> _Data:
        """The rows of the operator model as dicts, built once."""
        if self._data is None:
            self._data = _Data(self.operator_model)
        return self._data

    def correct(self, syndromes, hypothesis, first_order=None) -> CliffordCorrection:
        """
        The correction of each shot.

        Args:
            syndromes: (shots, num_detectors) detector values.
            hypothesis (Hypothesis): The decoder's faults, on the rows of the operator model.
            first_order: Ignored by "optimal"; for "r2b" it is not used either (xtim's rule takes
                the hypothesis' observable flips as the reference of the lexicographic rule).

        Returns:
            CliffordCorrection: The corrections.
        """
        base = self._exact.correct(syndromes, hypothesis)
        det = np.asarray(syndromes)
        shots = det.shape[0]
        no = self.num_observables
        predictions = base.predictions.copy()
        lossy = np.zeros((shots, no), dtype=bool)
        outside = base.outside.copy()
        applied = np.zeros(shots, dtype=bool)
        details = [None] * shots
        hyp_rot = _shot_any(hypothesis, self._rotates) & ~_keeps_decoder(hypothesis, base.outside)
        unread = _Unread(hypothesis, self.num_detectors, no)
        for shot in np.flatnonzero(hyp_rot).tolist():
            data = self.data()
            u_det, u_obs = unread.of(shot)
            hyp = composite(data, _rows_of(hypothesis, shot))
            s = [(int(v) - u) % self.dimension for v, u in zip(det[shot], u_det)]
            if self.rule == "optimal":
                corr = optimal(data, hyp, s)
                if any(u_obs):
                    corr = corr._replace(K=_with_shift(data, corr.K, u_obs))
                predictions[shot] = [(-corr.K.frame.get(data.n_det + k, 0)) % self.dimension for k in range(no)]
                lossy[shot] = corr.lossy
                applied[shot] = bool(corr.K.gamma)
                details[shot] = {"gamma": corr.K.gamma, "frame": corr.K.frame, "pivots": corr.pivots,
                                 "weights": corr.weights, "axes": corr.axes, "phase": corr.phase}
            else:
                corr = r2b(data, hyp, s, self._late)
                predictions[shot] = [(p + u) % self.dimension for p, u in zip(corr.prediction, u_obs)]
                applied[shot] = corr.applied
                details[shot] = {"late": corr.late}
                T = dict(hyp.T)
                if corr.applied:
                    for g, t in corr.late.items():
                        _add(T, {g: t}, 1, data.d)
                g = given(data, law(data, Composite(hyp.F, T, hyp.chi)), s)
                for row in g.basis:
                    for k in row:
                        lossy[shot, k] = True
                outside[shot] = g.outside
        return CliffordCorrection(self.rule, predictions, lossy, outside, applied, details)


def _keeps_decoder(hypothesis, outside) -> np.ndarray:
    """Per shot, whether the decoder's own prediction stays: a line named a fault that cannot give the syndrome."""
    out = np.zeros(len(outside), dtype=bool)
    named = getattr(hypothesis, "_named", None)
    if named is not None:
        out[named[0]] = outside[named[0]]
    return out


def _with_shift(data, K, shift):
    """The correction K with the frame of a plain shift of the observables, which it takes back."""
    frame = dict(K.frame)
    _add(frame, {data.n_det + k: y for k, y in enumerate(shift) if y}, -1, data.d)
    return K._replace(frame=frame)


def _shot_any(hypothesis, flags) -> np.ndarray:
    """Per shot, whether a row of the hypothesis has its flag set."""
    ptr = np.asarray(hypothesis.shot_ptr, dtype=np.int64)
    rows = np.asarray(hypothesis.row, dtype=np.int64)
    hit = flags[rows].astype(np.int64) if len(rows) else np.zeros(0, dtype=np.int64)
    cumulative = np.zeros(len(hit) + 1, dtype=np.int64)
    np.cumsum(hit, out=cumulative[1:])
    return cumulative[ptr[1:]] - cumulative[ptr[:-1]] > 0


class MagicStatus(NamedTuple):
    """
    What scoring needs of each shot of `MagicLoop.sample` (xtim's status).

    Attributes:
        detectors (np.ndarray): (shots, num_detectors) the sampled detectors.
        observables (np.ndarray): (shots, num_observables) the sampled observables.
        fired: The `FiredMechanisms` of the shots.
        faults: The fired faults as a `Hypothesis` on the rows of the fault table (the genie's
            hypothesis).
        rank (np.ndarray): (shots,) the dimension of the space C of observable values that the
            fired faults leave open given the detectors.
        open (list): Per shot, None when rank is 0, else the reduced basis of C as dicts
            {observable: value}.
        rotating (np.ndarray): (shots,) whether a fired fault rotates an axis with a non-empty
            row img.
        coins: The `MagicCoins` the sampler drew in each shot: with the fired faults they give
            the shot's detectors and observables.
    """

    detectors: np.ndarray
    observables: np.ndarray
    fired: object
    faults: object
    rank: np.ndarray
    open: list
    rotating: np.ndarray
    coins: object = None

    @property
    def num_shots(self) -> int:
        return len(self.rank)


class InfidelityResult(NamedTuple):
    """
    The result of `MagicLoop.infidelity`, as xtim's `InfidelityResult`.

    Attributes:
        mean (float): 1 - the mean pass over the accepted shots.
        stderr (float): Its standard error, sqrt(var(pass) / accepted) with the population variance.
        accepted (int): Shots kept by the post-selection.
        shots (int): Attempted shots.
        giveup_fraction (float): The fraction of accepted shots on which the decoder gave up.
        counters (dict): The counters of the scored shots (see `MagicLoop.counters`).
    """

    mean: float
    stderr: float
    accepted: int
    shots: int
    giveup_fraction: float
    counters: dict


def score_plain(observables, flips) -> np.ndarray:
    """
    xtim's `score_plain`: 1.0 for a shot whose predicted observables equal the sampled ones mod q, else 0.0.

    Args:
        observables: (shots, num_observables) sampled values.
        flips: (shots, num_observables) predictions.

    Returns:
        np.ndarray: float64 per shot.
    """
    a = np.asarray(observables)
    b = np.asarray(flips)
    if a.shape != b.shape:
        raise ValueError(f"observables have shape {a.shape} and flips {b.shape}")
    if a.ndim != 2:
        raise ValueError("observables and flips must be two-dimensional (shots, num_observables)")
    return (a.astype(np.int64) == b.astype(np.int64)).all(axis=1).astype(np.float64)


class MagicLoop:
    """
    The decoder in the loop on the operator model of a noisy Clifford+T circuit (xtim's `XdemSampler`).

    Made by `compile_loop(source, seed=...)`. It samples the detectors and observables of the
    operator model, `operator_model.model`, with the fired faults and the status of each shot
    (`sample`), scores a decoder's predictions or hypotheses under each rule (`score`), exports
    the corrections (`correction`) and estimates infidelities (`infidelity`). The rows it samples
    are those of `MagicSampler` on the operator model, except that a fault that changes no outcome
    but has an X part an earlier axis sees fires as well (its X part enters the "optimal" score),
    so the seeded rows differ from `compile_sampler(op.model, seed)`.

    Args:
        source (Circuit or MagicOperatorModel): The noisy circuit, or its operator model.
        seed: Seed of the sampling stream. Fresh entropy if None.
        dtype: Integer dtype of the sampled arrays. Defaults to int64.
    """

    def __init__(self, source, seed=None, dtype=np.int64):
        from .magic import ExactCorrector, _chain_rows
        op = source if isinstance(source, MagicOperatorModel) else operator_model(source)
        self.operator_model = op
        self._dtype = dtype
        self._sampler = _loop_sampler(op, seed, dtype)
        self._exact = ExactCorrector(op.model)
        self._rotates = _chain_rows(op.model)[3]
        self._data = None
        self._correctors: dict = {}
        self._counters = _zero_counters()
        self._lock = threading.Lock()
        self._score_cache: dict = {}
        self._open_cache: dict = {}

    # ------------------------------------------------------------------ properties
    @property
    def dimension(self) -> int:
        return self._exact.dimension

    @property
    def num_detectors(self) -> int:
        return self._exact.num_detectors

    @property
    def num_observables(self) -> int:
        return self._exact.num_observables

    @property
    def num_axes(self) -> int:
        return self.operator_model.num_axes

    @property
    def num_gauge(self) -> int:
        """r, the gauge qudits of the reduced model."""
        return self.operator_model.num_gauge

    @property
    def num_hidden(self) -> int:
        """m, the hidden qudits of the reduced model."""
        return self.operator_model.num_hidden

    @property
    def num_lines(self) -> int:
        """The mechanisms of the operator model, xtim's error lines."""
        return self.operator_model.model.num_mechanisms

    @property
    def num_rotating(self) -> int:
        """The mechanisms with a row that rotates an axis with a non-empty row img."""
        return self._sampler.num_rotating

    @property
    def tc(self) -> int:
        """t_c as an instruction index (see `MagicOperatorModel.tc`)."""
        return self.operator_model.tc

    @property
    def late_axes(self) -> list:
        return self.operator_model.late_axes

    @property
    def invisible_residues(self) -> int:
        """xtim's `invisible_residues`, see `MagicOperatorModel.invisible_residues`."""
        return self.operator_model.invisible_residues

    @property
    def r2b_available(self) -> tuple:
        return self.operator_model.r2b_available

    @property
    def lines(self):
        """The first-order lines of the operator model, for decoders."""
        return self._exact.lines

    def read_lines(self, shot_ptr, line, power):
        """See `ExactCorrector.read_lines`."""
        return self._exact.read_lines(shot_ptr, line, power)

    def data(self) -> _Data:
        if self._data is None:
            self._data = _Data(self.operator_model)
        return self._data

    def counters(self) -> dict:
        """
        Counts of the scored shots, as xtim's `counters()`: lines_shots (shots scored with a
        hypothesis), lines_applied and lines_withheld ("r2b": the Pauli at t_c applied, or held
        back by the guard), lines_coin_after (an observable left open after the correction),
        lines_lossy ("optimal": an observable no detector combination fixes), lines_approximate (a
        fired line that names no fault, kept as a plain shift), lines_outside (the
        syndrome has probability 0 under the hypothesis), and the sampler's counters.
        """
        with self._lock:
            out = dict(self._counters)
        out.update(self._sampler.counters())
        return out

    # ------------------------------------------------------------------ sampling
    @property
    def seed(self):
        """The seed of the sampling stream, see `MagicSampler.seed`: compile_loop(source, seed) repeats it."""
        return self._sampler.seed

    def sample(self, shots: int, *, postselect=None, counts: bool = False, threads=None,
               append_observables: bool = False):
        """
        Draws shots with their status.

        Returns:
            tuple: (detectors, observables, status), and with `postselect` a last item, the number
                of discarded shots (or the counts dict with `counts`), as `MagicSampler.sample`.
                With `append_observables` the first item is one array with the observables after
                the detectors in each row, in place of the first two. The status holds both apart.
        """
        result = self._sample_from(self._sampler, shots, postselect, counts, threads)
        if append_observables:
            return (np.concatenate((result[0], result[1]), axis=1),) + result[2:]
        return result

    def _sample_from(self, sampler, shots, postselect, counts, threads):
        result = sampler.sample(shots, postselect=postselect, return_fired=True, counts=counts, threads=threads,
                                return_coins=True)
        det, obs, fired, coins = result[:4]
        status = self._status(det, obs, fired, coins)
        return (det, obs, status) + tuple(result[4:])

    def _status(self, det, obs, fired, coins=None) -> MagicStatus:
        from ._magic_sample import fired_hypothesis
        return self._status_of(det, obs, fired_hypothesis(self.operator_model.model, fired), fired, coins)

    def _status_of(self, det, obs, faults, fired=None, coins=None) -> MagicStatus:
        """The status of shots whose fired faults are the `Hypothesis` `faults` (for tests and for shots from elsewhere)."""
        rotating = _shot_any(faults, self._rotates)
        base = self._exact.correct(det, faults)
        if base.outside.any():
            raise AssertionError("a sampled shot is outside the law of its own faults")
        open_ = [None] * len(det)
        cache = self._open_cache
        det_i = np.asarray(det, dtype=np.int64)
        for shot in np.flatnonzero(base.rank > 0).tolist():
            data = self.data()
            s = [int(v) for v in det_i[shot]]
            open_[shot] = _cached(cache, (_key_of(faults, shot), det_i[shot].tobytes()), lambda: given(
                data, law(data, composite(data, _rows_of(faults, shot))), s).basis)
        return MagicStatus(det, obs, fired, faults, base.rank.copy(), open_, rotating, coins)

    # ------------------------------------------------------------------ scores
    def _flip_scores(self, status: MagicStatus, flips) -> np.ndarray:
        """Pr(observables = flips | detectors, fired faults) per shot: q**-rank on the support, else 0."""
        d = self.dimension
        flips = np.asarray(flips, dtype=np.int64) % d
        obs = np.asarray(status.observables, dtype=np.int64) % d
        if flips.shape != obs.shape:
            raise ValueError(f"flips have shape {flips.shape}, the status {obs.shape}")
        out = (flips == obs).all(axis=1).astype(np.float64)
        for shot in np.flatnonzero(status.rank > 0).tolist():
            diff = {k: int(y) for k, y in enumerate(((flips[shot] - obs[shot]) % d).tolist()) if y}
            for row in status.open[shot]:
                p = min(row)
                if p in diff:
                    _add(diff, row, -diff[p], d)
            out[shot] = 0.0 if diff else float(d) ** -int(status.rank[shot])
        return out

    def score(self, status: MagicStatus, flips=None, *, hypothesis=None, lines=None, correction=None,
              first_order=None) -> np.ndarray:
        """
        Pr(observables = prediction | detectors, fired faults, correction) per shot.

        Give the decoder's predictions as `flips`, or its faults: `hypothesis` (a `Hypothesis` on
        the rows of the operator model) or `lines` (the (shot_ptr, line, power) of a decoder
        compiled on `lines`). `correction` ("frame", alias "none", "r2b" or "optimal", default
        "frame") applies to a hypothesis only. With "frame", `first_order` is the reference
        prediction of `ExactCorrector` (the decoder's own).

        Returns:
            np.ndarray: float64 per shot, 0 or q**-k.
        """
        if flips is not None:
            if hypothesis is not None or lines is not None or correction is not None:
                raise ValueError("give flips, or a hypothesis (or lines) with a correction, not both")
            return self._flip_scores(status, flips)
        if lines is not None:
            if hypothesis is not None:
                raise ValueError("give hypothesis or lines, not both")
            hypothesis = self.read_lines(*lines)
        if hypothesis is None:
            raise ValueError("score needs flips, a hypothesis or lines")
        rule = _rule(correction)
        det = status.detectors
        d = self.dimension
        no = self.num_observables
        shots = len(det)
        counts = _zero_counters()
        counts["lines_shots"] = shots
        base = self._exact.correct(det, hypothesis, first_order if rule == "frame" else None)
        counts["lines_outside"] = int(base.outside.sum())
        unread = _Unread(hypothesis, self.num_detectors, no)
        counts["lines_approximate"] = len(unread.shots)
        hyp_rot = _shot_any(hypothesis, self._rotates) & ~_keeps_decoder(hypothesis, base.outside)
        if rule == "frame":
            out = self._flip_scores(status, base.predictions)
            counts["lines_coin_after"] = int((status.rank > 0).sum())
            self._add_counts(counts)
            return out
        # r2b and optimal: a shot whose hypothesis rotates nothing is scored on its frame, the
        # hypothesis' flips (with no Clifford and no late rotation the correction is a frame).
        flips = base.predictions.copy()
        slow = np.flatnonzero(hyp_rot).tolist()
        if rule == "r2b":
            ok, reason = self.r2b_available
            if not ok:
                raise ValueError(f"the r2b correction is not available on this circuit: {reason}. Use "
                                 "correction='optimal' or 'frame'")
        out = self._flip_scores(status, flips)
        coin_after = status.rank > 0
        if slow:
            data = self.data()
            late = set(self.late_axes)
            cache = self._score_cache
            det_i = np.asarray(det, dtype=np.int64) % d

            def one(shot):
                """(pass, applied, withheld, lossy, coin after) of one shot."""
                s = [int(v) for v in det_i[shot]]
                u_det, u_obs = unread.of(shot)
                read = [(v - u) % d for v, u in zip(s, u_det)]
                hyp = composite(data, _rows_of(hypothesis, shot))
                true = composite(data, _rows_of(status.faults, shot))
                if rule == "r2b":
                    corr = r2b(data, hyp, read, late)
                    T = dict(true.T)
                    if corr.applied:
                        for g_, t in corr.late.items():
                            _add(T, {g_: t}, 1, d)
                    g = given(data, law(data, Composite(true.F, T, true.chi)), s)
                    predicted = [(p + u) % d for p, u in zip(corr.prediction, u_obs)]
                    return passes(data, g, predicted), corr.applied, corr.withheld, False, g.rank > 0
                corr = optimal(data, hyp, read)
                g = given(data, law(data, true, corr.K), s)
                return passes(data, g, u_obs), False, False, any(corr.lossy), g.rank > 0

            for shot in slow:
                key = (rule, _key_of(hypothesis, shot), _key_of(status.faults, shot), det_i[shot].tobytes(), *map(tuple, unread.of(shot)))
                value, applied, withheld, lossy, open_after = _cached(cache, key, lambda: one(shot))
                out[shot] = value
                counts["lines_applied"] += applied
                counts["lines_withheld"] += withheld
                counts["lines_lossy"] += lossy
                coin_after[shot] = open_after
        counts["lines_coin_after"] = int(coin_after.sum())
        self._add_counts(counts)
        return out

    def correction(self, status: MagicStatus, *, hypothesis=None, lines=None, correction="r2b") -> CliffordCorrection:
        """The correction of each shot for a physical implementation (xtim's `XdemSampler.correction`)."""
        if lines is not None:
            hypothesis = self.read_lines(*lines)
        rule = _rule(correction)
        if rule == "frame":
            raise ValueError("correction() exports 'r2b' or 'optimal'; the frame rule is ExactCorrector.correct")
        corrector = self._correctors.get(rule)
        if corrector is None:
            corrector = self._correctors[rule] = CliffordCorrector(self.operator_model, rule, self._exact.lines)
        return corrector.correct(status.detectors, hypothesis)

    def _add_counts(self, counts: dict) -> None:
        with self._lock:
            for k, v in counts.items():
                self._counters[k] += int(v)

    # ------------------------------------------------------------------ infidelity
    def infidelity(self, shots: int, decoder=None, *, seed=None, threads=None, batch: int = 100_000,
                   postselect=None, lines: bool = False, correction=None) -> InfidelityResult:
        """
        1 - the mean pass of a decoder over `shots` attempted shots (xtim's `infidelity`).

        The shots are those of `compile_loop(model, seed).sample(shots)`, in order, whatever
        `batch` is. The decoder takes the detectors (shots, num_detectors) and returns its
        predictions (shots, num_observables), or with `lines=True` its faults: a `Hypothesis`, the
        tuple (shot_ptr, line, power) of lines of `self.lines`, or (predictions, shot_ptr, line,
        power) as shepherd's `decode_shots_with_lines` returns it. A trailing bool array of
        length shots is read as give-up flags; a give-up shot is scored with what the decoder
        returned and counted in `giveup_fraction`. decoder=None is the zero decoder (predictions
        0, or the empty hypothesis).

        Returns:
            InfidelityResult: The estimate.
        """
        shots = operator.index(shots)
        batch = max(1, operator.index(batch))
        stream = _loop_sampler(self.operator_model, seed, self._dtype)
        total = 0.0
        total_sq = 0.0
        accepted = 0
        giveups = 0
        before = self.counters()
        done = 0
        while done < shots:
            n = min(batch, shots - done)
            result = self._sample_from(stream, n, postselect, False, threads)
            det, obs, status = result[:3]
            done += n
            if len(det) == 0:
                continue
            giveup = None
            if decoder is None:
                if lines:
                    from .magic import Hypothesis
                    hyp = Hypothesis(np.zeros(len(det) + 1, dtype=np.int64), np.zeros(0, dtype=np.int64),
                                     np.zeros(0, dtype=np.int64))
                    passes_ = self.score(status, hypothesis=hyp, correction=correction)
                else:
                    passes_ = self.score(status, np.zeros((len(det), self.num_observables), dtype=np.int64))
            else:
                out = _call_decoder(decoder, det, lines)
                if isinstance(out, tuple) and len(out) and _is_giveup(out[-1], len(det)):
                    giveup = np.asarray(out[-1], dtype=bool)
                    out = out[:-1] if len(out) > 2 else out[0]
                if lines:
                    hyp = _as_hypothesis(self, out)
                    passes_ = self.score(status, hypothesis=hyp, correction=correction)
                else:
                    if correction is not None:
                        raise ValueError("correction applies to a decoder that names its faults (lines=True)")
                    passes_ = self.score(status, np.asarray(out))
            total += float(passes_.sum())
            total_sq += float((passes_ ** 2).sum())
            accepted += len(passes_)
            if giveup is not None:
                giveups += int(giveup.sum())
        after = self.counters()
        counters = {k: after[k] - before.get(k, 0) for k in _zero_counters()}
        counters.update(stream.counters())
        if accepted == 0:
            nan = float("nan")
            return InfidelityResult(nan, nan, 0, shots, nan, counters)
        mean = total / accepted
        var = max(total_sq / accepted - mean * mean, 0.0)
        return InfidelityResult(1.0 - mean, math.sqrt(var / accepted), accepted, shots, giveups / accepted, counters)


def _zero_counters() -> dict:
    return {"lines_shots": 0, "lines_applied": 0, "lines_withheld": 0, "lines_coin_after": 0, "lines_lossy": 0,
            "lines_outside": 0, "lines_approximate": 0}


def _is_giveup(x, shots: int) -> bool:
    a = np.asarray(x) if not isinstance(x, tuple) else None
    return a is not None and a.dtype == np.bool_ and a.shape == (shots,)


def _call_decoder(decoder, det, lines: bool):
    if callable(decoder):
        return decoder(det)
    if lines and hasattr(decoder, "decode_shots_with_lines"):
        return decoder.decode_shots_with_lines(det)
    if not lines and hasattr(decoder, "decode_shots"):
        return decoder.decode_shots(det)
    raise TypeError("the decoder must be callable, or have decode_shots (or decode_shots_with_lines with lines=True)")


def _as_hypothesis(loop: MagicLoop, out):
    from .magic import Hypothesis
    if isinstance(out, Hypothesis):
        return out
    if isinstance(out, tuple) and len(out) == 4:
        out = out[1:]
    if isinstance(out, tuple) and len(out) == 3:
        return loop.read_lines(*out)
    raise TypeError("with lines=True the decoder returns a Hypothesis, (shot_ptr, line, power) or "
                    "(predictions, shot_ptr, line, power)")


def _loop_sampler(op: MagicOperatorModel, seed, dtype):
    """A `MagicSampler` of the operator model whose rows with an X part fire even when they change no outcome."""
    from .magic import MagicSampler
    keep = np.diff(op.chi_ptr) > 0

    class _Sampler(MagicSampler):
        @staticmethod
        def _keep_rows(model):
            return keep

    return _Sampler(op.model, seed, dtype)


def compile_loop(source, seed=None, dtype=np.int64) -> MagicLoop:
    """
    The decoder in the loop of a noisy Clifford+T circuit (xtim's `XdemSampler`), see `MagicLoop`.

    Args:
        source (Circuit or MagicOperatorModel): The noisy circuit, or its operator model.
        seed: Seed of the sampling stream.
        dtype: Integer dtype of the sampled arrays.

    Returns:
        MagicLoop: The loop.
    """
    return MagicLoop(source, seed, dtype)


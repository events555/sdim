"""
Decision records of noisy Clifford+T circuits at odd prime q: their joint law with the detectors and
observables, and an exact sampler (section 24 of `sdim/tableau/MAGIC.md`).

A decision is a linear combination of measurement records, like a detector, that may be random
without noise. xtim writes it `DECISION(k) rec[-j]` and returns its bit per shot next to the
detectors and observables. sdim takes the decisions as expressions over the records, and returns
their raw values in Z_q: the values the records combine to, not shifts from a reference shot.

What is accepted. The circuit must be accepted by `sdim.magic` (the T gates commute and every
detector and observable is deterministic without noise). Each decision must pass condition (D1)
of section 7 of the note. Its noiseless value is then a uniform coin on a coset over F_q (or a
constant), and with noise the joint law of the detectors, observables and decisions is uniform on
a coset for every fault set (Theorem 24.1). A decision that fails (D1) reads a T-rotated axis with
a law that is not uniform: its Born probabilities are exponential sums of a cubic phase, which
have no closed form over F_q at q >= 3, and it is refused by name (`BORN_DECISION`).

How it works. The decisions are appended to a copy of the circuit as extra observables, and the
sweep of `sdim.magic` gives their rows img, zeta and c with no determinism test on them. The coin
row of decision k over the gauge columns is

    zeta'_k = zeta_k - lam sum_g sigma_g s_gk b_g kappa_g,   s_gk = -img_gk,

and its reference value is r_k = c_k - lam sum_g sigma_g s_gk b_g**2 / 2 at q >= 5 (section 24.3
gives q = 3). A shot draws the gauge coins u and adds zeta'_k . u to the decisions next to the
terms of equation (15.3) of the note, with the coins shared, so the joint law is exact.

Cost. One sweep of `sdim.magic` with the decisions as extra targets, then sums over the runs with
a net sign that each decision sees, as in the determinism test. A shot costs what a shot of
`MagicSampler` costs, plus the entries of the coin rows zeta' of the decisions. Nothing depends on
q: every value is a residue below q < 2**31, every product of two residues is reduced at once, and
no table is indexed by a residue.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from . import _magic_qubit
from ._lazy_jit import _kernel
from .circuit import Circuit
from .dem import (DetectorErrorModel, ErrorMechanism, _gc_paused, _hypothesis_terms, _sample_dtype)
from .magic import (CosetLaw, MagicCircuitError, MagicSampler, _add_row, _analyze, _build_model, _chain_lists,
                    _chain_rows, _chains_of, _expand, _law_chain, _determinism, _net_run_kappas, _restarts, _row_reduce, _run_table, _target_name,
                    _terms, _true_kappa)

__all__ = ["DecisionModel", "DecisionSampler", "compile_decision_sampler", "decision_model"]

_REC = re.compile(r"\brec\s*\[\s*([+-]?)\s*(\d+)\s*\]")
_NUM = re.compile(r"^\s*([+-]?\s*\d+)\s*(?:\*\s*)?$")


def _num_records(circuit: Circuit) -> int:
    return sum(1 for op in circuit.operations if op.name in ("M", "M_X"))


def _absolute(expr: str, available: int, label: str) -> str:
    """The expression with every rec[k] made absolute, rec[-k] counting back from `available` records."""
    def repl(m):
        k = int(m.group(1) + m.group(2))
        if not -available <= k < available:
            raise ValueError(f"{label} refers to rec[{k}] with {available} records before it")
        return f"rec[{k + available if k < 0 else k}]"
    return _REC.sub(repl, expr)


def _decision_expressions(circuit: Circuit, decisions) -> tuple:
    """
    The decisions as absolute record expressions, and the circuit without `DECISION` instructions.

    `decisions` is a sequence of record indices (negative ones count back from the end of the
    circuit) or of expressions such as "rec[3]" or "rec[-1] + 2*rec[-2]" (rec[-k] counting back
    from the end). `DECISION` instructions in the circuit come first, ordered by their index k
    (params "index" and "rec", as `add_gate("DECISION", index=k, rec=-1)` gives them), with a
    negative rec counted back from their own place. A record that does not exist before the
    instruction and an index declared twice are refused with a ValueError.
    """
    total = _num_records(circuit)
    exprs = []
    plain = circuit
    if any(op.name == "DECISION" for op in circuit.operations):
        plain = Circuit(circuit.num_qudits, circuit.dimension)
        seen = 0
        indexed = {}
        for op in circuit.operations:
            if op.name == "DECISION":
                params = op.params or {}
                k = params.get("index", len(indexed))
                if "rec" in params:
                    rec = params["rec"]
                    expr = rec if isinstance(rec, str) else f"rec[{int(rec)}]"
                elif "expr" in params:
                    expr = params["expr"]
                else:
                    raise ValueError(f"DECISION {k} names no record: give rec= (or expr=)")
                if k in indexed:
                    raise ValueError(f"DECISION index {k} is declared twice")
                indexed[k] = _absolute(str(expr), seen, f"DECISION {k}")
                continue
            if op.name in ("M", "M_X"):
                seen += 1
            plain.operations.append(op)
        exprs.extend(indexed[k] for k in sorted(indexed))
    for i, item in enumerate(() if decisions is None else decisions):
        if isinstance(item, str):
            exprs.append(_absolute(item, total, f"decision {len(exprs)}"))
            continue
        try:
            k = operator.index(item)
        except TypeError:
            raise TypeError(f"decision {i} is {item!r}: give a record index or an expression such as 'rec[-1]'") \
                from None
        if not -total <= k < total:
            raise ValueError(f"decision {i} names record {k}, but the circuit has {total} records")
        exprs.append(f"rec[{k + total if k < 0 else k}]")
    return plain, exprs


def _with_targets(circuit: Circuit, exprs: list) -> Circuit:
    """A copy of the circuit with one LOGICAL_OBSERVABLE per decision expression at its end."""
    copy = Circuit(circuit.num_qudits, circuit.dimension)
    copy.operations.extend(circuit.operations)
    total = _num_records(circuit)
    for e in exprs:
        # sdim reads rec[k] >= 0 as absolute, so the absolute form needs no change at the end.
        _absolute(e, total, "decision")
        copy.add_gate("LOGICAL_OBSERVABLE", expr=e)
    return copy


class _Restart(NamedTuple):
    column: int
    kappa: dict


def _restart_rows(an) -> list:
    """
    The restarts of the gauge coordinates of section 15.4 that `sdim.magic._build_chains` chose.

    Returns one (private column k(h), kappa_h) per restarted run, h the first axis of the run, in
    chain order within each chain. The choice is recomputed with the same function and the same
    inputs, so it is the one behind the rows kappa' of the chain form.
    """
    d = int(an.dimension)
    ch = _chains_of(an)
    n = len(an.axis_sign)
    kap_ptr, kap_col, kap_val = an.kappa_ptr, an.kappa_column, an.kappa_value
    kap_len = np.diff(kap_ptr)
    n_cols = an.num_gauge_columns
    holders = np.bincount(kap_col, minlength=max(n_cols, 1))
    private = np.full(n, -1, dtype=np.int64)
    first_private = np.flatnonzero(holders[kap_col] == 1)
    if len(first_private):
        owner = np.repeat(np.arange(n, dtype=np.int64), kap_len)[first_private]
        keep = np.r_[True, owner[1:] != owner[:-1]]
        private[owner[keep]] = kap_col[first_private[keep]]
    kp_l, kc_l, kv_l = kap_ptr.tolist(), kap_col.tolist(), kap_val.tolist()
    private_l, ch_end_l = private.tolist(), ch.ch_end.tolist()
    run_start_l, run_live_l, order_l = ch.run_start.tolist(), ch.run_live.tolist(), ch.order.tolist()

    def add_chain_row(acc, g):
        for e in range(kp_l[g], kp_l[g + 1]):
            k = kc_l[e]
            y = (acc.get(k, 0) + kv_l[e]) % d
            if y:
                acc[k] = y
            else:
                acc.pop(k, None)

    out = []
    r = 0
    while r < len(run_start_l):
        end = ch_end_l[run_start_l[r]]
        stop = r
        while stop < len(run_start_l) and run_start_l[stop] < end:
            stop += 1
        firsts = [order_l[run_start_l[q]] for q in range(r, stop)]
        restart = _restarts(firsts, private_l, add_chain_row, run_live_l[r:stop])
        for q, g in enumerate(firsts):
            if restart[q]:
                out.append(_Restart(private_l[g], _true_kappa(an, g)))
        r = stop
    return out


def _to_chain_coordinates(rows: list, restarts: list, d: int) -> list:
    """
    The rows zeta' in the gauge coordinates of section 15.4: w with w . u' = zeta' . u for every u.

    u' = L u with u'_k(h) = kappa_h . u at each restart h and u'_k = u_k elsewhere, so w solves
    L^T w = zeta'. The private column k(h) of a restart lies in kappa_h and in kappa of the
    restarts after h on its chain only, so the restarts are solved last to first:
    w_k(h) = (zeta'_k(h) - sum over later h2 of w_k(h2) kappa_h2[k(h)]) / kappa_h[k(h)], and then
    w_c = zeta'_c - sum_h w_k(h) kappa_h[c] on the other columns.
    """
    if not restarts:
        return [dict(r) for r in rows]
    private = {rs.column for rs in restarts}
    out = []
    for row in rows:
        if not any(c in private for c in row):
            out.append(dict(row))
            continue
        residual = dict(row)
        w = {}
        for rs in reversed(restarts):
            y = residual.get(rs.column, 0)
            if not y:
                continue
            coef = y * pow(rs.kappa[rs.column], -1, d) % d
            w[rs.column] = coef
            _add_row(residual, rs.kappa, -coef, d)
        for c, y in residual.items():
            if c in private:
                raise RuntimeError("the change to the gauge coordinates of the chain form is not triangular")
            w[c] = y
        out.append({c: y for c, y in w.items() if y})
    return out


class DecisionModel:
    """
    The joint model of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Made by `decision_model`. Targets are numbered as in `sdim.magic`: the detectors, then the
    observables, then the decisions (target `num_detectors + num_observables + k` is decision k).
    Detector and observable values are shifts from their noiseless values, as sdim reports them.
    Decision values are raw: the value of the decision's record expression mod q.

    Attributes:
        dimension (int): The qudit dimension q, an odd prime.
        num_detectors (int), num_observables (int), num_decisions (int): The numbers of targets.
        model (sdim.magic.MagicModel): The model of the circuit with the decisions as extra
            observables. Its `law` ignores the gauge rows of the decisions: use `law` here.
        classes (list[str]): Per decision, "deterministic" (zeta'_k = 0: a constant without
            noise) or "coin" (a uniform coin without noise, possibly tied to other decisions).
        reference (np.ndarray): r_k, a point of the noiseless law of the decisions (equal to
            the decision when it is deterministic).
        coin_rows (list[dict]): zeta'_k, the coin row of each decision over the gauge columns
            of `model.analysis`.
    """

    def __init__(self, model, n_det: int, n_obs: int, n_dec: int, coin_rows: list, chain_rows: list,
                 reference: np.ndarray, expressions: list):
        self.model = model
        self.dimension = int(model.dimension)
        self.num_detectors = n_det
        self.num_observables = n_obs
        self.num_decisions = n_dec
        self.coin_rows = coin_rows
        self._chain_coin_rows = chain_rows
        self.reference = reference
        self.expressions = list(expressions)
        self.classes = ["coin" if row else "deterministic" for row in coin_rows]
        self.port_rows = []
        self._frame_checks = []

    @property
    def num_targets(self) -> int:
        """Detectors, observables and decisions together."""
        return self.num_detectors + self.num_observables + self.num_decisions

    def target_name(self, j: int) -> str:
        """`D<j>`, `L<k>` or `C<k>` (decision k)."""
        n_real = self.num_detectors + self.num_observables
        return _target_name(j, self.num_detectors) if j < n_real else f"C{j - n_real}"

    def law(self, faults=(), frame=None) -> CosetLaw:
        """
        The exact joint law of the detectors, observables and decisions when these faults fire.

        Theorem 24.1 of `MAGIC.md`: uniform on offset + coins, with the offset of (6.1) plus the
        references of the decisions, and one coin row per gauge column k: the row of (6.2) plus
        zeta'_k on the decisions. Computed in chain form (section 15.3), with the coin rows of
        the decisions in the coordinates of section 15.4.

        Args:
            faults: Pairs (mechanism, coefficients) of `self.model`, as `MagicModel.fault` takes
                them. Empty for the noiseless law.

            frame (optional): For a model with ports (a carried state, section 24.8), the Pauli
                on the input port: the X powers of all port qudits, then their Z powers.

        Returns:
            CosetLaw: Over all targets. Detector and observable entries are shifts, decision
                entries raw values.
        """
        F, chain = self.model._totals_chain(faults)
        if frame is not None:
            frame = [operator.index(v) for v in frame]
            if len(frame) != len(self.port_rows):
                raise ValueError(f"the frame has {len(frame)} entries, but the model has {len(self.port_rows)} port "
                                 "coordinates")
            self._check_frame(np.array([[v % self.dimension for v in frame]], dtype=np.int64))
            for v, (f, ch) in zip(frame, self.port_rows):
                _add_row(F, f, v, self.dimension)
                _add_row(chain, ch, v, self.dimension)
        return self._law(F, chain)

    def _check_frame(self, frames: np.ndarray) -> None:
        """
        Refuses frames, one per row as residues mod q, that do not commute with the axis of two gates
        that are merged across the port (section 24.8).
        """
        d = self.dimension
        for row, gates, names, port in self._frame_checks:
            total = np.zeros(len(frames), dtype=np.int64)
            for c in np.flatnonzero(row).tolist():
                total = (total + frames[:, c] * row[c]) % d
            if total.any():
                raise MagicCircuitError(
                    "FAULT_BETWEEN_MERGED_GATES",
                    f"this model needs {names[0]} at instruction {gates[0]} and {names[1]} at instruction {gates[1]}, on "
                    "the two sides of the input port, merged, and this input frame does not commute with their axis. "
                    "Frames that commute with it are served.", gates=gates,
                    noise_gates=(port,))

    def _law(self, F: dict, chain: dict) -> CosetLaw:
        if self.dimension == 2:
            return self._law_qubit(F, chain)
        law = self._law_formula(F, chain)
        if self.dimension == 3 and self.num_decisions and chain:
            law = self._exact_at_q3(law, F, chain)
        return law

    def _phase_tables(self) -> tuple:
        """Per target, the axes it does not commute with and img; and the noiseless raw references."""
        found = self.__dict__.get("_phases")
        if found is None:
            an = self.model.analysis
            per = {}
            ip, it, iv = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
            for g in range(len(an.axis_sign)):
                for e in range(ip[g], ip[g + 1]):
                    per.setdefault(it[e], []).append((g, iv[e]))
            n_real = self.num_detectors + self.num_observables
            ref = [int(an.reference[t]) for t in range(n_real)] + [0] * self.num_decisions
            found = self.__dict__["_phases"] = (per, ref)
        return found

    def _exact_at_q3(self, law: CosetLaw, F: dict, chain: dict) -> CosetLaw:
        """
        The offset of the law at q = 3 solved from the exact phase of (24.9) (section 24.3).

        The law is uniform on a coset, so its offset is fixed by J . x = phi(J) on a basis of the
        annihilator of the coin space. In reduced form that basis is J = e_j - sum_p v_p[j] e_p over
        the coordinates j that are not pivots. For a detector or observable j every pivot p with
        v_p[j] != 0 is a detector or observable too, and section 8 already gives its offset. For a
        decision j we compute phi(J) = J . F + c_J - (lam/2) sum_g w_g s_g (b_g + T_g)^2 plus the
        ninth-root part -2 sum_g w_g h_g^3 / 3 (h_g = 2 s_g mod 3), whose sum is a multiple of 3 on
        the support, and move the offset on j by the difference. w_g is the weight of the axis
        (Proposition 16.1): +-1 for `T`, +-2 in `CS` and `CCZ`.
        """
        an = self.model.analysis
        d = 3
        lam = int(an.lam)
        n_real = self.num_detectors + self.num_observables
        per, ref = self._phase_tables()
        T = _expand(an, chain)
        pivots = {min(row): row for row in law.basis}
        offset = dict(law.offset)
        weight = an.axis_sign
        b = an.axis_phase
        c = an.target_phase
        for j in range(n_real, n_real + self.num_decisions):
            if j in pivots:
                continue
            J = {j: 1}
            for p, row in pivots.items():
                if row.get(j):
                    J[p] = (-row[j]) % d
            s: dict = {}
            phase = 0
            seen_x = 0
            for t, a in J.items():
                phase += a * (F.get(t, 0) + int(c[t]))
                seen_x += a * ((offset.get(t, 0) + ref[t]) % d)
                for g, v in per.get(t, ()):
                    s[g] = (s.get(g, 0) - a * v) % d
            ninth = 0
            for g, sg in s.items():
                if not sg:
                    continue
                w = int(weight[g])
                mu = (int(b[g]) + T.get(g, 0)) % d
                phase -= w * sg * mu * mu * lam * 2          # (lam / 2) = lam * 2 mod 3
                h = 2 * sg % 3
                ninth -= 2 * w * h ** 3
            ninth %= 9
            if ninth % 3:
                raise RuntimeError("a deterministic combination has a ninth-root phase that is not a cube root of unity")
            phase = (phase + ninth // 3) % d
            miss = (phase - seen_x) % d
            if miss:
                offset[j] = (offset.get(j, 0) + miss) % d
                if not offset[j]:
                    del offset[j]
        return CosetLaw(dict(sorted(offset.items())), law.basis)

    def _law_qubit(self, F: dict, chain: dict) -> CosetLaw:
        """At q = 2: the law of section 19 on every target, with the decisions' references and coins added."""
        an = self.model.analysis
        base = _law_chain(an, F, chain)
        n_real = self.num_detectors + self.num_observables
        offset = dict(base.offset)
        for k, r in enumerate(self.reference.tolist()):
            _add_row(offset, {n_real + k: r}, 1, 2)
        coins: dict = {}
        for k, row in enumerate(self.coin_rows):
            for c in row:
                _add_row(coins.setdefault(c, {}), {n_real + k: 1}, 1, 2)
        basis = _row_reduce(list(base.basis) + list(coins.values()), 2)
        for row in basis:
            pivot = min(row)
            if pivot in offset:
                _add_row(offset, row, -offset[pivot], 2)
        return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])

    def _law_formula(self, F: dict, chain: dict) -> CosetLaw:
        an = self.model.analysis
        d = self.dimension
        lam = int(an.lam)
        inv2 = (d + 1) // 2
        n_real = self.num_detectors + self.num_observables
        runs = _run_table(an)
        offset = dict(F)
        for k, r in enumerate(self.reference.tolist()):
            _add_row(offset, {n_real + k: r}, 1, d)
        coins: dict = {}
        for r, w, a in _terms(an, [chain])[0]:
            phase, img, kap = runs[r]
            scale = lam * w % d * a % d
            _add_row(offset, img, scale * ((a * inv2 + phase) % d), d)
            for k, y in kap.items():
                _add_row(coins.setdefault(k, {}), img, scale * y, d)
        for i, row in enumerate(self._chain_coin_rows):
            for k, y in row.items():
                _add_row(coins.setdefault(k, {}), {n_real + i: y}, 1, d)
        basis = _row_reduce(coins.values(), d)
        for row in basis:
            pivot = min(row)
            if pivot in offset:
                _add_row(offset, row, -offset[pivot], d)
        return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])

    def compile_sampler(self, seed=None, dtype=np.int64) -> "DecisionSampler":
        """An exact sampler of this model, see `DecisionSampler`."""
        return DecisionSampler(self, seed=seed, dtype=dtype)


def _decision_rows(an, n_real: int, n_dec: int) -> tuple:
    """
    The coin rows zeta', the (D1) test and the references of the decisions (section 24.2 and 24.3).

    The sums over the axes run over the runs with a net sign that each decision sees, with the
    gauge rows kappa_g of `sdim.magic._net_run_kappas`, as in the determinism test.

    Returns:
        tuple: (coin_rows, born, reference): zeta'_k as dicts, the decisions that fail (D1), and
            r_k (q >= 5) or None (q = 3, where `_reference_q3` computes it).
    """
    d = int(an.dimension)
    lam = int(an.lam)
    inv2 = (d + 1) // 2
    ch = _chains_of(an)
    net_kappa = _net_run_kappas(d, ch, an.kappa_ptr, an.kappa_column, an.kappa_value, max(an.num_gauge_columns, 1))
    kp, kc, kv = (x.tolist() for x in net_kappa)
    run_w = ((ch.sign_prefix[ch.run_end] - ch.sign_prefix[ch.run_start]) % d).tolist()
    ip, it, iv = ch.img_ptr.tolist(), ch.img_tgt.tolist(), ch.img_val.tolist()
    phases = ch.run_phase.tolist()
    coin = [an.zeta(n_real + k) for k in range(n_dec)]
    quad = [{} for _ in range(n_dec)]
    ref = [int(an.target_phase[n_real + k]) % d for k in range(n_dec)]
    for n, r in enumerate(ch.net_runs.tolist()):
        kap = dict(zip(kc[kp[n]:kp[n + 1]], kv[kp[n]:kp[n + 1]]))
        w = run_w[r]
        b = phases[r]
        for e in range(ip[r], ip[r + 1]):
            j = it[e]
            if j < n_real:
                continue
            k = j - n_real
            s = (d - iv[e]) % d
            ws = w * s % d
            _add_row(coin[k], kap, -(lam * ws % d * b % d), d)
            ref[k] = (ref[k] - lam * ws % d * (b * b % d) % d * inv2) % d
            items = list(kap.items())
            for x, (c1, y1) in enumerate(items):
                for c2, y2 in items[x:]:
                    key = (c1, c2)
                    v = (quad[k].get(key, 0) + ws * (y1 * y2 % d)) % d
                    if v:
                        quad[k][key] = v
                    else:
                        quad[k].pop(key, None)
    born = [k for k in range(n_dec) if quad[k]]
    return coin, born, (np.array(ref, dtype=np.int64) if d > 3 else None)


def _reference_q3(an, n_real: int, coin: list) -> np.ndarray:
    """
    The references of the decisions at q = 3 (section 24.3): a point r with J . r = r_J for every
    combination J of decisions that is deterministic without noise (zeta'_J = 0), r_J the value
    of section 7 of the note on the target O^J, whose sum mod 9 is a multiple of 3.
    """
    d = 3
    n_dec = len(coin)
    # The combinations with zeta'_J = 0: the kernel of the map J -> sum J_k zeta'_k, tracked by
    # eliminating the rows (zeta'_k | e_k). The decisions are numbered from the last one, so that
    # each kernel vector has its pivot on its last decision: a decision's reference then depends
    # on the decisions before it only (the prefix contract of section 24.5).
    width = max([max(r) + 1 for r in coin if r] + [0])
    rows = [{**coin[k], width + (n_dec - 1 - k): 1} for k in range(n_dec)]
    reduced = _row_reduce(rows, d)
    kernel = [{n_dec - 1 - (t - width): y for t, y in row.items()} for row in reduced if min(row) >= width]
    # Per axis entries on the decisions: s and the per-axis terms of section 7 at q = 3.
    sig = an.axis_sign.tolist()
    b = (np.asarray(an.axis_phase) % 3).tolist()
    entries = [[] for _ in range(n_dec)]
    ip, it, iv = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
    for g in range(len(sig)):
        for e in range(ip[g], ip[g + 1]):
            if it[e] >= n_real:
                entries[it[e] - n_real].append((g, iv[e]))
    c = [int(an.target_phase[n_real + k]) % 3 for k in range(n_dec)]
    conditions = []
    for J in kernel:
        s_tot: dict = {}
        cj = 0
        for k, a in J.items():
            cj += a * c[k]
            for g, v in entries[k]:
                s_tot[g] = (s_tot.get(g, 0) - a * v) % 3
        plain = sum(sig[g] * s * (1 + b[g] * b[g]) for g, s in s_tot.items() if s)
        ninth = sum(sig[g] * (s ** 3 % 9) for g, s in s_tot.items() if s) % 9
        if ninth % 3:
            raise RuntimeError("a deterministic combination of decisions has a ninth-root phase that is not a cube "
                               "root of unity")
        conditions.append((J, (cj - plain - ninth // 3) % 3))
    # Solve J . r = r_J on the kernel basis, each J for its pivot, its last decision, in order.
    ref = np.zeros(n_dec, dtype=np.int64)
    for J, value in sorted(conditions, key=lambda item: max(item[0])):
        pivot = max(J)
        rest = sum(y * int(ref[k]) for k, y in J.items() if k != pivot)
        ref[pivot] = (value - rest) * pow(J[pivot], -1, 3) % 3
    return ref


def decision_model(circuit: Circuit, decisions=None, *, merge: bool = True, compress: bool = True) -> DecisionModel:
    """
    Builds the joint model of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Args:
        circuit (Circuit): The circuit, at an odd prime dimension. `DECISION` instructions in it
            (with expr=) are decisions, in circuit order.
        decisions (optional): More decisions, after those of the circuit: record indices
            (negative ones count back from the end) or record expressions such as "rec[-1]" or
            "rec[2] + 2*rec[5]".
        merge (bool): As for `sdim.magic.model`. Defaults to True.
        compress (bool): Restrict the gauge rows to a column basis (section 5.5 of `MAGIC.md`).
            The law is the same either way. With False every gauge event is a column, which a
            sampler of a noiseless circuit needs for the prefix contract of section 24.5.

    Returns:
        DecisionModel: The model.

    Raises:
        MagicCircuitError: The refusals of `sdim.magic.model`, and `BORN_DECISION` for a
            decision that fails (D1): its noiseless law is not uniform on a coset and has no
            closed form over F_q (section 24.4 of `MAGIC.md`). The message names the decisions.
        ValueError: If a decision expression refers to a record that does not exist.
    """
    with _gc_paused():
        return _decision_model(circuit, decisions, merge, (), compress)


def _decision_model(circuit: Circuit, decisions, merge: bool, ports: tuple = (), compress: bool = True) -> DecisionModel:
    """
    `decision_model`, with the `N1` gates `ports` as input ports for a frame (section 24.8).

    Gates merge across a port only where the axes need it, since each such merge refuses frames.
    Two gates that stay apart keep an axis, and a random decision can then read it where the circuit
    without ports has no axis. So a refused decision is tried again with the gates merged whose axes
    it reads, and at last with every gate.
    """
    # Read once: an iterator would be empty at the second try.
    decisions = None if decisions is None else tuple(decisions)
    refused, across = None, frozenset()
    everything = frozenset(range(len(circuit.operations))) if ports else across
    for attempt in range(5):
        try:
            return _build_decision_model(circuit, decisions, merge, ports, compress, across)
        except MagicCircuitError as error:
            if refused is None:
                if not ports or error.code not in ("QUBIT_ROTATED_DECISION", "BORN_DECISION"):
                    raise
                refused = error
            if across == everything:
                break
            more = across.union(error.gates)
            across = everything if more == across or attempt == 3 else more
    raise refused


def _build_decision_model(circuit, decisions, merge, ports, compress, across) -> DecisionModel:
    if not isinstance(circuit, Circuit):
        raise TypeError(f"decision_model takes an sdim Circuit, not {type(circuit).__name__}")
    plain, exprs = _decision_expressions(circuit, decisions)
    copy = _with_targets(plain, exprs)
    # A frame puts a Pauli on a port, so gates merge across one only if the axes do not commute
    # otherwise (or for the gates `across`), and each such merge refuses the frames that do not
    # commute with its axis.
    held = {id(op): i for i, op in enumerate(ports)}
    port_at = {i: held[id(op)] for i, op in enumerate(copy.operations) if id(op) in held} if held else {}
    an, faults = _analyze(copy, compress, check=False, noise=True, fires=frozenset(port_at),
                          across=across)
    frame_checks = _frame_checks(an, port_at)
    port_rows = _port_rows(copy, an, faults, ports)
    n_dec = len(exprs)
    n_all = an.num_targets
    n_real = n_all - n_dec
    n_det = an.num_detectors
    d = int(an.dimension)
    # The determinism test on the detectors and observables, as `sdim.magic` runs it.
    ch = an.__dict__["_chain_form"]
    n_cols = max(an.num_gauge_columns, 1)
    random = _random_targets(an)
    bad = np.flatnonzero(random[:n_real]).tolist()
    if bad:
        names = [_target_name(j, n_det) for j in bad]
        raise MagicCircuitError(
            "NONDETERMINISTIC_DETECTOR",
            "These detectors / observables are random without noise, so the circuit has no extended detector "
            f"error model: {', '.join(names[:20])}" + (" ..." if len(names) > 20 else "")
            + ". Declare a random record as a decision instead.", targets=tuple(names))
    if d == 2:
        dm = _qubit_decision_model(plain, exprs, an, faults, merge, n_det, n_real, n_dec, port_rows)
        dm._frame_checks = frame_checks
        return dm
    coin, born, ref = _decision_rows(an, n_real, n_dec)
    if born:
        names = [f"C{k}" for k in born]
        raise MagicCircuitError(
            "BORN_DECISION",
            f"These decisions read a T-rotated axis with a law that is not uniform on a coset: "
            f"{', '.join(names[:20])}" + (" ..." if len(names) > 20 else "")
            + f". At q = {d} their Born probabilities are exponential sums of a cubic phase, which have no closed "
            "form over F_q, so sdim refuses them rather than loop over residues (section 24.4 of MAGIC.md). "
            "Undo the rotation before the measurement, or measure a Pauli that commutes with the T axes.",
            targets=tuple(names))
    if ref is None:
        ref = _reference_q3(an, n_real, coin)
    chain_coin = _to_chain_coordinates(coin, _restart_rows(an), d)
    model = _build_model(an, faults, merge)
    dm = DecisionModel(model, n_det, n_real - n_det, n_dec, coin, chain_coin, ref, exprs)
    dm.port_rows = port_rows
    dm._frame_checks = frame_checks
    return dm


def _random_targets(an) -> np.ndarray:
    """The targets that fail the determinism test of `sdim.magic` (section 7, or 19.6 at q = 2)."""
    d = int(an.dimension)
    ch = an.__dict__["_chain_form"]
    n_cols = max(an.num_gauge_columns, 1)
    net = _net_run_kappas(d, ch, an.kappa_ptr, an.kappa_column, an.kappa_value, n_cols)
    if d == 2:
        random, _ = _magic_qubit.determinism(an.num_targets, an.axis_sign, an.axis_phase, an.target_phase, an.img_ptr,
                                             an.img_target, an.zeta_ptr, an.zeta_column, ch, net, n_cols)
        return random
    random, _ = _determinism(d, int(an.lam), an.num_targets, n_cols, an.axis_sign, an.axis_phase, an.target_phase,
                             an.img_ptr, an.img_target, an.img_value, an.zeta_ptr, an.zeta_column, an.zeta_value, ch,
                             net)
    return random


def _qubit_decision_model(plain, exprs, an, faults, merge, n_det, n_real, n_dec, port_rows) -> DecisionModel:
    """
    Decisions at q = 2 (section 24.9 of `MAGIC.md`).

    A decision that is deterministic without noise (the test of section 19.6, T axes included) is
    an ordinary target of the law of section 19.5, with its noiseless value as its reference. A
    random decision that sees no T axis is a Clifford record: no rotation term reaches it, so its
    raw value is r_k + zeta_k . u + F_k, with zeta_k its gauge row mod 2. When its gauge columns
    are not in the row kappa' of a run that can be a term, its coins are independent of those of
    the terms, and the joint law is the law of section 19.5 with the decisions' coins added. The
    references of the random decisions are solved as at q = 3: section 19.6 gives the value of each
    combination of them with no coin, read as one more observable of a second sweep. A random
    decision that sees a T axis, or shares a gauge column with a term, is refused by name.
    """
    d = 2
    random = _random_targets(an)[n_real:n_real + n_dec]
    seen = {int(t) - n_real for t in an.img_target.tolist() if t >= n_real}
    rotated = [k for k in range(n_dec) if random[k] and k in seen]
    if rotated:
        names = [f"C{k}" for k in rotated]
        raise MagicCircuitError(
            "QUBIT_ROTATED_DECISION",
            f"These decisions are random without noise and read a T axis at q = 2: {', '.join(names[:20])}. sdim "
            "does not sample them at q = 2 (section 24.9 of MAGIC.md); deterministic decisions and random decisions "
            "that commute with every T axis are supported.", targets=tuple(names),
            gates=_gates_of(an, np.searchsorted(
                an.img_ptr, np.flatnonzero(np.isin(an.img_target, np.array(rotated) + n_real)), side="right") - 1))
    coin = [{c: 1 for c, v in an.zeta(n_real + k).items() if v % 2} if random[k] else {} for k in range(n_dec)]
    live_cols = set(_chains_of(an).kap_col.tolist())
    shared = [k for k in range(n_dec) if live_cols.intersection(coin[k])]
    if shared:
        names = [f"C{k}" for k in shared]
        ch = _chains_of(an)
        entries = np.flatnonzero(np.isin(ch.kap_col, sorted({c for k in shared for c in coin[k]})))
        runs = np.unique(np.searchsorted(ch.kap_ptr, entries, side="right") - 1).tolist()
        axes = [g for r in runs for g in ch.order[ch.run_start[r]:ch.run_end[r]].tolist()]
        raise MagicCircuitError(
            "QUBIT_ROTATED_DECISION",
            f"These decisions share a gauge column with a T axis at q = 2: {', '.join(names[:20])}. Their coins "
            "are tied to the axis values, which section 24.9 of MAGIC.md does not treat at q = 2.",
            targets=tuple(names), gates=_gates_of(an, axes))
    ref = np.zeros(n_dec, dtype=np.int64)
    for k in range(n_dec):
        if not random[k]:
            ref[k] = int(an.reference[n_real + k]) % 2
    # The combinations of random decisions with no coin, each pivoting on its last decision.
    rand = [k for k in range(n_dec) if random[k]]
    width = max([max(r) + 1 for r in coin if r] + [0])
    rows = [{**coin[k], width + (n_dec - 1 - k): 1} for k in rand]
    kernel = [{n_dec - 1 - (t - width): y for t, y in row.items()} for row in _row_reduce(rows, d)
              if min(row) >= width]
    if kernel:
        combos = [" + ".join(f"({exprs[k]})" for k in sorted(J)) for J in kernel]
        extra = _with_targets(plain, exprs + combos)
        an2 = _analyze(extra, True, check=False)
        values = an2.reference[n_real + n_dec:].tolist()
        for J, value in sorted(zip(kernel, values), key=lambda item: max(item[0])):
            pivot = max(J)
            rest = sum(int(ref[k]) for k in J if k != pivot)
            ref[pivot] = (int(value) - rest) % 2
    model = _build_model(an, faults, merge)
    dm = DecisionModel(model, n_det, n_real - n_det, n_dec, coin, coin, ref, exprs)
    dm.port_rows = port_rows
    return dm


def _gates_of(an, axes) -> tuple:
    """The instruction indices of the gates of some axes."""
    return tuple(sorted({int(an.axis_instruction[g]) for g in axes}))


def _frame_checks(an, port_at: dict) -> list:
    """
    The conditions of the merges across the ports, as (row, instructions of the two gates, their
    names, instruction of a port between them). A frame passes when row . frame = 0 mod q, in the
    layout of `_port_rows`. `port_at` gives the number of the port at each port instruction.
    """
    report = getattr(an._sweep, "merge_report", None)
    out = []
    for gates, names, entries in report.port_checks if report is not None else ():
        row = np.zeros(2 * len(port_at), dtype=np.int64)
        for (instruction, kind), v in entries.items():
            row[kind * len(port_at) + port_at[instruction]] = v
        out.append((row, gates, names, min(instruction for instruction, _ in entries)))
    return out


def _port_rows(copy: Circuit, an, faults, ports) -> list:
    """
    The unit rows (f, chain row of tau) of the X and Z faults right after each port gate.

    `ports` holds the instruction objects of the port gates (zero-probability `N1` gates of one
    qudit each), in order. The rows are the X faults of all ports, then their Z faults, which
    is the layout of xtim's `input_pauli`.
    """
    if not ports:
        return []
    noise, row_ptr, row_tgt, row_val, _ = faults
    n_all = an.num_targets
    where = {id(op): i for i, op in enumerate(copy.operations)}
    probe_instr = noise.instruction[noise.probe_gate].tolist()
    kinds = noise.probe_kind.tolist()
    found = {}
    for r, (ins, kind) in enumerate(zip(probe_instr, kinds)):
        found[(ins, kind)] = r
    out = []
    # xtim's input_pauli layout: the X parts of all port qudits, then their Z parts.
    for kind in (0, 1):
        for op in ports:
            ins = where[id(op)]
            r = found[(ins, kind)]
            F, chain = {}, {}
            for e in range(int(row_ptr[r]), int(row_ptr[r + 1])):
                t, v = int(row_tgt[e]), int(row_val[e])
                if t < n_all:
                    F[t] = v
                else:
                    chain[t - n_all] = v
            out.append((F, chain))
    return out


# ------------------------------------------------------------------------------------------- sampling
def _mirror_dem(model) -> tuple:
    """
    A `DetectorErrorModel` whose mechanisms are those of `model`, one generator per row of the
    fault table, for its walk and its fired lists. Each generator also holds the entry 1 on a
    sink observable after the real targets, so that no generator is empty and dropped. Its
    values are discarded.
    """
    an = model.analysis
    d = int(an.dimension)
    n_det = an.num_detectors
    sink = an.num_targets
    mechanisms = []
    for m in range(model.num_mechanisms):
        gens = []
        for r in model.rows(m):
            g = model.f(r)
            g[sink] = 1
            gens.append(g)
        mechanisms.append(ErrorMechanism(float(model.probability[m]), gens, "", model.table(m)))
    dem = DetectorErrorModel(d, n_det, an.num_targets - n_det + 1, mechanisms)
    return dem


@_kernel(nogil=True)
def _expand_fired(offsets, mech, coef_off, coefs, gen_ptr, table_of, tab_ptr, tab_coef, tab_cols):
    """
    The rows of the fault table and their coefficients of every shot from the fired lists of the
    mirror model: a subgroup mechanism gives its rows with its drawn coefficients, a table
    mechanism the rows of its coordinates with the coefficients of the drawn table row.
    """
    shots = offsets.shape[0] - 1
    count = 0
    for i in range(mech.shape[0]):
        m = mech[i]
        count += gen_ptr[m + 1] - gen_ptr[m]
    ptr = np.zeros(shots + 1, dtype=np.int64)
    rows = np.empty(count, dtype=np.int64)
    vals = np.empty(count, dtype=np.int64)
    n = 0
    for s in range(shots):
        for i in range(offsets[s], offsets[s + 1]):
            m = mech[i]
            t = table_of[m]
            a = gen_ptr[m]
            b = gen_ptr[m + 1]
            if t < 0:
                for j in range(b - a):
                    rows[n] = a + j
                    vals[n] = coefs[coef_off[i] + j]
                    n += 1
            else:
                k = coefs[coef_off[i]]
                base = tab_ptr[t] + k * tab_cols[t]
                for j in range(b - a):
                    rows[n] = a + j
                    vals[n] = tab_coef[base + j]
                    n += 1
        ptr[s + 1] = n
    return ptr, rows[:n], vals[:n]


@_kernel(nogil=True)
def _merge_frames(hyp_ptr, hyp_row, hyp_coef, frame, base):
    """The hypothesis lists of every shot with the rows base + i and coefficients frame[s, i] added."""
    shots = hyp_ptr.shape[0] - 1
    m = frame.shape[1]
    count = hyp_row.shape[0]
    for s in range(shots):
        for i in range(m):
            if frame[s, i] != 0:
                count += 1
    ptr = np.zeros(shots + 1, dtype=np.int64)
    rows = np.empty(count, dtype=np.int64)
    vals = np.empty(count, dtype=np.int64)
    n = 0
    for s in range(shots):
        for e in range(hyp_ptr[s], hyp_ptr[s + 1]):
            rows[n] = hyp_row[e]
            vals[n] = hyp_coef[e]
            n += 1
        for i in range(m):
            if frame[s, i] != 0:
                rows[n] = base + i
                vals[n] = frame[s, i]
                n += 1
        ptr[s + 1] = n
    return ptr, rows, vals


@_kernel(nogil=True)
def _coin(key, shot, column, d):
    """A coin uniform on Z_q for (key, shot, column): SplitMix64 of a counter, with rejection."""
    du = np.uint64(d)
    limit = np.uint64(0xFFFFFFFFFFFFFFFF) - (np.uint64(0xFFFFFFFFFFFFFFFF) % du)
    x = key ^ (np.uint64(shot) * np.uint64(0x9E3779B97F4A7C15)) ^ (column * np.uint64(0xD1B54A32D192ED03))
    while True:
        x += np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        if z < limit:
            return np.int64(z % du)


@_kernel(nogil=True)
def _add_rotations(det, obs, first_shot, key, d, lam, inv2, n_obs, term_ptr, term_run, term_w, term_a, run_phase,
                   img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, dec_cols, dec_ptr, dec_tgt, dec_val,
                   n_cols, col_key, reference):
    """
    Adds the terms of (15.3), the coins of the decisions and their references to every shot.

    det and obs hold F: the detectors, then the observables followed by the decisions (and
    possibly more columns, which are left alone). Target t is det[:, t] below det.shape[1] and
    obs[:, t - det.shape[1]] above. The coin u_k of gauge column k is
    `_coin(key, shot, col_key[k])`, col_key[k] naming the gauge event of the column (its
    instruction, qudit and kind), so a column that a term and a decision both read has one value
    in the shot, and a column has the same coin in two circuits that share the event. Decision i
    adds sum over dec_cols k of u_k times its entry in the row dec_ptr[k]:dec_ptr[k + 1], and its
    reference.

    At q = 2 a term rotates by S_Q(eta) with eta = -W mod 4 (Theorem 19.1, as in
    `sdim._magic_qubit._offset_and_coins`): eta = 2 flips img and reads no coin, and an odd
    eta = 1 + 2 h adds h + b + kappa' . u times img. The terms then include those of
    `sdim._magic_qubit.flip_terms`.
    """
    shots = det.shape[0]
    nd = det.shape[1]
    uval = np.zeros(max(n_cols, 1), dtype=np.int64)
    ustamp = np.full(max(n_cols, 1), -1, dtype=np.int64)
    n_dec = reference.shape[0]
    for s in range(shots):
        shot = first_shot + s
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            tg = term_a[i]
            eta = (-term_w[i]) & 3
            if d == 2 and eta & 1 == 0:
                c = eta >> 1
            else:
                acc = (eta >> 1 if d == 2 else (tg * inv2) % d) + run_phase[r]
                for e in range(kap_ptr[r], kap_ptr[r + 1]):
                    k = kap_col[e]
                    if ustamp[k] != shot:
                        ustamp[k] = shot
                        uval[k] = _coin(key, shot, col_key[k], d)
                    acc = (acc + (kap_val[e] * uval[k]) % d) % d
                c = acc % d if d == 2 else (((((lam * term_w[i]) % d) * tg) % d) * acc) % d
            if c == 0:
                continue
            for e in range(img_ptr[r], img_ptr[r + 1]):
                t = img_tgt[e]
                inc = (c * img_val[e]) % d
                if t < nd:
                    det[s, t] = (np.int64(det[s, t]) + inc) % d
                else:
                    obs[s, t - nd] = (np.int64(obs[s, t - nd]) + inc) % d
        for x in range(dec_cols.shape[0]):
            k = dec_cols[x]
            if ustamp[k] != shot:
                ustamp[k] = shot
                uval[k] = _coin(key, shot, col_key[k], d)
            u = uval[k]
            if u == 0:
                continue
            for e in range(dec_ptr[x], dec_ptr[x + 1]):
                t = n_obs + dec_tgt[e]
                obs[s, t] = (np.int64(obs[s, t]) + (u * dec_val[e]) % d) % d
        for i in range(n_dec):
            if reference[i]:
                obs[s, n_obs + i] = (np.int64(obs[s, n_obs + i]) + reference[i]) % d


@_kernel(nogil=True)
def _shot_coins(first_shot, key, d, term_ptr, term_run, kap_ptr, kap_col, pre_ptr, pre_col, pre_val, dec_cols,
                col_key, n_cols):
    """
    The coins of every shot, in the order `_add_rotations` reads them: the columns of the terms' rows
    kappa' (or, given pre_ptr, the coins another sampler drew for them), then the decisions' columns
    not read yet. Returns (offsets, column, value) of a `MagicCoins`.
    """
    shots = term_ptr.shape[0] - 1
    stamp = np.full(max(n_cols, 1), -1, dtype=np.int64)
    cap = 16 + pre_col.shape[0] + shots * dec_cols.shape[0]
    for s in range(shots):
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            cap += kap_ptr[r + 1] - kap_ptr[r]
    offsets = np.zeros(shots + 1, dtype=np.int64)
    column = np.empty(cap, dtype=np.int64)
    value = np.empty(cap, dtype=np.int64)
    n = 0
    for s in range(shots):
        shot = first_shot + s
        if pre_ptr.shape[0] > 0:
            for e in range(pre_ptr[s], pre_ptr[s + 1]):
                k = pre_col[e]
                stamp[k] = shot
                column[n] = k
                value[n] = pre_val[e]
                n += 1
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            for e in range(kap_ptr[r], kap_ptr[r + 1]):
                k = kap_col[e]
                if stamp[k] != shot:
                    stamp[k] = shot
                    column[n] = k
                    value[n] = _coin(key, shot, col_key[k], d)
                    n += 1
        for x in range(dec_cols.shape[0]):
            k = dec_cols[x]
            if stamp[k] != shot:
                stamp[k] = shot
                column[n] = k
                value[n] = _coin(key, shot, col_key[k], d)
                n += 1
        offsets[s + 1] = n
    return offsets, column[:n], value[:n]


@_kernel(nogil=True)
def _add_frame_shifts(det, obs, frame, dense, d):
    """Adds sum_i frame[s, i] f_i to the targets of every shot, f_i the rows f of the port faults (dense)."""
    nd = det.shape[1]
    for s in range(det.shape[0]):
        for i in range(frame.shape[1]):
            a = frame[s, i]
            if a == 0:
                continue
            for t in range(dense.shape[1]):
                v = dense[i, t]
                if v == 0:
                    continue
                inc = (a * v) % d
                if t < nd:
                    det[s, t] = (np.int64(det[s, t]) + inc) % d
                else:
                    obs[s, t - nd] = (np.int64(obs[s, t - nd]) + inc) % d


class DecisionSampler:
    """
    Draws detectors, observables and decisions of a noisy Clifford+T circuit, exactly.

    Made by `compile_decision_sampler` or `DecisionModel.compile_sampler`. A shot is drawn as
    follows (Theorem 24.1 of `MAGIC.md`):

    1. The faults come from the walk of `sdim.dem.CompiledDemSampler` on a model with the
       mechanisms of the fault table, which gives F and the fired rows.
    2. The fired rows give the chain totals and the terms (run, W, A) of section 15.3, by the
       kernel that `sdim.magic`'s law and correction use.
    3. Each gauge column that a term or a decision reads gets a coin u_k uniform on Z_q, a pure
       function of (seed, shot index, column), and the shot adds
       lam W A (A / 2 + b + kappa' . u) img for every term and r + w . u to the decisions, w the
       coin rows zeta' in the coordinates of section 15.4.

    Detectors and observables are shifts from their noiseless values. Decisions are raw values.
    A seed gives the same rows however the shots are split between calls and whatever the
    number of threads. The streams are not those of `MagicSampler`: the laws are the same.

    When no gauge column that a decision reads is in the row kappa' of a run that can be a term,
    the decisions' coins are independent of the terms' coins. The sampler then draws the
    detectors, observables and the terms of the decisions with `MagicSampler` (and its native
    walk) and adds the decisions' coins and references after, which is the same law.

    Cost per shot: the walk of `sdim.dem`, the entries of the fired rows, the terms with their
    rows kappa' and img, and the entries of the decisions' coin rows. Nothing depends on q.
    """

    def __init__(self, model: DecisionModel, seed=None, dtype=np.int64):
        self._model = model
        self._dimension = model.dimension
        self._dtype = _sample_dtype(dtype, self._dimension)
        # Spawn from a snapshot, including any children already drawn by the caller.
        if isinstance(seed, np.random.SeedSequence):
            seq = np.random.SeedSequence(**seed.state)
        else:
            seq = np.random.SeedSequence(seed)
        walk_seed, coin_seed = seq.spawn(2)
        self._key = np.uint64(int(coin_seed.generate_state(1, dtype=np.uint64)[0]))
        mm = model.model
        an = mm.analysis
        self._n_real = model.num_detectors + model.num_observables
        self._n_all = model.num_targets
        self._has_mechanisms = mm.num_mechanisms > 0
        self._walk_seed = walk_seed
        tables = mm.tables
        self._gen_ptr = np.ascontiguousarray(mm.generator_ptr, dtype=np.int64)
        self._table_of = np.ascontiguousarray(mm.table_index, dtype=np.int64)
        sizes = [t.coefficients.size for t in tables]
        self._tab_ptr = np.zeros(len(tables) + 1, dtype=np.int64)
        np.cumsum(sizes, out=self._tab_ptr[1:])
        self._tab_coef = (np.concatenate([t.coefficients.reshape(-1) % self._dimension for t in tables])
                          if tables else np.zeros(0, dtype=np.int64)).astype(np.int64)
        self._tab_cols = np.array([t.num_coords for t in tables] or [0], dtype=np.int64)
        ch = _chains_of(an)
        self._chain = ch
        row_ptr, row_tgt, row_val = _chain_rows(mm)[:3]
        self._n_ports = len(model.port_rows)
        if self._n_ports:
            # The port rows after the rows of the fault table, chain entries on positions.
            n_all_targets = an.num_targets
            ptr, tgt, val = list(row_ptr.tolist()), list(row_tgt.tolist()), list(row_val.tolist())
            dense = np.zeros((self._n_ports, n_all_targets), dtype=np.int64)
            for i, (f, chain) in enumerate(model.port_rows):
                for t, v in sorted(f.items()):
                    tgt.append(t)
                    val.append(v)
                    dense[i, t] = v
                for g, v in sorted(chain.items(), key=lambda kv: int(ch.position[kv[0]])):
                    tgt.append(n_all_targets + int(ch.position[g]))
                    val.append(v)
                ptr.append(len(tgt))
            row_ptr, row_tgt, row_val = (np.array(x, dtype=np.int64) for x in (ptr, tgt, val))
            self._port_f = dense
        self._port_base = mm.num_rows
        self._rows = (row_ptr, row_tgt, row_val)
        # Without a fault or a frame that can fire, no term is ever drawn, and the coins of the
        # decisions can be read in the gauge columns of section 5.5 (zeta') rather than in the
        # coordinates of the chain form (whose restarts depend on later gates).
        noiseless = not self._has_mechanisms or not (np.asarray(mm.probability) > 0).any()
        noiseless = noiseless and not model.port_rows
        dec_rows = model.coin_rows if noiseless else model._chain_coin_rows
        cols = sorted({k for row in dec_rows for k in row})
        ptr, tgt, val = [0], [], []
        for k in cols:
            for i, row in enumerate(dec_rows):
                if k in row:
                    tgt.append(i)
                    val.append(row[k])
            ptr.append(len(tgt))
        self._dec = (np.array(cols, dtype=np.int64), np.array(ptr, dtype=np.int64), np.array(tgt, dtype=np.int64),
                     np.array(val, dtype=np.int64))
        self._n_cols = int(an.num_gauge_columns)
        kinds = np.asarray(an.gauge_kind, dtype=np.int64)
        self._col_key = ((np.asarray(an.gauge_instruction, dtype=np.int64) + 1) * (1 << 34)
                         + np.asarray(an.gauge_qudit, dtype=np.int64) * 4 + kinds).astype(np.uint64)
        if not len(self._col_key):
            self._col_key = np.zeros(1, dtype=np.uint64)
        self._lam = int(an.lam)
        self._shot = 0
        self._reference = np.ascontiguousarray(model.reference % self._dimension, dtype=np.int64)
        # The split path: when no column that a decision reads is a column of a live run's row
        # kappa', the coins of the decisions are independent of those of the terms, and the
        # detectors, observables and the img terms of the decisions come from `MagicSampler`
        # (with its native walk), the decisions' coins being added after.
        live_cols = set(ch.kap_col.tolist())
        # At q = 3 a shot with a term can need the offset correction of section 24.3, which reads
        # the shot's chain totals, so the decisions there always take the general path.
        self._q3_fix = self._dimension == 3 and model.num_decisions > 0
        self._split = not self._n_ports and not live_cols.intersection(cols) and not self._q3_fix
        self._q3_cache: dict = {}
        if self._split:
            self._magic = MagicSampler(mm, seed=walk_seed, dtype=self._dtype)
        elif self._has_mechanisms:
            self._walk = _mirror_dem(mm).compile_sampler(seed=walk_seed, dtype=self._dtype)

    def __reduce_ex__(self, protocol):
        raise TypeError("a DecisionSampler cannot be copied or pickled, since the copy would return the same rows as "
                        "the original")

    @property
    def num_detectors(self) -> int:
        return self._model.num_detectors

    @property
    def num_observables(self) -> int:
        return self._model.num_observables

    @property
    def num_decisions(self) -> int:
        return self._model.num_decisions

    def sample(self, shots: int, input_frame=None, *, return_fired: bool = False, return_coins: bool = False):
        """
        Draws the next `shots` shots.

        With `return_fired` the call also returns the fired faults of each shot as a
        `sdim.magic.Hypothesis` on the rows of `model.model` (a frame's Pauli on an input port
        appears as rows `model.model.num_rows + i`, one per port coordinate). With `return_coins` it
        also returns a `sdim.magic.MagicCoins`: per shot, the gauge columns that its terms and its
        decisions read and their values, in the coordinates of section 15.4 of `MAGIC.md` (in
        those of section 5.5 for a circuit with no fault that can fire). The detectors,
        observables and decisions of a shot are a function of these two and of the model. The
        rows are those of the call without the options.

        Args:
            shots (int): The number of shots.
            input_frame (optional): For a sampler of a carried state (section 24.8 of
                `MAGIC.md`), the Pauli on the input port of each shot, as integers of shape
                (shots, 2 * ports): the X powers of the port qudits, then their Z powers, as
                xtim's `input_pauli`. A zero row is the shot without a
                frame. It acts as a fault at the port, so the law of each shot is (24.4) with its
                rows added.

        Returns:
            tuple: detectors (shots, num_detectors), observables (shots, num_observables) and
                decisions (shots, num_decisions), residues mod q in the sampler's dtype, then the
                `Hypothesis` with `return_fired` and the `MagicCoins` with `return_coins`.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        d = self._dimension
        n_all = self._n_all
        n_det, n_obs = self._model.num_detectors, self._model.num_observables
        n_dec = self._model.num_decisions
        frame = None
        if input_frame is not None:
            frame = np.asarray(input_frame)
            if frame.ndim != 2 or frame.shape != (shots, self._n_ports) or not np.issubdtype(frame.dtype, np.integer):
                raise ValueError(f"input_frame must be an integer array of shape ({shots}, {self._n_ports}), not "
                                 f"{frame.shape} of {frame.dtype}")
            # The dimension may not fit the frame's dtype (int8 at q = 131), so the residues are taken in 64 bits.
            wide = np.uint64 if frame.dtype.kind == "u" else np.int64
            frame = np.ascontiguousarray(frame.astype(wide) % wide(d), dtype=np.int64)
            if not frame.any():
                frame = None
            else:
                self._model._check_frame(frame)
        empty = np.zeros(0, dtype=np.int64)
        term_ptr = np.zeros(shots + 1, dtype=np.int64)
        term_run = term_w = term_a = empty
        hyp_ptr = np.zeros(shots + 1, dtype=np.int64)
        hyp_row = hyp_coef = empty
        pre = (empty, empty, empty)
        if self._split:
            if return_fired or return_coins:
                out = self._magic.sample(shots, return_fired=return_fired, return_coins=return_coins)
                det, obs = out[0], out[1]
                if return_fired:
                    fired = out[2]
                    hyp_ptr, hyp_row, hyp_coef = _expand_fired(
                        np.asarray(fired.offsets, dtype=np.int64), np.asarray(fired.mechanism_index, dtype=np.int64),
                        np.asarray(fired.coefficient_offsets, dtype=np.int64),
                        np.asarray(fired.coefficients, dtype=np.int64), self._gen_ptr, self._table_of, self._tab_ptr,
                        self._tab_coef, self._tab_cols)
                if return_coins:
                    coins = out[-1]
                    pre = (np.asarray(coins.offsets, dtype=np.int64), np.asarray(coins.column, dtype=np.int64),
                           np.asarray(coins.value, dtype=np.int64))
            else:
                det, obs = self._magic.sample(shots)
        elif (self._has_mechanisms or frame is not None) and shots:
            if self._has_mechanisms:
                det, obs, fired = self._walk.sample(shots, return_fired=True)
                hyp_ptr, hyp_row, hyp_coef = _expand_fired(
                    np.asarray(fired.offsets, dtype=np.int64), np.asarray(fired.mechanism_index, dtype=np.int64),
                    np.asarray(fired.coefficient_offsets, dtype=np.int64),
                    np.asarray(fired.coefficients, dtype=np.int64), self._gen_ptr, self._table_of, self._tab_ptr,
                    self._tab_coef, self._tab_cols)
            else:
                det = np.zeros((shots, n_det), dtype=self._dtype)
                obs = np.zeros((shots, n_all - n_det + 1), dtype=self._dtype)
            if frame is not None:
                _add_frame_shifts(det, obs, frame, self._port_f, d)
                hyp_ptr, hyp_row, hyp_coef = _merge_frames(hyp_ptr, hyp_row, hyp_coef, frame, self._port_base)
            row_ptr, row_tgt, row_val = self._rows
            ch = self._chain
            term_ptr, term_run, term_w, term_a = _hypothesis_terms(
                hyp_ptr, hyp_row, hyp_coef, row_ptr, row_tgt, row_val, n_all, d, ch.ch_end, ch.run_of, ch.run_start,
                ch.run_end, ch.sign_prefix, ch.net_runs, ch.run_live)
            if d == 2:
                # The solve of Theorem 19.1, as extra terms that flip img.
                term_ptr, term_run, term_w, term_a = _magic_qubit.flip_terms(term_ptr, term_run, term_w, term_a,
                                                                             self._model.model.analysis)
        else:
            det = np.zeros((shots, n_det), dtype=self._dtype)
            obs = np.zeros((shots, n_all - n_det), dtype=self._dtype)
        ch = self._chain
        cols, ptr, tgt, val = self._dec
        _add_rotations(det, obs, self._shot, self._key, d, self._lam, (d + 1) // 2, n_obs, term_ptr, term_run, term_w,
                       term_a, ch.run_phase, ch.img_ptr, ch.img_tgt, ch.img_val, ch.kap_ptr, ch.kap_col, ch.kap_val,
                       cols, ptr, tgt, val, self._n_cols, self._col_key, self._reference)
        if self._q3_fix and len(term_run):
            self._correct_q3(obs, n_obs, term_ptr, hyp_ptr, hyp_row, hyp_coef, term_run, term_w, term_a)
        result = [det, obs[:, :n_obs], obs[:, n_obs:n_obs + n_dec]]
        if return_fired:
            from .magic import Hypothesis
            result.append(Hypothesis(hyp_ptr, hyp_row, hyp_coef))
        if return_coins:
            from ._magic_sample import MagicCoins
            if self._split:
                # The terms' coins come from MagicSampler, and the decisions read columns that no term reads.
                term_ptr = np.zeros(shots + 1, dtype=np.int64)
                term_run = empty
                if not len(pre[0]):
                    pre = (np.zeros(shots + 1, dtype=np.int64), empty, empty)
            elif d == 2:
                # A term with an even W flips img and reads no coin.
                odd = term_w % 2 == 1
                term_ptr = np.concatenate(([0], np.cumsum(odd)))[term_ptr].astype(np.int64)
                term_run = term_run[odd]
            offsets, column, value = _shot_coins(self._shot, self._key, d, term_ptr, term_run, ch.kap_ptr, ch.kap_col,
                                                 pre[0], pre[1], pre[2], cols, self._col_key, self._n_cols)
            result.append(MagicCoins(offsets, column, value))
        self._shot += shots
        return tuple(result)

    def _correct_q3(self, obs, n_obs, term_ptr, hyp_ptr, hyp_row, hyp_coef, term_run, term_w, term_a) -> None:
        """
        Adds the correction of section 24.3 to the decisions of each shot with a term, at q = 3.

        The correction is the exact offset minus the offset of the formula (24.4). It reads the
        totals T_g only through the terms (run, W, A) of the shot (equation (15.3)), not F or the
        coins, so the terms are the key of a cache and the chain totals are rebuilt only for a
        new key.
        """
        model = self._model
        mm = model.model
        d = 3
        n_rows = mm.num_rows
        n_real = model.num_detectors + model.num_observables
        cache = self._q3_cache
        has = np.flatnonzero(np.diff(term_ptr) > 0)
        stacked = np.stack((term_run, term_w, term_a), axis=1)
        for s_ in has.tolist():
            a, b = int(term_ptr[s_]), int(term_ptr[s_ + 1])
            key = stacked[a:b].tobytes()
            delta = cache.get(key)
            if delta is None:
                chain: dict = {}
                for e in range(int(hyp_ptr[s_]), int(hyp_ptr[s_ + 1])):
                    r, c = int(hyp_row[e]), int(hyp_coef[e])
                    part = mm._chain_row(r) if r < n_rows else model.port_rows[r - n_rows][1]
                    _add_row(chain, part, c, d)
                plain = model._law_formula({}, chain)
                exact = model._exact_at_q3(plain, {}, chain)
                delta = [(k - n_real, (exact.offset.get(k, 0) - plain.offset.get(k, 0)) % d)
                         for k in range(n_real, n_real + model.num_decisions)]
                delta = [(k, v) for k, v in delta if v]
                if len(cache) < 1 << 16:
                    cache[key] = delta
            for k, v in delta:
                obs[s_, n_obs + k] = (int(obs[s_, n_obs + k]) + v) % d


def compile_decision_sampler(circuit: Circuit, decisions=None, seed: int | Sequence[int] | np.random.SeedSequence
                             | None = None, dtype=np.int64, *, merge: bool = True,
                             compress: bool = True) -> DecisionSampler:
    """
    Compiles an exact sampler of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Args:
        circuit (Circuit): The circuit, see `decision_model`.
        decisions (optional): Decisions after the `DECISION` instructions of the circuit, see
            `decision_model`.
        seed (optional): Seed of the streams. A SeedSequence is read without advancing it.
            Fresh entropy if None.
        dtype (optional): Integer dtype of the arrays, or "auto". Defaults to np.int64.
        merge (bool): As for `sdim.magic.model`.
        compress (bool): As for `decision_model`. With False, a noiseless circuit's decisions
            satisfy the prefix contract of section 24.5 of `MAGIC.md`: with the same seed, a
            decision has the same value at every shot index in two circuits whose text agrees up
            to the last record it reads.

    Returns:
        DecisionSampler: The sampler. `sample(shots)` returns (detectors, observables, decisions).

    Raises:
        MagicCircuitError: As `decision_model`.
    """
    return decision_model(circuit, decisions, merge=merge, compress=compress).compile_sampler(seed=seed, dtype=dtype)

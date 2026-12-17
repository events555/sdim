"""
xtim's xdem files at q = 2: reading, the law of a set of lines, and writing (section 23 of `sdim/tableau/MAGIC.md`).

An xdem file (xtim's `docs/xdem.md`, sections 1 and 2) is a Stim DEM whose lines may carry, besides
their flips, an X string (`x`) and pi/4 rotations about axes (`rot`, `late`), with a header and one
line per axis. `read_xdem(text)` reads one, or a plain Stim DEM, into an `XdemModel`. Its `law(lines)`
is the exact law of the detectors and observables when exactly those lines fire, computed from the
file alone by Theorem 19.1 of the note: the composite of the lines in file order (23.3), the odd
axes, the coin space and the offset with its solve over the odd axes. Every set of fired lines has
a uniform law on a coset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

__all__ = ["XdemModel", "XdemLaw", "XdemAxis", "XdemLine", "read_xdem", "read_provenance"]


class XdemError(ValueError):
    """A file that is not an xdem file, with the cause and the line."""


@dataclass
class XdemAxis:
    """One axis: (-1)**sign Z[img | gauge | hidden], each a set of indices."""

    sign: int
    img: frozenset
    gauge: frozenset
    hidden: frozenset


@dataclass
class XdemLine:
    """
    One error line: with probability p, flips `targets`, X on the axes in `x`, and pi/4 rotations.

    `rot` and `late` map an axis to +1 or -1: the rotation exp(+-i pi Zhat / 4) generated before
    and after t_c. `targets` are readout indices: detector j is j, observable k is D + k.
    """

    p: float
    targets: frozenset
    x: frozenset = frozenset()
    rot: dict = field(default_factory=dict)
    late: dict = field(default_factory=dict)

    def exponent(self, a: int) -> int:
        """E_a = rot + late, mod 4."""
        return (self.rot.get(a, 0) + self.late.get(a, 0)) % 4


class XdemLaw(NamedTuple):
    """
    xtim's `XdemLaw`: the law of one set of fired lines, as bit vectors over the detectors then the observables.

    Attributes:
        offset (np.ndarray): uint8 [D + O], reduced modulo the coins.
        coins (np.ndarray): uint8 [dim, D + O], a basis of the coin space in reduced row echelon form,
            each row's lowest set column its pivot.
        acceptance (float): The probability that every detector of `postselect` is 0 (1 without).
        observable_marginals (np.ndarray): Pr(L_k = 1 | accepted), NaN when the acceptance is 0.
        p_observables_all_zero (float): Pr(every observable is 0 | accepted), NaN when the acceptance is 0.
    """

    offset: np.ndarray
    coins: np.ndarray
    acceptance: float
    observable_marginals: np.ndarray
    p_observables_all_zero: float


# ------------------------------------------------------------------------------ F_2 helpers on int bitsets
def _reduce_into(basis: dict, v: int) -> int:
    """v reduced by a reduced basis {pivot bit: row} (each pivot set in its own row only): zero on every pivot."""
    for pivot, row in basis.items():
        if v & pivot:
            v ^= row
    return v


def _insert(basis: dict, v: int) -> bool:
    """Adds v to the basis if it is independent; returns whether it was."""
    v = _reduce_into(basis, v)
    if not v:
        return False
    low = v & -v
    # keep the basis reduced: clear the new pivot from the other rows
    for p, row in list(basis.items()):
        if row & low:
            basis[p] = row ^ v
    basis[low] = v
    return True


def _rref_bits(rows) -> list:
    basis: dict = {}
    for v in rows:
        _insert(basis, v)
    return [basis[p] for p in sorted(basis)]


def _bits(indices) -> int:
    v = 0
    for i in indices:
        v |= 1 << i
    return v


# ------------------------------------------------------------------------------ the model
@dataclass
class XdemModel:
    """
    An xdem file, or a plain Stim DEM, as data: the readout, gauge and hidden qubits, the axes and the lines.

    Attributes:
        num_detectors (int), num_observables (int), num_gauge (int), num_hidden (int): The sizes.
        tc (int): The lines before t_c (the number of lines for a plain DEM).
        axes (list): `XdemAxis` per axis.
        lines (list): `XdemLine` per error line, in file order.
        extended (bool): Whether the file has the xdem header.
        absorbed (tuple or None): (N, mass) of the `# xdem absorbed` comment.
    """

    num_detectors: int
    num_observables: int
    num_gauge: int = 0
    num_hidden: int = 0
    tc: int = 0
    axes: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    extended: bool = False
    absorbed: tuple | None = None
    detector_coords: dict = field(default_factory=dict)

    @property
    def num_axes(self) -> int:
        return len(self.axes)

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    @property
    def num_rotating(self) -> int:
        """The lines with a rotation."""
        return sum(1 for line in self.lines if line.rot or line.late)

    @property
    def late_axes(self) -> list:
        """The axes with a non-zero late exponent on some line."""
        return sorted({a for line in self.lines for a in line.late})

    # -------------------------------------------------------------- the law
    def _composite(self, ids) -> tuple:
        """(F, tau, eta) of the fired lines: repeats cancel, composed in file order (23.3)."""
        count: dict = {}
        for i in ids:
            i = int(i)
            if not 0 <= i < len(self.lines):
                raise IndexError(f"line {i} is out of range: the file has {len(self.lines)} lines")
            count[i] = count.get(i, 0) ^ 1
        F = 0
        tau: set = set()
        eta: dict = {}
        for i in sorted(k for k, c in count.items() if c):
            line = self.lines[i]
            F ^= _bits(line.targets)
            for a in set(line.rot) | set(line.late):
                e = line.exponent(a)
                if e:
                    e = (-e) % 4 if a in tau else e
                    eta[a] = (eta.get(a, 0) + e) % 4
            tau ^= set(line.x)
        return F, tau, {a: e for a, e in eta.items() if e}

    def _law_bits(self, ids) -> tuple:
        """(offset, coins) as int bitsets over the readout: Theorem 19.1 on the axes of the file."""
        F, _, eta = self._composite(ids)
        axes = self.axes
        offset = F
        odd = []
        for a, e in sorted(eta.items()):
            img = _bits(axes[a].img)
            if not img:
                continue
            if e == 2:
                offset ^= img
            else:
                odd.append(a)
        if not odd:
            return offset, []
        # coins: one row per gauge column k, sum of img_a over the odd axes with kappa_ak = 1
        rows: dict = {}
        for a in odd:
            img = _bits(axes[a].img)
            for k in axes[a].gauge:
                rows[k] = rows.get(k, 0) ^ img
        coins = _rref_bits(rows.values())
        # offset: sum over Od of (h_a + b_a + y_a) img_a, eta = 1 + 2 h with our eta = -xtim's eta
        y = _half_weight_solution([_bits(axes[a].gauge) for a in odd])
        for idx, a in enumerate(odd):
            h = ((-eta[a]) % 4) >> 1
            if (h + axes[a].sign + ((y >> idx) & 1)) & 1:
                offset ^= _bits(axes[a].img)
        basis = {c & -c: c for c in coins}
        offset = _reduce_into(basis, offset)
        return offset, coins

    def law(self, lines, *, postselect=None) -> XdemLaw:
        """
        The exact law of the detectors and observables when exactly `lines` fire (any order; repeats cancel).

        It is uniform on `offset + span(coins)`, relative to the noiseless values. With `postselect`
        (a bool mask over the detectors or detector indices), the acceptance and the observables
        given acceptance, as xtim's `XdemSampler.law` returns them.
        """
        n = self.num_detectors + self.num_observables
        offset, coins = self._law_bits(lines)
        off = np.array([(offset >> j) & 1 for j in range(n)], dtype=np.uint8)
        cmat = np.array([[(c >> j) & 1 for j in range(n)] for c in coins], dtype=np.uint8).reshape(-1, n)
        mask = _mask_of(postselect, self.num_detectors)
        mbits = _bits(np.flatnonzero(mask).tolist()) if mask is not None else 0
        # the accepted affine space: offset + K restricted to x_M = 0
        sub: dict = {}
        for c in coins:
            _insert(sub, c & mbits)
        if _reduce_into(sub, offset & mbits):
            nan = np.full(self.num_observables, np.nan)
            return XdemLaw(off, cmat, 0.0, nan, float("nan"))
        acceptance = 2.0 ** -len(sub)
        # a point x0 of the accepted space and the kernel K = {k in coins: k_M = 0}
        x0 = offset
        tracked = {}
        for c in coins:
            v, comb = c & mbits, c
            while v:
                low = v & -v
                if low not in tracked:
                    break
                pv, pc = tracked[low]
                v ^= pv
                comb ^= pc
            if v:
                tracked[v & -v] = (v, comb)
                for p in list(tracked):
                    if p != v & -v and tracked[p][0] & (v & -v):
                        tracked[p] = (tracked[p][0] ^ v, tracked[p][1] ^ comb)
        r = x0 & mbits
        while r:
            low = r & -r
            pv, pc = tracked[low]
            r ^= pv
            x0 ^= pc
        kernel: dict = {}
        for c in coins:
            v, comb = c & mbits, c
            while v:
                low = v & -v
                pv, pc = tracked[low]
                v ^= pv
                comb ^= pc
            _insert(kernel, comb)
        nd = self.num_detectors
        obs_mask = ((1 << self.num_observables) - 1) << nd
        free = 0
        for v in kernel.values():
            free |= v & obs_mask
        marg = np.array([0.5 if (free >> (nd + k)) & 1 else float((x0 >> (nd + k)) & 1)
                         for k in range(self.num_observables)])
        kl: dict = {}
        for v in kernel.values():
            _insert(kl, v & obs_mask)
        all_zero = 0.0 if _reduce_into(kl, x0 & obs_mask) else 2.0 ** -len(kl)
        return XdemLaw(off, cmat, acceptance, marg, all_zero)

    # -------------------------------------------------------------- sdim's model
    def virtual_gates(self) -> tuple:
        """
        One gate per rotation of the file: (axis of each gate, weight of each gate, gates after each line).

        xtim writes one axis per Pauli, and gates about the same Pauli share it. A line then rotates
        an axis by the net weight of its gates after the line. sdim's model has one axis per gate.
        For each axis a and each side of t_c, let l_1 < ... < l_k be the lines that shift a (their
        field `x` holds a), with exponents E_1, ..., E_k on that side. We put a gate of weight
        E_i - E_(i+1) (E_(k+1) = 0) right after l_i, as one gate of weight +1 or -1, or two of
        weight +1 for 2, and none for 0. Then every line has, on that side, the exponent of the
        sum of the weights of the gates after it, and every set of fired lines has the composite
        of the file (section 23.3 of `MAGIC.md`). The gates of axis a keep its row img, gauge row
        and sign.

        Returns:
            tuple: (gate_axis, gate_weight, after): the file axis and the weight of each gate, and
                for each line the gates that come after it on the axes it shifts.

        Raises:
            ValueError: If a line rotates an axis that its field `x` does not shift. This happens
                for the faults between two CCZ gates, whose residue is a CZ: sdim's model writes a
                rotation only for an axis that the fault shifts, so the file has no form there,
                and `law` and `sample` of this model are the only route for it.
        """
        shifting: dict = {}
        for j, line in enumerate(self.lines):
            for a in set(line.rot) | set(line.late):
                if line.exponent(a) and a not in line.x and (line.rot.get(a) or line.late.get(a)):
                    raise XdemError(f"error line {j} rotates axis Q{a} without shifting it (a CZ residue, as between "
                                    "two CCZ gates): sdim's model has no form for it. Use the law and sample of "
                                    "XdemModel")
            for a in line.x:
                shifting.setdefault(a, []).append(j)
        gate_axis, gate_weight = [], []
        after: list = [[] for _ in self.lines]
        for a in range(self.num_axes):
            lines = shifting.get(a, [])
            for side in ("rot", "late"):
                exps = [getattr(self.lines[j], side).get(a, 0) % 4 for j in lines] + [0]
                for i, j in enumerate(lines):
                    w = (exps[i] - exps[i + 1]) % 4
                    weights = {0: [], 1: [1], 2: [1, 1], 3: [-1]}[w]
                    for weight in weights:
                        g = len(gate_axis)
                        gate_axis.append(a)
                        gate_weight.append(weight)
                        for jj in lines[:i + 1]:
                            after[jj].append(g)
        return gate_axis, gate_weight, after

    def to_model(self):
        """
        The file as sdim's model at q = 2, a `MagicDetectorErrorModel` (section 23.3 of `MAGIC.md`).

        Each gate of `virtual_gates` is an axis with the row img, the gauge row kappa over the gauge
        qubits of the file and the sign (as the phase b) of its file axis, and its weight. Each error
        line becomes a rank-1 mechanism with probability 2 p (a line of sdim flips its row with half
        its probability), whose row is the line's targets and whose shift tau is the set of gates
        after it. The hidden qubits are not needed by the law and are left out. Every set of lines
        has the law of the file, which the tests check against `law`.

        Raises:
            ValueError: As `virtual_gates` raises, and for a line probability above 1/2.
        """
        from .magic import MagicDetectorErrorModel

        gate_axis, gate_weight, after = self.virtual_gates()
        nd = self.num_detectors

        def csr(rows):
            ptr = np.zeros(len(rows) + 1, dtype=np.int64)
            idx = []
            for i, row in enumerate(rows):
                idx.extend(sorted(row))
                ptr[i + 1] = len(idx)
            return ptr, np.array(idx, dtype=np.int64), np.ones(len(idx), dtype=np.int64)

        img = csr([self.axes[a].img for a in gate_axis])
        kap = csr([self.axes[a].gauge for a in gate_axis])
        prob = []
        for i, line in enumerate(self.lines):
            if line.p > 0.5:
                raise XdemError(f"error line {i} has p = {line.p} above 1/2, which no line of sdim holds")
            prob.append(2.0 * line.p)
        f = csr([line.targets for line in self.lines])
        tau = csr(after)
        nl = len(self.lines)
        return MagicDetectorErrorModel(
            2, nd, self.num_observables, self.num_gauge, np.array(gate_weight, dtype=np.int64),
            np.array([self.axes[a].sign for a in gate_axis], dtype=np.int64), *img, *kap,
            np.array(prob, dtype=np.float64), np.arange(nl + 1, dtype=np.int64), np.full(nl, -1, dtype=np.int64), [],
            *f, *tau, sources=[f"line {i}" for i in range(nl)])

    def to_dem(self):
        """
        The lines as a `DetectorErrorModel` of `sdim.dem` at q = 2, for a file whose lines rotate nothing.

        Each line is a rank-1 mechanism with probability 2 p. A plain Stim DEM read by `read_xdem`
        is such a file.

        Raises:
            ValueError: If a line has an `x`, `rot` or `late` field, or p above 1/2.
        """
        from .dem import DetectorErrorModel, ErrorMechanism

        mechanisms = []
        for i, line in enumerate(self.lines):
            if line.x or line.rot or line.late:
                raise XdemError(f"error line {i} has an x, rot or late field: use to_model for an extended file")
            if line.p > 0.5:
                raise XdemError(f"error line {i} has p = {line.p} above 1/2, which no line of sdim holds")
            if line.targets:
                mechanisms.append(ErrorMechanism(2.0 * line.p, [{t: 1 for t in sorted(line.targets)}], f"line {i}"))
        return DetectorErrorModel(2, self.num_detectors, self.num_observables, mechanisms)

    # -------------------------------------------------------------- sampling
    def sample(self, shots: int, *, seed=None, postselect=None):
        """
        Exact samples of the detectors and observables of the file, relative to their noiseless values.

        Each line fires with its probability, independently. A shot whose fired lines are all plain
        (no `x`, `rot` or `late`) is the XOR of their targets. Any other shot draws from the law of its
        fired lines (`law`): its offset plus a uniform element of its coin space. The laws are cached
        per set of fired lines.

        Args:
            shots (int): Number of shots. With `postselect`, the attempted shots.
            seed: Seed of numpy's default generator.
            postselect: A bool mask over the detectors, or detector indices. The shots in which a
                masked detector is 1 are discarded.

        Returns:
            tuple: (dets, obs), uint8 arrays of shape (shots, D) and (shots, O). With `postselect`,
                the kept shots and a third item, a dict with `attempts`, `passed` and `discarded`.
        """
        shots = int(shots)
        if shots < 0:
            raise ValueError(f"shots must be non-negative, not {shots}")
        rng = np.random.default_rng(seed)
        nd, n = self.num_detectors, self.num_detectors + self.num_observables
        out = np.zeros((shots, n), dtype=np.uint8)
        fired_shot, fired_line = [], []
        for i, line in enumerate(self.lines):
            k = int(rng.binomial(shots, line.p)) if line.p < 1.0 else shots
            if k:
                fired_shot.append(rng.choice(shots, size=k, replace=False))
                fired_line.append(np.full(k, i, dtype=np.int64))
        if fired_shot:
            fs = np.concatenate(fired_shot)
            fl = np.concatenate(fired_line)
            extended = np.array([bool(line.x or line.rot or line.late) for line in self.lines], dtype=bool)
            special = np.zeros(shots, dtype=bool)
            special[fs[extended[fl]]] = True
            plain = ~special[fs]
            for i in np.unique(fl[plain]).tolist():
                rows = fs[plain & (fl == i)]
                cols = np.array(sorted(self.lines[i].targets), dtype=np.int64)
                if len(cols):
                    out[np.ix_(rows, cols)] ^= 1
            order = np.argsort(fs, kind="stable")
            fs, fl = fs[order], fl[order]
            starts = np.flatnonzero(np.r_[True, fs[1:] != fs[:-1]])
            ends = np.r_[starts[1:], len(fs)]
            cache: dict = {}
            for a, b in zip(starts.tolist(), ends.tolist()):
                shot = int(fs[a])
                if not special[shot]:
                    continue
                ids = fl[a:b].tolist()
                count: dict = {}
                for i in ids:
                    count[i] = count.get(i, 0) ^ 1
                key = tuple(sorted(i for i, c in count.items() if c))
                law = cache.get(key)
                if law is None:
                    law = cache[key] = self._law_bits(key)
                offset, coins = law
                for c in coins:
                    if rng.random() < 0.5:
                        offset ^= c
                out[shot] = [(offset >> j) & 1 for j in range(n)]
        dets, obs = out[:, :nd], out[:, nd:]
        mask = _mask_of(postselect, nd)
        if mask is None:
            return dets, obs
        keep = ~(dets[:, mask] != 0).any(axis=1)
        counts = {"attempts": shots, "passed": int(keep.sum()), "discarded": int(shots - keep.sum())}
        return dets[keep], obs[keep], counts

    def exact_law(self, max_lines: int = 16) -> dict:
        """
        The joint law of the file over all its lines, {outcome bits: probability}, by enumerating the subsets of lines.

        For tests on small files. Raises ValueError above `max_lines` lines.
        """
        if self.num_lines > max_lines:
            raise ValueError(f"exact_law enumerates 2**{self.num_lines} subsets of lines, above 2**{max_lines}")
        out: dict = {}
        for mask in range(1 << self.num_lines):
            ids = [i for i in range(self.num_lines) if (mask >> i) & 1]
            w = 1.0
            for i, line in enumerate(self.lines):
                w *= line.p if (mask >> i) & 1 else 1.0 - line.p
            if w == 0.0:
                continue
            offset, coins = self._law_bits(ids)
            share = w / (1 << len(coins))
            for sub in range(1 << len(coins)):
                x = offset
                for j, c in enumerate(coins):
                    if (sub >> j) & 1:
                        x ^= c
                out[x] = out.get(x, 0.0) + share
        return out

    # -------------------------------------------------------------- text
    def to_text(self) -> str:
        """The file in xtim's canonical spelling: what `read_xdem` reads back to an equal model."""
        nd = self.num_detectors
        name = lambda t: f"D{t}" if t < nd else f"L{t - nd}"  # noqa: E731
        out = []
        if self.extended:
            out.append(f"xdem 1 detectors {nd} observables {self.num_observables} gauge {self.num_gauge} "
                       f"hidden {self.num_hidden} tc {self.tc}")
            if self.absorbed is not None:
                out.append(f"# xdem absorbed faults={self.absorbed[0]} mass={_g17(self.absorbed[1])}")
            for a, ax in enumerate(self.axes):
                parts = [f"axis Q{a}"]
                if ax.sign:
                    parts.append("sign -")
                if ax.img:
                    parts.append("img " + " ".join(name(t) for t in sorted(ax.img)))
                if ax.gauge:
                    parts.append("gauge " + " ".join(f"g{t}" for t in sorted(ax.gauge)))
                if ax.hidden:
                    parts.append("hidden " + " ".join(f"h{t}" for t in sorted(ax.hidden)))
                out.append(" ".join(parts))
        touched: set = set()
        for line in self.lines:
            parts = [f"error({_g17(line.p)})"] + [name(t) for t in sorted(line.targets)]
            touched |= line.targets
            if line.x:
                parts.append("x " + " ".join(f"Q{a}" for a in sorted(line.x)))
            if line.rot:
                parts.append("rot " + " ".join(f"{'+' if s > 0 else '-'}Q{a}" for a, s in sorted(line.rot.items())))
            if line.late:
                parts.append("late " + " ".join(f"{'+' if s > 0 else '-'}Q{a}" for a, s in sorted(line.late.items())))
            out.append(" ".join(parts))
        if not self.extended:
            for j in range(nd):
                if j in self.detector_coords:
                    out.append(f"detector({self.detector_coords[j]}) D{j}")
                elif j not in touched:
                    out.append(f"detector D{j}")
            out += [f"logical_observable L{k}" for k in range(self.num_observables) if nd + k not in touched]
        return "\n".join(out) + "\n"


def _g17(x: float) -> str:
    return "0" if x == 0.0 else "%.17g" % x


def _mask_of(postselect, num_detectors: int):
    if postselect is None:
        return None
    arr = np.asarray(postselect)
    if arr.dtype == bool:
        if arr.shape != (num_detectors,):
            raise ValueError(f"a bool postselect mask must have length {num_detectors}")
        return arr
    mask = np.zeros(num_detectors, dtype=bool)
    idx = arr.astype(np.int64).ravel()
    if np.any((idx < 0) | (idx >= num_detectors)):
        raise ValueError("postselect names a detector out of range")
    mask[idx] = True
    return mask


def _half_weight_solution(kappas: list) -> int:
    """
    A vector y over the odd axes with y . s = |s| / 2 mod 2 for every s in the radical of L.

    L is the set of combinations s of the rows kappa (one per odd axis) that sum to zero, rad L the
    vectors of L orthogonal to all of L (section 19.5 of `MAGIC.md`). Returned as an int bitset over
    the positions of the rows.
    """
    # a basis of L: the left kernel of the rows, by elimination with tracked combinations
    basis: dict = {}
    kernel = []
    for i, row in enumerate(kappas):
        v, comb = row, 1 << i
        while v:
            low = v & -v
            found = basis.get(low)
            if found is None:
                break
            v ^= found[0]
            comb ^= found[1]
        if v:
            basis[v & -v] = (v, comb)
        else:
            kernel.append(comb)
    if not kernel:
        return 0
    # the radical: combinations of the kernel basis orthogonal to every kernel vector
    k = len(kernel)
    gram = [sum(1 << j for j in range(k) if bin(kernel[i] & kernel[j]).count("1") & 1) for i in range(k)]
    # null space of the symmetric Gram matrix over F_2
    rows: dict = {}
    nulls = []
    for i in range(k):
        v, comb = gram[i], 1 << i
        while v:
            low = v & -v
            found = rows.get(low)
            if found is None:
                break
            v ^= found[0]
            comb ^= found[1]
        if v:
            rows[v & -v] = (v, comb)
        else:
            nulls.append(comb)
    radical = []
    for comb in nulls:
        s = 0
        for j in range(k):
            if (comb >> j) & 1:
                s ^= kernel[j]
        radical.append(s)
    # y with y . s = |s| / 2 on a reduced basis of the radical: put the pivot of each s with |s|/2 odd
    red = _rref_bits(radical)
    y = 0
    for s in red:
        if (bin(s).count("1") // 2) & 1:
            y |= s & -s
    return y


# ------------------------------------------------------------------------------ reading
_TARGET = re.compile(r"^([DL])(\d+)$")


def _parse_int(tok: str, what: str, no: int) -> int:
    if not tok.isdigit() or (len(tok) > 1 and tok[0] == "0"):
        raise XdemError(f"line {no}: {what} {tok!r} is not a canonical non-negative integer")
    return int(tok)


def read_xdem(text: str) -> XdemModel:
    """
    Reads an xdem file, or a plain Stim DEM, into an `XdemModel`.

    An xdem file starts with `xdem 1 detectors D observables O gauge r hidden m tc t` (comments
    before it are allowed), then the axis lines, then the error lines with their optional `x`,
    `rot` and `late` fields. A file without the header is read with Stim's DEM semantics: `error`
    lines (`^` separators flip the XOR of their targets), `detector` and `logical_observable`
    declarations, `shift_detectors` and `repeat` blocks. Comments are skipped, except the
    `# xdem absorbed` line, which is kept.

    Raises:
        ValueError: For a file that is not in the format, with the line.
    """
    raw = text.splitlines()
    first = next((i for i, s in enumerate(raw) if s.strip() and not s.lstrip().startswith("#")), None)
    if first is not None and raw[first].split()[0] == "xdem":
        return _read_extended(raw, first)
    return _read_plain(raw)


def _read_extended(raw: list, first: int) -> XdemModel:
    head = raw[first].split()
    no = first + 1
    if len(head) < 2 or head[1] != "1":
        raise XdemError(f"line {no}: unknown xdem version {' '.join(head[1:2])!r}: this reader reads xdem 1")
    fields = head[2:]
    if len(fields) != 10 or fields[0::2] != ["detectors", "observables", "gauge", "hidden", "tc"]:
        raise XdemError(f"line {no}: the header must be 'xdem 1 detectors D observables O gauge r hidden m tc t'")
    nd, no_obs, r, m, tc = (_parse_int(v, k, no) for k, v in zip(fields[0::2], fields[1::2]))
    model = XdemModel(nd, no_obs, r, m, tc, extended=True)
    seen_error = False
    for i in range(first + 1, len(raw)):
        no = i + 1
        s = raw[i].strip()
        if not s:
            continue
        if s.startswith("#"):
            mm = re.match(r"^#\s*xdem absorbed faults=(\d+) mass=(\S+)$", s)
            if mm:
                model.absorbed = (int(mm.group(1)), float(mm.group(2)))
            continue
        s = s.split("#", 1)[0].strip()
        toks = s.split()
        if toks[0] == "axis":
            if seen_error:
                raise XdemError(f"line {no}: an axis line after the first error line")
            model.axes.append(_read_axis(toks, no, len(model.axes), nd, no_obs, r, m))
        elif toks[0].startswith("error"):
            seen_error = True
            model.lines.append(_read_line(s, no, nd, no_obs, len(model.axes)))
        else:
            raise XdemError(f"line {no}: unexpected {toks[0]!r} in an xdem file (the writer emits axis and error lines)")
    if not 0 <= tc <= len(model.lines):
        raise XdemError(f"tc {tc} is out of range: the file has {len(model.lines)} error lines")
    for i, line in enumerate(model.lines):
        for a in line.x | set(line.rot) | set(line.late):
            if a >= len(model.axes):
                raise XdemError(f"error line {i} names axis Q{a}, but the file declares {len(model.axes)} axes")
    return model


def _read_axis(toks, no, expect, nd, no_obs, r, m) -> XdemAxis:
    if toks[1] != f"Q{expect}":
        raise XdemError(f"line {no}: expected axis Q{expect}, got {toks[1]!r} (axes are declared once, in order)")
    sign, img, gauge, hidden = 0, set(), set(), set()
    k = 2
    order = ["sign", "img", "gauge", "hidden"]
    last = -1
    while k < len(toks):
        key = toks[k]
        if key not in order or order.index(key) <= last:
            raise XdemError(f"line {no}: field {key!r} is unknown or out of order (sign img gauge hidden)")
        last = order.index(key)
        k += 1
        vals = []
        while k < len(toks) and toks[k] not in order:
            vals.append(toks[k])
            k += 1
        if key == "sign":
            if vals != ["-"]:
                raise XdemError(f"line {no}: 'sign' takes '-' only")
            sign = 1
            continue
        if not vals:
            raise XdemError(f"line {no}: empty field {key!r}")
        for v in vals:
            if key == "img":
                mt = _TARGET.match(v)
                if not mt:
                    raise XdemError(f"line {no}: bad readout qubit {v!r}")
                j = int(mt.group(2))
                if mt.group(1) == "D":
                    if j >= nd:
                        raise XdemError(f"line {no}: D{j} is out of range ({nd} detectors)")
                    img.add(j)
                else:
                    if j >= no_obs:
                        raise XdemError(f"line {no}: L{j} is out of range ({no_obs} observables)")
                    img.add(nd + j)
            else:
                prefix, bound, dest = ("g", r, gauge) if key == "gauge" else ("h", m, hidden)
                if not v.startswith(prefix) or not v[1:].isdigit() or int(v[1:]) >= bound:
                    raise XdemError(f"line {no}: bad {key} qubit {v!r} (0 <= index < {bound})")
                dest.add(int(v[1:]))
    if not (img or gauge or hidden):
        raise XdemError(f"line {no}: axis Q{expect} has no qubit")
    return XdemAxis(sign, frozenset(img), frozenset(gauge), frozenset(hidden))


def _read_line(s: str, no: int, nd: int, no_obs: int, n_axes: int) -> XdemLine:
    mm = re.match(r"^error\(([^)]*)\)(.*)$", s)
    if not mm:
        raise XdemError(f"line {no}: bad error line {s!r}")
    try:
        p = float(mm.group(1))
    except ValueError:
        raise XdemError(f"line {no}: bad probability {mm.group(1)!r}") from None
    if not 0.0 <= p <= 1.0:
        raise XdemError(f"line {no}: probability {p} is not in [0, 1]")
    toks = mm.group(2).split()
    targets: set = set()
    x, rot, late = set(), {}, {}
    k = 0
    while k < len(toks) and toks[k] not in ("x", "rot", "late"):
        t = toks[k]
        k += 1
        if t == "^":
            continue
        mt = _TARGET.match(t)
        if not mt:
            raise XdemError(f"line {no}: bad target {t!r}")
        j = int(mt.group(2))
        if mt.group(1) == "D":
            if j >= nd:
                raise XdemError(f"line {no}: D{j} is out of range ({nd} detectors)")
        elif j >= no_obs:
            raise XdemError(f"line {no}: L{j} is out of range ({no_obs} observables)")
        targets ^= {j if mt.group(1) == "D" else nd + j}
    order = ["x", "rot", "late"]
    last = -1
    while k < len(toks):
        key = toks[k]
        if key not in order or order.index(key) <= last:
            raise XdemError(f"line {no}: field {key!r} is unknown or out of order (x rot late)")
        last = order.index(key)
        k += 1
        vals = []
        while k < len(toks) and toks[k] not in order:
            vals.append(toks[k])
            k += 1
        if not vals:
            raise XdemError(f"line {no}: empty field {key!r}")
        for v in vals:
            if key == "x":
                if not v.startswith("Q") or not v[1:].isdigit():
                    raise XdemError(f"line {no}: bad axis {v!r}")
                x.add(int(v[1:]))
            else:
                if v[:2] not in ("+Q", "-Q") or not v[2:].isdigit():
                    raise XdemError(f"line {no}: bad rotation {v!r} (+Q<a> or -Q<a>)")
                dest = rot if key == "rot" else late
                a = int(v[2:])
                if a in dest:
                    raise XdemError(f"line {no}: axis Q{a} repeated in {key}")
                dest[a] = 1 if v[0] == "+" else -1
    return XdemLine(p, frozenset(targets), frozenset(x), rot, late)


def _read_plain(raw: list) -> XdemModel:
    """A plain Stim DEM: error lines, declarations, shift_detectors and repeat blocks, unrolled."""
    lines: list = []
    coords: dict = {}
    max_det = -1
    max_obs = -1

    def run(block, shift):
        nonlocal max_det, max_obs
        i = 0
        while i < len(block):
            no, s = block[i]
            i += 1
            low = s.split("(")[0].split()[0].lower()
            if low == "repeat":
                count = int(s.split()[1])
                depth, j = 1, i
                while j < len(block) and depth:
                    if block[j][1].endswith("{"):
                        depth += 1
                    elif block[j][1] == "}":
                        depth -= 1
                    j += 1
                body = block[i:j - 1]
                for _ in range(count):
                    shift = run(body, shift)
                i = j
                continue
            if low == "shift_detectors":
                toks = s.split(")")[-1].split() if ")" in s else s.split()[1:]
                shift += int(toks[-1]) if toks else 0
                continue
            if low in ("detector", "logical_observable"):
                args = re.match(r"^[A-Za-z_]+\(([^)]*)\)", s)
                for t in s.split(")")[-1].split() if ")" in s else s.split()[1:]:
                    mt = _TARGET.match(t)
                    if mt and mt.group(1) == "D":
                        max_det = max(max_det, int(mt.group(2)) + shift)
                        if args and low == "detector":
                            coords[int(mt.group(2)) + shift] = args.group(1)
                    elif mt:
                        max_obs = max(max_obs, int(mt.group(2)))
                continue
            if low == "error":
                mm = re.match(r"^error(?:\[[^\]]*\])?\(([^)]*)\)(.*)$", s)
                if not mm:
                    raise XdemError(f"line {no}: bad error line {s!r}")
                targets: set = set()
                for t in mm.group(2).split():
                    if t == "^":
                        continue
                    mt = _TARGET.match(t)
                    if not mt:
                        raise XdemError(f"line {no}: bad target {t!r}")
                    j = int(mt.group(2))
                    if mt.group(1) == "D":
                        max_det = max(max_det, j + shift)
                        targets ^= {("D", j + shift)}
                    else:
                        max_obs = max(max_obs, j)
                        targets ^= {("L", j)}
                lines.append((float(mm.group(1)), targets))
                continue
            raise XdemError(f"line {no}: {low!r} is not a DEM instruction this reader takes")
        return shift

    block = []
    for no, line in enumerate(raw, start=1):
        s = line.split("#", 1)[0].strip()
        if s:
            block.append((no, s))
    run(block, 0)
    nd, no_obs = max_det + 1, max_obs + 1
    model = XdemModel(nd, no_obs, tc=len(lines), extended=False, detector_coords=coords)
    for p, targets in lines:
        model.lines.append(XdemLine(p, frozenset(j if k == "D" else nd + j for k, j in targets)))
    return model


def read_provenance(text: str) -> dict:
    """
    xtim's `read_provenance`: the `# provenance` comments of a file as {line id: [location], None: [location]}.

    Each location is a dict with the keys of xtim's text: `gate`, `targets`, `pauli`, `where` and `p`.
    """
    out: dict = {}
    for line in text.splitlines():
        s = line.strip()
        mm = re.match(r"^#\s*provenance (line (\d+)|none):\s*(.*)$", s)
        if not mm:
            continue
        key = int(mm.group(2)) if mm.group(2) is not None else None
        locs = []
        for part in mm.group(3).split("|"):
            part = part.strip()
            if not part:
                continue
            pm = re.match(r"^(\S+) (\S+) (\S+) @(\S+) p=(\S+)$", part)
            if pm:
                locs.append({"gate": pm.group(1), "targets": pm.group(2), "pauli": pm.group(3),
                             "where": pm.group(4), "p": float(pm.group(5))})
            else:
                locs.append({"text": part})
        out.setdefault(key, []).extend(locs)
    return out



# ------------------------------------------------------------------------------ writing
def _visible(tau_i: frozenset, odd_i: frozenset, tau_j: frozenset, odd_j: frozenset, img: list) -> bool:
    """(23.5): whether swapping two lines changes a law, the readout image of (tau_i & odd_j) ^ (tau_j & odd_i)."""
    acc = 0
    for a in (tau_i & odd_j) ^ (tau_j & odd_i):
        acc ^= img[a]
    return acc != 0


def xdem_from_circuit(circuit, *, require_canonical: bool = False, provenance: bool = False,
                      approximate_disjoint_errors: bool = False) -> tuple:
    """
    The xdem file of a noisy circuit at q = 2 (section 23.2 of `MAGIC.md`): (XdemModel, provenance or None).

    The axes are sdim's, one per T gate (weight +1 or -1 mod 4), with the rows of the operator model
    of section 5.4: img, the gauge row kappa' over the pivot axes, the hidden row and the sign b'.
    Each mechanism is split into its exact independent lines on the vectors (f, strict tau) that hold
    its whole operator (section 21.6). A line gets the exponent E_g = w_g on each axis of a later gate
    in its strict shift, in `rot` or `late` by the side of t_c of the gate, and lines are merged in
    time order by xtim's rule (23.5). A circuit none of whose lines has an `x` field is written as its
    plain DEM (`detector_error_model_text`), as xtim does.

    Args:
        circuit (Circuit): A noisy circuit at q = 2.
        require_canonical (bool): Refuse a circuit that is not in the canonical form of
            `canonical_report`, when the output is extended.
        provenance (bool): Also return, per line, the channel alternatives it carries.
        approximate_disjoint_errors (bool): Write a channel with no exact split as first-order lines.

    Raises:
        ValueError: At q > 2 (the qxdem text of `MagicDetectorErrorModel` is the exact file there), for
            a non-canonical circuit with `require_canonical`, and as `operator_model` raises.
    """
    from . import magic
    from ._magic_lines import _add, _key, _rref, first_order_lines, solve_channel
    from .dem import line_probability

    if int(circuit.dimension) != 2:
        raise ValueError(f"the xdem format of xtim is a qubit format, and this circuit has q = {circuit.dimension}. "
                         "At odd q the exact file is the qxdem text of MagicDetectorErrorModel (to_dem(circuit))")
    om = magic.operator_model(circuit, merge=False)
    model = om.model
    an = model.analysis
    nd, n_real, n_axes = int(an.num_detectors), int(an.num_targets), int(an.num_axes)
    weight = [int(w) % 4 for w in np.asarray(an.axis_sign).tolist()]
    gate_time = np.asarray(an.axis_instruction, dtype=np.int64).tolist()
    late_axis = np.asarray(om.late_axis, dtype=bool).tolist()
    tc_instr = int(om.tc_instruction)
    img_bits = [_bits(an.img(g)) for g in range(n_axes)]

    # The lines of each mechanism on the vectors (f, strict tau): targets 0 .. n_real - 1, then axes.
    raw = []      # (time, p, f frozenset, tau frozenset, mechanism)
    approximate = False
    alt_vectors = {}   # mechanism -> [(name, probability, vector key)] for the provenance
    for m in range(model.num_mechanisms):
        gate = int(model.source_gate[int(model.source_ptr[m])])
        time = int(model.noise_instruction[gate])
        rows = list(model.rows(m))
        vecs = []
        for r in rows:
            v = {t: 1 for t, y in model.f(r).items() if y % 2}
            for g, y in om.strict_tau(r).items():
                if y % 2:
                    v[n_real + g] = 1
            vecs.append(v)
        table = model.table(m)
        if table is None:
            basis = _rref([v for v in vecs if v], 2)
            k = len(basis)
            if not k:
                continue
            pl = line_probability(float(model.probability[m]), 2, k)
            lines = []
            for c in range(1, 1 << k):
                v: dict = {}
                for i in range(k):
                    if (c >> i) & 1:
                        _add(v, basis[i], 1, 2)
                lines.append((v, pl))
        else:
            shifts: dict = {}
            for coeffs, p in zip(table.coefficients.tolist(), table.probabilities.tolist()):
                v = {}
                for row, c in zip(vecs, coeffs):
                    _add(v, row, int(c), 2)
                if v:
                    shifts[_key(v)] = shifts.get(_key(v), 0.0) + float(p)
            lines = solve_channel(shifts, 2)
            if lines is None:
                if not approximate_disjoint_errors:
                    raise ValueError(f"the channel {model.source(m)} has no exact split into independent lines. Pass "
                                     "approximate_disjoint_errors=True for its first-order lines, as in Stim")
                lines = first_order_lines(shifts, 2)
                approximate = True
        for v, pl in lines:
            f = frozenset(t for t in v if t < n_real)
            tau = frozenset(t - n_real for t in v if t >= n_real)
            raw.append((time, pl / 2, f, tau, m))
        if provenance:
            from ._magic_lines import alternatives as _alternatives

            found = []
            for alt in _alternatives(model, m):
                v = {}
                for row, c in zip(vecs, alt.coefficients):
                    _add(v, row, int(c), 2)
                found.append((alt.name, alt.probability, frozenset(v)))
            alt_vectors[m] = found
    if not any(tau for _, _, _, tau, _ in raw):
        return None, None
    if require_canonical:
        ok, reason = magic.canonical_report(circuit)
        if not ok:
            raise ValueError(f"require_canonical=True: the circuit is not in canonical single-stage form: {reason}")

    # Keys, the side of t_c, and xtim's merge in time order.
    lines: list = []          # [p, targets, tau, rot, late, side, members]
    open_line: dict = {}
    for time, p, f, tau, m in sorted(raw, key=lambda item: item[0]):
        raw_f = f
        side = time > tc_instr
        rot, late = {}, {}
        for g in tau:
            if gate_time[g] > time:
                e = weight[g]
                if e % 2:
                    (late if late_axis[g] else rot)[g] = 1 if e == 1 else -1
                elif e == 2:
                    f = f ^ frozenset(an.img(g))
        key = (f, tau, tuple(sorted(rot.items())), tuple(sorted(late.items())), side)
        odd = frozenset(rot) | frozenset(late)
        operator = raw_f | frozenset(n_real + g for g in tau)
        i = open_line.get(key)
        if i is not None:
            q0 = lines[i][0]
            lines[i][0] = q0 * (1 - p) + p * (1 - q0)
            lines[i][6].append((m, operator))
        else:
            i = len(lines)
            lines.append([p, f, tau, rot, late, side, [(m, operator)]])
            open_line[key] = i
        # this event closes every open line whose swap with it is visible
        for other_key, j in list(open_line.items()):
            if j == i:
                continue
            o_tau, o_odd = lines[j][2], frozenset(lines[j][3]) | frozenset(lines[j][4])
            if _visible(o_tau, o_odd, tau, odd, img_bits):
                del open_line[other_key]
    tc = sum(1 for line in lines if not line[5])
    axes = []
    for g in range(n_axes):
        axes.append(XdemAxis(int(om.phase[g]) % 2, frozenset(an.img(g)),
                             frozenset(k for k, y in om.kappa(g).items() if y % 2),
                             frozenset(k for k, y in om.hidden(g).items() if y % 2)))
    from ._magic_reject import absorbed_faults

    try:
        absorbed = absorbed_faults(circuit)
    except ValueError:
        absorbed = None
    out = XdemModel(nd, int(an.num_observables), int(om.num_gauge), int(om.num_hidden), tc, axes,
                    [XdemLine(p, f, tau, rot, late) for p, f, tau, rot, late, _, _ in lines], extended=True,
                    absorbed=absorbed)
    out.approximate = approximate
    prov = None
    if provenance:
        prov = {None: []}
        where = {}
        for i, (*_, members) in enumerate(lines):
            for m, operator in members:
                where.setdefault((m, operator), i)
        for m in range(model.num_mechanisms):
            gate = int(model.source_gate[int(model.source_ptr[m])])
            q0, q1 = (int(x) for x in model.noise_qudits[gate])
            qudits = f"{q0}" if q1 < 0 else f"{q0},{q1}"
            name = model.source(m).split("@")[0]
            instr = int(model.noise_instruction[gate])
            for alt, p_alt, vec in alt_vectors.get(m, []):
                loc = f"{name} {qudits} {alt} @{instr}#0 p={_g17(p_alt)}"
                i = where.get((m, vec)) if vec else None
                prov.setdefault(i, []).append(loc)
        if not prov[None]:
            del prov[None]
    return out, prov


def provenance_text(prov: dict) -> str:
    """xtim's `# provenance` comments for the lines of a file, `# provenance none:` last."""
    out = [f"# provenance line {i}: " + " | ".join(locs) for i, locs in sorted((k, v) for k, v in prov.items()
                                                                              if k is not None)]
    if prov.get(None):
        out.append("# provenance none: " + " | ".join(prov[None]))
    return "\n".join(out) + ("\n" if out else "")

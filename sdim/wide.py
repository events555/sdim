"""Arbitrary-precision Clifford detector shifts for dimension sweeps.

`compile_sampler` reads a Circuit as a template, not as a model already
reduced modulo its original dimension. Use explicit signs (CNOT_INV,
rec[-1] - rec[-2]), not identities that hold only for qubits. Use
sdim.dem instead when the dimension fits the fixed-width kernels.
"""

from bisect import bisect_right
from collections import defaultdict
from contextlib import nullcontext
from itertools import accumulate, chain, repeat
import operator
from random import Random
import threading

import numpy as np

from .circuit import Circuit, _OperationStore, _run_lock_of, operations_of
from .dem import _LINEAR_SOURCE, _linear_terms, _raise_random_targets
from .pauli_channel import STAR, _is_stored_form, canonical_pauli_probs


_SCALE = 1 << 128
_RADIX = 1024


def _gap_table(n, num, den):
    """Lower bounds on P(first hit within k sites), one table per base-1024 digit."""
    if n < 256 or num * 64 > den:
        return ()
    tables = []
    step = _SCALE * num // den
    while n:
        # Join two disjoint intervals: P(A or B) = P(A) + (1-P(A))*P(B).
        cdf = 0
        row = []
        for _ in range(min(n, _RADIX - 1)):
            cdf += (_SCALE - cdf) * step >> 128
            row.append(cdf)
        tables.append(row)
        step = cdf + (((_SCALE - cdf) * step) >> 128)
        n //= _RADIX
    return tables[::-1]


def _resolve_gap(rng, u, hi, num, den):
    """Invert a geometric CDF in [0, hi], refining the same uniform fraction."""
    lo, bits = 0, 64
    while lo < hi:
        k = (lo + hi + 1) // 2
        # Round survival upwards after each product. The error is less
        # than 2*k units (k leaves and k-1 products, all factors <= 1).
        scale = 1 << bits
        survival = scale
        for digit in bin(k)[2:]:
            survival = (survival * survival + scale - 1) >> bits
            if digit == "1":
                survival -= survival * num // den
        lower = scale - survival
        if u < lower:
            hi = k - 1
        elif u >= lower + 2 * k or bits >= k * (den.bit_length() - 1):
            lo = k
        else:
            u = (u << 64) | rng.getrandbits(64)
            bits += 64
    return lo


def _hits(rng, n, numerator, denominator, table):
    """Independent Bernoulli trials with an exact dyadic probability."""
    if numerator == denominator:
        yield from range(n)
        return
    if table:
        start = 0
        while start < n:
            u = rng.getrandbits(64)
            top = ((u + 1) << 64) - 1
            if top < table[-1][-1]:
                gap = bisect_right(table[-1], top)
                cdf = table[-1][gap - 1] if gap else 0
            else:
                gap = cdf = 0
                for row in table:
                    # Largest digit whose combined lower bound is <= top.
                    limit = top if not cdf else (((top + 1 - cdf) << 128) - 1) // (_SCALE - cdf)
                    digit = bisect_right(row, limit)
                    gap = gap * _RADIX + digit
                    if digit:
                        cdf += (_SCALE - cdf) * row[digit - 1] >> 128
            # The next threshold exceeds the entire bucket. Check that
            # this one is below it even with all rounding errors included.
            if cdf + 2 * gap > u << 64:
                gap = _resolve_gap(rng, u, min(gap, n - start), numerator, denominator)
            start += gap
            if start >= n:
                return
            yield start
            start += 1
        return
    # Compare 4096 independent binary fractions to p in parallel. Only
    # equal prefixes need the next bit. Equality at the last bit loses.
    for start in range(0, n, 4096):
        size = min(4096, n - start)
        equal = (1 << size) - 1
        below = 0
        bit = denominator >> 1
        while equal and bit:
            ones = rng.getrandbits(size)
            if numerator & bit:
                below |= equal & ~ones
                equal &= ones
            else:
                equal &= ~ones
            bit >>= 1
        while below:
            low = below & -below
            yield start + low.bit_length() - 1
            below ^= low


def _channel(name, params, q, tables):
    if params.get("prob_dist") is not None:
        raise ValueError("A dense prob_dist depends on the template dimension. Use prob or pauli_probs.")
    if "pauli_probs" in params:
        table = params["pauli_probs"]
        arity = 2 if name == "N2" else 1
        # Gates that share a table read it once per compile. A table in the stored form at q is
        # read as it is, without listing it in the registry of pauli_channel, where it stays
        # listed for the template's dimension.
        law = tables.get((id(table), arity))
        if law is None:
            entries = table if _is_stored_form(table, q, arity) else canonical_pauli_probs(table, q, arity)
            weights = [p.as_integer_ratio() for p in entries.values()]
            denom = max((b for _, b in weights), default=1)
            ends = tuple(accumulate(a * (denom // b) for a, b in weights))
            law = tables[id(table), arity] = (ends[-1] if ends else 0), denom, ends, tuple(entries)
        return law
    p = float(params["prob"])
    if not 0 <= p <= 1:
        raise ValueError(f"{name} needs a probability between 0 and 1")
    return (*p.as_integer_ratio(), (), ())


def _add(dst, src, scale, q, minus_one):
    for t, v in src.items():
        # Signed unit responses need no full-width product or division by q.
        if scale == 1:
            term = v
        elif v == 1:
            term = scale
        elif v == minus_one:
            term = q - scale
        elif scale == minus_one:
            term = q - v
        else:
            term = (scale * v) % q
        value = dst.get(t)
        if value is None:
            if term:
                dst[t] = term
            continue
        value += term
        if value >= q:
            value -= q
        if value:
            dst[t] = value
        else:
            dst.pop(t, None)


def _blocks(ops, reverse=False):
    if type(ops) is _OperationStore:
        for controls, targets, _, kind, params, _, _, name in reversed(ops._tuples()) if reverse else ops._tuples():
            yield name, params, controls, targets if kind & 2 else None
    else:
        for op in reversed(ops) if reverse else ops:
            yield op.name, op.params, (op.qudit_index,), (op.target_index,)


def _record_incidence(ops, n, q, minus_one):
    records, annotations = [], [[], []]
    # The bounds of sdim.dem for N1 'f' and 'p' (rank 1), N1 'd' (rank 2) and N2 (rank 4), which
    # are 1.0 in floating point beyond 64 bits.
    full = {k: 1.0 - 1 / q ** k if q.bit_length() <= 64 else 1.0 for k in (1, 2, 4)}
    ir_index = 0
    for name, params, controls, targets in _blocks(ops):
        first, ir_index = ir_index, ir_index + (0 if name == "I" else len(controls))
        if name == "N2" and "pauli_probs" not in params and params.get("prob_dist") is None and controls:
            p = float(params.get("prob", 0.0))
            if p / full[4] > 1.0 + 1e-12:
                q0, q1 = controls[0], targets[0]
                q0 = q0 + n if -n <= q0 < 0 else q0
                q1 = q1 + n if -n <= q1 < 0 else q1
                raise ValueError(f"N2@{first}:q{q0},q{q1}: prob={p} is above the fully mixing value {full[4]}. "
                                 "The compact DEM can only represent noise up to full mixing.")
        if name == "N1" and "pauli_probs" not in params:
            # Checked in circuit order and named as sdim.dem names the first bad gate.
            channel = params.get("noise_channel", params.get("channel", "d"))
            p = float(params.get("prob", 0.0))
            bound = full[2 if channel == "d" else 1]
            if channel in ("d", "f", "p") and p / bound > 1.0 + 1e-12 and controls:
                q0 = controls[0]
                q0 = q0 + n if -n <= q0 < 0 else q0
                raise ValueError(f"N1[{channel}]@{first}:q{q0}: prob={p} is above the fully mixing value {bound}. "
                                 "The compact DEM can only represent noise up to full mixing.")
        if name in ("M", "M_X"):
            records.extend({} for _ in controls)
        elif name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            expr = params.get("expr")
            terms = (0, False, (), ()) if expr == "0" else None
            if isinstance(expr, str) and _LINEAR_SOURCE.fullmatch(expr):
                terms = _linear_terms(expr, q)
            if terms is None:
                raise ValueError(f"Expected a signed sum of record terms with consistent indexing, got {expr!r}")
            needed, shifted, indices, values = terms
            if needed > len(records):
                raise ValueError(f"Not enough measurements for {expr!r}")
            offset = len(records) - needed if shifted else 0
            # Share one full-width -1 across all signed checks.
            values = tuple(minus_one if v == minus_one else v for v in values)
            annotations[name == "LOGICAL_OBSERVABLE"].append((offset, indices, values))
    nd, no = map(len, annotations)
    for target, (offset, indices, values) in enumerate(chain(*annotations)):
        for i, v in zip(indices, values):
            records[offset + i][target] = v
    return records, nd, no


def _backward_ops(ops, q):
    # The circuit keeps the params, and so the tables, alive for the whole compile.
    tables = {}
    for name, params, controls, targets in _blocks(ops, reverse=True):
        if name in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE") or len(controls) == 0:
            continue
        law = _channel(name, params, q, tables) if name in ("N1", "N2") else None
        for a, b in zip(reversed(controls), reversed(targets) if targets is not None else repeat(None)):
            yield name, params, a, b, law


def _compile(ops, n, q):
    minus_one = q - 1
    records, nd, no = _record_incidence(ops, n, q, minus_one)

    def combine(a, b, scale):
        # A noise location retains its maps. Never change a retained map in place.
        if not b:
            return a
        if not a and scale == 1:
            return b
        out = a.copy()
        _add(out, b, minus_one if scale == -1 else scale, q, minus_one)
        return out

    def index(i):
        i = operator.index(i)
        if not -n <= i < n:
            raise IndexError(f"qudit {i} outside a circuit with {n} qudits")
        return i % n

    # Sparse transpose of the frame rules in dem._backward_kernel, with
    # Python integers for both the residues and intermediate products.
    groups = defaultdict(list)
    x, z = defaultdict(dict), defaultdict(dict)
    for g, params, a, b, law in _backward_ops(ops, q):
        a = index(a)
        if g in ("N2", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            b = index(b)
            if a == b:
                raise ValueError(f"{g} needs two different qudits")
        sign = -1 if g.endswith("_INV") else 1
        if g in ("N1", "N2"):
            if g == "N2":
                maps = (x[a], z[a], x[b], z[b])
            elif "pauli_probs" in params or params["noise_channel"] == "d":
                maps = (x[a], z[a])
            elif params["noise_channel"] in ("f", "p"):
                maps = (x[a] if params["noise_channel"] == "f" else z[a],)
            else:
                raise ValueError(f"Unknown N1 noise channel {params['noise_channel']!r}")
            if law[0] and any(maps):
                groups[law].append(maps)
        elif g in ("CNOT", "CNOT_INV"):
            x[a] = combine(x[a], x[b], sign)
            z[b] = combine(z[b], z[a], -sign)
        elif g in ("CZ", "CZ_INV"):
            x[a] = combine(x[a], z[b], sign)
            x[b] = combine(x[b], z[a], sign)
        elif g == "SWAP":
            x[a], x[b], z[a], z[b] = x[b], x[a], z[b], z[a]
        elif g in ("H", "H_INV"):
            x[a], z[a] = combine({}, z[a], sign), combine({}, x[a], -sign)
        elif g in ("P", "P_INV"):
            x[a] = combine(x[a], z[a], sign)
        elif g == "MUL":
            scalar = int(params.get("a", params.get("scalar")))
            k = scalar % q
            try:
                inverse = pow(k, -1, q)
            except ValueError:
                raise ValueError(f"MUL scalar {scalar} is not coprime with the dimension {q}.") from None
            x[a], z[a] = combine({}, x[a], k), combine({}, z[a], inverse)
        elif g in ("M", "M_X", "RESET"):
            keep, discard = (z, x) if g == "M_X" else (x, z)
            if discard[a]:
                _raise_random_targets(sorted(discard[a]), nd)
            keep[a] = {} if g == "RESET" else combine(keep[a], records.pop(), 1)
        elif g not in ("I", "X", "X_INV", "Z", "Z_INV"):
            raise ValueError(f"Unsupported gate {g} in a Clifford detector template")
    for response in z.values():
        if response:
            _raise_random_targets(sorted(response), nd)
    return nd, no, dict(groups)


def _shot_count(shots) -> int:
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"cannot draw {shots} shots")
    return shots


class WideSampler:
    """Compiled shifts relative to the noiseless detector and observable values.

    Consecutive calls continue one stream. Calls from several threads take
    turns: a `sample` call draws all its rows while no other call draws, and
    an `iter_sparse` iterator draws each row while no other call draws, so
    the rows of iterators read at the same time interleave, whole, in the
    order they are read. A sampler cannot be copied or pickled (copy.copy,
    copy.deepcopy and pickle raise TypeError), since a copy would return
    the same rows as the original. To sample in several threads or
    processes at once, compile one sampler for each, with its own seed.
    """

    def __init__(self, q, nd, no, groups, seed):
        self._dimension = q
        self._num_detectors = nd
        self._num_observables = no
        self._groups = groups
        self._draws = [(law, sites, _gap_table(len(sites), law[0], law[1]))
                       for law, sites in groups.items()]
        self._rng = Random(seed)
        self._lock = threading.Lock()

    def __reduce_ex__(self, protocol):
        # copy.copy, copy.deepcopy and pickle all end up here, since the class has no __copy__ or __deepcopy__.
        raise TypeError("a WideSampler cannot be copied or pickled, since the copy would return the same rows as "
                        "the original; compile one sampler per consumer, each with its own seed")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def num_detectors(self) -> int:
        return self._num_detectors

    @property
    def num_observables(self) -> int:
        return self._num_observables

    def iter_sparse(self, shots: int):
        """Yield (detector dict, observable dict) per shot. Missing entries are zero."""
        return self._locked(self._rows(_shot_count(shots)))

    def _locked(self, rows):
        """The rows of a `_rows` iterator, each drawn with the sampler's lock held, which no yield holds."""
        lock = self._lock
        while True:
            with lock:
                row = next(rows, None)
            if row is None:
                return
            yield row

    def _rows(self, shots: int):
        """The rows of the next shots. The caller holds the lock while it draws them (see `_locked`)."""
        q, rng, nd = self.dimension, self._rng, self.num_detectors
        minus_one = q - 1
        bits = minus_one.bit_length()
        draw = rng.getrandbits
        for _ in range(shots):
            row = {}
            for (num, denom, ends, keys), sites, table in self._draws:
                for i in _hits(rng, len(sites), num, denom, table):
                    maps = sites[i]
                    if ends:
                        key = keys[bisect_right(ends, rng.randrange(num))]
                        for k, response in zip(key, maps):
                            if k and response:
                                if k == STAR:
                                    k = rng.randrange(1, q)
                                _add(row, response, k, q, minus_one)
                        continue
                    # Reject the all-zero tuple, not each zero component.
                    # A nonzero component counts even if its response is empty.
                    nonzero = False
                    while not nonzero:
                        for response in maps:
                            k = draw(bits)
                            while k >= q:
                                k = draw(bits)
                            if k:
                                nonzero = True
                                if response:
                                    _add(row, response, k, q, minus_one)
            yield ({t: v for t, v in row.items() if t < nd},
                   {t - nd: v for t, v in row.items() if t >= nd})

    def sample(self, shots: int) -> tuple[np.ndarray, np.ndarray]:
        """Return dense (detectors, observables) as object arrays of Python ints."""
        shots = _shot_count(shots)
        det = np.zeros((shots, self.num_detectors), dtype=object)
        obs = np.zeros((shots, self.num_observables), dtype=object)
        with self._lock:
            for i, (d, o) in enumerate(self._rows(shots)):
                for t, v in d.items():
                    det[i, t] = v
                for t, v in o.items():
                    obs[i, t] = v
        return det, obs


def compile_sampler(template: Circuit, *, dimension: int, seed: int | None = None) -> WideSampler:
    """Compile a signed Clifford template for integer q >= 2, without a word-size limit.

    Detector expressions must be sums of integer multiples of records, with
    either absolute or relative indices per expression. Gate parameters are
    literal integers, not signed lifts of the template's residues. Noise may
    use prob or pauli_probs. Dense tables and non-Clifford gates are rejected.
    The stream is independent of the fixed-width DEM sampler's stream.
    """
    q = operator.index(dimension)
    if q < 2:
        raise ValueError("dimension must be at least 2")
    with _run_lock_of(template):
        ops = operations_of(template)
        with ops if type(ops) is _OperationStore else nullcontext():
            return WideSampler(q, *_compile(ops, template.num_qudits, q), seed)

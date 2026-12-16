"""Arbitrary-precision Clifford detector shifts for dimension sweeps.

`compile_sampler` reads a Circuit as a template, not as a model already
reduced modulo its original dimension. Use explicit signs (CNOT_INV,
rec[-1] - rec[-2]), not identities that hold only for qubits. Use
sdim.dem instead when the dimension fits the fixed-width kernels.
"""

from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate, chain
import operator
from random import Random

import numpy as np

from .circuit import Circuit, _run_lock_of, operations_of
from .dem import _LINEAR_SOURCE, _linear_terms, _raise_random_targets
from .pauli_channel import STAR, canonical_pauli_probs


def _hits(rng, n, numerator, denominator):
    """Independent Bernoulli trials with an exact dyadic probability."""
    if numerator == denominator:
        yield from range(n)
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


def _channel(op, q):
    params = op.params
    if params.get("prob_dist") is not None:
        raise ValueError("A dense prob_dist depends on the template dimension. Use prob or pauli_probs.")
    if "pauli_probs" in params:
        entries = canonical_pauli_probs(params["pauli_probs"], q, 2 if op.name == "N2" else 1)
        weights = [p.as_integer_ratio() for p in entries.values()]
        denom = max((b for _, b in weights), default=1)
        ends = tuple(accumulate(a * (denom // b) for a, b in weights))
        return (ends[-1] if ends else 0), denom, ends, tuple(entries)
    p = float(params["prob"])
    if not 0 <= p <= 1:
        raise ValueError(f"{op.name} needs a probability between 0 and 1")
    return (*p.as_integer_ratio(), (), ())


def _add(dst, src, scale, q):
    for t, v in src.items():
        # Signed unit responses need no full-width product or division by q.
        if v == 1:
            term = scale
        elif v == q - 1:
            term = -scale
        else:
            term = scale * v
        value = (dst.get(t, 0) + term) % q
        if value:
            dst[t] = value
        else:
            dst.pop(t, None)


def _sum(a, b, scale, q):
    # A noise location retains its maps. Never change a retained map in place.
    if not b:
        return a
    out = a.copy()
    _add(out, b, scale, q)
    return out


def _record_incidence(ops, q):
    records, annotations = [], [[], []]
    for op in ops:
        if op.name in ("M", "M_X"):
            records.append({})
        elif op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            expr = op.params.get("expr")
            terms = (0, False, (), ()) if expr == "0" else None
            if isinstance(expr, str) and _LINEAR_SOURCE.fullmatch(expr):
                terms = _linear_terms(expr, q)
            if terms is None:
                raise ValueError(f"Expected a signed sum of record terms with consistent indexing, got {expr!r}")
            needed, shifted, indices, values = terms
            if needed > len(records):
                raise ValueError(f"Not enough measurements for {expr!r}")
            offset = len(records) - needed if shifted else 0
            annotations[op.name == "LOGICAL_OBSERVABLE"].append((offset, indices, values))
    nd, no = map(len, annotations)
    for target, (offset, indices, values) in enumerate(chain(*annotations)):
        for i, v in zip(indices, values):
            records[offset + i][target] = v
    return records, nd, no


def _compile(ops, n, q):
    records, nd, no = _record_incidence(ops, q)

    def index(i):
        i = operator.index(i)
        if not -n <= i < n:
            raise IndexError(f"qudit {i} outside a circuit with {n} qudits")
        return i % n

    # Sparse transpose of the frame rules in dem._backward_kernel, with
    # Python integers for both the residues and intermediate products.
    groups = defaultdict(list)
    x, z = defaultdict(dict), defaultdict(dict)
    for op in reversed(ops):
        g = op.name
        if g in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE"):
            continue
        a = index(op.qudit_index)
        if g in ("N2", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            b = index(op.target_index)
            if a == b:
                raise ValueError(f"{g} needs two different qudits")
        sign = -1 if g.endswith("_INV") else 1
        if g in ("N1", "N2"):
            if g == "N2":
                maps = (x[a], z[a], x[b], z[b])
            elif "pauli_probs" in op.params or op.params["noise_channel"] == "d":
                maps = (x[a], z[a])
            elif op.params["noise_channel"] in ("f", "p"):
                maps = (x[a] if op.params["noise_channel"] == "f" else z[a],)
            else:
                raise ValueError(f"Unknown N1 noise channel {op.params['noise_channel']!r}")
            law = _channel(op, q)
            if law[0] and any(maps):
                groups[law].append(maps)
        elif g in ("CNOT", "CNOT_INV"):
            x[a] = _sum(x[a], x[b], sign, q)
            z[b] = _sum(z[b], z[a], -sign, q)
        elif g in ("CZ", "CZ_INV"):
            x[a] = _sum(x[a], z[b], sign, q)
            x[b] = _sum(x[b], z[a], sign, q)
        elif g == "SWAP":
            x[a], x[b], z[a], z[b] = x[b], x[a], z[b], z[a]
        elif g in ("H", "H_INV"):
            x[a], z[a] = _sum({}, z[a], sign, q), _sum({}, x[a], -sign, q)
        elif g in ("P", "P_INV"):
            x[a] = _sum(x[a], z[a], sign, q)
        elif g == "MUL":
            k = int(op.params.get("a", op.params.get("scalar"))) % q
            x[a], z[a] = _sum({}, x[a], k, q), _sum({}, z[a], pow(k, -1, q), q)
        elif g in ("M", "M_X", "RESET"):
            keep, discard = (z, x) if g == "M_X" else (x, z)
            if discard[a]:
                _raise_random_targets(sorted(discard[a]), nd)
            keep[a] = {} if g == "RESET" else _sum(keep[a], records.pop(), 1, q)
        elif g not in ("I", "X", "X_INV", "Z", "Z_INV"):
            raise ValueError(f"Unsupported gate {g} in a Clifford detector template")
    for response in z.values():
        if response:
            _raise_random_targets(sorted(response), nd)
    return nd, no, dict(groups)


class WideSampler:
    """Compiled shifts relative to the noiseless detector and observable values."""

    def __init__(self, q, nd, no, groups, seed):
        self._dimension = q
        self._num_detectors = nd
        self._num_observables = no
        self._groups = groups
        self._rng = Random(seed)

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
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        q, rng, nd = self.dimension, self._rng, self.num_detectors
        for _ in range(shots):
            row = {}
            for (num, denom, ends, keys), sites in self._groups.items():
                for i in _hits(rng, len(sites), num, denom):
                    maps = sites[i]
                    if ends:
                        key = keys[bisect_right(ends, rng.randrange(num))]
                        coeffs = [rng.randrange(1, q) if k == STAR else k for k in key]
                    else:
                        while True:
                            coeffs = [rng.randrange(q) for _ in maps]
                            if any(coeffs):
                                break
                    for k, response in zip(coeffs, maps):
                        if k:
                            _add(row, response, k, q)
            yield ({t: v for t, v in row.items() if t < nd},
                   {t - nd: v for t, v in row.items() if t >= nd})

    def sample(self, shots: int) -> tuple[np.ndarray, np.ndarray]:
        """Return dense (detectors, observables) as object arrays of Python ints."""
        shots = operator.index(shots)
        det = np.zeros((shots, self.num_detectors), dtype=object)
        obs = np.zeros((shots, self.num_observables), dtype=object)
        for i, (d, o) in enumerate(self.iter_sparse(shots)):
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
        return WideSampler(q, *_compile(ops, template.num_qudits, q), seed)

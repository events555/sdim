# fuzz-dem preamble: executed at the start of every case (and pasted into every reproducer).
# It imports sdim's DEM classes and defines pure helpers that use only the standard library and
# NumPy (no sdim code), so they compute the same thing in every environment.
import copy
import math
import os
import pickle
import random as _random_mod
import re
import tempfile

import numpy as np
import sdim
import sdim.dem
from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism, FiredMechanisms, PauliTable, SparseDetectors

_tmp = tempfile.mkdtemp(prefix="fuzzdem-")


def _strip(s):
    return re.sub(r" at 0x[0-9a-fA-F]+", "", s)


def _mechs(dem):
    out = []
    for m in dem.mechanisms:
        t = None if m.table is None else (m.table.num_coords, np.asarray(m.table.coefficients).tolist(),
                                          [float(v) for v in np.asarray(m.table.probabilities)])
        out.append((m.probability, [dict(g) for g in m.generators], m.source, t))
    return out


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (type(a).__name__, type(b).__name__, np.asarray(a).dtype.str, np.asarray(b).dtype.str,
                np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return tuple(_same(x, y) for x, y in zip(a, b))
    return a == b


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def _exact(dem):
    """
    Exact P(value == 0) of each detector and observable of `dem`, from its mechanisms (independent;
    a subgroup mechanism that fires adds a uniform element of its subgroup, so at prime d it makes
    every target it touches uniform; a table mechanism adds row k with probability probabilities[k]).
    None when the law is not computable here (composite d, invalid probabilities or targets).
    """
    try:
        d = int(dem.dimension)
        nd, no = int(dem.num_detectors), int(dem.num_observables)
    except Exception:
        return None
    nt = nd + no
    if not _is_prime(d) or nt > 4096 or len(dem.mechanisms) > 20000 or dem.approximate:
        return None
    keep = [1.0] * nt
    pmfs = [None] * nt
    for m in dem.mechanisms:
        try:
            p = float(m.probability)
        except Exception:
            return None
        if not (p >= 0.0) or math.isinf(p):
            return None
        gens = m.generators
        touched = {}
        for j, g in enumerate(gens):
            for t, c in g.items():
                t, c = int(t), int(c)
                if not (0 <= t < nt):
                    return None
                if c % d:
                    touched.setdefault(t, {})[j] = c % d
        if m.table is None:
            if p >= 1.0:
                p = 1.0
            for t in touched:
                keep[t] *= 1.0 - p
            continue
        coeffs = np.asarray(m.table.coefficients)
        probs = [float(v) for v in np.asarray(m.table.probabilities)]
        if coeffs.ndim != 2 or coeffs.shape[0] != len(probs) or coeffs.shape[1] != len(gens):
            return None
        if any(not (v >= 0.0) for v in probs) or abs(math.fsum(probs) - p) > 1e-12 or p > 1.0:
            return None
        for t, cs in touched.items():
            pmf = {0: 1.0 - math.fsum(probs)}
            for k, pk in enumerate(probs):
                v = sum(int(coeffs[k, j]) * c for j, c in cs.items()) % d
                pmf[v] = pmf.get(v, 0.0) + pk
            old = pmfs[t]
            if old is None:
                pmfs[t] = pmf
            else:
                new = {}
                for a, pa in old.items():
                    for b, pb in pmf.items():
                        s = (a + b) % d
                        new[s] = new.get(s, 0.0) + pa * pb
                if len(new) > 5000:
                    return None
                pmfs[t] = new
    out = []
    for t in range(nt):
        z = 1.0 if pmfs[t] is None else pmfs[t].get(0, 0.0)
        out.append(keep[t] * z + (1.0 - keep[t]) / d)
    return out


def _syn(seed, shots, nd, d, density):
    """Random syndromes (int64, shots x nd): each entry non-zero with probability `density`."""
    r = _random_mod.Random(seed)
    a = np.zeros((shots, nd), dtype=np.int64)
    for s in range(shots):
        for j in range(nd):
            if r.random() < density:
                a[s, j] = r.randrange(1, d) if d < 2 ** 62 else r.randrange(1, 2 ** 62)
    return a


def _fsyn(dem, seed, shots, k):
    """Syndromes of k mechanisms per shot, drawn with random.Random(seed): sum of a_j * generators[j]."""
    r = _random_mod.Random(seed)
    d, nd = int(dem.dimension), int(dem.num_detectors)
    a = np.zeros((shots, nd), dtype=np.int64)
    mechs = dem.mechanisms
    for s in range(shots):
        if not mechs:
            continue
        row = [0] * nd
        for _ in range(k):
            m = mechs[r.randrange(len(mechs))]
            for g in m.generators:
                c = r.randrange(d) if d < 2 ** 62 else r.randrange(2 ** 62)
                for t, v in g.items():
                    t = int(t)
                    if 0 <= t < nd:
                        row[t] = (row[t] + c * int(v)) % d
        a[s] = row
    return a

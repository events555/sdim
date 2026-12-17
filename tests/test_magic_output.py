"""
Exact output fidelity (section 22 of `sdim/tableau/MAGIC.md`).

The reference code of `tests/_magic_output_reference.py` against the dense statevector: per fault
and per record outcome, the fidelity of the output register with its noiseless state.
"""

import random

import numpy as np
import pytest

from sdim import Circuit

from . import _magic_output_reference as ref
from . import _statevector as sv

ONE = ["H", "H_INV", "P", "P_INV", "X", "Z"]
TWO = ["CNOT", "CZ", "SWAP", "CNOT_INV"]


def _random_circuit(rng, d, n, out, length):
    c = Circuit(n, d)
    for q in range(n):
        if rng.random() < 0.6:
            c.add_gate("H", q)
    for _ in range(length):
        r = rng.random()
        if r < 0.3:
            c.add_gate(rng.choice(["T", "T_INV"]), rng.randrange(n))
        elif r < 0.55:
            c.add_gate(rng.choice(ONE), rng.randrange(n))
        elif r < 0.8:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        else:
            rest = [q for q in range(n) if q not in out]
            if rest:
                c.add_gate(rng.choice(["M", "M_X", "RESET", "M"]), rng.choice(rest))
    return c


def _strict(c, out):
    from sdim.magic import MagicCircuitError
    try:
        ref._analyze(c, compress=False, check=False, chains=False)
    except MagicCircuitError:
        return False
    try:
        return ref.noiseless_output(c, out) is not None
    except ValueError:
        return False


def _compare(c, out, locs, undo, gens, d, multiset=False):
    R = ref.Rows(c, out, locs)
    M = ref.Model(R, undo, gens)
    phi = ref.noiseless_output(c, out)
    for loc in range(len(locs)):
        for x in range(d):
            for z in range(d):
                if not (x or z):
                    continue
                mine, _ = M.law([(loc, x, z)])
                got = sv_law = ref.sv_law(c, out, phi, [sv.Fault(locs[loc][0], locs[loc][1], x, z)])
                if multiset:
                    def collect(law):
                        acc = {}
                        for p, f in law.values():
                            acc[round(f, 9)] = acc.get(round(f, 9), 0.0) + p
                        return {k: round(v, 9) for k, v in acc.items() if v > 1e-12}
                    assert collect(mine) == collect(got)
                    continue
                for k in set(sv_law) | set(mine):
                    p1, f1 = mine.get(k, (0.0, None))
                    p2, f2 = got.get(k, (0.0, None))
                    assert abs(p1 - p2) < 1e-9, (k, p1, p2)
                    if p2 > 1e-12:
                        assert abs(f1 - f2) < 1e-9, (k, f1, f2)


def test_reference_t_state_with_faults_before_and_after_the_gate():
    d = 5
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    R = ref.Rows(c, [0], [])
    undo = ref.localize2(R)
    ok, gens, why = ref.verify(R, undo)
    assert ok, why
    _compare(c, [0], [(0, 0), (1, 0)], undo, gens, d)


@pytest.mark.parametrize("d,seed,count", [(5, 2, 6), (7, 3, 3), (3, 4, 6)])
def test_reference_matches_the_statevector_on_random_strict_circuits(d, seed, count):
    rng = random.Random(seed)
    found = tries = 0
    while found < count and tries < 20000:
        tries += 1
        n = rng.choice([2, 3])
        out = sorted(rng.sample(range(n), rng.choice([1, 1, 2]) if n == 3 else 1))
        c = _random_circuit(rng, d, n, out, rng.randrange(5, 11))
        if not any(op.name in ("T", "T_INV") for op in c.operations):
            continue
        if not any(op.name in ("M", "M_X") for op in c.operations):
            continue
        if not _strict(c, out):
            continue
        R = ref.Rows(c, out, [])
        undo = ref.localize2(R)
        ok, gens, _ = ref.verify(R, undo)
        if not ok:
            continue
        found += 1
        locs = sorted(rng.sample([(t, q) for t in range(-1, len(c.operations)) for q in range(n)], 2))
        # At q = 3 the constant of a random record lives mod 9, so the reference compares the law of F only.
        _compare(c, out, locs, undo, gens, d, multiset=(d == 3))
    assert found == count
    assert np.isfinite(tries)

"""
Line probabilities of rank k >= 2 against bc3bd5d and the exact value (audit finding A2, WP7).

    python benchmarks/compat/line_probability_sweep.py dump OUT.json     # in each installed sdim
    python benchmarks/compat/line_probability_sweep.py compare OLD.json NEW.json

The inputs are the 18 of tests/test_line_probability_rank1.py::test_higher_ranks_keep_the_formula and
3000 random ones (seed 20261214): p uniform in [0, 0.5), q in {2, 3, 5, 7, 65537, 1000003}, k in {2, 3}.
`compare` counts the inputs whose values differ, by how many ulps, and the error of each side in ulps of
the exact value 1 - (1 - p) ** (q ** (1 - k)) (mpmath, 300 bits).
"""

from __future__ import annotations

import json
import random
import sys


def inputs():
    out = [(p, q, k) for q in (2, 3, 65537) for p in (0.43276706790505337, 0.01, 0.3) for k in (2, 3)]
    rng = random.Random(20261214)
    for _ in range(3000):
        out.append((rng.random() * 0.5, rng.choice((2, 3, 5, 7, 65537, 1000003)), rng.choice((2, 3))))
    return out


def main(argv):
    if argv[0] == "dump":
        from sdim.dem import line_probability
        values = [line_probability(p, q, k).hex() for p, q, k in inputs()]
        json.dump({"inputs": [(p.hex(), q, k) for p, q, k in inputs()], "values": values}, open(argv[1], "w"))
        return 0
    import math

    import mpmath
    mpmath.mp.prec = 300
    old, new = (json.load(open(path)) for path in argv[1:3])
    assert old["inputs"] == new["inputs"]
    differ, gap, worse = 0, {}, 0
    err_new, err_old, off_new, off_old = [], [], 0, 0
    for (p, q, k), a, b in zip(inputs(), old["values"], new["values"]):
        a, b = float.fromhex(a), float.fromhex(b)
        exact = -mpmath.expm1(mpmath.mpf(q) ** (1 - k) * mpmath.log1p(-mpmath.mpf(p)))
        nearest = float(exact)
        ulp = math.ulp(nearest)
        e_old, e_new = float((a - exact) / ulp), float((b - exact) / ulp)
        err_old.append(abs(e_old))
        err_new.append(abs(e_new))
        off_old += a != nearest
        off_new += b != nearest
        if a != b:
            differ += 1
            n = round(abs(a - b) / math.ulp(min(a, b)))
            gap[n] = gap.get(n, 0) + 1
            worse += abs(e_new) > abs(e_old)
    total = len(inputs())
    print(f"inputs {total}: values differ in {differ} ({100 * differ / total:.1f}%), by ulps {sorted(gap.items())}")
    print(f"new farther from exact than old in {worse} of them")
    print(f"max |error| in ulps of the exact value: new {max(err_new):.3f}, old {max(err_old):.3f}")
    print(f"not correctly rounded: new {off_new}, old {off_old}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

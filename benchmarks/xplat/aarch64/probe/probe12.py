"""
Reproducer for the per-platform float -> int64 conversion in shepherd's `certify` (numba) and sdim's
native `decode_certify` (decode_tables.cpp `to_int64`), for weights whose `weight * scale` is NaN or
outside int64.

  python -P probe12.py <checkout>

Uses the helpers of shepherd/tests/test_pymatching_batch.py: the first seeded `random_graph` whose
tables have an odd cycle below _INF (observables not a coboundary), so that a shot without events in
`ties` is certified when 2 * round(weight * scale) < cycle. Two blocks of shots, the same weights in
each: no events (certified whatever the weight), and two events on nodes outside `ties` (the weight
check decides first). Prints the numba and native flags, and numba's `np.int64(np.round(x))` of each
`weight * scale`. Run it on x86_64 and aarch64 and compare the lines.
"""

import platform
import sys

import numpy as np

sys.path.insert(0, sys.argv[1] + "/shepherd/tests")

import numba  # noqa: E402

import test_pymatching_batch as T  # noqa: E402
from shepherd.decoders._certify import _INF, certify  # noqa: E402


@numba.njit(cache=False)
def numba_int64_of_round(x):
    out = np.empty(x.shape[0], dtype=np.int64)
    for i in range(x.shape[0]):
        out[i] = np.int64(np.round(x[i]))
    return out


def weight_checked_tables():
    """The first seeded random graph (shepherd's `random_graph`) whose tables have an odd cycle
    below _INF, so that a shot without events in `ties` is certified by its weight."""
    for kind in ("random", "no-boundary"):
        for seed in range(400):
            graph = T.random_graph(kind, seed)
            native, numba_tables = T.native_and_numba_tables(graph)
            T.assert_identical(native, numba_tables, f"tables {kind} {seed}")
            found = native[0]
            if found is not None and found[9] < _INF:
                return kind, seed, found
    raise SystemExit("no graph with a finite odd cycle")


def main() -> None:
    kernels = T.native_kernels()
    kind, seed, found = weight_checked_tables()
    n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, _, _, ties = found
    print(f"machine {platform.machine()} numpy {np.__version__} numba {numba.__version__}")
    print(f"graph random_graph({kind!r}, {seed}): n={n} scale={scale!r} cycle={cycle} INF={_INF}")
    two63 = 2.0 ** 63
    cases = {
        "2^63/scale": two63 / scale,
        "below 2^63/scale": np.nextafter(two63, 0.0) / scale,
        "2^64/scale": 2.0 ** 64 / scale,
        "-2^63/scale": -two63 / scale,
        "-2^64/scale": -(2.0 ** 64) / scale,
        "1e300": 1e300,
        "-1e300": -1e300,
        "+inf": np.inf,
        "-inf": -np.inf,
        "nan": np.nan,
        "0": 0.0,
        "1/scale": 1.0 / scale,
        "(cycle/2-1)/scale": (cycle // 2 - 1) / scale,
        "(cycle/2)/scale": (cycle // 2) / scale,
    }
    weights = np.array(list(cases.values()), dtype=np.float64)
    free = [x for x in range(n) if not (int(ties[x >> 6]) >> (x & 63)) & 1]
    with np.errstate(all="ignore"):
        wt = weights * scale
        conv = numba_int64_of_round(wt)
    flags = {}
    for label, events in (("no events", []), (f"events at nodes {free[:2]} (not ties)", free[:2])):
        words = np.zeros((len(weights), len(ties)), dtype=np.uint64)
        for x in events:
            words[:, x >> 6] |= np.uint64(1) << np.uint64(x & 63)
        with np.errstate(all="ignore"):
            ok_numba = certify(words, n, weights, scale, head, wide, shift, ball_ptr, ball_node, ball_dist,
                               radius, cycle, ties)
            ok_native = kernels["decode_certify"](words, n, weights, scale, head, wide, shift, ball_ptr,
                                                  ball_node, ball_dist, radius, int(cycle), ties)
        flags[label] = (ok_numba, ok_native)
    for i, name in enumerate(cases):
        cells = " | ".join(f"numba={bool(a[i])} native={bool(b[i])}" for a, b in flags.values())
        print(f"{name:>18}: weight*scale={wt[i]!r:>24} numba int64(round)={int(conv[i]):>21} | {cells}")
    print("columns:", " | ".join(flags))
    print("native == numba:", all(bool(np.array_equal(a, b)) for a, b in flags.values()))


if __name__ == "__main__":
    main()

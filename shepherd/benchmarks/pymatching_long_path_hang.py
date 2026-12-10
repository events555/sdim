"""
A graph on which PyMatching 2.4.0's `Matching.decode` does not return. It uses PyMatching alone.

    python benchmarks/pymatching_long_path_hang.py          # 5 s timeout per case
    python benchmarks/pymatching_long_path_hang.py 30       # or another timeout

The graph is a path 0 - 1 - ... - (n - 1) with one boundary edge, at node 0, and the same weight
on every edge. The syndrome is a single defect at node k, so the only matching is the path from k
to the boundary. Every weight is positive and finite, no two edges join the same nodes, and the
one component has a boundary edge, so the graph is valid.

Measured with PyMatching 2.4.0 (each case in its own process):
- n = 400, k = 169: decode does not return for weights 5.700443573390687, 5.7, 4.59511985013459
  and 0.1. It returns at once for 1.0, 2.0, 5.0, 6.0 and 1000.0.
- weight 5.700443573390687, n = 400: it returns for k = 1, 10 and 50, and hangs for k = 100 and
  169. n does not matter as long as k < n.

The "pymatching_keppens" decoder met this on a DEM with d = 3, 400 detectors, one boundary line
{0: 1, observable: 1} and lines {t: 1, t + 1: 2}: its graph is two such chains of 400 nodes with
weight log((1 - q) / q) at q = 0.01 / 3, and a shot with one defect at detector 169 (value 2)
needs a path of 170 edges to the boundary. Each case runs in a subprocess with a timeout, so
this script never hangs itself. It is not part of the test suite.
"""

from __future__ import annotations

import subprocess
import sys

DECODE = """
import sys
import numpy as np
import pymatching
n, k, w = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
m = pymatching.Matching()
m.add_boundary_edge(0, weight=w)
for i in range(n - 1):
    m.add_edge(i, i + 1, weight=w)
syndrome = np.zeros(n, dtype=np.uint8)
syndrome[k] = 1
m.decode(syndrome)
"""

CASES = [(400, 169, 5.700443573390687), (400, 169, 5.7), (400, 169, 0.1), (400, 169, 1.0),
         (400, 169, 6.0), (400, 50, 5.700443573390687), (400, 100, 5.700443573390687)]


def decodes(n: int, k: int, weight: float, timeout: float) -> str:
    """Decodes one case in a fresh process: "returns", "raises" or "does not return"."""
    try:
        result = subprocess.run([sys.executable, "-c", DECODE, str(n), str(k), repr(weight)],
                                capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"does not return within {timeout:g} s"
    return "returns" if result.returncode == 0 else "raises: " + result.stderr.strip()[-200:]


def main() -> None:
    import pymatching

    timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    print(f"pymatching {pymatching.__version__}")
    for n, k, weight in CASES:
        print(f"path of {n} nodes, defect at {k}, weight {weight!r}: "
              f"{decodes(n, k, weight, timeout)}", flush=True)


if __name__ == "__main__":
    main()

"""
Rank >= 2 line probabilities without the correctly rounded steps (audit finding A2).

MUTANT=glibc: bc3bd5d's -expm1(q ** (1 - k) * log1p(-p)) with the C library.
MUTANT=pow: 1 - (1 - p) ** (q ** (1 - k)).
"""

import math
import os


def pytest_configure(config):
    import sdim.dem as dem

    if os.environ.get("MUTANT", "glibc") == "glibc":
        dem._line_probability = lambda pi, d, k: -math.expm1(float(d) ** (1 - k) * math.log1p(-pi))
    else:
        dem._line_probability = lambda pi, d, k: 1.0 - (1.0 - pi) ** (float(d) ** (1 - k))

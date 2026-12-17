"""
The frame setup reads the pauli_probs tables of a circuit held as a store natively, through
sdim.program._TableRows (see _store_build_ir): the noise model is the one the Python build makes,
and a table that pauli_table_sampler refuses is refused, even after a table of equal keys by ==
was read in an earlier build.
"""

import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import program as P
from sdim._backend import native_available

pytestmark = pytest.mark.skipif(not native_available(), reason="the native store build needs sdim._native")

def test_a_table_changed_in_place_to_a_key_of_bools_is_refused_after_a_cached_build():
    c = Circuit(1, 2)
    table = {(1, 0): 0.1}
    for _ in range(70):         # enough gates for the fused native setup
        c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    random.seed(1)
    np.random.seed(1)
    Program(c).sample_measurements(100)
    # (True, 0) == (1, 0), but pauli_table_sampler refuses a key that holds a bool.
    table.clear()
    table[(True, 0)] = 0.1
    with pytest.raises(ValueError, match="holds True"):
        Program(c).sample_measurements(100)

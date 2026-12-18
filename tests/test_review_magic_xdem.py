"""
Review tests for the DEM export, merging, corrections and carried states of sdim.magic.

Each test states a defect: the input, what is expected and what happens.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_branches import compile_sampler_from_carried_state, input_state_of

from . import _statevector as sv


def _consumer(d, p, gate):
    """
    Four qudits, the carried state on qudit 3. Qudits 0 and 1 are set to 1 and qudit 2 stays 0.

    With `gate="CCZ"` the CCZ on qudits 0, 1, 3 applies Z to the input, and Z_INV undoes it. Then
    TPP_INV about Z3 undoes the T gate of the producer, so the input is |+> and M_X reads 0, except
    when the phase-flip channel fires, which it does with probability p.
    """
    c = Circuit(4, d)
    c.add_gate("X", 0)
    c.add_gate("X", 1)
    if gate == "CCZ":
        c.add_gate("CCZ", [0, 1, 3])
        c.add_gate("Z_INV", 3)
    c.add_gate("TPP_INV", pauli="Z3")
    c.add_gate("N1", 3, prob=p, noise_channel="p")
    c.add_gate("M_X", 3)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


def _by_hand(d, consumer):
    """The composite of section 24.8 written out: the producer's qudit 0 is the consumer's qudit 3."""
    rename = {3: 0, 0: 1, 1: 2, 2: 3}
    c = Circuit(4, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    for op in consumer.operations:
        if op.name == "CCZ":
            c.add_gate("CCZ", [rename[q] for q in op.params["qudits"]])
        elif op.name == "TPP_INV":
            c.add_gate("TPP_INV", pauli="Z0")
        elif op.name == "N1":
            c.add_gate("N1", rename[op.qudit_index], **op.params)
        elif op.name == "DETECTOR":
            c.operations.append(op)
        else:
            c.add_gate(op.name, rename[op.qudit_index])
    return c


@pytest.mark.parametrize("d", (2, 3, 5))
@pytest.mark.parametrize("gate", ("TPP", "CCZ"))
def test_carried_state_consumer_with_ccz_or_tpp(d, gate):
    """
    A consumer with CCZ or TPP gates on a carried state.

    `_copy_ops` in `sdim/_magic_branches.py` renames `qudit_index` and `target_index` only. CCZ,
    TPP, TPP_INV, SPP and SPP_INV keep their qudits in `params` and have no `qudit_index`, so
    `compile_sampler_from_carried_state` and `carried_model` raise KeyError(None) on such a
    consumer. Expected: the sampler of the composite, whose detector is non-zero with probability
    p (the statevector of the composite written by hand says so too). The qudits inside `params`
    must be renamed as well: here the consumer's qudit 3 is the producer's qudit 0.
    """
    p = 0.2
    consumer = _consumer(d, p, gate)
    want = sv.detector_law(_by_hand(d, consumer))
    assert abs(1 - want[0] - p) < 1e-9
    producer = Circuit(1, d)
    producer.add_gate("H", 0)
    producer.add_gate("T", 0)
    state = input_state_of(producer, [0])
    sampler = compile_sampler_from_carried_state(consumer, state, [3], seed=11)
    shots = 20000
    det = np.asarray(sampler.sample(shots)[0])
    fired = float(np.mean(det[:, 0] != 0))
    assert abs(fired - p) < 5 * np.sqrt(p * (1 - p) / shots), fired

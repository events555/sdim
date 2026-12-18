"""
Review of section 24 (parity-columns-2): decisions whose coin a fault removes.

Qudits 0, 1 start in sum_k |k, k + shift>, then T on 0 and T_INV on 1, and the decision reads
X_0 X_1 through rec[0] + rec[1]. The two axes cancel in (24.1), so the decision is a coin
decision, and its coin row zeta' comes only from the b_g term of (24.2) (axis phases 0 and
shift). A fault X_0^shift before the T gates makes the state sum_k |k, k>, where the decision is
deterministic with value z (the Z part of the fault). So the reference r_k of a decision that is
random without noise enters the law.

At q = 3 `_reference_q3` sets r_k = 0 on such a decision and the law is off by one. At q = 5, 7
the law is right, but no test of tests/test_magic_decisions.py sees the b_g terms of (24.2):
flipping the sign of the coin-row term or dropping the 1/2 of the reference passes that file,
and fails this one.
"""
import pytest

from sdim import Circuit
from sdim._magic_decisions import compile_decision_sampler, decision_model

from . import _statevector as sv
from .test_magic_decisions import _same_law, _statevector_law, _totals, _unit_rows


def _circuit(d, shift, p=0.01):
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    for _ in range(shift):
        c.add_gate("X", 1)
    c.add_gate("N1", 0, prob=p)
    for name, q in (("T", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)):
        c.add_gate(name, q)
    return c


@pytest.mark.parametrize("d", (3, 5, 7))
def test_fault_that_fixes_a_coin_decision(d):
    decisions = ["rec[0] + rec[1]"]
    for shift in range(1, d):
        c = _circuit(d, shift)
        dm = decision_model(c, decisions)
        assert dm.classes == ["coin"]
        rows = _unit_rows(c, decisions)
        place = next(i for i, op in enumerate(c.operations) if op.name == "N1")
        for x in range(d):
            for z in range(d):
                fs = ((0, x, z),) if x or z else ()
                F, chain = _totals(rows, fs, d, dm.num_targets)
                law = _statevector_law(c, d, dm.expressions, [sv.Fault(place, 0, x, z)] if fs else [])
                _same_law(law, dm._law(F, chain), d, dm.num_targets)


def test_sampler_at_q3_with_x_faults():
    """The sampler shows it too: X_0^a with probability 1/2 (a uniform in 1, 2) puts mass 1/2 on value 0."""
    import numpy as np
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("X", 1)
    c.add_gate("N1", 0, prob=0.5, noise_channel="f")
    for name, q in (("T", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)):
        c.add_gate(name, q)
    _, _, dec = compile_decision_sampler(c, ["rec[0] + rec[1]"], seed=5).sample(60_000)
    # Exact law: P(0) = 1/2, P(1) = P(2) = 1/4.
    assert abs(np.mean(dec[:, 0] == 0) - 0.5) < 0.02

"""Arbitrary-precision detector shifts, checked against the fixed-width compiler and closed forms."""

from collections import Counter

import numpy as np
import pytest

from sdim import Circuit, wide
from sdim.dem import compile_unit_responses
from tests.test_dem_backward import mul_circuit


@pytest.mark.parametrize("q", [2, 5, 2**31 - 1])
def test_unit_faults_match_clifford_compiler(q):
    def freeze(maps):
        return tuple(tuple(sorted(g.items())) for g in maps)

    circuit = mul_circuit(q, seed=19, depth=80)
    reference = compile_unit_responses(circuit)
    expected = Counter((loc.probability, freeze(loc.responses))
                       for loc in reference.locations if any(loc.responses))
    sampler = wide.compile_sampler(circuit, dimension=q)
    actual = Counter((num / den, freeze(maps))
                     for (num, den, _, _), sites in sampler._groups.items() for maps in sites)
    assert expected == actual


@pytest.mark.parametrize("q", [2**127 - 1, 2**256])
def test_correlated_paulis_multiply_and_cancel_beyond_int64(q):
    c = Circuit(2, 5)
    c.add_gate("N2", 0, 1, pauli_probs={"X,X2": 1.0})
    c.add_gate("MUL", 0, a=2**100 + 1)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("SWAP", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0] + rec[1]")
    c.add_gate("DETECTOR", expr=f"{2**100}*rec[-2]")
    d, o = wide.compile_sampler(c, dimension=q).sample(3)
    assert d.tolist() == [[(2**100 * (1 - 2**100)) % q]] * 3
    assert o.tolist() == [[2]] * 3


def test_signed_responses_wrap_and_cancel_at_large_dimension():
    q = 2**16384 - 1
    c = Circuit(2, 3)
    c.add_gate("N2", 0, 1, pauli_probs={"X*,I": 1.0})
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("M", [0, 1])
    for expr in ("rec[0]", "rec[1]", "rec[0]+rec[1]", "rec[0]-rec[1]"):
        c.add_gate("DETECTOR", expr=expr)
    for row, _ in wide.compile_sampler(c, dimension=q, seed=13).iter_sparse(32):
        x = row[0]
        assert 0 < x < q and row == {0: x, 1: q - x, 3: 2 * x % q}


def test_depolarizing_excludes_identity_and_covers_every_other_pauli():
    # Two Bell pairs convert each X and Z component into a separate readout.
    c = Circuit(4, 3)
    c.add_gate("H", [0, 1])
    c.add_gate("CNOT", [0, 1], [2, 3])
    c.add_gate("N2", 0, 1, prob=1)
    c.add_gate("CNOT_INV", [0, 1], [2, 3])
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1, 2, 3])
    for i in range(4):
        c.add_gate("DETECTOR", expr=f"rec[{i}]")
    d, _ = wide.compile_sampler(c, dimension=3, seed=3).sample(16000)
    counts = Counter(map(tuple, d))
    assert (0, 0, 0, 0) not in counts and len(counts) == 80
    assert all(120 < n < 280 for n in counts.values())


def test_class_channel_splits_batches_and_preserves_large_residues():
    q = 2**127 - 1
    c = Circuit(2, 3)
    c.add_gate("N2", 0, 1, pauli_probs={"X*,I": 0.25, "I,X*": 0.5})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    sampler = wide.compile_sampler(c, dimension=q, seed=13)
    rows = list(sampler.iter_sparse(11)) + list(sampler.iter_sparse(3989))
    d, o = wide.compile_sampler(c, dimension=q, seed=13).sample(4000)
    assert [(a.get(0, 0), b.get(0, 0)) for a, b in rows] == list(zip(d[:, 0], o[:, 0]))
    assert not any(a and b for a, b in rows)
    assert 900 < np.count_nonzero(d) < 1100 and 1850 < np.count_nonzero(o) < 2150
    assert 2**120 < d.max() < q and 2**120 < o.max() < q


def test_distinct_noise_sites_across_bit_blocks():
    c = Circuit(2, 3)
    for i in range(4101):
        c.add_gate("RESET", 0)
        c.add_gate("N2", 0, 1, pauli_probs={"X,I": 0.75})
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
    d, _ = wide.compile_sampler(c, dimension=2**127 - 1, seed=7).sample(32)
    assert set(d.flatten()) == {0, 1}
    assert 0.72 < np.mean(d) < 0.78
    assert (d.sum(axis=0) > 0).all()
    assert 0.54 < np.mean(d[:, 1:] * d[:, :-1]) < 0.59


def test_non_determinism_checked_at_target_dimension():
    c = Circuit(1, 3)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="3*rec[-1]")
    assert not wide.compile_sampler(c, dimension=3).sample(4)[0].any()
    with pytest.raises(ValueError, match="not deterministic"):
        wide.compile_sampler(c, dimension=2**127 - 1)


def test_no_silent_reinterpretation_of_template_tables_or_expressions():
    c = Circuit(2, 2)
    c.add_gate("N2", 0, 1, prob_dist=[1.0] + [0.0] * 15)
    with pytest.raises(ValueError, match="prob_dist"):
        wide.compile_sampler(c, dimension=2**127 - 1)
    c = Circuit(1, 2)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]**2")
    with pytest.raises(ValueError, match="signed sum"):
        wide.compile_sampler(c, dimension=2**127 - 1)

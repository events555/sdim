"""Arbitrary-precision detector shifts, checked against the fixed-width compiler and closed forms."""

from collections import Counter
import copy
from decimal import Decimal
import pickle
import sys
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from sdim import Circuit, wide
from sdim.dem import DetectorErrorModel, compile_unit_responses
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
    # Two Bell pairs convert each X and Z component into a separate readout. At the fully
    # mixing value 80/81 (prob=1 is refused, as by sdim.dem) every one of the 81 Paulis has
    # probability 1/81. A draw that did not exclude the identity would give it 2/81.
    c = Circuit(4, 3)
    c.add_gate("H", [0, 1])
    c.add_gate("CNOT", [0, 1], [2, 3])
    c.add_gate("N2", 0, 1, prob=80 / 81)
    c.add_gate("CNOT_INV", [0, 1], [2, 3])
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1, 2, 3])
    for i in range(4):
        c.add_gate("DETECTOR", expr=f"rec[{i}]")
    d, _ = wide.compile_sampler(c, dimension=3, seed=3).sample(16000)
    counts = Counter(map(tuple, d))
    assert len(counts) == 81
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


def test_sparse_gaps_resolve_both_sides_of_an_80_bit_boundary():
    # The exact CDF after eight trials is dyadic with 80 fractional bits.
    boundary = ((1 << 80) - 1023**8) << 48
    table = wide._gap_table(4097, 1, 1024)
    for fraction, expected in ((boundary - 1, 7), (boundary, 8)):
        rng = Mock()
        rng.getrandbits.side_effect = divmod(fraction, 1 << 64)
        assert next(wide._hits(rng, 4097, 1, 1024, table)) == expected


def test_sparse_gaps_do_not_round_subnormal_noise_to_zero():
    den = 1 << 1074
    rng = Mock()
    rng.getrandbits.side_effect = [0] * 17 + [(1 << 64) - 1]
    assert list(wide._hits(rng, 1025, 1, den, wide._gap_table(1025, 1, den))) == [0]


def test_very_long_quiet_run_uses_a_single_uniform_draw():
    n, den = 2**41, 2**40
    rng = Mock()
    rng.getrandbits.side_effect = [1 << 63]
    expected = int(Decimal("0.5").ln() / (1 - Decimal(1) / den).ln())
    assert next(wide._hits(rng, n, 1, den, wide._gap_table(n, 1, den))) == expected


def test_sparse_batched_n2_matches_materialized_gates_at_composite_q():
    n, q = 1100, 2**256
    c = Circuit(2 * n, 3)
    a, b = list(range(n)), list(range(n, 2 * n))
    c.add_gate("N2", a, b, pauli_probs={"X*,I": 0.001})
    c.add_gate("CNOT_INV", a, b)
    c.add_gate("M", a + b)
    for i in range(n):
        c.add_gate("DETECTOR", expr=f"rec[{i}]")
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{i + n}]")
    sampler = wide.compile_sampler(c, dimension=q, seed=5)
    rows = list(sampler.iter_sparse(17)) + list(sampler.iter_sparse(239))
    assert len(c.operations) == 6 * n
    assert rows == list(wide.compile_sampler(c, dimension=q, seed=5).iter_sparse(256))
    counts = Counter(t for d, _ in rows for t in d)
    assert 210 < counts.total() < 355 and min(counts) < 76 and max(counts) >= 1024
    for d, o in rows:
        assert o == {t: q - v for t, v in d.items()}
        assert all(0 < v < q for v in d.values())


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


@pytest.mark.parametrize("scalar,q", [(2, 4), (6, 2**256), (5, 5)])
def test_mul_scalar_without_inverse_at_target_dimension_names_the_gate(scalar, q):
    c = Circuit(1, 7)
    c.add_gate("MUL", 0, a=scalar)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match=f"^MUL scalar {scalar} is not coprime with the dimension {q}"):
        wide.compile_sampler(c, dimension=q)


def test_negative_shot_counts_raise_before_drawing():
    c = Circuit(1, 3)
    c.add_gate("N1", 0, noise_channel="f", prob=0.5)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    sampler = wide.compile_sampler(c, dimension=5, seed=3)
    with pytest.raises(ValueError, match=r"^cannot draw -1 shots$"):
        sampler.sample(-1)
    with pytest.raises(ValueError, match=r"^cannot draw -2 shots$"):
        sampler.iter_sparse(-2)
    with pytest.raises(TypeError):
        sampler.iter_sparse(1.0)
    assert sampler.sample(40)[0].tolist() == wide.compile_sampler(c, dimension=5, seed=3).sample(40)[0].tolist()


def _busy_template():
    c = Circuit(2, 3)
    for _ in range(300):
        c.add_gate("N2", 0, 1, prob=0.3)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    return c


def _key(d, o):
    return tuple(sorted(d.items())), tuple(sorted(o.items()))


def _run_threads(work, n):
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)


def test_threads_take_turns_on_whole_calls_and_whole_rows():
    q, calls, size = 2**127 - 1, 6, 25
    c = _busy_template()
    reference = [_key(d, o) for d, o in wide.compile_sampler(c, dimension=q, seed=21).iter_sparse(4 * calls * size)]
    assert len(set(reference)) == len(reference)
    position = {row: i for i, row in enumerate(reference)}
    sampler = wide.compile_sampler(c, dimension=q, seed=21)
    blocks, rows = [], [[] for _ in range(2)]

    def work(i):
        for _ in range(calls):
            if i < 2:
                det, obs = sampler.sample(size)
                blocks.append([_key({0: v} if v else {}, {0: w} if w else {})
                               for v, w in zip(det[:, 0], obs[:, 0])])
            else:
                rows[i - 2].extend(_key(d, o) for d, o in sampler.iter_sparse(size))

    _run_threads(work, 4)
    # Each sample call returns consecutive rows of the stream, and each iter_sparse row is a whole row.
    assert all(r in position for b in blocks + rows for r in b)
    starts = sorted(position[b[0]] for b in blocks)
    for b in blocks:
        assert [position[r] for r in b] == list(range(position[b[0]], position[b[0]] + size))
    for part in rows:
        assert [position[r] for r in part] == sorted(position[r] for r in part)
    drawn = [r for b in blocks for r in b] + rows[0] + rows[1]
    assert sorted(position[r] for r in drawn) == list(range(len(reference)))
    assert len(starts) == 2 * calls


def test_sampler_cannot_be_copied_or_pickled():
    sampler = wide.compile_sampler(_busy_template(), dimension=5, seed=1)
    for clone in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            clone(sampler)


@pytest.mark.parametrize("channel,prob", [("f", 0.9), ("p", 0.7), ("d", 0.95)])
def test_n1_above_full_mixing_is_refused_with_the_dem_message(channel, prob):
    c = Circuit(3, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("TICK")
    c.add_gate("I", 1)
    c.add_gate("X", [1, 2])
    c.add_gate("N1", [-2, 2], noise_channel=channel, prob=prob)
    c.add_gate("M", 1)
    with pytest.raises(ValueError) as expected:
        DetectorErrorModel.from_circuit(c)
    with pytest.raises(ValueError) as error:
        wide.compile_sampler(c, dimension=3)
    assert str(error.value) == str(expected.value)
    assert str(error.value).startswith(f"N1[{channel}]@5:q1: prob={prob} is above the fully mixing value")
    assert len(c.operations) == 9
    with pytest.raises(ValueError) as listed:
        wide.compile_sampler(c, dimension=3)
    assert str(listed.value) == str(expected.value)


def test_full_mixing_bound_follows_the_target_dimension():
    c = Circuit(1, 3)
    c.add_gate("N1", 0, noise_channel="d", prob=0.99)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match=r"^N1\[d\]@0:q0: prob=0.99 is above the fully mixing value 0.979"):
        wide.compile_sampler(c, dimension=7)
    for q in (11, 2**64, 2**127 - 1):
        wide.compile_sampler(c, dimension=q)
    c = Circuit(1, 3)
    c.add_gate("N1", 0, noise_channel="f", prob=1.0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    # As in sdim.dem, a probability within a relative 1e-12 of the bound is read as full mixing.
    with pytest.raises(ValueError, match=r"prob=1.0 is above the fully mixing value 0.9999999990686774\. "):
        wide.compile_sampler(c, dimension=2**30)
    for q in (2**45, 2**60):
        wide.compile_sampler(c, dimension=q)


def test_compiles_check_a_shared_table_once_and_leave_the_registry_alone(monkeypatch):
    from sdim import pauli_channel

    table = pauli_channel.canonical_pauli_probs({"X": 0.01, "X2": 0.02}, 3, 1)
    c = Circuit(1, 3)
    for _ in range(200):
        c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    registered = pauli_channel._VALIDATED.get(id(table))
    assert registered is not None and registered[1] == 3
    checks = []
    stored_form = pauli_channel._is_stored_form

    def counted(*args):
        checks.append(args[1:])
        return stored_form(*args)

    monkeypatch.setattr(pauli_channel, "_is_stored_form", counted)
    monkeypatch.setattr(wide, "_is_stored_form", counted, raising=False)
    q = 2**127 - 1
    rows = [wide.compile_sampler(c, dimension=q, seed=4).sample(300) for _ in range(2)]
    assert checks == [(q, 1)] * 2
    assert pauli_channel._VALIDATED.get(id(table)) == registered
    assert all((a == b).all() for a, b in zip(*rows))
    assert (rows[0][0] == 0).sum() < 300


@pytest.mark.parametrize("q,prob", [(2, 0.99), (3, 1.0)])
def test_n2_above_full_mixing_is_refused_with_the_dem_message(q, prob):
    c = Circuit(3, q)
    c.add_gate("TICK")
    c.add_gate("N2", -1, 0, prob=prob)
    c.add_gate("N1", 1, noise_channel="f", prob=0.9)    # also above full mixing, but later
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError) as expected:
        DetectorErrorModel.from_circuit(c)
    with pytest.raises(ValueError) as error:
        wide.compile_sampler(c, dimension=q)
    assert str(error.value) == str(expected.value)
    assert str(error.value).startswith(f"N2@1:q2,q0: prob={prob} is above the fully mixing value")
    c = Circuit(2, q)
    c.add_gate("N2", 0, 1, pauli_probs={"X,X": 1.0})
    c.add_gate("N2", 0, 1, prob=0.5)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    wide.compile_sampler(c, dimension=q)

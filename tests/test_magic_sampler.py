"""
Tests of `sdim.magic.compile_sampler`: the exact sampler of noisy Clifford+T circuits.

The references are as follows:

- the dense statevector oracle tests/_statevector.py at q = 3, 5, 7. The law that the sampler's
  per-shot code gives a fault set (run through the test hook `MagicSampler._shot` on every value
  of the coins it reads) must equal the statevector law with those faults forced, point for point
  and with equal weights. Samples of the whole noisy circuit must pass a chi-square test against
  the statevector's noisy law;
- the block walk of `sdim.dem` (`_draw_blocks`), whose rows the sampler must give for the same
  seed on every model in which no fault rotates an axis, at small and at large q, and
  `sdim.dem.CompiledDemSampler`, whose law it must then sample: the exact law of the detector
  error model of the rows f;
- `MagicModel.law` at large q, without enumeration: the per-shot code is affine in the coins, so
  its law is the coset spanned by its values at the unit coins;
- samples at large q, which must lie in the coset of the model's law and have uniform coins.
"""
from __future__ import annotations

import copy
import itertools
import time
from collections import Counter

import numpy as np
import pytest
from scipy import stats

import sdim
import sdim.dem as dem_module
from sdim import magic
from sdim.dem import DetectorErrorModel, ErrorMechanism

from . import _law
from . import _statevector as sv
from .test_magic_analysis import memory_circuit, random_circuit
from .test_magic_model import add_noise, gate_paulis, noisy, noisy_memory, oracle_circuits, points

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ------------------------------------------------------------------------------ helpers
def rows_dem(model) -> DetectorErrorModel:
    """
    The detector error model of the rows f of a model: the same mechanisms, with the rows f of a
    subgroup mechanism that are not empty and every row of a table mechanism.
    """
    an = model.analysis
    mechanisms = []
    for m in range(model.num_mechanisms):
        table = model.table(m)
        gens = [model.f(r) for r in model.rows(m)]
        if table is None:
            gens = [g for g in gens if g]
        mechanisms.append(ErrorMechanism(float(model.probability[m]), gens, model.source(m), table))
    return DetectorErrorModel(an.dimension, an.num_detectors, an.num_observables, mechanisms,
                              an.detector_labels, an.observable_labels)


def block_walk_rows(dem, seed, shots, dtype=np.int64) -> tuple:
    """
    The rows of the block walk of `sdim.dem` (`_draw_blocks`), which MagicSampler runs, for a model
    and a seed: blocks of 256 shots, block c from the state of `_BlockStream(seed)`.
    """
    dtype = dem_module._sample_dtype(dtype, dem.dimension)
    det = np.zeros((shots, dem.num_detectors), dtype=dtype)
    obs = np.zeros((shots, dem.num_observables), dtype=dtype)
    dem_module._draw_blocks(dem_module._sampler_arrays(dem), dem_module._BlockStream(seed), 0, det, obs)
    return det, obs


def live_tau_entries(sampler) -> int:
    """The number of tau entries of the sampler's fault table, on axes with a non-empty row img."""
    return int((sampler._arrays.row_tgt >= sampler._arrays.axes[0]).sum())


def gate_mechanisms(model) -> dict:
    """{noise gate: mechanism} of a model built without merging."""
    assert not model.merged
    return {int(model.source_gate[model.source_ptr[m]]): m for m in range(model.num_mechanisms)}


def as_fault(model, mechanisms, gate, pauli):
    """
    The pair (mechanism, coefficients) of the Pauli ((qudit, x, z), ...) of noise gate `gate`, or
    None when the gate has no mechanism (its unit faults change nothing). A unit fault without a
    row adds nothing, as the model leaves it out.
    """
    m = mechanisms.get(gate)
    if m is None:
        return None
    exponents = {(q, 0): x for q, x, _ in pauli}
    exponents.update({(q, 1): z for q, _, z in pauli})
    coefficients = [exponents.get((int(model.fault_qudit[r]), int(model.fault_kind[r])), 0) for r in model.rows(m)]
    return m, coefficients


def shot_law(sampler, faults, max_points=20_000) -> Counter:
    """
    The law of the sampler's per-shot code for a fault set, as a Counter of outcome tuples over
    every value of the coins the shot reads. Every coin vector is equally likely.
    """
    d = sampler.dimension
    _, columns = sampler._shot(faults)
    assert d ** len(columns) <= max_points, (d, columns)
    law = Counter()
    for values in itertools.product(range(d), repeat=len(columns)):
        x, _ = sampler._shot(faults, dict(zip(columns, values)))
        law[tuple(x.tolist())] += 1
    return law


def assert_law_is_the_oracle_law(sampler, model, circuit, forced, faults):
    """The sampler's law of `faults` is flat and has the support of the statevector law of `forced`."""
    an = model.analysis
    d = an.dimension
    law = shot_law(sampler, faults)
    assert len(set(law.values())) == 1, ("not flat", faults)
    mine = {tuple((v + int(r)) % d for v, r in zip(x, an.reference.tolist())) for x in law}
    forced = sorted(forced, key=lambda fault: fault.after)
    oracle = sv.detector_law(circuit, forced, with_noise=False, reference="zero")
    support = {tuple(int(v) for v in point) for point in np.argwhere(oracle > 1e-9)}
    values = oracle[oracle > 1e-9]
    assert np.allclose(values, 1.0 / len(support)), ("oracle not flat", faults)
    assert mine == support, faults
    # The model's closed form agrees.
    assert points(model, model.law(faults)) == support
    return len(support) > 1


def dense(row: dict, n: int, d: int) -> list:
    return [row.get(j, 0) % d for j in range(n)]


def affine_law(sampler, faults, n):
    """
    The law of the per-shot code without enumeration: (value at zero coins, reduced basis of the
    differences at each unit coin). The code is affine in the coins, so the law is uniform on that
    coset.
    """
    d = sampler.dimension
    x0, columns = sampler._shot(faults)
    rows = [((sampler._shot(faults, {k: 1})[0] - x0) % d).tolist() for k in columns]
    return x0.tolist(), sv._row_reduce(rows, d, n)


def in_span(vector, basis, d) -> bool:
    """Whether a dense vector is in the span of a basis in reduced row echelon form."""
    v = [x % d for x in vector]
    for row in basis:
        p = next(j for j, x in enumerate(row) if x)
        c = v[p]
        if c:
            v = [(a - c * b) % d for a, b in zip(v, row)]
    return not any(v)


def noisy_law(circuit) -> np.ndarray:
    """
    The exact law of the detectors and observables of a noisy circuit, from the statevector.

    The oracle reads N1 and N2 gates without a table. A gate with `pauli_probs` is mixed in here:
    for every choice of one listed Pauli (or none) per such gate, the oracle runs with that Pauli
    forced and the gate itself set to the identity.
    """
    plain = copy.deepcopy(circuit)
    choices = []
    for i, instr in enumerate(plain.operations):
        params = instr.params or {}
        if instr.name in ("N1", "N2") and "pauli_probs" in params:
            table = params["pauli_probs"]
            options = [(1.0 - sum(table.values()), ())]
            for key, p in table.items():
                qudits = [instr.qudit_index] + ([instr.target_index] if len(key) == 4 else [])
                options.append((p, tuple(sv.Fault(i, q, key[2 * k], key[2 * k + 1]) for k, q in enumerate(qudits))))
            choices.append(options)
            instr.params = {"prob": 0.0} if instr.name == "N2" else {"prob": 0.0, "noise_channel": "d"}
    out = 0.0
    for pick in itertools.product(*choices):
        weight = float(np.prod([p for p, _ in pick]))
        if weight <= 0.0:
            continue
        forced = sorted((f for _, faults in pick for f in faults), key=lambda fault: fault.after)
        out = out + weight * sv.detector_law(plain, forced, with_noise=True, reference="zero")
    return out


# ------------------------------------------------------------------------------ the walk of sdim.dem
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_t_free_circuits_give_the_rows_of_sdim_dem(d):
    """Without T gates the sampler draws the rows of the block walk of `sdim.dem`, for the same seed, at every q."""
    count = 0
    for seed in range(120):
        rng = np.random.default_rng(9000 + seed)
        circ = random_circuit(d, 3000 + seed, magic_gates=False)
        if not circ.detectors:
            continue
        circuit, _ = noisy(circ, rng)
        try:
            dem = DetectorErrorModel.from_circuit(circuit)
        except ValueError:
            continue
        for dtype in (np.int64, "auto"):
            expect = block_walk_rows(dem, seed, 700, dtype)
            got = magic.compile_sampler(circuit, seed=seed, dtype=dtype).sample(700)
            assert got[0].dtype == expect[0].dtype
            assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1]), circ.name
        count += 1
    assert count >= 10
    circuit = noisy_memory(d, 5, 4, magic_layer=False)
    expect = block_walk_rows(DetectorErrorModel.from_circuit(circuit), 3, 5000)
    got = magic.compile_sampler(circuit, seed=3).sample(5000)
    assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1])
    assert expect[0].any()


def without_rotating_noise(d, length, rounds, where):
    """
    The repetition memory with its T layer and noise that rotates no axis: Z noise on the data
    qudits everywhere (`where="z"`), or circuit-level noise after the T layer only (`where="after"`).
    """
    clean = memory_circuit(d, length, rounds)
    circuit = sdim.Circuit(clean.num_qudits, d)
    last_t = max(i for i, instr in enumerate(clean.operations) if instr.name in ("T", "T_INV"))
    for i, instr in enumerate(clean.operations):
        circuit.operations.append(instr)
        if where == "z":
            if instr.name in ("H", "CNOT", "CNOT_INV", "T", "T_INV", "P"):
                q = instr.target_index if instr.name.startswith("CNOT") else instr.qudit_index
                if q < length and i > 0:
                    circuit.add_gate("N1", q, prob=0.02, noise_channel="p")
        elif i > last_t:
            if instr.name in ("CNOT", "CNOT_INV"):
                circuit.add_gate("N2", instr.qudit_index, instr.target_index, prob=0.01)
            elif instr.name in ("H", "RESET"):
                circuit.add_gate("N1", instr.qudit_index, pauli_probs={(1, 0): 0.01, (2, 1): 0.005, (0, 1): 0.02})
    return circuit


@pytest.mark.parametrize("d", SMALL + LARGE)
@pytest.mark.parametrize("where", ("z", "after"))
def test_without_rotating_faults_the_rows_are_those_of_sdim_dem(d, where):
    """
    A circuit with a T layer whose faults rotate no live axis draws the rows of the block walk of
    `sdim.dem` on the model of its rows f, for the same seed, also in several calls and with a
    narrow dtype.
    """
    circuit = without_rotating_noise(d, 5, 6, where)
    model = magic.model(circuit)
    sampler = magic.compile_sampler(model, seed=11)
    assert model.analysis.num_axes == 10 and live_tau_entries(sampler) == 0
    dem = rows_dem(model)
    expect = block_walk_rows(dem, 11, 3000)
    parts = [sampler.sample(k) for k in (1, 255, 300, 2444)]
    got = tuple(np.concatenate([p[i] for p in parts]) for i in range(2))
    assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1])
    assert expect[0].any()
    narrow = magic.compile_sampler(model, seed=11, dtype="auto").sample(3000)
    assert np.array_equal(narrow[0].astype(np.int64), expect[0])


@pytest.mark.parametrize("d", SMALL)
def test_without_rotating_faults_the_law_is_that_of_compile_sampler(d):
    """
    MagicSampler and `DetectorErrorModel.compile_sampler` draw from streams of their own, and on a
    model whose faults rotate no live axis they sample one law: the exact law of the detector
    error model of the rows f, which is the exact law of the circuit's own model. Exactly: every
    fault of every mechanism reads no coin and gives the sum of its rows f, and the two models'
    laws, enumerated, are equal. Then the samples of both samplers pass a chi-square test against
    that law.
    """
    tested = 0
    for seed in range(120):
        rng = np.random.default_rng(9000 + seed)
        circ = random_circuit(d, 3000 + seed, magic_gates=False)
        if not circ.detectors:
            continue
        circuit, _ = noisy(circ, rng)
        try:
            circuit_dem = DetectorErrorModel.from_circuit(circuit)
        except ValueError:
            continue
        model = magic.model(circuit)
        an = model.analysis
        n = an.num_detectors + an.num_observables
        if model.num_mechanisms < 2 or d ** n > 4096:
            continue
        sampler = magic.compile_sampler(model, seed=seed)
        assert live_tau_entries(sampler) == 0
        for m in range(model.num_mechanisms):
            rows = model.rows(m)
            f = [dense(model.f(r), n, d) for r in rows]
            coefs = list(itertools.product(range(d), repeat=len(rows)))
            if len(coefs) > 400:
                coefs = [tuple(c) for c in rng.integers(d, size=(400, len(rows))).tolist()]
            for c in coefs:
                x, columns = sampler._shot([(m, list(c))])
                assert not columns, (m, c)
                assert x.tolist() == [sum(a * row[j] for a, row in zip(c, f)) % d for j in range(n)], (m, c)
        law = _law.dem_law(rows_dem(model))
        assert np.allclose(law, _law.dem_law(circuit_dem), rtol=0.0, atol=1e-12)
        for name, rows_of in (("MagicSampler", sampler), ("compile_sampler", circuit_dem.compile_sampler(seed=seed))):
            det, obs = rows_of.sample(60_000)
            assert _law.chi_square_test(det, obs, law).passed, (name, seed)
        tested += 1
        if tested == 4:
            break
    assert tested == 4


# ------------------------------------------------------------------------------ the statevector oracle
@pytest.mark.parametrize("d", SMALL)
def test_every_unit_fault_has_the_statevector_law(d):
    """
    An N1 after every op on every qudit. For each unit X and Z fault, the law of the sampler's
    per-shot code (every value of the coins it reads) equals the statevector law with that fault
    forced, point for point, and is flat. This covers faults next to T gates, before M and M_X,
    on measured qudits used again without a RESET, and after RESET.
    """
    coins = 0
    for circ in oracle_circuits(d):
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        sampler = magic.compile_sampler(model)
        mechanisms = gate_mechanisms(model)
        for gate in range(len(model.noise_code)):
            q = int(model.noise_qudits[gate, 0])
            for kind in (0, 1):
                pauli = ((q, 1 - kind, kind),)
                fault = as_fault(model, mechanisms, gate, pauli)
                forced = [sv.Fault(int(model.noise_instruction[gate]), q, 1 - kind, kind)]
                coins += assert_law_is_the_oracle_law(sampler, model, circuit, forced,
                                                      [] if fault is None else [fault])
    assert coins >= 20


@pytest.mark.parametrize("d", SMALL)
def test_fault_sets_of_every_channel_have_the_statevector_law(d):
    """
    Random noise gates of every channel, table channels included. Single faults with any
    coefficients, where the quadratic term enters, and random sets of two to four faults, some on
    the same gate. The law of the per-shot code equals the statevector law.
    """
    rng = np.random.default_rng(300 + d)
    n_single, n_sets = {3: (25, 25), 5: (12, 10), 7: (5, 5)}[d]
    coins = sets = 0
    for circ in oracle_circuits(d):
        circuit, _ = noisy(circ, rng)
        model = magic.model(circuit, merge=False)
        if model.num_mechanisms == 0:
            continue
        sampler = magic.compile_sampler(model)
        mechanisms = gate_mechanisms(model)
        gates = sorted(mechanisms)
        for size in [1] * n_single + [int(rng.integers(2, 5)) for _ in range(n_sets)]:
            faults, forced = [], []
            for _ in range(size):
                gate = gates[int(rng.integers(len(gates)))]
                pauli = gate_paulis(circuit, model, gate, rng, d)
                faults.append(as_fault(model, mechanisms, gate, pauli))
                after = int(model.noise_instruction[gate])
                forced.extend(sv.Fault(after, q, x, z) for q, x, z in pauli)
            coins += assert_law_is_the_oracle_law(sampler, model, circuit, forced, faults)
            sets += size > 1
    assert coins >= 10 and sets >= 10


@pytest.mark.parametrize("d", SMALL)
def test_merged_memory_faults_have_the_statevector_law(d):
    """
    The merged model of a noisy memory, as the sampler compiles it by default: the law of each
    sampled mechanism with a random coefficient, and of pairs, equals the statevector law.
    """
    circuit = noisy_memory(d, 2, 2)
    model = magic.model(circuit)
    sampler = magic.compile_sampler(circuit)
    assert sampler._arrays.row_ptr.shape == magic.compile_sampler(model)._arrays.row_ptr.shape
    unit = magic.model(circuit, merge=False)
    unit_row = {(int(g), int(q), int(k)): r
                for r, (g, q, k) in enumerate(zip(unit.fault_gate, unit.fault_qudit, unit.fault_kind))}
    rng = np.random.default_rng(d)
    rotating = 0
    picks = rng.choice(model.num_mechanisms, size=min(model.num_mechanisms, {3: 30, 5: 12, 7: 5}[d]), replace=False)
    for m in picks.tolist():
        rows = list(model.rows(m))
        coefficients = [int(rng.integers(d)) for _ in rows]
        if model.table(m) is not None:
            coefficients = model.table(m).coefficients[0].tolist()
        forced = []
        for r, c in zip(rows, coefficients):
            # The row of a merged line is the unit fault of its first gate, scaled to a leading 1.
            gate, q, kind = int(model.fault_gate[r]), int(model.fault_qudit[r]), int(model.fault_kind[r])
            row = unit_row[(gate, q, kind)]
            first = {**unit.f(row), **{-1 - g: v for g, v in unit.tau(row).items()}}
            mine = {**model.f(r), **{-1 - g: v for g, v in model.tau(r).items()}}
            scale = next(iter(mine.values())) * pow(next(iter(first.values())), -1, d) % d
            e = c * scale % d
            forced.append(sv.Fault(int(model.noise_instruction[gate]), q, e * (1 - kind), e * kind))
            rotating += bool(model.tau(r)) and c != 0
        assert_law_is_the_oracle_law(sampler, model, circuit, forced, [(m, coefficients)])
    assert rotating >= 1


def chi_square_circuits(d):
    """
    Small accepted circuits with three or four noise gates at random places, at rates up to 0.2,
    so that sets of several faults occur: a table channel, an X channel, a Z channel and (below
    q = 7, where the branches of the oracle stay few) a depolarizing channel.
    """
    rng = np.random.default_rng(77 + d)
    kinds = ["t1", "f", "p"] + (["d"] if d < 7 else [])
    out = []
    for circ in oracle_circuits(d)[:5]:
        clean, _ = noisy(circ)
        n_ops = next(i for i, instr in enumerate(clean.operations) if instr.name == "DETECTOR")
        places = set(rng.choice(n_ops + 1, size=len(kinds), replace=False).tolist())
        circuit = sdim.Circuit(clean.num_qudits, d)
        for i, instr in enumerate(clean.operations + [None]):
            if i in places:
                add_noise(circuit, rng, d, clean.num_qudits, [kinds[len(places & set(range(i)))]])
            if instr is not None:
                circuit.operations.append(instr)
        out.append(circuit)
    return out


@pytest.mark.parametrize("d", SMALL)
def test_samples_of_noisy_circuits_pass_a_chi_square_test(d):
    """
    Samples of whole noisy circuits against the statevector's exact noisy law: no sample outside
    the support, and a chi-square test on the counts.
    """
    shots = {3: 200_000, 5: 120_000, 7: 80_000}[d]
    tested = rotating = 0
    for i, circuit in enumerate(chi_square_circuits(d)):
        model = magic.model(circuit)
        if model.num_mechanisms == 0:
            continue
        law = noisy_law(circuit)
        sampler = magic.compile_sampler(circuit, seed=100 + i)
        rotating += live_tau_entries(sampler) > 0
        det, obs = sampler.sample(shots)
        values = (np.concatenate((det, obs), axis=1) + model.analysis.reference) % d
        n = values.shape[1]
        index = np.ravel_multi_index(tuple(values.T), (d,) * n)
        counts = np.bincount(index, minlength=d ** n)
        expected = law.reshape(-1) * shots
        assert not counts[expected < 1e-9 * shots].any(), "a sample outside the support of the law"
        big = expected >= 5
        observed = np.append(counts[big], counts[~big].sum())
        predicted = np.append(expected[big], expected[~big].sum())
        if predicted[-1] < 5:
            observed, predicted = observed[:-1], predicted[:-1] * observed[:-1].sum() / predicted[:-1].sum()
        p_value = stats.chisquare(observed, predicted).pvalue
        assert p_value > 1e-4, (i, p_value)
        tested += int(big.sum() > 3)
    assert tested >= 3 and rotating >= 2


# ------------------------------------------------------------------------------ large q
def single_rotation_circuit(d, length=4, rounds=4, gates=((1, 1), (2, 2))):
    """
    The repetition memory with a T layer and a table channel that applies X on data qudit q with
    probability 1, right after the first T gate on q, for each (q, x) in `gates`. Each such fault
    rotates the T_INV axis of its qudit and has a coin.
    """
    clean = memory_circuit(d, length, rounds)
    circuit = sdim.Circuit(clean.num_qudits, d)
    for instr in clean.operations:
        circuit.operations.append(instr)
        for q, x in gates:
            if instr.name == "T" and instr.qudit_index == q:
                circuit.add_gate("N1", q, pauli_probs={(x, 0): 1.0})
    return circuit


@pytest.mark.parametrize("d", LARGE)
def test_large_d_fault_laws_equal_the_model_law(d):
    """
    At large q, without enumeration: the law of the per-shot code (affine in the coins) equals
    `MagicModel.law` for single faults of every mechanism with random coefficients, and for
    random sets of faults.
    """
    circuit = noisy_memory(d, 5, 4)
    model = magic.model(circuit)
    sampler = magic.compile_sampler(model)
    n = model.analysis.num_targets
    rng = np.random.default_rng(d % 1000)
    coins = 0
    start = time.perf_counter()
    for trial in range(model.num_mechanisms + 60):
        size = 1 if trial < model.num_mechanisms else int(rng.integers(2, 6))
        faults = []
        for _ in range(size):
            m = trial if size == 1 else int(rng.integers(model.num_mechanisms))
            table = model.table(m)
            if table is None:
                coefficients = [int(v) for v in rng.integers(d, size=len(model.rows(m)))]
            else:
                coefficients = table.coefficients[int(rng.integers(table.num_alternatives))].tolist()
            faults.append((m, coefficients))
        law = model.law(faults)
        x0, basis = affine_law(sampler, faults, n)
        assert basis == sv._row_reduce([dense(row, n, d) for row in law.basis], d, n), faults
        assert in_span([a - b for a, b in zip(x0, dense(law.offset, n, d))], basis, d), faults
        coins += bool(basis)
    assert coins >= 10
    assert time.perf_counter() - start < 60.0


@pytest.mark.parametrize("d", LARGE)
def test_large_d_samples_lie_in_the_coset_and_the_coins_are_uniform(d):
    """
    Two faults that fire in every shot, each with a coin: every sampled shot lies in the coset of
    `MagicModel.law`, and the coordinate of each pivot of the coin space is uniform on Z_q
    (chi-square over 16 bins). Nothing enumerates Z_q.
    """
    circuit = single_rotation_circuit(d)
    model = magic.model(circuit)
    assert model.num_mechanisms == 2 and (model.probability == 1.0).all()
    law = model.law([(m, model.table(m).coefficients[0].tolist()) for m in range(2)])
    assert len(law.basis) == 2
    det, obs = magic.compile_sampler(model, seed=5).sample(40_000)
    x = np.concatenate((det, obs), axis=1).astype(object)
    n = x.shape[1]
    offset = np.array(dense(law.offset, n, d), dtype=object)
    rest = (x - offset) % d
    for row in law.basis:
        p = min(row)
        vector = np.array(dense(row, n, d), dtype=object)
        coordinate = rest[:, p].copy()
        rest = (rest - np.outer(coordinate, vector)) % d
        bins = np.bincount((coordinate.astype(np.int64) * 16 // d).astype(np.int64), minlength=16)
        assert stats.chisquare(bins).pvalue > 1e-4, bins
    assert not rest.any(), "a sampled shot outside the coset"


@pytest.mark.parametrize("d", LARGE)
def test_large_d_sampling_has_no_cost_in_d(d):
    """
    The packed sampler of a noisy memory with a T layer has the same sizes at q = 3 and at a
    large prime, and a large-q run finishes in seconds. The time bound is loose and catches only
    a cost that grows with q.
    """
    magic.compile_sampler(noisy_memory(3, 3, 2), seed=0).sample(10)
    sizes = {}
    for dim in (3, d):
        sampler = magic.compile_sampler(noisy_memory(dim, 9, 9), seed=1)
        a = sampler._arrays
        sizes[dim] = (len(a.walk[0]), len(a.row_tgt), len(a.bins[0]), live_tau_entries(sampler))
        start = time.perf_counter()
        det, obs = sampler.sample(20_000)
        elapsed = time.perf_counter() - start
        assert det.any()
    assert sizes[d] == sizes[3] and sizes[d][3] > 0
    assert elapsed < 30.0


# ------------------------------------------------------------------------------ the stream
@pytest.mark.parametrize("d", (5, 2147483629))
@pytest.mark.parametrize("threads", (1, 2, 5))
def test_the_rows_do_not_depend_on_threads_or_calls(monkeypatch, d, threads):
    """A fixed seed gives the same rows on any number of threads and however the shots are split between calls."""
    circuit = noisy_memory(d, 4, 4)
    expect = magic.compile_sampler(circuit, seed=21).sample(3000)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", -1.0)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    for tasks in (1, 3, 8):
        monkeypatch.setattr(dem_module, "_SAMPLE_TASKS_PER_THREAD", tasks)
        sampler = magic.compile_sampler(circuit, seed=21)
        parts = [sampler.sample(k) for k in (7, 249, 1000, 1744)]
        for i in range(2):
            assert np.array_equal(np.concatenate([p[i] for p in parts]), expect[i])
    assert expect[0].any()


@pytest.mark.parametrize("d", (3, 257, 65537))
def test_dtypes_give_the_same_residues(d):
    """Every dtype that holds q - 1 gives the same values, and one that does not is refused as in sdim.dem."""
    circuit = noisy_memory(d, 3, 4)
    expect = magic.compile_sampler(circuit, seed=4).sample(2000)
    for dtype in ("auto", np.uint32, np.int32, "int64") + ((np.uint8,) if d < 256 else ()):
        got = magic.compile_sampler(circuit, seed=4, dtype=dtype).sample(2000)
        assert got[0].dtype == magic.compile_sampler(circuit, dtype=dtype).dtype
        assert np.array_equal(got[0].astype(np.int64), expect[0])
        assert np.array_equal(got[1].astype(np.int64), expect[1])
    if d > 256:
        with pytest.raises(ValueError, match="cannot hold the residues"):
            magic.compile_sampler(circuit, dtype=np.uint8)
    with pytest.raises(ValueError, match="integer dtype"):
        magic.compile_sampler(circuit, dtype=np.float64)


def test_api():
    """The entry points agree, and wrong inputs are refused by name."""
    circuit = noisy_memory(5, 3, 4)
    model = magic.model(circuit)
    expect = magic.compile_sampler(circuit, seed=9).sample(500)
    for got in (magic.compile_sampler(model, seed=9).sample(500), model.compile_sampler(seed=9).sample(500),
                model.sample(500, seed=9), magic.MagicSampler(model, 9).sample(500)):
        assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1])
    unmerged = magic.compile_sampler(circuit, seed=9, merge=False)
    assert unmerged.sample(10)[0].shape == (10, model.analysis.num_detectors)
    sampler = magic.compile_sampler(model)
    assert (sampler.num_detectors, sampler.num_observables, sampler.dimension) == (
        model.analysis.num_detectors, model.analysis.num_observables, 5)
    det, obs = sampler.sample(np.int64(0))
    assert det.shape == (0, sampler.num_detectors) and obs.shape == (0, 1)
    with pytest.raises(ValueError, match="cannot draw -1 shots"):
        sampler.sample(-1)
    with pytest.raises(TypeError):
        sampler.sample(2.0)
    for call in (copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            call(sampler)
    with pytest.raises(TypeError, match="Circuit or a MagicModel"):
        magic.compile_sampler(rows_dem(model))
    with pytest.raises(TypeError, match="takes a MagicModel"):
        magic.MagicSampler(circuit)
    # A circuit without noise samples zeros, and a refused circuit is refused by name.
    clean = memory_circuit(5, 3, 2)
    det, obs = magic.compile_sampler(clean, seed=1).sample(300)
    assert not det.any() and not obs.any()
    bad = sdim.Circuit(1, 5)
    for name in ("H", "T", "H", "T", "M"):
        bad.add_gate(name, 0)
    bad.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(magic.MagicCircuitError, match="NONCOMMUTING_T_GATES"):
        magic.compile_sampler(bad)

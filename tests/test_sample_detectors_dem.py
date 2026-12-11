"""
Tests for `Program.sample_detectors(method="dem")` and `Program.iter_detectors(method="dem")`.

The rows must be those of `DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True)`,
where s is the one draw the call makes from NumPy's global generator, whatever the chunk size, dtype
or number of shots, with and without bit_packed.  The call leaves `random`, `measurement_results` and the
tableau alone, keeps the packed model while the program is unchanged and builds it again after any
change.  The law of the rows must be that of the default frame sampler, the oracle: two-proportion
tests on every detector and observable marginal and on pairs of them, at dimensions 2, 3, 5 and 7,
and at large dimensions on the events that do not enumerate the residues, and a chi-square test of
both methods against the exact law of small circuits (tests/_law.py) at dimensions 2, 3, 5 and 7.
"""

import copy
import math
import pickle
import random
import statistics

import numpy as np
import pytest

from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel
from sdim.program import Program
from sdim.tableau.tableau_prime import ExtendedTableau
from tests._law import chi_square_survival, chi_square_test, circuit_law

INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X",
           "Z": "Z_INV", "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
           "CZ_INV": "CZ", "SWAP": "SWAP"}
ONE_QUDIT = ["H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def _noise(c, q, n, rng):
    """One noise gate of a random form that the detector error model accepts."""
    a, b = rng.sample(range(n), 2)
    form = rng.randrange(8)
    if form < 3:
        c.add_gate("N1", a, noise_channel="dfp"[form], prob=rng.choice((0.2, 0.0, 0.03)))
    elif form == 3:
        c.add_gate("N2", a, b, prob=0.2)
    elif form == 4:
        weights = np.array([rng.random() for _ in range(q ** 4)])
        weights[0] = 3 * weights.sum()
        c.add_gate("N2", a, b, prob_dist=list(weights / weights.sum()))
    elif form == 5:
        c.add_gate("N1", a, pauli_probs={"X": 0.1, "XZ": 0.05, "Z": 0.02})
    elif form == 6:
        c.add_gate("N2", a, b, pauli_probs={"Z,Z": 0.1, "X,I": 0.05, "I,XZ": 0.1})
    else:
        c.add_gate("N1", a, pauli_probs={"X*": 0.05, "Z*": 0.1, "X*Z*": 0.02})


def _circuit(q, n, seed, rounds=3, layer=12):
    """
    A random circuit whose detectors and observables are deterministic without noise.  Each round
    runs a random layer of Clifford gates and MULs and then its inverse, with noise in between, so
    the qudits come back to |0>.  It then measures a qudit in a random state twice, with a detector
    on the difference, and resets it; measures a qudit in the X basis after a Hadamard; measures a
    random set of qudits; and puts detectors and an observable on random sums of the records that
    are deterministic.
    """
    rng = random.Random(seed)
    c = Circuit(n, q)
    records = 0
    fixed = []
    for _ in range(rounds):
        gates = []
        for _ in range(layer):
            r = rng.random()
            if r < 0.45:
                gates.append((rng.choice(ONE_QUDIT), (rng.randrange(n),), {}))
            elif r < 0.8:
                gates.append((rng.choice(TWO_QUDIT), tuple(rng.sample(range(n), 2)), {}))
            else:
                gates.append(("MUL", (rng.randrange(n),), {"a": rng.randrange(1, q)}))
        for name, qudits, kwargs in gates:
            c.add_gate(name, *qudits, **kwargs)
            if rng.random() < 0.4:
                _noise(c, q, n, rng)
        for name, qudits, kwargs in reversed(gates):
            if name == "MUL":
                c.add_gate("MUL", *qudits, a=pow(kwargs["a"], -1, q))
            else:
                c.add_gate(INVERSE[name], *qudits)
            if rng.random() < 0.4:
                _noise(c, q, n, rng)
        k = rng.randrange(n)
        c.add_gate("H", k)
        c.add_gate("M", k)
        _noise(c, q, n, rng)
        c.add_gate("M", k)
        records += 2
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        c.add_gate("RESET", k)
        k = rng.randrange(n)
        c.add_gate("H", k)
        c.add_gate("M_X", k)
        c.add_gate("H_INV", k)
        fixed.append(records)
        records += 1
        measured = rng.sample(range(n), rng.randrange(1, n + 1))
        c.add_gate("M", measured)
        fixed.extend(range(records, records + len(measured)))
        records += len(measured)
        for _ in range(rng.randrange(1, 4)):
            terms = rng.sample(fixed, min(len(fixed), rng.randrange(1, 4)))
            c.add_gate("DETECTOR", expr=" + ".join(f"{rng.randrange(1, q)}*rec[{t - records}]" for t in terms))
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] - {rng.randrange(q)}*rec[-2]")
    return c


def _seed_of_call(seed):
    """The seed that a method="dem" call makes after np.random.seed(seed), and the state it leaves."""
    np.random.seed(seed)
    s = int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
    return s, np.random.get_state()


def _same_state(a, b):
    return all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b))


def _pack(values):
    return np.packbits(values.astype(np.uint8), axis=1, bitorder="little")


def _check_rows(program, circuit, shots, **kwargs):
    """method="dem" returns the model's rows for the call's seed, and its chunks put together equal them."""
    s, state = _seed_of_call(5)
    expected = DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True, **kwargs)
    np.random.seed(5)
    got = program.sample_detectors(shots, method="dem", **kwargs)
    assert _same_state(np.random.get_state(), state)
    for a, b in zip(expected, got):
        assert a.dtype == b.dtype and a.shape == b.shape and b.flags.c_contiguous
        np.testing.assert_array_equal(a, b)
    for chunk_size in (1, 63, 64, 255, 256, 257, 1000):
        np.random.seed(5)
        chunks = list(program.iter_detectors(shots, method="dem", chunk_size=chunk_size, **kwargs))
        assert [len(d) for d, _ in chunks] == [min(chunk_size, shots - i) for i in range(0, shots, chunk_size)]
        if shots:
            for a, part in zip(got, zip(*chunks)):
                np.testing.assert_array_equal(a, np.concatenate(part))
    return got


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("seed", range(2))
def test_rows_are_the_models(q, seed):
    circuit = _circuit(q, 5, seed)
    program = Program(circuit)
    for shots in (0, 1, 63, 64, 65, 255, 256, 257, 1000):
        values = _check_rows(program, circuit, shots)
        assert values[0].dtype == np.int64 and values[0].shape[0] == shots
        auto = _check_rows(program, circuit, shots, dtype="auto")
        assert auto[0].dtype == np.uint8
        if q == 2:
            packed = _check_rows(program, circuit, shots, bit_packed=True)
            for a, b in zip(values, packed):
                np.testing.assert_array_equal(b, _pack(a))


def test_random_state_results_and_tableau_are_left_alone():
    """One draw from NumPy's global generator, at the call, none from `random`, and no reference shot."""
    circuit = _circuit(3, 4, 7)
    program = Program(circuit)
    program.sample_detectors(10, method="dem")
    assert program.measurement_results == []
    program.sample_detectors(20)
    results, tableau = program.measurement_results, program.stabilizer_tableau
    state = random.getstate()
    s, numpy_state = _seed_of_call(9)
    np.random.seed(9)
    rows = program.sample_detectors(50, method="dem")
    assert _same_state(np.random.get_state(), numpy_state)
    np.random.seed(9)
    chunks = program.iter_detectors(50, method="dem", chunk_size=7)
    assert _same_state(np.random.get_state(), numpy_state)
    assert random.getstate() == state
    assert program.measurement_results is results and program.stabilizer_tableau is tableau
    parts = []
    for det, _ in chunks:
        parts.append(det)
        np.random.random(3)
        random.random()
    np.testing.assert_array_equal(np.concatenate(parts), rows[0])
    np.testing.assert_array_equal(rows[0], DetectorErrorModel.from_circuit(circuit).sample(50, seed=s, fast=True)[0])


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("shots", [0, 1, 63, 64, 65])
def test_shapes_without_detectors_observables_or_mechanisms(q, shots):
    for detectors, observables, prob in ((0, 0, 0.1), (0, 2, 0.1), (3, 0, 0.1), (9, 1, 0.0), (0, 0, 0.0)):
        c = Circuit(2, q)
        c.add_gate("N1", 0, noise_channel="f", prob=prob)
        c.add_gate("M", [0, 1])
        for _ in range(detectors):
            c.add_gate("DETECTOR", expr="rec[-2]")
        for _ in range(observables):
            c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] + rec[-1]")
        det, obs = _check_rows(Program(c), c, shots)
        assert det.shape == (shots, detectors) and obs.shape == (shots, observables)
        if prob == 0:
            assert not det.any() and not obs.any()
        if q == 2:
            det, obs = _check_rows(Program(c), c, shots, bit_packed=True)
            assert det.shape == (shots, (detectors + 7) // 8) and obs.shape == (shots, (observables + 7) // 8)
            assert det.dtype == obs.dtype == np.uint8


def test_values_are_shifts_from_the_noiseless_values():
    """A detector that is 1 without noise reads 0 without a fault, under both methods."""
    c = Circuit(2, 3)
    c.add_gate("X", 0)
    c.add_gate("N1", 1, noise_channel="f", prob=0.2)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="2*rec[-1] + rec[-2]")
    for program in (Program(c), Program(c, tableau=_basis_tableau(2, 3, 1))):
        for method in ("frame", "dem"):
            np.random.seed(1)
            random.seed(1)
            det, _ = program.sample_detectors(4000, method=method)
            assert not det[:, 0].any()
            assert 0.15 < np.count_nonzero(det[:, 1]) / 4000 < 0.25


def _basis_tableau(n, q, qudit):
    """The tableau of the basis state |0..0 1 0..0>, with the 1 on `qudit`."""
    c = Circuit(n, q)
    c.add_gate("X", qudit)
    program = Program(c)
    for op in c.operations:
        program.apply_gate(op)
    return program.stabilizer_tableau


def _plus_tableau(n, q):
    t = ExtendedTableau(n, q)
    t.hadamard(0)
    return t


def test_refusals():
    c = _circuit(3, 4, 1)
    program = Program(c)
    for method in ("x", "DEM", None, 1, b"dem"):
        with pytest.raises(ValueError, match='method must be "frame" or "dem"'):
            program.sample_detectors(5, method=method)
        with pytest.raises(ValueError, match='method must be "frame" or "dem"'):
            program.iter_detectors(5, method=method)
    with pytest.raises(ValueError, match="bit_packed"):
        program.sample_detectors(5, method="dem", bit_packed=True)
    with pytest.raises(ValueError, match="negative"):
        program.sample_detectors(-1, method="dem")
    with pytest.raises(ValueError, match="chunk_size"):
        program.iter_detectors(5, method="dem", chunk_size=0)
    with pytest.raises(TypeError):
        program.sample_detectors(5.0, method="dem")
    with pytest.raises(ValueError):
        program.sample_detectors(5, method="dem", dtype=np.float64)
    with pytest.raises(ValueError, match="computational basis state"):
        Program(c, tableau=_plus_tableau(4, 3)).sample_detectors(5, method="dem")

    def refused(q, gates, detector, match):
        """A program the frame sampler takes and method="dem" refuses, before its draw."""
        circuit = Circuit(2, q)
        for name, qudits, kwargs in gates:
            circuit.add_gate(name, qudits, **kwargs)
        circuit.add_gate("DETECTOR", expr=detector)
        state = np.random.get_state()
        with pytest.raises(ValueError, match=match):
            Program(circuit).sample_detectors(5, method="dem")
        assert _same_state(np.random.get_state(), state)
        Program(circuit).sample_detectors(5)

    refused(2, [("H", 0, {}), ("M", 0, {})], "rec[-1]", "not deterministic")
    refused(3, [("M", 0, {})], "rec[-1] + 1", "constant term")
    refused(2, [("M", [0, 1], {})], "rec[-1] * rec[-2]", "not linear")
    refused(4, [("N1", 0, {"noise_channel": "f", "prob": 0.1}), ("M", 0, {})], "rec[-1]", "prime")
    bad = Circuit(2, 2)
    bad.add_gate("M", 0)
    bad.add_gate("DETECTOR", expr="rec[-3]")
    with pytest.raises(ValueError, match=r"method=\"dem\" cannot sample this program: .*rec\[-3\]"):
        Program(bad).sample_detectors(5, method="dem")
    outside = Circuit(2, 2)
    outside.add_gate("N1", -5, noise_channel="f", prob=0.1)
    with pytest.raises(IndexError, match="qudit -5"):
        Program(outside).sample_detectors(5, method="dem")


def test_model_is_kept_until_the_program_changes(monkeypatch):
    builds = []
    original = DetectorErrorModel.from_circuit

    def counting(cls, circuit, *args, **kwargs):
        builds.append(circuit)
        return original(circuit, *args, **kwargs)

    monkeypatch.setattr(DetectorErrorModel, "from_circuit", classmethod(counting))
    c = _circuit(2, 4, 3)
    program = Program(c)

    def check(expected_builds):
        s, _ = _seed_of_call(4)
        np.random.seed(4)
        det, obs = program.sample_detectors(300, method="dem")
        assert len(builds) == expected_builds
        circuit = c if len(program.circuits) == 1 else program.circuits[0] + program.circuits[1]
        expected = original(circuit).sample(300, seed=s, fast=True)
        np.testing.assert_array_equal(det, expected[0])
        np.testing.assert_array_equal(obs, expected[1])

    check(1)
    check(1)
    list(program.iter_detectors(300, method="dem", chunk_size=100))
    program.sample_detectors(300)
    check(1)
    noise = next(op for op in c.operations if (op.params or {}).get("prob", 0) > 0)
    noise.params["prob"] = 0.3
    check(2)
    check(2)
    c.add_gate("N1", 0, noise_channel="d", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    check(3)
    wider = Circuit(5, 2)
    wider.add_gate("N1", -1, noise_channel="f", prob=0.1)
    wider.add_gate("M", -1)
    wider.add_gate("DETECTOR", expr="rec[-1]")
    program.append_circuit(wider)
    check(4)
    check(4)
    for clone in (pickle.loads(pickle.dumps(program)), copy.deepcopy(program), copy.copy(program)):
        assert clone._dem_cache is None
        np.random.seed(4)
        a = clone.sample_detectors(300, method="dem")
        np.random.seed(4)
        b = program.sample_detectors(300, method="dem")
        np.testing.assert_array_equal(a[0], b[0])


def test_circuits_on_the_programs_qudits():
    """Several circuits run in order on the program's qudits, which negative indices count back from."""
    first = Circuit(2, 3)
    first.add_gate("N1", -1, noise_channel="f", prob=0.2)
    first.add_gate("CNOT", -1, 0)
    first.add_gate("M", [0, -1])
    first.add_gate("DETECTOR", expr="rec[-2]")
    second = Circuit(4, 3)
    second.add_gate("N1", 2, noise_channel="f", prob=0.1)
    second.add_gate("N2", 0, -1, prob=0.1)
    second.add_gate("M", [0, 1, 2, 3])
    second.add_gate("DETECTOR", expr="rec[-1] + rec[-5]")
    second.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] - rec[-4]")
    program = Program(first)
    program.append_circuit(second)
    _check_rows(program, first + second, 700)
    np.random.seed(2)
    random.seed(2)
    frame = program.sample_detectors(40_000)
    dem = program.sample_detectors(40_000, method="dem")
    _assert_same_law(frame, dem, 3)


def _two_proportion_z(a, b, q):
    """
    The z-scores of two-proportion tests between the rows a and b of the same columns: for every
    column and value v != 0, the rate of v; for every pair of columns i < j, the rate of both being
    non-zero, and for every c in 1 .. q - 1 (1 only at q = 2), the rate of a_i + c a_j != 0 mod q.
    """
    def z(hits_a, hits_b):
        pooled = (hits_a + hits_b) / (len(a) + len(b))
        variance = pooled * (1 - pooled) * (1 / len(a) + 1 / len(b))
        return 0.0 if variance <= 0 else (hits_a / len(a) - hits_b / len(b)) / math.sqrt(variance)

    def rate_pairs(event):
        return z(np.count_nonzero(event(a)), np.count_nonzero(event(b)))

    scores = []
    for i in range(a.shape[1]):
        scores += [rate_pairs(lambda x: x[:, i] == v) for v in range(1, q)]
        for j in range(i + 1, a.shape[1]):
            scores.append(rate_pairs(lambda x: (x[:, i] != 0) & (x[:, j] != 0)))
            scores += [rate_pairs(lambda x: (x[:, i] + c * x[:, j]) % q) for c in range(1, max(q, 2))]
    return np.array(scores)


def _two_sample_chi_square(a, b, min_expected=20.0):
    """
    Pearson's chi-square test that the rows of a and b (same columns, same number of rows) have one
    law: every distinct row is a bin, the bins with fewer than min_expected expected rows in either
    sample are pooled, and the p-value is that of (bins - 1) degrees of freedom.
    """
    rows = np.concatenate([a, b])
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count_a = np.bincount(inverse[:len(a)], minlength=inverse.max() + 1).astype(float)
    count_b = np.bincount(inverse[len(a):], minlength=inverse.max() + 1).astype(float)
    total = count_a + count_b
    expected_a = total * len(a) / len(rows)
    expected_b = total * len(b) / len(rows)
    small = (expected_a < min_expected) | (expected_b < min_expected)
    bins_a = np.append(count_a[~small], count_a[small].sum())
    bins_b = np.append(count_b[~small], count_b[small].sum())
    if bins_a[-1] + bins_b[-1] == 0:
        bins_a, bins_b = bins_a[:-1], bins_b[:-1]
    total = bins_a + bins_b
    exp_a = total * len(a) / len(rows)
    exp_b = total * len(b) / len(rows)
    statistic = float((((bins_a - exp_a) ** 2) / exp_a).sum() + (((bins_b - exp_b) ** 2) / exp_b).sum())
    dof = len(total) - 1
    return statistic, dof, chi_square_survival(statistic, dof) if dof > 0 else 1.0


def _assert_same_law(frame, dem, q, level=1e-6):
    """Every two-proportion test passes at the family-wise level `level` (Bonferroni)."""
    a = np.concatenate(frame, axis=1)
    b = np.concatenate(dem, axis=1)
    assert a.shape[1] == b.shape[1]
    scores = _two_proportion_z(a, b, q)
    assert len(scores)
    limit = statistics.NormalDist().inv_cdf(1 - level / (2 * len(scores)))
    worst = int(np.argmax(np.abs(scores)))
    assert abs(scores[worst]) < limit, (worst, scores[worst], limit)


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("seed", range(3))
def test_law_is_the_frame_samplers(q, seed):
    """The frame sampler is the oracle: marginals and pair joints agree at 40,000 shots."""
    circuit = _circuit(q, 5, seed)
    program = Program(circuit)
    np.random.seed(seed)
    random.seed(seed)
    frame = program.sample_detectors(40_000)
    dem = program.sample_detectors(40_000, method="dem")
    assert frame[0].shape == dem[0].shape and frame[1].shape == dem[1].shape
    assert np.count_nonzero(dem[0]) and np.count_nonzero(frame[0])
    _assert_same_law(frame, dem, q)
    # The joint law of whole rows, binned by row.
    _, dof, p_value = _two_sample_chi_square(np.concatenate(frame, axis=1), np.concatenate(dem, axis=1))
    assert dof > 0 and p_value > 1e-6, (dof, p_value)


def _large_q_circuit(q, seed):
    """A circuit at large q whose noise needs no table of q**4 entries: N1 of every kind, N2 and pauli_probs."""
    rng = random.Random(seed)
    n = 4
    c = Circuit(n, q)
    for _ in range(3):
        for _ in range(6):
            name = rng.choice(TWO_QUDIT)
            a, b = rng.sample(range(n), 2)
            c.add_gate(name, a, b)
            form = rng.randrange(5)
            k = rng.randrange(n)
            if form < 3:
                c.add_gate("N1", k, noise_channel="dfp"[form], prob=0.05)
            elif form == 3:
                c.add_gate("N2", a, b, prob=0.05)
            else:
                c.add_gate("N1", k, pauli_probs={"X": 0.03, "XZ": 0.02, "Z": 0.02})
            c.add_gate(INVERSE[name], a, b)
    c.add_gate("M", list(range(n)))
    for k in range(n):
        c.add_gate("DETECTOR", expr=f"rec[{k - n}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + 3*rec[-2]")
    return c


@pytest.mark.parametrize("q", [65537, 1000003, 2147483629])
def test_law_is_the_frame_samplers_at_large_q(q):
    """
    At large q the frame sampler is still the oracle, on events that do not enumerate residues:
    every column and every pair of columns is non-zero at the same rate, and so is every sum and
    difference of two columns.
    """
    circuit = _large_q_circuit(q, 1)
    program = Program(circuit)
    np.random.seed(1)
    random.seed(1)
    frame = np.concatenate(program.sample_detectors(30_000), axis=1)
    dem = np.concatenate(program.sample_detectors(30_000, method="dem"), axis=1)
    assert np.count_nonzero(dem) and np.count_nonzero(frame)
    events = []
    for i in range(frame.shape[1]):
        events.append(lambda x, i=i: x[:, i] != 0)
        for j in range(i + 1, frame.shape[1]):
            events.append(lambda x, i=i, j=j: (x[:, i] != 0) & (x[:, j] != 0))
            events.append(lambda x, i=i, j=j: (x[:, i] + x[:, j]) % q != 0)
            events.append(lambda x, i=i, j=j: (x[:, i] - x[:, j]) % q != 0)
    scores = []
    for event in events:
        a, b = np.count_nonzero(event(frame)), np.count_nonzero(event(dem))
        pooled = (a + b) / (2 * len(frame))
        variance = pooled * (1 - pooled) * 2 / len(frame)
        scores.append(0.0 if variance <= 0 else (a - b) / len(frame) / math.sqrt(variance))
    limit = statistics.NormalDist().inv_cdf(1 - 1e-6 / (2 * len(scores)))
    assert max(abs(z) for z in scores) < limit


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_law_is_exact(q):
    """Both methods pass a chi-square test against the exact law of a small circuit."""
    circuit = _circuit(q, 3, 7, rounds=1, layer=8)
    law = circuit_law(circuit)
    program = Program(circuit)
    np.random.seed(q)
    random.seed(q)
    for method in ("frame", "dem"):
        det, obs = program.sample_detectors(30_000, method=method)
        result = chi_square_test(det, obs, law)
        assert result.passed, (method, result)

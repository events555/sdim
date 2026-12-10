"""
Checks of the statevector oracle in tests/_statevector.py against sdim's own simulators, and against
an independent copy of a dense simulator kept as a second reference.

- Its gate matrices equal sdim.unitary's.
- On random Clifford circuits with mid-circuit M, M_X and RESET (d = 2, 3, 5), the tableau and the
  frame sampler only produce records of non-zero exact probability, at the exact frequencies.
- On small noisy circuits (d = 3, 5), its exact law equals the law of sdim.dem's model, frame samples
  follow it, and a forced fault gives the response that sdim.dem and the frame simulator's
  enumeration mode give.
- On a two-qudit magic state protocol, written as an sdim Circuit, its law equals the law of the
  second reference for a sample of fault sets (d = 3, 5).
"""

import itertools
import random
from collections import Counter

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.circuit_io import GeneralizedSwapGate
from sdim.dem import DetectorErrorModel, compile_unit_responses
from sdim.unitary import (GeneralizedCZGate, GeneralizedCZGateInverse, generate_cnot_matrix, generate_h_matrix,
                          generate_m_matrix, generate_p_matrix, generate_t_matrix, generate_x_matrix,
                          generate_z_matrix)
from tests._statevector import (Fault, branches, detector_law, detectors, flat_on_coset, gate_matrix,
                                record_law, reference_record)

ONE_QUDIT = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "MUL"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "SWAP": "SWAP",
           "I": "I"}


def _chi2_p_value(exact: dict, samples: list) -> float:
    """
    The chi-square p-value of the samples against an exact law {outcome: probability}.

    Also asserts that every sample has non-zero exact probability.  Outcomes expected fewer than 5
    times are pooled into one bin.
    """
    stats = pytest.importorskip("scipy.stats")
    counts = Counter(samples)
    impossible = [s for s in counts if exact.get(s, 0.0) <= 1e-9]
    assert not impossible, f"sampled outcomes of probability zero: {impossible[:5]}"
    shots = len(samples)
    observed, expected = [], []
    pooled_observed, pooled_expected = 0, 0.0
    for outcome, p in exact.items():
        if p * shots >= 5:
            observed.append(counts.get(outcome, 0))
            expected.append(p * shots)
        else:
            pooled_observed += counts.get(outcome, 0)
            pooled_expected += p * shots
    if pooled_expected >= 5:
        observed.append(pooled_observed)
        expected.append(pooled_expected)
    if len(expected) < 2:
        return 1.0
    observed, expected = np.array(observed, dtype=float), np.array(expected)
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    return float(stats.chi2.sf(chi2, len(expected) - 1))


# --------------------------------------------------------------------------
# The matrices


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_oracle_matrices_match_sdim_unitary(d):
    swap = GeneralizedSwapGate(d)._unitary_()
    expected = {
        "I": np.eye(d), "X": generate_x_matrix(d), "Z": generate_z_matrix(d), "H": generate_h_matrix(d),
        "P": generate_p_matrix(d), "CNOT": generate_cnot_matrix(d), "CZ": GeneralizedCZGate(d)._unitary_(),
        "CZ_INV": GeneralizedCZGateInverse(d)._unitary_(), "SWAP": swap,
    }
    for name in ("X", "Z", "H", "P", "CNOT"):
        expected[name + "_INV"] = expected[name].conj().T
    for name, matrix in expected.items():
        assert np.allclose(gate_matrix(name, d), matrix), name
    for a in range(1, d):
        assert np.allclose(gate_matrix("MUL", d, {"a": a}), generate_m_matrix(d, a))
    assert np.allclose(gate_matrix("MUL", d, {"scalar": d + 1}), generate_m_matrix(d, 1))
    if d > 2:
        assert np.allclose(gate_matrix("T", d), generate_t_matrix(d))


# --------------------------------------------------------------------------
# Clifford circuits: record law against the tableau and the frame sampler


def _random_clifford_circuit(d, seed, n=3, count=16):
    """Random gates of every kind on n qudits, with M, M_X and RESET mixed in and a final M on every qudit."""
    rng = np.random.default_rng(seed)
    c = Circuit(n, d)
    ones = [g for g in ONE_QUDIT if d > 2 or g != "MUL"]
    for _ in range(count):
        r = rng.random()
        if r < 0.3:
            c.add_gate(["M", "M_X", "RESET"][int(rng.integers(3))], int(rng.integers(n)))
        elif r < 0.65:
            name = ones[int(rng.integers(len(ones)))]
            kwargs = {"a": int(rng.integers(1, d))} if name == "MUL" else {}
            c.add_gate(name, int(rng.integers(n)), **kwargs)
        else:
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            c.add_gate(TWO_QUDIT[int(rng.integers(len(TWO_QUDIT)))], a, b)
    c.add_gate("M", list(range(n)))
    return c


def _records(circuit, measurements, shots):
    """The M and M_X outcomes of each shot in circuit order, from measurements[qudit][round][shot]."""
    rounds = [0] * circuit.num_qudits
    columns = []
    for op in circuit.operations:
        if op.name in ("M", "M_X", "RESET"):
            q = op.qudit_index
            if op.name != "RESET":
                columns.append([measurements[q][rounds[q]][s].measurement_value for s in range(shots)])
            rounds[q] += 1
    return [tuple(int(column[s]) for column in columns) for s in range(shots)]


@pytest.mark.parametrize("d", (2, 3, 5))
@pytest.mark.parametrize("seed", range(4))
def test_record_law_matches_the_tableau_and_frame_samplers(d, seed):
    circuit = _random_clifford_circuit(d, 100 * d + seed)
    exact = record_law(circuit)
    assert abs(sum(exact.values()) - 1) < 1e-9
    random.seed(seed)
    np.random.seed(seed)
    shots = 600
    tableau = _records(circuit, Program(circuit).simulate(shots=shots, force_tableau=True), shots)
    assert _chi2_p_value(exact, tableau) > 1e-4
    frame_shots = 6000
    measurements, _ = Program(circuit).simulate(shots=frame_shots)
    frame = _records(circuit, measurements, frame_shots)
    assert _chi2_p_value(exact, frame) > 1e-4


def _random_magic_circuit(d, seed, n=3, count=14):
    """Clifford and T gates on n qudits with M, M_X and RESET mixed in, and a final M on every qudit."""
    rng = np.random.default_rng(seed)
    c = Circuit(n, d)
    names = ["H", "T", "T_INV", "P", "X", "Z_INV", "H_INV"]
    for _ in range(count):
        r = rng.random()
        if r < 0.25:
            c.add_gate(["M", "M_X", "RESET"][int(rng.integers(3))], int(rng.integers(n)))
        elif r < 0.75:
            c.add_gate(names[int(rng.integers(len(names)))], int(rng.integers(n)))
        else:
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            c.add_gate(["CNOT", "CZ", "CNOT_INV"][int(rng.integers(3))], a, b)
    c.add_gate("M", list(range(n)))
    return c


@pytest.mark.parametrize("d", (3, 5))
def test_t_circuits_with_mid_circuit_measurements_match_cirq(d):
    """
    Cirq samples sdim's export of a circuit with T gates and mid-circuit M, M_X and RESET (sdim's T
    matrices, Cirq's simulator); the oracle has its own matrices and branching.  Every M, M_X and
    RESET of qudit q is the next instance of Cirq's key m_q, and RESET's instance is not a record.
    """
    cirq = pytest.importorskip("cirq")
    from sdim.circuit_io import circuit_to_cirq_circuit

    def has_everything(c):
        names = {op.name for op in c.operations[:-c.num_qudits]}
        return {"T", "T_INV"} <= names and {"M", "M_X", "RESET"} <= names

    # The first seed from 7 d whose circuit holds T, T_INV and every kind of mid-circuit measurement.
    circuit = next(c for c in (_random_magic_circuit(d, seed, count=18) for seed in itertools.count(7 * d))
                   if has_everything(c))
    exact = record_law(circuit)
    repetitions = 1000
    result = cirq.Simulator(seed=d).run(circuit_to_cirq_circuit(circuit, measurement=True), repetitions=repetitions)
    instances = [0] * circuit.num_qudits
    columns = []
    for op in circuit.operations:
        if op.name in ("M", "M_X", "RESET"):
            q = op.qudit_index
            if op.name != "RESET":
                columns.append(result.records[f"m_{q}"][:, instances[q], 0])
            instances[q] += 1
    samples = [tuple(int(column[s]) for column in columns) for s in range(repetitions)]
    assert _chi2_p_value(exact, samples) > 1e-4


def test_reset_and_m_x_semantics():
    """RESET leaves |0> and records nothing; M_X leaves the X eigenstate it reports (sdim's H_INV, M, H)."""
    d = 3
    c = Circuit(2, d)
    c.add_gate("X", 0)
    c.add_gate("RESET", 0)
    c.add_gate("M", 0)
    c.add_gate("H", 1)
    c.add_gate("Z", 1)
    c.add_gate("M_X", 1)
    c.add_gate("M_X", 1)
    c.add_gate("H_INV", 1)
    c.add_gate("M", 1)
    assert record_law(c) == pytest.approx({(0, 1, 1, 1): 1.0})


# --------------------------------------------------------------------------
# Detectors and observables


def test_detector_record_references_follow_sdim():
    d = 5
    c = Circuit(2, d)
    c.add_gate("X", 0)
    c.add_gate("X", 1)
    c.add_gate("X", 1)
    c.add_gate("M", [0, 1])
    c.add_gate("RESET", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0] + 10 * rec[-2]")   # 1 + 10 * 2
    c.add_gate("DETECTOR", expr="rec[ -1 ] - rec[+1] ** 2")  # 0 - 4
    c.add_gate("LOGICAL_OBSERVABLE")                          # expr defaults to "0"
    assert reference_record(c) == (1, 2, 0)
    raw = detector_law(c, reference="zero")
    assert raw[21 % d, -4 % d, 0] == pytest.approx(1.0)
    shifted = detector_law(c)
    assert shifted[0, 0, 0] == pytest.approx(1.0)
    with_fault = detector_law(c, [Fault(after=3, qudit=1, x=1, z=0)])  # record 1 becomes 3
    assert with_fault[(10 * 1) % d, -1 % d, 0] == pytest.approx(1.0)
    bad = Circuit(1, d)
    bad.add_gate("M", 0)
    bad.add_gate("DETECTOR", expr="rec[-2]")
    with pytest.raises(ValueError, match=r"DETECTOR 0 refers to rec\[-2\] with 1 records before it"):
        detectors(bad)


# --------------------------------------------------------------------------
# Small noisy circuits: the DEM, the frame sampler and forced faults


def _noisy_circuit(d, seed):
    """
    Three qudits prepared in Z or X eigenstates, a random Clifford C, noise, C^-1, two rounds of
    readout (a RESET between them), and detectors that are deterministic without noise.  Small
    enough for the oracle to enumerate every noise term.
    """
    rng = np.random.default_rng(seed)
    n = 3
    c = Circuit(n, d)
    x_basis = sorted(int(q) for q in rng.choice(n, size=int(rng.integers(1, n)), replace=False))
    c.add_gate("RESET", list(range(n)))
    c.add_gate("H", x_basis)
    sequence = []
    for _ in range(4):
        if rng.random() < 0.5:
            name = ONE_QUDIT[1 + int(rng.integers(len(ONE_QUDIT) - 1))]
            a = int(rng.integers(1, d))
            sequence.append((name, (int(rng.integers(n)),), {"a": a} if name == "MUL" else {}))
        else:
            qudits = tuple(int(q) for q in rng.choice(n, size=2, replace=False))
            sequence.append((TWO_QUDIT[int(rng.integers(len(TWO_QUDIT)))], qudits, {}))
    channels = ["d", "f", "p"] if d == 3 else ["f", "p"]
    noise = [("N2", None)] + [("N1", channels[int(rng.integers(len(channels)))]) for _ in range(2 if d == 3 else 1)]
    slots = sorted(int(s) for s in rng.choice(2 * len(sequence) + 1, size=len(noise), replace=True))
    gates = sequence + [(INVERSE.get(name, name), qudits, {"a": pow(kw["a"], -1, d)} if kw else {})
                        for name, qudits, kw in reversed(sequence)]
    for i in range(len(gates) + 1):
        for _ in range(slots.count(i)):
            kind, channel = noise.pop()
            p = float(rng.uniform(0.05, 0.3))
            if kind == "N2":
                a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
                c.add_gate("N2", a, b, prob=p)
            else:
                c.add_gate("N1", int(rng.integers(n)), noise_channel=channel, prob=p)
        if i < len(gates):
            name, qudits, kwargs = gates[i]
            c.add_gate(name, *qudits, **kwargs)
    for q in range(n):
        c.add_gate("M_X" if q in x_basis else "M", q)
        c.add_gate("DETECTOR", expr="rec[-1]")
    z_basis = [q for q in range(n) if q not in x_basis]
    reset = z_basis[0] if z_basis else None
    if reset is not None:
        c.add_gate("RESET", reset)
    for q in range(n):
        c.add_gate("M_X" if q in x_basis else "M", q)
        c.add_gate("DETECTOR", expr="rec[-1]" if q == reset else f"rec[-1] - rec[{-1 - n}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + 2 * rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-3] - rec[{-3 - n}]")
    return c


def _dem_law(dem):
    """The exact law of a DEM: each mechanism adds a uniform element of its generators' span with its probability."""
    d = dem.dimension
    n = dem.num_detectors + dem.num_observables
    law = np.zeros((d,) * n)
    law[(0,) * n] = 1.0
    for mechanism in dem.mechanisms:
        kernel = np.zeros((d,) * n)
        kernel[(0,) * n] += 1.0 - mechanism.probability
        for coefficients in itertools.product(range(d), repeat=len(mechanism.generators)):
            v = [0] * n
            for a, generator in zip(coefficients, mechanism.generators):
                for target, value in generator.items():
                    v[target] = (v[target] + a * value) % d
            kernel[tuple(v)] += mechanism.probability / d ** len(mechanism.generators)
        law = np.real(np.fft.ifftn(np.fft.fftn(law) * np.fft.fftn(kernel)))
    return law


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("seed", range(3))
def test_noisy_law_matches_the_dem_and_the_frame_sampler(d, seed):
    circuit = _noisy_circuit(d, 10 * d + seed)
    law = detector_law(circuit)
    assert abs(law.sum() - 1) < 1e-9
    assert np.allclose(law, _dem_law(DetectorErrorModel.from_circuit(circuit)), atol=1e-9)
    np.random.seed(seed)
    shots = 20_000
    _, (det, obs) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
    samples = [tuple(int(v) for v in row) for row in np.concatenate([det, obs]).T]
    exact = {tuple(int(v) for v in idx): float(law[idx]) for idx in zip(*np.nonzero(law > 1e-12))}
    assert _chi2_p_value(exact, samples) > 1e-4


def _unit_response(location, d, n_targets, paulis):
    """
    sum of x * response(X) + z * response(Z) over the qudits of a noise location, mod d.  Its unit
    faults are X then Z on each qudit, only X for channel 'f' and only Z for 'p'.
    """
    if location.channel == "f":
        powers = [paulis[0][0]]
    elif location.channel == "p":
        powers = [paulis[0][1]]
    else:
        powers = [power for x, z in paulis for power in (x, z)]
    assert len(powers) == len(location.responses)
    v = [0] * n_targets
    for power, response in zip(powers, location.responses):
        for target, value in response.items():
            v[target] = (v[target] + power * value) % d
    return tuple(v)


def _events(instruction, d):
    """The Paulis the frame simulator's enumeration mode applies for a noise gate, in its order."""
    if instruction.name == "N2":
        return [((x1, z1), (x2, z2)) for x1, z1, x2, z2 in itertools.product(range(d), repeat=4)][1:]
    channel = instruction.params["noise_channel"]
    if channel == "d":
        return [((x, z),) for x, z in itertools.product(range(d), repeat=2)][1:]
    if channel == "f":
        return [((x, 0),) for x in range(1, d)]
    return [((0, z),) for z in range(1, d)]


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("seed", range(2))
def test_forced_faults_match_dem_responses_and_frame_enumeration(d, seed):
    circuit = _noisy_circuit(d, 10 * d + seed)
    responses = compile_unit_responses(circuit)
    n_targets = responses.num_detectors + responses.num_observables
    noise_ops = [i for i, op in enumerate(circuit.operations) if op.name in ("N1", "N2")]
    assert [loc.ir_index for loc in responses.locations] == noise_ops  # no identity gates, so IR index = op index
    events = [(i, paulis) for i in noise_ops for paulis in _events(circuit.operations[i], d)]
    _, (det, obs) = Program(circuit).simulate(shots=len(events), building_error_mechanism=True,
                                              raw_detector_output=True)
    frame = np.concatenate([det, obs]).T
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(events), size=min(len(events), 60), replace=False)
    for k in sorted(int(p) for p in picks):
        i, paulis = events[k]
        op = circuit.operations[i]
        qudits = [op.qudit_index] + ([op.target_index] if op.name == "N2" else [])
        faults = [Fault(i, q, x, z) for q, (x, z) in zip(qudits, paulis)]
        law = detector_law(circuit, faults, with_noise=False)
        expected = _unit_response(responses.locations[noise_ops.index(i)], d, n_targets, paulis)
        assert law[expected] == pytest.approx(1.0), (i, paulis)
        assert tuple(int(v) for v in frame[k]) == expected, (i, paulis)


def test_n2_prob_dist_against_the_frame_sampler():
    """The oracle enumerates an N2 prob_dist in sdim's (x1, z1, x2, z2) order."""
    d = 3
    rng = np.random.default_rng(3)
    dist = rng.random(d ** 4)
    dist /= dist.sum()
    c = Circuit(2, d)
    c.add_gate("H", 1)
    c.add_gate("N2", 0, 1, prob_dist=dist)
    c.add_gate("M", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    law = detector_law(c)
    expected = np.zeros((d, d))
    for (x1, z1, x2, z2), p in zip(itertools.product(range(d), repeat=4), dist):
        # X^x1 shifts M by x1.  Z^z2 H|0> = H|z2>, so M_X (H_INV, then M) shifts by z2; X^x2 fixes H|0>.
        expected[x1, z2] += p
    assert np.allclose(law, expected)
    np.random.seed(4)
    _, (det, _) = Program(c).simulate(shots=20_001, raw_detector_output=True)
    samples = [tuple(int(v) for v in row) for row in det.T]
    exact = {(a, b): float(law[a, b]) for a in range(d) for b in range(d) if law[a, b] > 0}
    assert _chi2_p_value(exact, samples) > 1e-4


def test_oracle_refuses_what_it_cannot_do():
    c = Circuit(2, 4)
    c.add_gate("H", 0)
    with pytest.raises(ValueError, match="prime dimension"):
        record_law(c)
    c = Circuit(4, 5)
    c.add_gate("N2", 0, 1, prob=0.1)
    c.add_gate("N2", 2, 3, prob=0.1)
    with pytest.raises(ValueError, match="more than 1000 branches"):
        record_law(c, max_branches=1000)
    c = Circuit(1, 3)
    with pytest.raises(ValueError, match="placed after instruction 0"):
        record_law(c, [Fault(0, 0, 1, 0)])
    # 625**6 noise branches: refused before any state is simulated, instead of after 200000 leaves.
    c = Circuit(2, 5)
    c.add_gate("N2", [0] * 6, [1] * 6, prob=0.5)
    with pytest.raises(ValueError, match="more than 200000 branches"):
        next(branches(c))
    c = Circuit(2, 5)
    c.add_gate("N2", 0, 1, prob=0.0)  # only the identity term: one branch
    assert record_law(c) == {(): pytest.approx(1.0)}


@pytest.mark.parametrize("d", (65537, 1000003, 2147483629))
def test_oracle_is_a_small_d_tool(d):
    """At large d the oracle refuses by name at once, before it allocates anything of size d."""
    small_d = r"^the statevector oracle is a small-d test tool: "
    c = Circuit(2, d)
    c.add_gate("T", 0)
    c.add_gate("M", 0)
    with pytest.raises(ValueError, match=small_d + f"the state of 2 qudits at d = {d}"):
        record_law(c)
    for name in ("H", "T", "CNOT"):
        with pytest.raises(ValueError, match=small_d + f"the {name} matrix at d = {d}"):
            gate_matrix(name, d)
    with pytest.raises(ValueError, match=small_d):
        detector_law(c)


# --------------------------------------------------------------------------
# flat_on_coset


def test_flat_on_coset():
    d = 5
    point = np.zeros((d, d, d))
    point[1, 2, 3] = 1
    assert flat_on_coset(point, d) == (True, (1, 2, 3), [])
    line = np.zeros((d, d, d))
    for a in range(d):
        line[(1 + 2 * a) % d, 2, (3 + a) % d] = 1 / d
    ok, offset, basis = flat_on_coset(line, d)
    assert ok and offset == (0, 2, 0) and basis == [(1, 0, 3)]
    plane = np.zeros((d, d, d))
    for a, b in itertools.product(range(d), repeat=2):
        plane[a, (a + b) % d, (4 + 2 * b) % d] = 1 / d ** 2
    ok, offset, basis = flat_on_coset(plane, d)
    assert ok and offset == (0, 0, 4) and basis == [(1, 0, 3), (0, 1, 2)]
    uneven = line.copy()
    uneven[1, 2, 3] += 0.01
    uneven[3, 2, 4] -= 0.01
    assert flat_on_coset(uneven, d) == (False, None, None)
    whole_group = np.full((d,), 0.2)
    assert flat_on_coset(whole_group, d) == (True, (0,), [(1,)])
    five_points = np.zeros((d, d))
    five_points[[0, 1, 2, 3, 4], [0, 1, 2, 3, 0]] = 0.2  # 5 points, but not a line
    assert flat_on_coset(five_points, d) == (False, None, None)


# --------------------------------------------------------------------------
# The magic state protocol on a second reference: an independent dense simulator with its own
# gate matrices and deferred measurement, which shares no code with tests/_statevector.py.

def _reference_make(d):
    w = np.exp(2j * np.pi / d)
    X = np.roll(np.eye(d), 1, axis=0)                       # X|k> = |k+1>
    Z = np.diag(w ** np.arange(d))
    H = np.array([[w ** (j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)
    P = np.diag([w ** (k * (k - 1) // 2) for k in range(d)])
    if d == 3:
        xi = np.exp(2j * np.pi / 9)
        T = np.diag([1, xi, xi ** -1])                      # the qutrit T gate (ninth roots of unity)
    else:
        inv6 = pow(6, -1, d)
        T = np.diag([w ** (k ** 3 * inv6 % d) for k in range(d)])   # Howard-Vala cubic phase gate
    return w, X, Z, H, P, T


class _ReferenceSim:
    def __init__(self, d, n):
        self.d, self.n = d, n
        self.w, self.X, self.Z, self.H, self.P, self.T = _reference_make(d)
        self.psi = np.zeros((d,) * n, dtype=complex); self.psi[(0,) * n] = 1

    def one(self, U, q):
        self.psi = np.moveaxis(np.tensordot(U, self.psi, axes=([1], [q])), 0, q)

    def cnot(self, c, t, inv=False):
        d = self.d
        psi = np.moveaxis(self.psi, (c, t), (0, 1))
        res = np.empty_like(psi)
        for j in range(d):
            res[j] = np.roll(psi[j], (-j if inv else j), axis=0)
        self.psi = np.moveaxis(res, (0, 1), (c, t))

    def pauli(self, q, a, b):
        self.one(np.linalg.matrix_power(self.X, a) @ np.linalg.matrix_power(self.Z, b), q)

    def probs(self):
        return np.abs(self.psi) ** 2


def _reference_protocol(d, faults=()):
    s = _ReferenceSim(d, 4); T, Td, H, Hd = s.T, s.T.conj().T, s.H, s.H.conj().T
    step = 0

    def tick():
        nonlocal step
        for (st, q, a, b) in faults:
            if st == step: s.pauli(q, a, b)
        step += 1
    s.one(H, 0); s.cnot(0, 1); s.one(H, 2); tick()                 # 0: stabilizer state, ancillas ready
    s.one(T, 0); s.one(T, 1); tick()                               # 1: the magic state
    s.one(Td, 0); s.one(Td, 1); tick()                             # 2
    s.cnot(2, 0); s.cnot(2, 1); tick()                             # 3: controlled-X from the ancilla
    s.one(T, 0); s.one(T, 1); tick()                               # 4
    s.cnot(0, 3); s.cnot(1, 3, inv=True); tick()                   # 5: Z-type check
    s.one(Td, 0); s.one(Td, 1)                                     # ideal inverse of the logical T, no noise
    for q in (0, 1, 2): s.one(Hd, q)                               # X-basis readout of 0, 1, 2
    p = s.probs()                                                  # axes: m0, m1, det_a, det_b
    out = np.zeros((d, d, d))                                      # (det_a, det_b, obs = m0 + m1)
    for m0 in range(d):
        for m1 in range(d):
            out[:, :, (m0 + m1) % d] += p[m0, m1]
    return out, step


def magic_protocol_circuit(d):
    """
    The magic state protocol as an sdim Circuit: a TICK ends each of its 6 steps, so a fault the
    second reference applies at step s is Fault(after=ticks[s], ...).  The X-basis readout is M_X, and the
    detectors and observable are (ancilla 2, ancilla 3) and m0 + m1.

    Returns:
        tuple: (circuit, ticks), with ticks the operation index of each step's TICK.
    """
    c = Circuit(4, d)
    c.add_gate("H", 0); c.add_gate("CNOT", 0, 1); c.add_gate("H", 2); c.add_gate("TICK")
    c.add_gate("T", [0, 1]); c.add_gate("TICK")
    c.add_gate("T_INV", [0, 1]); c.add_gate("TICK")
    c.add_gate("CNOT", 2, [0, 1]); c.add_gate("TICK")
    c.add_gate("T", [0, 1]); c.add_gate("TICK")
    c.add_gate("CNOT", 0, 3); c.add_gate("CNOT_INV", 1, 3); c.add_gate("TICK")
    c.add_gate("T_INV", [0, 1])
    c.add_gate("M_X", [0, 1, 2])
    c.add_gate("M", 3)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4] + rec[-3]")
    ticks = [i for i, op in enumerate(c.operations) if op.name == "TICK"]
    return c, ticks


@pytest.mark.parametrize("d", (3, 5))
def test_magic_protocol_matches_the_second_reference(d):
    circuit, ticks = magic_protocol_circuit(d)
    base, steps = _reference_protocol(d)
    assert steps == len(ticks) == 6
    assert np.allclose(detector_law(circuit), base) and base[0, 0, 0] == pytest.approx(1.0)
    rng = np.random.default_rng(d)
    sites = [(st, q) for st in range(steps) for q in range(4)]
    fault_sets = []
    for st, q in sites:
        a, b = int(rng.integers(d)), int(rng.integers(d))
        fault_sets.append(((st, q, a, b),))
    for _ in range(40 if d == 3 else 25):
        k = int(rng.integers(2, 4))
        pick = rng.choice(len(sites), size=k, replace=False)
        fault_sets.append(tuple((*sites[i], int(rng.integers(d)), int(rng.integers(d))) for i in pick))
    dims = Counter()
    for faults in fault_sets:
        expected, _ = _reference_protocol(d, faults)
        law = detector_law(circuit, [Fault(ticks[st], q, a, b) for st, q, a, b in faults])
        assert np.allclose(law, expected, atol=1e-10), faults
        ok, offset, basis = flat_on_coset(law, d)
        assert ok, faults   # commuting rotations give a law that is uniform on a coset
        dims[len(basis)] += 1
    assert set(dims) >= {0, 1}

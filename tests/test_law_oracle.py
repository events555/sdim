"""
Tests of the law oracle in tests/_law.py.

The oracle computes the exact joint law of detectors and observables in two
ways: from a `sdim.dem.DetectorErrorModel` and from the circuit itself with
its own frame propagator. These tests check the two against each other, the
propagator against the frame simulator, both laws against stim at d = 2, and
the chi-square helper against the existing DEM sampler.
"""

import math
import re
import time

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.program import Program

from . import _law as law
from ._timing import cpu_clock, time_budget

TOLERANCE = 1e-12


def best_cpu_time(window, repeats=3):
    """The shortest cpu_clock time of `repeats` runs of `window`: on a shared machine one run can stall."""
    best = math.inf
    for _ in range(repeats):
        start = cpu_clock()
        window()
        best = min(best, cpu_clock() - start)
    return best


# --------------------------------------------------------------------------
# Small circuits


def single_qudit(d, channel, p, basis="z"):
    """One qudit, one N1 gate and one detector, measured in the Z or X basis."""
    c = Circuit(1, d)
    c.add_gate("RESET", 0)
    if basis == "x":
        c.add_gate("H", 0)
    c.add_gate("N1", 0, noise_channel=channel, prob=p)
    if basis == "x":
        c.add_gate("H_INV", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


def two_gates_one_detector(d, p1, p2):
    """Two N1 'f' gates in a row on the qudit that one detector reads."""
    c = Circuit(1, d)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=p1)
    c.add_gate("N1", 0, noise_channel="f", prob=p2)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


def docstring_example(d):
    """The two-data-qudit plus ancilla example of the sdim/dem.py module docstring."""
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, prob=0.001)
    c.add_gate("M", [2, 0, 1])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def repetition_code(d, rounds, p=0.02):
    """
    Three data qudits and two ancillas that measure x0 - x1 and x1 - x2.

    Each round has N1 'd' on the data, N2 after each entangling gate and N1 'f'
    before each ancilla measurement. The model has 2 * rounds + 2 detectors
    and one observable.
    """
    c = Circuit(5, d)
    c.add_gate("RESET", [0, 1, 2])
    for r in range(rounds):
        c.add_gate("RESET", [3, 4])
        c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=p)
        c.add_gate("CNOT", 0, 3)
        c.add_gate("N2", 0, 3, prob=p)
        c.add_gate("CNOT_INV", 1, 3)
        c.add_gate("N2", 1, 3, prob=p / 2)
        c.add_gate("CNOT", 1, 4)
        c.add_gate("CNOT_INV", 2, 4)
        c.add_gate("N2", 2, 4, prob=p)
        c.add_gate("N1", [3, 4], noise_channel="f", prob=2 * p)
        c.add_gate("M", [3, 4])
        if r == 0:
            c.add_gate("DETECTOR", expr="rec[-2]")
            c.add_gate("DETECTOR", expr="rec[-1]")
        else:
            c.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    c.add_gate("N1", [0, 1, 2], noise_channel="p", prob=p)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] - rec[-5]")
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1] - rec[-4]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


def mixed_gates(d):
    """
    A circuit through H, P, CZ, SWAP, CNOT and M_X, with all four channels.

    Qudit 0 starts in |+> and qudit 1 in |0>. Every gate pair is undone, so
    the final M_X and M are deterministic without noise.
    """
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("H", 0)
    c.add_gate("N1", 0, noise_channel="d", prob=0.03)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N2", 0, 1, prob=0.05)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("P", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.04)
    c.add_gate("P_INV", 0)
    c.add_gate("CZ", 0, 1)
    c.add_gate("N1", 1, noise_channel="d", prob=0.02)
    c.add_gate("N1", 0, noise_channel="p", prob=0.06)
    c.add_gate("CZ_INV", 0, 1)
    c.add_gate("SWAP", 0, 1)
    c.add_gate("N2", 1, 0, prob=0.01)
    c.add_gate("M_X", 1)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return c


def hadamards_after_noise(d):
    """
    Faults that pass through H and H_INV, whose frame rules differ by a sign.

    Qudit 0 goes |0> -> |+> -> |0> through two H gates and is measured in Z. Qudit 1 goes
    |0> -> |+> through H_INV and is measured in X.
    """
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], noise_channel="d", prob=0.05)
    c.add_gate("N2", 0, 1, prob=0.03)
    c.add_gate("H", 0)
    c.add_gate("H_INV", 1)
    c.add_gate("N1", 1, noise_channel="p", prob=0.02)
    c.add_gate("M", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] + rec[-1]")
    return c


def mixed_gates_with_mul(d):
    """`mixed_gates` with MUL gates and a scaled observable, for odd prime d."""
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], noise_channel="d", prob=0.03)
    c.add_gate("MUL", [0, 1], a=2)
    c.add_gate("N2", 0, 1, prob=0.05)
    c.add_gate("CZ", 1, 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.04)
    c.add_gate("CZ_INV", 1, 0)
    c.add_gate("MUL", 1, a=d - 1)
    c.add_gate("M_X", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="2 * rec[-1] - rec[-2]")
    return c


CASES = {
    "single_d_2": lambda: single_qudit(2, "d", 0.1),
    "single_d_3": lambda: single_qudit(3, "d", 0.1),
    "single_d_5": lambda: single_qudit(5, "d", 0.1),
    "single_f_3": lambda: single_qudit(3, "f", 0.2),
    "single_f_5": lambda: single_qudit(5, "f", 0.2),
    "single_p_z_basis_3": lambda: single_qudit(3, "p", 0.2),
    "single_p_x_basis_2": lambda: single_qudit(2, "p", 0.2, basis="x"),
    "single_p_x_basis_5": lambda: single_qudit(5, "p", 0.2, basis="x"),
    "two_gates_2": lambda: two_gates_one_detector(2, 0.1, 0.25),
    "two_gates_3": lambda: two_gates_one_detector(3, 0.1, 0.25),
    "two_gates_5": lambda: two_gates_one_detector(5, 0.1, 0.25),
    "docstring_2": lambda: docstring_example(2),
    "docstring_3": lambda: docstring_example(3),
    "docstring_5": lambda: docstring_example(5),
    "repetition_2_rounds_2": lambda: repetition_code(2, 2),
    "repetition_3_rounds_2": lambda: repetition_code(3, 2),
    "repetition_5_rounds_1": lambda: repetition_code(5, 1),
    "mixed_2": lambda: mixed_gates(2),
    "mixed_3": lambda: mixed_gates(3),
    "mixed_5": lambda: mixed_gates(5),
    "hadamards_2": lambda: hadamards_after_noise(2),
    "hadamards_3": lambda: hadamards_after_noise(3),
    "hadamards_5": lambda: hadamards_after_noise(5),
    "mixed_mul_3": lambda: mixed_gates_with_mul(3),
    "mixed_mul_5": lambda: mixed_gates_with_mul(5),
}


# --------------------------------------------------------------------------
# DEM law against circuit law


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("merge", [True, False])
def test_dem_law_equals_circuit_law(case, merge):
    circuit = CASES[case]()
    dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
    from_dem = law.dem_law(dem)
    from_circuit = law.circuit_law(circuit)
    assert from_dem.shape == (circuit.dimension,) * (dem.num_detectors + dem.num_observables)
    assert math.isclose(from_circuit.sum(), 1.0, abs_tol=TOLERANCE)
    assert law.total_variation(from_dem, from_circuit) < TOLERANCE


def test_line_expansion_keeps_the_law():
    circuit = docstring_example(3)
    dem = DetectorErrorModel.from_circuit(circuit)
    assert law.total_variation(law.dem_law(dem.to_lines()), law.circuit_law(circuit)) < TOLERANCE


def test_n2_prob_dist_matches_uniform_prob():
    """A prob_dist that spells out depolarizing noise gives the law of N2 with prob."""
    d, p = 3, 0.07
    distribution = np.full(d ** 4, p / (d ** 4 - 1))
    distribution[0] = 1.0 - p
    with_dist = Circuit(2, d)
    with_prob = Circuit(2, d)
    for c, params in ((with_dist, {"prob_dist": distribution}), (with_prob, {"prob": p})):
        c.add_gate("RESET", [0, 1])
        c.add_gate("N2", 0, 1, **params)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-2]")
        c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    assert law.total_variation(law.circuit_law(with_dist), law.circuit_law(with_prob)) < TOLERANCE


# --------------------------------------------------------------------------
# Hand-computed laws


def test_hand_law_single_flip_channel():
    p = 0.2
    expected = np.array([1 - p, p / 2, p / 2])
    circuit = single_qudit(3, "f", p)
    assert np.allclose(law.circuit_law(circuit), expected, atol=TOLERANCE, rtol=0)
    assert np.allclose(law.dem_law(DetectorErrorModel.from_circuit(circuit)), expected, atol=TOLERANCE, rtol=0)


def test_hand_law_single_depolarizing_channel():
    # Of the 8 non-identity Paulis X^x Z^z at d = 3, two have x = 0 and three each have x = 1 and x = 2.
    p = 0.1
    expected = np.array([1 - p + 2 * p / 8, 3 * p / 8, 3 * p / 8])
    circuit = single_qudit(3, "d", p)
    assert np.allclose(law.circuit_law(circuit), expected, atol=TOLERANCE, rtol=0)
    assert np.allclose(law.dem_law(DetectorErrorModel.from_circuit(circuit)), expected, atol=TOLERANCE, rtol=0)


def test_hand_law_two_gates_add_instead_of_xor():
    # Each gate shifts the detector by 1 or 2 with probability p / 2 each. Two shifts add mod 3:
    # 1 + 2 = 0, 1 + 1 = 2 and 2 + 2 = 1.
    p1, p2 = 0.1, 0.25
    a, b = p1 / 2, p2 / 2
    expected = np.array([
        (1 - p1) * (1 - p2) + 2 * a * b,
        (1 - p1) * b + a * (1 - p2) + a * b,
        (1 - p1) * b + a * (1 - p2) + a * b,
    ])
    circuit = two_gates_one_detector(3, p1, p2)
    assert np.allclose(law.circuit_law(circuit), expected, atol=TOLERANCE, rtol=0)
    for merge in (True, False):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        assert np.allclose(law.dem_law(dem), expected, atol=TOLERANCE, rtol=0)
    # The XOR rule p1 (1 - p2) + (1 - p1) p2 for the chance of any shift is wrong at d = 3.
    xor = p1 * (1 - p2) + (1 - p1) * p2
    assert abs((1 - expected[0]) - xor) > 1e-3


def test_hand_law_of_a_dem_with_two_targets():
    # One mechanism on the line spanned by (1, 2) and one on (0, 1), at d = 3.
    q1, q2 = 0.3, 0.6
    dem = DetectorErrorModel(3, 1, 1, [ErrorMechanism(q1, [{0: 1, 1: 2}]), ErrorMechanism(q2, [{1: 1}])])
    expected = np.zeros((3, 3))
    for a, pa in ((0, 1 - q1 + q1 / 3), (1, q1 / 3), (2, q1 / 3)):
        for b, pb in ((0, 1 - q2 + q2 / 3), (1, q2 / 3), (2, q2 / 3)):
            expected[a % 3, (2 * a + b) % 3] += pa * pb
    assert np.allclose(law.dem_law(dem), expected, atol=TOLERANCE, rtol=0)


# --------------------------------------------------------------------------
# The propagator against the frame simulator


@pytest.mark.parametrize("case", sorted(CASES))
def test_propagator_matches_frame_simulator_fault_by_fault(case):
    """
    `Program.simulate(building_error_mechanism=True)` injects one Pauli per shot: every
    non-identity Pauli of every noise gate, in circuit order. The oracle's propagator must give
    the same detector and observable values for each of them.
    """
    circuit = CASES[case]()
    table = law.circuit_fault_table(circuit)
    shifts = [shift for _, entries in table for _, _, shift in entries]
    _, (detectors, observables) = Program(circuit).simulate(
        shots=max(len(shifts), 2), building_error_mechanism=True, raw_detector_output=True)
    simulated = np.concatenate([detectors, observables], axis=0).T[:len(shifts)]
    assert np.array_equal(simulated, np.array(shifts))


def test_propagate_fault_public_entry_point():
    circuit = docstring_example(5)
    # An X on qudit 1 after the first N1 layer (operation 4 is N1 on qudit 1): D0 = -1, D1 = 0, L0 = 1.
    assert circuit.operations[4].name == "N1" and circuit.operations[4].qudit_index == 1
    assert law.propagate_fault(circuit, 5, {1: (1, 0)}) == (4, 0, 1)
    # A Z fault is invisible to Z-basis measurements.
    assert law.propagate_fault(circuit, 5, {1: (0, 3)}) == (0, 0, 0)
    # A fault after the last gate changes nothing.
    assert law.propagate_fault(circuit, len(circuit.operations), {0: (1, 1)}) == (0, 0, 0)
    with pytest.raises(ValueError, match="position"):
        law.propagate_fault(circuit, len(circuit.operations) + 1, {0: (1, 0)})
    with pytest.raises(ValueError, match="qudit 3"):
        law.propagate_fault(circuit, 0, {3: (1, 0)})


# --------------------------------------------------------------------------
# d = 2 against stim


_STIM_NAMES = {"RESET": "R", "CNOT": "CX", "CNOT_INV": "CX", "H": "H", "H_INV": "H", "M": "M", "M_X": "MX",
               "P": "S", "P_INV": "S_DAG", "CZ": "CZ", "CZ_INV": "CZ", "SWAP": "SWAP"}
_STIM_NOISE = {"d": "DEPOLARIZE1", "f": "X_ERROR", "p": "Z_ERROR"}


def stim_law(circuit, stim):
    """The law of stim's detector error model for a d = 2 sdim circuit."""
    lines = []
    num_observables = 0
    for op in circuit.operations:
        name = op.name
        if name in _STIM_NAMES:
            qudits = [op.qudit_index] + ([op.target_index] if op.target_index is not None else [])
            lines.append(f"{_STIM_NAMES[name]} " + " ".join(map(str, qudits)))
        elif name == "N1":
            lines.append(f"{_STIM_NOISE[op.params['noise_channel']]}({op.params['prob']!r}) {op.qudit_index}")
        elif name == "N2":
            lines.append(f"DEPOLARIZE2({op.params['prob']!r}) {op.qudit_index} {op.target_index}")
        elif name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            targets = " ".join(f"rec[{r}]" for r in re.findall(r"rec\[(-?\d+)\]", op.params["expr"]))
            if name == "DETECTOR":
                lines.append("DETECTOR " + targets)
            else:
                lines.append(f"OBSERVABLE_INCLUDE({num_observables}) " + targets)
                num_observables += 1
        else:
            raise AssertionError(f"no stim translation for {name}")
    stim_circuit = stim.Circuit("\n".join(lines))
    num_detectors = stim_circuit.num_detectors
    num_targets = num_detectors + num_observables
    distributions = []
    for instruction in stim_circuit.detector_error_model(flatten_loops=True):
        if instruction.type != "error":
            continue
        shift = [0] * num_targets
        for target in instruction.targets_copy():
            assert not target.is_separator()
            shift[target.val if target.is_relative_detector_id() else num_detectors + target.val] ^= 1
        p = instruction.args_copy()[0]
        distributions.append([(1 - p, [0] * num_targets), (p, shift)])
    return law.law_from_alternatives(2, num_targets, distributions)


@pytest.mark.parametrize("case", sorted(name for name in CASES if CASES[name]().dimension == 2))
def test_laws_equal_stim_at_qubit_dimension(case):
    stim = pytest.importorskip("stim")
    circuit = CASES[case]()
    assert circuit.dimension == 2
    expected = stim_law(circuit, stim)
    assert law.total_variation(law.circuit_law(circuit), expected) < TOLERANCE
    assert law.total_variation(law.dem_law(DetectorErrorModel.from_circuit(circuit)), expected) < TOLERANCE


# --------------------------------------------------------------------------
# Comparing laws


def test_total_variation():
    assert law.total_variation([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert math.isclose(law.total_variation([1.0, 0.0, 0.0], [0.0, 0.5, 0.5]), 1.0)
    assert math.isclose(law.total_variation([0.7, 0.2, 0.1], [0.6, 0.2, 0.2]), 0.1)
    with pytest.raises(ValueError, match="shapes"):
        law.total_variation(np.zeros(3), np.zeros((3, 3)))


def test_marginal():
    circuit = docstring_example(3)
    full = law.circuit_law(circuit)
    assert np.array_equal(law.marginal(full, [0, 1, 2]), full)
    assert np.allclose(law.marginal(full, [2, 0]), full.sum(axis=1).T, atol=TOLERANCE, rtol=0)
    assert math.isclose(float(law.marginal(full, [])), 1.0, abs_tol=TOLERANCE)

    # The marginal on a subset is the law of the circuit that keeps only those targets.
    reduced = Circuit(3, 3)
    for op in circuit.operations:
        if op.name == "DETECTOR" and op.params["expr"] == "rec[-3]":
            continue
        reduced.operations.append(op)
    assert law.total_variation(law.marginal(full, [1, 2]), law.circuit_law(reduced)) < TOLERANCE

    with pytest.raises(ValueError, match="repeat"):
        law.marginal(full, [0, 0])
    with pytest.raises(ValueError, match="outside"):
        law.marginal(full, [3])


def test_chi_square_survival_closed_forms():
    for x in (0.0, 0.3, 1.0, 4.0, 25.0, 80.0):
        assert math.isclose(law.chi_square_survival(x, 2), math.exp(-x / 2), rel_tol=1e-12)
        assert math.isclose(law.chi_square_survival(x, 1), math.erfc(math.sqrt(x / 2)), rel_tol=1e-10)
        assert math.isclose(law.chi_square_survival(x, 4), math.exp(-x / 2) * (1 + x / 2), rel_tol=1e-12)
    with pytest.raises(ValueError):
        law.chi_square_survival(1.0, 0)


def test_chi_square_survival_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for dof in (1, 2, 3, 7, 30, 200, 1000):
        for x in (0.01, 0.5, 2.0, 9.0, 40.0, 150.0, 400.0, 1500.0):
            expected = stats.chi2.sf(x, dof)
            assert math.isclose(law.chi_square_survival(x, dof), expected, rel_tol=1e-9, abs_tol=1e-300), (x, dof)


SAMPLER_CASES = ["two_gates_3", "docstring_3", "docstring_5", "repetition_2_rounds_2", "mixed_mul_5"]


@pytest.mark.parametrize("case", SAMPLER_CASES)
def test_dem_sampler_passes_chi_square_against_the_law(case):
    """
    A seeded draw from the existing DEM sampler is consistent with the exact law at significance
    1e-6. The noise is made stronger than in the law tests so that many outcomes have counts.
    """
    circuit = CASES[case]()
    for op in circuit.operations:
        if op.name in ("N1", "N2"):
            op.params = dict(op.params, prob=min(0.3, 10 * op.params["prob"]))
    dem = DetectorErrorModel.from_circuit(circuit)
    expected = law.circuit_law(circuit)
    detectors, observables = dem.sample(200_000, seed=20261208)
    result = law.chi_square_test(detectors, observables, expected)
    assert result.passed, result
    assert result.impossible == 0
    assert result.dof >= 2


def test_chi_square_rejects_a_wrong_law():
    """The XOR-merged model of two gates on one detector has the wrong law at d = 3."""
    p1, p2 = 0.3, 0.4
    circuit = two_gates_one_detector(3, p1, p2)
    dem = DetectorErrorModel.from_circuit(circuit)
    # At 200000 shots the slightly-off law below gives a statistic of about 31 against a threshold
    # of 27.6, which fails for some seeds; at 10**6 shots it is about 146.
    detectors, observables = dem.sample(1_000_000, seed=7)
    assert law.chi_square_test(detectors, observables, law.circuit_law(circuit)).passed

    xor = p1 * (1 - p2) + (1 - p1) * p2
    wrong = law.circuit_law(single_qudit(3, "f", xor))
    assert law.total_variation(wrong, law.circuit_law(circuit)) > 0.01
    result = law.chi_square_test(detectors, observables, wrong)
    assert not result.passed
    assert result.p_value < 1e-12

    # A law with slightly different noise strength fails too.
    slightly_off = law.circuit_law(two_gates_one_detector(3, p1 * 1.05, p2))
    assert not law.chi_square_test(detectors, observables, slightly_off).passed


def test_chi_square_rejects_impossible_outcomes():
    # The law of a Z-only channel in the Z basis puts all its mass on 0.
    point_mass = law.circuit_law(single_qudit(3, "p", 0.2))
    assert np.array_equal(point_mass, [1.0, 0.0, 0.0])
    zeros = np.zeros((1000, 1), dtype=np.int64)
    accepted = law.chi_square_test(zeros, None, point_mass)
    assert accepted.passed and accepted.num_bins == 1 and accepted.dof == 0
    zeros[17, 0] = 2
    rejected = law.chi_square_test(zeros, None, point_mass)
    assert not rejected.passed and rejected.impossible == 1 and rejected.p_value == 0.0


def test_chi_square_pools_rare_outcomes():
    expected = np.array([0.9, 0.0999, 0.00005, 0.00005])
    rng = np.random.default_rng(5)
    samples = rng.choice(4, size=20_000, p=expected).reshape(-1, 1)
    result = law.chi_square_test(samples, None, expected)
    # Expected counts 18000, 1998, 1 and 1: the two rare outcomes pool to 2, below 20, and join the
    # smallest other bin.
    assert result.num_bins == 2 and result.dof == 1
    assert result.passed


def test_chi_square_checks_its_input():
    uniform = np.full((3, 3), 1 / 9)
    with pytest.raises(ValueError, match="targets"):
        law.chi_square_test(np.zeros((10, 1), dtype=np.int64), None, uniform)
    with pytest.raises(ValueError, match="outside"):
        law.chi_square_test(np.full((10, 1), 3), np.zeros((10, 1), dtype=np.int64), uniform)
    with pytest.raises(ValueError, match="no shots"):
        law.chi_square_test(np.zeros((0, 1), dtype=np.int64), np.zeros((0, 1), dtype=np.int64), uniform)
    with pytest.raises(ValueError, match="sum to 1"):
        law.chi_square_test(np.zeros((10, 2), dtype=np.int64), None, uniform * 2)


# --------------------------------------------------------------------------
# Refusals


def test_refuses_laws_that_are_too_large():
    circuit = repetition_code(5, 2)  # 7 targets at d = 5 is 78125 outcomes
    with pytest.raises(ValueError, match="outcomes"):
        law.circuit_law(circuit)
    with pytest.raises(ValueError, match="outcomes"):
        law.dem_law(DetectorErrorModel.from_circuit(circuit))
    small = docstring_example(3)
    with pytest.raises(ValueError, match="outcomes"):
        law.circuit_law(small, max_outcomes=26)
    assert law.circuit_law(small, max_outcomes=27).shape == (3, 3, 3)


def test_refuses_large_channels_before_building_them():
    """The count of a channel comes from arithmetic on d, so the refusal costs nothing at any d."""
    def refuse():
        for d, targets in ((4093, 1), (1000003, 0), (2147483629, 1)):
            for channel in ("d", "f", "p"):
                c = Circuit(1, d)
                c.add_gate("RESET", 0)
                c.add_gate("N1", 0, noise_channel=channel, prob=0.01)
                c.add_gate("M", 0)
                if targets:
                    c.add_gate("DETECTOR", expr="rec[-1]")
                noise = c.operations[1]
                assert law.alternative_count(noise, d) == (d * d - 1 if channel == "d" else d - 1)
                if channel == "d" or d > 65537:
                    with pytest.raises(ValueError, match="alternatives, above the limit"):
                        law.channel_alternatives(noise, d)
                    with pytest.raises(ValueError, match="alternatives, above the limit"):
                        law.circuit_fault_table(c)
                    # With a detector the outcome count d**1 is refused first.
                    with pytest.raises(ValueError, match="above the limit"):
                        law.circuit_law(c)
        c = Circuit(2, 17)
        c.add_gate("N2", 0, 1, prob=0.01)
        assert law.alternative_count(c.operations[0], 17) == 17 ** 4 - 1
        with pytest.raises(ValueError, match="alternatives, above the limit"):
            law.channel_alternatives(c.operations[0], 17)

    assert best_cpu_time(refuse) < time_budget(0.5)

    # The largest channels the default limit accepts.
    assert len(law.channel_alternatives(single_qudit(256, "d", 0.1).operations[1], 256)) == 256 ** 2 - 1
    c = Circuit(2, 16)
    c.add_gate("N2", 0, 1, prob=0.01)
    assert len(law.channel_alternatives(c.operations[0], 16)) == 16 ** 4 - 1


def test_refuses_a_long_repetition_code_quickly():
    """The outcome count is checked before the circuit is prepared."""
    circuit = repetition_code(3, 3000)  # 6002 detectors and 6003 records

    def refuse():
        with pytest.raises(ValueError, match="outcomes, above the limit"):
            law.circuit_law(circuit)

    assert best_cpu_time(refuse) < time_budget(0.5)


def test_expression_cost_does_not_grow_with_the_record_count():
    """A detector late in a long circuit reads a few records. Only those are evaluated."""
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    for _ in range(5000):
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0] + 2 * rec[4999] - rec[-2]")
    times = []
    for _ in range(3):  # the best of three: one call can stall on a shared machine
        start = time.perf_counter()
        assert law.propagate_fault(c, 1, {0: (1, 0)}) == (1,) * 5000 + (2,)
        times.append(time.perf_counter() - start)
    assert min(times) < time_budget(1.0)


def test_refuses_a_long_noise_chain_before_propagating():
    """Fault propagation is quadratic in the circuit length, so its step count is checked first."""
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    for _ in range(5000):
        c.add_gate("N1", 0, noise_channel="f", prob=1e-4)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    def refuse_chain():
        with pytest.raises(ValueError, match="steps, above the limit of 10000000.*max_steps"):
            law.circuit_law(c)
        with pytest.raises(ValueError, match="steps, above the limit of 10000000.*max_steps"):
            law.circuit_fault_table(c)

    assert best_cpu_time(refuse_chain) < time_budget(0.5)

    # Noise at the end of a circuit walks nothing, but every fault is still charged, so the
    # table cannot grow without bound: 1000 N1 'd' gates at d = 256 are 65 million faults.
    late = Circuit(1, 256)
    for _ in range(1000):
        late.add_gate("N1", 0, noise_channel="d", prob=1e-4)

    def refuse_late():
        with pytest.raises(ValueError, match="steps, above the limit"):
            law.circuit_fault_table(late)
        with pytest.raises(ValueError, match="steps, above the limit"):
            law.circuit_law(late)

    assert best_cpu_time(refuse_late) < time_budget(0.5)

    # A shorter chain is under the limit, and a lower limit refuses it.
    short = Circuit(1, 3, c.operations[:201] + c.operations[-2:])
    with pytest.raises(ValueError, match="above the limit of 1000"):
        law.circuit_law(short, max_steps=1000)
    dem = DetectorErrorModel.from_circuit(short)
    assert law.total_variation(law.circuit_law(short), law.dem_law(dem)) < TOLERANCE


def test_refuses_convolutions_that_cost_too_much():
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.1, [{0: 1}, {1: 1}])] * 50)
    assert law.dem_law(dem).shape == (3, 3)
    # Listing costs 50 mechanisms * 9 alternatives * 3 = 1350 steps.
    with pytest.raises(ValueError, match="1350 steps, above the limit of 1000.*max_work"):
        law.dem_law(dem, max_work=1000)
    # Each convolution touches 9 shifts * 9 outcomes = 81 entries, so the 50 need 4050.
    with pytest.raises(ValueError, match="array entries, above the limit of 4000.*max_work"):
        law.dem_law(dem, max_work=4000)
    assert law.dem_law(dem, max_work=4050).shape == (3, 3)

    many = DetectorErrorModel(3, 1, 0, [ErrorMechanism(1e-9, [{0: 1}] * 9)] * 3000)

    def refuse():
        with pytest.raises(ValueError, match="above the limit of 100000000"):
            law.dem_law(many)

    assert best_cpu_time(refuse) < time_budget(0.5)


def test_refuses_a_detector_that_is_not_deterministic():
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="not deterministic"):
        law.circuit_law(c)

    # M_X reads the Z frame, which the M before it replaced with a fresh random value.
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    c.add_gate("M", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="not deterministic"):
        law.circuit_law(c)


def test_refuses_expressions_that_are_not_linear():
    for expr, message in (("rec[-1] + 1", "constant term"), ("rec[-1] * rec[-2]", "not linear"),
                          ("rec[-1] ** 2", "not linear"), ("rec[-3]", "does not exist"),
                          ("rec[0 - 1]", "other than an integer"), ("rec[-1] +", "DETECTOR 0.*not valid Python"),
                          ("rec[-1] + shift", "DETECTOR 0.*NameError"), ("rec[-1] + 'a'", "DETECTOR 0.*TypeError"),
                          ("rec[-1] * 0.5", "not linear"), ("len(rec)", "DETECTOR 0.*cannot evaluate")):
        c = Circuit(2, 5)
        c.add_gate("RESET", [0, 1])
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr=expr)
        with pytest.raises(ValueError, match=message):
            law.circuit_law(c)


def test_refuses_bad_alternatives():
    with pytest.raises(ValueError, match="sum to"):
        law.law_from_alternatives(3, 1, [[(0.5, (0,)), (0.4, (1,))]])
    with pytest.raises(ValueError, match="entries"):
        law.law_from_alternatives(3, 2, [[(1.0, (0,))]])
    with pytest.raises(ValueError, match="not a probability"):
        law.law_from_alternatives(3, 1, [[(1.5, (0,)), (-0.5, (1,))]])
    with pytest.raises(ValueError, match="names target 2"):
        law.dem_law(DetectorErrorModel(3, 1, 1, [ErrorMechanism(0.1, [{2: 1}])]))


def test_empty_models():
    assert law.dem_law(DetectorErrorModel(3, 0, 0, [])).shape == ()
    assert float(law.dem_law(DetectorErrorModel(3, 0, 0, []))) == 1.0
    no_noise = law.dem_law(DetectorErrorModel(3, 2, 0, []))
    assert no_noise[0, 0] == 1.0 and no_noise.sum() == 1.0

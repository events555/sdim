"""
The qudit T and T_INV gates: their matrices and the convention behind them, their place in the gate
table, the dimensions they exist at, and the named error every stabilizer simulator and every DEM
builder raises on them (they point to sdim.magic).
"""

import random
from math import comb

import cirq
import numpy as np
import pytest

from sdim import Circuit, Program, cirq_statevector_from_circuit, read_circuit, write_circuit
from sdim.circuit import CircuitInstruction
from sdim.dem import DetectorErrorModel, _compile, compile_unit_responses
from sdim.dem_legacy import DetectorErrorModel as LegacyDetectorErrorModel
from sdim.gatedata import GateData, _is_odd_prime, t_phase_exponent, t_phase_order
from sdim.program import MEASUREMENT_DTYPE, simulate_frame
from sdim.random_circuit import generate_random_clifford_circuit
from sdim.circuit_io import GeneralizedTGate, GeneralizedTGateInverse
from sdim.unitary import (generate_p_matrix, generate_t_inv_matrix, generate_t_matrix, generate_x_matrix,
                          generate_z_matrix)
from tests._statevector import branches, gate_matrix, pauli_matrix

PRIMES = (3, 5, 7, 11)
# Composite dimensions, where sdim has no T gate.  q = 2 has one: T = diag(1, exp(i pi / 4)).
BAD_DIMENSIONS = (4, 6, 9)
mp = np.linalg.matrix_power


def _pauli_label(m, d):
    """(x, z) when m is a unit multiple of X^x Z^z, else None."""
    column = np.flatnonzero(np.abs(m[:, 0]) > 1e-9)
    if len(column) != 1:
        return None
    x = int(column[0])
    for z in range(d):
        p = pauli_matrix(d, x, z)
        c = m[x, 0] / p[x, 0]
        if abs(abs(c) - 1) < 1e-9 and np.allclose(m, c * p, atol=1e-9):
            return x, z
    return None


def _is_clifford(u, d):
    """u maps X and Z to Paulis (up to phase), so it maps every Pauli to a Pauli."""
    x, z = pauli_matrix(d, 1, 0), pauli_matrix(d, 0, 1)
    return all(_pauli_label(u @ g @ u.conj().T, d) is not None for g in (x, z))


def _proportional(a, b):
    """The unit c with a = c b, or None."""
    i = np.argmax(np.abs(b))
    c = a.flat[i] / b.flat[i]
    return c if abs(abs(c) - 1) < 1e-9 and np.allclose(a, c * b, atol=1e-9) else None


# --------------------------------------------------------------------------
# The matrices and the convention


@pytest.mark.parametrize("d", PRIMES)
def test_t_is_unitary_with_the_stated_phases(d):
    t = generate_t_matrix(d)
    assert np.allclose(t @ t.conj().T, np.eye(d))
    assert np.allclose(t @ generate_t_inv_matrix(d), np.eye(d))
    assert np.allclose(generate_t_inv_matrix(d), t.conj().T)
    exponents, order = [t_phase_exponent(k, d) for k in range(d)], t_phase_order(d)
    assert [t_phase_exponent(k, d, inverse=True) for k in range(d)] == [-e % order for e in exponents]
    assert [t_phase_exponent(k + d, d) for k in range(d)] == exponents == [t_phase_exponent(k - d, d) for k in range(d)]
    if d == 3:
        assert (exponents, order) == ([0, 1, 8], 9)
        xi = np.exp(2j * np.pi / 9)
        assert np.allclose(t, np.diag([1, xi, xi ** -1]))
    else:
        assert order == d and exponents == [k ** 3 * pow(6, -1, d) % d for k in range(d)]
        assert all((6 * e - k ** 3) % d == 0 for k, e in enumerate(exponents))
    # The oracle writes T out on its own; the two must agree.
    assert np.allclose(gate_matrix("T", d), t) and np.allclose(gate_matrix("T_INV", d), t.conj().T)


@pytest.mark.parametrize("d", PRIMES)
def test_t_to_the_d(d):
    """T^3 = Z at q = 3 (so T has order 9); T^q = I for q >= 5."""
    t = generate_t_matrix(d)
    if d == 3:
        assert np.allclose(mp(t, 3), generate_z_matrix(3))
        assert np.allclose(mp(t, 9), np.eye(3))
    else:
        assert np.allclose(mp(t, d), np.eye(d))


@pytest.mark.parametrize("d", PRIMES)
def test_t_is_third_level(d):
    """T is not Clifford, and T (X^a Z^b) T^dag is Clifford for every a, b."""
    t = generate_t_matrix(d)
    assert not _is_clifford(t, d)
    for a in range(d):
        for b in range(d):
            conjugated = t @ pauli_matrix(d, a, b) @ t.conj().T
            assert _is_clifford(conjugated, d), (a, b)
            # A Pauli only when there is no X part.
            assert (_pauli_label(conjugated, d) is not None) == (a == 0)
    assert np.allclose(t @ generate_z_matrix(d) @ t.conj().T, generate_z_matrix(d))


@pytest.mark.parametrize("d", PRIMES)
def test_t_conjugates_x_as_documented(d):
    """
    q = 3: T X T^dag = xi X diag(1, w^-1, 1) = xi X (P Z)^-1, and diag(1, w^-1, 1) = w^(k^2 + k).
    q >= 5: T X T^dag = w^(1/6) X P Z.
    """
    w = np.exp(2j * np.pi / d)
    t, x, z, p = generate_t_matrix(d), generate_x_matrix(d), generate_z_matrix(d), generate_p_matrix(d)
    conjugated = t @ x @ t.conj().T
    if d == 3:
        xi = np.exp(2j * np.pi / 9)
        assert np.allclose(conjugated, xi * x @ np.diag([1, w ** -1, 1]))
        assert np.allclose(np.diag([1, w ** -1, 1]), np.diag([w ** (k * k + k) for k in range(3)]))
        assert np.allclose(conjugated, xi * x @ np.linalg.inv(p @ z))
        assert _is_clifford(np.diag([1, w ** -1, 1]), 3)
    else:
        assert np.allclose(conjugated, w ** pow(6, -1, d) * x @ p @ z)


@pytest.mark.parametrize("d", PRIMES)
def test_relation_to_howard_vala(d):
    """arXiv:1206.1598, Eq. (24) for q >= 5 and Eq. (27) / (29) at q = 3."""
    t = generate_t_matrix(d)
    if d == 3:
        zeta = np.exp(2j * np.pi / 9)
        z1, g1, e1 = 1, 2, 0
        v = [0, (6 * z1 + 2 * g1 + 3 * e1) % 9, (6 * z1 + g1 + 6 * e1) % 9]
        assert v == [0, 1, 8]
        assert np.allclose(np.diag([zeta ** k for k in v]), t)
    else:
        w = np.exp(2j * np.pi / d)
        i12 = pow(12, -1, d)
        z1, g1, e1 = pow(2, -1, d), 1, -i12 % d
        v = [(i12 * k * (g1 + k * (6 * z1 + (2 * k - 3) * g1)) + k * e1) % d for k in range(d)]
        assert np.allclose(np.diag([w ** k for k in v]), t)


@pytest.mark.parametrize("d", PRIMES)
def test_relation_to_campbell_anwar_browne(d):
    """arXiv:1205.3104, Eqs. (6) and (7): M_d = c T^-1 P^-1 at q = 3 (m = 2), c T P^-1 Z^(-1/2) for q >= 5 (m = 1)."""
    m = 2 if d == 3 else 1
    lam = [d * comb(j, 3) - j * comb(d, 3) + comb(d + 1, 4) for j in range(d)]
    cab = np.diag([np.exp(2j * np.pi * l * d ** (m - 2) / d ** m) for l in lam])
    t, p, z = generate_t_matrix(d), generate_p_matrix(d), generate_z_matrix(d)
    p_inv = np.linalg.inv(p)
    if d == 3:
        assert _proportional(cab, np.linalg.inv(t) @ p_inv) is not None
    else:
        assert _proportional(cab, t @ p_inv @ mp(z, (-pow(2, -1, d)) % d)) is not None


@pytest.mark.parametrize("d", PRIMES)
def test_relation_to_watson_campbell_anwar_browne(d):
    """arXiv:1503.08800: Eq. (7) at q = 3 is T itself; Eq. (6) for q >= 5 is T^6."""
    t = generate_t_matrix(d)
    if d == 3:
        gamma = np.exp(2j * np.pi / 9)
        assert np.allclose(np.diag([gamma ** (j ** 3) for j in range(3)]), t)
    else:
        w = np.exp(2j * np.pi / d)
        watson = np.diag([w ** (j ** 3 % d) for j in range(d)])
        assert np.allclose(watson, mp(t, 6))
        assert np.allclose(t, mp(watson, pow(6, -1, d)))


# The checks tests/test_unitary_protocols.py runs on the gates of sdim.unitary, which exist at every q.
_CIRQ_CHECKS = [getattr(cirq.testing, name) for name in (
    "assert_specifies_has_unitary_if_unitary",
    "assert_has_consistent_qid_shape",
    "assert_has_consistent_apply_unitary",
    "assert_all_implemented_act_on_effects_match_unitary",
    "assert_decompose_is_consistent_with_unitary",
    "assert_unitary_is_consistent",
    "assert_controlled_and_controlled_by_identical",
    "assert_controlled_unitary_consistent",
) if hasattr(cirq.testing, name)]


@pytest.mark.parametrize("d", (3, 5, 7))
def test_cirq_gates(d):
    assert np.allclose(cirq.unitary(GeneralizedTGate(d)), generate_t_matrix(d))
    assert np.allclose(cirq.unitary(GeneralizedTGateInverse(d)), generate_t_inv_matrix(d))
    assert isinstance(GeneralizedTGate(d) ** -1, GeneralizedTGateInverse)
    assert isinstance(GeneralizedTGateInverse(d) ** -1, GeneralizedTGate)
    unhandled = object()
    for gate in (GeneralizedTGate(d), GeneralizedTGateInverse(d)):
        u = cirq.unitary(gate)
        for k in (-1, 0, 1, 2, -2, 3):
            power = cirq.pow(gate, k, unhandled)
            if power is unhandled:
                assert k not in (-1, 1)
                with pytest.raises(TypeError):
                    gate ** k
                continue
            assert cirq.has_unitary(power) is True
            np.testing.assert_allclose(cirq.unitary(power), np.linalg.matrix_power(u, k), atol=1e-9)
            if abs(k) <= 1:
                for check in _CIRQ_CHECKS:
                    check(power)
        assert cirq.pow(gate, 0.5, unhandled) is unhandled


# --------------------------------------------------------------------------
# The gate table


def test_gate_ids_do_not_move():
    """
    The existing gates keep their ids; T and T_INV come after MUL, and T_DAG is T_INV.  The other
    gates that only sdim.magic runs come after T_INV (tests/test_magic_gates.py checks them).
    """
    order = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV",
             "SWAP", "M", "M_X", "RESET", "N1", "N2", "DETECTOR", "LOGICAL_OBSERVABLE", "TICK", "MUL", "T", "T_INV"]
    for d in (2, 3, 4, 5):
        gate_data = GateData(d)
        ids = {name: gate.gate_id for name, gate in gate_data.gateMap.items()}
        assert {name: ids[name] for name in order} == {n: i for i, n in enumerate(order)}
        assert min(i for name, i in ids.items() if name not in order) == len(order)
        assert gate_data.get_gate_id("T_DAG") == 24
        assert gate_data.gateMap["T"].arg_count == 1 and gate_data.gateMap["T_INV"].arg_count == 1


def test_random_circuits_have_no_t_and_keep_their_seeds():
    """The default gate set of the random circuits has no T, and a seed gives the circuit it gave before T existed."""
    assert not {op.name for op in generate_random_clifford_circuit(4, 300, 3, seed=1).operations} & {"T", "T_INV"}
    circuit = generate_random_clifford_circuit(4, 12, 3, measurement_rounds=1, seed=7)
    assert [(op.name, op.qudit_index) for op in circuit.operations] == [
        ("H_INV", 1), ("P_INV", 0), ("P", 0), ("H_INV", 0), ("X_INV", 1), ("H", 0), ("P_INV", 3), ("P", 1),
        ("P", 3), ("H", 0), ("X", 0), ("Z_INV", 3), ("M", 0), ("M", 1), ("M", 2), ("M", 3)]


@pytest.mark.parametrize("d", (3, 5))
def test_add_gate_and_circuit_io_round_trip(d, tmp_path):
    c = Circuit(3, d)
    c.add_gate("T", [0, 1])
    c.add_gate("T_INV", 2)
    c.add_gate("t_dag", 0)
    c.add_gate("CNOT", 0, 1)
    assert [(op.name, op.qudit_index) for op in c.operations] == [("T", 0), ("T", 1), ("T_INV", 2), ("T_INV", 0),
                                                                  ("CNOT", 0)]
    with pytest.raises(ValueError, match="T acts on one qudit and takes no target"):
        c.add_gate("T", 0, 1)
    path = write_circuit(c, "t_gates.chp", directory=str(tmp_path))
    back = read_circuit(path)
    assert back.dimension == d and back.num_qudits == 3
    assert [(op.name, op.qudit_index, op.target_index) for op in back.operations] == \
           [(op.name, op.qudit_index, op.target_index) for op in c.operations]


@pytest.mark.parametrize("d", (3, 5))
def test_cirq_export_matches_the_oracle(d):
    """Cirq simulates T through sdim.unitary; the oracle has its own matrices.  Both give the same state."""
    rng = np.random.default_rng(d)
    c = Circuit(3, d)
    names = ["H", "T", "T_INV", "P", "CNOT", "CZ", "X", "Z_INV", "H_INV", "SWAP"]
    for _ in range(25):
        name = names[int(rng.integers(len(names)))]
        if name in ("CNOT", "CZ", "SWAP"):
            a, b = (int(q) for q in rng.choice(3, size=2, replace=False))
            c.add_gate(name, a, b)
        else:
            c.add_gate(name, int(rng.integers(3)))
    (weight, record, psi), = list(branches(c))
    assert weight == 1 and record == ()
    state = cirq_statevector_from_circuit(c)
    assert abs(abs(np.vdot(psi.reshape(-1), state)) - 1) < 1e-5


# --------------------------------------------------------------------------
# Dimensions without a T gate


@pytest.mark.parametrize("d", BAD_DIMENSIONS)
@pytest.mark.parametrize("name", ["T", "T_INV", "T_DAG"])
def test_no_t_gate_at_two_or_composite_dimensions(d, name):
    primary = "T" if name == "T" else "T_INV"
    c = Circuit(2, d)
    with pytest.raises(ValueError, match=f"{primary} is defined only for d = 2 and the odd prime dimensions .* not d = {d}"):
        c.add_gate(name, 0)
    assert c.operations == []
    with pytest.raises(ValueError, match="odd prime dimension"):
        generate_t_matrix(d)
    with pytest.raises(ValueError, match="odd prime dimension"):
        t_phase_exponent(1, d)
    with pytest.raises(ValueError, match="odd prime dimension"):
        t_phase_order(d)
    with pytest.raises(ValueError, match="odd prime dimension"):
        (GeneralizedTGate if name == "T" else GeneralizedTGateInverse)(d)


@pytest.mark.parametrize("d", BAD_DIMENSIONS)
def test_read_circuit_refuses_t_at_bad_dimensions(d, tmp_path):
    path = tmp_path / "t.chp"
    path.write_text(f"#\nd {d}\nH 0\nT 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gate line 'T 0': T is defined only for d = 2 and the odd prime dimensions"):
        read_circuit(str(path))


# --------------------------------------------------------------------------
# Every simulator and DEM builder refuses T and T_INV


def _magic_circuit(d, name):
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("N1", 1, prob=0.1)
    c.add_gate("CNOT", 0, 1)
    c.add_gate(name, 0)
    c.add_gate("N2", 1, 2, prob=0.1)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] - rec[-3]")
    return c


def _refused(name, where, index=3):
    return rf"^{where} does not support {name} \(instruction {index}\): T and T_INV are not Clifford gates\. " \
           r"Use sdim\.magic for circuits with T gates\.$"


PROGRAM = r"Program \(the stabilizer tableau and the Pauli frame simulator\)"


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("name", ["T", "T_INV"])
def test_program_refuses_t_before_it_builds_a_tableau(d, name):
    with pytest.raises(ValueError, match=_refused(name, PROGRAM)):
        Program(_magic_circuit(d, name))
    # Also with a starting tableau of its own.
    start = Circuit(3, d)
    start.add_gate("H", 0)
    prep = Program(start)
    prep.simulate()
    with pytest.raises(ValueError, match=_refused(name, PROGRAM)):
        Program(_magic_circuit(d, name), tableau=prep.stabilizer_tableau)


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("name", ["T", "T_INV"])
@pytest.mark.parametrize("kwargs", [{}, {"shots": 1}, {"shots": 4}, {"shots": 3, "force_tableau": True},
                                    {"shots": 3, "record_tableau": True}, {"shots": 4, "raw_detector_output": True},
                                    {"shots": 4, "building_error_mechanism": True}])
def test_program_simulate_refuses_t_added_after_construction(d, name, kwargs):
    """A Program holds its circuits by reference, so simulate checks them again in every mode."""
    circuit = _magic_circuit(d, "H")
    program = Program(circuit)
    circuit.operations[3] = CircuitInstruction(circuit.gate_data, name, 0)
    with pytest.raises(ValueError, match=_refused(name, PROGRAM)):
        program.simulate(**kwargs)


@pytest.mark.parametrize("d", (3, 5))
def test_program_refuses_t_from_any_start_and_in_appended_circuits(d):
    # A start that is not a computational basis state takes the tableau path for every shot.
    start = Circuit(3, d)
    start.add_gate("H", 0)
    prep = Program(start)
    prep.simulate()
    circuit = _magic_circuit(d, "H")
    program = Program(circuit, tableau=prep.stabilizer_tableau)
    circuit.operations[3] = CircuitInstruction(circuit.gate_data, "T", 0)
    with pytest.raises(ValueError, match=_refused("T", PROGRAM)):
        program.simulate(shots=3)
    # In an appended circuit the index counts over all the program's instructions.
    first = Circuit(3, d)
    first.add_gate("H", [0, 1])
    program = Program(first)
    with pytest.raises(ValueError, match=_refused("T_INV", PROGRAM, index=5)):
        program.append_circuit(_magic_circuit(d, "T_INV"))
    assert len(program.circuits) == 1


@pytest.mark.parametrize("d", (3, 5))
def test_tableau_apply_gate_refuses_t(d):
    c = _magic_circuit(d, "T")
    with pytest.raises(ValueError, match=r"^The stabilizer tableau simulator does not support T: .*sdim\.magic"):
        Program(_magic_circuit(d, "H")).apply_gate(c.operations[3])


def test_composite_tableau_refuses_t_built_without_add_gate():
    """add_gate refuses T at q = 4, but an instruction built by hand still reaches no simulator."""
    c = Circuit(2, 4)
    c.add_gate("H", 0)
    instruction = CircuitInstruction(c.gate_data, "T", 0)
    program = Program(c)
    with pytest.raises(ValueError, match="sdim.magic"):
        program.apply_gate(instruction)
    c.operations.append(instruction)
    for kwargs in ({}, {"shots": 3}, {"shots": 3, "force_tableau": True}):
        with pytest.raises(ValueError, match=_refused("T", PROGRAM, index=1)):
            program.simulate(**kwargs)
    with pytest.raises(ValueError, match=_refused("T", PROGRAM, index=1)):
        Program(c)


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("name", ["T", "T_INV"])
def test_frame_simulator_refuses_t(d, name):
    with pytest.raises(ValueError, match=_refused(name, "The Pauli frame simulator")):
        Program._build_ir([_magic_circuit(d, name)], 2, sample_noise=False)
    # simulate_frame on an IR that holds T anyway (built for a Clifford circuit, then edited).
    clifford = _magic_circuit(d, "H")
    ir_array, _, detector_info, noise_model = Program._build_ir([clifford], 2, sample_noise=False)
    ir_array["gate_id"][3] = 23 if name == "T" else 24
    reference = np.zeros((3, 1), dtype=MEASUREMENT_DTYPE)
    with pytest.raises(ValueError, match=_refused(name, r"The Pauli frame simulator \(simulate_frame\)")):
        simulate_frame(ir_array, reference, 3, d, 2, None, detector_info, noise_model)


@pytest.mark.parametrize("d", (3, 5))
@pytest.mark.parametrize("name", ["T", "T_INV"])
def test_dems_refuse_t(d, name):
    c = _magic_circuit(d, name)
    with pytest.raises(ValueError, match=_refused(name, r"sdim\.dem")):
        DetectorErrorModel.from_circuit(c)
    with pytest.raises(ValueError, match=_refused(name, r"sdim\.dem")):
        DetectorErrorModel.from_circuit(c, merge=False, check_dimension_prime=False)
    with pytest.raises(ValueError, match=_refused(name, r"sdim\.dem")):
        compile_unit_responses(c)
    with pytest.raises(ValueError, match=_refused(name, r"sdim\.dem")):
        _compile(c, backward=False)
    with pytest.raises(ValueError, match=_refused(name, r"sdim\.dem_legacy")):
        LegacyDetectorErrorModel.from_circuit(c)


def test_the_same_circuit_without_t_still_runs():
    """The refusal is about T alone: replacing it with a Clifford gate gives a working circuit."""
    c = _magic_circuit(3, "P")
    np.random.seed(1)
    random.seed(1)
    Program(c).simulate(shots=4)
    assert DetectorErrorModel.from_circuit(c).num_detectors == 1


# --------------------------------------------------------------------------
# Large dimensions: nothing here costs anything in q

LARGE_PRIMES = (65537, 1000003, 2147483629)
# Composites that a weak primality test could take for primes: strong pseudoprimes to the first bases
# (2047, 1373653, 25326001) and a product of two primes near sqrt(2**31).
LARGE_COMPOSITES = (65535, 1000001, 2047, 1373653, 25326001, 46327 * 46337)


def test_prime_test_is_exact_below_two_to_the_31():
    rng = random.Random(5)
    from sympy import isprime
    for n in [rng.randrange(2 ** 31) for _ in range(3000)] + list(LARGE_PRIMES) + list(LARGE_COMPOSITES) + [2, 3, 9]:
        assert _is_odd_prime(n) == (isprime(n) and n != 2), n


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_t_circuit_builds_and_round_trips(d, tmp_path):
    gate_data = GateData(d)
    assert gate_data.get_gate_id("T") == 23 and gate_data.get_gate_id("T_DAG") == 24
    assert t_phase_order(d) == d
    assert (6 * t_phase_exponent(d - 2, d) - (d - 2) ** 3) % d == 0
    assert (t_phase_exponent(5, d) + t_phase_exponent(5, d, inverse=True)) % d == 0
    c = Circuit(4, d)
    for q in range(4):
        c.add_gate("T", q)
        c.add_gate("H", q)
        c.add_gate("T_INV", q)
        c.add_gate("T_DAG", q)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    back = read_circuit(write_circuit(c, "large.chp", directory=str(tmp_path)))
    assert back.dimension == d
    assert [(op.name, op.qudit_index, op.target_index) for op in back.operations] == \
           [(op.name, op.qudit_index, op.target_index) for op in c.operations]
    # The Cirq gate objects need no matrix to exist either.
    assert GeneralizedTGate(d).d == d and (GeneralizedTGate(d) ** -1).d == d


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_t_phases_take_numpy_integers(d):
    """NumPy integers for k and d give the same Python ints as plain ints."""
    for k in (0, 1, 2, d - 1, 12345):
        for numpy_k in (np.int64(k), np.uint32(k), np.int32(k % 2 ** 31)):
            for numpy_d in (np.int64(d), np.uint64(d)):
                for inverse in (False, True):
                    value = t_phase_exponent(numpy_k, numpy_d, inverse)
                    assert type(value) is int and value == t_phase_exponent(int(numpy_k), d, inverse)
        assert type(t_phase_order(np.int64(d))) is int and t_phase_order(np.int64(d)) == t_phase_order(d)
    with pytest.raises(TypeError):
        t_phase_exponent(1.0, d)
    with pytest.raises(TypeError):
        t_phase_order(float(d))


@pytest.mark.parametrize("d", LARGE_COMPOSITES)
def test_large_composite_dimensions_have_no_t(d):
    c = Circuit(1, d)
    with pytest.raises(ValueError, match=f"T is defined only for d = 2 and the odd prime dimensions .* not d = {d}"):
        c.add_gate("T", 0)
    with pytest.raises(ValueError, match="odd prime dimension"):
        t_phase_exponent(1, d)


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_refusals(d):
    c = _magic_circuit(d, "T")
    with pytest.raises(ValueError, match=_refused("T", PROGRAM)):
        Program(c)
    clifford = _magic_circuit(d, "H")
    program = Program(clifford)
    with pytest.raises(ValueError, match="sdim.magic"):
        program.apply_gate(c.operations[3])
    clifford.operations[3] = c.operations[3]
    for kwargs in ({}, {"shots": 4}, {"shots": 3, "force_tableau": True}, {"shots": 4, "building_error_mechanism": True}):
        with pytest.raises(ValueError, match=_refused("T", PROGRAM)):
            program.simulate(**kwargs)
    with pytest.raises(ValueError, match=_refused("T", "The Pauli frame simulator")):
        Program._build_ir([c], 2, sample_noise=False)
    ir_array, _, detector_info, noise_model = Program._build_ir([_magic_circuit(d, "H")], 2, sample_noise=False)
    ir_array["gate_id"][3] = 23
    with pytest.raises(ValueError, match=_refused("T", r"The Pauli frame simulator \(simulate_frame\)")):
        simulate_frame(ir_array, np.zeros((3, 1), dtype=MEASUREMENT_DTYPE), 3, d, 2, None, detector_info, noise_model)
    for build in (DetectorErrorModel.from_circuit, compile_unit_responses, lambda x: _compile(x, backward=False)):
        with pytest.raises(ValueError, match=_refused("T", r"sdim\.dem")):
            build(c)
    # The legacy DEM lists q**2 - 1 errors per N1 gate; the refusal comes before that.
    with pytest.raises(ValueError, match=_refused("T", r"sdim\.dem_legacy")):
        LegacyDetectorErrorModel.from_circuit(c)


def _large_t_circuit(d, num_qudits=50, layers=400):
    c = Circuit(num_qudits, d)
    for layer in range(layers):
        c.add_gate("T" if layer % 2 else "T_INV", list(range(num_qudits)))
        c.add_gate("CNOT", list(range(0, num_qudits, 2)), list(range(1, num_qudits, 2)))
        c.add_gate("N1", 0, prob=0.01)
    c.add_gate("M", list(range(num_qudits)))
    return c


def test_memory_and_refusals_do_not_depend_on_d():
    """
    A circuit of 30,450 gates, 20,000 of them T or T_INV, takes the same memory at q = 5 and
    q = 2147483629, and the refusals work at both.  The last refusals scan the whole circuit,
    since its only T_INV comes last.  (Their time is measured in the task report, not asserted.)
    """
    import tracemalloc
    peaks = {}
    for d in (5, 2147483629):
        tracemalloc.start()
        c = _large_t_circuit(d)
        peaks[d] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        with pytest.raises(ValueError, match="sdim.magic"):
            Program(c)
        with pytest.raises(ValueError, match="sdim.magic"):
            DetectorErrorModel.from_circuit(c)
        tail = _large_t_circuit(d, layers=0)
        tail.operations = [op for op in c.operations if op.name not in ("T", "T_INV")] + [c.operations[0]]
        with pytest.raises(ValueError, match=r"T_INV \(instruction 10450\): T and T_INV"):
            Program(tail)
        with pytest.raises(ValueError, match=r"T_INV \(instruction 10450\): T and T_INV"):
            DetectorErrorModel.from_circuit(tail)
    assert peaks[2147483629] < 1.1 * peaks[5] + 65536

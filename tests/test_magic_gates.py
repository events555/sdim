"""
The gates that only sdim.magic runs, beyond T and T_INV: CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP,
SPP_INV, and FEEDBACK (a Pauli controlled by a measurement record).  Their definitions (section 16
of sdim/tableau/MAGIC.md) at every prime q, q = 2 included, their place in the gate table, the
forms add_gate takes, the text form of circuit files, the matrices of sdim.unitary against the
statevector oracle's own, the Cirq export, and the refusals of the stabilizer simulators and the
DEM builders.
"""

import random

import cirq
import numpy as np
import pytest

from sdim import Circuit, Program, cirq_statevector_from_circuit, read_circuit, write_circuit
from sdim.dem import DetectorErrorModel, compile_unit_responses
from sdim.dem_legacy import DetectorErrorModel as LegacyDetectorErrorModel
from sdim.gatedata import (GateData, MAGIC_ONLY_CLIFFORD_GATES, NON_CLIFFORD_GATES, p_phase_exponent,
                           parse_pauli_product, t_phase_exponent, t_phase_order)
from sdim.unitary import (generate_ccz_matrix, generate_ch_matrix, generate_cs_matrix, generate_h_matrix,
                          generate_p_matrix, generate_pauli_rotation_matrix, generate_t_matrix, weyl_matrix)
from tests._statevector import branches, detector_law, gate_matrix, p_phases, pauli_matrix, pauli_product, \
    record_law, rotation_matrix, t_phases

SMALL = (2, 3, 5, 7)
LARGE = (65537, 1000003, 2147483629)
NEW = ("CS", "CS_INV", "CCZ", "CH", "TPP", "TPP_INV", "SPP", "SPP_INV", "FEEDBACK")


def _is_pauli(m, d, n):
    """Whether m is a unit times a Pauli X^x Z^z on n qudits."""
    column = np.flatnonzero(np.abs(m[:, 0]) > 1e-9)
    if len(column) != 1:
        return False
    x = np.array(np.unravel_index(int(column[0]), (d,) * n))
    shift = np.ones((1, 1))
    for xi in x:
        shift = np.kron(shift, np.linalg.matrix_power(pauli_matrix(d, 1, 0), int(xi)))
    diagonal = shift.conj().T @ m
    if not np.allclose(diagonal, np.diag(np.diag(diagonal)), atol=1e-9):
        return False
    values = np.diag(diagonal) / diagonal[0, 0]
    k = np.array(np.unravel_index(np.arange(d ** n), (d,) * n)).T
    z = [round(np.angle(values[d ** (n - 1 - i)]) / (2 * np.pi / d)) % d for i in range(n)]
    return abs(abs(diagonal[0, 0]) - 1) < 1e-9 and np.allclose(values, np.exp(2j * np.pi * (k @ z % d) / d))


def _is_clifford(u, d):
    """u maps X and Z of every qudit to a Pauli up to a phase."""
    n = round(np.log(u.shape[0]) / np.log(d))
    return all(_is_pauli(u @ weyl_matrix(d, [(qudit, x, z)], n) @ u.conj().T, d, n)
               for qudit in range(n) for x, z in ((1, 0), (0, 1)))


def _proportional(a, b, tol=1e-9):
    i = np.argmax(np.abs(b))
    if abs(b.flat[i]) < tol:
        return False
    c = a.flat[i] / b.flat[i]
    return abs(abs(c) - 1) < tol and np.allclose(a, c * b, atol=tol)


def _local(text, d):
    """The factors of a product renumbered 0, 1, ... in their order, and the sign."""
    factors, negated = pauli_product(parse_pauli_product(text, d).text, d)
    return [(i, x, z) for i, (_, x, z) in enumerate(factors)], negated


# --------------------------------------------------------------------------
# The gate table


def test_new_gates_come_after_t_inv_with_their_aliases():
    for d in (2, 3, 4, 5):
        gate_data = GateData(d)
        ids = {name: gate.gate_id for name, gate in gate_data.gateMap.items()}
        assert [ids[name] for name in NEW] == list(range(25, 34))
        assert {name: gate_data.gateMap[name].arg_count for name in NEW} == {
            "CS": 2, "CS_INV": 2, "CCZ": 3, "CH": 2, "TPP": 0, "TPP_INV": 0, "SPP": 0, "SPP_INV": 0, "FEEDBACK": 0}
        for alias, name in (("CS_DAG", "CS_INV"), ("TPP_DAG", "TPP_INV"), ("SPP_DAG", "SPP_INV"), ("T_DAG", "T_INV")):
            assert gate_data.get_gate_id(alias) == ids[name]
    assert NON_CLIFFORD_GATES == ("T", "T_INV", "CS", "CS_INV", "CCZ", "CH", "TPP", "TPP_INV")
    assert MAGIC_ONLY_CLIFFORD_GATES == ("SPP", "SPP_INV", "FEEDBACK")


def test_t_at_q_2_is_the_qubit_t_gate():
    assert t_phase_order(2) == 8
    assert [t_phase_exponent(k, 2) for k in range(4)] == [0, 1, 0, 1]
    assert [t_phase_exponent(k, 2, inverse=True) for k in range(2)] == [0, 7]
    t = generate_t_matrix(2)
    assert np.allclose(t, np.diag([1, np.exp(1j * np.pi / 4)]))
    assert np.allclose(t @ t, generate_p_matrix(2)) and np.allclose(generate_p_matrix(2), np.diag([1, 1j]))
    assert np.allclose(gate_matrix("T", 2), t)
    c = Circuit(1, 2)
    c.add_gate("T", 0)
    c.add_gate("T_DAG", 0)
    assert [op.name for op in c.operations] == ["T", "T_INV"]


# --------------------------------------------------------------------------
# Definitions


@pytest.mark.parametrize("d", SMALL)
def test_cs_is_the_controlled_p(d):
    cs = generate_cs_matrix(d)
    p = generate_p_matrix(d)
    for j in range(d):
        assert np.allclose(cs[j * d:(j + 1) * d, j * d:(j + 1) * d], np.linalg.matrix_power(p, j))
    assert np.allclose(generate_cs_matrix(d, inverse=True), cs.conj().T)
    assert np.allclose(gate_matrix("CS", d), cs) and np.allclose(gate_matrix("CS_INV", d), cs.conj().T)
    if d == 2:
        assert np.allclose(cs, np.diag([1, 1, 1, 1j]))
    else:
        j, k = np.divmod(np.arange(d * d), d)
        assert np.allclose(np.diag(cs), np.exp(2j * np.pi * (j * k * (k - 1) // 2 % d) / d))
    assert not _is_clifford(cs, d)


@pytest.mark.parametrize("d", SMALL)
def test_ccz_is_the_cubic_phase(d):
    ccz = generate_ccz_matrix(d)
    a, b, c = np.unravel_index(np.arange(d ** 3), (d, d, d))
    assert np.allclose(np.diag(ccz), np.exp(2j * np.pi * (a * b * c % d) / d))
    if d == 2:
        assert np.allclose(ccz, np.diag([1] * 7 + [-1]))


@pytest.mark.parametrize("d", SMALL)
def test_ch_is_the_controlled_power_of_a_clifford_of_order_q(d):
    ch = generate_ch_matrix(d)
    assert np.allclose(gate_matrix("CH", d), ch)
    u = ch[d:2 * d, d:2 * d]
    for j in range(d):
        assert np.allclose(ch[j * d:(j + 1) * d, j * d:(j + 1) * d], np.linalg.matrix_power(u, j))
    assert np.allclose(np.linalg.matrix_power(u, d), np.eye(d))
    assert _is_clifford(u, d)
    # U = T_Y Z T_Y^dag, with T_Y the T gate about the Weyl operator Y = W(1, 1).
    t_y = generate_pauli_rotation_matrix(d, "Y0", 1, "TPP")
    assert np.allclose(u, t_y @ np.diag(np.exp(2j * np.pi * np.arange(d) / d)) @ t_y.conj().T)
    if d == 2:
        assert np.allclose(u, np.array([[1, 1], [1, -1]]) / np.sqrt(2))
        w = generate_p_matrix(2) @ generate_h_matrix(2)
        t = generate_t_matrix(2)
        cz = np.diag([1, 1, 1, -1])
        xtim = np.kron(np.eye(2), w @ t @ w.conj().T) @ cz @ np.kron(np.eye(2), w @ t.conj().T @ w.conj().T)
        assert np.allclose(ch, xtim)
    # CH X_c CH^dag is a Clifford, so CH is in the third level of the hierarchy.
    x_c = weyl_matrix(d, [(0, 1, 0)], 2)
    assert _is_clifford(ch @ x_c @ ch.conj().T, d)


@pytest.mark.parametrize("d", (3, 5))
def test_controlled_fourier_is_not_in_the_third_level(d):
    """
    |j> H^j: H has order 4 at odd q (H^2 maps |k> to |-k>), not q, so the gate does not even commute
    with Z_c^q = 1 in the way a controlled power of an order-q gate does: C(H) X_c C(H)^dag is not a
    Clifford, and the controlled Fourier gate is not in the third level.  CH is used instead.
    """
    h = generate_h_matrix(d)
    assert not np.allclose(np.linalg.matrix_power(h, d), np.eye(d))
    controlled = np.zeros((d * d, d * d), dtype=complex)
    for j in range(d):
        controlled[j * d:(j + 1) * d, j * d:(j + 1) * d] = np.linalg.matrix_power(h, j)
    x_c = weyl_matrix(d, [(0, 1, 0)], 2)
    assert not _is_clifford(controlled @ x_c @ controlled.conj().T, d)


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("text", ["Z0", "X0*Y1*Z2", "Y1*X0", "Z2^-1*X1^2", "X0*Z0^2*Y2"])
def test_rotations_about_a_pauli_product(d, text):
    if d == 2 and "^2" in text:
        text = text.replace("^2", "")
    if d == 2 and "X0*Z0" in text:
        text = "Y0*Y2"
    product = parse_pauli_product(text, d)
    tpp = generate_pauli_rotation_matrix(d, text, 3, "TPP")
    spp = generate_pauli_rotation_matrix(d, text, 3, "SPP")
    w = weyl_matrix(d, product.factors, 3, product.negated)
    factors, negated = pauli_product(product.text, d)
    assert np.allclose(tpp, rotation_matrix(d, factors, 3, t_phases(d), negated))
    assert np.allclose(spp, rotation_matrix(d, factors, 3, p_phases(d), negated))
    assert np.allclose(generate_pauli_rotation_matrix(d, text, 3, "TPP_INV"), tpp.conj().T)
    assert np.allclose(generate_pauli_rotation_matrix(d, text, 3, "SPP_INV"), spp.conj().T)
    # On the eigenspace w^j of the product, TPP is the phase t(j) of T and SPP the phase p(j) of P.
    values, vectors = np.linalg.eig(w)
    for value, vector in zip(values, vectors.T):
        j = round(np.angle(value) / (2 * np.pi / d)) % d
        assert np.allclose(tpp @ vector, np.exp(2j * np.pi * t_phase_exponent(j, d) / t_phase_order(d)) * vector)
        assert np.allclose(spp @ vector, np.exp(2j * np.pi * p_phase_exponent(j, d) / (4 if d == 2 else d)) * vector)
    assert _is_clifford(spp, d)
    if d == 2:
        assert np.allclose(tpp @ tpp, spp)


@pytest.mark.parametrize("d", SMALL)
def test_rotations_about_z_are_t_and_p(d):
    assert np.allclose(generate_pauli_rotation_matrix(d, "Z0", 1, "TPP"), generate_t_matrix(d))
    assert np.allclose(generate_pauli_rotation_matrix(d, "Z0", 1, "SPP"), generate_p_matrix(d))


def test_qubit_rotations_follow_xtim_and_stim():
    """At q = 2 the -1 eigenspace of P gets exp(i pi / 4) under TPP, and SPP is Stim's SPP."""
    stim = pytest.importorskip("stim")
    for text in ("X0*Y1*Z2", "!X0*Z2", "Y0*!Y1", "Z1", "X2*Y0"):
        spp = generate_pauli_rotation_matrix(2, text, 3, "SPP")
        for name, matrix in (("SPP", spp), ("SPP_DAG", spp.conj().T)):
            reference = stim.Circuit(f"I 0 1 2\n{name} {text}").to_tableau().to_unitary_matrix(endian="big")
            assert _proportional(matrix, reference, tol=1e-6), (name, text)   # Stim's matrix is complex64
        product = parse_pauli_product(text, 2)
        w = weyl_matrix(2, product.factors, 3, product.negated)
        minus = (np.eye(8) - w) / 2
        tpp = generate_pauli_rotation_matrix(2, text, 3, "TPP")
        assert np.allclose(tpp, np.eye(8) - minus + np.exp(1j * np.pi / 4) * minus)


# --------------------------------------------------------------------------
# Pauli products


def test_pauli_product_text():
    assert parse_pauli_product("X0*Y1*Z2", 5).factors == ((0, 1, 0), (1, 1, 1), (2, 0, 1))
    assert parse_pauli_product(" X0 * Z3^-1 ", 7).text == "X0*Z3^6"
    assert parse_pauli_product("X0^2*Z0", 5).factors == ((0, 2, 1),)
    assert parse_pauli_product("X0^2*Z0", 5).text == "X0^2*Z0"
    assert parse_pauli_product("Y4^3", 5).text == "Y4^3"
    assert parse_pauli_product("!X0*!Z1", 2) == parse_pauli_product("X0*Z1", 2)
    assert parse_pauli_product("X0*!Z1", 2).text == "!X0*Z1"
    assert parse_pauli_product([(0, 1, 2), (3, 0, 4)], 5).text == "X0*Z0^2*Z3^4"
    big = 2147483629
    assert parse_pauli_product("X0^-1*Z1^2147483628", big).factors == ((0, big - 1, 0), (1, 0, big - 1))
    for bad, d in (("", 3), ("X0*X0", 3), ("X0*Z0", 2), ("Y0*Z0", 3), ("Q0", 3), ("X0*", 3), ("X0^3", 3),
                   ("!X0", 3), ("X", 3), ("X0 Z1", 3)):
        with pytest.raises(ValueError):
            parse_pauli_product(bad, d)
    with pytest.raises(ValueError, match="names qudit 4, but the circuit has 3 qudits"):
        parse_pauli_product("X4", 3, num_qudits=3)


# --------------------------------------------------------------------------
# add_gate


def _all_gates(d):
    c = Circuit(4, d)
    c.add_gate("H", [0, 1, 2, 3])
    c.add_gate("M", 0)
    c.add_gate("T", 1)
    c.add_gate("CS", 0, 1)
    c.add_gate("CS_DAG", [0, 1], 2)
    c.add_gate("CH", 1, 3)
    c.add_gate("CCZ", [0, 1, 2, 1, 2, 3])
    c.add_gate("TPP", "X0*Y1*Z2")
    c.add_gate("TPP_DAG", pauli="!Z3" if d == 2 else "Z3^-1")
    c.add_gate("SPP", ["X0", "Y2*Z3"])
    c.add_gate("SPP_INV", "Z1")
    c.add_gate("CNOT", "rec[-1]", 3)
    c.add_gate("CX_INV", "rec[-1]", [1, 2])
    c.add_gate("CZ", 2, "rec[0]")
    c.add_gate("CY", ["rec[-1]", "rec[0]"], [1, 2])
    c.add_gate("CZ_INV", "rec[0]", 0)
    c.add_gate("M", [1, 2])
    return c


def _key(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_add_gate_forms(d):
    c = _all_gates(d)
    minus = d - 1
    assert _key(c)[6:] == [
        ("CS", 0, 1, {}), ("CS_INV", 0, 2, {}), ("CS_INV", 1, 2, {}), ("CH", 1, 3, {}),
        ("CCZ", None, None, {"qudits": (0, 1, 2)}), ("CCZ", None, None, {"qudits": (1, 2, 3)}),
        ("TPP", None, None, {"pauli": "X0*Y1*Z2"}),
        ("TPP_INV", None, None, {"pauli": "!Z3" if d == 2 else f"Z3^{minus}"}),
        ("SPP", None, None, {"pauli": "X0"}), ("SPP", None, None, {"pauli": "Y2*Z3"}),
        ("SPP_INV", None, None, {"pauli": "Z1"}),
        ("FEEDBACK", 3, None, {"rec": -1, "pauli": "X"}),
        ("FEEDBACK", 1, None, {"rec": -1, "pauli": "X_INV"}), ("FEEDBACK", 2, None, {"rec": -1, "pauli": "X_INV"}),
        ("FEEDBACK", 2, None, {"rec": 0, "pauli": "Z"}),
        ("FEEDBACK", 1, None, {"rec": -1, "pauli": "Y"}), ("FEEDBACK", 2, None, {"rec": 0, "pauli": "Y"}),
        ("FEEDBACK", 0, None, {"rec": 0, "pauli": "Z_INV"}),
        ("M", 1, None, {}), ("M", 2, None, {})]
    bulk = Circuit(4, d)
    bulk.add_gates("CCZ", np.array([0, 1, 2]))
    bulk.add_gates("CNOT", "rec[-1]", [0, 1])
    bulk.add_gates("TPP", "X1")
    assert _key(bulk) == [("CCZ", None, None, {"qudits": (0, 1, 2)}), ("FEEDBACK", 0, None, {"rec": -1, "pauli": "X"}),
                          ("FEEDBACK", 1, None, {"rec": -1, "pauli": "X"}), ("TPP", None, None, {"pauli": "X1"})]
    explicit = Circuit(4, d)
    explicit.add_gate("CCZ", qudits=(-1, 0, 1))
    explicit.add_gate("FEEDBACK", [2], rec=-3, pauli="Z")
    assert _key(explicit) == [("CCZ", None, None, {"qudits": (3, 0, 1)}),
                              ("FEEDBACK", 2, None, {"rec": -3, "pauli": "Z"})]


def test_str_of_a_circuit_names_the_qudits_of_the_new_gates():
    c = Circuit(4, 3)
    c.add_gate("M", 0)
    c.add_gate("CS", 0, 1)
    c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("TPP", "X0*Y1")
    c.add_gate("CNOT", "rec[-1]", 3)
    expected = "14 0 None\n25 0 1\n27 0 1 2\n29 X0*Y1\n33 3 rec[-1]"
    assert str(c) == expected
    c.operations = list(c.operations)
    assert str(c) == expected


@pytest.mark.parametrize("call, message", [
    (lambda c: c.add_gate("CCZ", [0, 1]), "groups of three"),
    (lambda c: c.add_gate("CCZ", [0, 1, 1]), "three different qudits"),
    (lambda c: c.add_gate("CCZ", 0, 1), "CCZ acts on three qudits"),
    (lambda c: c.add_gate("CCZ", qudits=(0, 1, 9)), "three qudit indices of the circuit's 4 qudits"),
    (lambda c: c.add_gate("CS", 0), "CS acts on two qudits"),
    (lambda c: c.add_gate("CH", 1, 1), "CH needs two different qudits"),
    (lambda c: c.add_gate("TPP"), "TPP acts on the qudits of its Pauli product"),
    (lambda c: c.add_gate("TPP", 0), "TPP acts on the qudits of its Pauli product"),
    (lambda c: c.add_gate("SPP", "X0*X0"), "appears twice"),
    (lambda c: c.add_gate("TPP", "X7"), "names qudit 7, but the circuit has 4 qudits"),
    (lambda c: c.add_gate("TPP", "X0", pauli="Z1"), "TPP takes one Pauli product"),
    (lambda c: c.add_gate("CNOT", 0, "rec[-1]"), "takes its measurement record as the control"),
    (lambda c: c.add_gate("CNOT", "rec[-1]", "rec[-2]"), "not two records"),
    (lambda c: c.add_gate("CNOT", "rec[-1]"), "needs the qudit it acts on"),
    (lambda c: c.add_gate("CNOT", ["rec[-1]", "rec[-2]"], [0, 1, 2]), "Invalid combination"),
    (lambda c: c.add_gate("CNOT", "rec[-1]", 0, prob=0.1), "takes no parameters"),
    (lambda c: c.add_gate("CY", 0, 1), "takes qudit indices|CY"),
    (lambda c: c.add_gate("FEEDBACK", 0, rec=-1, pauli="W"), "FEEDBACK pauli must be one of"),
    (lambda c: c.add_gate("FEEDBACK", 0, rec=True, pauli="X"), "integer record index"),
    (lambda c: c.add_gate("FEEDBACK", 0), "Pauli controlled by a measurement record"),
])
def test_add_gate_refusals(call, message):
    c = Circuit(4, 3)
    with pytest.raises(ValueError, match=message):
        call(c)
    assert c.operations == []


def test_text_is_still_not_a_qudit_for_other_gates():
    for name in ("H", "CNOT", "M"):
        with pytest.raises(TypeError):
            Circuit(3, 3).add_gate(name, "a")
    with pytest.raises(TypeError):
        Circuit(3, 3).add_gate("CNOT", ["x"], 1)


@pytest.mark.parametrize("d", (4, 6, 9))
def test_composite_dimensions_have_none_of_the_new_gates(d):
    for call in (lambda c: c.add_gate("CS", 0, 1), lambda c: c.add_gate("CCZ", [0, 1, 2]),
                 lambda c: c.add_gate("CH", 0, 1), lambda c: c.add_gate("TPP", "X0"), lambda c: c.add_gate("SPP", "X0"),
                 lambda c: c.add_gate("CNOT", "rec[-1]", 0)):
        c = Circuit(3, d)
        with pytest.raises(ValueError, match="odd prime dimensions"):
            call(c)


# --------------------------------------------------------------------------
# Circuit files


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_circuit_files_round_trip(d, tmp_path):
    c = _all_gates(d)
    if d > 2:
        c.add_gate("SPP_INV", "X1*Z1^2*Y0^2")
    path = write_circuit(c, "magic.chp", directory=str(tmp_path))
    text = open(path, encoding="utf-8").read()
    assert "\nCCZ 0 1 2\n" in text and "\nTPP X0*Y1*Z2\n" in text and "\nCNOT rec[-1] 3\n" in text
    assert "\nCNOT_INV rec[-1] 1\n" in text and "\nCY rec[0] 2\n" in text and "\nCZ_INV rec[0] 0\n" in text
    back = read_circuit(path)
    assert back.dimension == d and back.num_qudits == 4 and _key(back) == _key(c)
    assert open(write_circuit(back, "again.chp", directory=str(tmp_path)), encoding="utf-8").read() == text


def test_circuit_files_read_stim_style_lines(tmp_path):
    path = tmp_path / "stim.chp"
    path.write_text("#\nd 2\nH 0\nM 0\nTPP X0 * Y1 Z2\nSPP_DAG !X0*Z1\nCCZ 0 1 2 1 2 3\nCX rec[-1] 3\nCZ 1 rec[-1]\n",
                    encoding="utf-8")
    c = read_circuit(str(path))
    assert c.num_qudits == 4
    assert _key(c)[2:] == [("TPP", None, None, {"pauli": "X0*Y1"}), ("TPP", None, None, {"pauli": "Z2"}),
                           ("SPP_INV", None, None, {"pauli": "!X0*Z1"}),
                           ("CCZ", None, None, {"qudits": (0, 1, 2)}), ("CCZ", None, None, {"qudits": (1, 2, 3)}),
                           ("FEEDBACK", 3, None, {"rec": -1, "pauli": "X"}),
                           ("FEEDBACK", 1, None, {"rec": -1, "pauli": "Z"})]


# --------------------------------------------------------------------------
# Refusals of the stabilizer simulators and the DEM builders


def _with(d, add):
    c = Circuit(4, d)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    add(c)
    c.add_gate("M", [1, 2])
    c.add_gate("DETECTOR", expr="rec[0]")
    return c


_ADDS = {
    "CS": lambda c: c.add_gate("CS", 0, 1), "CS_INV": lambda c: c.add_gate("CS_DAG", 0, 1),
    "CCZ": lambda c: c.add_gate("CCZ", [0, 1, 2]), "CH": lambda c: c.add_gate("CH", 0, 1),
    "TPP": lambda c: c.add_gate("TPP", "X0*Z1"), "TPP_INV": lambda c: c.add_gate("TPP_DAG", "X0"),
    "SPP": lambda c: c.add_gate("SPP", "X0*Z1"), "SPP_INV": lambda c: c.add_gate("SPP_INV", "X0"),
    "FEEDBACK": lambda c: c.add_gate("CNOT", "rec[-1]", 1),
}


@pytest.mark.parametrize("d", (2, 3, 2147483629))
@pytest.mark.parametrize("name", NEW)
def test_stabilizer_simulators_and_dems_refuse_the_new_gates(d, name):
    c = _with(d, _ADDS[name])
    pattern = rf"does not support {name} \(instruction 2\): .*Use sdim\.magic"
    for build in (Program, lambda x: Program(x).simulate(shots=2), DetectorErrorModel.from_circuit,
                  compile_unit_responses, LegacyDetectorErrorModel.from_circuit,
                  lambda x: Program._build_ir([x], 2, sample_noise=False)):
        with pytest.raises(ValueError, match=pattern):
            build(c)
    clifford = _with(d, lambda x: None)
    with pytest.raises(ValueError, match=rf"^The stabilizer tableau simulator does not support {name}: "):
        Program(clifford).apply_gate(c.operations[2])
    # Added after a Program was built.
    program = Program(clifford)
    clifford.operations[2] = c.operations[2]
    with pytest.raises(ValueError, match=pattern):
        program.simulate(shots=2)


def test_refusal_messages():
    c = _with(3, _ADDS["CCZ"])
    with pytest.raises(ValueError) as refused:
        Program(c)
    assert str(refused.value) == ("Program (the stabilizer tableau and the Pauli frame simulator) does not support CCZ "
                                  "(instruction 2): CCZ is not a Clifford gate. Use sdim.magic for circuits with "
                                  "non-Clifford gates.")
    with pytest.raises(ValueError, match="the P gate about a Pauli product runs in sdim.magic only"):
        DetectorErrorModel.from_circuit(_with(3, _ADDS["SPP"]))
    with pytest.raises(ValueError, match=r"a Pauli controlled by a measurement record \(such as CNOT rec\[-1\] q\)"):
        DetectorErrorModel.from_circuit(_with(3, _ADDS["FEEDBACK"]))


# --------------------------------------------------------------------------
# The oracle and Cirq


@pytest.mark.parametrize("d", (2, 3))
def test_cirq_export_matches_the_oracle(d):
    rng = np.random.default_rng(d)
    c = Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    names = ["T", "CS", "CS_INV", "CH", "CCZ", "TPP", "TPP_INV", "SPP", "SPP_INV", "H", "P", "CNOT"]
    for _ in range(20):
        name = names[int(rng.integers(len(names)))]
        a, b, e = (int(q) for q in rng.permutation(3))
        if name in ("T", "H", "P"):
            c.add_gate(name, a)
        elif name == "CCZ":
            c.add_gate(name, [a, b, e])
        elif name.startswith(("TPP", "SPP")):
            c.add_gate(name, f"X{a}*Y{b}" if rng.integers(2) else f"Z{e}")
        else:
            c.add_gate(name, a, b)
    (weight, record, psi), = list(branches(c))
    assert abs(abs(np.vdot(psi.reshape(-1), cirq_statevector_from_circuit(c))) - 1) < 1e-5
    feedback = Circuit(2, d)
    feedback.add_gate("M", 0)
    feedback.add_gate("CNOT", "rec[-1]", 1)
    with pytest.raises(NotImplementedError, match="FEEDBACK"):
        cirq_statevector_from_circuit(feedback)


@pytest.mark.parametrize("d", SMALL)
def test_feedback_in_the_oracle(d):
    """H; M; CNOT rec[-1] 1 copies the outcome; CY at q = 2 applies Y; CZ_INV rec on an X eigenstate."""
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 1)
    c.add_gate("CNOT_INV", "rec[0]", 2)
    c.add_gate("M", [1, 2])
    law = record_law(c)
    assert set(law) == {(m, m, -m % d) for m in range(d)}
    assert all(abs(p - 1 / d) < 1e-9 for p in law.values())
    z = Circuit(2, d)
    z.add_gate("H", [0, 1])
    z.add_gate("M", 0)
    z.add_gate("CZ_INV", 1, "rec[-1]")
    z.add_gate("H_INV", 1)
    z.add_gate("M", 1)
    assert set(record_law(z)) == {(m, -m % d) for m in range(d)}
    with pytest.raises(ValueError, match="refers to rec"):
        bad = Circuit(1, d)
        bad.add_gate("CNOT", "rec[-1]", 0)
        record_law(bad)


def test_oracle_pauli_products_read_the_stored_text():
    assert pauli_product("X0*Z0^2*Y3", 5) == ([(0, 1, 2), (3, 1, 1)], False)
    assert pauli_product("!X0*Z1", 2) == ([(0, 1, 0), (1, 0, 1)], True)
    assert np.allclose(pauli_matrix(3, 1, 0), gate_matrix("X", 3))


# --------------------------------------------------------------------------
# Decompositions (section 16.3 of the note): each gate as Clifford gates and weighted T gates


def _embed(m, qudits, d, n):
    """The q^k x q^k matrix m on the given qudits of n, as a q^n x q^n matrix (qudit 0 first)."""
    k = len(qudits)
    t = m.reshape((d,) * (2 * k))
    eye = np.eye(d ** n, dtype=complex).reshape((d,) * n + (d ** n,))
    out = np.moveaxis(np.tensordot(t, eye, axes=(list(range(k, 2 * k)), list(qudits))), list(range(k)), list(qudits))
    return out.reshape(d ** n, d ** n)


def _ops_matrix(ops, d, n):
    """The unitary of the ops of sdim._magic_gates.decompose, from the oracle's own gate matrices."""
    u = np.eye(d ** n, dtype=complex)
    for op in ops:
        if op[0] == "T":
            g = _embed(np.diag(t_phases(d) ** op[2]), [op[1]], d, n)
        elif op[2] is None:
            g = _embed(gate_matrix(op[0], d, op[3]), [op[1]], d, n)
        else:
            g = _embed(gate_matrix(op[0], d), [op[1], op[2]], d, n)
        u = g @ u
    return u


def _decomposition_cases(d):
    from sdim.unitary import generate_ccz_matrix as ccz
    cases = [("CS", (0, 1), {}, _embed(generate_cs_matrix(d), [0, 1], d, 3)),
             ("CS_INV", (2, 0), {}, _embed(generate_cs_matrix(d, inverse=True), [2, 0], d, 3)),
             ("CCZ", (1, 2, 0), {}, _embed(ccz(d), [1, 2, 0], d, 3)),
             ("CH", (2, 1), {}, _embed(generate_ch_matrix(d), [2, 1], d, 3))]
    texts = ["X0*Y1*Z2", "Z1", "Y2*X0", "X1"] + (["!X0*Z1", "Y0*!Y2"] if d == 2 else
                                                 ["X0^2*Z0*Z2^-1", "Y1^2*X2^2", "X0*Z0^2", "X2^3*Z2^-2"])
    for text in texts:
        for name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
            if d == 3 and "^3" in text:
                continue
            cases.append((name, (), {"pauli": text}, generate_pauli_rotation_matrix(d, text, 3, name)))
    return cases


@pytest.mark.parametrize("d", SMALL)
def test_decompositions_are_the_gates(d):
    from sdim._magic_gates import decompose
    for name, qudits, params, reference in _decomposition_cases(d):
        ops = decompose(name, qudits, params, d)
        assert _proportional(_ops_matrix(ops, d, 3), reference, tol=1e-8), (name, params)
        assert all(op[0] != "T" or op[2] % (8 if d == 2 else 9 if d == 3 else d) for op in ops)


@pytest.mark.parametrize("d", (2, 3, 5, 65537, 2147483629))
def test_decompositions_cost_nothing_in_q(d):
    """The number of ops of every decomposition is bounded independently of q, and its numbers are residues."""
    from sdim._magic_gates import decompose
    limit = {"CS": 16, "CS_INV": 16, "CCZ": 13, "CH": 30, "TPP": 60, "SPP": 60}
    for name, qudits, params in (("CS", (0, 1), {}), ("CS_INV", (0, 1), {}), ("CCZ", (0, 1, 2), {}), ("CH", (0, 1), {}),
                                 ("TPP", (), {"pauli": "X0*Y1*Z2*X3^5*Z4^7" if d > 7 else "X0*Y1*Z2*X3*Z4"}),
                                 ("SPP", (), {"pauli": "Y0^12*X1^3" if d > 13 else "Y0*X1"})):
        ops = decompose(name, qudits, params, d)
        assert len(ops) <= limit[name], (name, len(ops))
        for op in ops:
            if op[0] == "MUL":
                assert 1 < op[3]["a"] < d
            if op[0] == "T":
                assert -d < op[2] <= d


def test_weights_of_the_decompositions():
    from sdim._magic_gates import rotation_weights
    assert rotation_weights("CCZ", 2) == {"single": 1, "pair": -1, "triple": 1}
    assert rotation_weights("CCZ", 3) == {"single": 2, "pair": -2, "triple": 2}
    assert rotation_weights("CCZ", 7) == {"single": 1, "pair": -1, "triple": 1}
    assert rotation_weights("CS", 2) == {"control": 1, "target": 1, "parity": -1}
    assert rotation_weights("CS", 3) == {"sum": 1, "difference": 1, "control": -2}
    assert rotation_weights("CS", 7) == {"sum": -3, "difference": -3, "control": -1}      # 1/2 = 4 = -3 mod 7


# --------------------------------------------------------------------------
# sdim.magic on circuits with the new gates: the law of every fault against the statevector


def _magic_cases(d):
    """Small accepted circuits with each new gate and noise inside, as (name, circuit)."""
    cases = []
    c = Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("N1", [0, 1], prob=0.01)
    for _ in range(d - 1):
        c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("H_INV", [0, 1, 2])
    c.add_gate("M", [0, 1, 2])
    for k in range(3):
        c.add_gate("DETECTOR", expr=f"rec[{k}]")
    cases.append(("CCZ", c))
    c = Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("CS", 0, 1)
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("CS_DAG", 0, 1)
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    cases.append(("CS", c))
    c = Circuit(2, d)
    c.add_gate("H", 0)
    for k in range(d):
        c.add_gate("CH", 0, 1)
        if k == 0:
            c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("H_INV", 0)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    cases.append(("CH", c))
    c = Circuit(3, d)
    c.add_gate("H", [0, 2])
    c.add_gate("TPP", "X0*Z1*Y2" if d > 2 else "X0*Z1")
    c.add_gate("N1", [0, 1, 2], prob=0.01)
    c.add_gate("TPP_DAG", "X0*Z1*Y2" if d > 2 else "X0*Z1")
    c.add_gate("SPP", "X0*X2")
    c.add_gate("N1", 2, prob=0.01)
    c.add_gate("SPP_DAG", "X0*X2")
    c.add_gate("H_INV", [0, 2])
    c.add_gate("M", [0, 1, 2])
    for k in range(3):
        c.add_gate("DETECTOR", expr=f"rec[{k}]")
    cases.append(("TPP", c))
    return cases


def _fault_points(model, rows, gate, pauli):
    from tests.test_magic_model import fault_totals, points
    F, T = fault_totals(model, rows, gate, pauli)
    return points(model, model.analysis.law(F, T))


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_magic_laws_of_the_new_gates_match_the_statevector(d):
    from sdim import magic
    from tests.test_magic_model import oracle_points, unit_rows
    rng = np.random.default_rng(d)
    for name, circuit in _magic_cases(d):
        model = magic.model(circuit, merge=False)
        rows = unit_rows(model)
        places = [(g, int(model.noise_qudits[g, 0])) for g in range(len(model.noise_instruction))]
        rotating = 0
        for g, q in places:
            for x in range(d):
                for z in range(d):
                    if x or z:
                        pauli = ((q, x, z),)
                        assert _fault_points(model, rows, g, pauli) == oracle_points(circuit, model, [(g, pauli)]), \
                            (name, g, pauli)
            rotating += any(model.tau(r) for (gate, _, _), r in rows.items() if gate == g)
        assert rotating, name
        for _ in range(6):
            picks = rng.choice(len(places), size=2, replace=False)
            faults = [(places[i][0], ((places[i][1], int(rng.integers(1, d)), int(rng.integers(d))),))
                      for i in picks.tolist()]
            from tests.test_magic_model import fault_totals, points
            F, T = {}, {}
            from tests import _magic_sparse as sparse
            for gate, pauli in faults:
                f, t = fault_totals(model, rows, gate, pauli)
                sparse.dict_add(F, f, 1, d)
                sparse.dict_add(T, t, 1, d)
            assert points(model, model.analysis.law(F, T)) == oracle_points(circuit, model, faults), (name, faults)


# --------------------------------------------------------------------------
# Weighted rotations (section 16.1 of the note) and the text form qxdem v3


@pytest.mark.parametrize("d", (3, 5, 7, 65537, 2147483629))
def test_weights_of_the_axes_and_the_text_form(d, tmp_path):
    from sdim import magic
    from sdim.magic import MagicDetectorErrorModel
    c = Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("CS", 0, 1)
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("CS_DAG", 0, 1)
    c.add_gate("T", 0)
    c.add_gate("T_DAG", 0)
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    analysis = magic.analyze(c)
    modulus = 9 if d == 3 else d
    half = (d + 1) // 2
    expected = [1, 1, -2] if d == 3 else [half, half, -1]
    signed = [w - modulus if 2 * (w % modulus) > modulus else w for w in (e % modulus for e in expected)]
    assert analysis.axis_sign.tolist() == signed + [-w for w in signed][::-1] + [1, -1]
    assert analysis.axis_weight.tolist() == [w % modulus for w in analysis.axis_sign.tolist()]
    assert analysis.axis_instruction.tolist() == [2, 2, 2, 5, 5, 5, 6, 7]
    dem = magic.to_dem(c)
    text = str(dem)
    for w in signed:
        if abs(w) != 1:
            assert f"T^{w % modulus} " in text
    assert MagicDetectorErrorModel.from_text(text) == dem
    path = tmp_path / "weighted.qxdem"
    dem.write_to_file(path)
    assert path.read_text(encoding="utf-8").startswith("# sdim extended qudit detector error model (format: qxdem v3)")
    assert MagicDetectorErrorModel.read_from_file(path) == dem
    # T^w lines read any integer power; T^1 is T.
    assert MagicDetectorErrorModel.from_text(text.replace(" T ", " T^1 ", 1)) == dem


def test_texts_without_weights_keep_their_version(tmp_path):
    from sdim import magic
    c = Circuit(1, 5)
    for gate in ("H", "T", "N1", "T_INV", "M_X"):
        c.add_gate(gate, 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    path = tmp_path / "plain.qxdem"
    magic.to_dem(c).write_to_file(path)
    assert "qxdem v2" in path.read_text(encoding="utf-8").splitlines()[0]
    assert "T^" not in str(magic.to_dem(c))


def test_a_clifford_weight_is_not_an_axis():
    from sdim.magic import MagicDetectorErrorModel
    dem = MagicDetectorErrorModel(5, 1, 0, 0, [2], [0], [0, 0], [], [], [0, 0], [], [], [], [0], [], [], [0], [], [],
                                  [0], [], [])
    assert dem.axis_weight.tolist() == [2]
    for weight, d in ((5, 5), (3, 5), (-3, 5), (3, 3), (6, 3), (5, 3)):
        with pytest.raises(ValueError, match="axis_sign must hold the weight"):
            MagicDetectorErrorModel(d, 1, 0, 0, [weight], [0], [0, 0], [], [], [0, 0], [], [], [], [0], [], [], [0], [],
                                    [], [0], [], [])


# --------------------------------------------------------------------------
# OUTPUT_QUBITS and DECISION: annotations that every simulator skips


def _annotated(d, annotate):
    """A noisy circuit with OUTPUT_QUBITS and DECISION, or with TICK at their places (annotate=False)."""
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", [0, 1], prob=0.1)
    if annotate:
        c.add_gate("OUTPUT_QUBITS", name="out", qudits=[2, -2])
    else:
        c.add_gate("TICK")
    c.add_gate("M", [0, 1])
    if annotate:
        c.add_gate("DECISION", index=0, rec="rec[-1]")
        c.add_gate("DECISION", index=3, rec=0)
    else:
        c.add_gate("TICK")
        c.add_gate("TICK")
    c.add_gate("DETECTOR", expr="rec[0] - rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1] - rec[0]")
    return c


def _same(a, b) -> bool:
    """Equality of simulation results: tuples, lists, dicts and arrays entry by entry, other objects by repr."""
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return type(b) is dict and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    return repr(a) == repr(b)


@pytest.mark.parametrize("d", (2, 3, 5, 2147483629))
def test_annotations_change_no_output(d, tmp_path):
    """Every simulator treats OUTPUT_QUBITS and DECISION as a TICK at the same place: the same samples, models and laws."""
    from sdim import magic
    plain, annotated = _annotated(d, False), _annotated(d, True)
    assert _key(annotated)[4] == ("OUTPUT_QUBITS", None, None, {"name": "out", "qudits": (2, 1)})
    assert _key(annotated)[7:9] == [("DECISION", None, None, {"index": 0, "rec": -1}),
                                    ("DECISION", None, None, {"index": 3, "rec": 0})]
    assert [op.gate_id for op in annotated.operations if op.name in ("OUTPUT_QUBITS", "DECISION")] == [34, 35, 35]
    assert "\n34 out 2 1\n" in str(annotated) and "\n35 0 rec[-1]\n" in str(annotated)
    for kwargs in ({"shots": 64}, {"shots": 8, "force_tableau": True}):
        # Program draws random outcomes from Python's random and noise from NumPy's generator.
        np.random.seed(7)
        random.seed(7)
        a = Program(plain).simulate(**kwargs)
        np.random.seed(7)
        random.seed(7)
        b = Program(annotated).simulate(**kwargs)
        assert _same(a, b), kwargs
    assert str(DetectorErrorModel.from_circuit(plain)) == str(DetectorErrorModel.from_circuit(annotated))
    if d > 2:
        assert str(magic.to_dem(plain)) == str(magic.to_dem(annotated))
    if d < 7:
        assert record_law(plain) == record_law(annotated)
    path = write_circuit(annotated, "annotated.chp", directory=str(tmp_path))
    text = open(path, encoding="utf-8").read()
    assert "\nOUTPUT_QUBITS out 2 1\n" in text and "\nDECISION 0 rec[-1]\nDECISION 3 rec[0]\n" in text
    assert _key(read_circuit(path)) == _key(annotated)


@pytest.mark.parametrize("call, message", [
    (lambda c: c.add_gate("OUTPUT_QUBITS", 0, name="out", qudits=[0]), "without qudit arguments"),
    (lambda c: c.add_gate("OUTPUT_QUBITS", qudits=[0]), "without qudit arguments"),
    (lambda c: c.add_gate("OUTPUT_QUBITS", name="a b", qudits=[0]), "a word without spaces"),
    (lambda c: c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 0]), "names a qudit twice"),
    (lambda c: c.add_gate("OUTPUT_QUBITS", name="out", qudits=[5]), "qudits of the circuit's 3 qudits"),
    (lambda c: c.add_gate("DECISION", index=-1, rec=0), "non-negative integer"),
    (lambda c: c.add_gate("DECISION", index=0, rec="r[0]"), "record index or rec"),
    (lambda c: c.add_gate("DECISION", index=0), "without qudit arguments"),
])
def test_annotation_refusals(call, message):
    c = Circuit(3, 3)
    with pytest.raises(ValueError, match=message):
        call(c)
    assert c.operations == []


# --------------------------------------------------------------------------
# CS and CCZ in sdim.magic at the large primes, against the sparse reference (no statevector)


def _expanded(circuit):
    """
    The op list of tests/_magic_sparse.py for a circuit, CS, CS_INV and CCZ expanded by
    sdim._magic_gates.decompose (weighted T ops as ("T", q, w)), and the instruction of each op.
    """
    from sdim._magic_gates import decompose
    ops, where = [], []
    d = circuit.dimension
    for index, op in enumerate(circuit.operations):
        if op.name in ("CS", "CS_INV", "CCZ"):
            qudits = op.params["qudits"] if op.name == "CCZ" else (op.qudit_index, op.target_index)
            for item in decompose(op.name, tuple(qudits), op.params, d):
                if item[0] == "T":
                    ops.append(item)
                elif item[0] == "MUL":
                    ops.append(("MUL", item[1], item[3]["a"]))
                elif item[2] is None:
                    ops.append((item[0], item[1]))
                else:
                    ops.append((item[0], item[1], item[2]))
                where.append(index)
        elif op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            continue
        elif op.target_index is not None:
            ops.append((op.name, op.qudit_index, op.target_index))
            where.append(index)
        else:
            ops.append((op.name, op.qudit_index))
            where.append(index)
    return ops, where


def _diagonal_cases(d):
    """Accepted circuits with CS, CS_INV and CCZ at any q, with their detectors as {record: coefficient}."""
    cases = []
    c = Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("CS", 0, 1)
    c.add_gate("T", 1)
    c.add_gate("CS_DAG", 0, 1)
    c.add_gate("T_DAG", 1)
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1])
    cases.append((c, [{0: 1}, {1: 1}]))
    c = Circuit(3, d)
    c.add_gate("H", [1, 2])
    c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("CS", 2, 0)
    c.add_gate("M", 0)
    c.add_gate("M_X", [1, 2])
    cases.append((c, [{0: 1}, {1: 1}, {2: 1, 0: 1}]))
    c = Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("CS_DAG", 1, 2)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("RESET", [0, 2])
    c.add_gate("H", 2)
    c.add_gate("T", 1)
    c.add_gate("CCZ", [1, 0, 2])
    c.add_gate("M_X", 2)
    cases.append((c, [{3: 1}]))
    for circuit, detectors in cases:
        for det in detectors:
            circuit.add_gate("DETECTOR", expr=" + ".join(f"{v}*rec[{r}]" for r, v in det.items()))
    return cases


@pytest.mark.parametrize("d", (3, 5, 7) + LARGE)
def test_diagonal_gates_match_the_sparse_reference(d):
    """
    The analysis of circuits with CS, CS_INV and CCZ equals the sparse reference run on the expanded
    op list: weights, rows img, gauge rows, phases, the determinism verdicts and noiseless values,
    and the law of random totals.  The reference has no cost in q.
    """
    from sdim import magic
    from tests import _magic_sparse as sparse
    from tests.test_magic_analysis import as_sparse
    rng = np.random.default_rng(d)
    verdicts_seen = set()
    for circuit, detectors in _diagonal_cases(d):
        ops, where = _expanded(circuit)
        expect = sparse.analyze(d, circuit.num_qudits, ops, detectors, compress=False)
        assert not expect.clashes
        raw = magic._analyze(circuit, False, check=False)
        assert raw.axis_sign.tolist() == expect.axis_sign
        assert raw.axis_instruction.tolist() == [where[i] for i in expect.axis_pos]
        assert [raw.img(g) for g in range(raw.num_axes)] == expect.img
        assert raw.axis_phase.tolist() == expect.b
        assert raw.target_phase.tolist() == expect.c_det

        def key(k, an=raw):
            kind, instruction, qudit = an.gauge_event(k)
            return ("start", qudit) if kind == "start" else (kind, instruction)

        def mapped(row):
            return {(event[0], event[1] if event[0] == "start" else where[event[1]]): v for event, v in row.items()}

        assert [{key(k): v for k, v in raw.kappa(g).items()} for g in range(raw.num_axes)] == \
               [mapped(row) for row in expect.kappa]
        verdicts = [sparse.determinism(expect, j) for j in range(expect.n_det)]
        assert [sparse.determinism(as_sparse(raw), j) for j in range(expect.n_det)] == verdicts
        assert all(ok for ok, _ in verdicts)
        analysis = magic.analyze(circuit)
        assert analysis.reference.tolist() == [value for _, value in verdicts]
        verdicts_seen.add(tuple(value for _, value in verdicts))
        mine = as_sparse(analysis)
        for _ in range(10):
            F = {j: int(rng.integers(1, d)) for j in range(expect.n_det) if rng.random() < 0.5}
            T = {g: int(rng.integers(1, d)) for g in range(expect.N) if rng.random() < 0.4}
            assert sparse.law_from_totals(mine, F, T) == sparse.law_from_totals(expect, F, T)


def _basis_phase(ops, state, d):
    """
    The phase exponent of the ops on a computational basis state, with exact integers: the state
    after the ops and the exponent of exp(2 pi i / m), m = 8, 9 or q.  Valid for ops that permute
    the basis with phases (CNOT, CNOT_INV, CZ, CZ_INV, MUL, T, Z), as the diagonal gates are.
    """
    from sdim.gatedata import t_phase_exponent, t_phase_order
    m = t_phase_order(d)
    per_omega = m // d           # omega = exp(2 pi i / q) is this power of the unit
    state, phase = list(state), 0
    for op in ops:
        name = op[0]
        if name == "T":
            phase += op[2] * t_phase_exponent(state[op[1]], d)
        elif name == "MUL":
            state[op[1]] = state[op[1]] * op[3]["a"] % d
        elif name in ("CNOT", "CNOT_INV"):
            state[op[2]] = (state[op[2]] + (1 if name == "CNOT" else -1) * state[op[1]]) % d
        elif name in ("CZ", "CZ_INV"):
            phase += (1 if name == "CZ" else -1) * per_omega * state[op[1]] * state[op[2]]
        else:
            raise ValueError(name)
    return state, phase % m


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_diagonal_decompositions_in_closed_form(d):
    """
    On random basis states the ops of CS, CS_INV and CCZ give back the state and the phase of the gate:
    w^(j k (k - 1) / 2) for CS (i^(j k) at q = 2), its inverse for CS_INV, and w^(a b c) for CCZ.
    Exact integers at every q; at q = 3 the T phases are ninth roots, so this checks the weights mod 9.
    """
    from sdim._magic_gates import decompose
    from sdim.gatedata import t_phase_order
    m = t_phase_order(d)
    per_omega = m // d
    rng = np.random.default_rng(d)
    for _ in range(200 if d > 7 else 50):
        j, k, c = (int(v) for v in rng.integers(d, size=3))
        cs_phase = (j * (k * k - k) // 2 * per_omega) if d > 2 else (j * k * 2)
        for name, expected in (("CS", cs_phase), ("CS_INV", -cs_phase)):
            state, phase = _basis_phase(decompose(name, (0, 1), {}, d), (j, k), d)
            assert state == [j, k] and phase == expected % m, (name, j, k)
        state, phase = _basis_phase(decompose("CCZ", (0, 1, 2), {}, d), (j, k, c), d)
        assert state == [j, k, c] and phase == j * k % d * c % d * per_omega % m


# --------------------------------------------------------------------------
# q = 2: the exact laws of small noisy circuits with the new gates, against xtim


def _stim_circuit(text):
    """
    The sdim circuit at q = 2 of the Stim text of tests/testdata/xtim/make_gate_laws.py, with the
    new gates as sdim gates (TPP, SPP, CH, CS, CCZ, FEEDBACK), not expanded.
    """
    import re
    lines = [line.split() for line in text.strip().splitlines()]
    n = 1 + max(int(q) for line in lines for q in re.findall(r"(?<![\[\-0-9])(\d+)(?![\]0-9])", " ".join(line[1:]))
                if not line[0].startswith(("DETECTOR", "OBSERVABLE")))
    c = Circuit(n, 2)
    records = 0
    for name, *args in lines:
        base, _, arg = name.partition("(")
        p = float(arg.rstrip(")")) if arg and not base.startswith("OBSERVABLE") else None
        if base in ("R", "RX"):
            if records or any(op.name != "RESET" for op in c.operations):
                c.add_gate("RESET", [int(q) for q in args])
            if base == "RX":
                c.add_gate("H", [int(q) for q in args])
        elif base in ("M", "MX"):
            c.add_gate("M" if base == "M" else "M_X", [int(q) for q in args])
            records += len(args)
        elif base in ("H", "T", "T_DAG"):
            c.add_gate(base, [int(q) for q in args])
        elif base in ("CS", "CS_DAG", "CH"):
            c.add_gate(base, int(args[0]), int(args[1]))
        elif base == "CCZ":
            c.add_gate("CCZ", [int(q) for q in args])
        elif base in ("TPP", "TPP_DAG", "SPP", "SPP_DAG"):
            c.add_gate(base, args)
        elif base == "CX" and args[0].startswith("rec"):
            c.add_gate("CNOT", args[0], int(args[1]))
        elif base in ("DEPOLARIZE1", "X_ERROR", "Z_ERROR"):
            c.add_gate("N1", [int(q) for q in args], prob=p, noise_channel={"DEPOLARIZE1": "d", "X_ERROR": "f",
                                                                             "Z_ERROR": "p"}[base])
        elif base == "DETECTOR":
            c.add_gate("DETECTOR", expr=" + ".join(args))
        elif base == "OBSERVABLE_INCLUDE":
            c.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(args))
        else:
            raise ValueError(name)
    return c


def _law_dict(law):
    return {"".join(map(str, idx)): float(law[idx]) for idx in np.ndindex(law.shape) if law[idx] > 1e-15}


def _xtim_gate_laws():
    import json
    import pathlib
    return json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "gate_laws.json").read_text("utf-8"))


@pytest.mark.parametrize("name", sorted(_xtim_gate_laws()["circuits"]))
def test_qubit_laws_match_xtim(name):
    """
    The statevector law of each circuit, with sdim's own CS, CS_DAG, CCZ, CH, TPP, SPP and feedback, equals
    the exact law that xtim computed (stored by tests/testdata/xtim/make_gate_laws.py), to 1e-12.
    """
    from sdim.stim_io import from_stim
    entry = _xtim_gate_laws()["circuits"][name]
    for circuit in (_stim_circuit(entry["stim"]), from_stim(entry["stim"])):
        ours = _law_dict(detector_law(circuit))
        assert set(ours) == set(entry["law"])
        assert max(abs(ours[k] - entry["law"][k]) for k in ours) < 1e-12


def test_qubit_laws_match_xtim_live():
    """The stored laws are what xtim computes now (runs only with SDIM_XTIM_PYTHON set)."""
    from tests._xtim import require_xtim, run_xtim
    require_xtim()
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).parent / "testdata" / "xtim" / "make_gate_laws.py"
    spec = importlib.util.spec_from_file_location("make_gate_laws", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stored = _xtim_gate_laws()["circuits"]
    for name, text in module.CIRCUITS.items():
        law = run_xtim(module.LAW, text=text)["law"]
        assert set(law) == set(stored[name]["law"])
        assert max(abs(law[k] - stored[name]["law"][k]) for k in law) < 1e-12


# --------------------------------------------------------------------------
# The sampler, the first-order lines and the corrector read weighted axes


def _weighted_noisy(d):
    """A noisy circuit with CS, CS_INV, CCZ and T, whose axes have weights other than +-1."""
    c = Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("CS", 0, 1)
    c.add_gate("N1", [0, 1, 2], prob=0.02)
    if d <= 7:
        c.add_gate("CCZ", [0, 1, 2])          # CCZ^q = 1: the other q - 1 come below
    c.add_gate("N1", [1, 2], prob=0.01, noise_channel="f")
    c.add_gate("CS_DAG", 0, 1)
    c.add_gate("T", 2)
    c.add_gate("N1", 2, prob=0.01)
    c.add_gate("T_DAG", 2)
    if d <= 7:
        for _ in range(d - 1):
            c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("CS", 1, 2)
    c.add_gate("CS_DAG", 1, 2)
    c.add_gate("H_INV", [0, 1, 2])
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")
    return c


@pytest.mark.parametrize("d", (3, 5))
def test_shot_law_of_the_sampler_with_weights(d):
    """The per-shot code of the sampler, over every coin value it reads, is uniform on the law, with weighted axes."""
    import itertools
    from sdim import magic
    from tests import _magic_reference as ref
    circuit = _weighted_noisy(d)
    if d > 3:
        circuit = None
        c = Circuit(3, d)
        c.add_gate("H", [0, 1, 2])
        c.add_gate("CS", 0, 1)
        c.add_gate("N1", [0, 1], prob=0.02)
        c.add_gate("CS_DAG", 0, 1)
        c.add_gate("H_INV", [0, 1, 2])
        c.add_gate("M", [0, 1, 2])
        c.add_gate("DETECTOR", expr="rec[0]")
        c.add_gate("DETECTOR", expr="rec[1]")
        circuit = c
    model = magic.model(circuit, merge=False)
    assert (np.abs(model.analysis.axis_sign) != 1).any()
    sampler = magic.compile_sampler(model, seed=1)
    n = model.analysis.num_targets
    rng = np.random.default_rng(d)
    for _ in range(20):
        ms = rng.choice(model.num_mechanisms, size=min(int(rng.integers(1, 3)), model.num_mechanisms), replace=False)
        faults = [(int(m), [int(v) for v in rng.integers(d, size=len(model.rows(int(m))))]) for m in ms]
        law = model.law(faults)
        _, columns = sampler._shot(faults)
        seen = set()
        for values in itertools.product(range(d), repeat=len(columns)):
            x, _ = sampler._shot(faults, dict(zip(columns, values)))
            seen.add(tuple(int(v) for v in x))
        span = ref.span_points([[row.get(j, 0) for j in range(n)] for row in law.basis], d, n)
        assert seen == {tuple((law.offset.get(j, 0) + c[j]) % d for j in range(n)) for c in span}


@pytest.mark.parametrize("d", (3, 5, 65537, 2147483629))
def test_lines_and_corrections_read_weighted_axes(d):
    """The model of a circuit with weighted axes samples, gives its first-order lines and corrects, at any q."""
    from sdim import magic
    circuit = _weighted_noisy(d)
    dem = magic.to_dem(circuit)
    assert (np.abs(dem.axis_sign) != 1).any()
    lines = dem.to_generator_lines(approximate=True)
    assert lines.num_detectors == 2
    det, obs = dem.sample(2000, seed=3)
    assert det.shape == (2000, 2) and obs.shape == (2000, 1)
    again = magic.compile_sampler(circuit, seed=3).sample(2000)
    assert np.array_equal(det, again[0]) and np.array_equal(obs, again[1])
    corrector = magic.compile_corrector(dem)
    hypothesis = magic.Hypothesis(np.zeros(2001, dtype=np.int64), np.zeros(0, dtype=np.int64),
                                  np.zeros(0, dtype=np.int64))
    result = corrector.correct(det, hypothesis)
    assert result.predictions.shape == (2000, 1)


# --------------------------------------------------------------------------
# Noiseless values r_j of weighted axes (Proposition 16.1, item 4), against the statevector


def _set_value(c, qudit, k, d):
    """Prepares |k> on a fresh qudit: X^k for small q, X then MUL k otherwise (k != 0)."""
    k %= d
    if not k:
        return
    if d <= 7:
        for _ in range(k):
            c.add_gate("X", qudit)
    else:
        c.add_gate("X", qudit)
        if k != 1:
            c.add_gate("MUL", qudit, a=k)


def _cs_value_circuit(d, k, name="CS", repeat=1):
    c = Circuit(2, d)
    c.add_gate("H", 0)
    _set_value(c, 1, k, d)
    for _ in range(repeat):
        c.add_gate(name, 0, 1)
    c.add_gate("M_X", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    return c


def _ccz_value_circuit(d, b, c_value, repeat=1):
    c = Circuit(3, d)
    c.add_gate("H", 0)
    _set_value(c, 1, b, d)
    _set_value(c, 2, c_value, d)
    for _ in range(repeat):
        c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("M_X", 0)
    c.add_gate("M", [1, 2])
    for k in range(3):
        c.add_gate("DETECTOR", expr=f"rec[{k}]")
    return c


def _point(law):
    """The one outcome of a point mass."""
    support = np.argwhere(law > 1e-9)
    assert len(support) == 1 and abs(law[tuple(support[0])] - 1) < 1e-9
    return [int(v) for v in support[0]]


def _value_cases(d):
    """
    (circuit, expected noiseless values) of the closed forms: (p(k), k) for CS, (-p(k), k) for CS_INV,
    (bc, b, c) for CCZ.  At q = 2, CS^n on |+>|k> gives the control (i^n)^k, which is a power of Z
    only for even n k: the cases there are CCZ, CS and CS_INV on |0>, and CS^2, CS^4 = CZ^(n/2).
    """
    def p(k):
        return k * (k - 1) // 2 % d
    if d == 2:
        cases = [(_ccz_value_circuit(2, b, c), [b * c, b, c]) for b in range(2) for c in range(2)]
        for name in ("CS", "CS_INV"):
            cases += [(_cs_value_circuit(2, 0, name, n), [0, 0]) for n in (1, 2, 3)]
            cases += [(_cs_value_circuit(2, 1, name, n), [n // 2 % 2, 1]) for n in (2, 4)]
        return cases
    ks = range(d) if d <= 7 else (0, 1, 2, d - 1, (d + 1) // 2, 12345 % d)
    cases = [(_cs_value_circuit(d, k), [p(k), k % d]) for k in ks]
    cases += [(_cs_value_circuit(d, k, "CS_INV"), [-p(k) % d, k % d]) for k in ks]
    pairs = [(b, c) for b in range(d) for c in range(d)] if d <= 7 else [(1, 1), (2, d - 1), (d - 1, d - 1), (12345 % d, 678 % d)]
    cases += [(_ccz_value_circuit(d, b, c), [b * c % d, b, c]) for b, c in pairs]
    if d == 3:
        # Repeated gates on equal axes: weights that add to 0 mod 3 and not mod 9 (2 + 2 + 2 for CCZ^3).
        cases += [(_ccz_value_circuit(3, 1, 1, n), [n % 3, 1, 1]) for n in (2, 3, 4)]
        cases += [(_cs_value_circuit(3, 2, "CS", n), [n * p(2) % 3, 2]) for n in (2, 3, 4)]
    return cases


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_noiseless_values_of_weighted_axes_match_the_statevector(d):
    from sdim import magic
    for circuit, expected in _value_cases(d):
        reference = magic.analyze(circuit).reference.tolist()
        assert reference == expected
        assert _point(detector_law(circuit, with_noise=False, reference="zero")) == expected


@pytest.mark.parametrize("name", ("CS", "CS_INV"))
@pytest.mark.parametrize("n", (1, 3))
def test_odd_powers_of_cs_on_one_leave_a_random_qubit(name, n):
    """At q = 2, CS^n on |+>|1> with n odd leaves the control in an eigenstate of Y: M_X is random, and sdim.magic says so."""
    from sdim import magic
    circuit = _cs_value_circuit(2, 1, name, n)
    with pytest.raises(magic.MagicCircuitError, match="^NONDETERMINISTIC_DETECTOR") as refused:
        magic.analyze(circuit)
    assert refused.value.targets == ("D0",)
    law = detector_law(circuit, with_noise=False, reference="zero")
    assert np.allclose(law.sum(axis=1), [0.5, 0.5]) and np.allclose(law.sum(axis=0), [0, 1])


@pytest.mark.parametrize("d", LARGE)
def test_noiseless_values_of_weighted_axes_in_closed_form(d):
    from sdim import magic
    for circuit, expected in _value_cases(d):
        assert magic.analyze(circuit).reference.tolist() == expected

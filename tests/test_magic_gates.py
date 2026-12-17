"""
The gates that only sdim.magic runs, beyond T and T_INV: CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP,
SPP_INV, and FEEDBACK (a Pauli controlled by a measurement record).  Their definitions (section 16
of sdim/tableau/MAGIC.md) at every prime q, q = 2 included, their place in the gate table, the
forms add_gate takes, the text form of circuit files, the matrices of sdim.unitary against the
statevector oracle's own, the Cirq export, and the refusals of the stabilizer simulators and the
DEM builders.
"""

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
from tests._statevector import branches, gate_matrix, p_phases, pauli_matrix, pauli_product, rotation_matrix, \
    record_law, t_phases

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

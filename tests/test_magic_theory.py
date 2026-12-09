"""
Numerical proof of sdim/tableau/MAGIC.md, the theory note for qudit T gates.

Every formula of the note is implemented as plain reference code in tests/_magic_reference.py and
compared here with a dense statevector or a dense unitary at d = 3, 5 and 7. The section numbers in
the test names and docstrings are those of the note.
"""
import itertools

import numpy as np
import pytest

from sdim import unitary as sdim_unitary
from sdim.tableau import tableau_gates
from sdim.tableau.tableau_prime import ExtendedTableau

from . import _magic_circuits as circuits
from . import _magic_reference as ref
from . import _magic_sparse as sparse
from ._magic_reference import Circuit, Pauli

DIMS = (3, 5, 7)
LARGE_DIMS = (65537, 1000003, 2147483629)
#            single faults, multi-fault sets, random circuits
LAW_BUDGET = {3: (None, 80, 6), 5: (130, 40, 3), 7: (45, 14, 1)}
OPERATOR_BUDGET = {3: (None, 60), 5: (60, 20), 7: (10, 4)}


def nonzero_paulis(d):
    return [(a, b) for a in range(d) for b in range(d) if (a, b) != (0, 0)]


def single_faults(circ, rng, limit):
    """Every single Pauli fault at every site, or a random sample of `limit` of them."""
    every = [(pos, q, a, b) for (pos, q) in circ.fault_sites() for (a, b) in nonzero_paulis(circ.d)]
    if limit is None or limit >= len(every):
        return [(f,) for f in every]
    return [(every[i],) for i in rng.choice(len(every), size=limit, replace=False)]


def multi_faults(circ, rng, count, sizes=(2, 3, 4)):
    """Random ordered fault sets. Sites may repeat, so two faults can share a place."""
    sites = circ.fault_sites()
    paulis = nonzero_paulis(circ.d)
    out = []
    for _ in range(count):
        k = int(rng.choice(sizes))
        out.append(tuple((*sites[int(rng.integers(len(sites)))], *paulis[int(rng.integers(len(paulis)))])
                         for _ in range(k)))
    return out


def unitary_part(circ):
    """The circuit without its measurements, for the operator identities."""
    return Circuit(circ.d, circ.n, [op for op in circ.ops if op[0] not in ref.MEASURE], [], circ.name)


def operator_circuits(d):
    """Measurement-free circuits that are small enough for dense unitaries."""
    out = [unitary_part(c) for c in (circuits.shared_gauge(d), circuits.hidden(d), circuits.phase_axis(d))]
    if d == 3:
        out += [unitary_part(circuits.prototype(d)), unitary_part(circuits.prototype(d, commuting=False))]
    return out


# ============================================================================== section 1: conventions
@pytest.mark.parametrize("d", DIMS)
def test_s1_gate_matrices_match_sdim(d):
    """The oracle's gate matrices are sdim's. CZ and M_X follow sdim's tableau definitions."""
    m = ref.matrices(d)
    assert np.allclose(m["X"], sdim_unitary.generate_x_matrix(d))
    assert np.allclose(m["Z"], sdim_unitary.generate_z_matrix(d))
    assert np.allclose(m["H"], sdim_unitary.generate_h_matrix(d))
    assert np.allclose(m["P"], sdim_unitary.generate_p_matrix(d))
    assert np.allclose(ref.dense_op(d, 2, ("CNOT", 0, 1)), sdim_unitary.generate_cnot_matrix(d))
    assert np.allclose(ref.mul_matrix(d, 2), sdim_unitary.generate_m_matrix(d, 2))
    # sdim applies CZ as H_INV(t), CNOT(c, t), H(t): the diagonal gate w^(jk).
    Ht = ref.dense_op(d, 2, ("H", 1))
    assert np.allclose(ref.dense_op(d, 2, ("CZ", 0, 1)), Ht @ ref.dense_op(d, 2, ("CNOT", 0, 1)) @ Ht.conj().T)
    # sdim applies M_X as H_INV, M, H: outcome k is the eigenvalue w^k of X^-1.
    Xinv = m["X"].conj().T
    for k in range(d):
        assert np.allclose(Xinv @ m["H"][:, k], m["w"] ** k * m["H"][:, k])


@pytest.mark.parametrize("d", DIMS)
def test_s1_t_gate_definition(d):
    """T is diag(w^(k^3/6)) for d >= 5 and diag(1, xi, xi^-1) at d = 3. It is not a Clifford."""
    m = ref.matrices(d)
    w, T = m["w"], m["T"]
    if d == 3:
        xi = np.exp(2j * np.pi / 9)
        assert np.allclose(np.diag(T), [1, xi, 1 / xi])
        assert np.allclose(np.diag(T), [xi ** (k ** 3) for k in range(3)])
        assert np.allclose(np.linalg.matrix_power(T, 3), m["Z"])          # T^3 = Z
        other = np.diag([xi, 1, 1 / xi])                                  # the other common qutrit T
        assert np.allclose(other, m["X"] @ T.conj().T @ m["X"].conj().T)
    else:
        inv6 = pow(6, -1, d)
        assert np.allclose(np.diag(T), [w ** (k ** 3 * inv6 % d) for k in range(d)])
        assert np.allclose(np.linalg.matrix_power(T, d), np.eye(d))
    # T X T^dag is not a Pauli, so T is not a Clifford.
    G = T @ m["X"] @ T.conj().T
    overlaps = [abs(np.trace((np.linalg.matrix_power(m["X"], a) @ np.linalg.matrix_power(m["Z"], b)).conj().T @ G)) / d
                for a in range(d) for b in range(d)]
    assert max(overlaps) < 1 - 1e-6


@pytest.mark.parametrize("d", DIMS)
def test_s1_conjugation_rules_dense(d):
    """U p U^dag from the reference rules equals the dense product, phase included."""
    rng = np.random.default_rng(d)
    ops = [("H", 0), ("H_INV", 1), ("P", 0), ("P_INV", 1), ("X", 0), ("X_INV", 0), ("Z", 1), ("Z_INV", 1),
           ("MUL", 0, 2), ("MUL", 1, d - 1), ("CNOT", 0, 1), ("CNOT", 1, 0), ("CNOT_INV", 0, 1),
           ("CZ", 0, 1), ("CZ_INV", 1, 0), ("SWAP", 0, 1)]
    labels = list(itertools.product(range(d), repeat=4))
    if d > 3:
        labels = [labels[i] for i in rng.choice(len(labels), size=60, replace=False)]
    for op in ops:
        U = ref.dense_op(d, 2, op)
        for lab in labels:
            p = Pauli(d, lab[:2], lab[2:], 1)
            assert np.allclose(U @ p.dense() @ U.conj().T, ref.conjugate(p, op).dense()), (op, lab)


@pytest.mark.parametrize("d", DIMS)
def test_s1_conjugation_rules_match_sdim_tableau(d):
    """The reference rules give the stabilizers, with phases, that sdim's prime tableau holds."""
    apply = {"H": tableau_gates.apply_H, "H_INV": tableau_gates.apply_H_inv, "P": tableau_gates.apply_P,
             "P_INV": tableau_gates.apply_P_inv, "CNOT": tableau_gates.apply_CNOT,
             "CNOT_INV": tableau_gates.apply_CNOT_inv, "CZ": tableau_gates.apply_CZ,
             "CZ_INV": tableau_gates.apply_CZ_inv, "X": tableau_gates.apply_X, "X_INV": tableau_gates.apply_X_inv,
             "Z": tableau_gates.apply_Z, "Z_INV": tableau_gates.apply_Z_inv, "SWAP": tableau_gates.apply_SWAP}
    rng = np.random.default_rng(100 + d)
    n = 3
    names = list(apply) + ["MUL"]
    for _ in range(5):
        tableau = ExtendedTableau(n, d)
        stab = [Pauli.single(d, n, q, 0, 1) for q in range(n)]
        for _ in range(25):
            name = names[int(rng.integers(len(names)))]
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            if name == "MUL":
                op = ("MUL", a, int(rng.integers(1, d)))
                tableau_gates.apply_multiplication(tableau, a, None, {"a": op[2]})
            elif name in ref.CLIFFORD_2:
                op = (name, a, b)
                apply[name](tableau, a, b)
            else:
                op = (name, a)
                apply[name](tableau, a, None)
            stab = [ref.conjugate(s, op) for s in stab]
        tableau.modulo()
        for i, s in enumerate(stab):
            assert s.x == tuple(int(v) % d for v in tableau.x_block[:, i])
            assert s.z == tuple(int(v) % d for v in tableau.z_block[:, i])
            assert s.phase == int(tableau.phase_vector[i]) % d


@pytest.mark.parametrize("d", DIMS)
def test_s1_quadratic_phase_gate(d):
    """S_Z(e) = diag(w^(e k^2 / 2)) = P^e Z^(e/2), and S_Q(e) S_Q(e') = S_Q(e + e')."""
    m = ref.matrices(d)
    inv2 = pow(2, -1, d)
    for e in range(d):
        S = ref.dense_quadratic(m["Z"], d, e)
        assert np.allclose(np.diag(S), [m["w"] ** (e * inv2 * k * k % d) for k in range(d)])
        assert np.allclose(S, np.linalg.matrix_power(m["P"], e) @ np.linalg.matrix_power(m["Z"], e * inv2 % d))
    Q = Pauli(d, (1, 2), (1, 0), 1).dense()
    assert np.allclose(ref.dense_quadratic(Q, d, 1) @ ref.dense_quadratic(Q, d, d - 2), ref.dense_quadratic(Q, d, d - 1))


# ============================================================================== section 2: axes
@pytest.mark.parametrize("d", DIMS)
def test_s2_circuit_is_rotations_after_skeleton(d):
    """Equation (2.1): U = T_QN^sN ... T_Q1^s1 C exactly, also when the axes do not commute."""
    for circ in operator_circuits(d):
        an = ref.analyze(circ)
        U = ref.dense_unitary(d, circ.n, circ.ops)
        C = ref.dense_unitary(d, circ.n, [op for op in circ.ops if op[0] not in ref.MAGIC])
        R = np.eye(d ** circ.n, dtype=complex)
        for g in range(an.N):
            R = ref.dense_t_about(an.axes[g].dense(), d, an.axis_sign[g]) @ R
        assert np.allclose(U, R @ C), circ.name


@pytest.mark.parametrize("d", DIMS)
def test_s2_commutation_is_the_symplectic_form(d):
    """T_Q and T_Q' commute when [v, v'] = 0, and W(u) W(v) = w^[u, v] W(v) W(u)."""
    rng = np.random.default_rng(d)
    w = np.exp(2j * np.pi / d)
    for _ in range(20):
        u = Pauli(d, tuple(int(t) for t in rng.integers(d, size=2)), tuple(int(t) for t in rng.integers(d, size=2)))
        v = Pauli(d, tuple(int(t) for t in rng.integers(d, size=2)), tuple(int(t) for t in rng.integers(d, size=2)))
        assert np.allclose(u.dense() @ v.dense(), w ** ref.sym(u, v) * v.dense() @ u.dense())
        if any(u.label) and any(v.label):
            Tu, Tv = ref.dense_t_about(u.dense(), d, 1), ref.dense_t_about(v.dense(), d, 1)
            assert np.allclose(Tu @ Tv, Tv @ Tu) == (ref.sym(u, v) == 0)


# ============================================================================== section 3: one fault
@pytest.mark.parametrize("d", DIMS)
def test_s3_single_gate_identity(d):
    """
    Equations (3.1) and (3.2), for every a, b and both signs:
        T^s X^a Z^b T^-s = phase * X^a Z^(b + s lam a^2 / 2) S_Z(s lam a)
                         = phase * X^a Z^(b + s lam a (a + 1) / 2) P^(s lam a),
    with phase = w^(s a^3 / 6) for d >= 5 and xi^(s a^3) at d = 3.
    """
    m = ref.matrices(d)
    X, Z, P, T, w = m["X"], m["Z"], m["P"], m["T"], m["w"]
    L, inv2 = ref.lam(d), pow(2, -1, d)
    mp = np.linalg.matrix_power
    for s in (1, -1):
        Ts = T if s == 1 else T.conj().T
        for a in range(d):
            if d == 3:
                phase = np.exp(2j * np.pi * s * a ** 3 / 9)
            else:
                phase = w ** (s * a ** 3 * pow(6, -1, d) % d)
            for b in range(d):
                lhs = Ts @ mp(X, a) @ mp(Z, b) @ Ts.conj().T
                rhs = phase * mp(X, a) @ mp(Z, (b + s * L * a * a * inv2) % d) @ ref.dense_quadratic(Z, d, s * L * a % d)
                assert np.allclose(lhs, rhs), (s, a, b)
                rhs2 = phase * mp(X, a) @ mp(Z, (b + s * L * a * (a + 1) // 2) % d) @ mp(P, s * L * a % d)
                assert np.allclose(lhs, rhs2), (s, a, b)


def test_s3_qutrit_identity_of_the_plan():
    """At d = 3, T X T^dag = xi X diag(1, w^-1, 1), and diag(1, w^-1, 1) = w^(k^2 + k) is P^2 Z^2."""
    m = ref.matrices(3)
    xi, w = np.exp(2j * np.pi / 9), m["w"]
    D = np.diag([1, 1 / w, 1])
    assert np.allclose(m["T"] @ m["X"] @ m["T"].conj().T, xi * m["X"] @ D)
    assert np.allclose(D, np.diag([w ** (k * k + k) for k in range(3)]))
    assert np.allclose(D, m["P"] @ m["P"] @ m["Z"] @ m["Z"])


@pytest.mark.parametrize("d", DIMS)
def test_s3_pushed_through_fault_exact(d):
    """
    Equation (3.4) for single faults at every location, as an exact operator identity:
        (circuit with the fault) (circuit)^dag = phase * W(p) prod_g Q_g^(E_g tau_g / 2) S_Q_g(E_g).
    """
    n_single, _ = OPERATOR_BUDGET[d]
    rng = np.random.default_rng(300 + d)
    checked = 0
    for circ in operator_circuits(d):
        an = ref.analyze(circ)
        if not an.commuting:
            continue
        Udag = ref.dense_unitary(d, circ.n, circ.ops).conj().T
        for fs in single_faults(circ, rng, n_single):
            lhs = ref.dense_unitary(d, circ.n, circ.ops, fs) @ Udag
            assert np.allclose(lhs, ref.dense_single_fault_formula(an, fs[0])), (circ.name, fs)
            checked += 1
    assert checked > 0


# ============================================================================== section 4: composite
@pytest.mark.parametrize("d", DIMS)
def test_s4_composite_operator(d):
    """Equation (4.1) for random ordered fault sets of size 2 to 4, as operators up to a phase."""
    _, n_multi = OPERATOR_BUDGET[d]
    rng = np.random.default_rng(400 + d)
    for circ in operator_circuits(d):
        an = ref.analyze(circ)
        if not an.commuting:
            continue
        Udag = ref.dense_unitary(d, circ.n, circ.ops).conj().T
        for fs in multi_faults(circ, rng, n_multi):
            lhs = ref.dense_unitary(d, circ.n, circ.ops, fs) @ Udag
            assert ref.equal_up_to_phase(lhs, ref.dense_error_formula(an, fs)), (circ.name, fs)


@pytest.mark.parametrize("d", DIMS)
def test_s4_pauli_does_not_negate_a_rotation(d):
    """
    Equation (4.2): W(p)^dag S_Q(e) W(p) = w^(e a^2 / 2) S_Q(e) Q^(e a) with a = [v, p]. The exponent
    keeps its sign. For a qubit the X part would turn the rotation into its inverse.
    """
    rng = np.random.default_rng(d)
    w, inv2 = np.exp(2j * np.pi / d), pow(2, -1, d)
    for _ in range(12):
        Q = Pauli(d, tuple(int(t) for t in rng.integers(d, size=2)), tuple(int(t) for t in rng.integers(d, size=2)),
                  int(rng.integers(d)))
        p = Pauli(d, tuple(int(t) for t in rng.integers(d, size=2)), tuple(int(t) for t in rng.integers(d, size=2)))
        if not any(Q.label):
            continue
        a = ref.sym(Q, p)
        e = int(rng.integers(1, d))
        lhs = p.dense().conj().T @ ref.dense_quadratic(Q.dense(), d, e) @ p.dense()
        rhs = w ** (e * a * a * inv2 % d) * ref.dense_quadratic(Q.dense(), d, e) @ np.linalg.matrix_power(Q.dense(), e * a % d)
        assert np.allclose(lhs, rhs)
        if a:
            assert not ref.equal_up_to_phase(lhs, ref.dense_quadratic(Q.dense(), d, -e % d))


# ============================================================================== sections 5 and 6: model and law
def check_law(circ, an, fault_sets, table=None):
    """Oracle law == uniform on reference + offset + coin space, compared as sets."""
    reference = ref.reference_outcome(an)
    stats = {"plain": 0, "coin": 0}
    for fs in fault_sets:
        support, flat = ref.law_support(ref.oracle_law(circ, fs))
        assert flat, (circ.name, fs)
        assert support == ref.predicted_points(an, fs, reference, table), (circ.name, fs)
        assert (len(support) == 1) == ref.is_plain_shift(an, fs)
        stats["plain" if len(support) == 1 else "coin"] += 1
    return stats


@pytest.mark.parametrize("d", DIMS)
def test_s6_law_fixed_circuits(d):
    """
    Section 6 on the five fixed circuits: for single faults and for ordered sets of 2 to 4 faults the
    statevector law is uniform on reference + offset + coin space. The fault data comes from the
    unit fault table, so this also checks that f and tau are linear in the fault coefficients.
    """
    n_single, n_multi, _ = LAW_BUDGET[d]
    rng = np.random.default_rng(600 + d)
    for circ in circuits.accepted_circuits(d):
        an = ref.analyze(circ)
        assert ref.accepted(an) == (True, "accepted"), circ.name
        table = ref.unit_fault_table(an)
        stats = check_law(circ, an, single_faults(circ, rng, n_single) + multi_faults(circ, rng, n_multi), table)
        assert stats["plain"] > 0 and stats["coin"] > 0, (circ.name, stats)


@pytest.mark.parametrize("d", DIMS)
def test_s6_law_random_circuits(d):
    """Section 6 on random compute and uncompute circuits, which the fixed tests did not shape."""
    _, n_multi, n_circuits = LAW_BUDGET[d]
    rng = np.random.default_rng(650 + d)
    for seed in range(n_circuits):
        circ = circuits.compute_uncompute(d, seed)
        an = ref.analyze(circ)
        assert ref.accepted(an)[0], circ.name
        check_law(circ, an, single_faults(circ, rng, 60) + multi_faults(circ, rng, n_multi))


@pytest.mark.parametrize("d", DIMS)
def test_s5_operator_model(d):
    """
    Section 5: a dense simulation of the model itself (readout, gauge and hidden qudits, the axis
    images, the mechanisms X[chi] Z[f] ...) gives the statevector law of the circuit.
    """
    limit = {3: 9, 5: 7, 7: 6}[d]
    count = {3: 60, 5: 25, 7: 8}[d]
    rng = np.random.default_rng(500 + d)
    used = 0
    for circ in circuits.accepted_circuits(d) + [circuits.compute_uncompute(d, 2)]:
        an = ref.analyze(circ)
        if len(an.det) + an.r + an.m > limit:
            continue
        used += 1
        reference = ref.reference_outcome(an)
        for fs in [()] + single_faults(circ, rng, count) + multi_faults(circ, rng, count):
            shifts = ref.model_law(an, fs)
            absolute = np.roll(shifts, reference, axis=tuple(range(len(reference))))
            assert np.allclose(absolute, ref.oracle_law(circ, fs), atol=1e-9), (circ.name, fs)
    assert used >= 3


@pytest.mark.parametrize("d", DIMS)
def test_s5_structure_of_the_fixed_circuits(d):
    """The fixed circuits have the features they were built for."""
    an = ref.analyze(circuits.shared_gauge(d))
    assert an.r == 2 and an.N == 6 and an.m == 0                      # four axes depend on two gauge qudits
    assert len({tuple(k) for k in an.kappa.tolist()}) >= 3
    an = ref.analyze(circuits.hidden(d))
    assert an.m >= 1 and an.r == 1                                     # a product of axes is a stabilizer
    table = ref.unit_fault_table(an)
    chis = [ref.solve_chi(an, tau) for site in table.values() for (_, tau) in site]
    assert any(chi[an.r:].any() for chi in chis)                      # some fault flips the hidden qudit
    an = ref.analyze(circuits.phase_axis(d))
    assert an.b.any()                                                  # an axis with a phase b_g != 0
    assert any(ref.reference_outcome(an))                              # and a nonzero noiseless outcome
    circ = circuits.mid_measure(d)
    first_measure = min(i for i, op in enumerate(circ.ops) if op[0] in ref.MEASURE)
    assert any(op[0] in ref.MAGIC for op in circ.ops[first_measure:])  # T gates after a measurement
    an = ref.analyze(circ)
    assert an.r == 3


@pytest.mark.parametrize("d", DIMS)
def test_s6_every_term_of_the_offset_is_needed(d):
    """
    Dropping from the offset the quadratic term E tau / 2 of each fault, the cross terms between
    different faults, or the phases b_g changes the predicted law on some fault sets, and on those
    the statevector agrees with the full formula. Quadratic and cross terms together are
    eta_g T_g / 2 with T the summed tau rows. On these circuits they show up for fault pairs, so
    they are searched among pairs. `test_s6_single_fault_needs_quadratic_term` shows the quadratic
    term on single faults.
    """
    inv2 = pow(2, -1, d)
    rng = np.random.default_rng(700 + d)

    def offset(an, faults, quadratic=True, bilinear=True, phases=True):
        F = np.zeros(len(an.det), dtype=np.int64)
        eta = np.zeros(an.N, dtype=np.int64)
        M = np.zeros(an.N, dtype=np.int64)
        before = np.zeros(an.N, dtype=np.int64)
        for fault in ref.sort_faults(faults):
            fd = ref.fault_data(an, fault)
            F, eta = (F + fd.f) % d, (eta + fd.E) % d
            M = (M + fd.E * (bilinear * before + quadratic * inv2 * fd.tau)) % d
            before = (before + fd.tau) % d
        return (F + ((M + phases * eta * an.b) % d) @ an.img) % d

    def needed(circ, fault_sets, **drop):
        an = ref.analyze(circ)
        reference = ref.reference_outcome(an)
        hits = 0
        for fs in fault_sets:
            full, coins = ref.predicted_law(an, fs)
            assert np.array_equal(offset(an, fs), full)
            span = ref.span_points(list(coins), d, len(an.det))
            if tuple(int(t) for t in (offset(an, fs, **drop) - full) % d) in span:
                continue                                    # the dropped term does not change this law
            hits += 1
            if hits <= 4:
                assert ref.law_support(ref.oracle_law(circ, fs))[0] == ref.predicted_points(an, fs, reference)
        return hits

    shared = circuits.shared_gauge(d)
    pairs = multi_faults(shared, rng, 500, sizes=(2,))
    assert needed(shared, pairs, quadratic=False) > 0
    assert needed(shared, pairs, bilinear=False) > 0
    phase = circuits.phase_axis(d)
    assert needed(phase, single_faults(phase, rng, 150), phases=False) > 0


@pytest.mark.parametrize("d, seed, fault", [(3, 111, (16, 1, 1, 0)), (5, 15, (16, 1, 1, 0)), (7, 155, (15, 2, 1, 0))])
def test_s6_single_fault_needs_quadratic_term(d, seed, fault):
    """
    A single X fault whose law is a plain shift that is not its linear response f: the shift is
    f + sum_g (E_g tau_g / 2 + E_g b_g) img_g, and here the quadratic part does not vanish. A
    mechanism that stored only f would be wrong for this fault.
    """
    circ = circuits.compute_uncompute(d, seed)
    an = sparse_analysis(circ)
    f, tau = sparse.fault_rows(an, fault)
    offset, basis = sparse.law(an, [fault])
    assert basis == [] and tau and offset != f
    assert all(b == 0 for b in an.b)                       # the difference is the quadratic term alone
    shift = tuple(offset.get(j, 0) for j in range(an.n_det))
    assert ref.law_support(ref.oracle_law(circ, [fault])) == ({shift}, True)


@pytest.mark.parametrize("d", DIMS)
def test_s6_swapping_paulis_between_places_changes_the_law(d):
    """
    Two Paulis at two places give a different law when the Paulis are exchanged. This is a
    different fault set with different rows. The law of one fault set does not depend on any
    order of its faults (see `test_s11_law_depends_on_the_summed_rows_only`).
    """
    circ = circuits.prototype(d)
    an = ref.analyze(circ)
    reference = ref.reference_outcome(an)
    sites = [(pos, 0) for pos in range(4, 12)]
    found = 0
    for (s1, s2) in itertools.combinations(sites, 2):
        for (p1, p2) in itertools.permutations(nonzero_paulis(d)[:6], 2):
            one = ((*s1, *p1), (*s2, *p2))
            two = ((*s1, *p2), (*s2, *p1))
            a, b = ref.predicted_points(an, one, reference), ref.predicted_points(an, two, reference)
            if a != b and found < 5:
                assert ref.law_support(ref.oracle_law(circ, one))[0] == a
                assert ref.law_support(ref.oracle_law(circ, two))[0] == b
                found += 1
    assert found > 0


# ============================================================================== section 7: determinism
def oracle_marginal(circ, j):
    p = ref.oracle_law(circ)
    return p.sum(axis=tuple(k for k in range(p.ndim) if k != j))


@pytest.mark.parametrize("d", DIMS)
def test_s7_determinism_fixed_cases(d):
    """The determinism test on circuits that are deterministic and on circuits that are not."""
    L = ref.lam(d)
    # Deterministic, with the value checked as an absolute outcome.
    for circ in circuits.accepted_circuits(d):
        an = ref.analyze(circ)
        for j in range(len(an.det)):
            ok, value, _ = ref.determinism(an, j)
            marginal = oracle_marginal(circ, j)
            assert ok and abs(marginal[value] - 1) < 1e-9, (circ.name, j)
    # T-induced randomness: the skeleton H, M_X is deterministic, the real circuit is not.
    circ = Circuit(d, 1, [("H", 0), ("T", 0), ("M_X", 0)], [{0: 1}])
    skeleton = Circuit(d, 1, [("H", 0), ("M_X", 0)], [{0: 1}])
    assert ref.determinism(ref.analyze(skeleton), 0)[0]
    assert ref.determinism(ref.analyze(circ), 0) == (False, None, "phase")
    assert oracle_marginal(circ, 0).max() < 1 - 1e-6
    # Clifford-induced randomness: no product of axes completes Z_0 or X_1^-1 to a stabilizer.
    circ = Circuit(d, 3, [("H", 0), ("CNOT", 0, 1), ("T", 2), ("M", 0), ("M_X", 1), ("M", 2)], [{0: 1}, {1: 1}])
    an = ref.analyze(circ)
    for j in (0, 1):
        assert ref.determinism(an, j) == (False, None, "no stabilizer")
        assert np.allclose(oracle_marginal(circ, j), 1 / d)
    # T-induced determinism with a value that the skeleton does not have: T^-1 X T is X times a
    # diagonal Clifford, and P^-lam turns the state into an X eigenstate again.
    ops = [("H", 0), ("T", 0), ("X", 0), ("T_INV", 0)] + [("P", 0)] * L + [("M_X", 0)]
    circ = Circuit(d, 1, ops, [{0: 1}])
    an = ref.analyze(circ)
    ok, value, _ = ref.determinism(an, 0)
    assert ok and abs(oracle_marginal(circ, 0)[value] - 1) < 1e-9
    skeleton = Circuit(d, 1, [op for op in ops if op[0] not in ref.MAGIC], [{0: 1}])
    assert not ref.determinism(ref.analyze(skeleton), 0)[0]
    assert oracle_marginal(skeleton, 0).max() < 1 - 1e-6


def test_s7_qutrit_value_uses_ninth_roots():
    """
    At d = 3 three T gates make Z. The outcome of H, T, T, T, M_X is deterministic and its value
    comes from the Z_9 sum of the test, which is 3 here and contributes 3 / 3 = 1.
    """
    circ = Circuit(3, 1, [("H", 0), ("T", 0), ("T", 0), ("T", 0), ("M_X", 0)], [{0: 1}])
    an = ref.analyze(circ)
    ok, value, _ = ref.determinism(an, 0)
    assert ok and abs(oracle_marginal(circ, 0)[value] - 1) < 1e-9
    assert value != 0
    # Two T gates leave a state that is not an X eigenstate.
    circ = Circuit(3, 1, [("H", 0), ("T", 0), ("T", 0), ("M_X", 0)], [{0: 1}])
    assert ref.determinism(ref.analyze(circ), 0) == (False, None, "phase")
    assert oracle_marginal(circ, 0).max() < 1 - 1e-6


def random_diagonal_circuit(d, seed):
    """Random circuit with Z-type axes (so they commute) and every qudit read in a random basis."""
    rng = np.random.default_rng(seed)
    n = 3
    ops = [("H", q) for q in range(n) if rng.random() < 0.7]
    for _ in range(int(rng.integers(3, 9))):
        kind = str(rng.choice(["T", "T_INV", "T", "T_INV", "CNOT", "CZ", "P", "Z", "X_DIAG"]))
        a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
        if kind in ("CNOT", "CZ"):
            ops.append((kind, a, b))
        elif kind == "X_DIAG":
            ops.append(("X", a))
        else:
            ops.append((kind, a))
    if rng.random() < 0.5:                          # undo some T gates so that determinism is common
        for op in reversed([op for op in ops if op[0] in ref.MAGIC or op[0] == "CNOT"]):
            ops.append(({"T": "T_INV", "T_INV": "T", "CNOT": "CNOT_INV"}[op[0]],) + op[1:])
    ops += [(("M_X" if rng.random() < 0.6 else "M"), q) for q in range(n)]
    dets = [{q: 1} for q in range(n)] + [{0: 1, 1: int(rng.integers(1, d)), 2: int(rng.integers(d))}]
    return Circuit(d, n, ops, dets, name=f"random_diagonal(d={d}, seed={seed})")


@pytest.mark.parametrize("d", DIMS)
def test_s7_determinism_random_circuits(d):
    """The determinism test agrees with the statevector on random circuits, value included."""
    seen = {"deterministic": 0, "no stabilizer": 0, "phase": 0}
    for seed in range({3: 120, 5: 60, 7: 30}[d]):
        circ = random_diagonal_circuit(d, seed)
        an = ref.analyze(circ)
        assert an.commuting
        for j in range(len(an.det)):
            ok, value, reason = ref.determinism(an, j)
            marginal = oracle_marginal(circ, j)
            seen[reason] += 1
            if ok:
                assert abs(marginal[value] - 1) < 1e-9, (circ.name, j)
            else:
                assert marginal.max() < 1 - 1e-6, (circ.name, j)
            if reason == "no stabilizer":
                assert np.allclose(marginal, 1 / d), (circ.name, j)
    assert all(count > 0 for count in seen.values()), seen


# ============================================================================== section 8: the class
@pytest.mark.parametrize("d", DIMS)
def test_s8_noncommuting_control(d):
    """
    The control circuit has an axis X_0 next to the axes Z_0. The class condition rejects it. Its
    detectors are deterministic without noise, and still some fault sets give a law that is not
    uniform on a coset. So the commutation condition cannot be dropped.
    """
    circ = circuits.prototype(d, commuting=False)
    an = ref.analyze(circ)
    assert not an.commuting
    ok, why = ref.accepted(an)
    assert not ok and "do not commute" in why
    g, h = an.clash
    assert ref.sym(an.axes[g], an.axes[h]) != 0
    support, _ = ref.law_support(ref.oracle_law(circ))
    assert len(support) == 1
    rng = np.random.default_rng(800 + d)
    failures = 0
    for fs in single_faults(circ, rng, {3: None, 5: 250, 7: 120}[d]):
        points, flat = ref.law_support(ref.oracle_law(circ, fs))
        failures += not (flat and ref.is_coset(points, d))
    assert failures > 0


@pytest.mark.parametrize("d", DIMS)
def test_s8_rejections_are_named(d):
    """`accepted` names the reason: a detector that is random, or a pair of axes."""
    circ = Circuit(d, 1, [("H", 0), ("T", 0), ("M_X", 0)], [{0: 1}])
    assert ref.accepted(ref.analyze(circ)) == (False, "detector 0 is not deterministic (phase)")
    circ = Circuit(d, 1, [("T", 0), ("H", 0), ("T", 0), ("H_INV", 0), ("M", 0)], [{0: 1}])
    assert ref.accepted(ref.analyze(circ)) == (False, "axes 0 and 1 do not commute")


# ============================================================================== section 9: d = 3
def test_s9_the_four_statements_at_d3():
    """
    The four differences from the qubit case, at d = 3, on one T gate.

    1. The exponent of the rotation that the fault X^c leaves is lam c = 2c, linear in c.
    2. The Pauli it leaves is X^c Z^(lam c^2 / 2) = X^c Z^(c^2), quadratic in c.
    3. A later X^a turns S_Z(e) into S_Z(e) Z^(e a): a Pauli is added, the exponent is not negated.
    4. The scalar is xi^(c^3), a ninth root of unity that is not a cube root for c != 0.
    """
    d = 3
    m = ref.matrices(d)
    X, Z, T = m["X"], m["Z"], m["T"]
    mp = np.linalg.matrix_power
    xi = np.exp(2j * np.pi / 9)
    for c in range(3):
        residual = T @ mp(X, c) @ T.conj().T
        assert np.allclose(residual, xi ** (c ** 3) * mp(X, c) @ mp(Z, c * c % 3) @ ref.dense_quadratic(Z, d, 2 * c % 3))
        if c:
            assert abs((xi ** (c ** 3)) ** 3 - 1) > 0.5
        for wrong in range(3):
            if wrong != 2 * c % 3:
                assert not ref.equal_up_to_phase(residual, mp(X, c) @ mp(Z, c * c % 3) @ ref.dense_quadratic(Z, d, wrong))
    for e in (1, 2):
        for a in (1, 2):
            moved = mp(X, a).conj().T @ ref.dense_quadratic(Z, d, e) @ mp(X, a)
            assert ref.equal_up_to_phase(moved, ref.dense_quadratic(Z, d, e) @ mp(Z, e * a % 3))
            assert not ref.equal_up_to_phase(moved, ref.dense_quadratic(Z, d, -e % 3))


def test_s9_lambda_is_the_only_change_in_the_fault_table():
    """E = lam sigma tau with lam = 2 at d = 3 and lam = 1 at d = 5, 7, on the same circuit."""
    for d in DIMS:
        an = ref.analyze(circuits.prototype(d))
        for fault in [(5, 0, 1, 0), (8, 1, 1, 1), (3, 0, 2, 1)]:
            fd = ref.fault_data(an, fault)
            later = np.array([pos >= fault[0] for pos in an.axis_pos])
            expect = ref.lam(d) * np.array(an.axis_sign) * fd.tau * later % d
            assert np.array_equal(fd.E, expect)
    assert (ref.lam(3), ref.lam(5), ref.lam(7)) == (2, 1, 1)


# ============================================================================== section 5: sparse formulation
def sparse_analysis(circ):
    return sparse.analyze(circ.d, circ.n, circ.ops, circ.detectors)


def sparse_points(an, faults, reference):
    """Support of the sparse law as absolute outcomes. Enumerates the span, so small d only."""
    d, n = an.d, an.n_det
    offset, basis = sparse.law(an, faults)
    base = [(reference[j] + offset.get(j, 0)) % d for j in range(n)]
    rows = [[row.get(j, 0) for j in range(n)] for row in basis]
    return {tuple(int((a + b) % d) for a, b in zip(base, c)) for c in ref.span_points(rows, d, n)}


def sparse_circuits(d):
    return circuits.accepted_circuits(d) + [circuits.reset_reuse(d), circuits.worked_example(d),
                                            circuits.compute_uncompute(d, 0), circuits.compute_uncompute(d, 2)]


@pytest.mark.parametrize("d", DIMS)
def test_s5_sparse_law_matches_statevector(d):
    """
    The tableau-free formulation (backward propagated detectors and axes, gauge rows at the
    initialization events, Weyl phases b_g) gives the statevector law, also through a RESET.
    """
    n_single, n_multi = {3: (150, 60), 5: (70, 30), 7: (30, 12)}[d]
    rng = np.random.default_rng(900 + d)
    for circ in sparse_circuits(d):
        an = sparse_analysis(circ)
        assert sparse.accepted(an) == (True, "accepted"), circ.name
        normal, map_faults = ref.normalize(circ)
        reference = tuple(sparse.determinism(an, j)[1] for j in range(an.n_det))
        assert ref.law_support(ref.oracle_law(normal))[0] == {reference}, circ.name
        for fs in single_faults(circ, rng, n_single) + multi_faults(circ, rng, n_multi):
            support, flat = ref.law_support(ref.oracle_law(normal, map_faults(fs)))
            assert flat and support == sparse_points(an, fs, reference), (circ.name, fs)
            if len(fs) == 1:
                assert sparse.single_fault_law(an, *fs[0]) == sparse.law(an, fs)


@pytest.mark.parametrize("d", DIMS)
def test_s5_sparse_and_tableau_formulations_agree(d):
    """
    The sparse objects equal the ones computed from the stabilizer tableau: the same axes order and
    signs, the same img, the same commutation verdict, and laws that are equal as sets.
    """
    rng = np.random.default_rng(950 + d)
    for circ in circuits.accepted_circuits(d) + [circuits.prototype(d, commuting=False)]:
        an, dense = sparse_analysis(circ), ref.analyze(circ)
        assert an.axis_pos == dense.axis_pos and an.axis_sign == dense.axis_sign
        assert an.commuting == dense.commuting
        for g in range(an.N):
            assert [an.img[g].get(j, 0) for j in range(an.n_det)] == dense.img[g].tolist()
        if not an.commuting:
            assert all(ref.sym(dense.axes[g], dense.axes[h]) != 0 for (g, h) in an.clashes)
            n_clash = sum(ref.sym(dense.axes[g], dense.axes[h]) != 0 for g in range(an.N) for h in range(g + 1, an.N))
            assert len(an.clashes) == n_clash
            continue
        table = ref.unit_fault_table(dense)
        for (pos, q), ((fx, tx), (fz, tz)) in table.items():
            (sfx, stx), (sfz, stz) = sparse.unit_rows(an, pos, q)
            assert [sfx.get(j, 0) for j in range(an.n_det)] == fx.tolist()
            assert [sfz.get(j, 0) for j in range(an.n_det)] == fz.tolist()
            later = [g for g in range(an.N) if an.axis_pos[g] >= pos]
            assert {g: int(tx[g]) for g in later if tx[g]} == stx
            assert {g: int(tz[g]) for g in later if tz[g]} == stz
        reference = ref.reference_outcome(dense)
        assert reference == tuple(sparse.determinism(an, j)[1] for j in range(an.n_det))
        for fs in multi_faults(circ, rng, 40):
            assert sparse_points(an, fs, reference) == ref.predicted_points(dense, fs, reference)


@pytest.mark.parametrize("d", DIMS)
def test_s7_sparse_determinism_random_circuits(d):
    """Conditions (D1) and (D2) and the value formula against the statevector."""
    seen = {True: 0, False: 0}
    for seed in range({3: 120, 5: 60, 7: 30}[d]):
        circ = random_diagonal_circuit(d, seed)
        an = sparse_analysis(circ)
        dense = ref.analyze(circ)
        for j in range(an.n_det):
            ok, value = sparse.determinism(an, j)
            marginal = oracle_marginal(circ, j)
            seen[ok] += 1
            assert ok == (marginal.max() > 1 - 1e-6), (circ.name, j)
            assert ok == ref.determinism(dense, j)[0]
            if ok:
                assert abs(marginal[value] - 1) < 1e-9, (circ.name, j)
    assert seen[True] > 20 and seen[False] > 20


@pytest.mark.parametrize("d", DIMS)
def test_s6_sampling_formula(d):
    """x = F + sum_g (M_g + eta_g (b_g + kappa_g . u)) img_g with uniform u covers exactly the law."""
    rng = np.random.default_rng(980 + d)
    circ = circuits.shared_gauge(d)
    an = sparse_analysis(circ)
    for fs in multi_faults(circ, rng, 6):
        support = ref.law_support(ref.oracle_law(circ, fs))[0]
        events = sorted({k for row in an.kappa for k in row})
        drawn = set()
        for values in itertools.product(range(d), repeat=len(events)):
            u = dict(zip(events, values))
            x = sparse.sample_shift(an, fs, u.get)
            drawn.add(tuple(x.get(j, 0) for j in range(an.n_det)))
        assert drawn == support          # the noiseless outcome of this circuit is 0


@pytest.mark.parametrize("d", DIMS)
def test_s5_measured_qudit_is_used_again(d):
    """
    A qudit can be used after M or M_X without a RESET. The record is then a gauge column: an
    operator that does not commute with the measured Pauli writes its component there and keeps
    it. Without this rule the sweep would call the second record of H, M, H, M deterministic.
    """
    circ = Circuit(d, 1, [("H", 0), ("M", 0), ("H", 0), ("M", 0)], [{1: 1}])
    normal, _ = ref.normalize(circ)
    assert sparse.determinism(sparse_analysis(circ), 0) == (False, None)
    assert np.allclose(ref.oracle_law(normal), 1 / d)
    circ = Circuit(d, 1, [("H", 0), ("M_X", 0), ("H", 0), ("M_X", 0), ("M_X", 0)], [{0: 1}, {1: 1}, {1: -1, 2: 1}])
    normal, _ = ref.normalize(circ)
    an = sparse_analysis(circ)
    assert [sparse.determinism(an, j)[0] for j in range(3)] == [True, False, True]
    law = ref.oracle_law(normal)
    assert np.allclose(law.sum(axis=(1, 2)), np.eye(d)[0]) and np.allclose(law.sum(axis=(0, 2)), 1 / d)
    assert np.allclose(law.sum(axis=(0, 1)), np.eye(d)[0])
    rng = np.random.default_rng(990 + d)
    n_seeds, n_single, n_multi = {3: (8, 50, 25), 5: (4, 30, 15), 7: (1, 10, 6)}[d]
    with_records = 0
    for seed in range(n_seeds):
        circ = circuits.measure_reuse(d, seed)
        an = sparse_analysis(circ)
        assert sparse.accepted(an) == (True, "accepted"), circ.name
        with_records += any(k[0] == "record" for row in an.kappa for k in row)
        normal, map_faults = ref.normalize(circ)
        reference = tuple(sparse.determinism(an, j)[1] for j in range(an.n_det))
        assert ref.law_support(ref.oracle_law(normal))[0] == {reference}
        for fs in single_faults(circ, rng, n_single) + multi_faults(circ, rng, n_multi):
            support, flat = ref.law_support(ref.oracle_law(normal, map_faults(fs)))
            assert flat and support == sparse_points(an, fs, reference), (circ.name, fs)
    assert with_records > 0


@pytest.mark.parametrize("d", DIMS + LARGE_DIMS)
def test_s5_gauge_compression_changes_nothing(d):
    """
    Restricting the gauge rows to a column basis of [kappa; zeta] leaves the acceptance verdict,
    the noiseless values and every law unchanged, and never makes a row longer.
    """
    rng = np.random.default_rng(d % 1000 + 7)
    builders = [circuits.prototype, circuits.shared_gauge, circuits.hidden, circuits.mid_measure,
                circuits.phase_axis, circuits.reset_reuse, lambda dd: circuits.measure_reuse(dd, 1),
                lambda dd: circuits.compute_uncompute(dd, 2), lambda dd: circuits.x_repetition(dd, 6),
                lambda dd: random_diagonal_circuit(dd, 3), lambda dd: random_diagonal_circuit(dd, 8)]
    shorter = 0
    for build in builders:
        circ = build(d)
        full = sparse.analyze(d, circ.n, circ.ops, circ.detectors, compress=False)
        small = sparse.analyze(d, circ.n, circ.ops, circ.detectors)
        assert all(len(a) <= len(b) for a, b in zip(small.kappa + small.zeta, full.kappa + full.zeta))
        shorter += sum(map(len, small.kappa)) < sum(map(len, full.kappa))
        assert sparse.accepted(small) == sparse.accepted(full)
        assert [sparse.determinism(small, j) for j in range(small.n_det)] == \
               [sparse.determinism(full, j) for j in range(full.n_det)]
        for _ in range(25):
            fs = [random_fault(circ, rng) for _ in range(int(rng.integers(1, 4)))]
            assert sparse.law(small, fs) == sparse.law(full, fs)
    assert shorter > 0


# ============================================================================== section 11: large d
def large_circuits(d):
    return [circuits.prototype(d), circuits.shared_gauge(d), circuits.hidden(d), circuits.phase_axis(d),
            circuits.reset_reuse(d), circuits.compute_uncompute(d, 2)]


def random_fault(circ, rng):
    sites = circ.fault_sites()
    pos, q = sites[int(rng.integers(len(sites)))]
    return (pos, q, int(rng.integers(1, circ.d)), int(rng.integers(circ.d)))


@pytest.mark.parametrize("d", LARGE_DIMS)
def test_s11_large_d_acceptance_and_determinism(d):
    """
    The analysis runs in integers mod d at large primes. The accepted circuits stay accepted with
    the noiseless outcomes they have at d = 5 and 7, and the rejections stay rejections.
    """
    for build in (circuits.prototype, circuits.shared_gauge, circuits.hidden, circuits.mid_measure,
                  circuits.phase_axis, circuits.reset_reuse, circuits.worked_example):
        an = sparse_analysis(build(d))
        assert sparse.accepted(an) == (True, "accepted")
        small = sparse_analysis(build(7))
        assert [sparse.determinism(an, j)[1] for j in range(an.n_det)] == \
               [sparse.determinism(small, j)[1] for j in range(small.n_det)]
    assert sparse.accepted(sparse_analysis(circuits.prototype(d, commuting=False)))[1].endswith("do not commute")
    assert sparse.accepted(sparse_analysis(Circuit(d, 1, [("H", 0), ("T", 0), ("M_X", 0)], [{0: 1}]))) == \
        (False, "detector 0 is not deterministic")
    # H, T, X, T_INV, P, M_X: deterministic with value 0, from b = (0, 1) and c = 1/2.
    an = sparse_analysis(Circuit(d, 1, [("H", 0), ("T", 0), ("X", 0), ("T_INV", 0), ("P", 0), ("M_X", 0)], [{0: 1}]))
    assert an.b == [0, 1] and an.c_det == [(d + 1) // 2]
    assert sparse.determinism(an, 0) == (True, 0)


@pytest.mark.parametrize("d", LARGE_DIMS)
def test_s11_large_d_single_fault_closed_form(d):
    """
    Closed forms of single-fault laws at large d, with no statevector.

    On the worked example the law of X^a Z^b before the T_INV gate is known by hand for every odd
    prime (section 10) and was checked by statevector at d = 3, 5, 7: for a != 0 it is uniform on
    the line spanned by (1, -1), for a = 0 it is the plain shift (-b, b). On the other circuits the
    closed form of section 6.2 equals the general composite formula.
    """
    rng = np.random.default_rng(d % 1000)
    an = sparse_analysis(circuits.worked_example(d))
    for _ in range(20):
        a, b = int(rng.integers(1, d)), int(rng.integers(d))
        assert sparse.law(an, [(3, 0, a, b)]) == ({}, [{0: 1, 1: d - 1}])
        assert sparse.law(an, [(3, 0, 0, b)]) == ({j: v for j, v in ((0, -b % d), (1, b)) if v}, [])
        assert sparse.law(an, [(5, 0, a, 0)]) == ({}, [])
    for circ in large_circuits(d):
        an = sparse_analysis(circ)
        for _ in range(40):
            fault = random_fault(circ, rng)
            assert sparse.single_fault_law(an, *fault) == sparse.law(an, [fault])


@pytest.mark.parametrize("d", LARGE_DIMS + DIMS)
def test_s11_composite_identities(d):
    """
    Identities that the composite formula must satisfy, checked by algebra on canonical laws:
    X^a then X^c at one place is X^(a+c). A fault followed by its inverse is nothing. Z^b then X^a
    at one place is X^a Z^b. A Z fault commutes with a T gate. A fault before H or CNOT is its
    conjugate after the gate. A sample of the law reduces to the offset modulo the coin basis.
    """
    rng = np.random.default_rng(d % 1000 + 1)
    for circ in large_circuits(d):
        an = sparse_analysis(circ)
        for _ in range(25):
            pos, q, a, b = random_fault(circ, rng)
            c = int(rng.integers(1, d))
            assert sparse.law(an, [(pos, q, a, 0), (pos, q, c, 0)]) == sparse.law(an, [(pos, q, (a + c) % d, 0)])
            assert sparse.law(an, [(pos, q, a, b), (pos, q, -a % d, -b % d)]) == ({}, [])
            assert sparse.law(an, [(pos, q, 0, b), (pos, q, a, 0)]) == sparse.law(an, [(pos, q, a, b)])
            other = random_fault(circ, rng)
            if pos < len(circ.ops):
                op = circ.ops[pos]
                if op[0] in ref.MAGIC and op[1] == q:
                    assert sparse.law(an, [(pos, q, 0, b), other]) == sparse.law(an, [(pos + 1, q, 0, b), other])
                if op[0] == "H" and op[1] == q:
                    assert sparse.law(an, [(pos, q, a, b), other]) == sparse.law(an, [(pos + 1, q, -b % d, a), other])
                if op[0] == "CNOT" and op[1] == q:
                    moved = [(pos + 1, q, a, 0), (pos + 1, op[2], a, 0)]
                    assert sparse.law(an, [(pos, q, a, 0), other]) == sparse.law(an, moved + [other])
            fs = [(pos, q, a, b), other, random_fault(circ, rng)]
            offset, basis = sparse.law(an, fs)
            u = {}
            x = sparse.sample_shift(an, fs, lambda k: u.setdefault(k, int(rng.integers(d))))
            for row in basis:
                piv = min(row)
                if x.get(piv):
                    sparse.dict_add(x, row, -x[piv], d)
            assert x == offset


@pytest.mark.parametrize("d", LARGE_DIMS + DIMS)
def test_s11_zero_exponent_faults_are_plain_clifford_shifts(d):
    """
    A fault that rotates no axis has the law of a Clifford circuit: the plain shift f. Its f equals
    the unit fault response that sdim.dem computes on the T-free circuit, at every dimension.
    """
    from sdim import Circuit as SdimCircuit
    from sdim.dem import compile_unit_responses
    checked = plain = 0
    for circ in (circuits.prototype(d), circuits.shared_gauge(d), circuits.reset_reuse(d), circuits.compute_uncompute(d, 2)):
        an = sparse_analysis(circ)
        sd = SdimCircuit(circ.n, d)
        sites = []
        n_records = sum(op[0] in ("M", "M_X") for op in circ.ops)
        measured = set()
        for pos, op in enumerate(circ.ops):
            live = [q for q in range(circ.n) if q not in measured]
            sd.add_gate("N1", live, noise_channel="d", prob=0.001)
            sites += [(pos, q) for q in live]
            if op[0] in ref.MAGIC:
                continue
            if op[0] in ("M", "M_X"):
                measured.add(op[1])
            if op[0] == "RESET":
                measured.discard(op[1])
            if op[0] == "MUL":
                sd.add_gate("MUL", op[1], a=op[2])
            else:
                sd.add_gate(op[0], *op[1:])
        for det in circ.detectors:
            sd.add_gate("DETECTOR", expr=" + ".join(f"{c % d}*rec[{r - n_records}]" for r, c in det.items()))
        locations = compile_unit_responses(sd).locations
        assert len(locations) == len(sites)
        for (pos, q), loc in zip(sites, locations):
            (fx, tx), (fz, tz) = sparse.unit_rows(an, pos, q)
            assert [fx, fz] == [dict(r) for r in loc.responses]
            checked += 1
            for (f, tau, a, b) in ((fx, tx, 1, 0), (fz, tz, 0, 1)):
                if not tau:
                    assert sparse.law(an, [(pos, q, a, b)]) == (f, [])
                    plain += 1
    assert checked > 50 and plain > 50


@pytest.mark.parametrize("d", LARGE_DIMS + DIMS)
def test_s11_law_depends_on_the_summed_rows_only(d):
    """
    The law of a fault set is the single-fault closed form at (sum of f, sum of tau). The ordered
    product of section 4 gives eta_g = lam sigma_g T_g and M_g = eta_g T_g / 2 and the same law,
    whatever the order of the faults.
    """
    rng = np.random.default_rng(d % 1000 + 3)
    inv2 = (d + 1) // 2
    for circ in large_circuits(d) + [circuits.measure_reuse(d, 1)]:
        an = sparse_analysis(circ)
        for _ in range(30):
            fs = [random_fault(circ, rng) for _ in range(int(rng.integers(2, 6)))]
            F, T = sparse.totals(an, fs)
            F2, eta, M = sparse.composite(an, fs)
            assert F2 == F
            assert eta == {g: sparse.lam(d) * an.axis_sign[g] * t % d for g, t in T.items()}
            assert M == {g: v for g, v in ((g, eta[g] * t * inv2 % d) for g, t in T.items()) if v}
            assert sparse.law_ordered(an, fs) == sparse.law_from_totals(an, F, T) == sparse.law(an, fs[::-1])


@pytest.mark.parametrize("d", (5, 2147483629))
def test_s11_repetition_memory_gauge_rows_stay_short(d):
    """
    On an X-basis repetition memory with a T layer in the middle, the raw gauge row of an axis has
    one entry per earlier round. After compression its length does not depend on the number of
    rounds.
    """
    raw, compressed = [], []
    for rounds in (4, 8, 16):
        circ = circuits.x_repetition(d, rounds)
        full = sparse.analyze(d, circ.n, circ.ops, circ.detectors, compress=False)
        small = sparse.analyze(d, circ.n, circ.ops, circ.detectors)
        raw.append(max(map(len, full.kappa)))
        compressed.append(max(map(len, small.kappa)))
        rng = np.random.default_rng(rounds)
        for _ in range(20):
            fs = [random_fault(circ, rng), random_fault(circ, rng)]
            assert sparse.law(small, fs) == sparse.law(full, fs)
    assert raw[0] < raw[1] < raw[2]
    assert compressed[0] == compressed[1] == compressed[2] <= 2


def test_s11_large_d_is_as_fast_as_small_d():
    """The reference formulas do the same number of integer operations at every d."""
    import time
    times = {}
    for d in (5, 2147483629):
        start = time.perf_counter()
        circ = circuits.mid_measure(d)
        an = sparse_analysis(circ)
        rng = np.random.default_rng(1)
        for _ in range(200):
            sparse.law(an, [random_fault(circ, rng), random_fault(circ, rng)])
        times[d] = time.perf_counter() - start
    assert times[2147483629] < 5 * times[5] + 0.5


# ============================================================================== section 10: worked example
def test_s10_worked_example():
    """The numbers of the worked example of the note, at d = 3."""
    d = 3
    circ = circuits.worked_example(d)
    an = sparse_analysis(circ)
    q0, q1 = ("start", 0), ("start", 1)
    assert an.axis_pos == [2, 3, 5, 7] and an.axis_sign == [1, -1, 1, -1]
    assert an.img == [{0: 2, 1: 1}, {0: 2, 1: 1}, {1: 1}, {1: 1}]
    assert an.kappa == [{q0: 2}, {q0: 2}, {q0: 2, q1: 2}, {q0: 2, q1: 2}]
    assert an.b == [0, 0, 0, 0] and an.zeta == [{}, {}] and an.c_det == [0, 0]
    assert sparse.accepted(an) == (True, "accepted")
    assert [sparse.determinism(an, j) for j in (0, 1)] == [(True, 0), (True, 0)]
    line = {(0, 0), (1, 2), (2, 1)}
    # Fault A: X on qudit 0 between T and T_INV.
    A = (3, 0, 1, 0)
    assert sparse.fault_rows(an, A) == ({}, {1: 1, 2: 1, 3: 1})
    F, eta, M = sparse.composite(an, [A])
    assert (F, eta, M) == ({}, {1: 1, 2: 2, 3: 1}, {1: 2, 2: 1, 3: 2})
    assert sparse.law(an, [A]) == ({}, [{0: 1, 1: 2}])
    assert ref.law_support(ref.oracle_law(circ, [A])) == (line, True)
    # Fault B: X^2 on qudit 0 after the CNOT. Alone it is a plain shift by 0.
    B = (5, 0, 2, 0)
    assert sparse.fault_rows(an, B) == ({}, {2: 2, 3: 2})
    assert sparse.composite(an, [B]) == ({}, {2: 1, 3: 2}, {2: 1, 3: 2})
    assert sparse.law(an, [B]) == ({}, [])
    assert ref.law_support(ref.oracle_law(circ, [B])) == ({(0, 0)}, True)
    # A then B: the exponents on the last two axes cancel.
    assert sparse.composite(an, [A, B]) == ({}, {1: 1}, {1: 2})
    assert sparse.law(an, [A, B]) == ({}, [{0: 1, 1: 2}])
    assert ref.law_support(ref.oracle_law(circ, [A, B])) == (line, True)
    # The same closed form at d = 5 and 7, by statevector.
    for dd in (5, 7):
        c2 = circuits.worked_example(dd)
        a2 = sparse_analysis(c2)
        for a in range(1, dd):
            assert sparse.law(a2, [(3, 0, a, 1)]) == ({}, [{0: 1, 1: dd - 1}])
            assert ref.law_support(ref.oracle_law(c2, [(3, 0, a, 1)]))[0] == {(t, -t % dd) for t in range(dd)}
        assert ref.law_support(ref.oracle_law(c2, [(3, 0, 0, 2)]))[0] == {(dd - 2, 2)}
        assert ref.law_support(ref.oracle_law(c2, [(5, 0, 3, 0)]))[0] == {(0, 0)}

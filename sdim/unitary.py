import numpy as np
import cirq
import operator
from itertools import product
from sympy import isprime
from .gatedata import _check_t_dimension

def generate_tau(d):
    """
    Generates the tau value for dimension d. Given by Beaudrap.
    Args:
        d: The dimension of the tau value
    Returns:
        The tau value for dimension d
    """
    return np.exp(1j * np.pi * (d**2 + 1) / d)

def generate_identity_matrix(d):
    """
    Generates the identity matrix for dimension d.
    Args:
        d: The dimension of the identity matrix
    Returns:
        The identity matrix of dimension d
    """
    return np.eye(d)

def generate_x_matrix(d):
    """
    Generates the generalized Pauli-X matrix for dimension d.
    Args:
        d: The dimension of the X matrix
    Returns:
        The X matrix of dimension d
    """
    X = np.zeros((d, d), dtype=np.complex128)
    for i in range(d):
        X[i, (i - 1) % d] = 1
    return X

def generate_z_matrix(d):
    """
    Generates the generalized Pauli-Z matrix for dimension d.
    Args:
        d: The dimension of the Z matrix
    Returns:
        The Z matrix of dimension d
    """
    Z = np.zeros((d, d), dtype=np.complex128)
    for i in range(d):
        Z[i, i] = np.exp(2 * np.pi * 1j * i / d)
    return Z

def generate_h_matrix(d):
    """
    Generates the generalized Hadamard matrix for dimension d.
    Args:
        d: The dimension of the Hadamard matrix
    Returns:
        The Hadamard matrix of dimension d
    """
    H = np.zeros((d, d), dtype=np.complex128)
    if isprime(d):
        for m in range(d):
            for n in range(d):
                H[m, n] = 1 / np.sqrt(d) * np.exp(2 * np.pi * 1j * m * n / d)
    else:
        tau = generate_tau(d)
        for m in range(d):
            for n in range(d):
                H[m, n] = 1 / np.sqrt(d) * tau**(2 * m * n)
    return H

def generate_m_matrix(d, a):
    """
    Generates the multiplicative gate based on some integer a coprime to d and the dimension d.
    Args:
        d: The dimension of the multiplicative gate
        a: The integer coprime to d
    Returns:
        The multiplicative gate of dimension d and integer a
    """
    M = np.zeros((d, d), dtype=np.complex128)
    if np.gcd(a, d) != 1:
        raise ValueError("a and d must be coprime")
    for q in range(d):
        M[a*q % d, q] = 1
    return M

def generate_p_matrix(d):
    """
    Generates the phase shift matrix for dimension d. An important distinction is 
    made between prime and non-prime dimensions. For prime dimensions, the function follows "An Ideal Characterization of the Clifford Operators" (Farinholt).
    For non-prime dimensions, the function follows "A linearized stabilizer formalism for systems of finite dimension" (Beaudrap).
    Args:
        d: The dimension of the phase shift matrix
    Returns:
        The phase shift matrix of dimension d
    """
    P = np.eye(d, dtype=np.complex128)
    if isprime(d):
        omega = np.exp(2j * np.pi / d)
        for j in range(d):
            if d % 2 == 1:  # For odd d
                P[j, j] = omega ** (j * (j - 1) / 2)
            else:  # For even d
                P[j, j] = omega ** (j ** 2 / 2)
    else:
        tau = generate_tau(d)
        for j in range(d):
            P[j, j] = tau ** (j ** 2)
    return P

def generate_cnot_matrix(d):
    """
    Geneates the CNOT (SUM) gate for dimension d. Does not contain the phase correction present in the d even case as present in Farinholt.
    Args:
        d: The dimension of the CNOT gate
    Returns:
        The CNOT gate of dimension d
    """
    CNOT = np.zeros((d**2, d**2),dtype=np.complex128)
    for i, j in product(range(d), repeat=2):
        CNOT[d * i + j, d * i + (i + j) % d] = 1
    CNOT = CNOT.reshape(d**2, d**2)
    CNOT = CNOT.transpose()
    return CNOT


def t_phase_exponents(d):
    """
    The exact phases of the qudit T gate: T|k> = exp(2 pi i t_k / m) |k> for k = 0, ..., d - 1.

    sdim's T is diagonal in the computational basis, and its phases are roots of unity of order m:
        - d >= 5 prime: m = d and t_k = k^3 * 6^-1 mod d, so T = diag(w^(k^3 / 6)) with
          w = exp(2 pi i / d) and 1/6 taken mod d.
        - d = 3: 6 has no inverse mod 3, so m = 9 and t = (0, 1, 8), that is T = diag(1, xi, xi^-1)
          with xi = exp(2 pi i / 9).  Equivalently t_k = k^3 mod 9.
    T_INV is the inverse of T, with exponents -t_k mod m.

    With sdim's X|k> = |k + 1>, Z = diag(w^k) and P = diag(w^(k (k - 1) / 2)):
        - d >= 5: T^d = I, and T X T^dag = w^(1/6) X P Z.
        - d = 3: T^3 = Z and T^9 = I, and T X T^dag = xi X diag(1, w^-1, 1) = xi X (P Z)^-1.
          diag(1, w^-1, 1) = w^(k^2 + k) is Clifford.  Note the inverse of P Z here, where d >= 5
          has P Z itself.
        - T Z T^dag = Z.  So T maps every Pauli to a Clifford gate: T is in the third level of
          the Clifford hierarchy, and it is not Clifford.

    Other qudit T gates in the literature, up to a global phase:
        - Howard and Vala, "Qudit versions of the qubit pi-over-eight gate" (arXiv:1206.1598): for
          d >= 5, T is their U_v(z', gamma', eps') of Eq. (24) with z' = 2^-1, gamma' = 1 and
          eps' = -12^-1 mod d.  At d = 3, T is their Eq. (29), U_v = diag(1, zeta, zeta^8) with
          (z', gamma', eps') = (1, 2, 0).
        - Campbell, Anwar and Browne, "Magic state distillation in all prime dimensions using
          quantum Reed-Muller codes" (arXiv:1205.3104): their canonical M_d gate (Eqs. 6 and 7,
          with m = 1 for d >= 5 and m = 2 for d = 3) is T P^-1 Z^(-1/2) for d >= 5 and
          T^-1 P^-1 at d = 3.
        - Watson, Campbell, Anwar and Browne, "Qudit color codes and gauge color codes in all
          spatial dimensions" (arXiv:1503.08800): their T = diag(w^(k^3)) (Eq. 6) is T^6 for
          d >= 5, and their qutrit gate diag(gamma^(k^3)) with gamma = exp(2 pi i / 9) (Eq. 7) is
          T at d = 3.
    tests/test_t_gates.py checks each of these relations numerically.

    Args:
        d (int): The qudit dimension, an odd prime.

    Returns:
        tuple[list[int], int]: The exponents (t_0, ..., t_{d-1}), each in [0, m), and the order m
            of the roots of unity (9 at d = 3, d otherwise).

    Raises:
        ValueError: If d is 2 or not prime.
    """
    d = operator.index(d)
    _check_t_dimension(d)
    if d == 3:
        return [0, 1, 8], 9
    inverse_six = pow(6, -1, d)
    return [k * k * k * inverse_six % d for k in range(d)], d


def generate_t_matrix(d):
    """
    Generates the qudit T gate, diag(exp(2 pi i t_k / m)), for an odd prime dimension d.

    See t_phase_exponents for the convention: T = diag(w^(k^3 / 6)) for d >= 5, and
    T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9) at d = 3.

    Args:
        d: The dimension of the T gate, an odd prime.
    Returns:
        The T matrix of dimension d
    Raises:
        ValueError: If d is 2 or not prime.
    """
    exponents, order = t_phase_exponents(d)
    return np.diag(np.exp(2j * np.pi * np.array(exponents, dtype=np.float64) / order))


def generate_t_inv_matrix(d):
    """
    Generates T_INV, the inverse (and conjugate transpose) of the qudit T gate.

    Args:
        d: The dimension of the gate, an odd prime.
    Returns:
        The T_INV matrix of dimension d
    Raises:
        ValueError: If d is 2 or not prime.
    """
    exponents, order = t_phase_exponents(d)
    return np.diag(np.exp(-2j * np.pi * np.array(exponents, dtype=np.float64) / order))


class GeneralizedTGate(cirq.Gate):
    """The qudit T gate of t_phase_exponents, for an odd prime dimension d."""

    def __init__(self, d):
        super(GeneralizedTGate, self).__init__()
        _check_t_dimension(d)
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_t_matrix(self.d)

    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedTGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"T_{self.d}"


class GeneralizedTGateInverse(cirq.Gate):
    """T_INV, the inverse of the qudit T gate, for an odd prime dimension d."""

    def __init__(self, d):
        super(GeneralizedTGateInverse, self).__init__()
        _check_t_dimension(d, "T_INV")
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_t_inv_matrix(self.d)

    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedTGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"T_{self.d}†"


class GeneralizedHadamardGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedHadamardGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_h_matrix(self.d)
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedHadamardGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"H_{self.d}"
    
class GeneralizedHadamardGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedHadamardGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj(generate_h_matrix(self.d)).T
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedHadamardGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args): 
        return f"H_{self.d}†"
    

class GeneralizedPhaseShiftGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedPhaseShiftGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_p_matrix(self.d)

    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedPhaseShiftGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"P_{self.d}"
    
class GeneralizedPhaseShiftGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedPhaseShiftGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj(generate_p_matrix(self.d)).T

    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedPhaseShiftGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"P_{self.d}†"

class GeneralizedMultiplicationGate(cirq.Gate):
    def __init__(self, d, a):
        super(GeneralizedMultiplicationGate, self).__init__()
        self.d = d
        self.a = a

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        # Only an a coprime to d gives a permutation (generate_m_matrix raises otherwise).
        return bool(np.gcd(self.a, self.d) == 1)

    def _unitary_(self):
        return generate_m_matrix(self.d, self.a)

    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            # pow() with a modulus rejects NumPy integers (operator.index still rejects floats).
            return GeneralizedMultiplicationGate(self.d, pow(operator.index(self.a), -1, operator.index(self.d)))
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"MUL_{self.a}"

class GeneralizedXPauliGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedXPauliGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_x_matrix(self.d)
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedXPauliGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"X_{self.d}"
    
class GeneralizedXPauliGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedXPauliGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj(generate_x_matrix(self.d)).T
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedXPauliGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"X_{self.d}†"
    
class GeneralizedZPauliGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedZPauliGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_z_matrix(self.d)
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedZPauliGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"Z_{self.d}"
    
class GeneralizedZPauliGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedZPauliGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj(generate_z_matrix(self.d)).T
    
    def __pow__(self, exponent):
        if exponent == 0:
            return IdentityGate(self.d)
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedZPauliGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return f"Z_{self.d}†"
    
class GeneralizedCNOTGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedCNOTGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d, self.d)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_cnot_matrix(self.d)
    
    def __pow__(self, exponent):
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedCNOTGateInverse(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return (f"CNOT_{self.d}_control", f"CNOT_{self.d}_target")
    
class GeneralizedCNOTGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedCNOTGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d, self.d)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj(generate_cnot_matrix(self.d)).T
    
    def __pow__(self, exponent):
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedCNOTGate(self.d)
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return (f"CNOT_{self.d}_control†", f"CNOT_{self.d}_target†")
    
class GeneralizedCZGate(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedCZGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d, self.d)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return (np.kron(generate_identity_matrix(self.d), generate_h_matrix(self.d))) @ generate_cnot_matrix(self.d) @ (np.kron(generate_identity_matrix(self.d), np.conj(generate_h_matrix(self.d)).T))
    
    def __pow__(self, exponent):
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedCZGateInverse(self.d)
        return NotImplemented
        
    def _circuit_diagram_info_(self, args):
        return (f"CZ_{self.d}_control", f"CZ_{self.d}_target")
    

class GeneralizedCZGateInverse(cirq.Gate):
    def __init__(self, d):
        super(GeneralizedCZGateInverse, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d, self.d)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return np.conj((np.kron(generate_identity_matrix(self.d), generate_h_matrix(self.d))) @ generate_cnot_matrix(self.d) @ (np.kron(generate_identity_matrix(self.d), np.conj(generate_h_matrix(self.d)).T))).T
    
    def __pow__(self, exponent):
        if exponent == 1:
            return self
        if exponent == -1:
            return GeneralizedCZGate(self.d)
        return NotImplemented
        
    def _circuit_diagram_info_(self, args):
        return (f"CZ_{self.d}_control†", f"CZ_{self.d}_target†")

class IdentityGate(cirq.Gate):
    def __init__(self, d):
        super(IdentityGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d,)

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return generate_identity_matrix(self.d)
    
    def __pow__(self, _):
        return IdentityGate(self.d)

    def _circuit_diagram_info_(self, args):
        return f"I_{self.d}"

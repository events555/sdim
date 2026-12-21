import numpy as np
from . import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
import cirq
import operator
from itertools import product
from sympy import isprime
from .gatedata import (_check_t_dimension, p_phase_exponent, p_phase_order, parse_pauli_product, t_phase_exponent,
                       t_phase_order)

def generate_tau(d):
    """
    Generates the tau value for dimension q. Given by Beaudrap.
    Args:
        d: The dimension of the tau value
    Returns:
        The tau value for dimension q
    """
    return np.exp(1j * np.pi * (d**2 + 1) / d)

def generate_identity_matrix(d):
    """
    Generates the identity matrix for dimension q.
    Args:
        d: The dimension of the identity matrix
    Returns:
        The identity matrix of dimension q
    """
    return np.eye(d)

def generate_x_matrix(d):
    """
    Generates the generalized Pauli-X matrix for dimension q.
    Args:
        d: The dimension of the X matrix
    Returns:
        The X matrix of dimension q
    """
    X = np.zeros((d, d), dtype=np.complex128)
    for i in range(d):
        X[i, (i - 1) % d] = 1
    return X

def generate_z_matrix(d):
    """
    Generates the generalized Pauli-Z matrix for dimension q.
    Args:
        d: The dimension of the Z matrix
    Returns:
        The Z matrix of dimension q
    """
    Z = np.zeros((d, d), dtype=np.complex128)
    for i in range(d):
        Z[i, i] = np.exp(2 * np.pi * 1j * i / d)
    return Z

def generate_h_matrix(d):
    """
    Generates the generalized Hadamard matrix for dimension q.
    Args:
        d: The dimension of the Hadamard matrix
    Returns:
        The Hadamard matrix of dimension q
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
    Generates the multiplicative gate based on some integer a coprime to q and the dimension q.
    Args:
        d: The dimension of the multiplicative gate
        a: The integer coprime to q
    Returns:
        The multiplicative gate of dimension q and integer a
    """
    M = np.zeros((d, d), dtype=np.complex128)
    if np.gcd(a, d) != 1:
        raise ValueError("a and d must be coprime")
    for q in range(d):
        M[a*q % d, q] = 1
    return M

def generate_p_matrix(d):
    """
    Generates the phase shift matrix for dimension q. An important distinction is
    made between prime and non-prime dimensions. For prime dimensions, the function follows "An Ideal Characterization of the Clifford Operators" (Farinholt).
    For non-prime dimensions, the function follows "A linearized stabilizer formalism for systems of finite dimension" (Beaudrap).
    Args:
        d: The dimension of the phase shift matrix
    Returns:
        The phase shift matrix of dimension q
    """
    P = np.eye(d, dtype=np.complex128)
    if isprime(d):
        omega = np.exp(2j * np.pi / d)
        for j in range(d):
            if d % 2 == 1:  # For odd q
                P[j, j] = omega ** (j * (j - 1) / 2)
            else:  # For even q
                P[j, j] = omega ** (j ** 2 / 2)
    else:
        tau = generate_tau(d)
        for j in range(d):
            P[j, j] = tau ** (j ** 2)
    return P

def generate_cnot_matrix(d):
    """
    Geneates the CNOT (SUM) gate for dimension q. Does not contain the phase correction present in the q even case as present in Farinholt.
    Args:
        d: The dimension of the CNOT gate
    Returns:
        The CNOT gate of dimension q
    """
    CNOT = np.zeros((d**2, d**2),dtype=np.complex128)
    for i, j in product(range(d), repeat=2):
        CNOT[d * i + j, d * i + (i + j) % d] = 1
    CNOT = CNOT.reshape(d**2, d**2)
    CNOT = CNOT.transpose()
    return CNOT


def _t_diagonal(d, inverse):
    """The diagonal of T (or T_INV) at a small prime q, from the integer phases of sdim.gatedata."""
    order = t_phase_order(d)
    exponents = np.array([t_phase_exponent(k, d, inverse) for k in range(d)], dtype=np.float64)
    return np.exp(2j * np.pi * exponents / order)


def generate_t_matrix(d):
    """
    Generates the qudit T gate, diag(exp(2 pi i e_k / m)), for an odd prime dimension q.

    The definition, with its relation to other qudit T gates in the literature, is
    sdim.gatedata.t_phase_exponent: T = diag(w^(k^3 / 6)) for q >= 5, T = diag(1, xi, xi^-1)
    with xi = exp(2 pi i / 9) at q = 3, and T = diag(1, exp(i pi / 4)) at q = 2.  Like the other
    matrices here, this is a dense q x q array for Cirq, so it is only practical at small q.  The
    Cirq gates are GeneralizedTGate and GeneralizedTGateInverse in sdim.circuit_io, which exist
    only at prime q.

    Args:
        d: The dimension of the T gate, a prime.
    Returns:
        The T matrix of dimension q
    Raises:
        ValueError: If q is not prime.
    """
    return np.diag(_t_diagonal(d, inverse=False))


def generate_t_inv_matrix(d):
    """
    Generates T_INV, the inverse (and conjugate transpose) of the qudit T gate.

    Args:
        d: The dimension of the gate, a prime.
    Returns:
        The T_INV matrix of dimension q
    Raises:
        ValueError: If q is not prime.
    """
    return np.diag(_t_diagonal(d, inverse=True))


def _p_diagonal(d):
    """The diagonal of sdim's P at a small prime q (diag(1, i) at q = 2), from sdim.gatedata's phases."""
    order = p_phase_order(d)
    return np.exp(2j * np.pi * np.array([p_phase_exponent(k, d) for k in range(d)], dtype=np.float64) / order)


def generate_cs_matrix(d, inverse=False):
    """
    Generates the controlled phase gate CS |j, k> = |j> P^j |k> (CS_INV with inverse=True).

    The first qudit (the control) is the first tensor factor, so |j, k> has index j q + k.  At
    odd q the phase is w^(j k (k - 1) / 2) with sdim's P.  At q = 2, P = S = diag(1, i) and
    CS = diag(1, 1, 1, i), the qubit controlled-S, which is symmetric in its two qubits.

    Args:
        d: The dimension, a prime.
        inverse: Give CS_INV, the conjugate transpose.  Defaults to False.
    Returns:
        The q^2 x q^2 diagonal matrix.
    Raises:
        ValueError: If q is not prime.
    """
    _check_t_dimension(d, "CS")
    order = p_phase_order(d)
    j, k = np.divmod(np.arange(d * d), d)
    exponent = (j * np.array([p_phase_exponent(v, d) for v in range(d)])[k]) % order
    diagonal = np.exp(2j * np.pi * exponent / order)
    return np.diag(diagonal.conj() if inverse else diagonal)


def generate_ccz_matrix(d):
    """
    Generates CCZ |a, b, c> = w^(a b c) |a, b, c>, with |a, b, c> at index a q^2 + b q + c.

    Args:
        d: The dimension, a prime.
    Returns:
        The q^3 x q^3 diagonal matrix.
    Raises:
        ValueError: If q is not prime.
    """
    _check_t_dimension(d, "CCZ")
    a, rest = np.divmod(np.arange(d ** 3), d * d)
    b, c = np.divmod(rest, d)
    return np.diag(np.exp(2j * np.pi * ((a * b % d) * c % d) / d))


def weyl_matrix(d, factors, num_qudits, negated=False):
    """
    The Weyl operator s W(u) of a Pauli product on num_qudits qudits, as a dense q^n x q^n matrix.

    W(x, z) = w^(x z / 2) X^x Z^z on each factor, with 1/2 taken mod q at odd q and
    W(x, z) = i^(x z) X^x Z^z at q = 2 (so W(1, 1) = Y).  Qudit 0 is the first tensor factor.

    Args:
        d: The dimension, a prime.
        factors: (qudit, x, z) triples, as sdim.gatedata.parse_pauli_product gives them.
        num_qudits: The number of qudits n.
        negated: Multiply by -1 (q = 2 only).
    Returns:
        The matrix.
    """
    x_matrix, z_matrix = generate_x_matrix(d), generate_z_matrix(d)
    singles = [np.eye(d, dtype=np.complex128) for _ in range(num_qudits)]
    for qudit, x, z in factors:
        if d == 2:
            phase = 1j ** (x * z % 4)
        else:
            phase = np.exp(2j * np.pi * (x * z * pow(2, -1, d) % d) / d)
        singles[qudit] = phase * np.linalg.matrix_power(x_matrix, x) @ np.linalg.matrix_power(z_matrix, z)
    out = np.ones((1, 1), dtype=np.complex128)
    for single in singles:
        out = np.kron(out, single)
    return -out if negated else out


def _eigenprojectors(d, w):
    """The projectors Pi_j on the eigenspaces w^j of a Weyl operator w with w^q = 1, j = 0 .. q - 1."""
    size = w.shape[0]
    powers = [np.eye(size, dtype=np.complex128)]
    for _ in range(d - 1):
        powers.append(powers[-1] @ w)
    omega = np.exp(2j * np.pi / d)
    return [sum(omega ** (-j * m % d) * powers[m] for m in range(d)) / d for j in range(d)]


def generate_pauli_rotation_matrix(d, pauli, num_qudits, gate="TPP"):
    """
    Generates the T gate (TPP, TPP_INV) or the P gate (SPP, SPP_INV) about a Pauli product.

    With Pi_j the projector on the eigenspace w^j of the product P (in Weyl form, see weyl_matrix),
    TPP = sum_j t(j) Pi_j with t the phase of sdim's T gate (sdim.gatedata.t_phase_exponent) and
    SPP = sum_j p(j) Pi_j with p the phase of sdim's P gate (sdim.gatedata.p_phase_exponent).  So
    TPP Z0 is T on qudit 0 and SPP Z0 is P.  At q = 2 the eigenspace -1 of P gets exp(i pi / 4)
    under TPP and i under SPP, xtim's and Stim's convention, and TPP P TPP P = SPP P.

    Args:
        d: The dimension, a prime.
        pauli: The Pauli product, as text (X0*Y1*Z2) or as accepted by
            sdim.gatedata.parse_pauli_product.
        num_qudits: The number of qudits of the matrix.
        gate: "TPP", "TPP_INV", "SPP" or "SPP_INV".
    Returns:
        The q^n x q^n matrix.
    Raises:
        ValueError: If q is not prime or the product is invalid.
    """
    _check_t_dimension(d, gate)
    product = parse_pauli_product(pauli, d, num_qudits)
    w = weyl_matrix(d, product.factors, num_qudits, product.negated)
    if gate in ("TPP", "TPP_INV"):
        order = t_phase_order(d)
        phases = [t_phase_exponent(j, d, inverse=gate == "TPP_INV") for j in range(d)]
    elif gate in ("SPP", "SPP_INV"):
        order = p_phase_order(d)
        phases = [p_phase_exponent(j, d) * (-1 if gate == "SPP_INV" else 1) % order for j in range(d)]
    else:
        raise ValueError(f"no rotation about a Pauli product named {gate}")
    return sum(np.exp(2j * np.pi * e / order) * projector for e, projector in zip(phases, _eigenprojectors(d, w)))


def generate_ch_matrix(d):
    """
    Generates CH (control first): CH = T_Y CZ T_Y^-1 with T_Y the T gate about the Weyl operator
    Y = w^(1/2) X Z (i X Z at q = 2) on the target.

    It equals |j><j| (x) U^j with the Clifford U = T_Y Z T_Y^dag, whose order is q.  At q = 2,
    U = H and CH is the controlled Hadamard (xtim's (W T W^dag) CZ (W T^dag W^dag), W = S H).

    Args:
        d: The dimension, a prime.
    Returns:
        The q^2 x q^2 matrix.
    Raises:
        ValueError: If q is not prime.
    """
    _check_t_dimension(d, "CH")
    t_y = generate_pauli_rotation_matrix(d, "Y1", 2, "TPP")
    j, k = np.divmod(np.arange(d * d), d)
    cz = np.diag(np.exp(2j * np.pi * (j * k % d) / d))
    return t_y @ cz @ t_y.conj().T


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
        # Only an a coprime to q gives a permutation (generate_m_matrix raises otherwise).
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

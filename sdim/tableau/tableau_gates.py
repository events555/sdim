import random
import math
import copy
from dataclasses import dataclass
from typing import Tuple, Optional, List
from .tableau_composite import WeylTableau
from .tableau_prime import ExtendedTableau
from .dataclasses import MeasurementResult, Tableau
from ..pauli_channel import PauliTableSampler, pauli_table_sampler
from .._random import randint as _randint
import numpy as np
import random
    
# Gate application functions
def apply_I(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply identity gate (do nothing).

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    return None

def _apply_pauli_powers(tableau: Tableau, qudit_index: int, x_exp: int, z_exp: int) -> None:
    """
    Apply X^x_exp Z^z_exp to a single qudit.

    The cost does not grow with the exponents, which matters for large dimensions where
    applying X one power at a time would take up to d gate calls.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The qudit to act on.
        x_exp (int): Power of X.
        z_exp (int): Power of Z.
    """
    x_exp = int(x_exp) % tableau.dimension
    z_exp = int(z_exp) % tableau.dimension

    if isinstance(tableau, WeylTableau):
        # X adds the qudit's Z row to the phases and Z subtracts its X row, so powers just scale the rows.
        tableau.phase_vector += x_exp * tableau.z_block[qudit_index, :] - z_exp * tableau.x_block[qudit_index, :]
        tableau.phase_vector %= tableau.dimension
        return None

    if x_exp == 0 and z_exp == 0:
        return None
    # One kernel call that has the same effect as the gate sequence below.
    if isinstance(tableau, ExtendedTableau) and tableau._fast_pauli(qudit_index, x_exp, z_exp):
        return None

    # Prime dimension: the multiplication gate M_a satisfies M_a X M_a^-1 = X^a and M_a Z M_a^-1 = Z^(a^-1),
    # so X^k = M_k X M_k^-1 and Z^k = M_k^-1 Z M_k.  Only a power of 1 is possible at d = 2.
    if x_exp == 1 or x_exp == 0:
        if x_exp:
            apply_X(tableau=tableau, qudit_index=qudit_index)
    else:
        tableau.multiply(qudit_index, pow(x_exp, -1, tableau.dimension))
        apply_X(tableau=tableau, qudit_index=qudit_index)
        tableau.multiply(qudit_index, x_exp)
    if z_exp == 1 or z_exp == 0:
        if z_exp:
            apply_Z(tableau=tableau, qudit_index=qudit_index)
    else:
        tableau.multiply(qudit_index, z_exp)
        apply_Z(tableau=tableau, qudit_index=qudit_index)
        tableau.multiply(qudit_index, pow(z_exp, -1, tableau.dimension))
    return None

def _get_noise_channel(params: dict) -> str:
    """
    Normalize the user-facing noise channel parameter name.
    """
    return params.get('noise_channel', params.get('channel', 'd'))

def apply_X(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Pauli X gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    if isinstance(tableau, WeylTableau):
        tableau.x(qudit_index)
    elif isinstance(tableau, ExtendedTableau) and tableau._fast_pauli(qudit_index, 1, 0):
        # One kernel call with the same effect as the gate sequence below.
        pass
    else:
        if tableau.even:
            tableau.hadamard(qudit_index)
            tableau.phase(qudit_index)
            tableau.phase(qudit_index)
            tableau.hadamard(qudit_index)
        else:
            tableau.hadamard(qudit_index)
            tableau.phase_inv(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.phase(qudit_index)
            tableau.hadamard(qudit_index)
    return None

def apply_X_inv(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Pauli X inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    if isinstance(tableau, WeylTableau):
        tableau.x_inv(qudit_index)
    elif isinstance(tableau, ExtendedTableau) and tableau._fast_pauli(qudit_index, -1, 0):
        # One kernel call with the same effect as the gate sequence below.
        pass
    else:
        if tableau.even:
            tableau.hadamard(qudit_index)
            tableau.phase(qudit_index)
            tableau.phase(qudit_index)
            tableau.hadamard(qudit_index)
        else:
            tableau.hadamard(qudit_index)
            tableau.phase(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.phase_inv(qudit_index)
            tableau.hadamard(qudit_index)
    return None

def apply_Z(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Pauli Z gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    if isinstance(tableau, WeylTableau):
        tableau.z(qudit_index)
    elif isinstance(tableau, ExtendedTableau) and tableau._fast_pauli(qudit_index, 0, 1):
        # One kernel call with the same effect as the gate sequence below.
        pass
    else:
        if tableau.even:
            tableau.phase(qudit_index)
            tableau.phase(qudit_index)
        else:
            tableau.phase_inv(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.phase(qudit_index)
            tableau.hadamard(qudit_index)
            tableau.hadamard(qudit_index)
    return None

def apply_Z_inv(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Pauli Z inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    if isinstance(tableau, WeylTableau):
        tableau.z_inv(qudit_index)
    elif isinstance(tableau, ExtendedTableau) and tableau._fast_pauli(qudit_index, 0, -1):
        # One kernel call with the same effect as the gate sequence below.
        pass
    else:
        if tableau.even:
            tableau.phase_inv(qudit_index)
            tableau.phase_inv(qudit_index)
        else:
            tableau.phase(qudit_index)
            tableau.hadamard_inv(qudit_index)
            tableau.hadamard_inv(qudit_index)
            tableau.phase_inv(qudit_index)
            tableau.hadamard_inv(qudit_index)
            tableau.hadamard_inv(qudit_index)
    return None

def apply_H(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Hadamard gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    tableau.hadamard(qudit_index)
    return None

def apply_H_inv(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Hadamard inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    tableau.hadamard_inv(qudit_index)
    return None

def apply_P(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Phase gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    tableau.phase(qudit_index)
    return None

def apply_P_inv(tableau: Tableau, qudit_index: int, *_) -> None:
    """
    Apply Phase inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to apply the gate to.
        _ : Unused target index.

    Returns:
        None
    """
    tableau.phase_inv(qudit_index)
    return None

def apply_CNOT(tableau: Tableau, control: int, target: int, *_) -> None:
    """
    Apply CNOT gate.

    Args:
        tableau (Tableau): The quantum tableau.
        control (int): The index of the control qudit.
        target (int): The index of the target qudit.

    Returns:
        None
    """
    tableau.cnot(control, target)
    return None

def apply_CNOT_inv(tableau: Tableau, control: int, target: int, *_) -> None:
    """
    Apply CNOT inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        control (int): The index of the control qudit.
        target (int): The index of the target qudit.

    Returns:
        None
    """
    tableau.cnot_inv(control, target)
    return None

def apply_CZ(tableau: Tableau, control: int, target: int, *_) -> None:
    """
    Apply CZ gate.

    Args:
        tableau (Tableau): The quantum tableau.
        control (int): The index of the control qudit.
        target (int): The index of the target qudit.

    Returns:
        None
    """
    tableau.hadamard_inv(target)
    tableau.cnot(control, target)
    tableau.hadamard(target)
    return None

def apply_CZ_inv(tableau: Tableau, control: int, target: int, *_) -> None:
    """
    Apply CZ inverse gate.

    Args:
        tableau (Tableau): The quantum tableau.
        control (int): The index of the control qudit.
        target (int): The index of the target qudit.

    Returns:
        None
    """
    tableau.hadamard_inv(target)
    tableau.cnot_inv(control, target)
    tableau.hadamard(target)
    return None

def apply_measure(tableau: Tableau, qudit_index: int, *_) -> Optional[MeasurementResult]:
    """
    Apply measurement.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to measure.
        _ : Unused target index.

    Returns:
        Optional[MeasurementResult]: The result of the measurement, if applicable.
    """
    if isinstance(tableau, WeylTableau):
        return tableau.measure_z(qudit_index)
    else:
        return tableau.measure(qudit_index)

def apply_measure_x(tableau: Tableau, qudit_index: int, *_) -> Optional[MeasurementResult]:
    """
    Apply X-basis measurement.

    Rotates into the Z basis with H_INV, measures, and rotates back with H, so the qudit is left
    in the X eigenstate that matches the outcome (measuring M_X again repeats it).

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to measure.
        _ : Unused target index.

    Returns:
        Optional[MeasurementResult]: The result of the measurement, if applicable.
    """
    tableau.hadamard_inv(qudit_index)
    if isinstance(tableau, WeylTableau):
        result = tableau.measure_z(qudit_index)
    else:
        result = tableau.measure(qudit_index)
    tableau.hadamard(qudit_index)
    return result

def apply_SWAP(tableau: Tableau, qudit_index: int, target_index: int, *_) -> None:
    """
    Apply SWAP gate.

    Taken from Beaudrap Lemma 6 (eq 19) for composite case
    Taken from Farinholt Figure 1 for prime case.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the first qudit to swap.
        target_index (int): The index of the second qudit to swap.

    Returns:
        None
    """
    if isinstance(tableau, WeylTableau):
        tableau.cnot(qudit_index, target_index)
        tableau.cnot_inv(target_index, qudit_index)
        tableau.cnot(qudit_index, target_index)
        tableau.hadamard(qudit_index)
        tableau.hadamard(qudit_index)
    else:
        tableau.cnot(qudit_index, target_index)
        tableau.hadamard(qudit_index)
        tableau.hadamard(target_index)
        tableau.cnot(qudit_index, target_index)
        tableau.hadamard(qudit_index)
        tableau.hadamard(target_index)
        tableau.cnot(qudit_index, target_index)
        tableau.hadamard(target_index)
        tableau.hadamard(target_index)
    return None

def apply_reset(tableau: Tableau, qudit_index: int, *_) -> Optional[MeasurementResult]:
    """
    Apply reset gate. IF the qudit is measured to be in the $/ket{1}$ state, reset it to the $/ket{0}$ state.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit to reset.
        _ : Unused target index.

    Returns:
        Optional[MeasurementResult]: The result of the measurement, if applicable.
    """
    if isinstance(tableau, WeylTableau):
        return tableau.measure_z(qudit_index)
    else:
        return tableau.measure(qudit_index)
    
def apply_multiplication(tableau: Tableau, qudit_index: int, _, params: dict) -> None:
    """
    Apply a multiplicative Clifford gate to a qudit.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The qudit on which to act.
        _ : Unused target index.
        params (dict): Must contain either ``a`` or ``scalar``.
    """
    if params is None:
        raise ValueError("Multiplication gate requires a scalar parameter.")

    scalar = params.get('a', params.get('scalar'))
    if scalar is None:
        raise ValueError("Multiplication gate requires an 'a' parameter.")

    tableau.multiply(qudit_index, int(scalar))
    return None
    
def apply_single_qudit_noise(tableau : Tableau, qudit_index: int, _, params: dict) -> None:
    """
    DEPRECIATED -- Noise behavior is handled in program.py in Pauli frames.  This gate definition is nonetheless included for the sake of documentation and completeness.
    
    Given a probability and noise channel type, probabilistically applies a qudit Pauli to a target qudit.  Supports channels for flips, phase dampening, and depolarizing noise.  
    Defaults to applying depolarizing noise with probability 0.5 if no parameters are passed.  
    For a tableau of dimension d and with a probability argument p, the channels behave in the following way:

    Flip: Applies a qudit Pauli of the form X^a on the target qudit with probability p, where a is randomly sampled from {0, 1, ..., d - 1}.

    Phase dampening: Applies a qudit Pauli of the form Z^a on the target qudit with probability p, where a is randomly sampled from {0, 1, ..., d - 1}.

    Depolarizing: Applies a qudit Pauli of the form of X^a Z^b with probability p, where a and b are elements of {0, 1, ..., d - 1}, and the tuple (a, b) is randomly sampled from the set {(a, b) | (a != 0) OR (b != 0)}.

    With pauli_probs instead, the gate applies X^a Z^b with the probability the table gives for (a, b), and the identity otherwise (see apply_pauli_table_noise).  A table of class keys such as X* gives each class a probability, and the gate then draws each starred exponent uniformly from 1 .. d - 1.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The index of the qudit on which to apply noise.
        _ : Unused target index.
        noise_channel ((named) str): The type of noise applied to the target qudit.  Flip, phase, and depolarizing errors are "f", "p", and "d", respectively.
        prob ((named) float): The probability that a non-identity Pauli gate is applied to the target qudit.
        pauli_probs ((named) Mapping): A table of Paulis (a, b) and their probabilities, as Circuit.add_gate stores it.  It replaces noise_channel and prob.

    Returns:
        None  

    Raises:
        ValueError: If pauli_probs is not a valid N1 table for the tableau's dimension.
    """
    table = params.get('pauli_probs')
    if table is not None:
        apply_pauli_table_noise(tableau, qudit_index, None,
                                pauli_table_sampler(table, tableau.dimension, 1, "N1 pauli_probs"))
        return None
    prob = float(params.get('prob', 0.5))
    noise_channel = _get_noise_channel(params)

    if noise_channel == 'd':
        num = random.uniform(0.0, 1.0)
        # Determine whether to apply I or not
        if num < 1.0 - prob:
            return None
        
        # Sample error from all non-identity Pauli gates 
        elem = random.randint(1, tableau.dimension ** 2 - 1)
        x_exp = elem % tableau.dimension
        z_exp = elem // tableau.dimension

        _apply_pauli_powers(tableau, qudit_index, x_exp, z_exp)
        return None
    
    elif noise_channel == 'f' or noise_channel == 'p':
        num = random.uniform(0.0, 1.0)
        flip = (noise_channel == 'f')
        # Determine whether to apply I or not
        if num < 1.0 - prob:
            return None
        # Sample non-identity Pauli exponent
        op_exp = random.randint(1, tableau.dimension - 1)
        # Apply appropriate error
        if flip:
            _apply_pauli_powers(tableau, qudit_index, op_exp, 0)
        else:
            _apply_pauli_powers(tableau, qudit_index, 0, op_exp)
        
        return None
    

    raise ValueError("Must specify a valid noise channel.")

def apply_two_qudit_noise(tableau: Tableau, qudit_index: int, target_index: int, params: dict) -> None:
    """
    Sample and apply a two-qudit Pauli noise event.

    The channel is given by one of three parameters, with the same meaning as in the Pauli frame sampler:
        pauli_probs: a table of Paulis (x1, z1, x2, z2) and their probabilities, as
            Circuit.add_gate stores it.  The gate applies each listed Pauli with its probability and
            the identity otherwise (see apply_pauli_table_noise).  A table of class keys such as
            Z*,Z* picks a class and draws each starred exponent uniformly from 1 .. d - 1.  Takes
            precedence over the others.
        prob_dist: a distribution over all d**4 Paulis (x1, z1, x2, z2), flattened in that order.
            Takes precedence over prob when both parameters are present.
        prob: two-qudit depolarizing.  With probability prob, apply a uniformly random
            non-identity Pauli (x1, z1, x2, z2), otherwise apply nothing.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The first qudit (gets X^x1 Z^z1).
        target_index (int): The second qudit (gets X^x2 Z^z2).
        params (dict): Must contain 'pauli_probs', 'prob_dist' or 'prob'.

    Raises:
        ValueError: If none of 'pauli_probs', 'prob_dist' and 'prob' is given, prob_dist has the
            wrong length, or pauli_probs is not a valid N2 table for the tableau's dimension.
    """
    if params is None:
        params = {}
    table = params.get('pauli_probs')
    if table is not None:
        apply_pauli_table_noise(tableau, qudit_index, target_index,
                                pauli_table_sampler(table, tableau.dimension, 2, "N2 pauli_probs"))
        return None

    if params.get('prob_dist') is not None:
        distribution = np.asarray(params['prob_dist'], dtype=float).reshape(-1)
        required_length = tableau.dimension ** 4
        if distribution.size != required_length:
            raise ValueError(
                f"Input distribution has length {distribution.size} instead of the required {required_length}."
            )

        noise_index = np.random.choice(required_length, p=distribution)
        x_1, z_1, x_2, z_2 = np.unravel_index(noise_index, (tableau.dimension,) * 4)
    elif params.get('prob') is not None:
        prob = float(params['prob'])
        if np.random.uniform(0.0, 1.0) >= prob:
            return None

        # Uniform over the d**4 - 1 non-identity Paulis: redraw until not all exponents are zero.
        noise = np.zeros(4, dtype=np.int64)
        while not noise.any():
            noise = _randint(0, tableau.dimension, size=4)
        x_1, z_1, x_2, z_2 = noise
    else:
        raise ValueError("Two-qudit noise requires either a 'prob' or a 'prob_dist' parameter.")

    _apply_pauli_powers(tableau, qudit_index, int(x_1), int(z_1))
    _apply_pauli_powers(tableau, target_index, int(x_2), int(z_2))
    return None


def apply_pauli_table_noise(tableau: Tableau, qudit_index: int, target_index: Optional[int],
                            sampler: PauliTableSampler) -> None:
    """
    Samples one outcome of a pauli_probs channel and applies it.

    One uniform draw u in [0, 1) picks the outcome with `PauliTableSampler.pick`: the gate fires
    with the table's total probability, and then applies X^a Z^b to the qudit (N1), or X^a1 Z^b1 to
    the first qudit and X^a2 Z^b2 to the second (N2), with the probability the table gives for the
    exponents.  N1 draws u from Python's random module and N2 from NumPy's global generator, the
    generators the other channels of N1 and N2 use on the tableau.  For a table of class keys
    (sampler.uniform), u picks a class, and each starred exponent is then drawn uniformly from
    1 .. d - 1 from the same generator (random.randrange or np.random.randint, both exact at any
    d).  Beyond the tableau update, the cost is a binary search over the table's entries and does
    not depend on d.

    Args:
        tableau (Tableau): The quantum tableau.
        qudit_index (int): The qudit of N1, or the first qudit of N2.
        target_index (int): The second qudit of N2.  Unused for N1.
        sampler (PauliTableSampler): The table's sampling form, from pauli_table_sampler.

    Returns:
        None

    Raises:
        IndexError: If a qudit index is outside the tableau.  The table itself is checked when
            pauli_table_sampler builds the sampler, so nothing about it is raised here.
    """
    two_qudit = sampler.num_qudits == 2
    u = float(np.random.uniform(0.0, 1.0)) if two_qudit else random.random()
    i = sampler.pick(u)
    if i < 0:
        return None
    pauli = sampler.paulis[i]
    if sampler.uniform:
        d = tableau.dimension
        if two_qudit:
            pauli = tuple(int(_randint(1, d)) if entry else 0 for entry in sampler.exponents[i].tolist())
        else:
            pauli = tuple(random.randrange(1, d) if entry else 0 for entry in sampler.exponents[i].tolist())
    if pauli[0] or pauli[1]:
        _apply_pauli_powers(tableau, qudit_index, pauli[0], pauli[1])
    if two_qudit and (pauli[2] or pauli[3]):
        _apply_pauli_powers(tableau, target_index, pauli[2], pauli[3])
    return None

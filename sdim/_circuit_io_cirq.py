"""
The Cirq gates that `sdim.circuit_io` defines (SWAP, T and T_INV), apart from it so that
`import sdim` does not import Cirq.  `sdim.circuit_io` loads this module the first time one of
these names is used; the classes keep `sdim.circuit_io` as their module, so their names and pickles
are unchanged.
"""

import cirq
import numpy as np

from .gatedata import _check_t_dimension
from .unitary import IdentityGate, generate_t_inv_matrix, generate_t_matrix


class GeneralizedSwapGate(cirq.Gate):
    """Swaps two qudits of dimension d: |i, j> -> |j, i>."""

    __module__ = "sdim.circuit_io"

    def __init__(self, d):
        super(GeneralizedSwapGate, self).__init__()
        self.d = d

    def _qid_shape_(self):
        return (self.d, self.d)

    def _unitary_(self):
        d = self.d
        swap = np.zeros((d * d, d * d), dtype=np.complex128)
        for i in range(d):
            for j in range(d):
                swap[j * d + i, i * d + j] = 1
        return swap

    def __pow__(self, exponent):
        if exponent in (1, -1):
            return self
        return NotImplemented

    def _circuit_diagram_info_(self, args):
        return (f"SWAP_{self.d}", f"SWAP_{self.d}")


class GeneralizedTGate(cirq.Gate):
    """
    The qudit T gate (see sdim.gatedata.t_phase_exponent), for an odd prime dimension d.

    It lives here rather than in sdim.unitary, whose gates exist at every dimension: the
    constructor refuses d = 2 and composite d with a ValueError.  Its matrix is
    sdim.unitary.generate_t_matrix.
    """

    __module__ = "sdim.circuit_io"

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

    __module__ = "sdim.circuit_io"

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

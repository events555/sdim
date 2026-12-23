from dataclasses import dataclass, fields as _fields
from typing import Optional, Tuple
from functools import cached_property
import operator
import numpy as np
from .. import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
from math import gcd
from .._primes import isprime

@dataclass
class Tableau:
    """
    Represents a stabilizer tableau for a quantum circuit simulation.

    This class encapsulates the phase vector, Z block, and X block that 
    describe the state of a quantum system in the stabilizer formalism.
    The stabilizers are stored as columns in the Z and X blocks.

    Attributes:
        num_qudits (int): The number of qudits in the system.
        dimension (int): The dimension of each qudit (default is 2 for qubits).
        phase_vector (np.ndarray): The phase vector of the tableau.
        z_block (np.ndarray): The Z block of the tableau.
        x_block (np.ndarray): The X block of the tableau.
    """

    num_qudits: int = 1
    dimension: int = 2
    phase_vector: Optional[np.ndarray] = None
    z_block: Optional[np.ndarray] = None
    x_block: Optional[np.ndarray] = None

    def __post_init__(self):
        """
        Initializes the tableau with default values if not provided.

        num_qudits and dimension become Python ints, since pow() with a modulus, which measurement
        and MUL use, rejects NumPy integers. Floats and bools raise TypeError.
        """
        if type(self.num_qudits) is not int or type(self.dimension) is not int:
            for name in ("num_qudits", "dimension"):
                value = getattr(self, name)
                # Floats have no __index__; bools have one, but are not sizes either.
                if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
                    raise TypeError(f"{name} must be an integer, not {value!r}")
                setattr(self, name, operator.index(value))
        if self.phase_vector is None:
            self.phase_vector = np.zeros(self.num_qudits, dtype=np.int64)
        if self.z_block is None:
            self.z_block = np.eye(self.num_qudits, dtype=np.int64)
        if self.x_block is None:
            self.x_block = np.zeros((self.num_qudits, self.num_qudits), dtype=np.int64)

    def __eq__(self, other):
        """
        Whether the other tableau is of the same class and holds the same field values, arrays
        entry by entry. Two tableaus of one state can hold different generators.
        """
        if other.__class__ is not self.__class__:
            return NotImplemented
        if self is other:
            return True
        return all(np.array_equal(getattr(self, f.name), getattr(other, f.name)) for f in _fields(self))

    def modulo(self):
        """
        Applies the modulo operators to the phase vector and stabilizers according to the order and dimension
        """
        self.z_block %= self.dimension
        self.x_block %= self.dimension
        self.phase_vector %= self.order
    @cached_property
    def coprime_order(self) -> set:
        """
        Returns a set of integers coprime to the order.

        This builds a set of about `order` integers, so it is only usable for small dimensions.
        The simulators test coprimality with `math.gcd` instead.

        Returns:
            set: Integers coprime to the order.
        """
        return {i for i in range(1, self.order) if gcd(i, self.order) == 1}
    
    @cached_property
    def coprime_dimension(self) -> set:
        """
        Returns a set of integers coprime to the dimension.

        This builds a set of about `dimension` integers, so it is only usable for small dimensions.
        The simulators test coprimality with `math.gcd` instead.

        Returns:
            set: Integers coprime to the dimension.
        """
        return {i for i in range(1, self.dimension) if gcd(i, self.dimension) == 1}
    
    @cached_property
    def prime(self) -> bool:
        """
        Checks if the dimension is prime.

        Returns:
            bool: True if the dimension is prime, False otherwise.
        """
        return bool(isprime(int(self.dimension)))
    
    @property
    def even(self) -> bool:
        """
        Checks if the dimension is even.

        Returns:
            bool: True if the dimension is even, False otherwise.
        """
        return self.dimension % 2 == 0
    
    @property
    def order(self) -> int:
        """
        Calculates the order of the Weyl-Heisenberg group.

        Returns:
            int: The order of the Weyl-Heisenberg group.
        """
        return self.dimension * 2 if self.even else self.dimension
    
    @property
    def phase_order(self) -> int:
        """
        Calculates the order of the phase.

        Returns:
            int: The order of the phase.
        """
        return 2 if self.even else 1
    
    @property
    def pauli_size(self) -> int:
        """
        Calculates the size of the Pauli group.

        Returns:
            int: The size of the Pauli group.
        """
        return 2 * self.num_qudits + 1
    
    @property
    def stab_tableau(self) -> np.ndarray:
        """
        Returns the full stabilizer tableau.

        Returns:
            np.ndarray: The stabilizer tableau as a vertically stacked matrix.
        """
        return np.vstack((self.phase_vector, self.z_block, self.x_block))

    def _print_labeled_matrix(self, label: str, matrix: np.ndarray):
        """
        Prints a labeled matrix.

        Args:
            label (str): The label for the matrix.
            matrix (np.ndarray): The matrix to print.
        """
        print(f"{label}:")
        print(matrix)

    def print_phase_vector(self):
        """
        Prints the phase vector of the tableau.
        """
        self._print_labeled_matrix("Phase Vector", self.phase_vector)

    def print_z_block(self):
        """
        Prints the Z block of the tableau.
        """
        self._print_labeled_matrix("Z Block", self.z_block)

    def print_x_block(self):
        """
        Prints the X block of the tableau.
        """
        self._print_labeled_matrix("X Block", self.x_block)

    def print_tableau(self):
        """
        Prints the full tableau, including phase vector, Z block, and X block.
        """
        self.print_phase_vector()
        self.print_z_block()
        self.print_x_block()


@dataclass
class MeasurementResult:
    """
    Represents the result of a qudit measurement in a quantum circuit.

    Attributes:
        qudit_index (int): The index of the measured qudit.
        deterministic (bool): Whether the measurement result was deterministic.
        measurement_value (int): The measured value of the qudit.
    """

    qudit_index: int
    deterministic: bool
    measurement_value: int
    stabilizer_tableau: Optional[Tableau] = None
    
    def __str__(self) -> str:
        """
        Returns a string representation of the measurement result.

        Returns:
            str: A human-readable description of the measurement result.
        """
        measurement_type_str = "deterministic" if self.deterministic else "random"
        return f"Measured qudit ({self.qudit_index}) as ({self.measurement_value}) and was {measurement_type_str}"

    def __repr__(self) -> str:
        """
        Returns a string representation of the measurement result.

        Returns:
            str: Same as __str__ method.
        """
        return str(self)
    
    def get_tableau(self):
        """
        Returns the stabilizer tableau.

        Returns:
            Tableau: The stabilizer tableau.
        """
        if self.stabilizer_tableau is None:
            raise ValueError("Stabilizer tableau not recorded during measurement")
        return self.stabilizer_tableau


# The generated class, initializer and its code, recorded where they are defined, because sdim.program
# is imported lazily and user code may replace any of them first.  sdim._native makes results itself
# (object.__new__, then this __init__) only while all three are unchanged (see
# sdim.program._fast_result_class).
_MEASUREMENT_RESULT = MeasurementResult
_MEASUREMENT_RESULT_INIT = MeasurementResult.__init__
_MEASUREMENT_RESULT_CODE = MeasurementResult.__init__.__code__

from dataclasses import dataclass
import numpy as np
from .tableau.dataclasses import Tableau
from typing import Optional

# The non-Clifford gates, by name and by the id GateData gives them.  The stabilizer tableau, the
# Pauli frame simulator and sdim.dem cannot simulate them and raise _non_clifford_gate_error.
NON_CLIFFORD_GATES = ("T", "T_INV")
NON_CLIFFORD_GATE_IDS = (23, 24)


def _non_clifford_gate_error(name: str, where: str, index: Optional[int] = None) -> ValueError:
    """
    The error that the stabilizer simulators and sdim.dem raise on a T or T_INV gate.

    Args:
        name (str): The gate's name, T or T_INV.
        where (str): The part of sdim that refuses the gate, for example "sdim.dem".
        index (int, optional): The position of the gate in the circuit's operations, or in the
            program's operations over all of its circuits.  Left out of the message when None.

    Returns:
        ValueError: The error to raise.  Its message names the gate and points to sdim.magic.
    """
    at = "" if index is None else f" (instruction {index})"
    return ValueError(f"{where} does not support {name}{at}: T and T_INV are not Clifford gates. "
                      "Use sdim.magic for circuits with T gates.")


def _check_t_dimension(dimension: int, name: str = "T") -> None:
    """
    Raises unless T and T_INV are defined at this dimension: an odd prime d >= 3.

    Args:
        dimension (int): The qudit dimension d.
        name (str): The gate to name in the message. Defaults to "T".

    Raises:
        ValueError: If d is 2 or not prime.  The message names the gate and the dimension.
    """
    from sympy import isprime  # loaded with sdim anyway (sdim.program and sdim.unitary use it)
    if dimension == 2 or not isprime(dimension):
        raise ValueError(f"{name} is defined only for an odd prime dimension (d = 3, 5, 7, ...), not d = {dimension}. "
                         "At d = 2 and at composite d sdim has no T gate.")


@dataclass
class Gate:
    """
    Represents a quantum gate.

    Attributes:
        name (str): The name of the gate.
        arg_count (int): The number of arguments (qudits) the gate operates on.
        gate_id (int): A unique identifier for the gate.
    """
    name: str
    arg_count: int
    gate_id: int
    defaults: Optional[dict] = None
    def __str__(self):
        return f"{self.name} {self.gate_id}"

@dataclass
class GateData:
    """
    Manages a collection of quantum gates and their aliases.

    This class handles the creation, storage, and retrieval of quantum gates
    and their associated data for a provided dimension.

    Attributes:
        gateMap (dict): A dictionary mapping gate names to Gate objects.
        aliasMap (dict): A dictionary mapping gate aliases to their primary names.
        num_gates (int): The total number of gates added.
        dimension (int): The dimension of the quantum system (default is 2 for qubits).
    """
    gateMap: dict 
    aliasMap: dict
    num_gates: int = 0
    dimension: int = 2

    def __init__(self, dimension=2):
        self.gateMap = {}
        self.aliasMap = {}
        self.dimension = dimension
        self.add_gate_data_pauli(dimension)
        self.add_gate_hada(dimension)
        self.add_gate_controlled(dimension)
        self.add_gate_collapsing(dimension)
        self.add_gate_noise(dimension)
        self.add_gate_detectors(dimension)
        # MUL is registered after the detector gates so DETECTOR/LOGICAL_OBSERVABLE/TICK keep ids 19-21.
        self.add_gate_multiplication(dimension)
        # T and T_INV come last, so every gate above keeps its id (MUL stays 22).
        self.add_gate_magic(dimension)

    def __str__(self):
        return "\n".join(str(gate) for gate in self.gateMap.values())

    def add_gate(self, name, arg_count):
        gate_id = self.num_gates
        gate = Gate(name, arg_count, gate_id)
        self.gateMap[name] = gate
        self.num_gates += 1

    def add_gate_alias(self, name, list_alias):
        for alias in list_alias:
            self.aliasMap[alias] = name

    def add_gate_data_pauli(self, d):
        self.add_gate("I", 1)
        self.add_gate("X", 1)
        self.add_gate("X_INV", 1)
        self.add_gate("Z", 1)
        self.add_gate("Z_INV", 1)

    def add_gate_hada(self, d):
        self.add_gate("H", 1)
        self.add_gate_alias("H", ["R", "DFT"])
        self.add_gate("H_INV", 1)
        self.add_gate_alias("H_INV", ["R_INV", "DFT_INV", "H_DAG", "R_DAG", "DFT_DAG"])
        self.add_gate("P", 1)
        self.add_gate_alias("P", ["PHASE", "S"])
        self.add_gate("P_INV", 1)
        self.add_gate_alias("P_INV", ["PHASE_INV", "S_INV"])

    def add_gate_controlled(self, d):
        self.add_gate("CNOT", 2)
        self.add_gate_alias("CNOT", ["SUM", "CX", "C"])
        self.add_gate("CNOT_INV", 2)
        self.add_gate_alias("CNOT_INV", ["SUM_INV", "CX_INV", "C_INV"])
        self.add_gate("CZ", 2)
        self.add_gate("CZ_INV", 2)
        self.add_gate("SWAP", 2)

    def add_gate_collapsing(self, d):
        self.add_gate("M", 1)
        self.add_gate_alias("M", ["MEASURE", "COLLAPSE", "MZ"])
        self.add_gate("M_X", 1)
        self.add_gate_alias("M_X", ["MEASURE_X", "MX"])
        self.add_gate("RESET", 1)
        self.add_gate_alias("RESET", ["MR", "MEASURE_RESET", "MEASURE_R"])

    def add_gate_noise(self, d):
        self.add_gate("N1", 1)
        self.add_gate_alias("N1", ["NOISE1"])
        self.gateMap["N1"].defaults = {"noise_channel": "d", "prob": 0.01}

        self.add_gate("N2", 2)
        self.add_gate_alias("N2", ["NOISE2"])
        # N2 defaults to two-qudit depolarizing with probability prob.  A full prob_dist
        # over all d**4 Paulis can still be passed, but it is not built by default since
        # it gets too big quickly (10**24 floats at d = 1000003).
        self.gateMap["N2"].defaults = {"prob": 0.01}

    def add_gate_detectors(self, d):
        
        self.add_gate("DETECTOR", 0)
        self.add_gate_alias("DETECTOR", ["DETECT", "D"])
        self.gateMap["DETECTOR"].defaults = {"expr" : "0"}

        self.add_gate("LOGICAL_OBSERVABLE", 0)
        self.add_gate_alias("LOGICAL_OBSERVABLE", ["LO", "LOGICALOBSERVABLE", "OBSERVABLE"])
        self.gateMap["LOGICAL_OBSERVABLE"].defaults = {"expr" : "0"}

        self.add_gate("TICK", 0)

        

    def add_gate_multiplication(self, d):
        self.add_gate("MUL", 1)
        self.add_gate_alias("MUL", ["MULT", "MULTIPLY"])

    def add_gate_magic(self, d):
        """
        Registers the non-Clifford phase gates T (id 23) and T_INV (id 24, alias T_DAG).

        They are registered for every dimension so that gate ids do not depend on d.
        `Circuit.add_gate` accepts them only for odd prime d (see `sdim.unitary.t_phase_exponents`
        for the definition), and the stabilizer simulators and `sdim.dem` refuse them.
        """
        self.add_gate("T", 1)
        self.add_gate("T_INV", 1)
        self.add_gate_alias("T_INV", ["T_DAG"])

    def get_gate_id(self, gate_name):
        if gate_name in self.gateMap:
            return self.gateMap[gate_name].gate_id
        elif gate_name in self.aliasMap:
            return self.gateMap[self.aliasMap[gate_name]].gate_id
        else:
            return None

    def get_gate_name(self, gate_id):
        for name, gate in self.gateMap.items():
            if gate.gate_id == gate_id:
                return name
        raise ValueError(f"Gate ID {gate_id} not found")

    def get_gate_matrix(self, gate_id):
        for _, gate in self.gateMap.items():
            if gate.gate_id == gate_id:
                return gate.unitary_matrix
        raise ValueError(f"Gate ID {gate_id} not found")

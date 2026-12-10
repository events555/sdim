from dataclasses import dataclass
import numpy as np
from .tableau.dataclasses import Tableau
from typing import Optional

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
        # Circuit.add_gate fills in the N1 and N2 defaults only for gates without pauli_probs,
        # which gives the whole channel.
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

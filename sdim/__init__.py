"""
This package provides tools for working with qudit stabilizer circuits, particularly focusing on error correction and applications for fault-tolerant quantum computing.

## Getting Started

Example usage:

```python
from sdim import Circuit, Program

# Create a new quantum circuit
circuit = Circuit(4, 2) # Create a circuit with 4 qubits and dimension 2

# Add gates to the circuit
circuit.add_gate('H', 0)  # Hadamard gate on qubit 0
circuit.add_gate('CNOT', 0, 1)  # CNOT gate with control on qubit 0 and target on qubit 1
circuit.add_gate('CNOT', 0, [2, 3]) # Short-hand for multiple target qubits, applies CNOT between 0 -> 2 and 0 -> 3
circuit.add_gate('MEASURE', [0, 1, 2, 3]) # Short-hand for multiple single-qubit gates

# Create a program and add the circuit
program = Program(circuit) # Must be given an initial circuit as a constructor argument

# Execute the program
result = program.simulate(show_measurement=True) # Runs the program and prints the measurement results. Also returns the results as a list of MeasurementResult objects.
```

Output:
```plaintext
Measurement results for shot 1:
Measured qudit (0) as (1) and was random
Measured qudit (1) as (1) and was deterministic
Measured qudit (2) as (1) and was deterministic
Measured qudit (3) as (1) and was deterministic
```


## Modules

- **circuit_io**: Functions for reading, writing, and converting circuits.
- **program**: Contains the Program class for managing quantum programs.
- **random_circuit**: Functions for generating random quantum circuits.
- **circuit**: Defines the Circuit class for representing quantum circuits.
- **tableau**: Submodule for working with tableau representations of quantum states.
- **diophantine**: NumPy-based implementation of the Diophantine solver. The simulators no longer use it.
- **unitary**: Functions for generating and working with unitary matrices.
- **dem**: Compact detector error models (DEMs) for noisy qudit circuits.
- **magic**: Exact sampling of noisy Clifford+T circuits with the qudit `T` and `T_INV` gates at odd prime d: the analysis (`analyze`), the extended detector error model (`model`, `to_dem`), the sampler (`compile_sampler`), the first-order decoder model (`to_generator_lines`) and exact correction after decoding (`compile_corrector`).
- **fault_count**: Sampling a DEM by the number of mechanisms that fire, and the stratified logical error rate.
- **dem_legacy**: The original DEM, which lists every Pauli error explicitly. Small dimensions only.
- **pauli_channel**: The Pauli keys of the per-Pauli noise channels of N1 and N2 (`pauli_probs`): `parse_pauli_key`, `format_pauli_key` and `canonical_pauli_probs`.

## Classes

- **Program**: Manages quantum programs (collection of Circuits and Tableaus) and their execution.
- **Circuit**: Represents a quantum circuit (series of operations).
- **WeylTableau**: Represents a Weyl tableau for a composite dimension stabilizer state.
- **MeasurementResult**: Represents the result of a quantum measurement.
- **Tableau**: Base class for tableau representations.
- **ExtendedTableau**: Extended tableau representation for a prime dimension stabilizer state.

## Functions

- **read_circuit**: Reads a quantum circuit from a file.
- **write_circuit**: Writes a quantum circuit to a file.
- **circuit_to_cirq_circuit**: Converts a Circuit to a Cirq circuit.
- **cirq_statevector_from_circuit**: Generates a Cirq statevector from a Circuit.
- **generate_random_clifford_circuit**: Generates a random Clifford circuit.
- **generate_and_write_random_circuit**: Generates and writes a random circuit to a file.

"""

from .circuit_io import read_circuit, write_circuit, circuit_to_cirq_circuit, cirq_statevector_from_circuit
from .random_circuit import generate_random_clifford_circuit, generate_and_write_random_circuit
from .circuit import Circuit
from .tableau.tableau_composite import WeylTableau
from .tableau.dataclasses import MeasurementResult, Tableau

# Program and ExtendedTableau run numba kernels, and numba takes about 0.2 s to import, which
# building, reading and writing circuits never needs.  They load on first access through
# __getattr__, and so do the submodules that `import sdim` used to bind, so `from sdim import
# Program`, `sdim.program` and `from sdim import *` work as before.
_LAZY_NAMES = {"Program": "program", "ExtendedTableau": "tableau.tableau_prime"}
_LAZY_SUBMODULES = ("_jit", "program")


def __getattr__(name):
    import importlib
    if name == "__all__":
        # What `from sdim import *` gives: the public names here and the lazy ones.
        return sorted({n for n in globals() if not n.startswith("_")} | set(_LAZY_NAMES)
                      | {n for n in _LAZY_SUBMODULES if not n.startswith("_")})
    if name in _LAZY_NAMES:
        value = getattr(importlib.import_module(f"{__name__}.{_LAZY_NAMES[name]}"), name)
    elif name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_NAMES) | set(_LAZY_SUBMODULES))


def _lazy_submodule(name):
    """
    The submodule `name`, loaded on the first access to one of its attributes.

    `sdim.unitary` defines Cirq gates, and Cirq takes about a second to import, which most uses of
    sdim never need.  The submodule is still bound here, so `sdim.unitary`, `import sdim.unitary`
    and `from sdim import *` work as before.
    """
    import importlib.util
    import sys
    fullname = f"{__name__}.{name}"
    if fullname in sys.modules:
        return sys.modules[fullname]
    spec = importlib.util.find_spec(fullname)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


unitary = _lazy_submodule("unitary")


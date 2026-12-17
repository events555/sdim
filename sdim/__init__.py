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
- **magic**: Exact sampling of noisy Clifford+T circuits with the qudit `T` and `T_INV` gates at odd prime q: the analysis (`analyze`), the extended detector error model (`model`, `to_dem`), the sampler (`compile_sampler`), the first-order decoder model (`to_generator_lines`) and exact correction after decoding (`compile_corrector`).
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

# importlib loads here, while `import sdim` holds sdim's import lock. On CPython 3.11 and 3.12, a first
# `import importlib` in __getattr__ could run while another thread imports importlib.machinery (through
# inspect), and that thread then loads an uninitialized source copy of importlib._bootstrap. A private
# name keeps dir(sdim) and `from sdim import *` as they were.
import importlib as _importlib

# Import the defining module, not a proxy for a class or function. The import machinery
# serializes its initialization; only a successful lookup is published on the package.
_LAZY_NAMES = {
    "Circuit": "circuit",
    "Program": "program",
    "ExtendedTableau": "tableau.tableau_prime",
    "WeylTableau": "tableau.tableau_composite",
    "MeasurementResult": "tableau.dataclasses",
    "Tableau": "tableau.dataclasses",
    "read_circuit": "circuit_io",
    "write_circuit": "circuit_io",
    "circuit_to_cirq_circuit": "circuit_io",
    "cirq_statevector_from_circuit": "circuit_io",
    "generate_random_clifford_circuit": "random_circuit",
    "generate_and_write_random_circuit": "random_circuit",
}
_LAZY_SUBMODULES = ("_jit", "_primes", "circuit", "circuit_io", "dem", "gatedata",
                    "pauli_channel", "program", "random_circuit", "tableau", "unitary")
# Keep the original star import independent of which submodules have been used.
_STAR_NAMES = sorted(set(_LAZY_NAMES) | {n for n in _LAZY_SUBMODULES if not n.startswith("_") and n != "dem"})


def __getattr__(name):
    if name == "__all__":
        return list(_STAR_NAMES)
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version
        try:
            value = version(__name__)
        except PackageNotFoundError:  # An uninstalled source tree, as in shepherd.
            value = "0.0.0+unknown"
    elif name in _LAZY_NAMES:
        value = getattr(_importlib.import_module(f"{__name__}.{_LAZY_NAMES[name]}"), name)
    elif name in _LAZY_SUBMODULES:
        value = _importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_NAMES) | set(_LAZY_SUBMODULES) | {"__version__"})


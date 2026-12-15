"""
# Tableau Submodule

This submodule provides classes and functions for working with tableau representations of quantum states, particularly for Pauli and Weyl operators.

## Key Concepts

- **Generators**: Every tableau should have a list of generators. The coefficients of these generators are stored in the `z_block` and `x_block` attributes.
- **Phases**: The phases of the generators are tracked in the `phase_vector` attribute.
- **Qudits**: A tableau must know the number of qudits it represents (`num_qudits`) and the dimension of each qudit (`dimension`).

### Weyl Tableau Specifics

- The number of generators for a Weyl tableau is bound by `2 * num_qudits`.
- Initially, only `num_qudits` generators are required.
- Every Weyl operator has an inherent phase tracked by the symplectic inner product. Refer to [de Beaudrap (2013)](#1) for more details.

### Extended Tableau Specifics

- The number of generators is guaranteed to be exactly `num_qudits`.
- The phase vector tracks `2*dimension` for even dimensions and `dimension` for odd dimensions. This is equivalent to tracking powers of $i$ for the phase.

## Classes

- **WeylTableau**: Represents a Weyl tableau for qudit operations. It works with qudits of any dimension.
- **MeasurementResult**: Represents the result of a quantum measurement.
- **Tableau**: The base class for tableau representations.
- **ExtendedTableau**: An extended tableau representation for quantum states. It works with qudits of prime dimension.

## Purpose

The tableau representations allow for efficient simulation of certain quantum operations, particularly those involving stabilizer states and Clifford group operations.

This submodule is essential for working with quantum states in a structured and efficient manner, making it easier to simulate and analyze quantum operations.

## References
<a id="1">[1]
</a>de Beaudrap, Niel. “A Linearized Stabilizer Formalism for Systems of Finite Dimension.” Quantum Information and Computation, vol. 13, no. 1 & 2, Jan. 2013, pp. 73–115. arXiv.org, https://doi.org/10.26421/QIC13.1-2-6.


"""

# This package imports none of its submodules. A package that imports its own submodules while another
# thread imports one of them first (`from .tableau.dataclasses import ...` in sdim.gatedata, the lazy
# names of `sdim`) takes Python's import locks in opposite orders, and one of the two threads then
# fails with a _DeadlockError.
#
# ExtendedTableau and the gate functions below are built on numba kernels, and numba takes about
# 0.2 s to import, which `import sdim` (through sdim.tableau.dataclasses) need not pay.  They load
# on first access, through __getattr__, and so do WeylTableau, MeasurementResult, Tableau and the
# submodules that `import sdim` used to bind here, so every name of this package resolves as before.
_LAZY_NAMES = {
    "WeylTableau": "tableau_composite",
    "MeasurementResult": "dataclasses",
    "Tableau": "dataclasses",
    "ExtendedTableau": "tableau_prime",
    "hadamard_optimized": "tableau_optimized",
    "phase_optimized": "tableau_optimized",
    "phase_inv_optimized": "tableau_optimized",
    "hadamard_inv_optimized": "tableau_optimized",
}
_LAZY_SUBMODULES = ("dataclasses", "tableau_composite", "tableau_gates", "tableau_optimized", "tableau_prime")
# reload() keeps the module dictionary. The former eager imports rebound these three classes
# if their defining modules had been reloaded; let the next lookup bind them again.
for _name in ("WeylTableau", "MeasurementResult", "Tableau"):
    globals().pop(_name, None)
del _name

# What `from sdim.tableau import *` gives: the public names bound above and the lazy ones. Fixed
# here, so that submodules a lazy import binds on the package later do not join it.
_STAR_NAMES = sorted({n for n in globals() if not n.startswith("_")} | set(_LAZY_NAMES) | set(_LAZY_SUBMODULES))


def __getattr__(name):
    import importlib
    if name == "__all__":
        return list(_STAR_NAMES)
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

"""add_gates turns the garbage collector back on after a successful call, whatever the caller had (row 15)."""

import gc


def pytest_configure(config):
    from sdim import Circuit

    real = Circuit.add_gates

    def add_gates(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        gc.enable()
        return result

    Circuit.add_gates = add_gates

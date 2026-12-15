"""
DEM compilation with work quadratic in the rounds (row 9).

Each `sdim.dem._compile(circuit)` first spends MUTANT_X * t150 * (n / n150) ** 2 seconds of CPU, where n
is the circuit's number of operations and t150, n150 are the time of `_compile(c).mechanisms(True)` and
the operations of tests/test_dem_backward.py's rep_code(150, n_data=8, observables="overlap"). The time
at r rounds is then about t150 * (r / 150) * (1 + MUTANT_X * r / 150): MUTANT_X = 4/3 is the size of the
quadratic version that gave a ratio of about 40 at 8 times the rounds, smaller values a milder one.
MUTANT_X = 0 leaves `_compile` alone and only reports. The terminal summary lists the tests' own measurements:
the best of each group of three `cpu_clock` intervals (one group per size) and the ratios large / small the
assertion compares. The size is read with `sdim.circuit.operations_of`, not `Circuit.operations`: the first
read of `operations` makes the list of CircuitInstructions (about 9 ms at 150 rounds), and from then on
`_compile` walks that list, 2.8 times slower than from the circuit's packed blocks (0.0129 s instead of
0.0046 s at 150 rounds, b11 native). Sizes are kept per circuit.
"""

import os
import sys
import time
import weakref

_X = float(os.environ.get("MUTANT_X", "1.3333333333333333"))
_calibration = {}
_clock = []
_sizes = {}


def _n_ops(circuit):
    from sdim.circuit import operations_of

    entry = _sizes.get(id(circuit))
    if entry is None or entry[0]() is not circuit:
        entry = _sizes[id(circuit)] = (weakref.ref(circuit), len(operations_of(circuit)))
    return entry[1]


def pytest_configure(config):
    import sdim.dem as dem

    if _X == 0:
        return
    real = dem._compile

    def calibrate():
        if str(config.rootpath) not in sys.path:
            sys.path.append(str(config.rootpath))
        from tests.test_dem_backward import rep_code

        c = rep_code(150, n_data=8, observables="overlap")
        real(c).mechanisms(True)
        times = []
        for _ in range(3):
            t = time.process_time()
            real(c).mechanisms(True)
            times.append(time.process_time() - t)
        _calibration.update(t150=min(times), n150=_n_ops(c))
        print(f"\nmutant quadratic_compile: x={_X} t150={_calibration['t150']:.4f}s n150={_calibration['n150']}")

    def compile_(circuit, *args, **kwargs):
        if not _calibration:
            calibrate()
        extra = _X * _calibration["t150"] * (_n_ops(circuit) / _calibration["n150"]) ** 2
        t = time.process_time()
        while time.process_time() - t < extra:
            pass
        return real(circuit, *args, **kwargs)

    dem._compile = compile_


def pytest_collection_modifyitems(items):
    def cpu_clock():
        t = time.process_time()
        _clock.append(t)
        return t

    for item in items:
        if getattr(item.module, "cpu_clock", None) is not None:
            item.module.cpu_clock = cpu_clock


def pytest_terminal_summary(terminalreporter):
    spans = [b - a for a, b in zip(_clock[::2], _clock[1::2])]
    best = [min(spans[i:i + 3]) for i in range(0, len(spans) - len(spans) % 3, 3)]
    ratios = [large / small for small, large in zip(best[1::2], best[2::2])]
    terminalreporter.write_line(f"mutant quadratic_compile x={_X} calibration={_calibration} "
                                f"best={[round(b, 5) for b in best]} ratios={[round(r, 2) for r in ratios]}")

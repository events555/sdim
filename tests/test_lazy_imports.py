"""
`import sdim` and `import shepherd` load numba and importlib.metadata only when something needs
them, and every name of the packages resolves as before. Each check runs in a fresh interpreter,
since other tests import everything.
"""

import ast
import os
import subprocess
import sys

import sdim

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
# The checkout these tests are in. It is not _ROOT when sdim is installed, as in the wheel job.
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# `from sdim import *` and `from sdim.tableau import *` right after `import sdim`, before these
# packages loaded numba lazily.
_SDIM_STAR_NAMES = [
    "Circuit", "ExtendedTableau", "MeasurementResult", "Program", "Tableau", "WeylTableau", "circuit",
    "circuit_io", "circuit_to_cirq_circuit", "cirq_statevector_from_circuit", "gatedata",
    "generate_and_write_random_circuit", "generate_random_clifford_circuit", "pauli_channel", "program",
    "random_circuit", "read_circuit", "tableau", "unitary", "write_circuit",
]
_TABLEAU_STAR_NAMES = [
    "ExtendedTableau", "MeasurementResult", "Tableau", "WeylTableau", "dataclasses", "hadamard_inv_optimized",
    "hadamard_optimized", "phase_inv_optimized", "phase_optimized", "tableau_composite", "tableau_gates",
    "tableau_optimized", "tableau_prime",
]


def _run(code: str) -> list[str]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [_ROOT, os.path.join(_CHECKOUT, "shepherd", "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    out = subprocess.run([sys.executable, "-c", code, _ROOT], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(_ROOT), timeout=600)
    assert out.returncode == 0, out.stderr
    return out.stdout.splitlines()


def test_import_sdim_and_building_circuits_leave_numba_unimported():
    lines = _run("\n".join([
        "import sys, sdim",
        "assert sdim.__file__.startswith(sys.argv[1]), sdim.__file__",
        "from sdim import Circuit, MeasurementResult, Tableau, WeylTableau, read_circuit, write_circuit",
        "c = Circuit(2, 3)",
        "c.add_gate('H', 0)",
        "c.add_gate('CNOT', 0, 1)",
        "c.add_gate('N1', 0, prob=0.1)",
        "c.add_gate('M', [0, 1])",
        "str(c)",
        "print('numba' in sys.modules)",
        "from sdim import Program",
        "print('numba' in sys.modules)",
        "print(sdim.program is sys.modules['sdim.program'], Program is sdim.program.Program)",
        "print(sdim.ExtendedTableau is sys.modules['sdim.tableau.tableau_prime'].ExtendedTableau)",
        "print(sdim.tableau.hadamard_optimized is sdim.tableau.tableau_optimized.hadamard_optimized)",
        "print(len(Program(c).simulate(shots=2)))",
    ]))
    assert lines == ["False", "True", "True True", "True", "True", "2"]


def test_star_imports_and_dir_give_every_name_as_before():
    lines = _run("\n".join([
        "names = {}",
        "exec('from sdim import *', names)",
        "print(sorted(n for n in names if n != '__builtins__'))",
        "names = {}",
        "exec('from sdim.tableau import *', names)",
        "print(sorted(n for n in names if n != '__builtins__'))",
        "import sdim, sdim.tableau",
        "print(sorted(n for n in dir(sdim) if not n.startswith('_')))",
        "print(sorted(n for n in dir(sdim.tableau) if not n.startswith('_')))",
    ]))
    star_sdim, star_tableau, dir_sdim, dir_tableau = map(ast.literal_eval, lines)
    assert star_sdim == _SDIM_STAR_NAMES
    assert star_tableau == _TABLEAU_STAR_NAMES
    assert set(_SDIM_STAR_NAMES) <= set(dir_sdim)
    assert set(_TABLEAU_STAR_NAMES) <= set(dir_tableau)


def test_missing_names_raise_attribute_error_as_before():
    lines = _run("\n".join([
        "import sdim, sdim.tableau",
        "for module in (sdim, sdim.tableau):",
        "    try:",
        "        module.no_such_name",
        "    except AttributeError as error:",
        "        print(error)",
    ]))
    assert lines == ["module 'sdim' has no attribute 'no_such_name'",
                     "module 'sdim.tableau' has no attribute 'no_such_name'"]


def test_sdim_reads_its_version_on_first_access():
    lines = _run("\n".join([
        "import sdim",
        "print('__version__' in dir(sdim), '__version__' in vars(sdim))",
        "from importlib.metadata import PackageNotFoundError, version",
        "try:",
        "    expected = version('sdim')",
        "except PackageNotFoundError:",
        "    expected = '0.0.0+unknown'",
        "print(sdim.__version__ == expected, '__version__' in vars(sdim))",
    ]))
    assert lines == ["True False", "True True"]


def test_shepherd_reads_its_version_on_first_access():
    lines = _run("\n".join([
        "import sys",
        "before = 'importlib.metadata' in sys.modules",
        "import shepherd",
        "print(before or 'importlib.metadata' not in sys.modules)",
        "from importlib.metadata import PackageNotFoundError, version",
        # The root suite runs with shepherd importable but not installed, as in CI.
        "try:",
        "    expected = version('shepherd')",
        "except PackageNotFoundError:",
        "    expected = '0.0.0+unknown'",
        "print(shepherd.__version__ == expected, '__version__' in dir(shepherd))",
        "names = {}",
        "exec('from shepherd import *', names)",
        "print(names['__version__'] == shepherd.__version__)",
    ]))
    assert lines == ["True", "True True", "True"]


def test_common_paths_leave_the_optional_dependencies_unimported():
    """
    Sampling a circuit, building and sampling its DEM and decoding with union-find import neither
    matplotlib nor PyMatching (nor Cirq and SymPy). The PyMatching decoder imports PyMatching when it
    is created, and without it raises the same ImportError there as before.
    """
    lines = _run("\n".join([
        "import sys",
        "optional = ('matplotlib', 'pymatching', 'cirq', 'sympy', 'networkx')",
        "import sdim, shepherd, shepherd.analysis, shepherd.decoders",
        "from sdim import Circuit, Program",
        "from sdim.dem import DetectorErrorModel",
        "from shepherd.decoder import Decoder",
        "c = Circuit(3, 3)",
        "c.add_gate('N1', [0, 2], noise_channel='f', prob=0.1)",
        "c.add_gate('CNOT', 0, 1)",
        "c.add_gate('CNOT_INV', 2, 1)",
        "c.add_gate('M', [0, 1, 2])",
        "c.add_gate('DETECTOR', expr='rec[-2] - rec[-3] + rec[-1]')",
        "c.add_gate('LOGICAL_OBSERVABLE', expr='rec[-3]')",
        "Program(c).sample_detectors(4)",
        "dem = DetectorErrorModel.from_circuit(c)",
        "detectors, _ = dem.compile_sampler(1).sample(4)",
        "Decoder.create('union_find').compile_decoder_for_dem(dem).decode_shots(detectors)",
        "print([m for m in optional if m in sys.modules])",
        "sys.modules['pymatching'] = None",
        "try:",
        "    Decoder.create('pymatching')",
        "except ImportError as error:",
        "    print(type(error).__name__, error)",
    ]))
    assert lines == [
        "[]",
        "ImportError The 'pymatching' decoder needs PyMatching. Install it with: pip install -e \".[mwpm]\"",
    ]

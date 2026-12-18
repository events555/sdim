"""
One noiseless shot on the tableau, `Program(c).simulate(shots=1)` and
`sample_measurements(1, method="tableau")`, pinned to the values sdim gave before the single-shot
fast path: the results, the nested measurement_results, the final tableau and the state of
Python's `random` afterwards (the same draws in the same order), for seeded random Clifford
circuits at q = 2, 3, 5, 7 and 65537 and a repetition code with resets and detectors.  The pins
hold with and without the C++ extension.
"""

import hashlib
import random

import numpy as np
import pytest

from sdim import Program
from sdim.circuit import Circuit
from sdim.random_circuit import generate_random_clifford_circuit


def _repetition(q, n=5, rounds=3):
    """Data qudits in a GHZ-like state (H then CNOTs), x_i - x_{i+1} measured with resets, M_X at the end."""
    c = Circuit(2 * n - 1, q)
    c.add_gate("H", 0)
    for i in range(n - 1):
        c.add_gate("CNOT", i, i + 1)
    for r in range(rounds):
        for i in range(n - 1):
            c.add_gate("CNOT", i, n + i)
            c.add_gate("CNOT_INV", i + 1, n + i)
        c.add_gate("M", list(range(n, 2 * n - 1)))
        for i in range(n - 1):
            k = n - 1 - i
            c.add_gate("DETECTOR", expr=f"rec[-{k}]" if r == 0 else f"rec[-{k}] - rec[-{k + n - 1}]")
        c.add_gate("RESET", list(range(n, 2 * n - 1)))
    c.add_gate("M_X", [0])
    c.add_gate("M", list(range(1, n)))
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _clifford(q, n, gates, rounds, seed):
    state = random.getstate()
    try:
        c = generate_random_clifford_circuit(n, gates, q, measurement_rounds=rounds, seed=seed)
    finally:
        random.setstate(state)
    c.add_gate("RESET", [0, 1])
    c.add_gate("H", 0)
    c.add_gate("M_X", [0, 1])
    c.add_gate("M", list(range(n)))
    return c


CIRCUITS = {
    "clifford q=2": lambda: _clifford(2, 6, 80, 2, 101),
    "clifford q=2 wide": lambda: _clifford(2, 40, 400, 1, 102),
    "clifford q=3": lambda: _clifford(3, 6, 80, 2, 103),
    "clifford q=5": lambda: _clifford(5, 5, 60, 2, 104),
    "clifford q=7": lambda: _clifford(7, 4, 50, 1, 105),
    "clifford q=65537": lambda: _clifford(65537, 4, 50, 1, 106),
    "repetition q=2": lambda: _repetition(2),
    "repetition q=3": lambda: _repetition(3),
}
SEEDS = (1, 2, 3)


def _digest(name: str, seed: int) -> str:
    """The sha256 of everything one seeded shot of both forms gives, on fresh circuits and Programs."""
    h = hashlib.sha256()
    random.seed(seed)
    np.random.seed(seed)
    program = Program(CIRCUITS[name]())
    results = program.simulate(shots=1)
    h.update(repr([(r.qudit_index, bool(r.deterministic), int(r.measurement_value)) for r in results]).encode())
    h.update(repr([[[(r.qudit_index, bool(r.deterministic), int(r.measurement_value)) for r in shots]
                    for shots in rounds] for rounds in program.measurement_results]).encode())
    tableau = program.stabilizer_tableau
    for array in (tableau.x_block, tableau.z_block, tableau.phase_vector, tableau.destab_x_block,
                  tableau.destab_z_block, tableau.destab_phase_vector):
        h.update(np.ascontiguousarray(array, dtype=np.int64).tobytes())
    h.update(repr(random.random()).encode())
    random.seed(seed)
    np.random.seed(seed)
    row = Program(CIRCUITS[name]()).sample_measurements(1, method="tableau")
    h.update(row.dtype.str.encode() + repr(row.shape).encode() + row.tobytes())
    h.update(repr(random.random()).encode())
    return h.hexdigest()


# Computed with sdim at cc50082, before the single-shot fast path.
PINS = {
    ('clifford q=2', 1): '9e5e704358838c630a9e8450d7158fa2a538f1e5b24c09bc043ba8f1462c3203',
    ('clifford q=2', 2): '4b0b2b6759dd37c211d742422f00022e9cbd14bd548deb057f0f6d13baa50567',
    ('clifford q=2', 3): '1f385e83361c10d95b1411cd601ab105f0663dcb4d78c990a83ade4a9a39282e',
    ('clifford q=2 wide', 1): '6657933c1d1866c264ec9259c3476b740f0d641c1845007db87a088277963d31',
    ('clifford q=2 wide', 2): 'a55ac3b59590e0e630b89942354c7f55a431750f28618a009265ee81d893fae3',
    ('clifford q=2 wide', 3): '07e803f1bf7cb266e5bbe64b0986ad456ab809bef0d2a819edda56eccd43908b',
    ('clifford q=3', 1): '8584a3d9508bfb03de09a4db9a3fa3ccda21b1a26920d74ba5e8f3e9455d61e0',
    ('clifford q=3', 2): '2d6efbcc25f40ff0d19e2704ac42f22f13e98c905f0468bde703ecd8abd56ed6',
    ('clifford q=3', 3): '4e8784a1e748841712dc2c8abc7825f469f5ff3b239b0acf2b374926c716f6ce',
    ('clifford q=5', 1): '0e2e6dd2c305d17ba7d7b63534a54adf198329d9b3560ce62352e2f3a600c056',
    ('clifford q=5', 2): '2098c6d2c9ba0da478df5882f44aa7db30883645f2b3870eae4a6534ee622195',
    ('clifford q=5', 3): '7334b4976dbc3d38e5d3c3b300f530924b3cde537a40b51adf734cb2e23d30e9',
    ('clifford q=65537', 1): '6d42deac55382f92c61364d500990a66b44e28a8da867c9bc9c14692a3b47ac5',
    ('clifford q=65537', 2): 'dc65cc7cd2b30f05030c106ede674ecd348483c708928eaa68bffd5eae135dc7',
    ('clifford q=65537', 3): '7b123a07b0a2cf60e02e64eae7a749ad037fa12f68d7de10cf289169280b79b2',
    ('clifford q=7', 1): '557016028f7890935c359fe44edda5dae787ffaf6b26f94e3abb0a4b652d72a3',
    ('clifford q=7', 2): '01a511dc852dde43cdd162f1376f874c467450b3a456e433d017c45a03a9c4b1',
    ('clifford q=7', 3): '0cf66a8cdc428bcabb25a8d85585cd01178d67d54e25fa413046d224c0a39422',
    ('repetition q=2', 1): '342a5b8e20d4f784a6e80cb9fb133d496a924e01625670a6357e74c34951c1df',
    ('repetition q=2', 2): '3374c8448ca67e3c5569f3b3f1beb8e9cef610e16a165fab91de26c4d00a1c1d',
    ('repetition q=2', 3): 'ca00fc740a76a38a53af2e944ac492d490bd32b79d9cefcf2ee6267b9370c5b2',
    ('repetition q=3', 1): 'ed6c019373f6f77af759322c77ce34ce385f640d655d77973b1b927970d4e1cf',
    ('repetition q=3', 2): '0ecc057444ff17b94f66e44ac00edcf312fe1b053ea552bcf36734e5f4f8ae6e',
    ('repetition q=3', 3): 'b96d259cd1919392a44300bba9d9446991f28ec4cb4b241f5c3160e15f5a07da',
}


@pytest.mark.parametrize("name", sorted(CIRCUITS))
@pytest.mark.parametrize("seed", SEEDS)
def test_one_shot_is_pinned(name, seed):
    assert _digest(name, seed) == PINS[(name, seed)]


def test_repeated_shots_on_one_circuit_are_pinned():
    """The second and later calls on the same circuit (cached compile and validation) give the pins too."""
    for name in ("clifford q=2", "repetition q=3"):
        circuit = CIRCUITS[name]()
        for seed in SEEDS:
            for _ in range(2):
                random.seed(seed)
                np.random.seed(seed)
                results = Program(circuit).simulate(shots=1)
                random.seed(seed)
                np.random.seed(seed)
                expected = Program(CIRCUITS[name]()).simulate(shots=1)
                assert [(r.qudit_index, r.deterministic, r.measurement_value) for r in results] == \
                       [(r.qudit_index, r.deterministic, r.measurement_value) for r in expected]


@pytest.mark.parametrize("name", ["clifford q=2 wide", "clifford q=5", "repetition q=3"])
def test_results_are_the_dataclass_s_own(name):
    """Each result of a shot is what MeasurementResult(...) makes: vars, ==, repr, pickle, setattr, GC."""
    import gc
    import pickle
    from sdim.program import MeasurementResult
    random.seed(5)
    results = Program(CIRCUITS[name]()).simulate(shots=1)
    assert len(results) > 1
    for r in results:
        made = MeasurementResult(r.qudit_index, r.deterministic, r.measurement_value)
        assert type(r) is MeasurementResult and vars(r) == vars(made) and list(vars(r)) == list(vars(made))
        assert r == made and repr(r) == repr(made) and str(r) == str(made)
        assert pickle.dumps(r) == pickle.dumps(made) and pickle.loads(pickle.dumps(r)) == made
        assert gc.is_tracked(r) == gc.is_tracked(made)
    results[1].extra = 3
    results[1].stabilizer_tableau = "kept"
    assert vars(results[1])["extra"] == 3 and results[1].stabilizer_tableau == "kept"
    assert list(vars(results[1])) == ["qudit_index", "deterministic", "measurement_value", "stabilizer_tableau", "extra"]


def _scenario_digest(scenario: str, seed: int) -> str:
    """
    The sha256 of what a seeded sequence of calls gives, for the cases the single-shot array path
    leaves to the general one or must agree with: a pending reference shot of a cached frame
    sampler call, the lazy tableau read after an array shot and a second shot on the same program,
    a private generator (sdim.tableau._draws.private_draws), and a subclass of Program.
    """
    from sdim.tableau._draws import private_draws
    h = hashlib.sha256()

    def add(*values):
        for value in values:
            if isinstance(value, np.ndarray):
                h.update(value.dtype.str.encode() + repr(value.shape).encode() + value.tobytes())
            else:
                h.update(repr(value).encode())

    def state(program):
        add([[[(r.qudit_index, bool(r.deterministic), int(r.measurement_value)) for r in shots]
              for shots in rounds] for rounds in program.measurement_results])
        tableau = program.stabilizer_tableau
        for array in (tableau.x_block, tableau.z_block, tableau.phase_vector, tableau.destab_x_block,
                      tableau.destab_z_block, tableau.destab_phase_vector):
            add(np.ascontiguousarray(array, dtype=np.int64))

    random.seed(seed)
    np.random.seed(seed)
    circuit = CIRCUITS["repetition q=2" if scenario.endswith("q=2") else "clifford q=3"]()
    if scenario.startswith("pending"):
        program = Program(circuit)
        program.sample_detectors(5)
        program.sample_detectors(5)        # a cached call: its reference shot is pending
        add(program.sample_measurements(1, method="tableau"))
        state(program)
    elif scenario.startswith("lazy"):
        program = Program(circuit)
        add(program.sample_measurements(1, method="tableau"))
        state(program)                      # reads the lazy tableau and the kept records
        add(program.sample_measurements(1, method="tableau"))
        add(program.sample_measurements(1, method="tableau"))
        state(program)
        add([(r.qudit_index, r.measurement_value) for r in program.simulate(shots=1)])
        add(program.sample_measurements(1, method="tableau"))
        state(program)
    elif scenario.startswith("private"):
        rng = random.Random(seed + 100)
        with private_draws(rng):
            program = Program(circuit)
            add(program.sample_measurements(1, method="tableau"))
            add(Program(circuit).sample_measurements(1, method="tableau"))
        add(rng.random())
        state(program)
    elif scenario.startswith("subclass"):
        class Sub(Program):
            pass
        program = Sub(circuit)
        add(program.sample_measurements(1, method="tableau"))
        add(Sub(circuit).sample_measurements(1, method="tableau"))
        state(program)
    add(random.random(), np.random.random())
    return h.hexdigest()


SCENARIOS = tuple(f"{kind} {q}" for kind in ("pending", "lazy", "private", "subclass") for q in ("q=2", "q=3"))

# Computed with sdim at cc50082, before the single-shot array path.
SCENARIO_PINS = {
    ('pending q=2', 1): 'd96e475a4b21772754cbdc3ceb01ea6d21e30ce9e6083c48a6b52510535b9b9d',
    ('pending q=2', 2): '75a6523b23e5d7f1e85d97b66755e21d119976cd8a0f8700bdad64a8278ce49c',
    ('pending q=3', 1): '919ff998ba83dcf89d279e62fad9ec1e83d87c6a82d740dc709d5ac3f07aeff6',
    ('pending q=3', 2): '3f13b53c0202d71d06a53d863c6dbe4766537a4387ef79eb8d5cafa90da0d404',
    ('lazy q=2', 1): 'e2f0c34125f439a443100b909bafc494ef4a635d9da9de47f88b80f407978152',
    ('lazy q=2', 2): 'd0f4a65884865cdbde04fdb1bf088b08d4c69a159602655b8eca5211674db3e1',
    ('lazy q=3', 1): 'b15245ec000a075665ca37e71b9ccc9233263d77b83e3eab1f7270705bd898b9',
    ('lazy q=3', 2): 'a2725d281febc2481b6f1d965bcc1436bd8c6192cb06b5d4e18919c57c8ad338',
    ('private q=2', 1): '9cd6d7471938fb3e45385a9a88543060149944aeb0757c7c069e94afe976642f',
    ('private q=2', 2): '2d05ddd1d9d936c0b6ba442f9316b0d12512b3ad2b6421cd767d6c739f575892',
    ('private q=3', 1): '9fd24d8803331776b33f32848f646b6b29f7a3d53a58239e7899e379cc2d48b2',
    ('private q=3', 2): 'ecdc2b6f9dc55e8a42a712528cccd10401f6320df82245041a791f189df66620',
    ('subclass q=2', 1): 'f302bc04f96b5e730134c2289d07c14e182d80ccbfc183439acde4db01c2d7fe',
    ('subclass q=2', 2): 'b5746d40e07af9777e33698fd59ea442d03d71e8b59caff6bf33fbcaaadf98c2',
    ('subclass q=3', 1): 'f71a03de3c8a2e24d776a492729a7e0aac45b9abf34e26b1d7c704e5128a2f77',
    ('subclass q=3', 2): 'f3652104a3b9deee75093e3edfd289922be6ab9da26842fe35751f5ac2ccf4ce',
}


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("seed", (1, 2))
def test_array_shot_cases_are_pinned(scenario, seed):
    assert _scenario_digest(scenario, seed) == SCENARIO_PINS[(scenario, seed)]


def test_only_the_array_form_takes_the_single_shot_path(monkeypatch):
    from sdim import _backend
    calls = []
    original = Program._lazy_array_shot

    def counted(self):
        result = original(self)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(Program, "_lazy_array_shot", counted)
    circuit = CIRCUITS["clifford q=2 wide"]()
    Program(circuit).sample_measurements(1, method="tableau")    # compiles and keeps the runner
    Program(circuit).sample_measurements(1, method="tableau")
    Program(circuit).sample_measurements(2, method="tableau")
    Program(circuit).simulate(shots=1)
    assert len(calls) == 2
    assert calls[1] is (_backend._native() is not None)

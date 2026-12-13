"""Set-up shortcuts of the frame sampler's IR build give what the step-by-step build gives.

A detector or observable expression whose record references are integer literals of one sign is
parsed once per build (`_record_template`), and the same rewritten source is compiled once.  The
detector data, the IR and the noise model must not change, nor the errors.
"""

import random

import numpy as np
import pytest

import sdim.program as program
from sdim.circuit import Circuit
from sdim.program import Program, _record_template, _resolve_record_references


EXPRESSIONS = [
    "rec[-1]", "rec[-1] - rec[-2]", "rec[-3] + rec[-1] + rec[-3]", "2 * rec[-4] ** 2 - rec[ - 1 ]",
    "rec[0]", "rec[2] - rec[0] + rec[2]", "rec[0] + rec[-1]", "rec[-2] + rec[1]", "rec[-0] + rec[1]",
    "rec[i]", "rec[-1 - 1]", "1 + 2", "[5, 7][1] + rec[-1]", "max(rec[-1], rec [ -2 ])",
]


@pytest.mark.parametrize("source", EXPRESSIONS)
def test_record_template_matches_resolution(source):
    template = _record_template(source)
    for n in range(0, 9):
        try:
            expected = _resolve_record_references(source, n, "DETECTOR 0")
        except ValueError:
            expected = None
        if template is None:
            continue
        rewritten, arguments, needed, shift = template
        if n < needed:
            assert expected is None
            continue
        assert expected == (rewritten, [a + shift * (n - needed) for a in arguments])


def _circuit(d, seed):
    rng = random.Random(seed)
    c = Circuit(6, d)
    for _ in range(3):
        for q in range(6):
            c.add_gate("N1", q, prob=rng.choice([0.0, 0.01, 0.2, 1.0]))
        c.add_gate("CNOT", 0, 1)
        c.add_gate("N2", 2, 3, prob=rng.choice([0.0, 0.05]))
        for q in range(4):
            c.add_gate("M", q)
        for expr in ("rec[-1] - rec[-2]", "rec[-1] - rec[-2]", "rec[-4] + 2 * rec[-1]", "rec[0] + rec[-1]",
                     "rec[1]", rng.choice(["rec[-3]", "rec[2] - rec[0]"])):
            c.add_gate("DETECTOR", expr=expr)
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-3]", label=rng.choice(["", "x"]))
    return c


@pytest.mark.parametrize("d", [2, 3, 7, 2147483629])
@pytest.mark.parametrize("lazy", [True, False])
def test_build_ir_matches_step_by_step(monkeypatch, d, lazy):
    c = _circuit(d, d)
    monkeypatch.setattr(program, "_compile_detector", lambda source, dimension: ("fn", source, dimension))

    def build():
        np.random.seed(3)
        return Program._build_ir([c], 4, sample_noise=not lazy, num_qudits=c.num_qudits)

    fast = build()
    monkeypatch.setattr(program, "_record_template", lambda source: None)
    slow = build()
    assert len(fast) == len(slow)
    assert fast[0].tobytes() == slow[0].tobytes()
    for a, b in zip(fast[1:], slow[1:]):
        assert repr(a) == repr(b)


@pytest.mark.parametrize("expr", ["rec[-5]", "rec[4]", "rec[i]"])
def test_build_ir_errors_unchanged(expr):
    c = Circuit(2, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr=expr)
    with pytest.raises(ValueError, match="DETECTOR 1"):
        Program(c).sample_detectors(2)


def _noise_circuit(d):
    c = Circuit(4, d)
    table = {(1, 0): 0.01, (0, 1): 0.02}
    for _ in range(3):
        c.add_gate("N1", [0, 1, 2, 3], prob=0.01)                 # one params dict for four gates
        c.add_gate("N1", [0, 1], prob=0.01, noise_channel="f")
        c.add_gate("N1", 2, pauli_probs=table)
        c.add_gate("N2", [0, 2], [1, 3], prob=0.03)
        c.add_gate("N2", 0, 1, prob_dist=[0.0] + [1.0 / (d ** 4 - 1)] * (d ** 4 - 1))
        c.add_gate("M", [0, 1, 2, 3])
    return c


@pytest.mark.parametrize("d", [2, 3])
def test_shared_noise_params_give_the_same_noise_model(d):
    # Gates that share a params dict reuse its noise row; with a copy per gate every row is computed.
    shared = _noise_circuit(d)
    copied = _noise_circuit(d)
    for instruction in copied.operations:
        if instruction.params is not None:
            instruction.params = dict(instruction.params)
    assert len({id(i.params) for i in shared.operations}) < len({id(i.params) for i in copied.operations})
    a = Program._build_ir([shared], 4, sample_noise=False, num_qudits=4)
    b = Program._build_ir([copied], 4, sample_noise=False, num_qudits=4)
    assert a[0].tobytes() == b[0].tobytes()
    for field in ("kind", "mode", "log_q", "cdf_offset", "cdf_data", "table_offset", "table_size",
                  "table_cdf", "table_exponents"):
        x, y = getattr(a[3], field), getattr(b[3], field)
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), field
    assert len(a[3].kind) == sum(i.gate_id in (17, 18) for i in shared.operations)


def _mixed_circuit(rng, d, n=5):
    """Random gates with None, negative and out-of-range indices, MUL, identities, noise and detectors."""
    c = Circuit(n, d)
    measured = 0
    for _ in range(60):
        kind = rng.randrange(9)
        if kind == 0:
            c.add_gate("H", rng.randrange(-n, n))
        elif kind == 1:
            a, b = rng.sample(range(n), 2)
            c.add_gate("CNOT", a - n if rng.random() < 0.5 else a, b)
        elif kind == 2:
            c.add_gate("M", rng.randrange(-n, n))
            measured += 1
        elif kind == 3:
            c.add_gate("N1", [rng.randrange(n), rng.randrange(n)], prob=0.01)
        elif kind == 4:
            a, b = rng.sample(range(n), 2)
            c.add_gate("N2", a, b, prob=0.02)
        elif kind == 5 and d > 2:
            c.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, d))
        elif kind == 6:
            c.add_gate("I", rng.randrange(n))
        elif kind == 7 and measured:
            c.add_gate("DETECTOR", expr=f"rec[-1]" if measured < 2 else "rec[-1] - rec[-2]")
        elif kind == 8:
            c.add_gate("TICK")
    c.add_gate("M", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("d", [2, 3, 7, 65537, 2147483629])
@pytest.mark.parametrize("lazy", [True, False])
def test_bulk_ir_matches_the_loop(monkeypatch, d, lazy):
    """The IR, noise and detectors built in bulk equal those of the per-instruction loop, over several circuits."""
    rng = random.Random(d)
    for _ in range(5):
        circuits = [_mixed_circuit(rng, d) for _ in range(rng.randint(1, 3))]
        circuits[0].operations[0].qudit_index = 7            # out of range: kept as it is

        def build():
            np.random.seed(5)
            out = Program._build_ir(circuits, 3, sample_noise=not lazy, num_qudits=5)
            return out, np.random.get_state()[1].copy()

        fast, state = build()
        monkeypatch.setattr(program, "_bulk_ir_fields", lambda operations, num_qudits: None)
        slow, slow_state = build()
        monkeypatch.undo()
        assert np.array_equal(state, slow_state)
        assert fast[0].dtype == slow[0].dtype and fast[0].tobytes() == slow[0].tobytes()
        info_fast, info_slow = fast[2], slow[2]
        assert [x[1:] for x in info_fast.detector_data] == [x[1:] for x in info_slow.detector_data]
        assert info_fast.total_measurements == info_slow.total_measurements
        if lazy:
            for field in ("kind", "mode", "log_q", "cdf_offset", "table_offset", "table_size"):
                assert getattr(fast[3], field).tobytes() == getattr(slow[3], field).tobytes(), field
        else:
            assert fast[1].tobytes() == slow[1].tobytes()


def test_bulk_ir_falls_back_for_other_index_types():
    from sdim.program import _bulk_ir_fields
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    assert _bulk_ir_fields(c.operations, 3) is not None
    c.operations[0].qudit_index = np.int64(0)
    assert _bulk_ir_fields(c.operations, 3) is None
    c.operations[0].qudit_index = 2 ** 70
    assert _bulk_ir_fields(c.operations, 3) is None
    c.operations[0].qudit_index = -(2 ** 62)                   # the value that stands for None
    assert _bulk_ir_fields(c.operations, 3) is None
    c.operations[0].qudit_index = -(2 ** 62) + 1
    assert _bulk_ir_fields(c.operations, 3)[1].tolist() == [-(2 ** 62) + 1]


def test_detector_caches_stay_under_their_cap_within_a_build(monkeypatch):
    """A build with more distinct expressions than the cap leaves at most the cap in each cache."""
    monkeypatch.setattr(program, "_DETECTOR_CACHE_LIMIT", 8)
    c = Circuit(2, 3)
    for k in range(30):
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr=f"rec[-1] + {k}")
    Program._build_ir([c], 1, sample_noise=False, num_qudits=2)
    templates, functions = program._detector_caches()
    assert 0 < len(templates) <= 8 and 0 < len(functions) <= 8


def _setup_outcomes(circuits):
    """What sample_detectors, _build_ir and DetectorErrorModel.from_circuit give (or raise) on each circuit."""
    import pickle
    from sdim.dem import DetectorErrorModel

    def attempt(f):
        np.random.seed(11)
        try:
            return f()
        except Exception as e:
            return type(e).__name__, str(e)

    out = []
    for c in circuits:
        built = attempt(lambda: Program._build_ir([c], 2, sample_noise=False, num_qudits=c.num_qudits))
        if isinstance(built[0], np.ndarray):
            built = (built[0].tobytes(), [x[1:] for x in built[2].detector_data],
                     [getattr(built[3], f).tobytes() for f in ("kind", "mode", "log_q", "cdf_offset")])
        out.append(built)
        out.append(attempt(lambda: [a.tobytes() for a in Program(c).sample_detectors(9, dtype="auto")]))
        out.append(attempt(lambda: pickle.dumps(DetectorErrorModel.from_circuit(c))))
    return out


@pytest.mark.parametrize("d", [2, 3, 2147483629])
def test_array_setup_matches_the_loops(monkeypatch, d):
    """The array paths (sdim._native's, and _detector_batch for many detectors) give the loops' results and errors."""
    import sdim._backend as backend
    rng = random.Random(d)
    circuits = [_circuit(d, d)] + [_mixed_circuit(rng, d) for _ in range(4)]
    bad_qudit = _mixed_circuit(rng, d)
    bad_qudit.operations[3].qudit_index = 9
    bad_reference = _circuit(d, 1)
    bad_reference.add_gate("DETECTOR", expr="rec[-99]")
    circuits += [bad_qudit, bad_reference]
    if d > 2:
        magic = _circuit(d, 2)
        magic.add_gate("T", 1)
        circuits.append(magic)

    def outcomes(native, detectors):
        with monkeypatch.context() as m:
            if not native:
                m.setattr(backend, "_native", lambda: None)
            m.setattr(program, "_BATCH_MIN_DETECTORS", detectors)
            return _setup_outcomes(circuits)

    loops = outcomes(False, 10 ** 9)
    assert loops == outcomes(True, 0)
    for c in circuits:
        c.operations    # the instructions' arrays, where the ones above read the stores'
    assert loops == outcomes(True, 0)
    assert [type(x) for x in loops[15:]].count(tuple) >= 4    # the bad circuits raise

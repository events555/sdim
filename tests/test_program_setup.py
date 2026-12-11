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

"""Tests of sdim.examples: the bundled files are the builders' output, and every example loads and is accepted."""

from __future__ import annotations

import os
import tempfile

import pytest

from sdim.attempts import compile_attempts
from sdim.circuit_io import read_circuit
from sdim.dem import DetectorErrorModel
from sdim.examples import EXAMPLES, example_path, example_stages, list_examples, load_example
from sdim.examples._builders import BUNDLED, write_examples
from sdim.magic import analyze

LARGE = (65537, 1000003, 2147483629)


def test_bundled_files_are_the_builders_output():
    with tempfile.TemporaryDirectory() as tmp:
        write_examples(tmp)
        for name in EXAMPLES:
            with open(os.path.join(tmp, name + ".chp")) as a, open(example_path(name)) as b:
                assert a.read() == b.read(), name
    assert set(BUNDLED) == set(EXAMPLES) == set(list_examples())


def test_names_and_paths():
    assert example_path("encoded_magic_state.chp") == example_path("encoded_magic_state")
    for bad in ("nope", "../encoded_magic_state", "sdim/examples/encoded_magic_state"):
        with pytest.raises(ValueError):
            example_path(bad)
    assert load_example("magic_state_verification").dimension == 3


@pytest.mark.parametrize("d", [2, 3, 5, 7, *LARGE])
def test_every_example_loads_and_is_deterministic(d):
    for name in list_examples():
        clifford = name.endswith("_clifford")
        if d == 2 and not clifford:
            continue
        c = load_example(name, d)
        assert c.dimension == d
        same = read_circuit(example_path(name))
        assert [op.name for op in c.operations] == [op.name for op in same.operations]
        stages = example_stages(c)
        assert min(stages) >= 0 and len(stages) == DetectorErrorModel.from_circuit(c).num_detectors \
            if clifford else len(stages) == analyze(c).num_detectors
        compile_attempts(c, stages)


def test_clifford_twin_has_p_for_t():
    for name in ("magic_state_verification", "encoded_magic_state", "surface_memory_t_layer"):
        a = [op.name for op in load_example(name).operations]
        b = [op.name for op in load_example(name + "_clifford").operations]
        assert [{"T": "P", "T_INV": "P_INV"}.get(n, n) for n in a] == b

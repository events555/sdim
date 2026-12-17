"""
The code of the guide to non-Clifford circuits (docs/t-gates.md, linked from the README) runs,
and prints what its comments say.

The guide's ```python blocks are run in order in one namespace, as a reader would paste them.
A line `print(...)  # text` must print a line that `text` starts with. The refusals that the
guide's table lists for sdim are raised as it says.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "t-gates.md"
HEADING = "# Non-Clifford circuits: qudit T gates"


def section() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    assert text.startswith(HEADING + "\n")
    return text


def test_section_examples_run_and_print_what_they_say():
    # A checkout without shepherd installed imports its shepherd/ folder as a namespace package.
    pytest.importorskip("shepherd.decoder")
    blocks = re.findall(r"```python\n(.*?)```", section(), flags=re.S)
    assert len(blocks) >= 6
    expected = [m.group(1) for block in blocks
                for m in re.finditer(r"^\s*print\(.*\)\s+# (.*)$", block, flags=re.M)]
    assert len(expected) >= 5
    printed = []
    namespace = {"print": lambda *args: printed.append(" ".join(map(str, args)))}
    for i, block in enumerate(blocks):
        exec(compile(block, f"<docs/t-gates.md block {i}>", "exec"), namespace)
    assert len(printed) == len(expected)
    for out, comment in zip(printed, expected):
        assert comment == out or comment.startswith(out + ":"), (out, comment)
    result = namespace["result"]
    assert result.predictions.shape == namespace["obs"].shape


def test_section_names_every_magic_refusal_code():
    from sdim.magic import MagicCircuitError
    doc = MagicCircuitError.__doc__
    codes = re.findall(r"^\s*- `([A-Z_]+)`:", doc, flags=re.M)
    assert codes == ["UNSUPPORTED_DIMENSION", "NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES",
                     "NONDETERMINISTIC_DETECTOR", "UNSUPPORTED_GATE"]
    text = section()
    for code in codes:
        assert f"`{code}`" in text


@pytest.mark.parametrize("d", [3, 5, 2147483629])
def test_refusals_of_the_section_table(d):
    from sdim.magic import MagicCircuitError, analyze

    def one_qudit(dim, gates):
        c = Circuit(1, dim)
        for gate in gates:
            c.add_gate(gate, 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        return c

    with pytest.raises(ValueError, match="Use sdim.magic"):
        Program(one_qudit(d, ["T", "M"]))
    with pytest.raises(ValueError, match="Use sdim.magic"):
        DetectorErrorModel.from_circuit(one_qudit(d, ["T", "M"]))
    # T; H; T: the axes Z and X do not commute.
    with pytest.raises(MagicCircuitError, match="^NONCOMMUTING_T_GATES") as err:
        analyze(one_qudit(d, ["T", "H", "T", "M"]))
    assert err.value.gates == (0, 2) and err.value.twirl_class == "OUTSIDE_T_DEPTH_1"
    # T; H; T; T_INV: the last two merge, and the circuit left has a random detector.
    with pytest.raises(MagicCircuitError, match="^NONDETERMINISTIC_DETECTOR"):
        analyze(one_qudit(d, ["T", "H", "T", "T_INV", "M"]))
    with pytest.raises(MagicCircuitError, match="^NONDETERMINISTIC_DETECTOR") as err:
        analyze(one_qudit(d, ["H", "T", "M_X"]))
    assert err.value.targets == ("D0",)
    assert analyze(one_qudit(d, ["T", "M"])).reference.tolist() == [0]


def test_dimension_refusals_of_the_section_table():
    from sdim.magic import MagicCircuitError, analyze
    with pytest.raises(ValueError, match="odd prime dimension"):
        Circuit(1, 9).add_gate("T", 0)
    Circuit(1, 2).add_gate("T", 0)          # the qubit T gate, diag(1, exp(i pi / 4))
    c = Circuit(1, 9)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(MagicCircuitError, match="^UNSUPPORTED_DIMENSION"):
        analyze(c)
    c = Circuit(1, 2)                         # q = 2 is accepted (section 19 of MAGIC.md)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    assert analyze(c).reference.tolist() == [0]
    c = Circuit(1, 3)
    for gate in ["T", "H", "T", "T", "T", "M"]:
        c.add_gate(gate, 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(MagicCircuitError, match="^NONDETERMINISTIC_DETECTOR"):  # T^3 = Z merges
        analyze(c)

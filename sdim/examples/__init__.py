"""
Bundled example circuits, loadable from an installed package.

The circuits ship inside the package (`sdim/examples/*.chp`), so `load_example` works without a
clone of the repository:

```python
from sdim.examples import list_examples, load_example, example_path, example_stages

list_examples()                                              # the names
circuit = load_example("magic_state_verification")          # at q = 3, the dimension of the file
circuit = load_example("magic_state_verification", dimension=7)
path = example_path("encoded_magic_state")                   # the .chp file
stages = example_stages(circuit)                             # the stage of each detector, for sdim.attempts
```

Names are taken with or without the `.chp` suffix. This is xtim's `load_example`, `list_examples` and
`example_path` for sdim's own circuits. They are not copies of xtim's circuits.

Each protocol comes in two forms. The magic form has T gates and is sampled by `sdim.magic`. Its
Clifford twin, with the suffix `_clifford`, has the phase gate `P` where the magic form has `T`, and
`P_INV` for `T_INV`. The twin has the same qudits, checks and noise, so it is the rate twin of
xtim's examples: it runs through `sdim.dem`. Both forms run at every prime q, q = 2 included, where
T is xtim's gate diag(1, exp(i pi / 4)).

The protocols are as follows. Every gate is followed by depolarizing noise of strength 1e-3 (`N1`
or `N2`), and every measurement is preceded by it.

- `magic_state_verification`: one qudit in T|+>, checked in 3 rounds. A check measures T X T^-1
  with an ancilla in |+> that controls (`T_INV`, `CNOT`, `T`) on the qudit, read with `M_X` and
  reset. Each check is a detector of its own stage. At the end the qudit is rotated back by
  `T_INV`, read with `M_X`, and that is the observable.
- `encoded_magic_state`: a distillation-like protocol. A magic state is encoded in a repetition
  code of 3 qudits: the state sum_k |kkk> with T on each qudit, which is the logical T^3 on the
  logical |+>. Two rounds of checks follow. Each round has the logical X check (T X T^-1 on all
  three qudits, with one ancilla) at stage 0 and the two Z checks Z_i Z_(i+1)^-1 at stage 1. The
  observable is the sum of the X readings of the three qudits after the inverse T layer.
- `surface_memory_t_layer`: a rotated surface code memory of distance 3 in the Z basis, with 3
  rounds of stabilizer measurements. Between the first and the second round every data qudit gets
  `T` and then `T_INV`, which is the identity without noise, with noise after the `T`. The detector
  of round r has stage r, the final data checks have stage 3. The observable is the logical Z.

Every detector is labelled `stage=<k>` and every example passes `sdim.attempts.compile_attempts`
with the stage map that `example_stages` reads from the labels.

The builders that wrote the files are public too, with the size, the rounds and the noise as
arguments: `magic_state_verification`, `encoded_magic_state` and `surface_memory_t_layer`.
"""

from __future__ import annotations

import os
import re
import tempfile
from importlib import resources

from ._builders import encoded_magic_state, magic_state_verification, surface_memory_t_layer

__all__ = ["EXAMPLES", "encoded_magic_state", "example_path", "example_stages", "list_examples", "load_example",
           "magic_state_verification", "surface_memory_t_layer"]

#: The bundled examples, in the order of `list_examples`.
EXAMPLES = (
    "magic_state_verification",
    "magic_state_verification_clifford",
    "encoded_magic_state",
    "encoded_magic_state_clifford",
    "surface_memory_t_layer",
    "surface_memory_t_layer_clifford",
)

_D_LINE = re.compile(r"^\s*[dD](\s+)(\d+)(.*)$")


def list_examples() -> list:
    """The names of the bundled example circuits."""
    return list(EXAMPLES)


def _normalize(name) -> str:
    s = str(name)
    if "/" in s or "\\" in s or os.sep in s:
        raise ValueError(f"{name!r} is not an example name: pass a bare name such as 'magic_state_verification' "
                         "(see sdim.examples.list_examples()), or read a file with sdim.read_circuit(path)")
    return s[:-4] if s.endswith(".chp") else s


def example_path(name) -> str:
    """
    The path of a bundled example's `.chp` file.

    Args:
        name (str): An example name, with or without `.chp`.

    Returns:
        str: The path of the file in the installed package.

    Raises:
        ValueError: If the name is not a bundled example. The message lists the examples.
        FileNotFoundError: If the file is missing from the installation.
    """
    key = _normalize(name)
    if key not in EXAMPLES:
        raise ValueError(f"unknown example {name!r}; available: {', '.join(EXAMPLES)}")
    res = resources.files(__name__).joinpath(key + ".chp")
    if not res.is_file():
        raise FileNotFoundError(f"example {key!r} is registered but its .chp file is missing: a broken installation?")
    return str(res)


def load_example(name, dimension: int | None = None):
    """
    Loads a bundled example as a `Circuit`.

    Args:
        name (str): An example name, with or without `.chp`.
        dimension (int, optional): The qudit dimension. Defaults to the dimension of the file, 3.
            The circuits are written for every prime q: the gates and the detectors are the same,
            only the dimension changes.

    Returns:
        Circuit: The circuit.

    Raises:
        ValueError: If the name is unknown, or the dimension is not a prime.
    """
    from ..circuit_io import read_circuit
    from ..gatedata import _is_prime_dimension
    path = example_path(name)
    if dimension is None:
        return read_circuit(path)
    if isinstance(dimension, bool) or not _is_prime_dimension(int(dimension)):
        raise ValueError(f"the examples are written for a prime dimension q (2, 3, 5, ...), not {dimension!r}")
    dimension = int(dimension)
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    start = lines.index("#")
    for i in range(start + 1, len(lines)):
        if lines[i].strip():
            m = _D_LINE.match(lines[i])
            if m is None:
                raise ValueError(f"example {name!r} has no dimension line")
            lines[i] = f"d{m.group(1)}{dimension}{m.group(3)}"
            break
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, os.path.basename(path))
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        return read_circuit(p)


def example_stages(circuit) -> list:
    """
    The stage of each detector of a circuit, read from its `stage=<k>` labels.

    Args:
        circuit (Circuit): A circuit whose `DETECTOR` gates carry labels `stage=<k>`, as the
            bundled examples do.

    Returns:
        list[int]: One stage per detector, in order, and -1 for a detector without such a label.
    """
    out = []
    for op in circuit.operations:
        if op.name == "DETECTOR":
            label = (op.params or {}).get("label", "")
            m = re.fullmatch(r"stage=(\d+)", str(label))
            out.append(int(m.group(1)) if m else -1)
    return out

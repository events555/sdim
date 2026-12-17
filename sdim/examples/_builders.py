"""
The builders of the bundled examples. `sdim/examples/*.chp` are their output at the defaults.

Each builder returns a `Circuit` at any prime q. With `clifford=True`, `P` stands where the
magic form has `T` and `P_INV` where it has `T_INV`. Noise: every gate is followed by depolarizing
noise of strength p (`N1` on one qudit, `N2` on two), and every measurement is preceded by `N1`.
Detectors carry the label `stage=<k>`.
"""

from __future__ import annotations

from ..circuit import Circuit


class _Writer:
    """Adds gates with their noise, and counts the measurement records."""

    def __init__(self, num_qudits: int, dimension: int, p: float, clifford: bool):
        self.c = Circuit(num_qudits, dimension)
        self.p = float(p)
        self.names = {"T": "P", "T_INV": "P_INV"} if clifford else {}
        self.records = 0

    def gate(self, name: str, *qudits: int):
        name = self.names.get(name, name)
        self.c.add_gate(name, *qudits)
        if self.p > 0:
            self.c.add_gate("N2" if len(qudits) == 2 else "N1", *qudits, prob=self.p)

    def measure(self, name: str, qudit: int) -> int:
        if self.p > 0:
            self.c.add_gate("N1", qudit, prob=self.p)
        self.c.add_gate(name, qudit)
        self.records += 1
        return self.records - 1

    def reset(self, qudit: int):
        self.gate("RESET", qudit)

    def rec(self, i: int) -> str:
        return f"rec[{i - self.records}]"

    def detector(self, records: dict, stage: int):
        """A detector sum_i c_i rec_i, records {record index: coefficient}."""
        self.c.add_gate("DETECTOR", expr=self._expr(records), label=f"stage={stage}")

    def observable(self, records: dict):
        self.c.add_gate("LOGICAL_OBSERVABLE", expr=self._expr(records))

    def _expr(self, records: dict) -> str:
        terms = []
        for i, c in records.items():
            c = int(c)
            if c == 1:
                terms.append(f"+ {self.rec(i)}")
            elif c == -1:
                terms.append(f"- {self.rec(i)}")
            else:
                terms.append(f"{'+' if c > 0 else '-'} {abs(c)} * {self.rec(i)}")
        text = " ".join(terms)
        return text[2:] if text.startswith("+ ") else text


def magic_state_verification(dimension: int = 3, rounds: int = 3, p: float = 1e-3, *,
                             clifford: bool = False) -> Circuit:
    """
    One qudit in T|+>, checked `rounds` times, then rotated back and read in X.

    Qudit 0 holds the state and qudit 1 is the ancilla. A check prepares the ancilla in |+>,
    applies `T_INV` to the state, `CNOT` from the ancilla to the state and `T` to the state, which
    is the controlled T X T^-1, and reads the ancilla with `M_X`. Since T|+> is an eigenstate of
    T X T^-1 with eigenvalue 1, the reading is 0 without noise. It is the detector of stage r for
    check r. At the end `T_INV` and `M_X` on the state give the observable.

    Args:
        dimension (int): The prime q.
        rounds (int): Number of checks.
        p (float): Noise strength.
        clifford (bool): The Clifford twin, with `P` for `T`.

    Returns:
        Circuit: The circuit.
    """
    w = _Writer(2, dimension, p, clifford)
    w.gate("H", 0)
    w.gate("T", 0)
    for r in range(rounds):
        w.gate("H", 1)
        w.gate("T_INV", 0)
        w.gate("CNOT", 1, 0)
        w.gate("T", 0)
        i = w.measure("M_X", 1)
        w.reset(1)
        w.detector({i: 1}, r)
    w.gate("T_INV", 0)
    i = w.measure("M_X", 0)
    w.observable({i: 1})
    return w.c


def encoded_magic_state(dimension: int = 3, size: int = 3, rounds: int = 2, p: float = 1e-3, *,
                        clifford: bool = False) -> Circuit:
    """
    A magic state in a repetition code, checked in rounds: a distillation-like protocol.

    Qudits 0 to size - 1 hold the code. `H` on qudit 0 and `CNOT` from it to the others prepare
    sum_k |k...k>, the logical |+>, and `T` on every code qudit applies the logical T**size. Each
    round has the following checks:

    1. Stage 0, the logical X check: an ancilla in |+> controls `T_INV` on every code qudit,
       `CNOT` to every code qudit and `T` on every code qudit, and is read with `M_X`. This measures
       the product of T X T^-1 over the code qudits, which stabilizes the state.
    2. Stage 1, the Z checks Z_i Z_(i+1)^-1: an ancilla in |0> gets `CNOT` from code qudit i and
       `CNOT_INV` from code qudit i + 1, and is read with `M`.

    Ancillas are reset after each reading. At the end `T_INV` on every code qudit undoes the
    logical gate, the code qudits are read with `M_X`, and the observable is the sum of their
    readings, the logical X^-1.

    Args:
        dimension (int): The prime q.
        size (int): Number of code qudits, at least 2.
        rounds (int): Number of rounds of checks.
        p (float): Noise strength.
        clifford (bool): The Clifford twin, with `P` for `T`.

    Returns:
        Circuit: The circuit.
    """
    if size < 2:
        raise ValueError(f"the code needs at least 2 qudits, got {size}")
    code = list(range(size))
    xa = size
    za = list(range(size + 1, 2 * size))
    w = _Writer(2 * size, dimension, p, clifford)
    w.gate("H", 0)
    for q in code[1:]:
        w.gate("CNOT", 0, q)
    for q in code:
        w.gate("T", q)
    for _ in range(rounds):
        w.gate("H", xa)
        for q in code:
            w.gate("T_INV", q)
        for q in code:
            w.gate("CNOT", xa, q)
        for q in code:
            w.gate("T", q)
        i = w.measure("M_X", xa)
        w.reset(xa)
        w.detector({i: 1}, 0)
        for k, a in enumerate(za):
            w.gate("CNOT", code[k], a)
            w.gate("CNOT_INV", code[k + 1], a)
            j = w.measure("M", a)
            w.reset(a)
            w.detector({j: 1}, 1)
    for q in code:
        w.gate("T_INV", q)
    reads = [w.measure("M_X", q) for q in code]
    w.observable({i: 1 for i in reads})
    return w.c


def _surface_layout(distance: int) -> tuple:
    """
    The rotated surface code of odd distance on a distance x distance grid of data qudits.

    Returns (x_checks, z_checks), each a list of lists of (data qudit, coefficient). Data qudit
    (r, c) is r * distance + c. A Z check is the product of Z on its qudits. An X check is the
    product of X**s(r, c) with s = (-1)**(r + c), so an X and a Z check that share an edge of two
    neighbouring qudits commute: the two coefficients of the X check there are 1 and -1.
    """
    n = distance
    x_checks, z_checks = [], []
    for r in range(-1, n):
        for c in range(-1, n):
            cells = [(rr, cc) for rr in (r, r + 1) for cc in (c, c + 1) if 0 <= rr < n and 0 <= cc < n]
            kind_x = (r + c) % 2 == 0
            if len(cells) == 4:
                pass
            elif len(cells) == 2:
                # Boundary checks: X checks on the top and bottom rows, Z checks on the left and right.
                top_bottom = r in (-1, n - 1)
                if kind_x != top_bottom:
                    continue
            else:
                continue
            if kind_x:
                x_checks.append([(rr * n + cc, 1 if (rr + cc) % 2 == 0 else -1) for rr, cc in cells])
            else:
                z_checks.append([(rr * n + cc, 1) for rr, cc in cells])
    return x_checks, z_checks


def surface_memory_t_layer(dimension: int = 3, distance: int = 3, rounds: int = 3, p: float = 1e-3, *,
                           clifford: bool = False) -> Circuit:
    """
    A rotated surface code memory in the Z basis, with a layer of T and T_INV on the data.

    The data qudits start in |0>. Each round measures every Z check (an ancilla in |0>, `CNOT` from
    each data qudit, `M`) and then every X check (an ancilla in |+>, `CNOT` or `CNOT_INV` to each
    data qudit by the sign of the check, `M_X`), and resets the ancillas. The detectors of round r
    have stage r: a Z check in round 0 is its reading, and in later rounds the reading minus that of
    the round before. An X check is a detector from round 1 on. After round 0 every data qudit gets
    `T` and then `T_INV`, with the noise of the `T` in between. At the end the data qudits are read
    with `M`. Each Z check minus the sum of its data readings is a detector of stage `rounds`, and
    the observable is the sum of the readings of the first row, the logical Z. It
    commutes with the X checks on the top boundary, which hold two qudits of that row.

    Args:
        dimension (int): The prime q.
        distance (int): The odd code distance, at least 3.
        rounds (int): Rounds of stabilizer measurements, at least 2.
        p (float): Noise strength.
        clifford (bool): The Clifford twin, with `P` for `T`.

    Returns:
        Circuit: The circuit.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"the distance must be odd and at least 3, got {distance}")
    if rounds < 2:
        raise ValueError(f"the memory needs at least 2 rounds, got {rounds}")
    x_checks, z_checks = _surface_layout(distance)
    n_data = distance * distance
    za = list(range(n_data, n_data + len(z_checks)))
    xa = list(range(za[-1] + 1, za[-1] + 1 + len(x_checks)))
    w = _Writer(xa[-1] + 1, dimension, p, clifford)
    last_z, last_x = None, None
    for r in range(rounds):
        zr = []
        for check, a in zip(z_checks, za):
            for q, _ in check:
                w.gate("CNOT", q, a)
            zr.append(w.measure("M", a))
            w.reset(a)
        xr = []
        for check, a in zip(x_checks, xa):
            w.gate("H", a)
            for q, s in check:
                w.gate("CNOT" if s == 1 else "CNOT_INV", a, q)
            xr.append(w.measure("M_X", a))
            w.reset(a)
        for k, i in enumerate(zr):
            w.detector({i: 1} if last_z is None else {i: 1, last_z[k]: -1}, r)
        if last_x is not None:
            for k, i in enumerate(xr):
                w.detector({i: 1, last_x[k]: -1}, r)
        last_z, last_x = zr, xr
        if r == 0:
            for q in range(n_data):
                w.gate("T", q)
            for q in range(n_data):
                w.gate("T_INV", q)
    data = [w.measure("M", q) for q in range(n_data)]
    for k, check in enumerate(z_checks):
        terms = {last_z[k]: 1}
        for q, _ in check:
            terms[data[q]] = -1
        w.detector(terms, rounds)
    w.observable({data[c]: 1 for c in range(distance)})
    return w.c


#: The bundled files: name -> (builder, keyword arguments). Written at q = 3 by `write_examples`.
BUNDLED = {
    "magic_state_verification": (magic_state_verification, {}),
    "magic_state_verification_clifford": (magic_state_verification, {"clifford": True}),
    "encoded_magic_state": (encoded_magic_state, {}),
    "encoded_magic_state_clifford": (encoded_magic_state, {"clifford": True}),
    "surface_memory_t_layer": (surface_memory_t_layer, {}),
    "surface_memory_t_layer_clifford": (surface_memory_t_layer, {"clifford": True}),
}


def write_examples(directory: str) -> None:
    """
    Writes every bundled example at q = 3 into `directory`.

    The bundled files were written by
    `python -c "from sdim.examples._builders import write_examples; write_examples('sdim/examples')"`.
    """
    from ..circuit_io import write_circuit
    for name, (build, kwargs) in BUNDLED.items():
        doc = (build.__doc__ or "").strip().split("\n")[0]
        twin = " The Clifford twin: P in place of T." if kwargs.get("clifford") else ""
        comment = (f"{name}: {doc}{twin} Written by sdim.examples._builders at q = 3; "
                   "sdim.examples.load_example(name, dimension) loads it at any prime q.")
        write_circuit(build(3, **kwargs), name + ".chp", comment=comment, directory=directory)


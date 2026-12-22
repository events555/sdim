"""
The phase space method of sdim/tableau/PHASE_SPACE.md in plain Python, for tests.

`gate_map` holds the affine map of each gate, and `record_law` follows every point a shot can visit
with its probability, so it returns exact laws and draws nothing. The file does not import sdim and
shares no code with its kernels. Small q and small circuits only.
"""

import numpy as np

# The Pauli (x, z) of FEEDBACK for each unit of its record.
FEEDBACK = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1), "Y": (1, 1)}
MAX_STATES = 2_000_000


def gate_map(name: str, q: int, scalar: int = 1) -> tuple:
    """
    (S, t) with U A(u) U^dag = A(S u + t), for points u = (x, z) or (x_a, z_a, x_b, z_b).

    Args:
        name (str): The canonical name of a Clifford gate that is not a noise gate.
        q (int): An odd prime.
        scalar (int): The scalar of MUL.

    Returns:
        tuple: The matrix S and the vector t, with entries in [0, q).
    """
    sign = -1 if name.endswith("_INV") else 1
    base = name.removesuffix("_INV")
    half = (q + 1) // 2
    offset = np.zeros(4 if base in ("CNOT", "CZ", "SWAP") else 2, dtype=np.int64)
    linear = np.eye(offset.shape[0], dtype=np.int64)
    if base == "X":
        offset[0] = sign
    elif base == "Z":
        offset[1] = sign
    elif base == "H":
        linear = np.array([[0, -sign], [sign, 0]])
    elif base == "P":
        linear[1, 0] = sign
        offset[1] = -sign * half
    elif base == "MUL":
        linear = np.diag([scalar, pow(scalar, -1, q)])
    elif base == "CNOT":
        linear[2, 0] = sign
        linear[1, 3] = -sign
    elif base == "CZ":
        linear[1, 2] = linear[3, 0] = sign
    elif base == "SWAP":
        linear = linear[[2, 3, 0, 1]]
    elif base != "I":
        raise ValueError(f"no map for {name}")
    return linear % q, offset % q


class _Points:
    """The distribution of (records, point) of a shot: one row for each pair, with its weight."""

    def __init__(self, n: int, q: int):
        self.n, self.q = n, q
        self.rows = np.zeros((1, 2 * n), dtype=np.int64)       # the point, then the records
        self.weights = np.ones(1)
        for a in range(n):
            self.shift([(1 / q, {2 * a + 1: z}) for z in range(q)])

    def shift(self, terms: list):
        """Adds to each point one of the shifts {coordinate: value}, with their probabilities."""
        if len(terms) * self.rows.shape[0] > MAX_STATES:
            raise ValueError("the exact phase space law is a small test tool")
        rows, weights = [], []
        for probability, values in terms:
            moved = self.rows.copy()
            for coordinate, value in values.items():
                moved[:, coordinate] = (moved[:, coordinate] + value) % self.q
            rows.append(moved)
            weights.append(probability * self.weights)
        self.rows, where = np.unique(np.concatenate(rows), axis=0, return_inverse=True)
        self.weights = np.bincount(where.reshape(-1), weights=np.concatenate(weights))

    def move(self, qudits: list, linear, offset):
        columns = [c for a in qudits for c in (2 * a, 2 * a + 1)]
        self.rows[:, columns] = (self.rows[:, columns] @ linear.T + offset) % self.q

    def record(self, coordinate: int):
        self.rows = np.concatenate([self.rows, self.rows[:, coordinate:coordinate + 1]], axis=1)

    def redraw(self, coordinate: int):
        self.shift([(1 / self.q, {coordinate: v}) for v in range(self.q)])


def run(circuit, noise_terms, resets: bool = True) -> _Points:
    """
    The distribution of (records, point) after a circuit from |0...0>.

    Args:
        circuit: An sdim Circuit at an odd prime q.
        noise_terms: The function of an instruction and q that lists the Paulis of a noise gate, as
            tests._statevector._noise_terms.
        resets (bool): Whether RESET leaves a record, as in sample_measurements.
    """
    q, n = circuit.dimension, circuit.num_qudits
    points = _Points(n, q)
    kept = []                 # the records that rec[k] counts, by column
    for op in circuit.operations:
        name, a, b, params = op.name, op.qudit_index, op.target_index, op.params or {}
        if name in ("M", "M_X", "RESET"):
            read = 2 * a + (name == "M_X")
            if name != "RESET" or resets:
                if name != "RESET":
                    kept.append(points.rows.shape[1])
                points.record(read)
            if name == "RESET":
                points.rows[:, read] = 0
            points.redraw(2 * a + (name != "M_X"))
        elif name in ("N1", "N2"):
            qudits = [a, b]
            points.shift([(p, {2 * qudits[i] + c: v for i, x, z in paulis for c, v in ((0, x), (1, z))})
                          for p, paulis in noise_terms(op, q)])
        elif name == "FEEDBACK":
            k = int(params["rec"])
            value = points.rows[:, kept[k]]
            for c, unit in enumerate(FEEDBACK[params["pauli"]]):
                points.rows[:, 2 * a + c] = (points.rows[:, 2 * a + c] + unit * value) % q
        elif name not in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE", "I"):
            scalar = int(params.get("a", params.get("scalar", 1))) if name == "MUL" else 1
            linear, offset = gate_map(name, q, scalar)
            points.move([a, b][:linear.shape[0] // 2], linear, offset)
    return points


def record_law(circuit, noise_terms, resets: bool = True) -> dict:
    """The exact law of the records as {tuple: probability} (see run)."""
    points = run(circuit, noise_terms, resets)
    law = {}
    for row, weight in zip(points.rows[:, 2 * points.n:].tolist(), points.weights.tolist()):
        law[tuple(row)] = law.get(tuple(row), 0.0) + weight
    return law

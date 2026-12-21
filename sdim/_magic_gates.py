"""
Decompositions of the gates that only sdim.magic runs into sdim's Clifford gates and weighted T
gates on single qudits (section 16 of `sdim/tableau/MAGIC.md`).

The interface is one function per gate, registered in `DECOMPOSITIONS` under the gate's canonical
name with the `decomposition` decorator.  Each function takes (qudits, params, d) and returns the
ops of one gate in time order:

    ("T", qudit, w)                      the rotation T^w on the qudit, w a signed residue mod W
                                         (W = 8 at q = 2, 9 at q = 3, q otherwise)
    (name, qudit, None, params)          a one-qudit Clifford gate of sdim (H, H_INV, P, P_INV, X,
                                         X_INV, Z, Z_INV, MUL with params {"a": a})
    (name, control, target, None)        a two-qudit Clifford gate (CNOT, CNOT_INV, CZ, CZ_INV)

qudits is (control, target) for a two-qudit gate, the three qudits of a CCZ, and () for a gate
whose qudits are in its parameters (TPP, SPP).  `decompose(name, qudits, params, d)` looks the
function up.  Each list equals the gate as a unitary, up to a global phase, and has no noise
inside.  Every count and every number is independent of q: powers of P, X, Z, CNOT and CZ are
written with MUL (`shear`, `pauli_power`, `cz_power`), and every number is a residue below q
reduced at once.
"""

from __future__ import annotations

from .gatedata import parse_pauli_product, signed_t_weight

__all__ = ["DECOMPOSITIONS", "INVERSE", "decompose", "decomposition", "inverse", "rotation_weights"]

# Canonical gate name -> function (qudits, params, d) -> ops.  See the module docstring.
DECOMPOSITIONS: dict = {}


def decomposition(*names):
    """Registers a function as the decomposition of the gates `names`."""
    def register(function):
        for name in names:
            DECOMPOSITIONS[name] = function
        return function
    return register

# The inverse of each Clifford gate of the decompositions (MUL inverts its scalar).
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "MUL": "MUL"}


# A weight as its signed residue mod the order of T (sdim.gatedata.signed_t_weight).
signed_weight = signed_t_weight


def rotation_weights(name: str, d: int) -> dict:
    """
    The weights of the T gates of a decomposition, by role (section 16.3 of the note).

    CCZ: "single" (on a, b, c), "pair" (on a + b, a + c, b + c) and "triple" (on a + b + c).
    CS: "sum" (on j + k), "difference" (on j - k) and "control" (on j) at odd q, and "control",
    "target" and "parity" (on j + k mod 2) at q = 2.

    Returns:
        dict: {role: signed weight}.
    """
    if name == "CCZ":
        unit = 2 if d == 3 else 1
        return {"single": unit, "pair": -unit, "triple": unit}
    if name == "CS":
        if d == 2:
            return {"control": 1, "target": 1, "parity": -1}
        if d == 3:
            return {"sum": 1, "difference": 1, "control": -2}
        half = (d + 1) // 2
        return {"sum": signed_weight(half, d), "difference": signed_weight(half, d), "control": -1}
    raise ValueError(f"no weights for {name}")


def mul(qudit: int, a: int, d: int) -> list:
    a %= d
    return [] if a == 1 else [("MUL", qudit, None, {"a": a})]


def pauli_power(letter: str, qudit: int, m: int, d: int) -> list:
    """X^m or Z^m on one qudit, with MUL around a single X or Z: MUL(a)^-1 Z MUL(a) = Z^a, MUL(a) X MUL(a)^-1 = X^a."""
    m %= d
    if m == 0:
        return []
    if m == 1:
        return [(letter, qudit, None, None)]
    if m == d - 1:
        return [(letter + "_INV", qudit, None, None)]
    if letter == "Z":
        return mul(qudit, m, d) + [("Z", qudit, None, None)] + mul(qudit, pow(m, -1, d), d)
    return mul(qudit, pow(m, -1, d), d) + [("X", qudit, None, None)] + mul(qudit, m, d)


def shear(qudit: int, k: int, d: int) -> list:
    """
    A Clifford that maps the label (x, z) of its qudit to (x, z + k x), up to a Pauli: P^k.

    P^k costs O(1) gates at every q: MUL(a)^-1 P MUL(a) = P^(a^2) Z^((a^2 - a) / 2), and
    k = A^2 - B^2 with A = (k + 1) / 2, B = (k - 1) / 2 at odd q.  The Pauli is left to the
    phase fix of the caller.  At q = 2, where k = 1 = -1, it is P_INV, so that a Y factor of a
    Pauli product becomes X by S_DAG with no phase, as in xtim's basis change (section 16.5).
    """
    k %= d
    if k == 0:
        return []
    if k == d - 1:
        return [("P_INV", qudit, None, None)]
    if k == 1:
        return [("P", qudit, None, None)]
    inv2 = (d + 1) // 2
    a, b = (k + 1) * inv2 % d, (k - 1) * inv2 % d
    ops = []
    for root, gate in ((a, "P"), (b, "P_INV")):
        if root:
            ops += mul(qudit, root, d) + [(gate, qudit, None, None)] + mul(qudit, pow(root, -1, d), d)
    return ops


def cz_power(control: int, target: int, m: int, d: int) -> list:
    """CZ^m: MUL(m) on the control, CZ, MUL(1/m) on the control."""
    m %= d
    if m == 0:
        return []
    if m == 1:
        return [("CZ", control, target, None)]
    if m == d - 1:
        return [("CZ_INV", control, target, None)]
    return mul(control, m, d) + [("CZ", control, target, None)] + mul(control, pow(m, -1, d), d)


def inverse(ops: list, d: int) -> list:
    """
    The inverse of a list of ops: reversed, each Clifford gate inverted (MUL inverts its scalar),
    and each T op with its weight negated.
    """
    out = []
    for op in reversed(ops):
        if op[0] == "T":
            out.append(("T", op[1], signed_weight(-op[2], d)))
        elif op[0] == "MUL":
            out.append(("MUL", op[1], None, {"a": pow(op[3]["a"], -1, d)}))
        else:
            out.append((INVERSE[op[0]], op[1], op[2], op[3]))
    return out


@decomposition("CCZ")
def ccz(qudits: tuple, params: dict, d: int) -> list:
    """
    CCZ |a, b, c> = w^(a b c) |a, b, c> from T gates on the seven sums of a, b, c (section 16.3):
    weight u on a, b and c, -u on a + b, a + c and b + c, u on a + b + c, with u = 2 at q = 3 and
    u = 1 otherwise.  The sums are made on b and c with CNOT and undone.
    """
    a, b, c = qudits
    w = rotation_weights("CCZ", d)
    s, p, t = w["single"], w["pair"], w["triple"]
    return [("T", a, s), ("T", b, s), ("T", c, s),
            ("CNOT", a, b, None), ("T", b, p),              # b <- a + b
            ("CNOT", c, b, None), ("T", b, t),              # b <- a + b + c
            ("CNOT_INV", a, b, None), ("T", b, p),          # b <- b + c
            ("CNOT_INV", c, b, None),                       # b <- b
            ("CNOT", a, c, None), ("T", c, p),              # c <- a + c
            ("CNOT_INV", a, c, None)]


@decomposition("CS")
def cs(qudits: tuple, params: dict, d: int) -> list:
    """
    CS |j, k> = |j> P^j |k> from T gates on linear forms in j and k (section 16.3).

    At odd q: T^(1/2) on j + k and on j - k and T^-1 on j (weights 1, 1, -2 at q = 3), then
    CZ^(-1/2).  At q = 2: T on j and k and T^-1 on j + k mod 2, the qubit controlled-S.
    """
    j, k = qudits
    w = rotation_weights("CS", d)
    if d == 2:
        return [("T", j, w["control"]), ("T", k, w["target"]), ("CNOT", j, k, None), ("T", k, w["parity"]),
                ("CNOT", j, k, None)]
    minus = ("MUL", k, None, {"a": d - 1})
    ops = [("CNOT", j, k, None), ("T", k, w["sum"]), ("CNOT_INV", j, k, None),                 # k <- j + k
           minus, ("CNOT", j, k, None), ("T", k, w["difference"]), ("CNOT_INV", j, k, None), minus,  # k <- j - k
           ("T", j, w["control"])]
    # w^(-j k / 2): CZ^(-1/2).
    return ops + cz_power(j, k, -(d + 1) // 2, d)


@decomposition("CS_INV")
def cs_inv(qudits: tuple, params: dict, d: int) -> list:
    """The inverse of CS."""
    return inverse(cs(qudits, params, d), d)


def decompose(name: str, qudits: tuple, params: dict, d: int) -> list:
    """
    The ops of one gate (see the module docstring), from its registered function.

    Args:
        name (str): The canonical gate name.
        qudits (tuple): (control, target) of a two-qudit gate, (a, b, c) of CCZ, () otherwise.
        params (dict): The gate's parameters ("pauli" of TPP and SPP).
        d (int): The dimension, a prime.

    Returns:
        list: The ops in time order.

    Raises:
        ValueError: If no decomposition of the gate is registered.
    """
    function = DECOMPOSITIONS.get(name)
    if function is None:
        raise ValueError(f"sdim.magic has no decomposition of {name}")
    return function(qudits, params, d)


# ------------------------------------------------------------------ CH, TPP, TPP_INV, SPP, SPP_INV


class _Tracked:
    """
    A Pauli e^(i pi c / q) prod X^x Z^z (Z first on each qudit, sdim's X and Z), pushed forward
    through Clifford gates: G O G^dag for each gate G in time order.  c is kept mod 2 q, so the
    phases of every q fit, i at q = 2 included.
    """

    def __init__(self, d: int, labels: dict, phase: int):
        self.d = d
        self.labels = dict(labels)
        self.c = phase % (2 * d)

    def apply(self, op) -> None:
        d = self.d
        name, a, b, params = op
        two = 2 * d
        if b is None:
            x, z = self.labels.get(a, (0, 0))
            if name == "H":                   # X -> Z, Z -> X^-1
                x, z, self.c = -z % d, x, (self.c - 2 * x * z) % two
            elif name == "H_INV":             # X -> Z^-1, Z -> X
                x, z, self.c = z, -x % d, (self.c - 2 * x * z) % two
            elif name in ("P", "P_INV"):      # X -> X Z (i X Z at q = 2), its inverse for P_INV
                sign = 1 if name == "P" else -1
                extra = x if d == 2 else x * (x - 1)
                x, z, self.c = x, (z + sign * x) % d, (self.c + sign * extra) % two
            elif name in ("X", "X_INV"):
                self.c = (self.c - 2 * (1 if name == "X" else -1) * z) % two
            elif name in ("Z", "Z_INV"):
                self.c = (self.c + 2 * (1 if name == "Z" else -1) * x) % two
            elif name == "MUL":
                scalar = params["a"] % d
                x, z = scalar * x % d, z * pow(scalar, -1, d) % d
            else:
                raise ValueError(f"no rule for {name}")
            self._set(a, x, z)
            return
        xc, zc = self.labels.get(a, (0, 0))
        xt, zt = self.labels.get(b, (0, 0))
        if name == "CNOT":
            xt, zc = (xt + xc) % d, (zc - zt) % d
        elif name == "CNOT_INV":
            xt, zc = (xt - xc) % d, (zc + zt) % d
        elif name in ("CZ", "CZ_INV"):
            sign = 1 if name == "CZ" else -1
            self.c = (self.c + sign * 2 * xc * xt) % two
            zc, zt = (zc + sign * xt) % d, (zt + sign * xc) % d
        else:
            raise ValueError(f"no rule for {name}")
        self._set(a, xc, zc)
        self._set(b, xt, zt)

    def _set(self, qudit, x, z):
        if x or z:
            self.labels[qudit] = (x, z)
        else:
            self.labels.pop(qudit, None)


def _to_z(factors: tuple, d: int) -> tuple:
    """
    A Clifford G (a list of ops) and a qudit r with G W(u) G^dag = Z_r, for the Pauli product
    W(u) of the factors (qudit, x, z) in Weyl form (section 16.5 of the note).  The sign of a
    negated product (q = 2 only) is left to the caller.

    Each factor is turned into Z^e on its qudit (a shear P^k that clears z, then H), scaled to Z
    with MUL, and the other qudits are folded onto the first factor's qudit r with CNOT.  The
    phase that the product picked up is undone with a power of X on r.  The cost is linear in the
    number of factors and does not depend on q.
    """
    if type(d) is int and d == 2 and type(factors) is tuple and factors:
        # P_INV sends Y = i X Z to X with no phase. H then sends X to Z,
        # so neither scaling nor a tracked phase correction is needed.
        ops = []
        seen = set()
        for factor in factors:
            # A supplied PauliProduct may bypass parsing or come from another dimension.
            if type(factor) is not tuple or len(factor) != 3:
                break
            qudit, x, z = factor
            if type(qudit) is not int or type(x) is not int or type(z) is not int:
                break
            if qudit < 0 or qudit in seen or (x, z) not in ((1, 0), (1, 1), (0, 1)):
                break
            seen.add(qudit)
            if x:
                if z:
                    ops.append(("P_INV", qudit, None, None))
                ops.append(("H", qudit, None, None))
        else:
            pivot = factors[0][0]
            for qudit, _, _ in factors[1:]:
                ops.append(("CNOT", qudit, pivot, None))
            return ops, pivot

    # The product in the form e^(i pi c / q) X^x Z^z: W(x, z) = w^(x z / 2) X^x Z^z at odd q, i^(x z) X^x Z^z at q = 2.
    phase = sum(x * z if d == 2 else x * z * (d + 1) for _, x, z in factors)
    tracked = _Tracked(d, {qudit: (x, z) for qudit, x, z in factors}, phase)
    ops = []

    def emit(new):
        for op in new:
            tracked.apply(op)
            ops.append(op)

    for qudit, _, _ in factors:
        x, z = tracked.labels[qudit]
        if x:
            emit(shear(qudit, -z * pow(x, -1, d), d))
            emit([("H", qudit, None, None)])
        x, z = tracked.labels[qudit]
        emit(mul(qudit, z, d))
    pivot = factors[0][0]
    for qudit, _, _ in factors[1:]:
        emit([("CNOT", qudit, pivot, None)])
    if tracked.labels != {pivot: (0, 1)} or tracked.c % 2:
        raise RuntimeError("the basis change did not reach Z on one qudit")
    # e^(i pi c / q) Z: X^m Z X^-m = w^-m Z, so m = c / 2.
    emit(pauli_power("X", pivot, tracked.c // 2, d))
    if tracked.c:
        raise RuntimeError("the phase fix did not reach Z")
    return ops, pivot


def _rotation(factors: tuple, negated: bool, weight: int, d: int) -> list:
    """
    T^weight about the Pauli product s W(u): G^dag T^weight_r G, with G and r from _to_z.  A negated
    product (q = 2) flips the weight, since T_(-Q) = e^(i pi / 4) T_Q^dag: `TPP !P` is
    `TPP_DAG P` up to a global phase, as xtim parses it.
    """
    ops, pivot = _to_z(factors, d)
    return ops + [("T", pivot, signed_weight(-weight if negated else weight, d))] + inverse(ops, d)


@decomposition("TPP")
def tpp(qudits: tuple, params: dict, d: int) -> list:
    """
    The T gate about the Pauli product params["pauli"]: G^dag T_r G with G s W(u) G^dag = Z_r.
    `sdim._magic_output` writes the rotation T^w of an undo as one TPP with params["_weight"] = w.
    """
    product = parse_pauli_product(params["pauli"], d)
    return _rotation(product.factors, product.negated, params.get("_weight", 1), d)


@decomposition("TPP_INV")
def tpp_inv(qudits: tuple, params: dict, d: int) -> list:
    """The inverse of TPP: G^dag T^-1_r G."""
    product = parse_pauli_product(params["pauli"], d)
    return _rotation(product.factors, product.negated, -1, d)


@decomposition("SPP")
def spp(qudits: tuple, params: dict, d: int, inverse_gate: bool = False) -> list:
    """
    The P gate about the Pauli product params["pauli"]: G^dag P_r G, a Clifford.  A negated product
    (q = 2) swaps P and P_INV, since SPP of -Q is i SPP_INV of Q, as in Stim.
    """
    product = parse_pauli_product(params["pauli"], d)
    ops, pivot = _to_z(product.factors, d)
    middle = "P_INV" if inverse_gate != product.negated else "P"
    return ops + [(middle, pivot, None, None)] + inverse(ops, d)


@decomposition("SPP_INV")
def spp_inv(qudits: tuple, params: dict, d: int) -> list:
    """The inverse of SPP: G^dag P_INV_r G."""
    return spp(qudits, params, d, inverse_gate=True)


@decomposition("CH")
def ch(qudits: tuple, params: dict, d: int) -> list:
    """
    CH = T_Y CZ T_Y^-1, with T_Y the T gate about the Weyl operator Y = W(1, 1) on the target, as the
    list (16.4.2) of the note: S_Z(1)^dag, H, T^-1, H^dag on the target, CZ, then H, T, H^dag,
    S_Z(1) on the target.  S_Z(1) = diag(w^(k^2 / 2)) is P Z^(1/2) at odd q (Z^(1/2) with MUL) and
    P = S at q = 2, where the list is xtim's (W T W^dag) CZ (W T^dag W^dag) with W = S H.  It is
    exact with no global phase, 9 ops at q = 2, 11 at q = 3 and 15 at q >= 5.
    """
    control, target = qudits
    s_z1 = [("P", target, None, None)] + (pauli_power("Z", target, (d + 1) // 2, d) if d > 2 else [])
    h = ("H", target, None, None)
    h_inv = ("H" if d == 2 else "H_INV", target, None, None)
    return (inverse(s_z1, d) + [h, ("T", target, signed_weight(-1, d)), h_inv, ("CZ", control, target, None),
                                h, ("T", target, 1), h_inv] + s_z1)

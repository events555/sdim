"""
Seed-driven case generator for the fuzz-core differential fuzzer (stdlib only: no sdim import).

A case is {"seed", "kind", "fresh", "steps"}.  Every step is a small structured instruction that
`interp.render` turns into one Python statement; the worker executes exactly that source, and the
reproducers print it, so a reproducer is the program that produced the finding.

Step forms:
    ["seed", s]                                  random.seed(s); np.random.seed(s % 2**32)
    ["let", var, src]                            var = <src>          (result recorded)
    ["do", src]                                  <src>                (statement, result None)
    ["call", var, obj, method, args, kwargs, post]
                                                 _ = obj.method(*args, **kwargs); post-process
                                                 post=["threads", n] races n identical calls
    ["show", src]                                _ = <src>            (result recorded)
Arguments use tagged values (see interp.lit): ["$np", dtype, v], ["$dtype", s], ["$type", s],
["$arr", dtype, data, mods], ["$sub", kind, v], ["$tuple", [...]], ["$var", name], ["$f", "nan"].
"""

from __future__ import annotations

import random

QS_PRIME_SMALL = (2, 3, 5, 7, 11, 13)
QS_COMPOSITE = (4, 6, 8, 9, 10, 12, 15)
QS_BIG = (65537, 2147483629, 2 ** 31 - 1, 4294967311, 2 ** 61 - 1)
ONE_Q = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
TWO_Q = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
ALIASES = {"R": "H", "DFT": "H", "R_INV": "H_INV", "DFT_INV": "H_INV", "H_DAG": "H_INV", "R_DAG": "H_INV",
           "DFT_DAG": "H_INV", "PHASE": "P", "S": "P", "PHASE_INV": "P_INV", "S_INV": "P_INV", "SUM": "CNOT",
           "CX": "CNOT", "C": "CNOT", "SUM_INV": "CNOT_INV", "CX_INV": "CNOT_INV", "C_INV": "CNOT_INV",
           "MEASURE": "M", "COLLAPSE": "M", "MZ": "M", "MEASURE_X": "M_X", "MX": "M_X", "MR": "RESET",
           "MEASURE_RESET": "RESET", "MEASURE_R": "RESET", "NOISE1": "N1", "NOISE2": "N2", "DETECT": "DETECTOR",
           "D": "DETECTOR", "LO": "LOGICAL_OBSERVABLE", "LOGICALOBSERVABLE": "LOGICAL_OBSERVABLE",
           "OBSERVABLE": "LOGICAL_OBSERVABLE", "MULT": "MUL", "MULTIPLY": "MUL", "T_DAG": "T_INV"}
ALL_GATES = ONE_Q + TWO_Q + ("M", "M_X", "RESET", "N1", "N2", "DETECTOR", "LOGICAL_OBSERVABLE", "TICK", "MUL",
                             "T", "T_INV")
INT_DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")

KINDS = (  # (kind, weight)
    ("sample", 34), ("simulate", 10), ("build", 14), ("text", 8), ("invalid", 14), ("mutate", 7),
    ("tableau", 5), ("misc", 5), ("cirq", 2), ("copy", 6), ("newapi", 8),
)


def _pick_kind(rng):
    total = sum(w for _, w in KINDS)
    x = rng.uniform(0, total)
    for k, w in KINDS:
        x -= w
        if x <= 0:
            return k
    return KINDS[-1][0]


def pick_d(rng, valid=True):
    r = rng.random()
    if r < 0.32:
        return 2
    if r < 0.55:
        return 3
    if r < 0.68:
        return 5
    if r < 0.75:
        return 7
    if r < 0.80:
        return rng.choice((11, 13))
    if r < 0.86:
        return rng.choice(QS_COMPOSITE)
    if r < 0.97:
        return rng.choice(QS_BIG)
    return rng.choice((1, 0, -3, 2 ** 63 - 25, 2 ** 64 + 13)) if not valid else 3


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    dd, s = n - 1, 0
    while dd % 2 == 0:
        dd //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, dd, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)


def _prob(rng):
    r = rng.random()
    if r < 0.05:
        return 0.0
    if r < 0.07:
        return 1.0
    return round(rng.uniform(0.0005, 0.3), rng.choice((2, 3, 6, 17)))


def pauli_words(d, two):
    one = ["X", "Z", "XZ"] + (["X2", "Z2", "X2Z", "XZ2", "X2Z2"] if d > 2 else [])
    if not two:
        return one
    return [a + "," + b for a in ["I"] + one[:4] for b in ["I"] + one[:4] if (a, b) != ("I", "I")]


def noise_kwargs(rng, d, two):
    r = rng.random()
    if not two:
        if r < 0.55:
            kw = {"noise_channel": rng.choice("fpd"), "prob": _prob(rng)}
            if rng.random() < 0.1:
                kw["channel"] = kw.pop("noise_channel")
            if rng.random() < 0.1:
                kw.pop("prob")
            return kw
        if r < 0.9:
            words = pauli_words(d, False)
            return {"pauli_probs": {k: round(rng.uniform(0, 0.08), rng.choice((3, 4, 17)))
                                    for k in rng.sample(words, rng.randint(1, min(4, len(words))))}}
        return {"pauli_probs": {k: round(rng.uniform(0, 0.08), 4) for k in rng.sample(["X*", "Z*", "X*Z*"], rng.randint(1, 3))}}
    if r < 0.5:
        return {"prob": _prob(rng)}
    if r < 0.62 and d <= 3:
        size = d ** 4
        p = rng.uniform(0, 0.2)
        weights = [rng.random() if rng.random() < 0.3 else 0.0 for _ in range(size - 1)]
        total = sum(weights) or 1.0
        return {"prob_dist": [1.0 - p] + [p * w / total for w in weights]}
    if r < 0.93:
        words = pauli_words(d, True)
        return {"pauli_probs": {k: round(rng.uniform(0, 0.05), 4) for k in rng.sample(words, rng.randint(1, 3))}}
    return {"pauli_probs": {k: round(rng.uniform(0, 0.05), 4) for k in rng.sample(["Z*,Z*", "X*,I", "I,X*Z*", "X*Z*,X*Z*"], rng.randint(1, 2))}}


def gate_name(rng, canonical):
    """A spelling of `canonical`: itself, an alias, or (rarely) another case."""
    r = rng.random()
    if r < 0.12:
        al = [a for a, c in ALIASES.items() if c == canonical]
        if al:
            return rng.choice(al)
    if r > 0.97:
        return canonical.lower()
    return canonical


class CircuitGen:
    """Valid circuits (and, with `bad` > 0, occasional invalid gate calls) as steps on one variable."""

    def __init__(self, rng, var, n, d, bad=0.0, magic=None):
        self.rng, self.var, self.n, self.d, self.bad = rng, var, n, d, bad
        self.records = 0
        # T gates make Program refuse the circuit, so only one odd-prime circuit in five gets them (with
        # every odd-prime circuit eligible, about 28% of Program() calls raised and the samples after them
        # did not run).
        self.magic = ((d % 2 == 1 and is_prime(d) and d < 2 ** 31 and rng.random() < 0.2)
                      if magic is None else magic)
        self.steps = []

    def gate(self, name, control=None, target=None, kwargs=None, method="add_gate"):
        args = [name]
        if control is not None or target is not None:
            args.append(control)
        if target is not None:
            args.append(target)
        self.steps.append(["call", None, self.var, method, args, kwargs or {}, None])

    def q(self):
        return self.rng.randrange(self.n)

    def one(self):
        rng, n, d = self.rng, self.n, self.d
        r = rng.random()
        if self.bad and rng.random() < self.bad:
            return self.invalid()
        if r < 0.36:
            g = gate_name(rng, rng.choice(ONE_Q))
            if rng.random() < 0.2 and n > 1:
                self.gate(g, sorted(rng.sample(range(n), rng.randint(2, n))), method="add_gates")
            else:
                self.gate(g, self.q())
        elif r < 0.52 and n > 1:
            g = gate_name(rng, rng.choice(TWO_Q))
            if rng.random() < 0.2 and n >= 4:
                qs = rng.sample(range(n), 4)
                self.gate(g, qs[:2], qs[2:], method="add_gates")
            else:
                a, b = rng.sample(range(n), 2)
                self.gate(g, a, b)
        elif r < 0.57:
            units = [a for a in range(1, min(d, 50)) if _gcd(a, d) == 1] or [1]
            a = rng.choice(units)
            if rng.random() < 0.15:
                a += d * rng.choice((-1, 1, 2))
            self.gate(gate_name(rng, "MUL"), self.q(), None, {"scalar" if rng.random() < 0.1 else "a": a})
        elif r < 0.70:
            two = n > 1 and rng.random() < 0.4
            if two:
                a, b = rng.sample(range(n), 2)
                self.gate(gate_name(rng, "N2"), a, b, noise_kwargs(rng, d, True))
            elif rng.random() < 0.2 and n > 1:
                self.gate(gate_name(rng, "N1"), sorted(rng.sample(range(n), rng.randint(1, n))), None,
                          noise_kwargs(rng, d, False), method="add_gates")
            else:
                self.gate(gate_name(rng, "N1"), self.q(), None, noise_kwargs(rng, d, False))
        elif r < 0.85:
            g = gate_name(rng, rng.choice(("M", "M", "M_X", "RESET")))
            if rng.random() < 0.3 and n > 1:
                qs = sorted(rng.sample(range(n), rng.randint(2, n)))
                self.gate(g, qs, method="add_gates")
                self.records += len(qs)
            else:
                self.gate(g, self.q())
                self.records += 1
        elif r < 0.95 and self.records:
            self.detector()
        elif r < 0.97 and self.magic:
            self.gate(rng.choice(("T", "T_INV", "T_DAG")), self.q())
        else:
            self.gate("TICK")

    def detector(self):
        rng, R = self.rng, self.records
        k = rng.randint(1, R)
        c = rng.random()
        if c < 0.5:
            expr = f"rec[-{k}]"
        elif c < 0.65 and R > 1:
            expr = f"rec[-{k}] + {rng.randrange(1, max(2, min(self.d, 10)))}*rec[-{rng.randint(1, R)}]"
        elif c < 0.72:
            expr = f"rec[{rng.randrange(R)}]"
        elif c < 0.78 and R > 1:
            expr = f"rec[-{k}] - rec[-{rng.randint(1, R)}]"
        elif c < 0.83:
            expr = f"(rec[-{k}] == 0) * rec[-{rng.randint(1, R)}]"
        elif c < 0.87:
            expr = f"rec[-{k}] ** 2 + 1"
        elif c < 0.92:
            expr = f"{rng.randrange(0, 4)}"
        else:
            expr = " + ".join(f"rec[-{rng.randint(1, R)}]" for _ in range(rng.randint(2, 5)))
        kw = {"expr": expr}
        if rng.random() < 0.15:
            kw["label"] = rng.choice(("d", "x", "obs", "L")) + str(rng.randrange(5))
        name = "DETECTOR" if rng.random() < 0.8 else "LOGICAL_OBSERVABLE"
        self.gate(gate_name(rng, name), None, None, kw)

    def invalid(self):
        rng, n, d = self.rng, self.n, self.d
        choices = [
            lambda: self.gate(rng.choice(ONE_Q), n),
            lambda: self.gate(rng.choice(ONE_Q), -1),
            lambda: self.gate(rng.choice(ONE_Q), -n - 1),
            lambda: self.gate(rng.choice(ONE_Q), ["$np", rng.choice(INT_DTYPES), rng.randrange(n)]),
            lambda: self.gate(rng.choice(ONE_Q), True),
            lambda: self.gate(rng.choice(ONE_Q), 0.0),
            lambda: self.gate(rng.choice(ONE_Q), "0"),
            lambda: self.gate(rng.choice(ONE_Q), ["$sub", "int", rng.randrange(n)]),
            lambda: self.gate(rng.choice(TWO_Q), 0, 0),
            lambda: self.gate(rng.choice(TWO_Q), 0),
            lambda: self.gate(rng.choice(TWO_Q), 0, n),
            lambda: self.gate(rng.choice(ONE_Q), 0, 1 if n > 1 else 0),
            lambda: self.gate("FOO", 0),
            lambda: self.gate("", 0),
            lambda: self.gate(["$sub", "str", rng.choice(ONE_Q)], 0),
            lambda: self.gate(None, 0),
            lambda: self.gate("MUL", 0, None, {"a": rng.choice((0, d, 1.0, "2", None, -d, 2 ** 70))}),
            lambda: self.gate("MUL", 0, None, {}),
            lambda: self.gate("MUL", 0, None, {"a": 1, "scalar": 1}),
            lambda: self.gate("N1", 0, None, {"prob": rng.choice((1.5, -0.1, ["$f", "nan"], ["$f", "inf"], "0.1", None, ["$np", "float32", 0.1], True))}),
            lambda: self.gate("N1", 0, None, {"noise_channel": rng.choice(("q", "", "F", "dd", 1))}),
            lambda: self.gate("N1", 0, None, {"pauli_probs": rng.choice(({"Y": 0.1}, {"X": 0.7, "Z": 0.6}, {}, {"X": -0.1}, {"X": ["$f", "nan"]}, {"X5": 0.1}, {"I": 0.1}, {"x": 0.1}, {"X": 0.1, "X1": 0.1}, {"X,Z": 0.1}, {"X*": 0.1, "Z": 0.1}))}),
            lambda: self.gate("N1", 0, None, {"pauli_probs": {"X": 0.1}, "prob": 0.1}),
            lambda: self.gate("N1", 0, None, {"foo": 1}),
            lambda: self.gate("N2", 0, None, {"prob": 0.1}),
            lambda: self.gate("N2", 0, 1 % max(n, 1), {"prob_dist": rng.choice(([1.0, 0.0], [0.5] * (d ** 4 if d < 4 else 4), [], [1.0] + [0.0] * (d ** 4 - 1 if d < 4 else 3)))}),
            lambda: self.gate("N2", 0, 1 % max(n, 1), {"pauli_probs": rng.choice(({"Z": 0.1}, {"Z,Z,Z": 0.1}, {"I,I": 0.1}, {"Z,Z": 2.0}))}),
            lambda: self.gate("DETECTOR", None, None, {"expr": rng.choice(("rec[-1", "rec[-999]", f"rec[{self.records + 3}]", "import os", "", "rec[-1] +", "rec[-1] / 0", "rec[0.5]", "__import__('os')", "rec[-1] & 1", "x", "rec[-0]", "1e400", "rec[-1]**-1"))}),
            lambda: self.gate("DETECTOR", None, None, {}),
            lambda: self.gate("DETECTOR", 0, None, {"expr": "rec[-1]"}),
            lambda: self.gate("LOGICAL_OBSERVABLE", None, None, {"expr": "rec[-1]", "label": rng.choice((1, None, "", "a b"))}),
            lambda: self.gate("TICK", 0),
            lambda: self.gate("M", 0, 1 % max(n, 1)),
            lambda: self.gate("RESET"),
            lambda: self.gate("T", 0),
            lambda: self.gate(rng.choice(ONE_Q), [0, 0], method="add_gates"),
            lambda: self.gate(rng.choice(ONE_Q), [], method="add_gates"),
            lambda: self.gate(rng.choice(TWO_Q), [0, 1 % max(n, 1)], [1 % max(n, 1)], method="add_gates"),
            lambda: self.gate(rng.choice(ONE_Q), ["$arr", "int64", list(range(min(n, 3))), rng.sample(["strided", "readonly", "swap"], 1)], method="add_gates"),
            lambda: self.gate(rng.choice(ONE_Q), ["$tuple", list(range(min(n, 3)))], method="add_gates"),
            lambda: self.gate(rng.choice(ONE_Q), range_src(min(n, 3)), method="add_gates"),
        ]
        rng.choice(choices)()

    def body(self, count):
        for _ in range(count):
            self.one()
        return self.steps


def range_src(k):
    return ["$src", f"range({k})"]


def shots_value(rng, invalid=0.0):
    if invalid and rng.random() < invalid:
        return rng.choice((-1, 1.5, "3", None, ["$np", "int64", 3], ["$np", "uint64", 4], ["$np", "int32", 2],
                           True, False, 2 ** 63, 2 ** 64, 2 ** 63 - 1, -(2 ** 63), ["$sub", "int", 3], [3],
                           ["$np", "float64", 2.0], 2 ** 62, ["$arr", "int64", 3, []], ["$f", "nan"], 10 ** 30))
    r = rng.random()
    if r < 0.08:
        return 0
    if r < 0.2:
        return 1
    if r < 0.75:
        return rng.randint(2, 64)
    if r < 0.93:
        return rng.randint(65, 700)
    return rng.choice((1000, 1023, 1024, 1025, 2048, 4097))


def huge(v):
    """Shot counts that OLD loops over (simulate) or iterates lazily (iter_*) without failing fast."""
    return isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 2 ** 16


def dtype_value(rng, invalid=0.0):
    if invalid and rng.random() < invalid:
        return rng.choice((["$type", "np.float32"], ["$type", "np.float64"], "int3", ["$type", "bool"], ["$type", "float"],
                           ["$dtype", ">i8"], ["$dtype", "<i4"], ["$dtype", ">i2"], "object", ["$type", "complex"],
                           ["$dtype", "uint64"], ["$type", "np.bool_"], 0, "AUTO", ""))
    return rng.choice((None, None, ["$type", "np.int64"], ["$type", "np.int8"], ["$type", "np.int16"],
                       ["$type", "np.int32"], ["$type", "np.uint8"], "int8", "int64", "auto", "auto",
                       ["$dtype", "int16"], ["$type", "int"], "uint16", "uint32"))


def chunk_value(rng, invalid=0.0):
    if invalid and rng.random() < invalid:
        return rng.choice((0, -1, 1.5, "4", ["$np", "int64", 4], True, 2 ** 63, ["$sub", "int", 5]))
    return rng.choice((None, None, None, 1, 2, 3, 5, 7, 16, 64, 100, 1000))


def sampler_kwargs(rng, invalid=0.0):
    kw = {}
    if rng.random() < 0.35:
        kw["chunk_size"] = chunk_value(rng, invalid)
    if rng.random() < 0.45:
        d = dtype_value(rng, invalid)
        if d is not None or rng.random() < 0.3:
            kw["dtype"] = d
    if invalid and rng.random() < invalid * 0.5:
        kw[rng.choice(("seed", "shot", "Shots", "bit_packed_", "foo"))] = 1
    return kw


def size_choice(rng):
    """(n, nops): mostly tiny, sometimes empty or large."""
    r = rng.random()
    if r < 0.05:
        return rng.randint(1, 4), 0
    if r < 0.65:
        return rng.randint(1, 4), rng.randint(1, 14)
    if r < 0.9:
        return rng.randint(2, 8), rng.randint(10, 45)
    if r < 0.98:
        return rng.randint(5, 40), rng.randint(40, 160)
    return rng.randint(40, 120), rng.randint(150, 400)


def new_circuit(rng, steps, var, n, d, nops, bad=0.0, magic=None):
    steps.append(["let", var, f"Circuit({n}, {d})"])
    g = CircuitGen(rng, var, n, d, bad=bad, magic=magic)
    steps.extend(g.body(nops))
    return g


def user_draw(rng, steps):
    steps.append(["show", rng.choice(("random.random()", "float(np.random.random())", "random.getrandbits(70)",
                                      "int(np.random.randint(0, 1000))", "np.random.random(3).tolist()"))])


# ------------------------------------------------------------------------------------------------
# Kinds


def k_sample(rng, steps, invalid=0.0):
    d = pick_d(rng)
    n, nops = size_choice(rng)
    g = new_circuit(rng, steps, "c0", n, d, nops)
    steps.append(["let", "p0", "Program(c0)"])
    calls = rng.randint(1, 8)
    for i in range(calls):
        r = rng.random()
        prog = "p0"
        if r < 0.3:
            steps.append(["call", f"r{i}", prog, "sample_measurements", [shots_value(rng, invalid)], sampler_kwargs(rng, invalid), None])
        elif r < 0.55:
            steps.append(["call", f"r{i}", prog, "sample_detectors", [shots_value(rng, invalid)], sampler_kwargs(rng, invalid), None])
        elif r < 0.65:
            meth = rng.choice(("iter_measurements", "iter_detectors"))
            post = rng.choice(("list", "next", "take2", "list"))
            shots = shots_value(rng, invalid)
            if huge(shots) and post == "list":
                post = "take2"
            steps.append(["call", None, prog, meth, [shots], sampler_kwargs(rng, invalid), post])
        elif r < 0.72:
            steps.append(["call", None, prog, "simulate", [], simulate_kwargs(rng, n, nops), None])
        elif r < 0.76:
            steps.append(["show", rng.choice(("p0.measurement_results", "p0.stabilizer_tableau", "str(p0)"))])
        elif r < 0.81:
            user_draw(rng, steps)
        elif r < 0.84:
            steps.append(["seed", rng.randrange(2 ** 32)])
        elif r < 0.87:
            j = rng.randrange(i) if i else None
            if j is not None:
                steps.append(["show", f"_poke(r{j})"])
        elif r < 0.91:
            # circuit edited after the Program was made: cache invalidation
            g.steps = []
            g.body(rng.randint(1, 3))
            steps.extend(g.steps)
        elif r < 0.94:
            steps.append(["let", "p0", rng.choice(("Program(c0)", "_rt(p0, 'pickle')", "_rt(p0, 'deepcopy')", "_rt(p0, 'copy')"))])
        elif r < 0.97:
            g2 = CircuitGen(rng, "c1", n, d)
            steps.append(["let", "c1", f"Circuit({n}, {d})"])
            steps.extend(g2.body(rng.randint(0, 6)))
            steps.append(["call", None, "p0", "append_circuit", [["$var", "c1"]], {}, None])
        else:
            steps.append(["show", "_capture(p0.print_measurements)"])
    if rng.random() < 0.3:
        steps.append(["call", None, "p0", "sample_measurements", [shots_value(rng)], {}, None])


def simulate_kwargs(rng, n, nops):
    kw = {}
    big = n * max(nops, 1) > 120
    if rng.random() < 0.6:
        kw["shots"] = rng.choice((1, 1, 2, 3)) if big else rng.choice((0, 1, 2, 3, 5, 8))
    for k in ("show_measurement", "record_tableau", "force_tableau", "verbose", "show_gate", "exact",
              "building_error_mechanism", "raw_detector_output"):
        if rng.random() < 0.15:
            kw[k] = rng.random() < 0.8
    if big:
        kw.pop("verbose", None)
        kw.pop("show_gate", None)
        kw.pop("record_tableau", None)
    return kw


def k_simulate(rng, steps):
    d = pick_d(rng)
    n, nops = rng.randint(1, 5), rng.randint(0, 20)
    new_circuit(rng, steps, "c0", n, d, nops)
    if rng.random() < 0.2:
        steps.append(["let", "t0", f"ExtendedTableau({n}, {d})"])
        steps.append(["do", rng.choice(("t0.hadamard(0)", "t0.phase(0)", f"t0.cnot(0, {n - 1})"))])
        steps.append(["let", "p0", "Program(c0, tableau=t0)"])
    else:
        steps.append(["let", "p0", "Program(c0)"])
    for _ in range(rng.randint(1, 4)):
        r = rng.random()
        if r < 0.6:
            steps.append(["call", None, "p0", "simulate", [], simulate_kwargs(rng, n, nops), None])
        elif r < 0.75:
            steps.append(["show", rng.choice(("p0.measurement_results", "p0.stabilizer_tableau"))])
        elif r < 0.85:
            steps.append(["call", None, "p0", "sample_measurements", [rng.randint(0, 6)], {"chunk_size": rng.choice((None, 1, 2))}, None])
        elif r < 0.92:
            user_draw(rng, steps)
        else:
            steps.append(["show", "[(i, str(p0.apply_gate(op))) for i, op in enumerate(c0.operations[:4])]"])


def k_build(rng, steps):
    d = pick_d(rng, valid=rng.random() < 0.9)
    n, nops = size_choice(rng)
    n_arg = n
    if rng.random() < 0.1:
        n_arg = rng.choice((0, -1, ["$np", "int64", n], True, 2.0, "3", ["$sub", "int", n], 2 ** 40, None))
    d_arg = d
    if rng.random() < 0.1:
        d_arg = rng.choice((["$np", "int64", d], ["$np", "uint8", 3], True, 3.0, "3", ["$sub", "int", d], None, 2 ** 64))
    from_list = rng.random() < 0.05
    steps.append(["let", "c0", f"Circuit({lit_src(n_arg)}, {lit_src(d_arg)})"])
    g = CircuitGen(rng, "c0", n, d if isinstance(d, int) else 3, bad=0.15)
    steps.extend(g.body(nops))
    for _ in range(rng.randint(1, 5)):
        r = rng.random()
        if r < 0.2:
            steps.append(["show", "str(c0)"])
        elif r < 0.3:
            steps.append(["show", "repr(c0)"])
        elif r < 0.45:
            steps.append(["show", "_ops(c0)"])
        elif r < 0.55:
            steps.append(["show", rng.choice(("str(c0 * 2)", "str(2 * c0)", "str(c0 * 0)", "str(c0 * -1)", "str(c0 * np.int64(3))",
                                              "str(c0 * 1.5)", "str(c0 * True)", "str(c0 + c0)", "str(c0 + 1)", "c0 == c0", "c0 != c0",
                                              "c0 == 3", "hash(c0)", "len(c0)", "bool(c0)", "list(c0)[:3]", "c0.dimension", "c0.num_qudits",
                                              "c0.gate_data.num_gates", "c0.gate_data.dimension"))])
        elif r < 0.65:
            steps.append(["show", rng.choice(("_iadd(c0, c0)", "_imul(c0, 2)", "_imul(c0, 0)", "_iadd(c0, Circuit(1, 2))",
                                              "_iadd(c0, Circuit(c0.num_qudits + 2, c0.dimension))"))])
        elif r < 0.75:
            steps.append(["show", "str(Circuit.from_operation_list(c0.operations, c0.num_qudits, c0.dimension))"])
        elif r < 0.85:
            steps.append(["show", "str(Circuit(c0.num_qudits, c0.dimension, operations=list(c0.operations)))"])
        elif r < 0.93:
            steps.append(["show", "_io(c0, " + repr(rng.choice(("", "x", "multi\nline", "# hash", "ünï", "a\rb"))) + ")"])
        else:
            steps.append(["show", "_capture(c0.print_gateData)"])
    if from_list:
        steps.append(["show", "str(Circuit.from_operation_list([], 2, 3))"])


def lit_src(v):
    from_json = __import__("json")
    if isinstance(v, list) and v and v[0] == "$np":
        return f"np.{v[1]}({v[2]!r})"
    if isinstance(v, list) and v and v[0] == "$sub":
        return f"_Sub{v[1].capitalize()}({v[2]!r})"
    return repr(v) if not isinstance(v, (list, dict)) else from_json.dumps(v)


TEXT_GATES = ("H", "X", "Z", "P", "H_INV", "CNOT", "SUM", "CZ", "SWAP", "M", "MX", "MR", "RESET", "N1", "N2", "TICK", "MUL",
              "DETECTOR", "D", "LOGICAL_OBSERVABLE", "T", "I")


def k_text(rng, steps):
    d = pick_d(rng)
    n = rng.randint(1, 5)
    lines = []
    if rng.random() < 0.7:
        lines.append(rng.choice(("comment", "a comment line", "", "#!x", "random circuit")))
    lines.append(rng.choice(("#",) * 9 + ("", "##", " # ")))
    if rng.random() < 0.85:
        dl = f"d {d}"
        if rng.random() < 0.5:
            dl += f" qudits={n + rng.choice((0, 0, 1, -1))}"
        if rng.random() < 0.1:
            dl = rng.choice((f"D {d}", f"d {d} qudits=x", "d", f"d {d}.0", f"d -3", f"d ٣", f"d {d} extra", "d 0x3"))
        lines.append(dl)
    records = 0
    for _ in range(rng.randint(0, 18)):
        g = rng.choice(TEXT_GATES)
        a = rng.randrange(n)
        b = rng.randrange(n)
        if g in ("CNOT", "SUM", "CZ", "SWAP", "N2"):
            line = f"{g} {a} {b if b != a else (a + 1) % max(n, 2)}"
        elif g in ("DETECTOR", "D", "LOGICAL_OBSERVABLE", "TICK"):
            line = g
        else:
            line = f"{g} {a}"
        if g in ("M", "MX", "MR", "RESET"):
            records += 1
        if g == "N1":
            line += rng.choice((' prob="0.1"', " prob=0.1", ' noise_channel="d" prob=0.05', ' pauli_probs="X:0.01 Z2:0.02"',
                                ' pauli_probs="X:0.01 X:0.02"', ' pauli_probs="X0.1"', " prob=1e-3", " prob=nan", ' prob="abc"',
                                " noise_channel=f", ""))
        elif g == "N2":
            line += rng.choice((" prob=0.01", ' pauli_probs="Z,Z:0.01 I,X:0.02"', ' prob_dist="1.0 0.0"', ""))
        elif g == "MUL":
            line += rng.choice((" a=2", ' a="2"', " scalar=3", "", " a=0", " a=x"))
        elif g in ("DETECTOR", "D", "LOGICAL_OBSERVABLE") and rng.random() < 0.9:
            k = rng.randint(1, max(records, 1) + rng.choice((0, 0, 0, 2)))
            line += rng.choice((f' expr="rec[-{k}]"', f" expr=rec[-{k}]", f' expr="rec[-{k}] + rec[-1]"', f' expr="rec[-{k}]" label="L{k}"',
                                f' expr="rec[-{k}]" label=x', ' expr="rec[-1"', ' expr=""'))
        mut = rng.random()
        if mut < 0.04:
            line = line.lower()
        elif mut < 0.07:
            line = line.replace(" ", "\t")
        elif mut < 0.09:
            line += " 7 8"
        elif mut < 0.11:
            line = "FOO " + line
        elif mut < 0.13:
            line = line.replace(f" {a}", f" -{a + 1}", 1)
        elif mut < 0.15:
            line = line.replace(f" {a}", f" {a}.0", 1)
        elif mut < 0.17:
            line += " key"
        elif mut < 0.19:
            line += ' =3'
        elif mut < 0.21:
            line = line.replace(f" {a}", " ٣", 1)
        elif mut < 0.23:
            line += " # trailing"
        elif mut < 0.25:
            line = "   " + line + "   "
        lines.append(line)
    if rng.random() < 0.15:
        lines.insert(rng.randrange(len(lines) + 1), "")
    nl = rng.choice(("\n",) * 8 + ("\r\n", "\r"))
    text = nl.join(lines) + (nl if rng.random() < 0.8 else "")
    steps.append(["let", "c0", f"read_circuit(_write_text('c.chp', {text!r}))"])
    steps.append(["show", "str(c0)"])
    if rng.random() < 0.4:
        steps.append(["show", "_io(c0, 'rt')"])
    if rng.random() < 0.5:
        steps.append(["call", None, "Program(c0)", "sample_measurements", [rng.randint(1, 20)], {}, None])
    if rng.random() < 0.05:
        steps.append(["show", "read_circuit('does/not/exist.chp')"])


def k_invalid(rng, steps):
    d = pick_d(rng)
    n, nops = rng.randint(1, 4), rng.randint(0, 10)
    new_circuit(rng, steps, "c0", n, d, nops, bad=0.25)
    r = rng.random()
    if r < 0.8:
        steps.append(["let", "p0", "Program(c0)"])
    else:
        steps.append(["let", "p0", rng.choice(("Program([c0])", "Program(None)", "Program(c0, tableau=1)", "Program(c0, tableau=ExtendedTableau(c0.num_qudits + 1, c0.dimension))",
                                               "Program(c0, tableau=ExtendedTableau(c0.num_qudits, 7 if c0.dimension != 7 else 5))", "Program(str(c0))",
                                               "Program(c0, ExtendedTableau(c0.num_qudits, c0.dimension))", "Program(circuit=c0)", "Program(c0, tableau=None)"))])
    for i in range(rng.randint(1, 6)):
        r = rng.random()
        meth = rng.choice(("sample_measurements", "sample_detectors", "iter_measurements", "iter_detectors", "simulate"))
        if meth == "simulate":
            kw = simulate_kwargs(rng, n, nops)
            if rng.random() < 0.5:
                kw["shots"] = shots_value(rng, 0.8)
                if huge(kw["shots"]) and kw["shots"] > 0:
                    kw["shots"] = rng.choice((-1, -(2 ** 63), 0, 2))
            if rng.random() < 0.2:
                kw[rng.choice(("options", "foo", "seed"))] = rng.choice((1, None, "x"))
            args = []
        else:
            kw = sampler_kwargs(rng, 0.6)
            args = [shots_value(rng, 0.6)]
            if rng.random() < 0.08:
                args = []
            if rng.random() < 0.08:
                args.append(rng.choice((5, None, ["$type", "np.int64"])))
        post = ("list" if meth.startswith("iter") else None)
        if post and args and huge(args[0]):
            post = "take2"
        steps.append(["call", f"r{i}", "p0", meth, args, kw, post])
        if rng.random() < 0.2:
            user_draw(rng, steps)
        if rng.random() < 0.15:
            steps.append(["show", rng.choice(("p0.measurement_results", "p0.stabilizer_tableau"))])


def k_mutate(rng, steps):
    """Edits through Circuit.operations and CircuitInstruction attributes, around Program calls."""
    d = pick_d(rng)
    n, nops = rng.randint(1, 5), rng.randint(1, 20)
    new_circuit(rng, steps, "c0", n, d, nops)
    if rng.random() < 0.6:
        steps.append(["let", "p0", "Program(c0)"])
        steps.append(["call", None, "p0", rng.choice(("sample_measurements", "sample_detectors")), [rng.randint(1, 30)], {}, None])
    else:
        steps.append(["let", "p0", "None"])
    for _ in range(rng.randint(1, 5)):
        r = rng.random()
        if r < 0.5:
            steps.append(["show", rng.choice((
                "_try(lambda: c0.operations.pop())", "_try(lambda: c0.operations.append(c0.operations[0]))",
                "_try(lambda: c0.operations.insert(0, c0.operations[-1]))", "_try(lambda: c0.operations.reverse())",
                "_try(lambda: c0.operations.clear())", "_try(lambda: c0.operations.__delitem__(0))",
                "_try(lambda: setattr(c0, 'operations', c0.operations[:1]))", "_try(lambda: setattr(c0, 'operations', []))",
                "_try(lambda: setattr(c0, 'operations', list(reversed(c0.operations))))",
                "_try(lambda: setattr(c0.operations[0], 'qudit_index', 0))",
                f"_try(lambda: setattr(c0.operations[-1], 'qudit_index', {n}))",
                "_try(lambda: setattr(c0.operations[0], 'target_index', None))",
                "_try(lambda: setattr(c0.operations[0], 'name', 'X'))",
                "_try(lambda: setattr(c0.operations[0], 'gate_id', 1))",
                "_try(lambda: c0.operations[0].params.update({'prob': 0.5}) if c0.operations[0].params is not None else 'noparams')",
                "_try(lambda: setattr(c0, 'dimension', c0.dimension + 1))",
                "_try(lambda: setattr(c0, 'num_qudits', c0.num_qudits + 1))",
                "_try(lambda: delattr(c0, 'operations'))",
                "_try(lambda: c0.operations.sort(key=lambda op: str(op.name)))",
                "_try(lambda: c0.operations.extend(Circuit(c0.num_qudits, c0.dimension).operations))",
            ))])
        elif r < 0.65:
            g = CircuitGen(rng, "c0", n, d)
            steps.extend(g.body(rng.randint(1, 3)))
        elif r < 0.85:
            steps.append(["call", None, rng.choice(("p0", "Program(c0)")), rng.choice(("sample_measurements", "sample_detectors", "simulate")),
                          [rng.randint(1, 8)] if rng.random() < 0.8 else [], {}, None])
        else:
            steps.append(["show", rng.choice(("str(c0)", "_ops(c0)", "p0 and p0.measurement_results"))])


def k_copy(rng, steps):
    d = pick_d(rng)
    n, nops = size_choice(rng)
    new_circuit(rng, steps, "c0", n, d, nops)
    how = ("copy", "deepcopy", "pickle", "pickle0", "pickle2", "reduce")
    for _ in range(rng.randint(1, 5)):
        r = rng.random()
        if r < 0.25:
            steps.append(["let", "c1", f"_rt(c0, {rng.choice(how)!r})"])
            steps.append(["show", rng.choice(("str(c1) == str(c0)", "c1 == c0", "c1.operations is c0.operations",
                                              "c1.operations[0] is c0.operations[0] if c0.operations else None",
                                              "c1.gate_data is c0.gate_data", "str(c1)"))])
            if rng.random() < 0.5:
                steps.append(["call", None, "c1", "add_gate", ["X", 0], {}, None])
                steps.append(["show", "(str(c0), str(c1))"])
        elif r < 0.5:
            steps.append(["let", "p0", "Program(c0)"])
            if rng.random() < 0.6:
                steps.append(["call", None, "p0", rng.choice(("sample_measurements", "sample_detectors")), [rng.randint(1, 20)], {}, None])
            if rng.random() < 0.3:
                steps.append(["call", None, "p0", "simulate", [], {"shots": rng.randint(1, 2)}, None])
            steps.append(["let", "p1", f"_rt(p0, {rng.choice(how)!r})"])
            steps.append(["call", None, "p1", rng.choice(("sample_measurements", "sample_detectors")), [rng.randint(1, 20)], {}, None])
            steps.append(["show", rng.choice(("p1.measurement_results", "p1.stabilizer_tableau", "str(p1)"))])
            if rng.random() < 0.5:
                steps.append(["call", None, "p0", "sample_measurements", [rng.randint(1, 20)], {}, None])
        elif r < 0.65:
            steps.append(["show", rng.choice(("_pickle_digest(c0)", "_pickle_digest(Program(c0))", "_pickle_digest(c0.operations)",
                                              "_pickle_digest(ExtendedTableau(2, c0.dimension))"))])
        elif r < 0.8:
            steps.append(["let", "t0", f"ExtendedTableau({n}, {d})"])
            steps.append(["do", "t0.hadamard(0)"])
            steps.append(["let", "t1", f"_rt(t0, {rng.choice(how)!r})"])
            steps.append(["show", "(t1.tableau.tolist(), t1.phase_vector.tolist(), t1.destab_tableau.tolist())"])
        else:
            steps.append(["show", "_capture(lambda: copy.deepcopy(c0.gate_data).num_gates)"])


TAB_ONE = ("hadamard", "hadamard_inv", "phase", "phase_inv")
WEYL_ONE = ("hadamard", "hadamard_inv", "phase", "phase_inv", "x", "x_inv", "z", "z_inv")


def k_tableau(rng, steps):
    d = pick_d(rng)
    n = rng.randint(1, 5)
    if rng.random() < 0.55:
        steps.append(["let", "t0", f"ExtendedTableau({n}, {d})"])
        ops1 = TAB_ONE
        meas = "measure"
    else:
        exact = rng.random() < 0.3
        dd = rng.choice((4, 6, 8, 9, 12, 2, 3, 5)) if rng.random() < 0.8 else d
        d = dd
        steps.append(["let", "t0", f"WeylTableau({n}, {d}, exact={exact})"])
        ops1 = WEYL_ONE
        meas = "measure_z"
    for _ in range(rng.randint(1, 25)):
        r = rng.random()
        a = rng.randrange(n) if rng.random() > 0.03 else rng.choice((n, -1, ["$np", "int64", 0]))
        if r < 0.5:
            steps.append(["call", None, "t0", rng.choice(ops1), [a], {}, None])
        elif r < 0.7 and n > 1:
            b = rng.randrange(n)
            steps.append(["call", None, "t0", rng.choice(("cnot", "cnot_inv")), [a, b], {}, None])
        elif r < 0.78:
            units = [k for k in range(1, min(d, 30)) if _gcd(k, d) == 1] or [1]
            steps.append(["call", None, "t0", "multiply", [a, rng.choice(units + [0])], {}, None])
        elif r < 0.9:
            steps.append(["call", None, "t0", meas, [a], {}, None])
        else:
            steps.append(["show", "_tab(t0)"])
    steps.append(["show", "_tab(t0)"])


def k_misc(rng, steps):
    r = rng.random()
    if r < 0.2:
        d = rng.choice((2, 3, 4, 5, 6, 7, 9, 11, 1, 0, -2, 2.0, ["$np", "int64", 3], 30))
        fn = rng.choice(("generate_x_matrix", "generate_z_matrix", "generate_h_matrix", "generate_p_matrix", "generate_cnot_matrix",
                         "generate_identity_matrix", "generate_t_matrix", "generate_t_inv_matrix", "generate_tau"))
        steps.append(["show", f"sdim.unitary.{fn}({lit_src(d)})"])
        if rng.random() < 0.3:
            steps.append(["show", f"sdim.unitary.generate_m_matrix({lit_src(d)}, {rng.choice((1, 2, 3, 0))})"])
        if rng.random() < 0.3:
            cls = rng.choice(("GeneralizedXPauliGate", "GeneralizedZPauliGate", "GeneralizedHadamardGate", "GeneralizedPhaseShiftGate",
                              "GeneralizedCNOTGate", "GeneralizedCZGateInverse", "IdentityGate"))
            steps.append(["show", f"_cirq_gate(sdim.unitary.{cls}({lit_src(d)}))"])
    elif r < 0.45:
        nq = rng.choice((1, 2, 3, 5, 0, -1))
        ng = rng.choice((0, 1, 5, 20, 60))
        dd = rng.choice((2, 3, 4, 5, 7, 65537))
        mr = rng.choice((0, 0, 1, 2))
        seed = rng.choice((None, None, rng.randrange(1000), 0, -1, 2 ** 70, "x"))
        gs = rng.choice((None, None, None, ["H", "CNOT"], ["P"], [], ["FOO"], ["T"]))
        kw = f"measurement_rounds={mr}, seed={seed!r}"
        if gs is not None:
            kw += f", gate_set={gs!r}"
        steps.append(["show", f"str(sdim.generate_random_clifford_circuit({nq}, {ng}, {dd}, {kw}))"])
        if rng.random() < 0.2:
            steps.append(["show", f"_capture(lambda: sdim.generate_and_write_random_circuit({nq}, {ng}, {dd}, {mr}, output_file=_tmp_path('r.chp'), seed={seed!r})) and _read_tmp('r.chp')"])
    elif r < 0.6:
        rows = rng.randint(1, 3)
        cols = rng.randint(1, 4)
        A = [[rng.randint(-5, 5) for _ in range(cols)] for _ in range(rows)]
        b = [rng.randint(-5, 5) for _ in range(rows)]
        steps.append(["show", f"_capture(lambda: sdim.diophantine.solve({A!r}, {b!r}))"])
        if rng.random() < 0.3:
            steps.append(["show", f"sdim.diophantine.egcd({rng.randint(-50, 50)}, {rng.randint(-50, 50)})"])
    elif r < 0.85:
        d = rng.choice((2, 3, 4, 5, 7, 9))
        nq = rng.choice((1, 2))
        words = pauli_words(d, nq == 2) + ["Y", "X*", "Z*", "X*Z*", "I", "X9", "x", "X,Z,Z", "XZ2,Z"]
        table = {k: round(rng.uniform(-0.01, 0.12), 4) for k in rng.sample(words, rng.randint(1, 4))}
        fn = rng.choice(("canonical_pauli_probs", "pauli_table_sampler", "is_class_table", "parse_pauli_key", "format_pauli_key"))
        if fn == "parse_pauli_key":
            steps.append(["show", f"sdim.pauli_channel.parse_pauli_key({rng.choice(words)!r}, {d}, {nq})"])
        elif fn == "format_pauli_key":
            steps.append(["show", f"sdim.pauli_channel.format_pauli_key({[rng.randrange(d) for _ in range(2 * nq)]!r})"])
        elif fn == "is_class_table":
            steps.append(["show", f"sdim.pauli_channel.is_class_table({table!r})"])
        elif fn == "canonical_pauli_probs":
            steps.append(["show", f"sdim.pauli_channel.canonical_pauli_probs({table!r}, {d}, {nq})"])
        else:
            steps.append(["let", "s0", f"sdim.pauli_channel.pauli_table_sampler({table!r}, {d}, {nq})"])
            steps.append(["show", "_sampler(s0)"])
            steps.append(["show", f"[s0.pick() for _ in range({rng.randint(1, 20)})]"])
    elif r < 0.93:
        k = rng.choice((0, 1, 2, 5, -1, 7))
        d = rng.choice((3, 5, 7, 2, 9, 1, 65537))
        steps.append(["show", f"sdim.gatedata.t_phase_exponent({k}, {d}, inverse={rng.random() < 0.5})"])
        steps.append(["show", f"sdim.gatedata.t_phase_order({d})"])
        steps.append(["let", "g0", f"sdim.gatedata.GateData({d})"])
        nm = rng.choice(("H", "CNOT", "R", "SUM", "FOO", "h", "T_DAG", "M", 5))
        steps.append(["show", f"g0.get_gate_id({nm!r})"])
        steps.append(["show", f"g0.get_gate_name({rng.choice((0, 5, 24, 25, -1))})"])
        steps.append(["show", f"g0.get_gate_matrix({rng.choice(('H', 'X', 'CNOT', 'M', 'FOO'))!r})"])
    else:
        n = rng.choice((0, 1, 2, 3, 4, 9, 65537, 2147483629, 2 ** 31 - 1, 2 ** 61 - 1, 2 ** 64 + 13, 561, 2047, 3215031751, -7,
                        ["$np", "int64", 7], 7.0, True))
        steps.append(["show", f"sdim._primes.isprime({lit_src(n)})"])


def k_cirq(rng, steps):
    d = rng.choice((2, 3, 5))
    n, nops = rng.randint(1, 3), rng.randint(0, 8)
    new_circuit(rng, steps, "c0", n, d, nops, magic=d > 2)
    steps.append(["show", f"_cirq_circ(sdim.circuit_to_cirq_circuit(c0, measurement={rng.random() < 0.5}, ignore_noise={rng.random() < 0.8}))"])
    # cirq_statevector_from_circuit runs an unseeded cirq.Simulator(): with M, RESET or noise its result is random
    # in OLD as well (seen: two statevectors from one OLD script), so only call it on unitary circuits.  Even
    # unitary statevectors differ in the last bits between OLD runs (4b4317fbe6), hence _sv rounds them.
    random_ops = {"M", "M_X", "RESET", "N1", "N2"}
    names = {ALIASES.get(str(s[4][0]).upper(), str(s[4][0]).upper()) for s in steps
             if s[0] == "call" and s[2] == "c0" and s[3] in ("add_gate", "add_gates") and s[4]}
    if rng.random() < 0.6 and not (names & random_ops):
        steps.append(["show", f"_sv(_capture(lambda: sdim.cirq_statevector_from_circuit(c0, ignore_noise={rng.random() < 0.8})))"])


def k_newapi(rng, steps):
    """API that OLD lacks.  About half the cases compare bit_packed=True with OLD's samples packed in
    stim's layout (d = 2, same seed: _bp/_bpi); the others are new_only (native compared with pure):
    method="dem"/"tableau", bit_packed for other dimensions or with odd values, Circuit.building."""
    from interp import lit
    if rng.random() < 0.5:
        n, nops = size_choice(rng)
        new_circuit(rng, steps, "c0", n, 2, nops)
        steps.append(["let", "p0", "Program(c0)"])
        for _ in range(rng.randint(1, 5)):
            meth = rng.choice(("sample_measurements", "sample_detectors", "iter_measurements", "iter_detectors"))
            shots = shots_value(rng, 0.05)
            if huge(shots):
                shots = 3
            parts = [lit(shots)]
            if rng.random() < 0.4:
                parts.append(f"chunk_size={lit(chunk_value(rng))}")
            if rng.random() < 0.3:
                parts.append(f"dtype={lit(rng.choice(('int8', 'int64', 'auto', 'uint8')))}")
            fn = "_bpi" if meth.startswith("iter") else "_bp"
            steps.append(["show", f"{fn}(p0, {meth!r}, {', '.join(parts)})"])
            if rng.random() < 0.25:
                user_draw(rng, steps)
        return False
    d = pick_d(rng)
    n, nops = size_choice(rng)
    new_circuit(rng, steps, "c0", n, d, nops, magic=False)
    steps.append(["let", "p0", "Program(c0)"])
    small = nops <= 45
    for i in range(rng.randint(1, 6)):
        shots = shots_value(rng, 0.05)
        if huge(shots):
            shots = 3
        bp = rng.choice((False, True, True, False, 1, "yes", None))
        r = rng.random()
        if r < 0.3:
            m = rng.choice(("dem", "frame", "dem", "DEM", "tableau", None))
            steps.append(["call", f"r{i}", "p0", "sample_detectors", [shots], dict(sampler_kwargs(rng, 0.05), method=m, bit_packed=bp), None])
        elif r < 0.5:
            m = rng.choice(("tableau", "frame", "tableau", "dem"))
            if m == "tableau" and isinstance(shots, int) and shots > (64 if small else 8):
                shots = 8
            steps.append(["call", f"r{i}", "p0", "sample_measurements", [shots], dict(sampler_kwargs(rng, 0.05), method=m, bit_packed=bp), None])
        elif r < 0.65:
            m = rng.choice(("dem", "frame", "tableau"))
            steps.append(["call", None, "p0", "iter_detectors", [shots], dict(sampler_kwargs(rng, 0.05), method=m, bit_packed=bp), rng.choice(("list", "next"))])
        elif r < 0.75:
            steps.append(["call", None, "p0", "iter_measurements", [shots], dict(sampler_kwargs(rng, 0.05), bit_packed=bp), rng.choice(("list", "next"))])
        elif r < 0.85:
            steps.append(["show", f"_bld(c0, {rng.choice(('H', 'X', 'M', 'P'))!r}, {rng.randrange(n)})"])
            steps.append(["let", "p0", "Program(c0)"])
        elif r < 0.93:
            user_draw(rng, steps)
        else:
            steps.append(["seed", rng.randrange(2 ** 32)])
    return True


def k_threads(rng, steps):
    """Race unseeded calls on one Program, with a separate serial Program as a control."""
    n, d = rng.randint(2, 5), rng.choice((2, 3, 5, 7))
    steps.append(["let", "c0", f"Circuit({n}, {d})"])
    gates = CircuitGen(rng, "c0", n, d, magic=False)
    for _ in range(rng.randint(1, 5)):
        gates.gate(rng.choice(("X", "X_INV", "P", "Z")), gates.q())
        gates.gate(rng.choice(TWO_Q), *rng.sample(range(n), 2))
    # Basis-state references leave only the frame seed order to the scheduler. Include
    # random references on warmed detector calls, which replay their Python draws.
    random_ref = rng.random() < 0.3
    if random_ref:
        gates.gate("H", 0)
    gates.gate("N1", 0, kwargs={"prob": rng.choice((0.01, 0.15, 0.5))})
    gates.gate("N2", 0, 1, {"prob": 0.1})
    gates.gate("M", list(range(n)), method="add_gates")
    gates.gate("DETECTOR", kwargs={"expr": "rec[-1]"})
    gates.gate("LOGICAL_OBSERVABLE", kwargs={"expr": "rec[-2]"})
    steps.extend(gates.steps)
    steps.extend([["let", "p0", "Program(c0)"], ["let", "p1", "Program(copy.deepcopy(c0))"]])
    if random_ref or rng.random() < 0.5:
        for program in ("p0", "p1"):
            for _ in range(2):
                steps.append(["call", None, program, "sample_detectors", [3], {}, None])
    for _ in range(2):
        count = rng.randint(2, 4)
        method = rng.choice(("sample_", "iter_")) + ("detectors" if random_ref else rng.choice(("measurements", "detectors")))
        shots = rng.choice((0, 1, 7, 63, 64, 65, 129, 257))
        kw = {"chunk_size": rng.choice((7, 32, 64, 129)), "dtype": rng.choice(("auto", "int64", "uint8"))}
        seed = rng.randrange(2 ** 32)
        steps.append(["seed", seed])
        for i in range(count):
            steps.append(["call", f"r{i}", "p1", method, [shots], kw, "list" if method.startswith("iter") else None])
        rows = ", ".join(f"r{i}" for i in range(count))
        steps.append(["show", f"sorted([{rows}], key=pickle.dumps)"])
        steps.append(["show", "(p1.measurement_results, p1.stabilizer_tableau, str(p1.circuits[0]))"])
        steps.append(["seed", seed])
        steps.append(["call", None, "p0", method, [shots], kw, ["threads", count]])
        steps.append(["show", "(p0.measurement_results, p0.stabilizer_tableau, str(c0))"])
    steps.append(["seed", rng.randrange(2 ** 32)])
    steps.append(["call", None, "p0", "sample_measurements", [17], {}, None])


GEN = {"sample": k_sample, "simulate": k_simulate, "build": k_build, "text": k_text, "invalid": k_invalid,
       "mutate": k_mutate, "tableau": k_tableau, "misc": k_misc, "cirq": k_cirq, "copy": k_copy,
       "newapi": k_newapi, "threads": k_threads}


def make_case(seed: int, kind: str | None = None) -> dict:
    rng = random.Random(seed)
    kind = kind or _pick_kind(rng)
    steps = [["seed", rng.randrange(2 ** 32)]]
    new_only = False
    if kind == "sample":
        k_sample(rng, steps, invalid=0.08 if rng.random() < 0.3 else 0.0)
    else:
        new_only = GEN[kind](rng, steps) is True
    case = {"seed": seed, "kind": kind, "fresh": rng.random() < 0.02, "steps": steps}
    if new_only:
        case["new_only"] = True
    return case


if __name__ == "__main__":
    import json
    import sys
    for s in sys.argv[1:]:
        print(json.dumps(make_case(int(s)), indent=1))

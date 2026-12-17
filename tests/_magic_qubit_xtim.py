"""
Test support for comparing `sdim.magic` at q = 2 with xtim. Not part of the sdim package.

xtim's xdem export with `provenance=True` names, for every error line, the circuit faults it holds as
`INSTRUCTION qubits pauli @<source line>#<step>`. The circuits are written with `sdim.stim_io.to_stim`,
which puts one sdim instruction on each line, so source line k is instruction k - 1 of the sdim circuit.
The sdim law of a set of lines is the law of one fault of each line, taken from the unmerged model's
unit rows. Laws are compared as point sets of shifts from the noiseless values, detectors then
observables, which is the order of both tools.
"""
from __future__ import annotations

import re

from sdim import magic

_LOC = re.compile(r"^\s*(\S+)\s+([\d,]+)\s+([IXYZ]+)\s+@(\d+)#(\d+)\s+p=(\S+)\s*$")
_PAULI = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}


def parse_xdem(text: str) -> tuple:
    """(number of error lines, {line: [(instruction, ((qubit, x, z), ...))]}) of an xdem text with provenance."""
    n_lines = 0
    prov: dict = {}
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("error("):
            n_lines += 1
        elif s.startswith("# provenance line "):
            head, _, body = s[len("# provenance line "):].partition(":")
            locs = []
            for part in body.split("|"):
                m = _LOC.match(part)
                if m is None:
                    continue
                qubits = [int(q) for q in m.group(2).split(",")]
                paulis = m.group(3)
                if len(paulis) != len(qubits):
                    continue
                locs.append((int(m.group(4)) - 1, tuple((q, *_PAULI[p]) for q, p in zip(qubits, paulis))))
            prov[int(head)] = locs
    return n_lines, prov


class SdimLaws:
    """The laws of sets of xtim lines, computed by sdim from the representative faults of the lines."""

    def __init__(self, circuit, prov: dict):
        self.model = magic.model(circuit, merge=False)
        model = self.model
        self.rows = {(int(g), int(q), int(k)): r
                     for r, (g, q, k) in enumerate(zip(model.fault_gate, model.fault_qudit, model.fault_kind))}
        self.gate_of = {int(i): g for g, i in enumerate(model.noise_instruction.tolist())}
        self.prov = prov
        self.n = model.analysis.num_targets

    def totals(self, faults) -> tuple:
        """(F, T) mod 2 of faults [(instruction, ((qubit, x, z), ...))]."""
        F, T = {}, {}
        for instruction, pauli in faults:
            gate = self.gate_of[instruction]
            for q, x, z in pauli:
                for kind, c in ((0, x), (1, z)):
                    r = self.rows.get((gate, q, kind))
                    if r is None or not c:
                        continue
                    for j in self.model.f(r):
                        F[j] = F.get(j, 0) ^ 1
                    for g in self.model.tau(r):
                        T[g] = T.get(g, 0) ^ 1
        return {j: 1 for j, v in F.items() if v}, {g: 1 for g, v in T.items() if v}

    def law_of_faults(self, faults) -> tuple:
        law = self.model.analysis.law(*self.totals(faults))
        return canonical(law.offset.keys(), [row.keys() for row in law.basis])

    def law_of_lines(self, lines) -> tuple:
        return self.law_of_faults([self.prov[i][0] for i in lines])


def canonical(offset, basis) -> tuple:
    """(offset, basis) of a coset of F_2^n as frozensets: the basis in reduced row echelon form, the offset reduced by it."""
    pivots: dict = {}
    for row in basis:
        row = set(row)
        for p, prow in pivots.items():
            if p in row:
                row ^= prow
        if not row:
            continue
        p = min(row)
        for q in pivots:
            if p in pivots[q]:
                pivots[q] ^= row
        pivots[p] = row
    off = set(offset)
    for p, row in pivots.items():
        if p in off:
            off ^= row
    return frozenset(off), frozenset(frozenset(row) for row in pivots.values())


def xtim_canonical(law: dict) -> tuple:
    """`canonical` of a law that xtim returned: `offset` and `coins` as 0/1 lists."""
    offset = [j for j, v in enumerate(law["offset"]) if v]
    coins = [[j for j, v in enumerate(row) if v] for row in law["coins"]]
    return canonical(offset, coins)

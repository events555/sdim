"""
Reference code for the chain form of the extended detector error model (section 15 of
sdim/tableau/MAGIC.md). Test support, not part of the sdim package.

The input is the per-axis form of a model: for every axis g its sign sigma_g, phase b_g, rows
img_g and kappa_g, and for every unit fault its rows f and tau over all later axes. The chain form
keeps the same law with rows whose size does not grow with the number of later T gates:

- chains: the T gates of one qudit in circuit order, cut at every RESET of the qudit. The parent
  of an axis is the previous axis of its chain;
- chain rows: rho_g = tau_g - tau_parent(g) and kappa~_g = kappa_g - kappa_parent(g), so that
  tau_g and kappa_g are prefix sums along the chain;
- runs: maximal stretches of consecutive axes of a chain with equal img, kappa and b. The terms of
  a run with one total T add up to W (= sum of the signs of the run) times the term of one axis;
- pieces: the total of a chain is constant between the positions where the summed chain rows of
  the fired faults are not zero. A piece reads only the runs it cuts at its ends and the runs
  inside it whose W is not zero mod d;
- private columns: a gauge column that only one chain row kappa~_h has. The change of gauge
  coordinates u'_k = kappa_h . u at that column makes every kappa row short: kappa_g is then
  e_k plus the chain rows after h, for h the last axis with a private column before g.

Everything is a Python integer mod d, so the code runs unchanged at d = 2147483629.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

from . import _magic_sparse as sparse


def chain_parents(axis_qudit, axis_instruction, reset_instructions) -> list:
    """
    The parent of each axis: the previous axis on the same qudit with no RESET of it in between.

    Args:
        axis_qudit (list): The qudit of each axis.
        axis_instruction (list): The instruction index of each axis, increasing.
        reset_instructions (dict): {qudit: sorted instruction indices of its RESETs}.

    Returns:
        list: parent[g], or -1 for the first axis of a chain.
    """
    last: dict = {}
    parent = []
    for q, at in zip(axis_qudit, axis_instruction):
        p = last.get(q, -1)
        if p >= 0:
            resets = reset_instructions.get(q, [])
            i = bisect_right(resets, axis_instruction[p])
            if i < len(resets) and resets[i] < at:
                p = -1
        parent.append(p)
        last[q] = len(parent) - 1
    return parent


class ChainForm:
    """
    The chain form of a per-axis model, and the law of a fault set computed from it alone.

    Args:
        d (int): The dimension.
        n_targets (int): Number of detectors and observables.
        sign, b, img, kappa: Per axis: sigma_g, b_g, {target: value}, {gauge column: value}.
        parent (list): The parent of each axis, -1 for none.
        rows (list): Per unit fault, (f, tau) with tau over all later axes.
    """

    def __init__(self, d, n_targets, sign, b, img, kappa, parent, rows):
        self.d, self.n = d, n_targets
        self.lam = sparse.lam(d)
        self.sign, self.b, self.img = list(sign), [x % d for x in b], [dict(r) for r in img]
        n_axes = len(sign)
        self.parent = list(parent)
        child = [-1] * n_axes
        for g, p in enumerate(parent):
            if p >= 0:
                assert child[p] == -1 and p < g
                child[p] = g
        self.child = child
        # Chains in order, and the position of every axis in its chain.
        self.chains, self.chain_of, self.pos = [], [0] * n_axes, [0] * n_axes
        for g in range(n_axes):
            if parent[g] < 0:
                chain, h = [], g
                while h >= 0:
                    self.chain_of[h], self.pos[h] = len(self.chains), len(chain)
                    chain.append(h)
                    h = child[h]
                self.chains.append(chain)
        # Chain rows.
        self.kappa_chain = []
        for g in range(n_axes):
            row = dict(kappa[g])
            if parent[g] >= 0:
                sparse.dict_add(row, kappa[parent[g]], -1, d)
            self.kappa_chain.append(row)
        self.f = [dict(f) for f, _ in rows]
        self.rho = []
        for _, tau in rows:
            row: dict = {}
            for g, t in tau.items():
                sparse.dict_add(row, {g: t}, 1, d)
                if child[g] >= 0:
                    sparse.dict_add(row, {child[g]: t}, -1, d)
            self.rho.append(row)
        # The true kappa rows, rebuilt from the chain rows, and the runs of equal axes.
        true_kappa = [None] * n_axes
        for chain in self.chains:
            acc: dict = {}
            for g in chain:
                sparse.dict_add(acc, self.kappa_chain[g], 1, d)
                true_kappa[g] = dict(acc)
        assert all(true_kappa[g] == {k: v % d for k, v in kappa[g].items() if v % d} for g in range(n_axes))
        self.run_of = [0] * n_axes
        self.runs = []                              # (chain, first position, end position)
        for c, chain in enumerate(self.chains):
            start = 0
            for i in range(1, len(chain) + 1):
                if i == len(chain) or (self.img[chain[i]], true_kappa[chain[i]], self.b[chain[i]]) != (
                        self.img[chain[i - 1]], true_kappa[chain[i - 1]], self.b[chain[i - 1]]):
                    for h in chain[start:i]:
                        self.run_of[h] = len(self.runs)
                    self.runs.append((c, start, i))
                    start = i
        # Prefix sums of the signs along each chain, and the runs with a net sign that is not 0 mod d.
        self.sign_sum = []
        for chain in self.chains:
            acc, out = 0, [0]
            for g in chain:
                acc += self.sign[g]
                out.append(acc)
            self.sign_sum.append(out)
        self.net_runs = [[] for _ in self.chains]
        for r, (c, a, e) in enumerate(self.runs):
            w = self.sign_sum[c][e] - self.sign_sum[c][a]
            if w % d and self.img[self.chains[c][a]]:
                self.net_runs[c].append(a)
        # Private columns and the short kappa rows in the new coordinates.
        holders: dict = {}
        for g, row in enumerate(self.kappa_chain):
            for k in row:
                holders.setdefault(k, []).append(g)
        private = {}
        for k in sorted(holders):
            if len(holders[k]) == 1:
                private.setdefault(holders[k][0], k)
        self.private = private
        self.kappa_new = [None] * n_axes
        for chain in self.chains:
            acc: dict = {}
            for g in chain:
                if g in private:
                    acc = {private[g]: 1}
                else:
                    sparse.dict_add(acc, self.kappa_chain[g], 1, d)
                self.kappa_new[g] = dict(acc)

    # ---------------------------------------------------------------- per shot
    def chain_totals(self, faults) -> tuple:
        """(F, R): the sums of the rows f and of the chain rows rho of the faults [(row, coefficient)]."""
        F, R = {}, {}
        for r, c in faults:
            sparse.dict_add(F, self.f[r], c, self.d)
            sparse.dict_add(R, self.rho[r], c, self.d)
        return F, R

    def terms(self, R) -> list:
        """
        The effective axes of the chain totals R: (representative axis, weight W, total A).

        The law is that of the per-axis model with sum_g sigma_g T_g (...) replaced by the sum of
        W A (...) over these terms, the (...) read at the representative axis.
        """
        d = self.d
        by_chain: dict = {}
        for g, v in R.items():
            by_chain.setdefault(self.chain_of[g], []).append((self.pos[g], v))
        out = []
        for c, entries in by_chain.items():
            entries.sort()
            chain, sums = self.chains[c], self.sign_sum[c]
            total = 0
            for i, (a, v) in enumerate(entries):
                total = (total + v) % d
                end = entries[i + 1][0] if i + 1 < len(entries) else len(chain)
                if total == 0 or a == end:
                    continue
                first_run, last_run = self.run_of[chain[a]], self.run_of[chain[end - 1]]
                if first_run == last_run:
                    out.append((chain[a], sums[end] - sums[a], total))
                    continue
                _, _, run_end = self.runs[first_run]
                out.append((chain[a], sums[run_end] - sums[a], total))
                _, last_start, _ = self.runs[last_run]
                net = self.net_runs[c]
                for start in net[bisect_left(net, run_end):bisect_left(net, last_start)]:
                    _, s, e = self.runs[self.run_of[chain[start]]]
                    out.append((chain[s], sums[e] - sums[s], total))
                out.append((chain[last_start], sums[end] - sums[last_start], total))
        return [(g, w % d, t) for g, w, t in out if w % d and self.img[g]]

    def law(self, faults) -> tuple:
        """The law of the fault set [(row, coefficient)] as (offset, basis) in canonical form."""
        d, lam, inv2 = self.d, self.lam, (self.d + 1) // 2
        F, R = self.chain_totals(faults)
        offset = dict(F)
        coins: dict = {}
        for g, w, t in self.terms(R):
            scale = lam * w * t % d
            sparse.dict_add(offset, self.img[g], scale * (t * inv2 + self.b[g]), d)
            for k, y in self.kappa_new[g].items():
                sparse.dict_add(coins.setdefault(k, {}), self.img[g], scale * y, d)
        basis = sparse.row_reduce([row for row in coins.values() if row], d)
        for row in basis:
            pivot = min(row)
            if offset.get(pivot):
                sparse.dict_add(offset, row, -offset[pivot], d)
        return offset, basis

    def sample(self, faults, coins: dict) -> dict:
        """One outcome of the fault set with the given coins u' (new coordinates), equation (6.4) on the terms."""
        d, lam, inv2 = self.d, self.lam, (self.d + 1) // 2
        F, R = self.chain_totals(faults)
        x = dict(F)
        for g, w, t in self.terms(R):
            j = (self.b[g] + sum(y * coins.get(k, 0) for k, y in self.kappa_new[g].items())) % d
            sparse.dict_add(x, self.img[g], lam * w * t % d * ((t * inv2 + j) % d), d)
        return x

    def sizes(self) -> dict:
        """The numbers of entries of the per-axis and the chain form."""
        return dict(rho=sum(map(len, self.rho)), kappa_chain=sum(map(len, self.kappa_chain)),
                    kappa_new=sum(map(len, self.kappa_new)))


def from_model(model, circuit) -> ChainForm:
    """The chain form of a `sdim.magic.MagicModel` built with merge=False, from its per-axis rows."""
    an = model.analysis
    resets: dict = {}
    n = circuit.num_qudits
    for i, instr in enumerate(circuit.operations):
        if instr.name == "RESET":
            resets.setdefault(instr.qudit_index % n, []).append(i)
    parent = chain_parents([int(q) for q in an.axis_qudit], [int(i) for i in an.axis_instruction], resets)
    rows = [(model.f(r), model.tau(r)) for r in range(model.num_rows)]
    return ChainForm(an.dimension, an.num_targets, an.axis_sign.tolist(), an.axis_phase.tolist(),
                     [an.img(g) for g in range(an.num_axes)], [an.kappa(g) for g in range(an.num_axes)], parent, rows)

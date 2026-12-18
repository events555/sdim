"""
The law of a fault set with post-selection, as xtim's `XdemLaw` (`docs/xdem.md`, section 3.1).

The outcomes of a fault set are uniform on offset + span(basis) over F_q (section 6 of
`sdim/tableau/MAGIC.md`). Post-selection keeps the outcomes whose masked detectors are 0, which is
an affine subspace again, so every quantity below is exact: an acceptance q**-k or 0, and
observable marginals in {0, 1 - 1/q, 1}.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["MagicLaw"]


class MagicLaw(NamedTuple):
    """
    The law of one fault set with post-selection on a set of detectors.

    The first two fields are those of `sdim.magic.CosetLaw`. At q = 2 the others are the fields of
    xtim's `XdemLaw`, with the observable marginals Pr(L_k = 1 | accepted); at a prime q they are
    Pr(L_k != 0 | accepted).

    Attributes:
        offset (dict): The offset of the law, {target: value}, canonical.
        basis (list): The basis of its coin space, canonical.
        acceptance (float): Pr(every masked detector is 0): q**-k when the offset on the mask lies
            in the span of the coin vectors restricted to the mask (k the dimension of that span),
            else 0. 1.0 for an empty mask.
        observable_marginals (np.ndarray): float64, per observable, Pr(L_k != 0 | accepted): 1 - 1/q
            when the accepted outcomes leave it open, else 0 or 1. NaN when the acceptance is 0.
        p_observables_all_zero (float): Pr(every observable is 0 | accepted). NaN when the
            acceptance is 0.
        accepted_rank (int): k, the dimension of the span on the mask, or -1 when the acceptance
            is 0 (for an exact acceptance at large q, where q**-k underflows).
    """

    offset: dict
    basis: list
    acceptance: float
    observable_marginals: np.ndarray
    p_observables_all_zero: float
    accepted_rank: int


def _add(target: dict, source: dict, scale: int, d: int) -> None:
    scale %= d
    if not scale:
        return
    for t, y in source.items():
        y = (target.get(t, 0) + scale * y) % d
        if y:
            target[t] = y
        else:
            target.pop(t, None)


def postselected(law, d: int, n_det: int, n_obs: int, mask) -> MagicLaw:
    """
    The `MagicLaw` of a `CosetLaw` with the detectors of `mask` post-selected on 0.

    The coin vectors are brought to reduced row echelon form with the masked detectors first,
    then the observables, then the other detectors. The rows with a pivot on the mask span the
    projection on the mask; the others vanish there and span the accepted directions, of which
    the rows with a pivot on an observable give the observables' open directions.
    """
    from .magic import _row_reduce
    mask = sorted({int(j) for j in mask})
    for j in mask:
        if not 0 <= j < n_det:
            raise ValueError(f"postselect names detector {j}, but the model has detectors 0 .. {n_det - 1}")
    masked = set(mask)
    order = mask + list(range(n_det, n_det + n_obs)) + [j for j in range(n_det) if j not in masked]
    label = {t: i for i, t in enumerate(order)}
    n_mask = len(mask)
    rows = _row_reduce([{label[t]: y for t, y in row.items()} for row in law.basis], d)
    on_mask = [row for row in rows if min(row) < n_mask]
    accepted_dirs = [row for row in rows if min(row) >= n_mask]
    # An accepted point: offset + k with k a combination of the rows on the mask that cancels it there.
    point = {label[t]: y for t, y in law.offset.items()}
    for row in on_mask:
        p = min(row)
        if point.get(p, 0):
            _add(point, row, -point[p], d)
    no = n_obs
    if any(i < n_mask for i in point):
        nan = float("nan")
        return MagicLaw(law.offset, law.basis, 0.0, np.full(no, nan), nan, -1)
    acceptance = float(d) ** -len(on_mask)
    obs_rows = [row for row in accepted_dirs if min(row) < n_mask + no]
    open_obs = set()
    for row in obs_rows:
        for i in row:
            if n_mask <= i < n_mask + no:
                open_obs.add(i - n_mask)
    marginals = np.empty(no, dtype=np.float64)
    for k in range(no):
        if k in open_obs:
            marginals[k] = 1.0 - 1.0 / d
        else:
            marginals[k] = 1.0 if point.get(n_mask + k, 0) else 0.0
    # Pr(all observables 0 | accepted): the observable part of the point must reduce to 0.
    rest = {i: y for i, y in point.items() if n_mask <= i < n_mask + no}
    for row in obs_rows:
        p = min(row)
        if rest.get(p, 0):
            _add(rest, {i: y for i, y in row.items() if n_mask <= i < n_mask + no}, -rest[p], d)
    all_zero = 0.0 if rest else float(d) ** -len(obs_rows)
    return MagicLaw(law.offset, law.basis, acceptance, marginals, all_zero, len(on_mask))

"""
Odd-d discrete Wigner function as a sampler (Gross 2006; Veitch et al. 2012; Mari-Eisert 2012).
1. A phase-space point per shot reproduces Clifford circuits with mid-circuit measurement exactly.
2. Noisy magic states: how much noise makes them Wigner-positive (exactly samplable), and what
   the sign-weighted (quasi-probability) cost per clean T state is.
"""
import itertools, sys
import numpy as np
sys.path.insert(0, "plans/prototypes")
from qudit_xdem_check import make

def phase_ops(d):
    w = np.exp(2j * np.pi / d)
    A = np.zeros((d, d, d, d), dtype=complex)                  # A[q, p] = sum_y w^(2py) |q+y><q-y|
    for q in range(d):
        for p in range(d):
            for y in range(d):
                A[q, p, (q + y) % d, (q - y) % d] += w ** (2 * p * y)
    return A

def wigner(rho, A, d):
    return np.real(np.einsum("qpij,ji->qp", A, rho)) / d

def point_map_1(U, A, d):
    """The permutation of phase points a single-qudit Clifford induces: U A_u U^dag = A_map[u]."""
    m = {}
    for q in range(d):
        for p in range(d):
            M = U @ A[q, p] @ U.conj().T
            hit = [(a, b) for a in range(d) for b in range(d) if np.allclose(M, A[a, b], atol=1e-9)]
            assert len(hit) == 1, "not a Clifford"
            m[(q, p)] = hit[0]
    return m

rng = np.random.default_rng(3)
print("1. Phase-point sampler vs exact statevector, random Clifford circuits with mid-circuit measurement")
for d in (3, 5):
    w, X, Z, H, P, T = make(d)
    A = phase_ops(d)
    maps = {"H": point_map_1(H, A, d), "P": point_map_1(P, A, d), "X": point_map_1(X, A, d), "Z": point_map_1(Z, A, d)}
    mats = {"H": H, "P": P, "X": X, "Z": Z}
    n, shots = 3, 200_000
    worst = 0.0
    for trial in range(4):
        ops = []
        for _ in range(14):
            r = rng.integers(7)
            if r < 4: ops.append((["H", "P", "X", "Z"][r], int(rng.integers(n))))
            elif r < 6:
                c, t = rng.choice(n, 2, replace=False); ops.append(("CNOT", int(c), int(t)))
            else: ops.append(("M", int(rng.integers(n))))
        ops += [("M", q) for q in range(n)]
        n_meas = sum(o[0] == "M" for o in ops)
        # exact: branch over outcomes
        exact = {}
        def run(psi, i, rec, pr):
            while i < len(ops):
                o = ops[i]
                if o[0] == "M":
                    q = o[1]
                    for k in range(d):
                        sl = [slice(None)] * n; sl[q] = k
                        pk = float(np.sum(np.abs(psi[tuple(sl)]) ** 2))
                        if pk > 1e-12:
                            nxt = np.zeros_like(psi); nxt[tuple(sl)] = psi[tuple(sl)] / np.sqrt(pk)
                            run(nxt, i + 1, rec + (k,), pr * pk)
                    return
                if o[0] == "CNOT":
                    c, t = o[1], o[2]
                    m = np.moveaxis(psi, (c, t), (0, 1)); res = np.empty_like(m)
                    for j in range(d): res[j] = np.roll(m[j], j, axis=0)
                    psi = np.moveaxis(res, (0, 1), (c, t))
                else:
                    psi = np.moveaxis(np.tensordot(mats[o[0]], psi, axes=([1], [o[1]])), 0, o[1])
                i += 1
            exact[rec] = exact.get(rec, 0) + pr
        psi0 = np.zeros((d,) * n, dtype=complex); psi0[(0,) * n] = 1
        run(psi0, 0, (), 1.0)
        # sampler: q = 0 and p uniform for |0>; gates move the point; M reads q and redraws p
        q = np.zeros((shots, n), dtype=np.int64); p = rng.integers(d, size=(shots, n))
        tabs = {g: (np.array([[maps[g][(a, b)][0] for b in range(d)] for a in range(d)]),
                    np.array([[maps[g][(a, b)][1] for b in range(d)] for a in range(d)])) for g in maps}
        recs = []
        for o in ops:
            if o[0] == "M":
                recs.append(q[:, o[1]].copy()); p[:, o[1]] = rng.integers(d, size=shots)
            elif o[0] == "CNOT":
                c, t = o[1], o[2]
                q[:, t] = (q[:, t] + q[:, c]) % d; p[:, c] = (p[:, c] - p[:, t]) % d
            else:
                tq, tp = tabs[o[0]]; a, b = q[:, o[1]].copy(), p[:, o[1]].copy()
                q[:, o[1]], p[:, o[1]] = tq[a, b], tp[a, b]
        recs = np.stack(recs, axis=1)
        keys, counts = np.unique(recs, axis=0, return_counts=True)
        emp = {tuple(int(x) for x in k): c / shots for k, c in zip(keys, counts)}
        support_ok = set(emp) <= set(exact)
        tv = 0.5 * sum(abs(emp.get(k, 0) - exact.get(k, 0)) for k in set(emp) | set(exact))
        expected = 0.5 * sum(np.sqrt(v * (1 - v) / shots) for v in exact.values()) * np.sqrt(2 / np.pi)
        worst = max(worst, tv / max(expected, 1e-12))
        assert support_ok
    print(f"   d={d}: 4 random circuits, every sampled record has nonzero exact probability; "
          f"total-variation distance at most {worst:.2f}x the shot-noise expectation")

print("\n2. The qudit T state |T> = T|+>: Wigner negativity and the noise that removes it")
for d in (3, 5, 7):
    w, X, Z, H, P, T = make(d)
    A = phase_ops(d)
    plus = np.ones(d) / np.sqrt(d); t = T @ plus
    rho = np.outer(t, t.conj())
    W = wigner(rho, A, d)
    neg = np.abs(W).sum()
    # depolarizing: (1 - eps) rho + eps I/d has W = (1 - eps) W + eps / d^2; positive when eps >= eps*
    wmin = W.min()
    eps_star = -wmin / (1 / d ** 2 - wmin)
    print(f"   d={d}: sum|W| = {neg:.4f} (mana {np.log(neg):.3f}); sign-weighted sampling costs a factor "
          f"{neg ** 2:.2f} in shots per T state; Wigner-positive once depolarized by eps >= {eps_star:.3f}")

print("\n3. Sign-weighted sampling of a clean T state through a Clifford circuit (d = 3)")
d = 3
w, X, Z, H, P, T = make(d); A = phase_ops(d)
plus = np.ones(d) / np.sqrt(d); t = T @ plus
W = wigner(np.outer(t, t.conj()), A, d)
M = np.abs(W).sum()
# circuit: |T> on qudit 0, |0> on qudit 1; H 0; CNOT 0->1; P 1; H 1; measure both
maps = {"H": point_map_1(H, A, d), "P": point_map_1(P, A, d)}
psi = np.kron(t, np.eye(d)[0]).reshape(d, d)
psi = np.tensordot(H, psi, axes=([1], [0]))
res = np.empty_like(psi)
for j in range(d): res[j] = np.roll(psi[j], j, axis=0)
psi = res
psi = (P @ psi.T).T; psi = (H @ psi.T).T
exact = np.abs(psi) ** 2
shots = 400_000
flat = rng.choice(d * d, size=shots, p=(np.abs(W) / M).ravel())
q0, p0 = flat // d, flat % d
sign = np.sign(W)[q0, p0]
q1 = np.zeros(shots, dtype=np.int64); p1 = rng.integers(d, size=shots)
def ap(g, q, p):
    tq = np.array([[maps[g][(a, b)][0] for b in range(d)] for a in range(d)])
    tp = np.array([[maps[g][(a, b)][1] for b in range(d)] for a in range(d)])
    return tq[q, p], tp[q, p]
q0, p0 = ap("H", q0, p0)
q1 = (q1 + q0) % d; p0 = (p0 - p1) % d
q1, p1 = ap("P", q1, p1); q1, p1 = ap("H", q1, p1)
est = np.zeros((d, d)); np.add.at(est, (q0, q1), sign * M / shots)
err = np.abs(est - exact).max()
print(f"   negativity M = {M:.3f}; largest error of the estimated outcome probabilities {err:.4f} "
      f"(shot noise about {M / np.sqrt(shots) * 0.5:.4f})")

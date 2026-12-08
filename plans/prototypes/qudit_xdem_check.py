"""
Brute-force feasibility check: does the premise of Kim's extended DEM (arXiv 2612.09313) hold
for qudit T gates?  Statevector only, no sdim.

Claim tested: in a qudit Clifford+T circuit whose T-type rotations commute and whose detectors
and observables are deterministic without noise, EVERY set of Pauli faults leaves the joint law
of the detectors and observables uniform on a coset of a subgroup of Z_d^n (the law of a
stabilizer state), although the circuit state is a magic state.
"""
import itertools, sys
import numpy as np

def make(d):
    w = np.exp(2j * np.pi / d)
    X = np.roll(np.eye(d), 1, axis=0)                       # X|k> = |k+1>
    Z = np.diag(w ** np.arange(d))
    H = np.array([[w ** (j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)
    P = np.diag([w ** (k * (k - 1) // 2) for k in range(d)])
    if d == 3:
        xi = np.exp(2j * np.pi / 9)
        T = np.diag([1, xi, xi ** -1])                      # the qutrit T gate (ninth roots of unity)
    else:
        inv6 = pow(6, -1, d)
        T = np.diag([w ** (k ** 3 * inv6 % d) for k in range(d)])   # Howard-Vala cubic phase gate
    return w, X, Z, H, P, T

def pauli_label(M, X, Z, d):
    """(a, b) if M is proportional to X^a Z^b, else None."""
    hits = []
    for a in range(d):
        for b in range(d):
            Pm = np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)
            if abs(abs(np.trace(Pm.conj().T @ M)) / d - 1) < 1e-9:
                hits.append((a, b))
    return hits[0] if len(hits) == 1 else None

def kron(*ms):
    out = np.eye(1)
    for m in ms: out = np.kron(out, m)
    return out

def is_clifford(G, paulis):
    return all(is_pauli_n(G @ Pm @ G.conj().T, paulis) for Pm in paulis[1:])

def is_pauli_n(M, paulis):
    dim = M.shape[0]
    return sum(abs(abs(np.trace(Pm.conj().T @ M)) / dim - 1) < 1e-9 for Pm in paulis) == 1

# ---------------------------------------------------------------- 1. the Clifford hierarchy
print("1. A Pauli pushed through a qudit T / CCZ gate is a Pauli times a Clifford (third level)")
for d in (3, 5, 7):
    w, X, Z, H, P, T = make(d)
    one = [np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b) for a in range(d) for b in range(d)]
    ok = all(is_clifford(T @ Pm @ T.conj().T, one) for Pm in one[1:])
    notc = not is_clifford(T, one)
    print(f"   d={d}: T is not Clifford: {notc};  T (X^a Z^b) T^dag is Clifford for all a, b: {ok}")
for d in (5,):
    w, X, Z, H, P, T = make(d)
    ks = np.array(list(itertools.product(range(d), repeat=3)))
    CCZ = np.diag(w ** (ks[:, 0] * ks[:, 1] * ks[:, 2] % d))
    I = np.eye(d)
    gens = [kron(X, I, I), kron(Z, I, I), kron(I, X, I), kron(I, Z, I), kron(I, I, X), kron(I, I, Z)]
    def conj_is_pauli(G):
        # G maps every generator to a single Pauli (up to phase): test via G g G^dag having one Pauli overlap
        for g in gens:
            M = G @ g @ G.conj().T
            cnt = 0
            for e in itertools.product(range(d), repeat=6):
                Pm = kron(*[np.linalg.matrix_power(X, e[2 * i]) @ np.linalg.matrix_power(Z, e[2 * i + 1]) for i in range(3)])
                if abs(abs(np.vdot(Pm, M)) / d ** 3 - 1) < 1e-9: cnt += 1
            if cnt != 1: return False
        return True
    G = CCZ @ kron(X, I, I) @ CCZ.conj().T
    print(f"   d={d}: CCZ = w^(k1 k2 k3) is not Clifford: {not conj_is_pauli(CCZ)};  CCZ X_1 CCZ^dag is Clifford: {conj_is_pauli(G)}")

# ---------------------------------------------------------------- statevector helpers
class Sim:
    def __init__(self, d, n):
        self.d, self.n = d, n
        self.w, self.X, self.Z, self.H, self.P, self.T = make(d)
        self.psi = np.zeros((d,) * n, dtype=complex); self.psi[(0,) * n] = 1
    def one(self, U, q):
        self.psi = np.moveaxis(np.tensordot(U, self.psi, axes=([1], [q])), 0, q)
    def cnot(self, c, t, inv=False):
        d = self.d
        out = np.empty_like(self.psi)
        psi = np.moveaxis(self.psi, (c, t), (0, 1))
        res = np.empty_like(psi)
        for j in range(d):
            res[j] = np.roll(psi[j], (-j if inv else j), axis=0)
        self.psi = np.moveaxis(res, (0, 1), (c, t))
    def pauli(self, q, a, b):
        self.one(np.linalg.matrix_power(self.X, a) @ np.linalg.matrix_power(self.Z, b), q)
    def probs(self):
        return np.abs(self.psi) ** 2

def flat_on_coset(p, d, tol=1e-9):
    """p: array over Z_d^m. Returns (is uniform on a coset of a subgroup, dimension of it)."""
    pts = [idx for idx in itertools.product(range(d), repeat=p.ndim) if p[idx] > tol]
    vals = np.array([p[i] for i in pts])
    if abs(vals.max() - vals.min()) > 1e-7: return False, None
    k = np.log(len(pts)) / np.log(d)
    if abs(k - round(k)) > 1e-9: return False, None
    s0 = np.array(pts[0]); S = {tuple((np.array(x) - s0) % d) for x in pts}
    closed = all(tuple((np.array(x) + np.array(y)) % d) in S for x in S for y in S)
    return closed, int(round(k))

# ---------------------------------------------------------------- 2. a protocol with a magic output
# data 0, 1 in the magic state T(x)T sum_k |kk>; ancilla 2 checks (T X T^dag)^(x)2 (measured in X),
# ancilla 3 checks Z_0 Z_1^-1 (measured in Z); observable X_0 X_1 after undoing T (noiseless).
def protocol(d, faults=(), commuting=True):
    s = Sim(d, 4); T, Td, H, Hd = s.T, s.T.conj().T, s.H, s.H.conj().T
    step = 0
    def tick():
        nonlocal step
        for (st, q, a, b) in faults:
            if st == step: s.pauli(q, a, b)
        step += 1
    s.one(H, 0); s.cnot(0, 1); s.one(H, 2); tick()                 # 0: stabilizer state, ancillas ready
    s.one(T, 0); s.one(T, 1); tick()                               # 1: the magic state
    if not commuting:                                              # control: an H-conjugated T, axis X_0
        s.one(H, 0); s.one(T, 0); s.one(Hd, 0); tick()
        s.one(H, 0); s.one(Td, 0); s.one(Hd, 0); tick()
    s.one(Td, 0); s.one(Td, 1); tick()                             # 2
    s.cnot(2, 0); s.cnot(2, 1); tick()                             # 3: controlled-X from the ancilla
    s.one(T, 0); s.one(T, 1); tick()                               # 4
    s.cnot(0, 3); s.cnot(1, 3, inv=True); tick()                   # 5: Z-type check
    s.one(Td, 0); s.one(Td, 1)                                     # ideal inverse of the logical T, no noise
    for q in (0, 1, 2): s.one(Hd, q)                               # X-basis readout of 0, 1, 2
    p = s.probs()                                                  # axes: m0, m1, det_a, det_b
    out = np.zeros((d, d, d))                                      # (det_a, det_b, obs = m0 + m1)
    for m0 in range(d):
        for m1 in range(d):
            out[:, :, (m0 + m1) % d] += p[m0, m1]
    return out, step

print("\n2. Two-qudit magic state with a (T X T^dag)^2 check and a Z check; detectors (a, b) and observable X0X1")
rng = np.random.default_rng(0)
for d in (3, 5):
    for commuting in (True, False):
        base, nsteps = protocol(d, (), commuting)
        assert abs(base[0, 0, 0] - 1) < 1e-9, "noiseless outcome is not deterministic"
        sites = [(st, q) for st in range(nsteps) for q in range(4)]
        paulis = [(a, b) for a in range(d) for b in range(d) if (a, b) != (0, 0)]
        singles = [((st, q, a, b),) for (st, q) in sites for (a, b) in paulis]
        multi = []
        for _ in range(400 if d == 3 else 150):
            k = rng.integers(2, 4)
            pick = rng.choice(len(sites), size=k, replace=False)
            multi.append(tuple((*sites[i], *paulis[rng.integers(len(paulis))]) for i in pick))
        bad = 0; dims = {}
        for f in singles + multi:
            ok, k = flat_on_coset(protocol(d, f, commuting)[0], d)
            if not ok: bad += 1
            else: dims[k] = dims.get(k, 0) + 1
        kind = "commuting rotations    " if commuting else "non-commuting (control)"
        print(f"   d={d} {kind}: {len(singles)} single + {len(multi)} multi-fault sets; "
              f"law NOT uniform on a coset in {bad}; coset dimensions seen {dict(sorted(dims.items()))}")

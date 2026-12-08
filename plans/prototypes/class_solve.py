"""
Prototype: exact factorization of a qudit "class" Pauli channel into independent
subgroup mechanisms, generalizing xtim's dem_solve_channel (WHT -> log -> inverse WHT)
from Z_2 to Z_d.

A class channel on k coordinates (k = 2n: x_1, z_1, ..., x_n, z_n) gives each support
pattern S its total probability p_S, spread uniformly over the (d-1)^|S| exponent
vectors with that support. Its Fourier transform depends only on the support U of the
character: F(U) = sum_S p_S prod_{j in S & U} (-1/(d-1)).  At d = 2 this is the WHT.
"""
import itertools, math
import numpy as np

def subsets(k):
    return range(1 << k)

def class_transform(p, k, d):
    """F(U) = sum_S p[S] * (-1/(d-1))**|S & U|, by a per-coordinate 2x2 butterfly."""
    a = np.array(p, dtype=float)
    c = -1.0 / (d - 1)
    for j in range(k):
        bit = 1 << j
        for S in range(1 << k):
            if not S & bit:
                x, y = a[S], a[S | bit]
                # rows: x_j zero / nonzero ; cols: y_j zero / nonzero
                a[S], a[S | bit] = x + y, x + c * y
    return a

def solve_subgroups(p, k, d):
    """lambda_T = -log(1 - pi_T) for the coordinate subgroups G_T, T != 0.
    log F(U) = -sum_{T & U != 0} lambda_T  (a subgroup mechanism on G_T contributes
    log(1 - pi_T) to every character non-trivial on G_T)."""
    F = class_transform(p, k, d)
    if (F <= 0).any():
        return None  # over-mixing
    f = np.log(F)            # f(U) = -sum_{T & U != 0} lambda_T
    full = (1 << k) - 1
    # h(V) = sum_{T subset V} lambda_T = f(full) - f(complement of V)... :
    # sum_{T & U != 0} = Lambda - sum_{T subset ~U}, so f(U) = -Lambda + h(~U), Lambda = -f(full)
    Lam = -f[full]
    h = np.array([f[full & ~V] + Lam for V in range(1 << k)])
    lam = h.copy()          # Moebius inversion over subsets: lambda_T = sum_{V subset T} (-1)^{|T-V|} h(V)
    for j in range(k):
        bit = 1 << j
        for T in range(1 << k):
            if T & bit:
                lam[T] -= lam[T ^ bit]
    lam[0] = 0.0
    return lam

def brute_channel(p, k, d):
    """Exact distribution on Z_d^k of the class channel."""
    P = np.zeros((d,) * k)
    for x in itertools.product(range(d), repeat=k):
        S = sum(1 << j for j in range(k) if x[j])
        P[x] = p[S] / (d - 1) ** bin(S).count("1")
    return P

def brute_product(lam, k, d):
    """Distribution of the product of subgroup mechanisms on G_T with pi_T = 1 - exp(-lambda_T)."""
    P = np.zeros((d,) * k); P[(0,) * k] = 1.0
    for T in range(1, 1 << k):
        pi = 1 - math.exp(-lam[T])
        if pi == 0: continue
        sub = np.zeros((d,) * k)
        pts = [x for x in itertools.product(range(d), repeat=k) if all(x[j] == 0 for j in range(k) if not T >> j & 1)]
        for x in pts: sub[x] = pi / len(pts)
        sub[(0,) * k] += 1 - pi
        # cyclic convolution over Z_d^k via FFT
        P = np.real(np.fft.ifftn(np.fft.fftn(P) * np.fft.fftn(sub)))
    return P

rng = np.random.default_rng(1)

def class_probs_n1(px, py, pz):
    # k = 2, bit 0 = x exponent, bit 1 = z exponent
    return [1 - px - py - pz, px, pz, py]

print("== N1 depolarizing reduces to ONE subgroup mechanism on G (the current sdim model)")
for d in (2, 3, 5, 1000003):
    p = 0.01
    probs = class_probs_n1(p / (d + 1), p * (d - 1) / (d + 1), p / (d + 1))
    lam = solve_subgroups(probs, 2, d)
    pis = [1 - math.exp(-l) for l in lam]
    print(f"d={d}: pi_X={pis[1]:.3g} pi_Z={pis[2]:.3g} pi_XZ={pis[3]:.12g}  expected pi_G={p*d*d/(d*d-1):.12g}")

print("\n== random class channels: exact whenever every pi_T >= 0 (checked by brute force)")
for d in (3, 5, 7):
    for k in (2, 4):
        ok = neg = 0; maxerr = 0.0
        for trial in range(40 if k == 2 else 6):
            w = rng.random((1 << k) - 1) ** 3
            w = 0.05 * w / w.sum()
            probs = [1 - w.sum()] + list(w)
            lam = solve_subgroups(probs, k, d)
            if lam is None or (lam[1:] < -1e-15).any():
                neg += 1; continue
            err = np.abs(brute_product(lam, k, d) - brute_channel(probs, k, d)).max()
            maxerr = max(maxerr, err); ok += 1
        print(f"d={d} k={k}: exact factorization in {ok} cases (max abs error {maxerr:.1e}), negative pi in {neg}")

print("\n== biased single-qudit channels (px, py, pz), d = 3")
d = 3
for px, py, pz in [(1e-3, 1e-3, 1e-2), (1e-4, 1e-4, 1e-2), (1e-3, 0.0, 1e-2), (1e-3, 2e-3 * 1e-2, 1e-2)]:
    lam = solve_subgroups(class_probs_n1(px, py, pz), 2, d)
    pis = [1 - math.exp(-l) for l in lam]
    print(f"px={px:g} py={py:g} pz={pz:g} -> pi_X={pis[1]:+.4g} pi_Z={pis[2]:+.4g} pi_XZ={pis[3]:+.4g}"
          + ("   (negative: needs the categorical fallback)" if min(pis[1:]) < 0 else ""))

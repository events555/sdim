import math, sys
import numpy as np
sys.path.insert(0, "plans/prototypes")
from class_solve import class_transform, solve_subgroups, brute_channel, brute_product
import stim

def line_rates(p, k, d):
    """ell_S: log F = T(ell) with ell_0 = -sum(ell).  Each of the (d-1)^(|S|-1) lines of exact
    support S is then an independent uniform-line mechanism with pi_S = 1 - exp(-d ell_S / (d-1)^|S|)."""
    f = np.log(class_transform(p, k, d))
    c = -1.0 / (d - 1)
    a = f.copy()
    for j in range(k):                      # apply M^-1 = 1/(c-1) [[c, -1], [-1, 1]] per coordinate
        bit = 1 << j
        for S in range(1 << k):
            if not S & bit:
                x, y = a[S], a[S | bit]
                a[S], a[S | bit] = (c * x - y) / (c - 1), (y - x) / (c - 1)
    return a

# --- d = 2: compare with stim's DEM for PAULI_CHANNEL_1, where X and Z flip different detectors
px, py, pz = 0.01, 0.004, 0.02
c = stim.Circuit(f"""
R 0 1
H 0
CX 0 1
PAULI_CHANNEL_1({px}, {py}, {pz}) 0
CX 0 1
H 0
M 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
""")
dem = c.detector_error_model()
stim_q = {tuple(sorted(t.val for t in inst.targets_copy())): inst.args_copy()[0] for inst in dem.flattened() if inst.type == "error"}
ell = line_rates([1 - px - py - pz, px, pz, py], 2, 2)
ours = {S: (1 - math.exp(-2 * ell[S])) / 2 for S in (1, 2, 3)}
print("d=2 PAULI_CHANNEL_1, stim DEM:", {k: round(v, 12) for k, v in stim_q.items()})
print("d=2 class solve (line form):  ", {S: round(q, 12) for S, q in ours.items()}, "(1 = X, 2 = Z, 3 = Y)")

# --- two-qudit Z-biased depolarizing: per-Pauli rate r_z on Z-only Paulis, r_o on the rest
print("\nN2 Z-biased depolarizing (bits: x1 z1 x2 z2), exact factorization into subgroup mechanisms?")
for d in (3, 5, 7, 101, 1000003):
    row = []
    for eta in (1, 3, 10, 100, 1000):
        p = 1e-3
        n_z = (d - 1) ** 2 + 2 * (d - 1)           # Z-only non-identity Paulis
        n_o = d ** 4 - 1 - n_z
        r_o = p / (eta * n_z + n_o); r_z = eta * r_o
        probs = [0.0] * 16
        for S in range(1, 16):
            zonly = not (S & 0b0101)
            probs[S] = (r_z if zonly else r_o) * (d - 1) ** bin(S).count("1")
        probs[0] = 1 - sum(probs[1:])
        lam = solve_subgroups(probs, 4, d)
        neg = (lam[1:] < -1e-12).sum(); mins = lam[1:].min()
        if d <= 5 and eta in (1, 100):
            err = np.abs(brute_product(np.maximum(lam, 0), 4, d) - brute_channel(probs, 4, d)).max() if not neg else float("nan")
            row.append(f"eta={eta}: {'ok' if not neg else f'{neg} negative'} (brute err {err:.0e})")
        else:
            row.append(f"eta={eta}: {'ok' if not neg else f'{neg} negative'} (min lambda {mins:.0e})")
    print(f"d={d}: " + ", ".join(row))

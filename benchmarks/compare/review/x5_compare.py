"""x5_compare.py DIR A B: z-scores of per-detector value rates between two tools' samplers (npz of x5_sample.py)."""
import sys, numpy as np
d, a, b = sys.argv[1:4]
A = np.load(f"{d}/{a}.npz"); B = np.load(f"{d}/{b}.npz")
N = int(__import__("os").environ.get("N", 400000))
for k in sorted(A.files):
    if k not in B.files or A[k].size < 2 or B[k].size < 2: continue
    p, q = A[k], B[k]
    m = (p + q) / 2
    se = np.sqrt(np.maximum(m * (1 - m) * 2 / N, 1e-30))
    ok = (p > 0) | (q > 0)
    z = np.where(ok & (se > 1e-12), (p - q) / se, 0)
    z = z[1:] if p.shape[0] > 1 else z   # skip value 0 (complement)
    thr = 3.3 + 0.4 * np.log10(max(z.size, 1))
    print(f"{a} vs {b} {k}: cells={z.size} max|z|={abs(z).max():.2f} thr~{thr:.1f} {'OK' if abs(z).max() < thr else 'CHECK'}")
